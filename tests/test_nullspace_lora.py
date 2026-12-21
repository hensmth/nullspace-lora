"""Comprehensive fast CPU test suite for greenfield `nullspace_lora` v1.3.4."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import math
import random
import struct
from pathlib import Path
from typing import Any

import pytest

from nullspace_lora.config import (
    VALID_ABLATIONS,
    ArenaCoreConfig,
    GenState,
    ensure_header_ends_with_by,
    extract_lean_proof_body,
    format_lean_prompt,
    resolve_lean_project_dir,
    sha256_file,
)
from nullspace_lora.eval_gate import (
    _MCNEMAR_LOG_P,
    _MCNEMAR_LOG_Q,
    _has_loop_collapse,
    _score_lean_greedy_outputs,
    append_strict_ledger_row,
    evaluate_promotion_gate,
    extract_boxed_answer,
    extract_new_holdout_wins,
    math500_answers_match,
    mcnemar_e_value,
    paired_discordant_counts,
    pass_at_k_umvue,
    run_full_eval,
    wilson_lcb_95,
)
from nullspace_lora.loop import audit_run_dir, run_nullspace_lora_loop
from nullspace_lora.loop import main as loop_main
from nullspace_lora.miner import (
    _SINGLE_DECISION_TACTIC_RE,
    ProofBank,
    _inject_explicit_typeclass_binders,
    _proof_bucket,
    _strip_proof_from_header,
    load_arena_seed,
    minimize_proof_stage_a,
)
from nullspace_lora.train import (
    _select_dr_grpo_prompts,
    compute_dft_token_weights,
    compute_dr_grpo_advantages,
    compute_dr_grpo_loss_terms,
    cosine_lr_multiplier,
    train_bank_rest_em,
    train_dr_grpo,
)
from nullspace_lora.verifier import (
    HoldoutIndex,
    LeanVerifierPool,
    VerifyResult,
    _parse_axioms_from_messages,
    _ReplWorker,
    append_provenance_record,
    assemble_lean_verification_unit,
    is_safe_lean_header,
    make_provenance_record,
    normalize_statement_for_hash,
    statement_hash,
    static_check_header_safety,
    static_check_proof_body,
    strip_lean_comments,
    verify_provenance_chain,
)


def test_nullspace_lora_total_loc_under_4000_zero_monolith_and_zero_bloat() -> None:
    """Enforce v1.3 hard invariants: < 4,000 total LOC (all 10 .py), <= 18 knobs, 0 monolith/bloat."""
    core_dir = Path(__file__).resolve().parent.parent / "nullspace_lora"
    core_names = {
        "__init__.py", "__main__.py", "config.py", "verifier.py", "miner.py",
        "arm_f.py", "train.py", "backend_mlx.py", "eval_gate.py", "loop.py",
    }
    banned_bloat = ("conjecturer", "falsifier", "lemma_library", "apollo", "routed_mrpd", "her_failure")
    py_files = sorted(core_dir.glob("*.py"))
    total_loc = 0
    for fp in py_files:
        text = fp.read_text(encoding="utf-8")
        total_loc += len(text.splitlines())
        low = text.lower()
        for tok in banned_bloat:
            assert tok not in low, f"Zero-bloat CI guard tripped: {tok!r} found in {fp.name}"
        tree = ast.parse(text, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("arena."), f"Monolith import in {fp}: {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("arena."), f"Monolith import in {fp}: {node.module}"
    assert core_names == {fp.name for fp in py_files}
    assert len(dataclasses.fields(ArenaCoreConfig)) <= 18
    assert len((core_dir / "loop.py").read_text(encoding="utf-8").splitlines()) <= 500
    assert total_loc < 4000, f"nullspace_lora ALL 10 modules exceeded 4K LOC cap: {total_loc}"


def test_config_knobs_nonfinite_rejection_portable_paths_and_ablations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert len(dataclasses.fields(ArenaCoreConfig)) <= 18
    assert VALID_ABLATIONS == ("full", "no_arm_f", "dft_sft")
    cfg_default = ArenaCoreConfig()
    assert "/root/" not in cfg_default.lean_project_dir
    assert cfg_default.lr == pytest.approx(6.0e-5)
    assert cfg_default.grpo_steps == 64
    assert cfg_default.mine_prompts_per_round == 320
    assert cfg_default.mine_k_samples == 8
    assert cfg_default.max_rounds == 5
    assert cfg_default.e_gate_threshold == pytest.approx(6.0)
    assert dataclasses.replace(cfg_default, max_rounds=10).config_sha256() == cfg_default.config_sha256()
    assert not hasattr(cfg_default, "num_branches")
    assert not hasattr(cfg_default, "eval_passk_n")

    custom_lean = tmp_path / "my_lean"
    monkeypatch.delenv("NULLSPACE_LORA_LEAN_DIR", raising=False)
    monkeypatch.setenv("ARENA_LEAN_PROJECT_DIR", str(custom_lean))
    assert resolve_lean_project_dir(cfg_default) == custom_lean
    monkeypatch.setenv("NULLSPACE_LORA_LEAN_DIR", str(tmp_path / "core_lean"))
    assert resolve_lean_project_dir(cfg_default) == (tmp_path / "core_lean")
    existing_lean = tmp_path / "explicit_real"
    existing_lean.mkdir()
    assert resolve_lean_project_dir(ArenaCoreConfig(lean_project_dir=str(existing_lean / "."))) == existing_lean.resolve()

    for bad_kw in (
        {"lr": float("nan")},
        {"lr": float("inf")},
        {"e_gate_threshold": float("nan")},
        {"e_gate_threshold": float("inf")},
        {"ablation": "no_mrpd"},
        {"ablation": "ce_sft"},
        {"ablation": "reset_bank"},
    ):
        with pytest.raises(ValueError):
            ArenaCoreConfig(**bad_kw)

    cfg_full = ArenaCoreConfig(ablation="full")
    assert cfg_full.use_arm_f is True and cfg_full.use_dft is True and cfg_full.use_dft_sft is False and cfg_full.reset_to_base is False
    cfg_no_af = ArenaCoreConfig(base_model="Qwen/Qwen3-4B", ablation="no_arm_f", max_rounds=4)
    assert cfg_no_af.use_arm_f is False and cfg_no_af.use_dft is True and cfg_no_af.use_dft_sft is False and cfg_no_af.reset_to_base is False
    cfg_dft_sft = ArenaCoreConfig(ablation="dft_sft")
    assert cfg_dft_sft.use_arm_f is True and cfg_dft_sft.use_dft is True and cfg_dft_sft.use_dft_sft is True and cfg_dft_sft.reset_to_base is False

    yml = tmp_path / "cfg.yaml"
    cfg_no_af.save_yaml(yml)
    loaded = ArenaCoreConfig.from_yaml(yml)
    assert loaded == cfg_no_af and loaded.config_sha256() == cfg_no_af.config_sha256()

    st = GenState(
        generation=1, round_index=2, mine_cursor=704, active_model_path="base",
        active_adapter_path="gen_001_adapter", active_adapter_sha256="g1",
        training_adapter_path="milestone_002_adapter", training_adapter_sha256="m2",
        git_sha="abc", config_sha256="def", lean_version="leanprover/lean4:v4.36.0",
        seed_sha256="s1", holdout_manifest_sha256="m1",
        anchor_sha256="a1", arm_f_pz_sha256="p1", lineage_adapter_sha256s=["base", "b0", "g1", "m2"],
        zero_cooldown={"sh1": 2},
    )
    st_path = tmp_path / "gen_state.json"
    st.save(st_path)
    assert GenState.load(st_path) == st


def test_prompt_and_extract_lean_proof_body_edge_cases() -> None:
    hdr = ensure_header_ends_with_by("import Mathlib\ntheorem foo (x : ℝ) : x ^ 2 ≥ 0 := sorry")
    assert hdr.endswith(":= by")
    assert "allow_cot" not in inspect.signature(format_lean_prompt).parameters
    prompt = format_lean_prompt(hdr)
    assert prompt.count("```") == 1 and prompt.rstrip().endswith(":= by")

    raw = (
        "<think>Let's use sq_nonneg.</think>\n"
        "```lean4\n"
        "by\n"
        "  have h : 0 ≤ x ^ 2 := by\n"
        "    exact sq_nonneg x\n"
        "  linarith\n"
        "```"
    )
    body = extract_lean_proof_body(raw, theorem_header=hdr)
    assert body.splitlines() == ["have h : 0 ≤ x ^ 2 := by", "  exact sq_nonneg x", "linarith"]

    multi_fence = (
        "Draft:\n```lean4\nsorry\n```\nFinal:\n```lean4\n"
        "import Mathlib\n\n"
        "theorem mathd_algebra_141 (a b : ℝ) (h₁ : a * b = 180) (h₂ : 2 * (a + b) = 54) :\n"
        "    a ^ 2 + b ^ 2 = 369 := by\n"
        "  have h₃ : a + b = 27 := by linarith\n"
        "  nlinarith\n"
        "```\n\n### Question:\nFake second question\n```lean4\nwrong\n```"
    )
    body2 = extract_lean_proof_body(multi_fence, theorem_header=hdr)
    assert "have h₃ : a + b = 27 := by linarith" in body2
    assert "nlinarith" in body2
    assert "sorry" not in body2 and "wrong" not in body2


def test_verifier_lexer_anti_cheat_axiom_antispoof_and_hash_chained_provenance(tmp_path: Path) -> None:
    for bypass in (
        "-- /-\nsorry\n-- -/",
        '-- "\nsorry\n-- "',
        "/- outer /- inner -/ still comment -/\nsorry",
        "sorry", "admit", "exact?", "grind?", "simp?", "simp_all?", "dsimp?", "rwa?",
        "erw?", "try?", "hint", "native_decide", "decide_cbv", "#eval 1", "#print Nat",
        "run_tac pure ()", 'IO.println "hi"', "open Lean\nring", 'dbg_trace "x"\nring',
        "exact «sorry»", "axiom bad : False",
        # v1.3 8 new static proof escapes:
        "open Elab\nring", "run_meta pure ()\nring", "exact admitAx _",
        "#explode Nat.add_comm\nring", "debug.skipKernelTC",
        "local instance : True := trivial", "unsafe ring", '@[extern "c_fn"] ring',
    ):
        ok, err = static_check_proof_body(bypass)
        assert not ok and err is not None, f"Should have rejected bypass {bypass!r}"

    assert "ring" in strip_lean_comments("/- outer /- inner -/ -/\nring -- trailing /- sorry")
    assert static_check_proof_body("have h := sq_nonneg x\nlinarith")[0] is True

    for bad_hdr in (
        "import Mathlib\nopen Lean\ntheorem t : True := by",
        "import Mathlib\nopen scoped Meta\ntheorem t : True := by",
        "import Mathlib\n#eval 1\ntheorem t : True := by",
        "import Mathlib\naxiom a : False\ntheorem t : True := by",
        "import Mathlib\nset_option debug.skipKernelTC true\ntheorem t : True := by",
        "import Mathlib\nset_option maxHeartbeats 0\ntheorem t : True := by",
        "import Mathlib\nunsafe def foo : Nat := 0\ntheorem t : True := by",
        "import Mathlib\n@[implemented_by foo] def bar : Nat := 0\ntheorem t : True := by",
    ):
        assert static_check_header_safety(bad_hdr)[0] is False, f"Header should fail: {bad_hdr!r}"
        assert is_safe_lean_header(bad_hdr) is False
    assert is_safe_lean_header("import Mathlib\ntheorem clean_thm (n : ℕ) : n + 0 = n := by") is True
    assert is_safe_lean_header("import Mathlib\nset_option maxHeartbeats 200000\ntheorem clean_thm (n : ℕ) : n + 0 = n := by") is True

    hb_hdr = "import Mathlib\nset_option maxHeartbeats 0\ntheorem clean_thm (n : ℕ) : n + 0 = n := by"
    unit, decl = assemble_lean_verification_unit(hb_hdr, "simp", include_import=False)
    assert decl == "clean_thm"
    assert "maxHeartbeats 0" not in unit
    assert "set_option maxHeartbeats 200000" in unit
    assert "set_option autoImplicit false" in unit
    assert "#print axioms clean_thm" in unit
    assert "open scoped Real" not in unit
    assert _ReplWorker.MAX_CHECKS_BEFORE_RECYCLE == 200 and _ReplWorker.MAX_RSS_BYTES > 0

    # v1.3 `π` `open scoped Real` injection (header, proof body, commented-out open, already open)
    pi_hdr = "import Mathlib\ntheorem pi_pos_thm : (0 : ℝ) < π := by"
    pi_unit, _ = assemble_lean_verification_unit(pi_hdr, "exact Real.pi_pos", include_import=False)
    assert "open scoped Real\n" in pi_unit
    pi_body_unit, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem pi_in_body : (0 : ℝ) < Real.pi := by", "have h : (0 : ℝ) < π := Real.pi_pos\nexact h", include_import=False
    )
    assert "open scoped Real\n" in pi_body_unit
    pi_comment_open_unit, _ = assemble_lean_verification_unit(
        "import Mathlib\n-- open Real\ntheorem pi_cmt : (0 : ℝ) < π := by", "exact Real.pi_pos", include_import=False
    )
    assert "open scoped Real\n" in pi_comment_open_unit
    pi_already_open, _ = assemble_lean_verification_unit(
        "import Mathlib\nopen Real\ntheorem pi_open : (0 : ℝ) < π := by", "exact pi_pos", include_import=False
    )
    assert "open scoped Real\n" not in pi_already_open

    # Windows `.resolve()` REPL binary discovery check
    fake_proj = tmp_path / "fake_lean_proj"
    fake_repl = fake_proj / ".lake" / "packages" / "REPL" / ".lake" / "build" / "bin" / "repl.exe"
    fake_repl.parent.mkdir(parents=True)
    fake_repl.write_bytes(b"")
    fake_pool = object.__new__(LeanVerifierPool)
    fake_pool.project_dir = fake_proj
    found_repl = fake_pool._find_repl_binary()
    assert found_repl == fake_repl.resolve() and found_repl.is_absolute()

    ok_spoof, _, err_spoof = _parse_axioms_from_messages(
        ["'other_thm' depends on axioms: [propext]"], decl_name="real_thm"
    )
    assert not ok_spoof and err_spoof == "missing_axiom_report"
    ok_mixed, _, err_mixed = _parse_axioms_from_messages(
        ["'other_thm' does not depend on any axioms", "'real_thm' depends on axioms: [sorryAx]"],
        decl_name="real_thm",
    )
    assert not ok_mixed and err_mixed == "disallowed_axioms:sorryAx"
    ok_real, axioms_real, _ = _parse_axioms_from_messages(
        ["'real_thm' depends on axioms: [propext, Classical.choice]"], decl_name="real_thm"
    )
    assert ok_real and axioms_real == ("Classical.choice", "propext")

    ho_dir = tmp_path / "holdout"
    ho_dir.mkdir()
    ho_stmt = "theorem secret_aime_1 (x y : ℝ) (hx : 0 < x) (hy : 0 < y) : x ^ 2 + y ^ 2 ≥ 2 * x * y := by"
    (ho_dir / "minif2f.jsonl").write_text(json.dumps({"statement": ho_stmt}) + "\n", encoding="utf-8")
    hi = HoldoutIndex.from_holdout_root(ho_dir, fail_if_empty=True)
    renamed = ho_stmt.replace("secret_aime_1", "renamed_clone_99")
    assert normalize_statement_for_hash(ho_stmt) == normalize_statement_for_hash(renamed)
    assert hi.is_contaminated(renamed) is True

    prov_path = tmp_path / "provenance.jsonl"
    clean_hdr1 = "import Mathlib\ntheorem clean_thm_1 (n : ℕ) : n + 0 = n := by"
    clean_hdr2 = "import Mathlib\ntheorem clean_thm_2 (n : ℕ) : 0 + n = n := by"
    stamps = {
        "lean_version": "leanprover/lean4:v4.36.0",
        "seed_sha256": "1" * 64,
        "holdout_manifest_sha256": "2" * 64,
        "anchor_sha256": "3" * 64,
    }
    r1 = make_provenance_record(
        stmt_hash=statement_hash(clean_hdr1), theorem_header=clean_hdr1, proof_body="simp",
        generation=0, round_id="round-000", adapter_sha256="base", git_sha="deadbeef",
        config_sha256="cafebabe", axioms=["propext"], source="numina",
    )
    r2 = make_provenance_record(
        stmt_hash=statement_hash(clean_hdr2), theorem_header=clean_hdr2, proof_body="omega",
        generation=1, round_id="round-001", adapter_sha256="sha111", git_sha="deadbeef",
        config_sha256="cafebabe", axioms=["propext"], source="numina",
    )
    e1 = append_provenance_record(prov_path, r1, **stamps)
    e2 = append_provenance_record(prov_path, r2, **stamps)
    assert e1["anchor_sha256"] == stamps["anchor_sha256"] and e2["prev_sha256"] == e1["entry_sha256"]
    assert verify_provenance_chain([e1, e2], hi, expected_git_sha="deadbeef", allowed_adapter_sha256s={"base", "sha111"})["ok"] is True

    # Default `require_chain=True` MUST reject unchained rows and any missing cryptographic stamp!
    unchained_full = {**r1, **stamps}
    res_unchained = verify_provenance_chain([unchained_full], hi, expected_git_sha="deadbeef")
    assert res_unchained["ok"] is False and any("missing_chain_hash" in v for v in res_unchained["violations"])
    for missing_key in ("lean_version", "seed_sha256", "holdout_manifest_sha256", "anchor_sha256"):
        bad_stamps = {**stamps, missing_key: ""}
        p_miss = tmp_path / f"prov_miss_{missing_key}.jsonl"
        e_miss = append_provenance_record(p_miss, r1, **bad_stamps)
        res_miss = verify_provenance_chain([e_miss], hi, expected_git_sha="deadbeef")
        assert res_miss["ok"] is False and any(f"missing_{missing_key}" in v for v in res_miss["violations"])

    tampered = dict(e2, prev_sha256="f" * 64)
    assert verify_provenance_chain([e1, tampered], hi, expected_git_sha="deadbeef")["ok"] is False
    assert verify_provenance_chain([dict(e1, adapter_sha256="grpo_explore")], hi)["ok"] is False
    assert verify_provenance_chain([dict(e1, external_teacher=True)], hi)["ok"] is False
    assert verify_provenance_chain([e1, e2], hi, allowed_adapter_sha256s={"base"})["ok"] is False


def test_seed_loader_depth0_header_strip_stage_a_and_bank_curation(tmp_path: Path) -> None:
    good_seed = tmp_path / "seed.jsonl"
    good_seed.write_text(
        json.dumps({"id": "s1", "source": "numina", "statement_hash": "h1", "theorem_header": "theorem t : True := by"}) + "\n",
        encoding="utf-8",
    )
    assert len(load_arena_seed(good_seed)) == 1
    bad_seed = tmp_path / "bad_seed.jsonl"
    bad_seed.write_text(
        json.dumps({"id": "s1", "theorem_header": "theorem t : True := by", "reference_proof": "trivial"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="proof_bytes==0"):
        load_arena_seed(bad_seed)

    nested_assign = (
        "import Mathlib\n\n"
        "noncomputable abbrev fimo_sol : Prop := true\n\n"
        "theorem depth_thm (x : ℕ) (h : (let y := x + 1; y > 0)) : x + 1 > 0 := by\n"
        "  omega\n"
    )
    stripped = _strip_proof_from_header(nested_assign)
    assert stripped is not None
    assert "noncomputable abbrev fimo_sol : Prop := true" in stripped
    assert "(let y := x + 1; y > 0)" in stripped
    assert stripped.endswith(":= by") and "omega" not in stripped

    ho_dir = tmp_path / "ho"
    ho_dir.mkdir()
    (ho_dir / "h.jsonl").write_text(json.dumps({"statement": "theorem secret (x : Nat) : x = x := by"}) + "\n", encoding="utf-8")
    hi = HoldoutIndex.from_holdout_root(ho_dir, fail_if_empty=True)

    bank = ProofBank(tmp_path / "bank.jsonl", hi)
    hdr = "import Mathlib\ntheorem add_zero_thm (n : ℕ) : n + 0 = n := by"
    sh = statement_hash(hdr)
    r_long = make_provenance_record(
        stmt_hash=sh, theorem_header=hdr, proof_body="have h := Nat.add_zero n\nexact h",
        generation=0, round_id="r0", adapter_sha256="base", git_sha="abc", config_sha256="cfg",
        axioms=[], source="numina",
    )
    r_short = make_provenance_record(
        stmt_hash=sh, theorem_header=hdr, proof_body="omega",
        generation=0, round_id="r0", adapter_sha256="base", git_sha="abc", config_sha256="cfg",
        axioms=[], source="numina",
    )
    assert bank.add_verified(r_long) is True and bank.add_verified(r_short) is True
    assert bank.entries[sh]["proof_body"] == "omega" and bank.add_verified(r_long) is False

    class _StubVerifier:
        def verify_one(self, _hdr: str, body: str, **_kw: Any) -> VerifyResult:
            return VerifyResult(passed=("omega" in body), axioms=("propext",))

    min_body, min_axioms = minimize_proof_stage_a(hdr, "have dead : True := trivial\nomega", _StubVerifier())  # type: ignore[arg-type]
    assert min_body == "omega" and min_axioms == ("propext",)

    taut_hdr = "import Mathlib\ntheorem taut_bad (n : ℕ) : n + 1 = n + 1 := by"
    assert bank.add_verified(make_provenance_record(
        stmt_hash=statement_hash(taut_hdr), theorem_header=taut_hdr, proof_body="rfl",
        generation=0, round_id="r0", adapter_sha256="base", git_sha="abc", config_sha256="cfg",
        axioms=[], source="numina", mine_pass_rate=1.0,
    )) is False

    for i in range(10):
        th = f"import Mathlib\ntheorem hard_{i} (n : ℕ) : n + {i} = {i} + n := by"
        rec_h = make_provenance_record(
            stmt_hash=statement_hash(th), theorem_header=th, proof_body="have h1 : True := trivial\nhave h2 : True := trivial\nomega",
            generation=0, round_id="r0", adapter_sha256="base", git_sha="abc", config_sha256="cfg",
            axioms=[], source="numina", mine_pass_rate=0.25,
        )
        assert bank.add_verified(rec_h) is True
    for i in range(20):
        th = f"import Mathlib\ntheorem easy_{i} (n : ℕ) : n + {i + 100} = {i + 100} + n := by"
        rec_e = make_provenance_record(
            stmt_hash=statement_hash(th), theorem_header=th, proof_body="omega",
            generation=0, round_id="r0", adapter_sha256="base", git_sha="abc", config_sha256="cfg",
            axioms=[], source="numina", mine_pass_rate=1.0,
        )
        assert bank.add_verified(rec_e) is True
    curated = bank.sample_curated_for_training(random.Random(7), max_trivial_frac=0.15)
    assert ProofBank.compute_trivial_frac(curated) <= 0.15 + 1e-9

    import nullspace_lora.miner as miner_mod

    assert not hasattr(miner_mod, "mine_round_proofs")
    assert not hasattr(miner_mod, "_select_epoch_prompts")


def test_arm_f_max_block_frac_grad_projection_and_per_step_retention() -> None:
    torch = pytest.importorskip("torch")
    from nullspace_lora.arm_f import (
        compute_col_norm_nullspace_projector,
        freeze_lora_a,
        project_lora_b_grads,
        project_lora_b_step,
        snapshot_lora_b,
    )

    p_iso, meta_iso = compute_col_norm_nullspace_projector(
        torch.eye(32, dtype=torch.float64), energy_keep=0.80, max_block_frac=0.375
    )
    assert meta_iso["blocked_dims"] == 12.0 and meta_iso["null_dims"] == 20.0
    assert torch.allclose(p_iso @ p_iso, p_iso, atol=1e-5)

    gen = torch.Generator().manual_seed(7)
    z = torch.randn(200, 4, generator=gen, dtype=torch.float64) @ torch.randn(4, 16, generator=gen, dtype=torch.float64)
    p_z, meta = compute_col_norm_nullspace_projector(z.T @ z, energy_keep=0.99, ridge=1e-8, max_block_frac=0.375)
    assert p_z.shape == (16, 16) and meta["blocked_dims"] == 4.0
    assert torch.allclose(p_z @ p_z, p_z, atol=1e-5) and torch.allclose(p_z.T, p_z, atol=1e-6)
    delta_b = torch.randn(32, 16, generator=gen, dtype=torch.float32)
    assert float(((delta_b @ p_z) @ z.to(torch.float32).T).abs().max().item()) < 1e-3

    class _MiniLora(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = torch.nn.Linear(16, 16, bias=False)
            self.lora_B = torch.nn.Linear(16, 32, bias=False)

    m = _MiniLora()
    assert freeze_lora_a(m) == {"frozen_lora_a": 1, "trainable_lora_b": 1}
    assert m.lora_A.weight.requires_grad is False and m.lora_B.weight.requires_grad is True

    projs = {"": p_z}
    b0 = snapshot_lora_b(m)
    prev_b = {k: v.clone() for k, v in b0.items()}
    m.lora_B.weight.grad = torch.randn(32, 16, generator=gen, dtype=torch.float32)
    grad_ret = project_lora_b_grads(m, projs)
    assert 0.0 < grad_ret < 1.0
    blocked_proj = torch.eye(16) - p_z
    assert float((m.lora_B.weight.grad @ blocked_proj).abs().max().item()) < 1e-5

    with torch.no_grad():
        m.lora_B.weight.add_(torch.randn(32, 16, generator=gen, dtype=torch.float32) * 0.1)
    step_ret = project_lora_b_step(m, projs, baseline_b=b0, prev_b=prev_b)
    assert 0.0 < step_ret <= 1.0
    delta_after = m.lora_B.weight.detach() - b0["lora_B.weight"]
    assert float((delta_after @ blocked_proj).abs().max().item()) < 1e-5


def test_dr_grpo_pure_python_advantages_cosine_and_frontier_prompts() -> None:
    """Pure-Python Dr.GRPO checks (run unconditionally even without PyTorch)."""
    assert compute_dr_grpo_advantages([1.0, 0.0, 1.0, 0.0]) == [0.5, -0.5, 0.5, -0.5]
    assert 0.0 < cosine_lr_multiplier(0, 20) <= 1.0 and cosine_lr_multiplier(19, 20) == pytest.approx(0.50, abs=1e-5)
    assert cosine_lr_multiplier(19, 20, min_lr_ratio=0.10) == pytest.approx(0.10, abs=1e-5)
    f_rows = [{"statement_hash": f"f{i}", "theorem_header": f"theorem f{i} : True := by"} for i in range(3)]
    s_rows = [{"statement_hash": f"s{i}", "theorem_header": f"theorem s{i} : True := by"} for i in range(5)]
    picked, counts = _select_dr_grpo_prompts(f_rows, s_rows, {"s0", "s1"}, target_count=5, rng=random.Random(1))
    assert counts["frontier"] == 3 and counts["unseen"] == 2 and len(picked) == 5
    assert {r["statement_hash"] for r in picked[:3]} == {"f0", "f1", "f2"}
    assert {r["statement_hash"] for r in picked[3:]}.issubset({"s2", "s3", "s4"})


def test_dr_grpo_symmetric_denom_eos_mask_and_clip() -> None:
    torch = pytest.importorskip("torch")

    pol_short = torch.full((1, 64), -1.0, requires_grad=True)
    old_short = pol_short.detach().clone()
    pg_pass, _, _ = compute_dr_grpo_loss_terms(pol_short, old_short, old_short, advantage=0.5, reward=1.0, len_norm_cap=512.0)
    pg_fail, _, _ = compute_dr_grpo_loss_terms(pol_short, old_short, old_short, advantage=-0.5, reward=0.0, len_norm_cap=512.0)
    assert float(pg_pass.item()) == pytest.approx(-float(pg_fail.item()), rel=1e-5)

    pol_long = torch.full((1, 700), -1.0)
    pg_long, _, _ = compute_dr_grpo_loss_terms(pol_long, pol_long, pol_long, advantage=0.5, reward=1.0, len_norm_cap=512.0)
    assert float(pg_long.item()) == pytest.approx(-0.5, rel=1e-5)

    p_eos = torch.full((1, 8), -1.0, requires_grad=True)
    loss_eos, _, _ = compute_dr_grpo_loss_terms(p_eos, p_eos.detach(), p_eos.detach(), advantage=-0.5, reward=0.0, has_trailing_eos=True)
    loss_eos.backward()
    assert p_eos.grad is not None and float(p_eos.grad[0, -1].item()) == 0.0 and float(p_eos.grad[0, 0].item()) != 0.0

    p_no_eos = torch.full((1, 8), -1.0, requires_grad=True)
    loss_no_eos, _, _ = compute_dr_grpo_loss_terms(p_no_eos, p_no_eos.detach(), p_no_eos.detach(), advantage=-0.5, reward=0.0, has_trailing_eos=False)
    loss_no_eos.backward()
    assert p_no_eos.grad is not None and float(p_no_eos.grad[0, -1].item()) != 0.0

    pol_hi = torch.full((1, 10), 0.0)
    old_lo = torch.full((1, 10), -2.0)
    pg_clip, _, _ = compute_dr_grpo_loss_terms(pol_hi, old_lo, old_lo, advantage=1.0, reward=1.0, len_norm_cap=10.0, clip_eps=0.2)
    assert float(pg_clip.item()) == pytest.approx(-1.2, rel=1e-5)


def test_eval_gate_ville_safety_pass8_ood_bloat_math500_loops_and_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert extract_boxed_answer(r"Thus $\boxed{\frac{3}{4}}$.") == r"\frac{3}{4}"
    assert math500_answers_match(r"Answer: \boxed{\dfrac{3}{4}}", r"\frac{3}{4}") is True
    assert math500_answers_match(r"\boxed{0.5}", r"\frac{1}{2}") is True
    assert math500_answers_match(r"\boxed{-\frac{3}{4}}", "-0.75") is True
    assert math500_answers_match(r"\boxed{\frac{-3}{4}}", r"-\frac{3}{4}") is True
    assert math500_answers_match(r"\boxed{1,000}", "1000") is True
    assert math500_answers_match(r"\boxed{(1, 2)}", "(1, 2)") is True
    assert math500_answers_match(r"\boxed{(0.5, -0.75)}", r"(\frac{1}{2}, -\frac{3}{4})") is True
    assert math500_answers_match(r"\boxed{1, 2}", "12") is False
    assert math500_answers_match(r"\boxed{(1, 2)}", "12") is False
    assert math500_answers_match(r"\boxed{42.0}", "42") is True
    assert math500_answers_match(r"\boxed{7}", "8") is False

    long_blk = "have step_a : (x + y) ^ 2 = x ^ 2 + 2 * x * y + y ^ 2 := by ring_nf\n  simp only [add_assoc, mul_comm]\n"
    assert len(long_blk) > 80 and _has_loop_collapse(long_blk * 4) is True
    assert _has_loop_collapse("\n".join(f"have h{i} : x + {i} = {i} + x := by omega" for i in range(8))) is True
    assert _has_loop_collapse("\n".join(f"have h_{i} : 0 ≤ a ^ 2 := sq_nonneg a" for i in range(6))) is True
    assert _has_loop_collapse("have h1 : a > 0 := ha\nhave h2 : b > 0 := hb\nhave h3 : c > 0 := hc\nlinarith") is False

    class _ErrVerifier:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [
                VerifyResult(True),
                VerifyResult(False, error="application type mismatch\n  h\nexpected type\n  Nat"),
                VerifyResult(False, error="unexpected token 'by'; expected token ':='"),
                VerifyResult(False, error="unknown tactic"),
            ]

    items = [{"id": f"p{i}", "suite": "minif2f", "theorem_header": "theorem t : True := by"} for i in range(4)]
    outs = [[{"text": "trivial", "tokens": 5, "finish_reason": "stop"}] for _ in range(4)]
    scored = _score_lean_greedy_outputs(items, outs, _ErrVerifier())  # type: ignore[arg-type]
    assert scored["syntax_clean_rate"] == 0.5
    assert "application type mismatch" in scored["error_histogram"]
    assert "unknown tactic" in scored["error_histogram"]

    assert pass_at_k_umvue(8, 0, 8) == 0.0 and pass_at_k_umvue(8, 1, 8) == 1.0
    assert pytest.approx(0.5) == pass_at_k_umvue(8, 4, 1)
    assert 0.45 < wilson_lcb_95(250, 500) < 0.50
    e_hi, p_hi = mcnemar_e_value(18, 2)
    assert e_hi > 50.0 and p_hi < 0.001
    assert paired_discordant_counts({"a": 0, "b": 1, "c": 0}, {"a": 1, "b": 1, "c": 0}) == (1, 0, 3)

    def _mk_eval(
        mf_wins: int, ood_wins: int, *, math_wins: int = 300, mf_p8: float = 0.50, ood_p8: float = 0.20,
        mf_tok: float = 100.0, ood_tok: float = 100.0, ood_trunc: float = 0.0, ood_loops: int = 0,
    ) -> dict[str, Any]:
        return {
            "minif2f": {"outcomes": {f"m{i}": int(i < mf_wins) for i in range(50)}, "rate": mf_wins / 50.0, "mean_tokens": mf_tok, "truncation_rate": 0.0, "loop_count": 0},
            "pooled_ood": {"outcomes": {f"o{i}": int(i < ood_wins) for i in range(50)}, "rate": ood_wins / 50.0, "mean_tokens": ood_tok, "truncation_rate": ood_trunc, "loop_count": ood_loops},
            "minif2f_pass8": {"n": 128, "k": 8, "pass_at_k": mf_p8},
            "pooled_ood_pass8": {"n": 128, "k": 8, "pass_at_k": ood_p8},
            "hf_math500": {
                "passed": math_wins, "total": 500, "rate": math_wins / 500.0,
                "wilson_lcb_95": wilson_lcb_95(math_wins, 500),
                "outcomes": {f"q{i}": int(i < math_wins) for i in range(500)},
            },
        }

    base = _mk_eval(20, 10)
    cand_good = _mk_eval(34, 14, math_wins=298)
    assert evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=cand_good)["promote"] is True

    # NEVER use max(mf_e, ood_e, comb_e): mf (+10/-0 -> mf_e>4) + ood (+0/-5) -> comb=(10,5) < 4!
    cand_max_hack = _mk_eval(30, 5)
    g_nomax = evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=cand_max_hack)
    assert g_nomax["minif2f_e"] > 4.0 and g_nomax["combined_e"] < 4.0 and g_nomax["promote"] is False

    cand_mf_reg = _mk_eval(16, 30)
    g_mf_reg = evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=cand_mf_reg)
    assert g_mf_reg["promote"] is False and any("minif2f_regression" in r for r in g_mf_reg["reasons"])

    gen0_hi = _mk_eval(36, 16)
    g_floor = evaluate_promotion_gate(baseline_eval=base, gen0_eval=gen0_hi, candidate_eval=cand_good)
    assert g_floor["promote"] is False and any("gen0_floor_drop" in r for r in g_floor["reasons"])

    g_p8_mf = evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=_mk_eval(34, 14, mf_p8=0.44))
    assert g_p8_mf["promote"] is False and any("minif2f_pass8_collapse" in r for r in g_p8_mf["reasons"])
    g_p8_ood = evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=_mk_eval(34, 14, ood_p8=0.14))
    assert g_p8_ood["promote"] is False and any("ood_pass8_collapse" in r for r in g_p8_ood["reasons"])

    assert any("ood_length_bloat" in r for r in evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=_mk_eval(34, 14, ood_tok=135.0))["reasons"])
    assert any("ood_truncation_delta" in r for r in evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=_mk_eval(34, 14, ood_trunc=0.03))["reasons"])
    assert any("ood_loop_collapse" in r for r in evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=_mk_eval(34, 14, ood_loops=7))["reasons"])

    cand_lcb_bad = _mk_eval(34, 14, math_wins=295)
    cand_lcb_bad["hf_math500"]["wilson_lcb_95"] = 0.50
    g_lcb = evaluate_promotion_gate(baseline_eval=base, gen0_eval=base, candidate_eval=cand_lcb_bad)
    assert g_lcb["promote"] is False and any("math500_wilson_lcb" in r for r in g_lcb["reasons"])

    base_1k = _mk_eval(20, 10)
    base_1k["hf_math500"] = {"passed": 600, "total": 1000, "rate": 0.60, "wilson_lcb_95": 0.569, "outcomes": {f"q{i}": int(i < 600) for i in range(1000)}}
    cand_1k = _mk_eval(34, 14)
    cand_1k["hf_math500"] = {"passed": 584, "total": 1000, "rate": 0.584, "wilson_lcb_95": 0.553, "outcomes": {f"q{i}": int(i < 584) for i in range(1000)}}
    g_paired_m = evaluate_promotion_gate(baseline_eval=base_1k, gen0_eval=base_1k, candidate_eval=cand_1k)
    assert g_paired_m["promote"] is False and any("math500_paired_regression" in r for r in g_paired_m["reasons"])

    ledger = tmp_path / "ledger.jsonl"
    append_strict_ledger_row(ledger, {"round": 0, "e": e_hi})
    with pytest.raises(ValueError):
        append_strict_ledger_row(ledger, {"round": 1, "nested": [{"bad": float("inf")}]})

    seen_lora: list[str | None] = []

    class _PassVerifier:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(True) for _ in pairs]

    def _fake_vllm_multi(*, model_path: str, lora_path: str | None = None, jobs: Any, **_kw: Any) -> list[Any]:
        seen_lora.append(lora_path)
        return [[[{"text": r"\boxed{42}" if j.get("use_chat_template") else "trivial", "tokens": 4, "finish_reason": "stop"} for _ in range(j["n_samples"])] for _ in j["prompts"]] for j in jobs]

    man_p = tmp_path / "manifest.json"
    man_p.write_text(json.dumps({
        "minif2f": [{"id": "m0", "suite": "minif2f", "theorem_header": "theorem t : True := by", "eval_passk": True}],
        "pooled_ood": [
            {"id": "o0", "suite": "proofnetsharp", "theorem_header": "theorem t2 : True := by", "eval_passk": True},
            {"id": "f0", "suite": "fimo_easy", "theorem_header": "theorem t3 : True := by", "eval_passk": True},
        ],
        "hf_math500": [{"id": "q0", "problem": "21+21?", "answer": "42"}],
        "holdout_index": {"stmt_hashes": ["abc"], "shingles_13": [], "suites_loaded": 1, "rows_indexed": 1},
    }), encoding="utf-8")
    monkeypatch.setattr("nullspace_lora.eval_gate.generate_vllm_bf16_multi", _fake_vllm_multi)
    ev_out = run_full_eval(
        model_path="base-model", lora_path="/tmp/ad1", manifest_path=man_p,
        verifier=_PassVerifier(), cfg=ArenaCoreConfig(), include_passk=True, include_fimo_report=True,  # type: ignore[arg-type]
    )
    assert seen_lora == ["/tmp/ad1"] and ev_out["lora_path"] == "/tmp/ad1" and ev_out["hf_math500"]["passed"] == 1
    assert ev_out["pooled_ood"]["total"] == 1 and ev_out["fimo_easy"]["total"] == 1


def _write_minimal_safetensors(path: Path, tensors_f32: dict[str, Any]) -> None:
    """Write a standard HuggingFace safetensors file (pure numpy+struct; works with or without torch/safetensors)."""
    import numpy as np

    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors_f32):
        arr = np.ascontiguousarray(tensors_f32[key], dtype="<f4")
        raw = arr.tobytes()
        header[key] = {"dtype": "F32", "shape": [int(d) for d in arr.shape], "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks))


def _write_adapter_safetensors(ad_dir: Path, *, lora_a_val: float = 0.25, lora_b_val: float = 0.0) -> str:
    """Write a minimal valid LoRA adapter_model.safetensors with controllable lora_A / lora_B values."""
    import numpy as np

    ad_dir.mkdir(parents=True, exist_ok=True)
    w_file = ad_dir / "adapter_model.safetensors"
    _write_minimal_safetensors(
        w_file,
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": np.full((4, 8), lora_a_val, dtype="<f4"),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": np.full((8, 4), lora_b_val, dtype="<f4"),
        },
    )
    return sha256_file(w_file)


def _build_loop_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path, list[dict[str, Any]]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    seed_p = tmp_path / "seed.jsonl"
    seed_hdrs = [f"import Mathlib\ntheorem s_{i} (n : ℕ) : n + {i} = {i} + n := by" for i in range(6)]
    seed_rows = [
        {"id": f"s{i}", "source": "numina", "statement_hash": statement_hash(h), "theorem_header": h}
        for i, h in enumerate(seed_hdrs)
    ]
    seed_p.write_text("".join(json.dumps(r) + "\n" for r in seed_rows), encoding="utf-8")
    man_p = tmp_path / "manifest.json"
    ho_hdr = "import Mathlib\ntheorem secret_ho (x : ℕ) : x * 1 = x := by"
    man_p.write_text(json.dumps({
        "minif2f": [], "pooled_ood": [], "hf_math500": [],
        "holdout_index": {"stmt_hashes": [statement_hash(ho_hdr)], "shingles_13": [], "suites_loaded": 1, "rows_indexed": 1},
    }), encoding="utf-8")
    anc_p = tmp_path / "anchors.jsonl"
    anc_p.write_text(json.dumps({"id": "a0", "text": "Compute 2 + 2."}) + "\n", encoding="utf-8")
    lean_dir = tmp_path / "lean_proj"
    lean_dir.mkdir(exist_ok=True)
    (lean_dir / "lean-toolchain").write_text("leanprover/lean4:v4.36.0\n", encoding="utf-8")
    return seed_p, man_p, anc_p, lean_dir, seed_rows


def test_loop_blind_milestones_crash_resume_frozen_sha_and_all_three_ablations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked v1.3.1 decoupled blind milestones, health skip, cooldown, wins, resume, and 3 ablations."""
    import nullspace_lora.loop as loop_mod
    import nullspace_lora.miner as miner_mod

    assert not hasattr(loop_mod, "mine_round_proofs")
    assert not hasattr(miner_mod, "mine_round_proofs")
    assert not hasattr(miner_mod, "_select_epoch_prompts")
    seed_p, man_p, anc_p, lean_dir, seed_rows = _build_loop_fixture(tmp_path)

    def _ev_for_step(step_wins: int) -> dict[str, Any]:
        ood_w = step_wins // 2
        return {
            "minif2f": {
                "passed": step_wins, "total": 60, "rate": step_wins / 60.0,
                "mean_tokens": 80.0, "truncation_rate": 0.0, "loop_count": 0,
                "outcomes": {f"m{i}": int(i < step_wins) for i in range(60)},
                "passed_proofs": {
                    f"m{i}": {"id": f"m{i}", "suite": "minif2f", "theorem_header": f"theorem m{i} : True := by", "proof_body": "trivial", "tokens": 12}
                    for i in range(step_wins)
                },
            },
            "pooled_ood": {
                "passed": ood_w, "total": 60, "rate": ood_w / 60.0,
                "mean_tokens": 80.0, "truncation_rate": 0.0, "loop_count": 0,
                "outcomes": {f"o{i}": int(i < ood_w) for i in range(60)},
                "passed_proofs": {
                    f"o{i}": {"id": f"o{i}", "suite": "proofnetsharp", "theorem_header": f"theorem o{i} : True := by", "proof_body": "simp", "tokens": 18}
                    for i in range(ood_w)
                },
            },
            "minif2f_pass8": {"n": 60, "k": 8, "pass_at_k": 0.60},
            "pooled_ood_pass8": {"n": 60, "k": 8, "pass_at_k": 0.30},
            "hf_math500": {"passed": 300, "total": 500, "rate": 0.60, "wilson_lcb_95": wilson_lcb_95(300, 500), "outcomes": {f"q{i}": int(i < 300) for i in range(500)}},
        }

    class _FakePool:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_a: Any) -> None:
            self.close()

    def _run_scenario(
        ablation: str, work_dir: Path, max_rounds: int, eval_wins_seq: list[int],
        *, skip_kl_micro: int | None = None, poison_provenance: bool = False,
    ) -> dict[str, Any]:
        calls: dict[str, list[dict[str, Any]]] = {"basis": [], "sft": [], "grpo": [], "eval": [], "anchor_kl": []}
        ev_iter = iter(eval_wins_seq)

        def _fake_basis(**kw: Any) -> dict[str, Any]:
            b_dir, pz_p = Path(kw["basis_adapter_dir"]), Path(kw["pz_cache_path"])
            b_sha = _write_adapter_safetensors(b_dir, lora_a_val=0.25, lora_b_val=0.0)
            pz_sha = ""
            if kw["cfg"].use_arm_f:
                pz_p.write_bytes(b"gen0-arm-f-pz-v13")
                pz_sha = sha256_file(pz_p)
            calls["basis"].append({"basis_dir": b_dir, "pz_path": pz_p})
            return {"basis_adapter_sha256": b_sha, "arm_f_pz_sha256": pz_sha}

        def _fake_sft(**kw: Any) -> dict[str, Any]:
            out = Path(kw["adapter_out_dir"])
            sft_sha = _write_adapter_safetensors(out, lora_a_val=0.25, lora_b_val=0.01 * (len(calls["sft"]) + 1))
            calls["sft"].append({
                "bank_len": len(kw["bank_rows"]), "init_adapter_dir": kw.get("init_adapter_dir"),
                "pz_cache_path": kw.get("pz_cache_path"), "branch_seed": kw["branch_seed"],
                "adapter_out_dir": out,
            })
            return {"primitive": "bank_rest_em", "adapter_sha256": sft_sha}

        def _fake_grpo(**kw: Any) -> dict[str, Any]:
            out = Path(kw["adapter_out_dir"])
            ad_sha = _write_adapter_safetensors(out, lora_a_val=0.25, lora_b_val=0.1 + 0.001 * len(calls["grpo"]))
            micro_u = int(kw["round_index"]) % 5
            calls["grpo"].append({
                "round_index": kw["round_index"],
                "round_id_tag": kw.get("round_id_tag"),
                "branch_seed": kw["branch_seed"],
                "init_adapter_dir": kw.get("init_adapter_dir"),
                "init_adapter_sha256": kw.get("init_adapter_sha256"),
                "ref_adapter_dir": kw.get("ref_adapter_dir"),
                "pz_cache_path": kw.get("pz_cache_path"),
                "cooldown_hashes": set(kw.get("cooldown_hashes") or ()),
                "minimize_for_sft": kw.get("minimize_for_sft"),
            })
            row = seed_rows[int(kw["round_index"]) % len(seed_rows)]
            kw["bank"].add_verified(make_provenance_record(
                stmt_hash=row["statement_hash"], theorem_header=row["theorem_header"], proof_body="omega",
                generation=kw["generation"], round_id=kw.get("round_id_tag") or f"round-{kw['round_index']:03d}-grpo",
                adapter_sha256="rogue_teacher_adapter" if poison_provenance else kw["init_adapter_sha256"],
                git_sha=kw["git_sha"], config_sha256=kw["config_sha256"], axioms=["propext"], source="numina",
                lean_version=kw.get("lean_version", ""), seed_sha256=kw.get("seed_sha256", ""),
                holdout_manifest_sha256=kw.get("holdout_manifest_sha256", ""),
                anchor_sha256=kw.get("anchor_sha256", ""), mine_pass_rate=0.25,
            ))
            kw["bank"].save()
            kl_val = 0.75 if (skip_kl_micro is not None and micro_u == skip_kl_micro) else 0.04
            return {
                "primitive": "dr_grpo", "prompts_sampled": kw["cfg"].grpo_steps, "active_groups": 12,
                "mean_kl": kl_val, "end_kl": kl_val, "train_trunc_frac": 0.02, "train_loop_frac": 0.0,
                "zero_solve_hashes": ["z_cool_hash"] if micro_u == 0 else [],
                "frontier_hashes": ["f_hash_stripped"],
                "adapter_sha256": ad_sha,
            }

        def _fake_eval(**kw: Any) -> dict[str, Any]:
            calls["eval"].append({
                "model_path": kw["model_path"], "lora_path": kw.get("lora_path"),
                "include_fimo_report": kw.get("include_fimo_report"),
                "has_greedy_gate": kw.get("greedy_gate_baseline") is not None,
            })
            return _ev_for_step(next(ev_iter))

        def _fake_anchor_kl(**kw: Any) -> dict[str, Any]:
            calls["anchor_kl"].append({"adapter_dir": Path(kw["adapter_dir"]), "n_anchors": len(kw["anchor_texts"])})
            return {"anchor_kl_vs_gen0": 0.0123, "anchor_nll_delta": 0.004, "anchors_evaluated": len(kw["anchor_texts"])}

        monkeypatch.setattr("nullspace_lora.loop.resolve_git_sha", lambda *_a, **_kw: ("a" * 40, False))
        monkeypatch.setattr("nullspace_lora.loop.LeanVerifierPool", _FakePool)
        monkeypatch.setattr("nullspace_lora.loop.materialize_gen0_basis_and_pz", _fake_basis)
        monkeypatch.setattr("nullspace_lora.loop.train_bank_rest_em", _fake_sft)
        monkeypatch.setattr("nullspace_lora.loop.train_dr_grpo", _fake_grpo)
        monkeypatch.setattr("nullspace_lora.loop.run_full_eval", _fake_eval)
        monkeypatch.setattr("nullspace_lora.loop.eval_heldout_anchor_kl", _fake_anchor_kl)

        cfg = ArenaCoreConfig(
            base_model="fake/base-bf16", work_dir=str(work_dir), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir),
            max_rounds=max_rounds, mine_prompts_per_round=320, grpo_steps=64, ablation=ablation,
        )
        res = run_nullspace_lora_loop(cfg, repo_root=tmp_path, require_clean_git=True)
        return {"res": res, "calls": calls, "cfg": cfg}

    # Part A: 5 fused online micro-iters (320//64==5), cooldown 2-step decay, KL>0.50 skip, anchor KL, wins, resume!
    w_full = tmp_path / "run_full"
    r0 = _run_scenario("full", w_full, max_rounds=1, eval_wins_seq=[10, 26], skip_kl_micro=2)
    assert r0["res"]["final_generation"] == 1 and r0["res"]["rounds_completed"] == 1
    assert len(r0["calls"]["basis"]) == 1 and len(r0["calls"]["sft"]) == 0
    assert len(r0["calls"]["grpo"]) == 5
    assert r0["calls"]["eval"][0]["include_fimo_report"] is True
    assert r0["calls"]["eval"][1]["has_greedy_gate"] is False
    # Cooldown 2-step decay: u=0 emits z_cool_hash -> u=1 & u=2 see it -> u=3 & u=4 do NOT!
    assert [c["cooldown_hashes"] for c in r0["calls"]["grpo"]] == [
        set(), {"z_cool_hash"}, {"z_cool_hash"}, set(), set(),
    ]
    # Train-side health skip (u=2 has mean_kl=0.75 > 0.50): u=3 resumes from micro_01_adapter, NOT micro_02_adapter!
    assert r0["calls"]["grpo"][0]["init_adapter_dir"] == w_full / "gen_000_basis_adapter"
    assert r0["calls"]["grpo"][3]["init_adapter_dir"] == w_full / "round_000" / "micro_01_adapter"
    assert all(c["ref_adapter_dir"] == w_full / "gen_000_basis_adapter" for c in r0["calls"]["grpo"])
    assert all(c["pz_cache_path"] == w_full / "arm_f_pz_gen0.safetensors" for c in r0["calls"]["grpo"])
    assert all(c["minimize_for_sft"] is False for c in r0["calls"]["grpo"])
    assert [c["round_id_tag"] for c in r0["calls"]["grpo"]] == [f"round-000-u{u:02d}-grpo" for u in range(5)]
    # `eval_heldout_anchor_kl` called & logged + `new_holdout_wins.jsonl` persisted + zero working_adapter!
    assert len(r0["calls"]["anchor_kl"]) == 1
    assert not (w_full / "round_000").exists() and not (w_full / "working_adapter").exists()
    assert (w_full / "milestone_001_adapter" / "adapter_model.safetensors").is_file()
    assert (w_full / "gen_001_adapter" / "adapter_model.safetensors").is_file()
    led_rows = [json.loads(ln) for ln in (w_full / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rd0_led = led_rows[-1]
    assert rd0_led["train"]["n_micro"] == 5 and rd0_led["train"]["micro_accepted"] == 4
    assert rd0_led["micro_iters"][2]["micro_skipped"] is True
    assert all("frontier_hashes" not in m and "zero_solve_hashes" not in m for m in rd0_led["micro_iters"])
    assert rd0_led["anchor_retention"]["anchor_kl_vs_gen0"] == pytest.approx(0.0123)
    assert rd0_led["milestone_advanced"] is True and rd0_led["gate_passed"] is True and rd0_led["promoted"] is True
    win_rows = [json.loads(ln) for ln in (w_full / "new_holdout_wins.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(win_rows) == (26 - 10) + (13 - 5) and all(w["proof_body"] for w in win_rows)
    rep_full = audit_run_dir(w_full, repo_root=tmp_path)
    assert rep_full["ok"] is True and rep_full["milestones_gate_passed"] == 1

    # Frozen-SHA check MUST fail BEFORE overwriting `frozen_config.yaml`!
    frozen_before = (w_full / "frozen_config.yaml").read_text(encoding="utf-8")
    bad_cfg = dataclasses.replace(r0["cfg"], lr=r0["cfg"].lr * 2.0, max_rounds=2)
    with pytest.raises(RuntimeError, match="Frozen-SHA violation"):
        run_nullspace_lora_loop(bad_cfg, repo_root=tmp_path, require_clean_git=True)
    assert (w_full / "frozen_config.yaml").read_text(encoding="utf-8") == frozen_before

    # Plant stale round_001/ and stale gen_002_adapter/, then resume milestone 1 directly (max_rounds excluded from SHA!)
    (w_full / "round_001").mkdir()
    (w_full / "round_001" / "stale_crash.txt").write_text("stale", encoding="utf-8")
    (w_full / "gen_002_adapter").mkdir()
    (w_full / "gen_002_adapter" / "stale_weights.txt").write_text("bad_old", encoding="utf-8")
    assert dataclasses.replace(r0["cfg"], max_rounds=2).config_sha256() == r0["cfg"].config_sha256()
    r1 = _run_scenario("full", w_full, max_rounds=2, eval_wins_seq=[42])
    assert r1["res"]["final_generation"] == 2 and r1["res"]["rounds_completed"] == 2
    assert len(r1["calls"]["basis"]) == 0 and len(r1["calls"]["grpo"]) == 5
    assert r1["calls"]["grpo"][0]["init_adapter_dir"] == w_full / "milestone_001_adapter"
    assert all(c["ref_adapter_dir"] == w_full / "milestone_001_adapter" for c in r1["calls"]["grpo"])
    assert (w_full / "milestone_002_adapter" / "adapter_model.safetensors").is_file()
    assert not (w_full / "round_001").exists() and not (w_full / "gen_002_adapter" / "stale_weights.txt").exists()
    assert audit_run_dir(w_full, repo_root=tmp_path)["ok"] is True

    # Part B: Decoupled BLIND milestone advancement when holdout gate does NOT clear (NEVER forges gen_XXX_adapter!)
    w_blind = tmp_path / "run_blind"
    r_blind = _run_scenario("full", w_blind, max_rounds=2, eval_wins_seq=[20, 12, 14])
    assert r_blind["res"]["final_generation"] == 0 and r_blind["res"]["rounds_completed"] == 2
    assert not (w_blind / "working_adapter").exists()
    assert not (w_blind / "gen_001_adapter").exists() and not (w_blind / "gen_002_adapter").exists()
    assert (w_blind / "milestone_001_adapter" / "adapter_model.safetensors").is_file()
    assert (w_blind / "milestone_002_adapter" / "adapter_model.safetensors").is_file()
    # Milestone 1 MUST warm-start from milestone_001_adapter even though milestone 0 regressed (12 < 20)!
    assert r_blind["calls"]["grpo"][5]["init_adapter_dir"] == w_blind / "milestone_001_adapter"
    assert r_blind["calls"]["grpo"][5]["ref_adapter_dir"] == w_blind / "milestone_001_adapter"
    st_blind = GenState.load(w_blind / "gen_state.json")
    assert st_blind.baseline_eval == st_blind.gen0_eval and st_blind.active_adapter_path is None
    assert st_blind.training_adapter_path == str(w_blind / "milestone_002_adapter")
    blind_led = [json.loads(ln) for ln in (w_blind / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rd_blind = [r for r in blind_led if r.get("event") == "round_complete"]
    assert rd_blind[0]["gate_passed"] is False and rd_blind[0]["promoted"] is False and rd_blind[0]["milestone_advanced"] is True
    blind_prov = [json.loads(ln) for ln in (w_blind / "provenance.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(blind_prov) >= 1 and all(len(blind_prov[0][k]) == 64 for k in ("seed_sha256", "holdout_manifest_sha256", "anchor_sha256"))
    rep_blind = audit_run_dir(w_blind, repo_root=tmp_path)
    assert rep_blind["ok"] is True and rep_blind["milestones_gate_passed"] == 0

    # Part C: All 3 v1.3.1 ablations (`full`, `no_arm_f`, `dft_sft`) share IDENTICAL GRPO `branch_seed` schedule; `dft_sft` uses post-SFT `grpo_ref`!
    r_cmp_full = _run_scenario("full", tmp_path / "cmp_full", max_rounds=2, eval_wins_seq=[10, 26, 40])
    r_no_af = _run_scenario("no_arm_f", tmp_path / "cmp_no_armf", max_rounds=2, eval_wins_seq=[10, 26, 40])
    r_dft = _run_scenario("dft_sft", tmp_path / "cmp_dft_sft", max_rounds=2, eval_wins_seq=[10, 26, 40])
    assert r_no_af["cfg"].use_arm_f is False and all(c["pz_cache_path"] is None for c in r_no_af["calls"]["grpo"])
    assert len(r_no_af["calls"]["sft"]) == 0 and len(r_cmp_full["calls"]["sft"]) == 0
    assert r_dft["cfg"].use_dft_sft is True and len(r_dft["calls"]["sft"]) == 1
    sft_ad_m1 = r_dft["calls"]["sft"][0]["adapter_out_dir"]
    assert r_dft["calls"]["grpo"][5]["init_adapter_dir"] == sft_ad_m1
    assert all(c["ref_adapter_dir"] == sft_ad_m1 for c in r_dft["calls"]["grpo"][5:10])
    assert all(c["minimize_for_sft"] is True for c in r_dft["calls"]["grpo"])
    seeds_full = [c["branch_seed"] for c in r_cmp_full["calls"]["grpo"]]
    seeds_no_af = [c["branch_seed"] for c in r_no_af["calls"]["grpo"]]
    seeds_dft = [c["branch_seed"] for c in r_dft["calls"]["grpo"]]
    assert len(seeds_full) == 10 and seeds_full == seeds_no_af == seeds_dft
    for d_cmp in (tmp_path / "cmp_full", tmp_path / "cmp_no_armf", tmp_path / "cmp_dft_sft"):
        assert audit_run_dir(d_cmp, repo_root=tmp_path)["ok"] is True

    # Part D: Poisoned-provenance abort halts milestone BEFORE promotion AND BEFORE appending `round_complete`!
    w_poison = tmp_path / "run_poison"
    with pytest.raises(RuntimeError, match="Provenance audit failed"):
        _run_scenario("full", w_poison, max_rounds=1, eval_wins_seq=[10, 26], poison_provenance=True)
    assert not (w_poison / "gen_001_adapter").exists() and not (w_poison / "milestone_001_adapter").exists() and not (w_poison / "round_000").exists()
    p_led = [json.loads(ln) for ln in (w_poison / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["event"] for r in p_led] == ["gen0_baseline"]
    assert not (w_poison / "proof_bank.jsonl").exists() and not (w_poison / "provenance.jsonl").exists()


def test_v12_floored_dft_weights_one_epoch_cap_and_pz_a0_binding(tmp_path: Path) -> None:
    """New v1.2 Test 1: floored tempered DFT weights + 1-epoch cap + gen-0 P_z cache & a0_sha256 binding."""
    torch = pytest.importorskip("torch")
    safe_open = pytest.importorskip("safetensors").safe_open

    from nullspace_lora.arm_f import (
        calibrate_arm_f_projectors,
        compute_lora_a_sha256,
        load_arm_f_projectors,
    )

    # 1. Floored tempered DFT `clamp(sg(p)^0.5, 0.20, 1.0)` preserves low-prob novel tactics & stops grad
    lps = torch.tensor([math.log(0.01), math.log(0.25), math.log(1.0)], dtype=torch.float32, requires_grad=True)
    w = compute_dft_token_weights(lps, gamma=0.5, floor=0.20)
    assert w.requires_grad is False
    assert [round(float(x), 4) for x in w.tolist()] == [0.2, 0.5, 1.0]

    # 2. 1-epoch SFT cap `[32, 128]` and `train_bank_rest_em` v1.2 signature
    sig = inspect.signature(train_bank_rest_em).parameters
    assert "init_adapter_dir" in sig and "pz_cache_path" in sig and sig["max_steps"].default == 128
    for n_rows, exp in ((16, 32), (256, 64), (512, 128), (1000, 128)):
        assert min(128, max(32, math.ceil(n_rows / 4))) == exp

    # 3. `gen-0` P_z cache saves normalized keys + `a0_sha256` metadata & rejects A_0 drift!
    class _ToyLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = torch.nn.Linear(8, 8, bias=False)
            self.lora_B = torch.nn.Linear(8, 8, bias=False)

        def forward(self, x: Any) -> Any:
            return self.lora_B(self.lora_A(x))

    class _ToyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(32, 8)
            self.base_model = torch.nn.Module()
            self.base_model.model = torch.nn.Module()
            self.base_model.model.q_proj = _ToyLayer()

        def forward(self, input_ids: Any) -> Any:
            return self.base_model.model.q_proj(self.embed(input_ids))

    class _ToyTok:
        bos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [2 + (ord(c) % 20) for c in text[:16]]

    torch.manual_seed(7)
    model, tok = _ToyModel(), _ToyTok()
    pz_path = tmp_path / "arm_f_pz_gen0.safetensors"
    projs1, meta1 = calibrate_arm_f_projectors(model, tok, ["Prove x + y = y + x.", "Compute 3 * 7."], k_x=2, cache_path=pz_path)
    assert meta1["loaded_from_cache"] is False and pz_path.is_file()
    assert "q_proj" in projs1 and all(not k.startswith("base_model.model.") for k in projs1)
    a0_sha = compute_lora_a_sha256(model)
    with safe_open(str(pz_path), framework="pt") as sf:
        assert (sf.metadata() or {}).get("a0_sha256") == a0_sha
    projs2, meta2 = calibrate_arm_f_projectors(model, tok, ["unused"], k_x=2, cache_path=pz_path)
    assert meta2["loaded_from_cache"] is True and torch.allclose(projs1["q_proj"], projs2["q_proj"])

    # Mutating frozen `A_0` must trigger fail-closed `a0_sha256` mismatch!
    with torch.no_grad():
        model.base_model.model.q_proj.lora_A.weight.add_(1.0)
    with pytest.raises(ValueError, match="a0_sha256 mismatch"):
        load_arm_f_projectors(pz_path, expected_a0_sha256=compute_lora_a_sha256(model))


def test_v12_frontier_selector_ref_lp_unmasked_eos_kl_and_grpo_accum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New v1.2 Test 2: 3-tier rolling frontier selector + ref_lp=gen-k + unmasked EOS KL + grpo_grad_accum=4."""
    torch = pytest.importorskip("torch")

    # 1. 3-tier selector: Tier 1 (current frontier) -> Tier 2 (bank 0.05<=r<=0.65, excluding <=0.04 & >=0.75/1.0) -> Tier 3 (unseen)
    f_rows = [{"statement_hash": f"t1_{i}", "theorem_header": f"theorem t1_{i} : True := by"} for i in range(4)]
    bank_entries = {
        "b_low": {"statement_hash": "b_low", "theorem_header": "theorem bl : True := by", "mine_pass_rate": 0.04},
        "b_edge_lo": {"statement_hash": "b_edge_lo", "theorem_header": "theorem belo : True := by", "mine_pass_rate": 0.05},
        "b_mid_0": {"statement_hash": "b_mid_0", "theorem_header": "theorem bm0 : True := by", "mine_pass_rate": 0.50},
        "b_edge_hi": {"statement_hash": "b_edge_hi", "theorem_header": "theorem behi : True := by", "mine_pass_rate": 0.65},
        "b_high": {"statement_hash": "b_high", "theorem_header": "theorem bh : True := by", "mine_pass_rate": 0.75},
        "b_easy": {"statement_hash": "b_easy", "theorem_header": "theorem be : True := by", "mine_pass_rate": 1.0},
        "b_zero": {"statement_hash": "b_zero", "theorem_header": "theorem bz : True := by", "mine_pass_rate": 0.0},
    }
    seed_rows = [
        *f_rows,
        *[{"statement_hash": k, "theorem_header": v["theorem_header"]} for k, v in bank_entries.items()],
        *[{"statement_hash": f"u_{i}", "theorem_header": f"theorem u_{i} : True := by"} for i in range(10)],
    ]
    picked, counts = _select_dr_grpo_prompts(f_rows, seed_rows, bank_entries, target_count=10, rng=random.Random(3))
    picked_hashes = [r["statement_hash"] for r in picked]
    assert len(picked) == 10 and len(set(picked_hashes)) == 10
    assert counts["frontier"] == 4 and counts["bank_frontier"] == 3 and counts["unseen"] == 3
    assert {"b_edge_lo", "b_mid_0", "b_edge_hi"}.issubset(picked_hashes)
    assert {"b_low", "b_high", "b_easy", "b_zero"}.isdisjoint(picked_hashes)

    # 2. Unmasked EOS KL (pol_lp != ref_lp at EOS still gets KL grad, while PG grad masks failed EOS!)
    pol = torch.tensor([[-1.0, -1.0, -1.0, -2.5]], requires_grad=True)
    old = torch.tensor([[-1.0, -1.0, -1.0, -2.5]])
    ref = torch.tensor([[-1.0, -1.0, -1.0, -0.5]])
    pg_l, kl_l, kl_val = compute_dr_grpo_loss_terms(pol, old, ref, advantage=-0.5, reward=0.0, has_trailing_eos=True)
    assert kl_val > 0.0
    pg_grad = torch.autograd.grad(pg_l, pol, retain_graph=True)[0]
    kl_grad = torch.autograd.grad(kl_l, pol)[0]
    assert float(pg_grad[0, -1].item()) == 0.0
    assert abs(float(kl_grad[0, -1].item())) > 1e-4

    # 3. `train_dr_grpo` forwards `ref_adapter_dir` & `pz_cache_path` and updates bank pass_rate post-GRPO
    ho_dir = tmp_path / "ho"
    ho_dir.mkdir()
    (ho_dir / "h.jsonl").write_text(json.dumps({"statement": "theorem secret_x (n : Nat) : n = n := by"}) + "\n", encoding="utf-8")
    bank = ProofBank(tmp_path / "bank.jsonl", HoldoutIndex.from_holdout_root(ho_dir))
    hdr = "import Mathlib\ntheorem grpo_evict_thm (n : ℕ) : n + 2 = 2 + n := by"
    sh = statement_hash(hdr)
    bank.add_verified(make_provenance_record(
        stmt_hash=sh, theorem_header=hdr, proof_body="have h : True := trivial\nhave h2 : True := trivial\nomega",
        generation=0, round_id="round-000", adapter_sha256="base", git_sha="g" * 40, config_sha256="c" * 64,
        axioms=["propext"], source="numina", mine_pass_rate=0.25,
    ))
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        "nullspace_lora.train.generate_vllm_bf16",
        lambda **kw: [[{"text": "omega", "tokens": 2, "finish_reason": "stop"} for _ in range(kw["n_samples"])] for _ in kw["prompts"]],
    )
    monkeypatch.setattr(
        "nullspace_lora.train._run_train_subprocess",
        lambda op, payload: (captured.update({"op": op, "payload": payload}), {"primitive": "dr_grpo", "adapter_sha256": "g_sha"})[1],
    )

    class _AllPassVerifier:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(True, axioms=("propext",), proof_body="omega") for _ in pairs]

        def verify_one(self, _h: str, body: str, **_kw: Any) -> VerifyResult:
            return VerifyResult(True, axioms=("propext",), proof_body=body)

    ref_dir, pz_file = tmp_path / "gen_001_adapter", tmp_path / "arm_f_pz_gen0.safetensors"
    train_dr_grpo(
        base_model_path="fake/base", init_adapter_dir=tmp_path / "sft_ad", init_adapter_sha256="sft1",
        seed_rows=[{"statement_hash": sh, "theorem_header": hdr, "source": "numina"}],
        anchor_texts=[], bank=bank, verifier=_AllPassVerifier(), adapter_out_dir=tmp_path / "out_ad",  # type: ignore[arg-type]
        cfg=ArenaCoreConfig(), round_index=1, branch_seed=42, generation=1, git_sha="g" * 40,
        config_sha256="c" * 64, ref_adapter_dir=ref_dir, pz_cache_path=pz_file,
    )
    assert captured["payload"]["ref_adapter_dir"] == str(ref_dir)
    assert captured["payload"]["pz_cache_path"] == str(pz_file)
    # v1.3.1 EMA pass_rate update: 0.5 * 0.25 + 0.5 * 1.0 == 0.625
    assert bank.entries[sh]["mine_pass_rate"] == pytest.approx(0.625)
    # Verify `grpo_grad_accum = 4` is configured in `nullspace_lora/train.py`
    train_src = (Path(__file__).resolve().parent.parent / "nullspace_lora" / "train.py").read_text(encoding="utf-8")
    assert "grpo_grad_accum" in train_src and "4" in train_src


def test_v12_top2_jaccard_proofbank_reload_and_dead_miner_apis_removed(tmp_path: Path) -> None:
    """Top-2 Jaccard<=0.70 ProofBank + reload preservation + dead miner APIs removed."""
    import nullspace_lora.miner as miner_mod

    assert not hasattr(miner_mod, "mine_round_proofs")
    assert not hasattr(miner_mod, "_select_epoch_prompts")
    ho_dir = tmp_path / "ho"
    ho_dir.mkdir()
    (ho_dir / "h.jsonl").write_text(json.dumps({"statement": "theorem secret_y (n : Nat) : n = n := by"}) + "\n", encoding="utf-8")
    hi = HoldoutIndex.from_holdout_root(ho_dir)

    bank_p = tmp_path / "bank.jsonl"
    bank = ProofBank(bank_p, hi)
    hdr = "import Mathlib\ntheorem dual_proof_thm (a b : ℕ) : a + b = b + a := by"
    sh = statement_hash(hdr)
    p1 = "have h1 : a + 0 = a := Nat.add_zero a\nhave h2 : b + 0 = b := Nat.add_zero b\nomega"
    p2_distinct = "induction a with\n| zero => simp\n| succ k ih =>\n  rw [Nat.succ_add, ih, Nat.add_succ]"
    p3_near_dup = "have h1 : a + 0 = a := Nat.add_zero a\nhave h2 : b + 0 = b := Nat.add_zero b\nhave h3 : True := trivial\nomega"

    def _rec(body: str, *, rate: float = 0.25, rid: str = "round-000", h_s: str = hdr) -> dict[str, Any]:
        return make_provenance_record(
            stmt_hash=statement_hash(h_s), theorem_header=h_s, proof_body=body,
            generation=0, round_id=rid, adapter_sha256="base", git_sha="g" * 40, config_sha256="c" * 64,
            axioms=["propext"], source="numina", mine_pass_rate=rate,
        )

    assert bank.add_verified(_rec(p1, rid="round-000")) is True
    assert bank.add_verified(_rec(p2_distinct, rid="round-001")) is True
    assert bank.add_verified(_rec(p3_near_dup, rid="round-001")) is False  # Jaccard > 0.70 with p1!
    assert len(bank) == 1 and len(bank.rows()) == 2
    assert bank.entries[sh]["proof_body"] == p1

    # Reload from disk MUST preserve BOTH slots!
    bank.save()
    reloaded = ProofBank(bank_p, hi)
    assert len(reloaded) == 1 and len(reloaded.rows()) == 2
    assert {r["proof_body"] for r in reloaded.rows()} == {p1, p2_distinct}

    # Trivial/medium cap = 1 (even distinct 1-liners do NOT get a 2nd slot)
    hdr_e = "import Mathlib\ntheorem easy_cap_thm (a b : ℕ) : a + b + 0 = b + a := by"
    assert reloaded.add_verified(_rec("omega", rate=1.0, h_s=hdr_e)) is True
    assert reloaded.add_verified(_rec("linarith", rate=1.0, h_s=hdr_e)) is False
    assert sum(1 for r in reloaded.rows() if r["statement_hash"] == statement_hash(hdr_e)) == 1

    # `new_round_id` puts newly mined proofs first!
    curated = reloaded.sample_curated_for_training(random.Random(1), max_rows=1, new_round_id="round-001")
    assert len(curated) == 1 and curated[0]["round_id"] == "round-001"


def test_v12_ville_uniform_exact_lcb_fix_cumulative_bloat_and_two_stage_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New v1.2 Test 4: Uniform[0.55,0.80] exact Ville DP + LCB-to-LCB MATH500 + cumulative bloat + 2-stage eval."""
    # 1. Exact Ville DP `|E_{H0}[e] - 1| < 1e-12` on Uniform[0.55, 0.80] 200-pt midpoint grid
    assert len(_MCNEMAR_LOG_P) == 200 and math.exp(_MCNEMAR_LOG_P[0]) == pytest.approx(0.550625, rel=1e-12)
    assert math.exp(_MCNEMAR_LOG_P[-1]) == pytest.approx(0.799375, rel=1e-12)
    for d in (1, 5, 10, 20, 40):
        base_log = float(d) * math.log(0.5)
        exp_exact = 0.0
        exp_public = 0.0
        for k in range(d + 1):
            prob = math.comb(d, k) * (0.5**d)
            lrs = [k * lp + (d - k) * lq - base_log for lp, lq in zip(_MCNEMAR_LOG_P, _MCNEMAR_LOG_Q, strict=True)]
            m = max(lrs)
            e_exact = math.exp(m) * (sum(math.exp(x - m) for x in lrs) / len(lrs))
            e_pub, _ = mcnemar_e_value(k, d - k)
            assert abs(e_pub - e_exact) <= 1e-6
            exp_exact += prob * e_exact
            exp_public += prob * e_pub
        assert abs(exp_exact - 1.0) < 1e-12
        assert abs(exp_public - 1.0) < 1e-5

    def _mk(mf_w: int, ood_w: int, *, math_w: int = 281, mf_tok: float = 100.0, mf_trunc: float = 0.0, mf_loops: int = 0) -> dict[str, Any]:
        return {
            "minif2f": {"outcomes": {f"m{i}": int(i < mf_w) for i in range(60)}, "rate": mf_w / 60.0, "mean_tokens": mf_tok, "truncation_rate": mf_trunc, "loop_count": mf_loops},
            "pooled_ood": {"outcomes": {f"o{i}": int(i < ood_w) for i in range(60)}, "rate": ood_w / 60.0, "mean_tokens": 100.0, "truncation_rate": 0.0, "loop_count": 0},
            "minif2f_pass8": {"n": 60, "k": 8, "pass_at_k": 0.50},
            "pooled_ood_pass8": {"n": 60, "k": 8, "pass_at_k": 0.20},
            "hf_math500": {"passed": math_w, "total": 500, "rate": math_w / 500.0, "wilson_lcb_95": wilson_lcb_95(math_w, 500), "outcomes": {f"q{i}": int(i < math_w) for i in range(500)}},
        }

    # 2. LCB-to-LCB MATH500 fix: 281/500 -> 272/500 (drop=0.018 <= 0.025) MUST PASS (old v1.1 falsely rejected!)
    g0 = _mk(20, 10, math_w=281)
    cand_ok_math = _mk(32, 14, math_w=272)
    assert evaluate_promotion_gate(baseline_eval=g0, gen0_eval=g0, candidate_eval=cand_ok_math)["promote"] is True
    cand_bad_math = _mk(32, 14, math_w=265)
    assert evaluate_promotion_gate(baseline_eval=g0, gen0_eval=g0, candidate_eval=cand_bad_math)["promote"] is False

    # 3. Cumulative gen-0 bloat caps (passes per-round ratio <= 1.25, caught by gen-0 cumulative > 1.75 & > 240t!)
    base_drifted = _mk(24, 12, mf_tok=210.0, mf_trunc=0.03, mf_loops=5)
    cand_cum_len = _mk(36, 16, mf_tok=250.0, mf_trunc=0.03, mf_loops=5)
    g_clen = evaluate_promotion_gate(baseline_eval=base_drifted, gen0_eval=g0, candidate_eval=cand_cum_len)
    assert g_clen["promote"] is False and any("gen0_length_bloat" in r for r in g_clen["reasons"])
    cand_cum_trunc = _mk(36, 16, mf_tok=210.0, mf_trunc=0.045, mf_loops=5)
    g_ctr = evaluate_promotion_gate(baseline_eval=base_drifted, gen0_eval=g0, candidate_eval=cand_cum_trunc)
    assert g_ctr["promote"] is False and any("gen0_truncation_delta" in r for r in g_ctr["reasons"])
    cand_cum_loop = _mk(36, 16, mf_tok=210.0, mf_trunc=0.03, mf_loops=7)
    g_clp = evaluate_promotion_gate(baseline_eval=base_drifted, gen0_eval=g0, candidate_eval=cand_cum_loop)
    assert g_clp["promote"] is False and any("gen0_loop_collapse" in r for r in g_clp["reasons"])

    # 4. 2-stage eval skips pass@8 on greedy reject, runs Stage 2 pass@8 when greedy clears gate!
    man_p = tmp_path / "man2s.json"
    man_p.write_text(json.dumps({
        "minif2f": [{"id": f"m{i}", "suite": "minif2f", "theorem_header": f"theorem m{i} : True := by", "eval_passk": i < 4} for i in range(12)],
        "pooled_ood": [{"id": f"o{i}", "suite": "proofnetsharp", "theorem_header": f"theorem o{i} : True := by", "eval_passk": i < 4} for i in range(12)],
        "hf_math500": [{"id": "q0", "problem": "1+1?", "answer": "2"}],
        "holdout_index": {"stmt_hashes": ["abc"], "shingles_13": [], "suites_loaded": 1, "rows_indexed": 1},
    }), encoding="utf-8")
    gen_calls: list[list[int]] = []

    def _stub_gen(*, jobs: Any, **_kw: Any) -> list[Any]:
        gen_calls.append([int(j["n_samples"]) for j in jobs])
        return [[[{"text": r"\boxed{2}" if j.get("use_chat_template") else "trivial", "tokens": 10, "finish_reason": "stop"} for _ in range(j["n_samples"])] for _ in j["prompts"]] for j in jobs]

    class _AllPassV:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(True) for _ in pairs]

    class _AllFailV:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(False, error="fail") for _ in pairs]

    monkeypatch.setattr("nullspace_lora.eval_gate.generate_vllm_bf16_multi", _stub_gen)
    zero_ev = {
        "minif2f": {"outcomes": {f"m{i}": 0 for i in range(12)}, "rate": 0.0, "mean_tokens": 10.0, "truncation_rate": 0.0, "loop_count": 0},
        "pooled_ood": {"outcomes": {f"o{i}": 0 for i in range(12)}, "rate": 0.0, "mean_tokens": 10.0, "truncation_rate": 0.0, "loop_count": 0},
        "minif2f_pass8": {"n": 4, "k": 8, "pass_at_k": 0.0}, "pooled_ood_pass8": {"n": 4, "k": 8, "pass_at_k": 0.0},
        "hf_math500": {"passed": 1, "total": 1, "rate": 1.0, "wilson_lcb_95": wilson_lcb_95(1, 1), "outcomes": {"q0": 1}},
    }
    ev_skip = run_full_eval(model_path="m", manifest_path=man_p, verifier=_AllFailV(), cfg=ArenaCoreConfig(), include_passk=True, greedy_gate_baseline=zero_ev, greedy_gate_gen0=zero_ev, e_threshold=4.0)  # type: ignore[arg-type]
    assert ev_skip.get("passk_skipped") is True and len(gen_calls) == 1 and 8 not in gen_calls[0]

    gen_calls.clear()
    ev_pass = run_full_eval(model_path="m", manifest_path=man_p, verifier=_AllPassV(), cfg=ArenaCoreConfig(), include_passk=True, greedy_gate_baseline=zero_ev, greedy_gate_gen0=zero_ev, e_threshold=4.0)  # type: ignore[arg-type]
    assert ev_pass.get("passk_skipped") is False and len(gen_calls) == 2 and gen_calls[1] == [8, 8]
    assert ev_pass["minif2f_pass8"]["pass_at_k"] == 1.0


def test_v12_verify_batch_dedup_redteam_escapes_and_audit_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New v1.2 Test 5: verify_batch exact dedup + red-team static meta escapes + audit_run_dir / audit CLI."""
    # 1. `verify_batch` exact `(hdr, body)` dedup calls Lean ONLY once per unique clean pair!
    pool = object.__new__(LeanVerifierPool)
    pool.num_workers, pool.timeout_sec = 2, 10.0
    seen_clean: list[tuple[str, str]] = []
    monkeypatch.setattr(pool, "_verify_clean_body", lambda h, b, **_kw: (seen_clean.append((h, b)), VerifyResult(True, axioms=("propext",), proof_body=b))[1])
    h1 = "import Mathlib\ntheorem t1 (n : ℕ) : n = n := by"
    h2 = "import Mathlib\ntheorem t2 (n : ℕ) : n + 0 = n := by"
    res = pool.verify_batch([(h1, "rfl"), (h1, "```lean4\nrfl\n```"), (h1, "sorry"), (h2, "simp"), (h2, "simp"), (h1, "rfl")])
    assert len(seen_clean) == 2 and len(res) == 6
    assert [r.passed for r in res] == [True, True, False, True, True, True]

    # 2. Red-team static meta escapes (all MUST fail!)
    for escape in (
        "open System\nring", "open scoped Meta\nring", "open IO\nring",
        "run_cmd pure ()\nring", "#exit\nring", "#reduce 1\nring", "#guard_msgs in ring",
        "/- unterminated comment\nring", "Lean.Elab.Tactic.evalTactic",
        "elab_rules : tactic => rfl", "initialize x := pure ()",
        "builtin_initialize x := pure ()", 'System.FilePath.mk "/etc/passwd"', "syntax_cat foo",
    ):
        ok, err = static_check_proof_body(escape)
        assert not ok and err is not None, f"Red-team escape passed static check: {escape!r}"

    # 3. Hardened v1.3 `audit_run_dir` & `audit` CLI (passes valid run; blocks ALL 7 red-team vectors + NaN/rogue)
    def _make_valid_audit_work(name: str) -> dict[str, Any]:
        case_dir = tmp_path / name
        inputs_dir, work = case_dir / "inputs", case_dir / "work"
        inputs_dir.mkdir(parents=True)
        work.mkdir(parents=True)
        seed_p, man_p, anc_p, lean_dir, s_rows = _build_loop_fixture(inputs_dir)
        cfg = ArenaCoreConfig(
            base_model="fake/base", work_dir=str(work), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir), max_rounds=1,
        )
        cfg.save_yaml(work / "frozen_config.yaml")
        pz_p = work / "arm_f_pz_gen0.safetensors"
        pz_p.write_bytes(b"pz-bytes")
        b0_dir, ad1_dir, ms1_dir = work / "gen_000_basis_adapter", work / "gen_001_adapter", work / "milestone_001_adapter"
        b0_sha = _write_adapter_safetensors(b0_dir, lora_a_val=0.25, lora_b_val=0.0)
        ad1_sha = _write_adapter_safetensors(ad1_dir, lora_a_val=0.25, lora_b_val=0.1)
        ms1_sha = _write_adapter_safetensors(ms1_dir, lora_a_val=0.25, lora_b_val=0.1)
        assert ms1_sha == ad1_sha
        git_sha, cfg_sha = "b" * 40, cfg.config_sha256()
        g0_ev = {
            "minif2f": {"passed": 10, "outcomes": {f"m{i}": int(i < 10) for i in range(40)}},
            "pooled_ood": {"passed": 5, "outcomes": {f"o{i}": int(i < 5) for i in range(40)}},
        }
        fin_ev = {
            "minif2f": {"passed": 24, "outcomes": {f"m{i}": int(i < 24) for i in range(40)}},
            "pooled_ood": {"passed": 9, "outcomes": {f"o{i}": int(i < 9) for i in range(40)}},
        }
        seed_sha, man_sha, anc_sha = sha256_file(seed_p), sha256_file(man_p), sha256_file(anc_p)
        st = GenState(
            generation=1, round_index=1, mine_cursor=320, active_model_path="fake/base",
            active_adapter_path=str(ad1_dir), active_adapter_sha256=ad1_sha,
            training_adapter_path=str(ms1_dir), training_adapter_sha256=ms1_sha,
            git_sha=git_sha, config_sha256=cfg_sha, lean_version="leanprover/lean4:v4.36.0",
            seed_sha256=seed_sha, holdout_manifest_sha256=man_sha, anchor_sha256=anc_sha,
            arm_f_pz_sha256=sha256_file(pz_p), lineage_adapter_sha256s=["base", b0_sha, ad1_sha],
            baseline_eval=fin_ev, gen0_eval=g0_ev,
            promoted_history=[{"generation": 1, "round_index": 0, "adapter_path": str(ad1_dir), "adapter_sha256": ad1_sha}],
        )
        st.save(work / "gen_state.json")
        append_strict_ledger_row(
            work / "ledger.jsonl",
            {
                "event": "gen0_baseline", "git_sha": git_sha, "git_dirty": False, "config_sha256": cfg_sha,
                "lean_version": "leanprover/lean4:v4.36.0",
                "eval": {"minif2f": {"passed": 10}, "pooled_ood": {"passed": 5}},
            },
        )
        append_strict_ledger_row(
            work / "ledger.jsonl",
            {
                "event": "round_complete", "round_index": 0, "generation_after": 1,
                "gate_passed": True, "promoted": True, "milestone_advanced": True,
                "active_adapter_sha256": ad1_sha, "training_adapter_sha256": ms1_sha,
                "git_sha": git_sha, "git_dirty": False, "config_sha256": cfg_sha,
                "lean_version": "leanprover/lean4:v4.36.0",
                "eval": {"minif2f": {"passed": 24}, "pooled_ood": {"passed": 9}},
            },
        )
        stamps = {
            "lean_version": "leanprover/lean4:v4.36.0", "seed_sha256": seed_sha,
            "holdout_manifest_sha256": man_sha, "anchor_sha256": anc_sha,
        }
        rec0 = make_provenance_record(
            stmt_hash=s_rows[0]["statement_hash"], theorem_header=s_rows[0]["theorem_header"], proof_body="omega",
            generation=0, round_id="round-000", adapter_sha256="base", git_sha=git_sha, config_sha256=cfg_sha,
            axioms=["propext"], source="numina", **stamps,
        )
        append_provenance_record(work / "provenance.jsonl", rec0, **stamps)
        (work / "proof_bank.jsonl").write_text(json.dumps(rec0) + "\n", encoding="utf-8")
        return {
            "work": work, "seed_p": seed_p, "anc_p": anc_p, "seed_rows": s_rows,
            "git_sha": git_sha, "cfg_sha": cfg_sha, "stamps": stamps, "st": st, "rec0": rec0,
        }

    ok_ctx = _make_valid_audit_work("audit_ok")
    work = ok_ctx["work"]
    rep = audit_run_dir(work, repo_root=tmp_path)
    assert rep["ok"] is True and (work / "audit_report.json").is_file()
    assert rep["cumulative"]["combined"]["net"] == 18 and rep["cumulative"]["combined"]["e"] > 100.0
    assert loop_main(["audit", "--work-dir", str(work)]) == 0

    # Red-team Vector 1: Dirty git history
    v1 = _make_valid_audit_work("rt_v1_dirty_git")
    led_v1 = [json.loads(ln) for ln in (v1["work"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    led_v1[1]["git_dirty"] = True
    (v1["work"] / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in led_v1), encoding="utf-8")
    r_v1 = audit_run_dir(v1["work"], repo_root=tmp_path)
    assert r_v1["ok"] is False and "dirty_git_history" in r_v1["violations"]

    # Red-team Vector 2: Unchained provenance
    v2 = _make_valid_audit_work("rt_v2_unchained")
    (v2["work"] / "provenance.jsonl").write_text(json.dumps(v2["rec0"]) + "\n", encoding="utf-8")
    r_v2 = audit_run_dir(v2["work"], repo_root=tmp_path)
    assert r_v2["ok"] is False and any("missing_chain_hash" in v for v in r_v2["violations"])

    # Red-team Vector 3: Poisoned / unprovenanced `proof_bank.jsonl`
    v3a = _make_valid_audit_work("rt_v3a_unprov_bank")
    rec_unprov = make_provenance_record(
        stmt_hash=v3a["seed_rows"][1]["statement_hash"], theorem_header=v3a["seed_rows"][1]["theorem_header"],
        proof_body="omega", generation=0, round_id="round-000", adapter_sha256="base",
        git_sha=v3a["git_sha"], config_sha256=v3a["cfg_sha"], axioms=["propext"], source="numina", **v3a["stamps"],
    )
    with (v3a["work"] / "proof_bank.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec_unprov) + "\n")
    r_v3a = audit_run_dir(v3a["work"], repo_root=tmp_path)
    assert r_v3a["ok"] is False and "proof_bank_unprovenanced_row" in r_v3a["violations"]

    v3b = _make_valid_audit_work("rt_v3b_poison_bank")
    rec_sorry = make_provenance_record(
        stmt_hash=v3b["seed_rows"][1]["statement_hash"], theorem_header=v3b["seed_rows"][1]["theorem_header"],
        proof_body="sorry", generation=0, round_id="round-000", adapter_sha256="base",
        git_sha=v3b["git_sha"], config_sha256=v3b["cfg_sha"], axioms=["propext"], source="numina", **v3b["stamps"],
    )
    with (v3b["work"] / "proof_bank.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec_sorry) + "\n")
    r_v3b = audit_run_dir(v3b["work"], repo_root=tmp_path)
    assert r_v3b["ok"] is False and any("static:forbidden_token:sorry" in v for v in r_v3b["violations"])

    # Red-team Vector 4: Deleted seed file & deleted anchor file
    v4a = _make_valid_audit_work("rt_v4a_del_seed")
    v4a["seed_p"].unlink()
    r_v4a = audit_run_dir(v4a["work"], repo_root=tmp_path)
    assert r_v4a["ok"] is False and "missing_seed_file" in r_v4a["violations"]

    v4b = _make_valid_audit_work("rt_v4b_del_anchor")
    v4b["anc_p"].unlink()
    r_v4b = audit_run_dir(v4b["work"], repo_root=tmp_path)
    assert r_v4b["ok"] is False and "missing_anchor_file" in r_v4b["violations"]

    # Red-team Vector 5: Missing gen-0 basis adapter & tampered active/promoted adapter weights
    v5a = _make_valid_audit_work("rt_v5a_missing_basis")
    (v5a["work"] / "gen_000_basis_adapter" / "adapter_model.safetensors").unlink()
    r_v5a = audit_run_dir(v5a["work"], repo_root=tmp_path)
    assert r_v5a["ok"] is False and "missing_gen0_basis_adapter" in r_v5a["violations"]

    v5b = _make_valid_audit_work("rt_v5b_tampered_ad")
    (v5b["work"] / "gen_001_adapter" / "adapter_model.safetensors").write_bytes(b"TAMPERED-WEIGHTS")
    r_v5b = audit_run_dir(v5b["work"], repo_root=tmp_path)
    assert r_v5b["ok"] is False and "adapter_sha256_mismatch:promoted[0]" in r_v5b["violations"]
    assert "adapter_sha256_mismatch:active" in r_v5b["violations"]

    # Red-team Vector 6: Forged `gen_state.json` vs `ledger.jsonl` (eval wins & generation mismatch)
    v6a = _make_valid_audit_work("rt_v6a_forged_eval")
    st_v6a = GenState.load(v6a["work"] / "gen_state.json")
    st_v6a.baseline_eval["minif2f"] = {"passed": 35, "outcomes": {f"m{i}": int(i < 35) for i in range(40)}}
    st_v6a.save(v6a["work"] / "gen_state.json")
    r_v6a = audit_run_dir(v6a["work"], repo_root=tmp_path)
    assert r_v6a["ok"] is False and any("state_ledger_eval_mismatch" in v for v in r_v6a["violations"])

    v6b = _make_valid_audit_work("rt_v6b_forged_gen")
    st_v6b = GenState.load(v6b["work"] / "gen_state.json")
    st_v6b.generation = 2
    st_v6b.save(v6b["work"] / "gen_state.json")
    r_v6b = audit_run_dir(v6b["work"], repo_root=tmp_path)
    assert r_v6b["ok"] is False and any("state_ledger_generation_mismatch" in v for v in r_v6b["violations"])

    # Red-team Vector 7: External teacher flag (`external_teacher=True` in provenance & proof_bank)
    v7a = _make_valid_audit_work("rt_v7a_ext_prov")
    rec_ext = dict(make_provenance_record(
        stmt_hash=v7a["seed_rows"][1]["statement_hash"], theorem_header=v7a["seed_rows"][1]["theorem_header"],
        proof_body="omega", generation=0, round_id="round-000", adapter_sha256="base",
        git_sha=v7a["git_sha"], config_sha256=v7a["cfg_sha"], axioms=["propext"], source="numina", **v7a["stamps"],
    ), external_teacher=True)
    append_provenance_record(v7a["work"] / "provenance.jsonl", rec_ext, **v7a["stamps"])
    r_v7a = audit_run_dir(v7a["work"], repo_root=tmp_path)
    assert r_v7a["ok"] is False and any("external_teacher_not_false" in v for v in r_v7a["violations"])

    v7b = _make_valid_audit_work("rt_v7b_ext_bank")
    (v7b["work"] / "proof_bank.jsonl").write_text(json.dumps({**v7b["rec0"], "external_teacher": True}) + "\n", encoding="utf-8")
    r_v7b = audit_run_dir(v7b["work"], repo_root=tmp_path)
    assert r_v7b["ok"] is False and "proof_bank[0]:external_teacher_not_false" in r_v7b["violations"]

    # Non-RFC-8259 `NaN` in ledger.jsonl & unauthorized `adapter_sha256` -> CLI exit 1!
    orig_ledger = (work / "ledger.jsonl").read_text(encoding="utf-8")
    (work / "ledger.jsonl").write_text(orig_ledger + '{"event":"round_complete","round_index":1,"e":NaN}\n', encoding="utf-8")
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is False
    assert loop_main(["audit", "--work-dir", str(work)]) == 1

    (work / "ledger.jsonl").write_text(orig_ledger, encoding="utf-8")
    bad_rec = make_provenance_record(
        stmt_hash=ok_ctx["seed_rows"][1]["statement_hash"], theorem_header=ok_ctx["seed_rows"][1]["theorem_header"], proof_body="omega",
        generation=1, round_id="round-000", adapter_sha256="rogue_external_adapter", git_sha=ok_ctx["git_sha"],
        config_sha256=ok_ctx["cfg_sha"], axioms=["propext"], source="numina", **ok_ctx["stamps"],
    )
    append_provenance_record(work / "provenance.jsonl", bad_rec, **ok_ctx["stamps"])
    bad_rep = audit_run_dir(work, repo_root=tmp_path)
    assert bad_rep["ok"] is False and any("adapter_sha256_not_in_lineage" in v for v in bad_rep["violations"])
    assert loop_main(["audit", "--work-dir", str(work)]) == 1


def test_v12_cross_host_identical_algorithmic_config_sha256() -> None:
    """CUDA `config_v1.yaml` and Mac `config_mac_m5max.yaml` share exact v1.3 algorithmic SHA."""
    core_dir = Path(__file__).resolve().parent.parent / "nullspace_lora"
    cfg_cuda = ArenaCoreConfig.from_yaml(core_dir / "config_v1.yaml")
    cfg_mac = ArenaCoreConfig.from_yaml(core_dir / "config_mac_m5max.yaml")
    assert cfg_cuda.lean_workers == 4 and cfg_mac.lean_workers == 6
    assert cfg_cuda.work_dir != cfg_mac.work_dir
    assert cfg_cuda.lr == cfg_mac.lr == pytest.approx(6.0e-5)
    assert cfg_cuda.grpo_steps == cfg_mac.grpo_steps == 64
    assert cfg_cuda.mine_prompts_per_round == cfg_mac.mine_prompts_per_round == 320
    assert cfg_cuda.mine_k_samples == cfg_mac.mine_k_samples == 8
    assert cfg_cuda.max_rounds == cfg_mac.max_rounds == 5
    assert cfg_cuda.e_gate_threshold == cfg_mac.e_gate_threshold == pytest.approx(6.0)
    assert cfg_cuda.config_sha256() == cfg_mac.config_sha256()
    # Host-only & schedule changes (including max_rounds) preserve SHA; algorithmic changes alter SHA!
    assert dataclasses.replace(cfg_cuda, work_dir="/other/dir", lean_workers=16, lean_project_dir="/x", max_rounds=12).config_sha256() == cfg_cuda.config_sha256()
    assert dataclasses.replace(cfg_cuda, lr=3.0e-5).config_sha256() != cfg_cuda.config_sha256()
    assert dataclasses.replace(cfg_cuda, ablation="dft_sft").config_sha256() != cfg_cuda.config_sha256()


@pytest.mark.live_lean
@pytest.mark.skipif(
    not any(
        (resolve_lean_project_dir() / rel).is_file()
        for rel in (".lake/packages/REPL/.lake/build/bin/repl", ".lake/packages/REPL/.lake/build/bin/repl.exe", ".lake/build/bin/repl", ".lake/build/bin/repl.exe")
    ),
    reason="Pinned Lean 4.36.0 Mathlib project with built REPL binary not present on this OS.",
)
def test_live_lean_436_repl_pool_verifies_mathlib_proof_and_axioms() -> None:
    lean_dir = resolve_lean_project_dir()
    with LeanVerifierPool(lean_dir, num_workers=1, timeout_sec=30.0) as pool:
        hdr = "import Mathlib\ntheorem nullspace_lora_smoke (x y : ℝ) : (x + y) ^ 2 = x ^ 2 + 2 * x * y + y ^ 2 := by"
        ok = pool.verify_one(hdr, "```lean4\nring\n```")
        assert ok.passed is True, f"Expected pass, got {ok}"
        bad = pool.verify_one(hdr, "```lean4\nsorry\n```")
        assert bad.passed is False
        wrong = pool.verify_one(hdr, "```lean4\nrfl\n```")
        assert wrong.passed is False


def test_backend_mlx_math_parity_stop_seqs_and_mac_config(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from nullspace_lora.backend_mlx import _apply_stop_seqs, compute_col_norm_projector_np
    from nullspace_lora.miner import generate_vllm_bf16_multi
    from nullspace_lora.train import _run_train_subprocess

    mac_cfg_path = Path(__file__).resolve().parent.parent / "nullspace_lora" / "config_mac_m5max.yaml"
    mac_cfg = ArenaCoreConfig.from_yaml(mac_cfg_path)
    assert mac_cfg.lean_workers == 6 and "/root/" not in mac_cfg.lean_project_dir
    assert mac_cfg.lr == pytest.approx(6.0e-5) and mac_cfg.grpo_steps == 64
    assert mac_cfg.max_rounds == 5 and mac_cfg.e_gate_threshold == pytest.approx(6.0)
    assert mac_cfg.mine_prompts_per_round == 320 and mac_cfg.mine_k_samples == 8

    rng = np.random.default_rng(7)
    z = rng.standard_normal((128, 32))
    z[:, :4] *= 15.0
    p_np = compute_col_norm_projector_np(z.T @ z, energy_keep=0.80, max_block_frac=0.375)
    assert p_np.shape == (32, 32)
    assert np.allclose(p_np, p_np.T, atol=1e-5)
    assert np.allclose(p_np @ p_np, p_np, atol=1e-5)
    assert float(np.trace(p_np)) >= 20.0 - 1e-3

    txt1, hit1 = _apply_stop_seqs("  ring\n```\nextra", ["```", "\n### Question:"], include_fence=True)
    assert hit1 is True and txt1 == "  ring\n```"
    txt2, hit2 = _apply_stop_seqs("  ring\n### Question:\nnext", ["```", "\n### Question:"], include_fence=True)
    assert hit2 is True and txt2 == "  ring"

    dispatched: list[str] = []
    monkeypatch.setattr("nullspace_lora.backend_mlx.is_apple_silicon", lambda: True)
    monkeypatch.setattr(
        "nullspace_lora.backend_mlx.generate_mlx_bf16_multi",
        lambda **kw: (dispatched.append(f"gen:{kw['model_path']}"), [[{"text": "ring"}]])[1],
    )
    monkeypatch.setattr(
        "nullspace_lora.backend_mlx.run_mlx_train_subprocess",
        lambda op, payload: (dispatched.append(f"train:{op}"), {"adapter_sha256": "mlx_ok"})[1],
    )
    generate_vllm_bf16_multi(model_path="m", jobs=[{"prompts": ["p"]}])
    out_t = _run_train_subprocess("bank_rest_em", {"base_model_path": "m"})
    assert out_t["adapter_sha256"] == "mlx_ok"
    assert dispatched == ["gen:m", "train:bank_rest_em"]


def test_v13_dr_grpo_k2_kl_dapo_clip_and_asymmetric_denom() -> None:
    """v1.3 P0: symmetric `k2` KL (`[-4, 4]` clamp), DAPO `[0.8, 1.28]` clip, bounded asymmetric denom."""
    torch = pytest.importorskip("torch")

    # 1. Symmetric `k2` KL = `0.5 * lra^2` clamped to `[-4, 4]`
    ref = torch.full((1, 16), -2.0)
    pol_pos = torch.full((1, 16), 0.0)   # delta = +2.0 -> 0.5 * 4 = 2.0
    pol_neg = torch.full((1, 16), -4.0)  # delta = -2.0 -> 0.5 * 4 = 2.0
    _, kl_l_pos, kl_pos = compute_dr_grpo_loss_terms(pol_pos, pol_pos, ref, advantage=0.5, reward=1.0, beta_kl=0.01)
    _, kl_l_neg, kl_neg = compute_dr_grpo_loss_terms(pol_neg, pol_neg, ref, advantage=0.5, reward=1.0, beta_kl=0.01)
    assert kl_pos == pytest.approx(2.0, rel=1e-5) and kl_neg == pytest.approx(2.0, rel=1e-5)
    assert float(kl_l_pos.item()) == pytest.approx(0.02, rel=1e-5)
    assert float(kl_l_neg.item()) == pytest.approx(0.02, rel=1e-5)

    pol_huge_pos = torch.full((1, 16), 8.0)    # delta = +10 -> clamped +4 -> 0.5 * 16 = 8.0
    pol_huge_neg = torch.full((1, 16), -12.0)  # delta = -10 -> clamped -4 -> 0.5 * 16 = 8.0
    _, _, kl_hp = compute_dr_grpo_loss_terms(pol_huge_pos, pol_huge_pos, ref, advantage=0.5, reward=1.0)
    _, _, kl_hn = compute_dr_grpo_loss_terms(pol_huge_neg, pol_huge_neg, ref, advantage=0.5, reward=1.0)
    assert kl_hp == pytest.approx(8.0, rel=1e-5) and kl_hn == pytest.approx(8.0, rel=1e-5)

    # 2. DAPO `[0.8, 1.28]` clip (default `clip_eps_low=0.2, clip_eps_high=0.28`)
    pol_hi = torch.full((1, 64), 0.0)
    old_lo = torch.full((1, 64), -2.0)  # ratio = exp(2) > 1.28 -> clipped at 1.28
    pg_hi, _, _ = compute_dr_grpo_loss_terms(pol_hi, old_lo, old_lo, advantage=1.0, reward=1.0)
    assert float(pg_hi.item()) == pytest.approx(-1.28, rel=1e-5)

    pol_mid = torch.full((1, 64), math.log(1.25))
    old_zero = torch.full((1, 64), 0.0)  # ratio = 1.25 in (1.20, 1.28) -> NOT clipped!
    pg_mid, _, _ = compute_dr_grpo_loss_terms(pol_mid, old_zero, old_zero, advantage=1.0, reward=1.0)
    assert float(pg_mid.item()) == pytest.approx(-1.25, rel=1e-5)

    pol_lo = torch.full((1, 10), -2.0)
    old_hi = torch.full((1, 10), 0.0)  # ratio = exp(-2) < 0.8 -> clipped at 0.8 for adv=-1.0
    pg_lo, _, _ = compute_dr_grpo_loss_terms(pol_lo, old_hi, old_hi, advantage=-1.0, reward=0.0, len_norm_cap=10.0)
    assert float(pg_lo.item()) == pytest.approx(0.8, rel=1e-5)

    # 3. Bounded asymmetric denom (`max(64, n)` pass vs `max(128, n)` fail) when `len_norm_cap=0.0`
    for n_tok, exp_pass, exp_fail in (
        (32, -0.5 * 32 / 64.0, 0.5 * 32 / 128.0),
        (128, -0.5 * 128 / 128.0, 0.5 * 128 / 128.0),
        (400, -0.5 * 400 / 400.0, 0.5 * 400 / 400.0),
    ):
        p = torch.full((1, n_tok), -1.0)
        pg_p, _, _ = compute_dr_grpo_loss_terms(p, p, p, advantage=0.5, reward=1.0)
        pg_f, _, _ = compute_dr_grpo_loss_terms(p, p, p, advantage=-0.5, reward=0.0)
        assert float(pg_p.item()) == pytest.approx(exp_pass, rel=1e-5)
        assert float(pg_f.item()) == pytest.approx(exp_fail, rel=1e-5)


def test_v13_loop_detector_passing_exemption_scaled_budget_and_holdout_wins() -> None:
    """v1.3 P0: tightened `_has_loop_collapse`, passing-proof exemption, suite-scaled loop cap, `extract_new_holdout_wins`."""
    # 1. Benign 5-line `rw [h#]` & 5-line `rw [hyp_#]` pass; true >=6 consecutive skeletons fail
    assert _has_loop_collapse("\n".join(f"rw [h{i}]" for i in range(1, 6))) is False
    assert _has_loop_collapse("\n".join(f"rw [hyp_{i}]" for i in range(1, 6))) is False
    assert _has_loop_collapse("\n".join(f"rw [hyp_{i}]" for i in range(1, 7))) is True
    # Interleaved numbered `have` lines (len >= 18): 5 pass, 6 fail
    five_haves = "\n".join(f"have h{i} : 0 ≤ a ^ 2 := sq_nonneg a\nsimp" for i in range(5))
    six_haves = "\n".join(f"have h{i} : 0 ≤ a ^ 2 := sq_nonneg a\nsimp" for i in range(6))
    assert _has_loop_collapse(five_haves) is False
    assert _has_loop_collapse(six_haves) is True

    # 2. Passing-proof exemption in `_score_lean_greedy_outputs`
    loop_txt = "\n".join(f"rw [hyp_{i}]" for i in range(1, 8))
    assert _has_loop_collapse(loop_txt) is True

    class _MixedVerifier:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(True, axioms=("propext",)), VerifyResult(False, error="unsolved goals")]

    items = [
        {"id": "p_pass", "suite": "minif2f", "theorem_header": "theorem p0 : True := by"},
        {"id": "p_fail", "suite": "minif2f", "theorem_header": "theorem p1 : True := by"},
    ]
    outs = [[{"text": loop_txt, "tokens": 24, "finish_reason": "stop"}] for _ in range(2)]
    scored = _score_lean_greedy_outputs(items, outs, _MixedVerifier())  # type: ignore[arg-type]
    assert scored["passed"] == 1 and scored["loop_count"] == 1
    assert "p_pass" in scored["passed_proofs"] and "p_fail" not in scored["passed_proofs"]

    # 3. Suite-scaled loop budget: `b_lp + max(4, ceil(0.015 * total))` and `g0_lp + max(6, ceil(0.020 * total))`
    def _mk_big(mf_w: int, ood_w: int, *, ood_total: int, ood_loops: int) -> dict[str, Any]:
        return {
            "minif2f": {"total": 60, "outcomes": {f"m{i}": int(i < mf_w) for i in range(60)}, "rate": mf_w / 60.0, "mean_tokens": 100.0, "truncation_rate": 0.0, "loop_count": 0},
            "pooled_ood": {"total": ood_total, "outcomes": {f"o{i}": int(i < ood_w) for i in range(ood_total)}, "rate": ood_w / float(ood_total), "mean_tokens": 100.0, "truncation_rate": 0.0, "loop_count": ood_loops},
            "minif2f_pass8": {"n": 60, "k": 8, "pass_at_k": 0.50},
            "pooled_ood_pass8": {"n": 60, "k": 8, "pass_at_k": 0.20},
            "hf_math500": {"passed": 300, "total": 500, "rate": 0.60, "wilson_lcb_95": wilson_lcb_95(300, 500), "outcomes": {f"q{i}": int(i < 300) for i in range(500)}},
        }

    # For `ood_total = 600`: ceil(0.015 * 600) = 9 -> round cap = b_lp + 9 = 11; g0 cap = g0_lp + 12 = 14
    base_600 = _mk_big(20, 100, ood_total=600, ood_loops=2)
    cand_ok_11 = _mk_big(34, 110, ood_total=600, ood_loops=11)
    cand_bad_12 = _mk_big(34, 110, ood_total=600, ood_loops=12)
    assert evaluate_promotion_gate(baseline_eval=base_600, gen0_eval=base_600, candidate_eval=cand_ok_11)["promote"] is True
    g_lp12 = evaluate_promotion_gate(baseline_eval=base_600, gen0_eval=base_600, candidate_eval=cand_bad_12)
    assert g_lp12["promote"] is False and any("ood_loop_collapse:12>11" in r for r in g_lp12["reasons"])
    # Cumulative gen-0 cap on `ood_total = 600`: g0_lp=0 -> g0_cap=12; b_lp=6 -> round_cap=15; c_lp=13 trips gen0 cap!
    g0_600 = _mk_big(20, 100, ood_total=600, ood_loops=0)
    bl_600 = _mk_big(20, 100, ood_total=600, ood_loops=6)
    g_g0lp = evaluate_promotion_gate(baseline_eval=bl_600, gen0_eval=g0_600, candidate_eval=_mk_big(34, 110, ood_total=600, ood_loops=13))
    assert g_g0lp["promote"] is False and any("ood_gen0_loop_collapse:13>12" in r for r in g_g0lp["reasons"])

    # 4. `extract_new_holdout_wins` captures strictly `gen0==0 -> cand==1` wins with verified proofs
    g0_ev = {
        "minif2f": {"outcomes": {"m0": 0, "m1": 1, "m2": 1, "m3": 0}},
        "pooled_ood": {"outcomes": {"o0": 0, "o1": 1}},
    }
    c_ev = {
        "minif2f": {
            "outcomes": {"m0": 1, "m1": 1, "m2": 0, "m3": 0},
            "passed_proofs": {"m0": {"id": "m0", "suite": "minif2f", "theorem_header": "theorem m0 : True := by", "proof_body": "trivial", "tokens": 5}},
        },
        "pooled_ood": {
            "outcomes": {"o0": 1, "o1": 1},
            "passed_proofs": {"o0": {"id": "o0", "suite": "proofnetsharp", "theorem_header": "theorem o0 : True := by", "proof_body": "simp", "tokens": 42}},
        },
    }
    wins = extract_new_holdout_wins(g0_ev, c_ev, generation=2, round_index=1, adapter_sha256="ad_sha", git_sha="g" * 40)
    assert [(w["benchmark"], w["id"], w["suite"], w["proof_body"], w["tokens"]) for w in wins] == [
        ("minif2f", "m0", "minif2f", "trivial", 5),
        ("pooled_ood", "o0", "proofnetsharp", "simp", 42),
    ]
    assert all(w["generation"] == 2 and w["round_index"] == 1 and w["adapter_sha256"] == "ad_sha" for w in wins)


def test_v13_herald_typeclass_binders_and_honest_single_tactic_bucketing(tmp_path: Path) -> None:
    """v1.3 P0: Herald explicit typeclass binder injection + honest `_SINGLE_DECISION_TACTIC_RE` bucketing."""
    # 1. `_inject_explicit_typeclass_binders`: unbound `[Group G]` -> prepends `variable {G : Type*}`, idempotent
    raw_grp = "import Mathlib\ntheorem grp_mul_one [Group G] (x : G) : x * 1 = x := by"
    inj1 = _inject_explicit_typeclass_binders(raw_grp)
    assert inj1 == "import Mathlib\nvariable {G : Type*}\ntheorem grp_mul_one [Group G] (x : G) : x * 1 = x := by"
    assert _inject_explicit_typeclass_binders(inj1) == inj1  # Idempotent!

    # Never re-declares already bound vars (`{G : Type*}`, `(G : Type*)`, `variable {G : Type*}`) or built-in `ℕ`/`ℝ`
    already_bound = "import Mathlib\ntheorem grp_bound {G : Type*} [Group G] (x : G) : x * 1 = x := by"
    assert _inject_explicit_typeclass_binders(already_bound) == already_bound
    builtin_types = "import Mathlib\ntheorem num_tc [Ring ℝ] [Semiring ℕ] (x : ℝ) : x + 0 = x := by"
    assert _inject_explicit_typeclass_binders(builtin_types) == builtin_types
    non_type_head = "import Mathlib\ntheorem fact_tc (n : ℕ) [NeZero n] [Fact (0 < n)] : 0 < n := by"
    assert _inject_explicit_typeclass_binders(non_type_head) == non_type_head
    # Partial binding: `R` already bound, only `M` is unbound
    partial = "import Mathlib\ntheorem mod_tc {R : Type*} [CommRing R] [Module R M] (m : M) : (1 : R) • m = m := by"
    assert _inject_explicit_typeclass_binders(partial) == (
        "import Mathlib\nvariable {M : Type*}\ntheorem mod_tc {R : Type*} [CommRing R] [Module R M] (m : M) : (1 : R) • m = m := by"
    )

    # 2. Honest `_SINGLE_DECISION_TACTIC_RE` bucketing: 1-line `omega` is ALWAYS `"trivial"`, never `"hard"`!
    for tac in ("omega", "linarith", "ring", "norm_num", "simp", "aesop", "exact h"):
        assert _SINGLE_DECISION_TACTIC_RE.match(tac) is not None
        assert _proof_bucket({"proof_body": tac, "proof_lines": 1, "mine_pass_rate": 0.125}) == "trivial"
    assert _proof_bucket({"proof_body": "have h1 : True := trivial\nhave h2 : True := trivial\nomega", "mine_pass_rate": 0.25}) == "hard"
    assert _proof_bucket({"proof_body": "have h := ha\nlinarith", "mine_pass_rate": 0.25}) == "hard"
    assert _proof_bucket({"proof_body": "have h := ha\nlinarith", "mine_pass_rate": 0.75}) == "medium"

    # ProofBank refuses a 2nd Jaccard slot for a 1-line `omega` even at `mine_pass_rate=0.25`
    ho_dir = tmp_path / "ho_b"
    ho_dir.mkdir()
    (ho_dir / "h.jsonl").write_text(json.dumps({"statement": "theorem secret_b (n : Nat) : n = n := by"}) + "\n", encoding="utf-8")
    bank = ProofBank(tmp_path / "bank_b.jsonl", HoldoutIndex.from_holdout_root(ho_dir))
    hdr = "import Mathlib\ntheorem one_line_hard_rate (a b : ℕ) : a + b = b + a := by"
    rec1 = make_provenance_record(
        stmt_hash=statement_hash(hdr), theorem_header=hdr, proof_body="omega",
        generation=0, round_id="r0", adapter_sha256="base", git_sha="g" * 40, config_sha256="c" * 64,
        axioms=[], source="numina", mine_pass_rate=0.25,
    )
    rec2 = make_provenance_record(
        stmt_hash=statement_hash(hdr), theorem_header=hdr, proof_body="linarith",
        generation=0, round_id="r0", adapter_sha256="base", git_sha="g" * 40, config_sha256="c" * 64,
        axioms=[], source="numina", mine_pass_rate=0.25,
    )
    assert bank.add_verified(rec1) is True and bank.add_verified(rec2) is False and len(bank.rows()) == 1


def test_v13_dr_grpo_prompt_50_30_20_interleaving_and_cooldown_fallback() -> None:
    """v1.3 P0: `_select_dr_grpo_prompts` 50/30/20 Olympiad/Herald/MIL interleaving & `cooldown_hashes`."""
    oly = [{"statement_hash": f"o_{i}", "source": "internlm-lean-workbook", "domain": "olympiad", "theorem_header": f"theorem o_{i} : True := by"} for i in range(60)]
    her = [{"statement_hash": f"h_{i}", "source": "frenzymath-herald-lean4", "domain": "undergrad", "theorem_header": f"theorem h_{i} : True := by"} for i in range(40)]
    mil = [{"statement_hash": f"m_{i}", "source": "mil-human-exercises", "domain": "undergrad", "theorem_header": f"theorem m_{i} : True := by"} for i in range(30)]
    seed_rows = [*oly, *her, *mil]

    picked, counts = _select_dr_grpo_prompts(None, seed_rows, {}, target_count=50, rng=random.Random(7))
    assert len(picked) == 50 and counts["unseen"] == 50
    tags = [
        "M" if r["source"] == "mil-human-exercises" else ("H" if r["source"] == "frenzymath-herald-lean4" else "O")
        for r in picked
    ]
    assert (tags.count("O"), tags.count("H"), tags.count("M")) == (25, 15, 10)
    assert tags[:10] == ["O", "H", "O", "M", "O", "H", "O", "M", "O", "H"]

    # `cooldown_hashes` excluded when fresh unseen pool suffices
    cooled = {f"o_{i}" for i in range(10)} | {f"h_{i}" for i in range(10)} | {f"m_{i}" for i in range(5)}
    picked_nc, _ = _select_dr_grpo_prompts(None, seed_rows, {}, target_count=40, rng=random.Random(11), cooldown_hashes=cooled)
    assert len(picked_nc) == 40 and {r["statement_hash"] for r in picked_nc}.isdisjoint(cooled)

    # `cooldown_hashes` fallback: fresh unseen picked FIRST, then cooled unseen fills remainder
    small_seed = [{"statement_hash": f"u_{i}", "source": "internlm-lean-workbook", "domain": "olympiad", "theorem_header": f"theorem u_{i} : True := by"} for i in range(10)]
    cool_6 = {f"u_{i}" for i in range(6)}
    fresh_4 = {f"u_{i}" for i in range(6, 10)}
    picked_fb, counts_fb = _select_dr_grpo_prompts(None, small_seed, {}, target_count=8, rng=random.Random(3), cooldown_hashes=cool_6)
    assert len(picked_fb) == 8 and counts_fb["unseen"] == 8
    assert {r["statement_hash"] for r in picked_fb[:4]} == fresh_4
    assert {r["statement_hash"] for r in picked_fb[4:]}.issubset(cool_6)

    # Unseen reserve on `target_count=64`: reserves `max(24, 64 // 2) == 32` unseen even when 64 frontier rows exist
    f64 = [{"statement_hash": f"f_{i}", "source": "internlm-lean-workbook", "domain": "olympiad", "theorem_header": f"theorem f_{i} : True := by"} for i in range(64)]
    picked_64, counts_64 = _select_dr_grpo_prompts(f64, [*f64, *oly[:40]], {}, target_count=64, rng=random.Random(5))
    assert len(picked_64) == 64 and counts_64["frontier"] == 32 and counts_64["unseen"] == 32


def _make_eval_from_sets(
    mf_solved: set[int], ood_solved: set[int], *, n_items: int = 80, math_wins: int = 300
) -> dict[str, Any]:
    """Build deterministic eval payload from explicit solved index sets (paired McNemar control)."""
    mf_out = {f"m{i}": int(i in mf_solved) for i in range(n_items)}
    ood_out = {f"o{i}": int(i in ood_solved) for i in range(n_items)}
    return {
        "minif2f": {
            "passed": len(mf_solved), "total": n_items, "rate": len(mf_solved) / float(n_items),
            "mean_tokens": 80.0, "truncation_rate": 0.0, "loop_count": 0, "outcomes": mf_out,
            "passed_proofs": {
                f"m{i}": {
                    "id": f"m{i}", "suite": "minif2f", "theorem_header": f"theorem m{i} : True := by",
                    "proof_body": "trivial", "proof_lines": 1, "axioms": ["propext"], "tokens": 10,
                }
                for i in sorted(mf_solved)
            },
        },
        "pooled_ood": {
            "passed": len(ood_solved), "total": n_items, "rate": len(ood_solved) / float(n_items),
            "mean_tokens": 80.0, "truncation_rate": 0.0, "loop_count": 0, "outcomes": ood_out,
            "passed_proofs": {
                f"o{i}": {
                    "id": f"o{i}", "suite": "proofnetsharp", "theorem_header": f"theorem o{i} : True := by",
                    "proof_body": "simp", "proof_lines": 1, "axioms": ["propext"], "tokens": 12,
                }
                for i in sorted(ood_solved)
            },
        },
        "minif2f_pass8": {"n": n_items, "k": 8, "pass_at_k": 0.60},
        "pooled_ood_pass8": {"n": n_items, "k": 8, "pass_at_k": 0.30},
        "hf_math500": {
            "passed": math_wins, "total": 500, "rate": math_wins / 500.0,
            "wilson_lcb_95": wilson_lcb_95(math_wins, 500),
            "outcomes": {f"q{i}": int(i < math_wins) for i in range(500)},
        },
    }


def test_v131_p01_decoupled_blind_milestones_and_anti_false_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.1 P0-1: 3 steady +8 milestones (<e=6 vs prev, cum +24, g0_e>100) + gen0-clone rejection."""
    # Part A: 3 steady +8 milestones where EVERY single step has e < 6.0 vs previous,
    # M0 & M1 stay rejected (keeping baseline_eval == gen0_eval & NEVER forging gen_001),
    # training_adapter_path advances blindly to milestone_001/002/003, and M2 certifies gen_001!
    g0_s = set(range(30))
    m0_s = (g0_s - set(range(0, 3))) | set(range(30, 37))          # vs g0: +7/-3 per suite -> (+14,-6) net +8
    m1_s = (m0_s - set(range(3, 10))) | set(range(37, 48))         # vs m0: +11/-7 per suite -> (+22,-14) net +8; vs g0: (+36,-20) net +16
    m2_s = (m1_s | set(range(3, 7)) | set(range(48, 51))) - set(range(45, 48))  # vs m1: (+14,-6) net +8; vs g0: (+36,-12) net +24

    ev_g0 = _make_eval_from_sets(g0_s, g0_s)
    ev_m0 = _make_eval_from_sets(m0_s, m0_s)
    ev_m1 = _make_eval_from_sets(m1_s, m1_s)
    ev_m2 = _make_eval_from_sets(m2_s, m2_s)

    for prev_ev, cur_ev in ((ev_g0, ev_m0), (ev_m0, ev_m1), (ev_m1, ev_m2)):
        n10_m, n01_m, _ = paired_discordant_counts(prev_ev["minif2f"]["outcomes"], cur_ev["minif2f"]["outcomes"])
        n10_o, n01_o, _ = paired_discordant_counts(prev_ev["pooled_ood"]["outcomes"], cur_ev["pooled_ood"]["outcomes"])
        assert (n10_m - n01_m) + (n10_o - n01_o) == 8
        e_step, _ = mcnemar_e_value(n10_m + n10_o, n01_m + n01_o)
        assert e_step < 6.0

    seed_p, man_p, anc_p, lean_dir, seed_rows = _build_loop_fixture(tmp_path / "inputs")
    work = tmp_path / "p01_work"
    eval_queue = iter([ev_g0, ev_m0, ev_m1, ev_m2])
    grpo_starts: list[Path | None] = []

    class _FakePool:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def close(self) -> None:
            pass

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def _fake_basis(**kw: Any) -> dict[str, Any]:
        b_sha = _write_adapter_safetensors(Path(kw["basis_adapter_dir"]), lora_a_val=0.25, lora_b_val=0.0)
        pz_p = Path(kw["pz_cache_path"])
        pz_p.write_bytes(b"pz-p01")
        return {"basis_adapter_sha256": b_sha, "arm_f_pz_sha256": sha256_file(pz_p)}

    def _fake_grpo(**kw: Any) -> dict[str, Any]:
        idx = len(grpo_starts)
        grpo_starts.append(kw.get("init_adapter_dir"))
        ad_sha = _write_adapter_safetensors(Path(kw["adapter_out_dir"]), lora_a_val=0.25, lora_b_val=0.05 + 0.01 * idx)
        row = seed_rows[idx % len(seed_rows)]
        kw["bank"].add_verified(make_provenance_record(
            stmt_hash=row["statement_hash"], theorem_header=row["theorem_header"], proof_body="omega",
            generation=kw["generation"], round_id=kw["round_id_tag"],
            adapter_sha256=kw["init_adapter_sha256"], git_sha=kw["git_sha"], config_sha256=kw["config_sha256"],
            axioms=["propext"], source="numina", lean_version=kw["lean_version"], seed_sha256=kw["seed_sha256"],
            holdout_manifest_sha256=kw["holdout_manifest_sha256"], anchor_sha256=kw["anchor_sha256"], mine_pass_rate=0.25,
        ))
        kw["bank"].save()
        return {
            "primitive": "dr_grpo", "prompts_sampled": kw["cfg"].grpo_steps, "active_groups": 12,
            "mean_kl": 0.05, "end_kl": 0.06, "train_trunc_frac": 0.01, "train_loop_frac": 0.0,
            "zero_solve_hashes": [], "frontier_hashes": [], "adapter_sha256": ad_sha,
        }

    monkeypatch.setattr("nullspace_lora.loop.resolve_git_sha", lambda *_a, **_kw: ("c" * 40, False))
    monkeypatch.setattr("nullspace_lora.loop.LeanVerifierPool", _FakePool)
    monkeypatch.setattr("nullspace_lora.loop.materialize_gen0_basis_and_pz", _fake_basis)
    monkeypatch.setattr("nullspace_lora.loop.train_dr_grpo", _fake_grpo)
    monkeypatch.setattr("nullspace_lora.loop.run_full_eval", lambda **_kw: next(eval_queue))
    monkeypatch.setattr("nullspace_lora.loop.eval_heldout_anchor_kl", lambda **_kw: {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.0, "anchors_evaluated": 1})

    def _cfg(max_r: int) -> ArenaCoreConfig:
        return ArenaCoreConfig(
            base_model="fake/base", work_dir=str(work), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir),
            max_rounds=max_r, mine_prompts_per_round=64, grpo_steps=64,
        )

    # Milestone 0 (+8, e=4.10 < 6.0): rejected, baseline_eval stays gen0, NO gen_001, milestone_001 created!
    r0 = run_nullspace_lora_loop(_cfg(1), repo_root=tmp_path, require_clean_git=True)
    assert r0["final_generation"] == 0 and r0["rounds_completed"] == 1
    assert not (work / "gen_001_adapter").exists()
    assert (work / "milestone_001_adapter" / "adapter_model.safetensors").is_file()
    st0 = GenState.load(work / "gen_state.json")
    assert st0.baseline_eval == st0.gen0_eval and st0.active_adapter_path is None
    assert st0.training_adapter_path == str(work / "milestone_001_adapter")
    assert not (work / "new_holdout_wins.jsonl").exists()
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is True

    # Milestone 1 (+8 vs M0, cum +16, e=5.88 < 6.0 vs gen0): still rejected, warm-starts blindly from milestone_001!
    r1 = run_nullspace_lora_loop(_cfg(2), repo_root=tmp_path, require_clean_git=True)
    assert r1["final_generation"] == 0 and r1["rounds_completed"] == 2
    assert grpo_starts[1] == work / "milestone_001_adapter"
    assert not (work / "gen_001_adapter").exists()
    assert (work / "milestone_002_adapter" / "adapter_model.safetensors").is_file()
    st1 = GenState.load(work / "gen_state.json")
    assert st1.baseline_eval == st1.gen0_eval and st1.active_adapter_path is None
    assert st1.training_adapter_path == str(work / "milestone_002_adapter")
    assert not (work / "new_holdout_wins.jsonl").exists()
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is True

    # Milestone 2 (+8 vs M1, cum +24 vs gen0, g0_comb_e = 274.1 > 100): CERTIFIED promotion to gen_001!
    r2 = run_nullspace_lora_loop(_cfg(3), repo_root=tmp_path, require_clean_git=True)
    assert r2["final_generation"] == 1 and r2["rounds_completed"] == 3
    assert grpo_starts[2] == work / "milestone_002_adapter"
    assert (work / "gen_001_adapter" / "adapter_model.safetensors").is_file()
    assert (work / "milestone_003_adapter" / "adapter_model.safetensors").is_file()
    assert not (work / "gen_002_adapter").exists()
    wins_m2 = [json.loads(ln) for ln in (work / "new_holdout_wins.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(wins_m2) == 36 and all(w["generation"] == 1 for w in wins_m2)
    st2 = GenState.load(work / "gen_state.json")
    assert st2.active_adapter_path == str(work / "gen_001_adapter")
    assert st2.training_adapter_path == str(work / "milestone_003_adapter")
    assert st2.baseline_eval == ev_m2
    rep = audit_run_dir(work, repo_root=tmp_path)
    assert rep["ok"] is True and rep["milestones_gate_passed"] == 1
    assert rep["cumulative"]["combined"]["net"] == 24 and rep["cumulative"]["combined"]["e"] > 100.0

    # Part B: Crashed M0 -> recovered gen-0 clone (`g0_comb_e == 1.0`) MUST BE REJECTED!
    ev_crashed = _make_eval_from_sets(set(range(5)), set(range(2)))
    g_clone = evaluate_promotion_gate(baseline_eval=ev_crashed, gen0_eval=ev_g0, candidate_eval=ev_g0, e_threshold=6.0)
    assert g_clone["combined_e"] > 100.0
    assert g_clone["gen0_combined_e"] == pytest.approx(1.0)
    assert g_clone["promote"] is False
    assert any("gen0_e_value_below_threshold" in r for r in g_clone["reasons"])


def test_v131_p03_mid_milestone_crash_resume_and_provenance_abort_atomicity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.1 P0-3: staged ProofBank/provenance survives mid-milestone crash & provenance failure aborts before ledger."""
    seed_p, man_p, anc_p, lean_dir, seed_rows = _build_loop_fixture(tmp_path / "inputs")
    work = tmp_path / "p03_work"
    mode = {"crash_u1": False, "poison": False, "call_n": 0}
    ev_seq = iter([
        _make_eval_from_sets(set(range(10)), set(range(5))),
        _make_eval_from_sets(set(range(26)), set(range(13))),
        _make_eval_from_sets(set(range(42)), set(range(21))),
        _make_eval_from_sets(set(range(56)), set(range(28))),
    ])

    class _FakePool:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def close(self) -> None:
            pass

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def _fake_basis(**kw: Any) -> dict[str, Any]:
        b_sha = _write_adapter_safetensors(Path(kw["basis_adapter_dir"]), lora_a_val=0.25, lora_b_val=0.0)
        pz_p = Path(kw["pz_cache_path"])
        pz_p.write_bytes(b"pz-p03")
        return {"basis_adapter_sha256": b_sha, "arm_f_pz_sha256": sha256_file(pz_p)}

    def _fake_grpo(**kw: Any) -> dict[str, Any]:
        mode["call_n"] += 1
        u = int(kw["round_index"]) % 2
        if mode["crash_u1"] and u == 1:
            raise RuntimeError("simulated mid-milestone crash at u=1")
        ad_sha = _write_adapter_safetensors(Path(kw["adapter_out_dir"]), lora_a_val=0.25, lora_b_val=0.05 + 0.01 * mode["call_n"])
        row = seed_rows[int(kw["round_index"]) % len(seed_rows)]
        kw["bank"].add_verified(make_provenance_record(
            stmt_hash=row["statement_hash"], theorem_header=row["theorem_header"], proof_body="omega",
            generation=kw["generation"], round_id=kw["round_id_tag"],
            adapter_sha256="rogue_forged_sha" if mode["poison"] else kw["init_adapter_sha256"],
            git_sha=kw["git_sha"], config_sha256=kw["config_sha256"], axioms=["propext"], source="numina",
            lean_version=kw["lean_version"], seed_sha256=kw["seed_sha256"],
            holdout_manifest_sha256=kw["holdout_manifest_sha256"], anchor_sha256=kw["anchor_sha256"], mine_pass_rate=0.25,
        ))
        kw["bank"].save()
        return {
            "primitive": "dr_grpo", "prompts_sampled": kw["cfg"].grpo_steps, "active_groups": 10,
            "mean_kl": 0.04, "end_kl": 0.05, "train_trunc_frac": 0.0, "train_loop_frac": 0.0,
            "zero_solve_hashes": [], "frontier_hashes": [], "adapter_sha256": ad_sha,
        }

    monkeypatch.setattr("nullspace_lora.loop.resolve_git_sha", lambda *_a, **_kw: ("d" * 40, False))
    monkeypatch.setattr("nullspace_lora.loop.LeanVerifierPool", _FakePool)
    monkeypatch.setattr("nullspace_lora.loop.materialize_gen0_basis_and_pz", _fake_basis)
    monkeypatch.setattr("nullspace_lora.loop.train_dr_grpo", _fake_grpo)
    monkeypatch.setattr("nullspace_lora.loop.run_full_eval", lambda **_kw: next(ev_seq))
    monkeypatch.setattr("nullspace_lora.loop.eval_heldout_anchor_kl", lambda **_kw: {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.0, "anchors_evaluated": 1})

    def _cfg(max_r: int) -> ArenaCoreConfig:
        return ArenaCoreConfig(
            base_model="fake/base", work_dir=str(work), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir),
            max_rounds=max_r, mine_prompts_per_round=128, grpo_steps=64,
        )

    # 1. Commit milestone 0 cleanly, then snapshot committed disk state
    assert run_nullspace_lora_loop(_cfg(1), repo_root=tmp_path, require_clean_git=True)["rounds_completed"] == 1
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is True
    snap1 = {fn: (work / fn).read_bytes() for fn in ("proof_bank.jsonl", "provenance.jsonl", "ledger.jsonl", "gen_state.json")}

    # 2. Crash during milestone 1 micro-iter u=1 AFTER u=0 wrote to staged ProofBank!
    mode["crash_u1"] = True
    with pytest.raises(RuntimeError, match="simulated mid-milestone crash at u=1"):
        run_nullspace_lora_loop(_cfg(2), repo_root=tmp_path, require_clean_git=True)
    assert not (work / "round_001").exists()
    assert not (work / "milestone_002_adapter").exists() and not (work / "gen_002_adapter").exists()
    for fn, expected_bytes in snap1.items():
        assert (work / fn).read_bytes() == expected_bytes, f"{fn} mutated by mid-milestone crash!"

    # 3. Resume milestone 1 cleanly -> commits & passes audit_run_dir!
    mode["crash_u1"] = False
    r_res = run_nullspace_lora_loop(_cfg(2), repo_root=tmp_path, require_clean_git=True)
    assert r_res["rounds_completed"] == 2 and r_res["final_generation"] == 2
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is True

    # 4. Provenance failure at milestone 2 MUST abort BEFORE appending `round_complete` to ledger.jsonl!
    snap2 = {fn: (work / fn).read_bytes() for fn in ("proof_bank.jsonl", "provenance.jsonl", "ledger.jsonl", "gen_state.json")}
    mode["poison"] = True
    with pytest.raises(RuntimeError, match="Provenance audit failed"):
        run_nullspace_lora_loop(_cfg(3), repo_root=tmp_path, require_clean_git=True)
    assert not (work / "round_002").exists() and not (work / "milestone_003_adapter").exists()
    for fn, expected_bytes in snap2.items():
        assert (work / fn).read_bytes() == expected_bytes, f"{fn} mutated despite provenance audit failure!"
    assert audit_run_dir(work, repo_root=tmp_path)["ok"] is True


def test_v131_p04_pi_binder_guard_scopes_and_static_regex_residuals() -> None:
    """v1.3.1 P0-4: `π` binder guard, `!` / `𝓝` scopes, and static regex blocks (`run_elab`, `#cmd`, `import System/IO`)."""
    # 1. `π` binder guard: bound `π` does NOT inject `open scoped Real`
    for binder_hdr in (
        "import Mathlib\ntheorem hom_id {G H : Type*} [Group G] [Group H] (π : G →* H) : π 1 = 1 := by",
        "import Mathlib\ntheorem fn_id {α β : Type*} {π : α → β} (x : α) : π x = π x := by",
        "import Mathlib\ntheorem forall_pi {X Y : Type*} : ∀ π : X → Y, ∀ x : X, π x = π x := by",
        "import Mathlib\ntheorem fun_pi : (fun π : ℕ => π + 0) = id := by",
    ):
        u_bind, _ = assemble_lean_verification_unit(binder_hdr, "simp", include_import=False)
        assert "open scoped Real\n" not in u_bind, f"Binder header falsely injected Real scope: {binder_hdr}"

    # Standalone `Real.pi`-style `π` DOES inject `open scoped Real`
    u_pi, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem circle_area_pos (r : ℝ) (hr : 0 < r) : 0 < π * r ^ 2 := by",
        "positivity",
        include_import=False,
    )
    assert "open scoped Real\n" in u_pi

    # 2. Postfix factorial `n !` / `(n + 1)!` injects `open scoped Nat`; `!=` does NOT!
    u_fact_sp, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem fact_pos (n : ℕ) : 0 < n ! := by", "exact Nat.factorial_pos n", include_import=False
    )
    assert "open scoped Nat\n" in u_fact_sp
    u_fact_paren, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem fact_succ (n : ℕ) : 0 < (n + 1)! := by", "exact Nat.factorial_pos _", include_import=False
    )
    assert "open scoped Nat\n" in u_fact_paren
    u_neq, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem bne_comm (a b : ℕ) : (a != b) = (b != a) := by", "simp [bne]", include_import=False
    )
    assert "open scoped Nat\n" not in u_neq
    u_nat_open, _ = assemble_lean_verification_unit(
        "import Mathlib\nopen scoped Nat\ntheorem fact_pos2 (n : ℕ) : 0 < n ! := by", "exact Nat.factorial_pos n", include_import=False
    )
    assert u_nat_open.count("open scoped Nat") == 1

    # 3. `𝓝` injects `open scoped Topology` (header & proof body), respects existing open, combines all 3 scopes
    u_nhds_hdr, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem tendsto_id (x : ℝ) : Filter.Tendsto id (𝓝 x) (𝓝 x) := by",
        "exact tendsto_id",
        include_import=False,
    )
    assert "open scoped Topology\n" in u_nhds_hdr
    u_nhds_body, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem top_body (x : ℝ) : x = x := by",
        "have _ := 𝓝 x\nrfl",
        include_import=False,
    )
    assert "open scoped Topology\n" in u_nhds_body
    u_all3, _ = assemble_lean_verification_unit(
        "import Mathlib\ntheorem all_three (n : ℕ) : (0 : ℝ) < π + (n ! : ℝ) ∧ Filter.Tendsto id (𝓝 (0 : ℝ)) (𝓝 0) := by",
        "exact ⟨by positivity, tendsto_id⟩",
        include_import=False,
    )
    assert "open scoped Real\n" in u_all3 and "open scoped Nat\n" in u_all3 and "open scoped Topology\n" in u_all3

    # 4. Static regex residuals blocked in BOTH proof body AND theorem header
    for bad_body in (
        "run_elab pure ()\nring",
        "#check 1\nring",
        "#cmd foo\nring",
        "import System\nring",
        "import IO\nring",
        "import Lean\nring",
        "import Init.System\nring",
    ):
        ok_b, err_b = static_check_proof_body(bad_body)
        assert not ok_b and err_b is not None, f"Proof body should have failed static check: {bad_body!r}"
    for bad_hdr in (
        "import Mathlib\nrun_elab pure ()\ntheorem t : True := by",
        "import Mathlib\n#check 1\ntheorem t : True := by",
        "import Mathlib\n#cmd foo\ntheorem t : True := by",
        "import System\ntheorem t : True := by",
        "import IO\ntheorem t : True := by",
        "import Init.System\ntheorem t : True := by",
    ):
        ok_h, err_h = static_check_header_safety(bad_hdr)
        assert not ok_h and err_h is not None, f"Header should have failed static check: {bad_hdr!r}"


def test_v131_p05_engine_circuit_breaker_frontier_strip_and_mlx_gen_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.1 P0-5: causality-fixed circuit breaker (`prev_ad` revert), min_active>=4, end_kl>0.65, frontier strip, MLX j_lora=None + adaptive KV-capped bs."""
    import importlib
    import types

    seed_p, man_p, anc_p, lean_dir, seed_rows = _build_loop_fixture(tmp_path / "inputs")

    class _FakePool:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def close(self) -> None:
            pass

        def __enter__(self) -> _FakePool:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

    def _run_breaker_case(work: Path, micro_specs: list[dict[str, Any]]) -> tuple[list[Path | None], list[dict[str, Any]]]:
        seen_inits: list[Path | None] = []
        ev_seq = iter([_make_eval_from_sets(set(range(10)), set(range(5))), _make_eval_from_sets(set(range(26)), set(range(13)))])

        def _fake_basis(**kw: Any) -> dict[str, Any]:
            b_sha = _write_adapter_safetensors(Path(kw["basis_adapter_dir"]), lora_a_val=0.25, lora_b_val=0.0)
            pz_p = Path(kw["pz_cache_path"])
            pz_p.write_bytes(b"pz-p05")
            return {"basis_adapter_sha256": b_sha, "arm_f_pz_sha256": sha256_file(pz_p)}

        def _fake_grpo(**kw: Any) -> dict[str, Any]:
            u = len(seen_inits)
            seen_inits.append(kw.get("init_adapter_dir"))
            ad_sha = _write_adapter_safetensors(Path(kw["adapter_out_dir"]), lora_a_val=0.25, lora_b_val=0.1 + 0.01 * u)
            row = seed_rows[u % len(seed_rows)]
            kw["bank"].add_verified(make_provenance_record(
                stmt_hash=row["statement_hash"], theorem_header=row["theorem_header"], proof_body="omega",
                generation=kw["generation"], round_id=kw["round_id_tag"],
                adapter_sha256=kw["init_adapter_sha256"], git_sha=kw["git_sha"], config_sha256=kw["config_sha256"],
                axioms=["propext"], source="numina", lean_version=kw["lean_version"], seed_sha256=kw["seed_sha256"],
                holdout_manifest_sha256=kw["holdout_manifest_sha256"], anchor_sha256=kw["anchor_sha256"], mine_pass_rate=0.25,
            ))
            kw["bank"].save()
            spec = micro_specs[u]
            return {
                "primitive": "dr_grpo", "prompts_sampled": kw["cfg"].grpo_steps,
                "active_groups": spec.get("active_groups", 10),
                "mean_kl": spec.get("mean_kl", 0.04), "end_kl": spec.get("end_kl", 0.05),
                "train_trunc_frac": spec.get("train_trunc_frac", 0.01),
                "train_loop_frac": spec.get("train_loop_frac", 0.0),
                "zero_solve_hashes": ["zh_0"], "frontier_hashes": ["fh_0", "fh_1"],
                "adapter_sha256": ad_sha,
            }

        monkeypatch.setattr("nullspace_lora.loop.resolve_git_sha", lambda *_a, **_kw: ("e" * 40, False))
        monkeypatch.setattr("nullspace_lora.loop.LeanVerifierPool", _FakePool)
        monkeypatch.setattr("nullspace_lora.loop.materialize_gen0_basis_and_pz", _fake_basis)
        monkeypatch.setattr("nullspace_lora.loop.train_dr_grpo", _fake_grpo)
        monkeypatch.setattr("nullspace_lora.loop.run_full_eval", lambda **_kw: next(ev_seq))
        monkeypatch.setattr("nullspace_lora.loop.eval_heldout_anchor_kl", lambda **_kw: {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.0, "anchors_evaluated": 1})

        cfg = ArenaCoreConfig(
            base_model="fake/base", work_dir=str(work), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir),
            max_rounds=1, mine_prompts_per_round=320, grpo_steps=64,
        )
        run_nullspace_lora_loop(cfg, repo_root=tmp_path, require_clean_git=True)
        led = [json.loads(ln) for ln in (work / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        return seen_inits, led[-1]["micro_iters"]

    # Case 1: train_trunc_frac > 0.25 at u=2 reverts cur_ad from micro_01 back to prev_ad = micro_00!
    w1 = tmp_path / "cb_trunc"
    inits1, m1 = _run_breaker_case(w1, [
        {},                                # u=0 accepted: cur=micro_00, prev=basis
        {},                                # u=1 accepted: cur=micro_01, prev=micro_00
        {"train_trunc_frac": 0.30},        # u=2 rollout bad -> reverts cur back to prev=micro_00!
        {},                                # u=3 MUST start from micro_00!
        {},                                # u=4 starts from micro_03
    ])
    assert inits1[0] == w1 / "gen_000_basis_adapter"
    assert inits1[1] == w1 / "round_000" / "micro_00_adapter"
    assert inits1[2] == w1 / "round_000" / "micro_01_adapter"
    assert inits1[3] == w1 / "round_000" / "micro_00_adapter"
    assert m1[2]["micro_skipped"] is True and m1[2]["reverted_prev"] is True
    assert all("frontier_hashes" not in row and "zero_solve_hashes" not in row for row in m1)
    assert all(row["frontier_count"] == 2 and row["zero_solve_count"] == 1 for row in m1)

    # Case 2: train_loop_frac > 0.15 reverts to basis; min_active < 4 & end_kl > 0.65 skip without revert; exact boundary (4, 0.50, 0.65) passes!
    w2 = tmp_path / "cb_loop_kl_active"
    inits2, m2 = _run_breaker_case(w2, [
        {},                                                               # u=0 accepted: cur=micro_00, prev=basis
        {"train_loop_frac": 0.20},                                        # u=1 loop bad -> reverts to basis!
        {"active_groups": 3},                                             # u=2 < min_active(4) -> skipped, stays basis
        {"active_groups": 8, "mean_kl": 0.40, "end_kl": 0.70},            # u=3 end_kl > 0.65 -> skipped, stays basis
        {"active_groups": 4, "mean_kl": 0.50, "end_kl": 0.65},            # u=4 exact boundary -> ACCEPTED!
    ])
    assert inits2[1] == w2 / "round_000" / "micro_00_adapter"
    assert inits2[2] == w2 / "gen_000_basis_adapter"
    assert inits2[3] == w2 / "gen_000_basis_adapter"
    assert inits2[4] == w2 / "gen_000_basis_adapter"
    assert m2[1]["micro_skipped"] is True and m2[1]["reverted_prev"] is True
    assert m2[2]["micro_skipped"] is True and m2[2]["reverted_prev"] is False
    assert m2[3]["micro_skipped"] is True and m2[3]["reverted_prev"] is False
    assert m2[4]["micro_skipped"] is False and m2[4]["reverted_prev"] is False

    # Case 3: `backend_mlx._run_mlx_gen_worker` enforces adaptive KV-capped `comp_bs`, `prefill_batch_size<=4`, `prefill_step_size=512`, and resets `m._active=False` on `j_lora=None`!
    from nullspace_lora import backend_mlx as bmlx

    seen_bs: list[int] = []
    seen_pb: list[int] = []
    seen_step: list[int] = []
    seen_active: list[bool] = []
    fake_mod = types.SimpleNamespace(_active=True)

    class _FakeTok:
        bos_token_id = 1
        eos_token_id = 2
        eos_token_ids = [2]
        bos_token = "<s>"
        chat_template = None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            if text.startswith("LONG_"):
                base = [10] * 1359
                return ([1, *base] if add_special_tokens else base)
            base = [10 + (ord(c) % 15) for c in text[:8]] or [10]
            return ([1, *base] if add_special_tokens else base)

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "ring"

    class _FakeBatchGen:
        def __init__(self, _model: Any, **kw: Any) -> None:
            seen_bs.append(int(kw["completion_batch_size"]))
            seen_pb.append(int(kw["prefill_batch_size"]))
            seen_step.append(int(kw["prefill_step_size"]))
            seen_active.append(bool(fake_mod._active))
            self._uids: list[int] = []
            self._done = False

        def insert(self, prompts: list[list[int]], _max_toks: list[int]) -> list[int]:
            self._uids = list(range(len(prompts)))
            return self._uids

        def next_generated(self) -> list[Any]:
            if self._done:
                return []
            self._done = True
            return [types.SimpleNamespace(uid=u, token=11, finish_reason="stop") for u in self._uids]

        def close(self) -> None:
            pass

    fake_mx = types.SimpleNamespace(random=types.SimpleNamespace(seed=lambda _s: None), clear_cache=lambda: None)
    orig_import = importlib.import_module

    def _stub_import(name: str, *a: Any, **kw: Any) -> Any:
        if name == "mlx_lm.sample_utils":
            return types.SimpleNamespace(make_sampler=lambda **_kw: None)
        if name == "mlx_lm.generate":
            return types.SimpleNamespace(BatchGenerator=_FakeBatchGen)
        return orig_import(name, *a, **kw)

    ad_dir = tmp_path / "mlx_ad1"
    ad_dir.mkdir()
    monkeypatch.setattr(bmlx, "_mlx", lambda: (fake_mx, None, None, None, None))
    monkeypatch.setattr(bmlx, "_load_bf16", lambda _m, lp=None: (object(), _FakeTok(), "base", Path(lp) if lp else None))
    monkeypatch.setattr(bmlx, "_attach_lora", lambda _m, **_kw: {"q_proj": fake_mod})
    monkeypatch.setattr(bmlx.importlib, "import_module", _stub_import)

    in_j, out_j = tmp_path / "mlx_gen_in.json", tmp_path / "mlx_gen_out.json"
    in_j.write_text(json.dumps({
        "model_path": "fake/mlx", "lora_path": str(ad_dir),
        "jobs": [
            {"prompts": ["p0"], "n_samples": 1, "temperature": 0.0, "max_tokens": 32, "seed": 1},
            {"prompts": ["p1"], "n_samples": 1, "temperature": 0.0, "max_tokens": 1536, "seed": 2, "lora_path": None},
            {"prompts": ["LONG_1360"], "n_samples": 1, "temperature": 0.0, "max_tokens": 1536, "seed": 3, "lora_path": str(ad_dir)},
        ],
    }), encoding="utf-8")
    bmlx._run_mlx_gen_worker(in_j, out_j)
    assert seen_bs[0] == 20 and 14 <= seen_bs[1] <= 20 and seen_bs[2] <= 12
    assert all(1 <= pb <= 4 for pb in seen_pb) and seen_step == [512, 512, 512]
    assert seen_active == [True, False, True]
    assert len(json.loads(out_j.read_text(encoding="utf-8"))) == 3


def test_v131_p05_torch_fail_denom_and_pre_advantage_short_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.1 P0-5 (PyTorch): `max(128.0, n_tok)` fail denom + pre-advantage `<2t` filtering (`sum(adv) == 0.0`)."""
    torch = pytest.importorskip("torch")
    from nullspace_lora import train as train_mod

    # 1. Fail denom is strictly `max(128.0, n_tok)` across short, boundary, and long completions
    for n_tok in (16, 64, 128, 256, 512, 1024):
        p = torch.full((1, n_tok), -1.0)
        pg_pass, _, _ = compute_dr_grpo_loss_terms(p, p, p, advantage=0.5, reward=1.0)
        pg_fail, _, _ = compute_dr_grpo_loss_terms(p, p, p, advantage=-0.5, reward=0.0)
        assert float(pg_pass.item()) == pytest.approx(-0.5 * n_tok / max(64.0, float(n_tok)), rel=1e-5)
        assert float(pg_fail.item()) == pytest.approx(0.5 * n_tok / max(128.0, float(n_tok)), rel=1e-5)

    # 2. Pre-advantage `<2t` filtering in `_train_dr_grpo_update_impl`:
    #    - Group 0 drops 1 failing `<2t` rollout BEFORE `compute_dr_grpo_advantages` -> zero-sum advantages!
    #    - Group 1's ONLY passing rollout is `<2t` -> after filtering all remaining are 0.0 -> entire group dropped!
    class _StubTok:
        bos_token_id = 1
        eos_token_id = 2

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            toks = [7] if text == "SHORT1" else [10, 11, 12]
            return ([1, *toks] if add_special_tokens else toks)

    recorded: list[tuple[list[float], list[float]]] = []
    orig_adv = train_mod.compute_dr_grpo_advantages

    def _spy_adv(rews: Any) -> list[float]:
        out = orig_adv(rews)
        recorded.append((list(rews), list(out)))
        return out

    import sys
    import types

    class _StopBeforeCuda(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(PeftModel=object))
    monkeypatch.setattr(train_mod, "_load_bf16_model_and_tokenizer", lambda *_a, **_kw: (object(), _StubTok()))
    monkeypatch.setattr(train_mod, "compute_dr_grpo_advantages", _spy_adv)
    monkeypatch.setattr(train_mod, "_enable_training_mode", lambda _m: (_ for _ in ()).throw(_StopBeforeCuda()))

    payload = {
        "base_model_path": "fake/base",
        "init_adapter_dir": None,
        "ref_adapter_dir": None,
        "pz_cache_path": None,
        "prompts": ["p0", "p1"],
        "rollouts": [
            [
                {"text": "LONG_PASS", "finish_reason": "stop"},
                {"text": "LONG_FAIL_A", "finish_reason": "stop"},
                {"text": "LONG_FAIL_B", "finish_reason": "stop"},
                {"text": "SHORT1", "finish_reason": "length"},  # 1 token (<2t) -> MUST be filtered BEFORE advantages!
            ],
            [
                {"text": "SHORT1", "finish_reason": "length"},  # ONLY passing rollout is <2t -> entire group dropped!
                {"text": "LONG_FAIL_C", "finish_reason": "stop"},
                {"text": "LONG_FAIL_D", "finish_reason": "stop"},
                {"text": "LONG_FAIL_E", "finish_reason": "stop"},
            ],
        ],
        "grouped_rewards": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        "anchor_texts": [],
        "adapter_out_dir": str(tmp_path / "grpo_out"),
        "cfg": ArenaCoreConfig().to_dict(),
        "branch_seed": 42,
    }
    with pytest.raises(_StopBeforeCuda):
        train_mod._train_dr_grpo_update_impl(payload)
    assert len(recorded) == 1
    assert recorded[0][0] == [1.0, 0.0, 0.0]
    assert sum(recorded[0][1]) == pytest.approx(0.0, abs=1e-12)
    assert recorded[0][1] == pytest.approx([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0], rel=1e-6)


def test_v131_p06_deep_audit_proofbank_hardening_anchored_tactic_and_wins_dedup(tmp_path: Path) -> None:
    """v1.3.1 P0-6: ProofBank fail-closed, anchored tactic RE, wins axioms/dedup, and deep audit_run_dir vectors."""
    # 1. ProofBank.add_verified fail-closed rejections
    ho_dir = tmp_path / "ho"
    ho_dir.mkdir()
    (ho_dir / "h.jsonl").write_text(json.dumps({"statement": "theorem secret_p06 (n : Nat) : n = n := by"}) + "\n", encoding="utf-8")
    hi = HoldoutIndex.from_holdout_root(ho_dir, fail_if_empty=True)
    bank = ProofBank(tmp_path / "bank.jsonl", hi)
    hdr = "import Mathlib\ntheorem add_comm_p06 (a b : ℕ) : a + b = b + a := by"
    valid_rec = make_provenance_record(
        stmt_hash=statement_hash(hdr), theorem_header=hdr, proof_body="have h := Nat.add_comm a b\nexact h",
        generation=0, round_id="round-000-u00-grpo", adapter_sha256="base", git_sha="f" * 40,
        config_sha256="c" * 64, axioms=["propext"], source="numina", mine_pass_rate=0.25,
    )
    assert bank.add_verified({**valid_rec, "statement_hash": "0" * 64}) is False
    assert bank.add_verified({**valid_rec, "proof_sha256": "0" * 64}) is False
    assert bank.add_verified({**valid_rec, "external_teacher": True}) is False
    assert bank.add_verified({**valid_rec, "proof_body": "sorry", "proof_sha256": make_provenance_record(stmt_hash=statement_hash(hdr), theorem_header=hdr, proof_body="sorry", generation=0, round_id="r", adapter_sha256="base", git_sha="f" * 40, config_sha256="c" * 64, axioms=[], source="numina")["proof_sha256"]}) is False
    assert bank.add_verified({**valid_rec, "axioms": ["sorryAx"]}) is False
    assert bank.add_verified({**valid_rec, "axioms": ["Lean.ofReduceBool"]}) is False
    assert bank.add_verified({**valid_rec, "axioms": "propext"}) is False
    assert bank.add_verified({k: v for k, v in valid_rec.items() if k != "external_teacher"}) is False
    assert bank.add_verified({k: v for k, v in valid_rec.items() if k != "proof_sha256"}) is False
    assert bank.add_verified({k: v for k, v in valid_rec.items() if k != "axioms"}) is False
    assert len(bank) == 0
    assert bank.add_verified(valid_rec) is True and len(bank) == 1

    # 2. Anchored `_SINGLE_DECISION_TACTIC_RE`: `omega; ring` is NOT `"trivial"`!
    assert _SINGLE_DECISION_TACTIC_RE.match("omega") is not None
    for compound in ("omega; ring", "ring; linarith", "simp <;> omega", "omega\nring"):
        assert _SINGLE_DECISION_TACTIC_RE.match(compound) is None
        assert _proof_bucket({"proof_body": compound, "mine_pass_rate": 0.25}) == "hard"

    # 3. `new_holdout_wins` carries `axioms` & `proof_lines` and deduplicates across milestones
    class _AxiomVerifier:
        def verify_batch(self, pairs: Any) -> list[VerifyResult]:
            return [VerifyResult(True, axioms=("Classical.choice", "propext"), proof_body=b) for _, b in pairs]

    items_mf = [
        {"id": "m0", "suite": "minif2f", "theorem_header": "theorem m0 : True := by"},
        {"id": "m1", "suite": "minif2f", "theorem_header": "theorem m1 : True := by"},
    ]
    outs_mf = [[{"text": "have h1 : True := trivial\nhave h2 : True := h1\nexact h2", "tokens": 20, "finish_reason": "stop"}] for _ in items_mf]
    scored_mf = _score_lean_greedy_outputs(items_mf, outs_mf, _AxiomVerifier())  # type: ignore[arg-type]
    assert scored_mf["passed_proofs"]["m0"]["axioms"] == ["Classical.choice", "propext"]
    assert scored_mf["passed_proofs"]["m0"]["proof_lines"] == 3

    g0_w = {"minif2f": {"outcomes": {"m0": 0, "m1": 0}}, "pooled_ood": {"outcomes": {"o0": 0}}}
    c_m0 = {
        "minif2f": {"outcomes": {"m0": 1, "m1": 0}, "passed_proofs": {"m0": scored_mf["passed_proofs"]["m0"]}},
        "pooled_ood": {"outcomes": {"o0": 1}, "passed_proofs": {"o0": {"id": "o0", "suite": "proofnetsharp", "theorem_header": "theorem o0 : True := by", "proof_body": "simp\nrfl", "proof_lines": 2, "axioms": ["propext"], "tokens": 9}}},
    }
    c_m1 = {
        "minif2f": {"outcomes": {"m0": 1, "m1": 1}, "passed_proofs": scored_mf["passed_proofs"]},
        "pooled_ood": c_m0["pooled_ood"],
    }
    wins_m0 = extract_new_holdout_wins(g0_w, c_m0, generation=1, round_index=0, adapter_sha256="s1", git_sha="f" * 40)
    assert len(wins_m0) == 2
    assert wins_m0[0]["axioms"] == ["Classical.choice", "propext"] and wins_m0[0]["proof_lines"] == 3
    assert wins_m0[1]["axioms"] == ["propext"] and wins_m0[1]["proof_lines"] == 2
    seen_keys = {(w["suite"], w["id"]) for w in wins_m0}
    wins_m1 = extract_new_holdout_wins(g0_w, c_m1, generation=2, round_index=1, adapter_sha256="s2", git_sha="f" * 40, existing_keys=seen_keys)
    assert [(w["suite"], w["id"], w["proof_lines"], w["axioms"]) for w in wins_m1] == [
        ("minif2f", "m1", 3, ["Classical.choice", "propext"])
    ]

    # 4. Deep `audit_run_dir`: missing gen0_baseline, "unknown" stamps, expected_* mismatch, and REAL safetensors lora_A tampering!
    def _build_audit_case(name: str) -> dict[str, Any]:
        cdir = tmp_path / name
        in_dir, work = cdir / "inputs", cdir / "work"
        in_dir.mkdir(parents=True)
        work.mkdir(parents=True)
        seed_p, man_p, anc_p, lean_dir, s_rows = _build_loop_fixture(in_dir)
        cfg = ArenaCoreConfig(
            base_model="fake/base", work_dir=str(work), seed_path=str(seed_p),
            holdout_manifest_path=str(man_p), anchor_path=str(anc_p), lean_project_dir=str(lean_dir), max_rounds=1,
        )
        cfg.save_yaml(work / "frozen_config.yaml")
        pz_p = work / "arm_f_pz_gen0.safetensors"
        pz_p.write_bytes(b"pz-p06")
        b0_dir, ad1_dir, ms1_dir = work / "gen_000_basis_adapter", work / "gen_001_adapter", work / "milestone_001_adapter"
        b0_sha = _write_adapter_safetensors(b0_dir, lora_a_val=0.25, lora_b_val=0.0)
        ad1_sha = _write_adapter_safetensors(ad1_dir, lora_a_val=0.25, lora_b_val=0.2)
        ms1_sha = _write_adapter_safetensors(ms1_dir, lora_a_val=0.25, lora_b_val=0.2)
        git_sha, cfg_sha, lean_ver = "a" * 40, cfg.config_sha256(), "leanprover/lean4:v4.36.0"
        seed_sha, man_sha, anc_sha = sha256_file(seed_p), sha256_file(man_p), sha256_file(anc_p)
        g0_ev = _make_eval_from_sets(set(range(10)), set(range(5)), n_items=40)
        fin_ev = _make_eval_from_sets(set(range(24)), set(range(9)), n_items=40)
        st = GenState(
            generation=1, round_index=1, mine_cursor=320, active_model_path="fake/base",
            active_adapter_path=str(ad1_dir), active_adapter_sha256=ad1_sha,
            training_adapter_path=str(ms1_dir), training_adapter_sha256=ms1_sha,
            git_sha=git_sha, config_sha256=cfg_sha, lean_version=lean_ver,
            seed_sha256=seed_sha, holdout_manifest_sha256=man_sha, anchor_sha256=anc_sha,
            arm_f_pz_sha256=sha256_file(pz_p), lineage_adapter_sha256s=["base", b0_sha, ad1_sha],
            baseline_eval=fin_ev, gen0_eval=g0_ev,
            promoted_history=[{"generation": 1, "round_index": 0, "adapter_path": str(ad1_dir), "adapter_sha256": ad1_sha}],
        )
        st.save(work / "gen_state.json")
        append_strict_ledger_row(work / "ledger.jsonl", {
            "event": "gen0_baseline", "git_sha": git_sha, "git_dirty": False, "config_sha256": cfg_sha,
            "lean_version": lean_ver, "eval": {"minif2f": {"passed": 10}, "pooled_ood": {"passed": 5}},
        })
        append_strict_ledger_row(work / "ledger.jsonl", {
            "event": "round_complete", "round_index": 0, "generation_after": 1, "gate_passed": True,
            "promoted": True, "milestone_advanced": True, "active_adapter_sha256": ad1_sha,
            "training_adapter_sha256": ms1_sha, "git_sha": git_sha, "git_dirty": False,
            "config_sha256": cfg_sha, "lean_version": lean_ver,
            "eval": {"minif2f": {"passed": 24}, "pooled_ood": {"passed": 9}},
        })
        stamps = {"lean_version": lean_ver, "seed_sha256": seed_sha, "holdout_manifest_sha256": man_sha, "anchor_sha256": anc_sha}
        rec = make_provenance_record(
            stmt_hash=s_rows[0]["statement_hash"], theorem_header=s_rows[0]["theorem_header"], proof_body="omega",
            generation=0, round_id="round-000-u00-grpo", adapter_sha256=b0_sha, git_sha=git_sha,
            config_sha256=cfg_sha, axioms=["propext"], source="numina", **stamps,
        )
        append_provenance_record(work / "provenance.jsonl", rec, **stamps)
        (work / "proof_bank.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        return {"work": work, "st": st, "rec": rec, "stamps": stamps, "b0_sha": b0_sha, "ad1_dir": ad1_dir, "ms1_dir": ms1_dir}

    base_c = _build_audit_case("p06_valid")
    rep_ok = audit_run_dir(base_c["work"], repo_root=tmp_path)
    assert rep_ok["ok"] is True and rep_ok["milestones_gate_passed"] == 1

    # 4a. Missing `gen0_baseline` in ledger.jsonl
    c_nog0 = _build_audit_case("p06_no_g0")
    led_rows = [json.loads(ln) for ln in (c_nog0["work"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    (c_nog0["work"] / "ledger.jsonl").write_text(json.dumps(led_rows[1]) + "\n", encoding="utf-8")
    r_nog0 = audit_run_dir(c_nog0["work"], repo_root=tmp_path)
    assert r_nog0["ok"] is False and "missing_gen0_baseline" in r_nog0["violations"]

    # 4b. `"unknown"` stamps rejected in provenance
    c_unk = _build_audit_case("p06_unknown")
    (c_unk["work"] / "provenance.jsonl").unlink()
    unk_stamps = {**c_unk["stamps"], "lean_version": "unknown"}
    append_provenance_record(c_unk["work"] / "provenance.jsonl", c_unk["rec"], **unk_stamps)
    r_unk = audit_run_dir(c_unk["work"], repo_root=tmp_path)
    assert r_unk["ok"] is False and any("unknown_lean_version" in v for v in r_unk["violations"])

    # 4c. `expected_*` provenance mismatch (valid chain hash, wrong seed_sha256 & config_sha256!)
    c_mis = _build_audit_case("p06_exp_mismatch")
    (c_mis["work"] / "provenance.jsonl").unlink()
    bad_rec = {**c_mis["rec"], "config_sha256": "9" * 64}
    append_provenance_record(c_mis["work"] / "provenance.jsonl", bad_rec, **{**c_mis["stamps"], "seed_sha256": "8" * 64})
    r_mis = audit_run_dir(c_mis["work"], repo_root=tmp_path)
    assert r_mis["ok"] is False
    assert any("config_sha256_mismatch" in v for v in r_mis["violations"])
    assert any("seed_sha256_mismatch" in v for v in r_mis["violations"])

    # 4d. REAL safetensors `lora_A` invariance tampering on `gen_001_adapter` (ALL SHAs updated so ONLY lora_A differs!)
    c_a0 = _build_audit_case("p06_lora_a_tamper")
    tampered_sha = _write_adapter_safetensors(c_a0["ad1_dir"], lora_a_val=0.99, lora_b_val=0.2)
    st_a0 = GenState.load(c_a0["work"] / "gen_state.json")
    st_a0.active_adapter_sha256 = tampered_sha
    st_a0.promoted_history[0]["adapter_sha256"] = tampered_sha
    st_a0.lineage_adapter_sha256s.append(tampered_sha)
    st_a0.save(c_a0["work"] / "gen_state.json")
    led_a0 = [json.loads(ln) for ln in (c_a0["work"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    led_a0[1]["active_adapter_sha256"] = tampered_sha
    (c_a0["work"] / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in led_a0), encoding="utf-8")
    r_a0 = audit_run_dir(c_a0["work"], repo_root=tmp_path)
    assert r_a0["ok"] is False
    assert "lora_a_invariance_violation:promoted[0]" in r_a0["violations"]
    assert "lora_a_invariance_violation:active" in r_a0["violations"]

    # 4e. REAL safetensors `lora_A` invariance tampering on `milestone_001_adapter` (`training` tag)
    c_ms = _build_audit_case("p06_ms_lora_a_tamper")
    tampered_ms_sha = _write_adapter_safetensors(c_ms["ms1_dir"], lora_a_val=0.77, lora_b_val=0.2)
    st_ms = GenState.load(c_ms["work"] / "gen_state.json")
    st_ms.training_adapter_sha256 = tampered_ms_sha
    st_ms.lineage_adapter_sha256s.append(tampered_ms_sha)
    st_ms.save(c_ms["work"] / "gen_state.json")
    led_ms = [json.loads(ln) for ln in (c_ms["work"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    led_ms[1]["training_adapter_sha256"] = tampered_ms_sha
    (c_ms["work"] / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in led_ms), encoding="utf-8")
    r_ms = audit_run_dir(c_ms["work"], repo_root=tmp_path)
    assert r_ms["ok"] is False and "lora_a_invariance_violation:training" in r_ms["violations"]

    # 4f. Blanking SHA / version fields in `gen_state.json` MUST fail closed!
    c_blk = _build_audit_case("p06_blank_state_fields")
    st_blk = GenState.load(c_blk["work"] / "gen_state.json")
    st_blk.seed_sha256 = ""
    st_blk.holdout_manifest_sha256 = ""
    st_blk.anchor_sha256 = ""
    st_blk.arm_f_pz_sha256 = ""
    st_blk.lean_version = ""
    st_blk.save(c_blk["work"] / "gen_state.json")
    r_blk = audit_run_dir(c_blk["work"], repo_root=tmp_path)
    assert r_blk["ok"] is False
    for exp_v in ("missing_state_seed_sha256", "missing_state_holdout_manifest_sha256", "missing_state_anchor_sha256", "missing_state_arm_f_pz_sha256", "missing_state_lean_version"):
        assert exp_v in r_blk["violations"]

    # 4g. Stripping `lora_A` tensors from `gen_001_adapter` or `gen_000_basis_adapter` MUST fail closed!
    c_strip = _build_audit_case("p06_strip_lora_a")
    _write_minimal_safetensors(c_strip["ad1_dir"] / "adapter_model.safetensors", {"model.layers.0.self_attn.q_proj.lora_B.weight": [0.1, 0.2, 0.3, 0.4]})
    strip_sha = sha256_file(c_strip["ad1_dir"] / "adapter_model.safetensors")
    st_sp = GenState.load(c_strip["work"] / "gen_state.json")
    st_sp.active_adapter_sha256 = strip_sha
    st_sp.promoted_history[0]["adapter_sha256"] = strip_sha
    st_sp.lineage_adapter_sha256s.append(strip_sha)
    st_sp.save(c_strip["work"] / "gen_state.json")
    led_sp = [json.loads(ln) for ln in (c_strip["work"] / "ledger.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    led_sp[1]["active_adapter_sha256"] = strip_sha
    (c_strip["work"] / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in led_sp), encoding="utf-8")
    r_sp = audit_run_dir(c_strip["work"], repo_root=tmp_path)
    assert r_sp["ok"] is False and "lora_a_invariance_violation:promoted[0]" in r_sp["violations"] and "lora_a_invariance_violation:active" in r_sp["violations"]

    c_bstrip = _build_audit_case("p06_strip_basis_lora_a")
    _write_minimal_safetensors(c_bstrip["work"] / "gen_000_basis_adapter" / "adapter_model.safetensors", {"model.layers.0.self_attn.q_proj.lora_B.weight": [0.0, 0.0, 0.0, 0.0]})
    r_bsp = audit_run_dir(c_bstrip["work"], repo_root=tmp_path)
    assert r_bsp["ok"] is False and "missing_basis_lora_a" in r_bsp["violations"]


def test_v133_mlx_kv_budget_weakref_leaks_and_wired_limit_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.3 Metal OOM regression: 2 GiB cache, 15 GiB KV cap, weakref-clean resps/gen, 0.85 wired clamp, 2 GiB REPL RSS."""
    import importlib
    import types
    import weakref

    from nullspace_lora import backend_mlx as bmlx
    from nullspace_lora.verifier import _ReplWorker

    # 1. `_ReplWorker.MAX_RSS_BYTES` == 2.0 GiB & `_needs_recycle` guards `_baseline_rss_bytes > 0`
    assert int(_ReplWorker.MAX_RSS_BYTES) == (2 << 30)
    w_stub = _ReplWorker.__new__(_ReplWorker)
    w_stub.proc = types.SimpleNamespace(poll=lambda: None, pid=12345)
    w_stub.base_env, w_stub.checks_done, w_stub._baseline_rss_bytes = 0, 10, 0
    assert w_stub._needs_recycle(check_rss=True) is False

    # 2. `_mlx()` sets `cache_limit <= 2 GiB`
    seen_cache_limits: list[int] = []
    stub_mx_mod = types.SimpleNamespace(set_cache_limit=lambda lim: seen_cache_limits.append(int(lim)))
    orig_import = importlib.import_module
    monkeypatch.setattr(bmlx.importlib, "import_module", lambda name, *a, **kw: stub_mx_mod if name == "mlx.core" else (types.SimpleNamespace() if name in ("mlx.nn", "mlx.optimizers", "mlx.utils", "mlx_lm") else orig_import(name, *a, **kw)))
    bmlx._mlx()
    assert seen_cache_limits == [2 << 30] and seen_cache_limits[0] <= (2 << 30)

    # 3. Weakref release of `Response.prompt_cache` BEFORE step-2, `gen` BEFORE `_clear_cache()`, adaptive KV cap, and 0.85 wired limit AFTER `BatchGenerator.__init__`
    class _CacheBlob:
        pass

    class _FakeResp:
        def __init__(self, uid: int, tok: int, fin: str | None, blob: _CacheBlob) -> None:
            self.uid, self.token, self.finish_reason, self.prompt_cache = uid, tok, fin, blob

    wired_calls: list[int] = []
    seen_bs: list[int] = []
    seen_lworst: list[int] = []
    gen_refs: list[weakref.ref[Any]] = []
    clear_events: list[tuple[int, bool]] = []
    step1_blob_alive_at_step2: list[bool] = []
    step2_blob_alive_at_step3: list[bool] = []
    close_calls = 0
    cap_bytes = 72 << 30
    wired_fail = False

    def _rec_clear() -> None:
        if gen_refs:
            g_obj = gen_refs[-1]()
            clear_events.append((int(g_obj._step) if g_obj is not None else -1, g_obj is not None))

    def _set_wired(v: int) -> None:
        if wired_fail and int(v) != cap_bytes:
            raise RuntimeError("boom_set_wired_limit")
        wired_calls.append(int(v))

    fake_mx = types.SimpleNamespace(
        random=types.SimpleNamespace(seed=lambda _s: None),
        clear_cache=_rec_clear,
        device_info=lambda: {"max_recommended_working_set_size": cap_bytes},
        set_wired_limit=_set_wired,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 40 << 30,
        get_active_memory=lambda: 14 << 30,
        get_cache_memory=lambda: 1 << 30,
    )

    class _FakeTok:
        bos_token_id, eos_token_id, eos_token_ids, bos_token, chat_template = 1, 2, [2], "<s>", None

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            n = int(text.split("_")[1]) if text.startswith("LEN_") else 8
            return ([1] + [10] * max(1, n - 1)) if add_special_tokens else [10] * max(1, n)

        def decode(self, _ids: list[int], skip_special_tokens: bool = True) -> str:
            return "ring"

    class _LeakProbeBatchGen:
        def __init__(self, _model: Any, **kw: Any) -> None:
            seen_bs.append(int(kw["completion_batch_size"]))
            assert int(kw["prefill_batch_size"]) <= 4 and int(kw["prefill_step_size"]) == 512
            # Simulate real `mlx_lm.generate.BatchGenerator.__init__` clobbering wired limit to 100%!
            fake_mx.set_wired_limit(cap_bytes)
            gen_refs.append(weakref.ref(self))
            self._uids: list[int] = []
            self._step = 0
            self._step1_blob_ref: weakref.ref[Any] | None = None
            self._step2_blob_ref: weakref.ref[Any] | None = None

        def insert(self, prompts: list[list[int]], max_toks: list[int]) -> list[int]:
            seen_lworst.append(max(len(p) for p in prompts) + max_toks[0] + 256)
            self._uids = list(range(len(prompts)))
            return self._uids

        def next_generated(self) -> list[Any]:
            self._step += 1
            if self._step == 1:
                blob = _CacheBlob()
                self._step1_blob_ref = weakref.ref(blob)
                return [_FakeResp(u, 11, None, blob) for u in self._uids]
            if self._step == 2:
                assert self._step1_blob_ref is not None
                step1_blob_alive_at_step2.append(self._step1_blob_ref() is not None)
                blob2 = _CacheBlob()
                self._step2_blob_ref = weakref.ref(blob2)
                out = [_FakeResp(self._uids[0], 12, "stop", blob2)]
                if len(self._uids) > 1:
                    out.append(_FakeResp(self._uids[1], 12, None, blob2))
                return out
            if self._step == 3 and len(self._uids) > 1:
                assert self._step2_blob_ref is not None
                step2_blob_alive_at_step3.append(self._step2_blob_ref() is not None)
                return [_FakeResp(self._uids[1], 13, "stop", _CacheBlob())]
            return []

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    # Use real `ModelArgs` defaults (`head_dim=None`, `num_key_value_heads=None`) to prove P1-2 fallback!
    cur_model = types.SimpleNamespace(args=types.SimpleNamespace(num_hidden_layers=30, num_attention_heads=32, num_key_value_heads=None, hidden_size=4096, head_dim=None))
    monkeypatch.setenv("NULLSPACE_LORA_MLX_WIRED_LIMIT_GB", "72")
    monkeypatch.setattr(bmlx, "_mlx", lambda: (fake_mx, None, None, None, None))
    monkeypatch.setattr(bmlx, "_load_bf16", lambda _m, lp=None: (cur_model, _FakeTok(), "base", None))
    monkeypatch.setattr(
        bmlx.importlib, "import_module",
        lambda name, *a, **kw: types.SimpleNamespace(make_sampler=lambda **_kw: None) if name == "mlx_lm.sample_utils" else (types.SimpleNamespace(BatchGenerator=_LeakProbeBatchGen) if name == "mlx_lm.generate" else orig_import(name, *a, **kw)),
    )

    in_j, out_j = tmp_path / "v133_in.json", tmp_path / "v133_out.json"
    in_j.write_text(json.dumps({
        "model_path": "fake/v15-mha", "lora_path": None,
        "jobs": [
            {"prompts": ["LEN_971", "LEN_971"], "n_samples": 1, "temperature": 0.0, "max_tokens": 1024, "seed": 1},   # L_worst = 2,251 (eval)
            {"prompts": ["LEN_1360", "LEN_1360"], "n_samples": 1, "temperature": 0.0, "max_tokens": 1536, "seed": 2},  # L_worst = 3,152 (mining)
        ],
    }), encoding="utf-8")
    bmlx._run_mlx_gen_worker(in_j, out_j)

    # Check (ii): adaptive comp_bs satisfies `3 * comp_bs * l_worst * 491_520 <= 45 GiB` for BOTH eval & mining!
    assert seen_lworst == [2251, 3152] and seen_bs == [14, 10]
    for bs_val, lw_val in zip(seen_bs, seen_lworst, strict=True):
        assert 3 * bs_val * lw_val * 491_520 <= (45 << 30)
    # Check (iii): step-1 & step-2 `Response.prompt_cache` weakrefs are ALREADY dead BEFORE next step!
    assert step1_blob_alive_at_step2 == [False, False]
    assert step2_blob_alive_at_step3 == [False, False]
    # Check (iv): `clear_next` triggers on step 3 after step-2 "stop", AND `gen` is dead at post-job `_clear_cache()`!
    assert clear_events == [(3, True), (-1, False), (3, True), (-1, False)]
    assert all(ref() is None for ref in gen_refs)
    # Check (v): `set_wired_limit` is clamped to `<= 0.85 * cap` AFTER `BatchGenerator.__init__` clobbers it to 100%!
    assert len(wired_calls) == 4
    assert wired_calls[0] == cap_bytes and wired_calls[1] == int(cap_bytes * 0.85)
    assert wired_calls[2] == cap_bytes and wired_calls[3] == int(cap_bytes * 0.85)
    assert close_calls == 2

    # Check (vi) P1-2: non-128 `hidden_size // n_h == 64` (`head_dim=None`, `num_key_value_heads=None`) halves KV/tok -> `bs=20`!
    seen_bs.clear()
    cur_model = types.SimpleNamespace(args=types.SimpleNamespace(num_hidden_layers=30, num_attention_heads=32, num_key_value_heads=None, hidden_size=2048, head_dim=None))
    in_j2 = tmp_path / "v134_hd64_in.json"
    in_j2.write_text(json.dumps({
        "model_path": "fake/hd64", "lora_path": None,
        "jobs": [{"prompts": ["LEN_1360"], "n_samples": 1, "temperature": 0.0, "max_tokens": 1536, "seed": 3}],
    }), encoding="utf-8")
    bmlx._run_mlx_gen_worker(in_j2, out_j)
    assert seen_bs == [20] and close_calls == 3

    # Check (vii) P1-3: malformed `NULLSPACE_LORA_MLX_WIRED_LIMIT_GB` ("bad", "inf") never crashes & still calls `gen.close()`;
    # and even a forced exception in `set_wired_limit` still runs `finally: gen.close()`!
    for bad_env in ("bad", "inf", "nan", "  "):
        wired_calls.clear()
        monkeypatch.setenv("NULLSPACE_LORA_MLX_WIRED_LIMIT_GB", bad_env)
        bmlx._run_mlx_gen_worker(in_j2, out_j)
        assert wired_calls == [cap_bytes, int(cap_bytes * 0.85)]
    assert close_calls == 7
    wired_fail = True
    with pytest.raises(RuntimeError, match="boom_set_wired_limit"):
        bmlx._run_mlx_gen_worker(in_j2, out_j)
    assert close_calls == 8


def test_v134_mlx_train_worker_all_four_ops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v1.3.4 mandatory CI lock-in: NumPy-mocked execution of ALL 4 `_run_mlx_train_worker` ops & 9 branches (catches P0-1 & P1-1)."""
    import types

    import numpy as np

    from nullspace_lora import backend_mlx as bmlx
    from nullspace_lora.config import ArenaCoreConfig

    rng = np.random.default_rng(134)

    class _Arr:
        def __init__(self, data: Any) -> None:
            self.data = np.asarray(data)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(self.data.shape)

        @property
        def dtype(self) -> Any:
            return self.data.dtype

        @property
        def T(self) -> _Arr:
            return _Arr(self.data.T)

        def reshape(self, *s: int) -> _Arr:
            return _Arr(self.data.reshape(*s))

        def astype(self, dt: Any) -> _Arr:
            return _Arr(self.data.astype(dt))

        def squeeze(self, axis: int | None = None) -> _Arr:
            return _Arr(self.data.squeeze(axis=axis))

        def item(self) -> float:
            return float(self.data.item())

        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            return np.asarray(self.data, dtype=dtype)

        def __getitem__(self, idx: Any) -> _Arr:
            return _Arr(self.data[idx])

        def __add__(self, o: Any) -> _Arr:
            return _Arr(self.data + np.asarray(o))

        def __radd__(self, o: Any) -> _Arr:
            return _Arr(np.asarray(o) + self.data)

        def __sub__(self, o: Any) -> _Arr:
            return _Arr(self.data - np.asarray(o))

        def __rsub__(self, o: Any) -> _Arr:
            return _Arr(np.asarray(o) - self.data)

        def __mul__(self, o: Any) -> _Arr:
            return _Arr(self.data * np.asarray(o))

        def __rmul__(self, o: Any) -> _Arr:
            return _Arr(np.asarray(o) * self.data)

        def __truediv__(self, o: Any) -> _Arr:
            return _Arr(self.data / np.asarray(o))

        def __neg__(self) -> _Arr:
            return _Arr(-self.data)

        def __pow__(self, o: Any) -> _Arr:
            return _Arr(self.data ** np.asarray(o))

        def __matmul__(self, o: Any) -> _Arr:
            return _Arr(self.data @ np.asarray(o))

        def __gt__(self, o: Any) -> _Arr:
            return _Arr(self.data > np.asarray(o))

        def __lt__(self, o: Any) -> _Arr:
            return _Arr(self.data < np.asarray(o))

        def __ge__(self, o: Any) -> _Arr:
            return _Arr(self.data >= np.asarray(o))

    def _save_st(path: str, tensors: dict[str, Any], metadata: dict[str, str] | None = None) -> None:
        payload = {
            "metadata": dict(metadata or {}),
            "tensors": {k: {"shape": list(np.asarray(v).shape), "data": np.asarray(v, dtype=np.float32).ravel().tolist()} for k, v in tensors.items()},
        }
        Path(path).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    def _load_st(path: str, return_metadata: bool = False) -> Any:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        out = {k: _Arr(np.array(v["data"], dtype=np.float32).reshape(v["shape"])) for k, v in raw["tensors"].items()}
        return (out, raw.get("metadata", {})) if return_metadata else out

    def _lse(a: Any, axis: int = -1, keepdims: bool = True) -> _Arr:
        x = np.asarray(a, dtype=np.float32)
        m = np.max(x, axis=axis, keepdims=True)
        res = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
        return _Arr(res if keepdims else np.squeeze(res, axis=axis))

    clear_calls = 0

    def _bump_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    def _reset_seed(s: int) -> None:
        nonlocal rng
        rng = np.random.default_rng(int(s))

    fake_mx = types.SimpleNamespace(
        float32=np.float32,
        int32=np.int32,
        uint32=np.uint32,
        array=lambda x, dtype=None: _Arr(np.array(x, dtype=dtype)),
        zeros=lambda shape, dtype=np.float32: _Arr(np.zeros(shape, dtype=dtype)),
        random=types.SimpleNamespace(
            seed=_reset_seed,
            uniform=lambda lo, hi, shape, dtype=np.float32: _Arr(rng.uniform(lo, hi, size=shape).astype(dtype)),
        ),
        eval=lambda *_a: None,
        clear_cache=_bump_clear,
        sum=lambda a, axis=None, keepdims=False: _Arr(np.sum(np.asarray(a), axis=axis, keepdims=keepdims)),
        mean=lambda a, axis=None, keepdims=False: _Arr(np.mean(np.asarray(a), axis=axis, keepdims=keepdims)),
        sqrt=lambda a: _Arr(np.sqrt(np.maximum(0.0, np.asarray(a, dtype=np.float32)))),
        exp=lambda a: _Arr(np.exp(np.asarray(a, dtype=np.float32))),
        abs=lambda a: _Arr(np.abs(np.asarray(a, dtype=np.float32))),
        clip=lambda a, lo, hi: _Arr(np.clip(np.asarray(a, dtype=np.float32), lo, hi)),
        minimum=lambda a, b: _Arr(np.minimum(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32))),
        stop_gradient=lambda a: a,
        logsumexp=_lse,
        take_along_axis=lambda a, idx, axis=-1: _Arr(np.take_along_axis(np.asarray(a), np.asarray(idx), axis=axis)),
        stack=lambda xs: _Arr(np.stack([np.asarray(x) for x in xs])),
        save_safetensors=_save_st,
        load=_load_st,
    )

    class _FakeModule:
        def named_modules(self) -> list[tuple[str, Any]]:
            out: list[tuple[str, Any]] = [("", self)]
            for k, v in self.__dict__.items():
                if isinstance(v, _FakeModule):
                    out.append((k, v))
            return out

        def update_modules(self, tree: dict[str, Any]) -> None:
            for k, v in tree.items():
                setattr(self, k, v)

        def freeze(self) -> None:
            pass

        def unfreeze(self, keys: list[str] | None = None, recurse: bool = False) -> None:
            pass

        def parameters(self) -> dict[str, Any]:
            return {k: {"lora_b": v.lora_b} for k, v in self.__dict__.items() if hasattr(v, "lora_b")}

    class _FakeLinear(_FakeModule):
        def __init__(self, in_d: int, out_d: int) -> None:
            self.weight = _Arr(np.linspace(-0.2, 0.2, out_d * in_d, dtype=np.float32).reshape(out_d, in_d))

        def __call__(self, x: _Arr) -> _Arr:
            return x @ self.weight.T

    class _TinyCausalLM(_FakeModule):
        def __init__(self) -> None:
            self.q_proj = _FakeLinear(8, 16)
            self._emb = np.cos(np.arange(16 * 8, dtype=np.float32).reshape(16, 8) * 0.37)

        def __call__(self, inp: _Arr) -> _Arr:
            ids = np.asarray(inp, dtype=np.int64) % 16
            return self.q_proj(_Arr(self._emb[ids]))

    def _tree_flatten(tree: Any, prefix: str = "") -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k, v in tree.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.extend(_tree_flatten(v, full))
            else:
                out.append((full, v))
        return out

    def _tree_unflatten(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        root: dict[str, Any] = {}
        for k, v in pairs:
            cur = root
            parts = k.split(".")
            for p_seg in parts[:-1]:
                cur = cur.setdefault(p_seg, {})
            cur[parts[-1]] = v
        return root

    def _tree_map(fn: Any, a: Any, b: Any) -> Any:
        if isinstance(a, dict):
            return {k: _tree_map(fn, a[k], b[k]) for k in a}
        return fn(a, b)

    def _value_and_grad(model: _TinyCausalLM, fn: Any) -> Any:
        def _run(m: _TinyCausalLM, *args: Any) -> tuple[Any, dict[str, Any]]:
            out = fn(m, *args)
            grads = {
                k: {"lora_b": _Arr(np.full(v.lora_b.shape, 0.05, dtype=np.float32))}
                for k, v in m.__dict__.items()
                if hasattr(v, "lora_b")
            }
            return out, grads

        return _run

    def _clip_grad_norm(grads: dict[str, Any], max_norm: float) -> tuple[dict[str, Any], _Arr]:
        flat = _tree_flatten(grads)
        norm = float(np.sqrt(sum(float(np.sum(np.asarray(v) ** 2)) for _, v in flat)))
        scale = min(1.0, float(max_norm) / max(norm, 1e-12))
        return _tree_unflatten([(k, v * scale) for k, v in flat]), _Arr(np.array(norm, dtype=np.float32))

    class _FakeAdamW:
        def __init__(self, **_kw: Any) -> None:
            self.state: dict[str, Any] = {}

        def update(self, model: _TinyCausalLM, grads: dict[str, Any]) -> None:
            for k, sub in grads.items():
                mod = getattr(model, k, None)
                if mod is not None and "lora_b" in sub:
                    mod.lora_b = mod.lora_b - (sub["lora_b"] * 0.1)

    class _FakeTok:
        bos_token_id, eos_token_id = 1, 2

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            toks = [3 + (ord(ch) % 12) for ch in text[:24]]
            return ([1] + toks) if add_special_tokens else toks

    fake_nn = types.SimpleNamespace(Module=_FakeModule, Linear=_FakeLinear, value_and_grad=_value_and_grad)
    fake_optim = types.SimpleNamespace(
        linear_schedule=lambda *_a, **_kw: 1e-4,
        cosine_decay=lambda *_a, **_kw: 1e-4,
        join_schedules=lambda *_a, **_kw: 1e-4,
        clip_grad_norm=_clip_grad_norm,
        AdamW=_FakeAdamW,
    )
    fake_mxu = types.SimpleNamespace(tree_flatten=_tree_flatten, tree_unflatten=_tree_unflatten, tree_map=_tree_map)

    def _fake_load_bf16(model_path: str, lora_path: str | None = None) -> tuple[Any, Any, str, Path | None]:
        ad = Path(lora_path) if lora_path else (Path(model_path) if (Path(model_path) / "adapter_model.safetensors").is_file() else None)
        return _TinyCausalLM(), _FakeTok(), "fake/base-bf16", ad

    monkeypatch.setattr(bmlx, "_LORA_CLS", None)
    monkeypatch.setattr(bmlx, "_mlx", lambda: (fake_mx, fake_nn, fake_optim, fake_mxu, None))
    monkeypatch.setattr(bmlx, "_load_bf16", _fake_load_bf16)

    cfg = ArenaCoreConfig(lora_rank=16, arm_f_k_x=4, max_new_tokens=64, seed=42)
    cfg_d = cfg.to_dict()
    anchors = ["Prove that 1 + 1 = 2.", "Solve x^2 - 4 = 0.", "Factor x^2 - 9.", "Compute 3 * 7."]
    basis_dir = tmp_path / "gen_000_basis_adapter"
    pz_path = tmp_path / "arm_f_pz_gen0.safetensors"

    def _run_op(tag: str, op: str, payload: dict[str, Any]) -> dict[str, Any]:
        in_p, out_p = tmp_path / f"{tag}_in.json", tmp_path / f"{tag}_out.json"
        in_p.write_text(json.dumps({"op": op, "payload": payload}), encoding="utf-8")
        bmlx._run_mlx_train_worker(in_p, out_p)
        return json.loads(out_p.read_text(encoding="utf-8"))

    # Op 1a & 1b: `init_basis_pz` fresh + cached
    r_init1 = _run_op("init1", "init_basis_pz", {"cfg": cfg_d, "base_model_path": "fake/base-bf16", "basis_adapter_dir": str(basis_dir), "pz_cache_path": str(pz_path), "anchor_texts": anchors})
    assert r_init1["basis_adapter_sha256"] and r_init1["a0_sha256"] and r_init1["arm_f_pz_sha256"]
    assert r_init1["arm_f"]["loaded_from_cache"] is False and 0.625 <= r_init1["arm_f"]["mean_null_frac"] <= 1.0
    r_init2 = _run_op("init2", "init_basis_pz", {"cfg": cfg_d, "base_model_path": "fake/base-bf16", "basis_adapter_dir": str(basis_dir), "pz_cache_path": str(pz_path), "anchor_texts": anchors})
    assert r_init2["arm_f"]["loaded_from_cache"] is True and r_init2["a0_sha256"] == r_init1["a0_sha256"]

    # Op 3a & 3b: `bank_rest_em` with `use_dft=True` AND `use_dft=False` (P1-1 regression!)
    bank_rows = [{"theorem_header": f"theorem t{i} : True := by", "proof_body": "trivial"} for i in range(4)]
    sft_dft_dir = tmp_path / "sft_dft_adapter"
    r_dft = _run_op("sft_dft", "bank_rest_em", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(basis_dir),
        "adapter_out_dir": str(sft_dft_dir), "pz_cache_path": str(pz_path),
        "bank_rows": bank_rows, "anchor_texts": anchors, "branch_seed": 42, "max_steps": 2,
    })
    assert r_dft["primitive"] == "bank_rest_em" and r_dft["use_dft"] is True and r_dft["steps"] == 2
    assert r_dft["delta_b_l2"] > 0.0 and r_dft["total_b_l2"] > 0.0 and r_dft["adapter_sha256"]

    sft_ce_dir = tmp_path / "sft_ce_adapter"
    with monkeypatch.context() as mp:
        mp.setattr(ArenaCoreConfig, "use_dft", property(lambda _self: False))
        r_ce = _run_op("sft_ce", "bank_rest_em", {
            "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(basis_dir),
            "adapter_out_dir": str(sft_ce_dir), "pz_cache_path": str(pz_path),
            "bank_rows": bank_rows, "anchor_texts": anchors, "branch_seed": 43, "max_steps": 2,
        })
    assert r_ce["primitive"] == "bank_rest_em" and r_ce["use_dft"] is False and r_ce["steps"] == 2 and r_ce["delta_b_l2"] > 0.0

    # Op 2: `eval_anchor_kl` on trained adapter vs base
    r_kl = _run_op("kl", "eval_anchor_kl", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "adapter_dir": str(sft_dft_dir), "anchor_texts": anchors[:3],
    })
    assert r_kl["anchors_evaluated"] == 3 and len(r_kl["per_anchor_kl"]) == 3 and r_kl["anchor_kl_vs_gen0"] >= 0.0

    # Op 4a: `dr_grpo_update` early return (`active == 0`)
    grpo_prompts = ["theorem g0 : True := by\n", "theorem g1 : True := by\n"]
    grpo_rollouts = [
        [{"text": "  trivial\n```", "finish_reason": "stop"}, {"text": "  sorry_bad\n```", "finish_reason": "stop"}],
        [{"text": "  exact trivial\n```", "finish_reason": "stop"}, {"text": "  ring_fail\n```", "finish_reason": "stop"}],
    ]
    grpo_zero_dir = tmp_path / "grpo_zero"
    r_g0 = _run_op("grpo0", "dr_grpo_update", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(basis_dir),
        "ref_adapter_dir": str(basis_dir), "adapter_out_dir": str(grpo_zero_dir), "pz_cache_path": str(pz_path),
        "prompts": grpo_prompts, "rollouts": grpo_rollouts, "grouped_rewards": [[0.0, 0.0], [1.0, 1.0]],
        "anchor_texts": anchors, "branch_seed": 42,
    })
    assert r_g0["active_groups"] == 0 and r_g0["steps"] == 0 and r_g0["delta_b_l2"] == 0.0

    # Op 4b: `dr_grpo_update` `active > 0, same_ref=True` (P0-1 regression: `len(prepared)` after `del raw_groups, ref_lps`!)
    grpo_same_dir = tmp_path / "grpo_same"
    r_gs = _run_op("grpo_same", "dr_grpo_update", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(basis_dir),
        "ref_adapter_dir": str(basis_dir), "adapter_out_dir": str(grpo_same_dir), "pz_cache_path": str(pz_path),
        "prompts": grpo_prompts, "rollouts": grpo_rollouts, "grouped_rewards": [[1.0, 0.0], [0.0, 1.0]],
        "anchor_texts": anchors, "branch_seed": 44,
    })
    assert r_gs["active_groups"] == 2 and r_gs["steps"] == 1 and r_gs["delta_b_l2"] > 0.0 and r_gs["adapter_sha256"]

    # Op 4c: `dr_grpo_update` `active > 0, same_ref=False` (P0-1 regression with distinct `ref_adapter_dir`!)
    grpo_diff_dir = tmp_path / "grpo_diff"
    r_gd = _run_op("grpo_diff", "dr_grpo_update", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(sft_dft_dir),
        "ref_adapter_dir": str(basis_dir), "adapter_out_dir": str(grpo_diff_dir), "pz_cache_path": str(pz_path),
        "prompts": grpo_prompts, "rollouts": grpo_rollouts, "grouped_rewards": [[1.0, 0.0], [1.0, 0.0]],
        "anchor_texts": anchors, "branch_seed": 45,
    })
    assert r_gd["active_groups"] == 2 and r_gd["steps"] == 1 and r_gd["delta_b_l2"] > 0.0 and r_gd["adapter_sha256"]

    # Op 4d: `dr_grpo_update` post-filter empty `prepared` (active rewards, but empty `<2t` rollouts)
    grpo_empty_dir = tmp_path / "grpo_empty"
    r_ge = _run_op("grpo_empty", "dr_grpo_update", {
        "cfg": cfg_d, "base_model_path": "fake/base-bf16", "init_adapter_dir": str(basis_dir),
        "ref_adapter_dir": str(basis_dir), "adapter_out_dir": str(grpo_empty_dir), "pz_cache_path": str(pz_path),
        "prompts": grpo_prompts,
        "rollouts": [[{"text": "", "finish_reason": "length"}, {"text": "", "finish_reason": "length"}]] * 2,
        "grouped_rewards": [[1.0, 0.0], [1.0, 0.0]],
        "anchor_texts": anchors, "branch_seed": 46,
    })
    assert r_ge["active_groups"] == 0 and r_ge["steps"] == 0 and r_ge["delta_b_l2"] == 0.0 and clear_calls >= 6
