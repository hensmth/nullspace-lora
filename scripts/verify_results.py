"""Strictly read-only Tier-1 / Tier-2 verifier for committed NullSpace-LoRA `results/` artifacts & 95e5d26 byte-bijection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

if str(_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nullspace_lora.config import ArenaCoreConfig, GenState, sha256_file  # noqa: E402
from nullspace_lora.eval_gate import mcnemar_e_value, paired_discordant_counts  # noqa: E402
from nullspace_lora.loop import audit_run_dir  # noqa: E402
from nullspace_lora.verifier import (  # noqa: E402
    ALLOWED_AXIOMS,
    HoldoutIndex,
    is_safe_lean_header,
    static_check_proof_body,
    verify_provenance_chain,
)

EXPECTED_GIT_SHA = "95e5d2627f17933694f0e47caad2b9067065804d"
EXPECTED_ARM_F_SHA256 = "0d48ca8dbb751c2a257eaa3e11ba5319b890b9642a1136f0a6cb327937d8c674"
EXPECTED_DATA_SUMS_SHA256 = "3618d5ab066b6385bb8c39914f0c90bf56ce0f2d76fc51641ccf0e4feee65725"
RUN_SLUGS = ("mlx_full_seed42", "mlx_no_arm_f_seed42", "cuda_full_seed137", "cuda_dft_sft_seed42")


def invert_rename(raw: bytes) -> bytes:
    """Exact 5-pair inverse byte bijection proving computational equivalence to frozen `95e5d26`."""
    for new, old in (
        (b"NULLSPACE_LORA_MLX", b"ARENA_MLX"),
        (b"NULLSPACE_LORA", b"ARENA_CORE"),
        (b"NullSpace-LoRA", b"Arena-Core"),
        (b"nullspace-lora", b"arena-core"),
        (b"nullspace_lora", b"arena_core"),
    ):
        raw = raw.replace(new, old)
    return raw


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected (strict RFC-8259): {tok!r}")


def _load_strict_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)


def _load_strict_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln, parse_constant=_reject_nonfinite)
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object in {path}")
            rows.append(obj)
    return rows


def _verify_code_shas(repo_root: Path) -> tuple[int, int]:
    sums_p = repo_root / "CODE_SHA256SUMS.txt"
    checked = 0
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        expected, rel = ln.split()
        raw = (repo_root / rel).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in frozen file: {rel}"
        got = hashlib.sha256(raw).hexdigest()
        if got != expected:
            raise AssertionError(f"CODE_SHA256SUMS mismatch on {rel}: {got} != {expected}")
        checked += 1
    assert checked == 13, f"Expected 13 frozen files in CODE_SHA256SUMS.txt, got {checked}"

    # Verify exact raw 95e5d26 bit-identity on arm_f.py & SHA256SUMS.txt, plus 12/12 byte-bijection proof
    arm_f_got = hashlib.sha256((repo_root / "nullspace_lora" / "arm_f.py").read_bytes()).hexdigest()
    assert arm_f_got == EXPECTED_ARM_F_SHA256, f"arm_f.py raw 95e5d26 SHA mismatch: {arm_f_got}"
    sums_got = hashlib.sha256((repo_root / "nullspace_lora" / "SHA256SUMS.txt").read_bytes()).hexdigest()
    assert sums_got == EXPECTED_DATA_SUMS_SHA256, f"SHA256SUMS.txt raw 95e5d26 SHA mismatch: {sums_got}"

    orig_p = repo_root / "CODE_SHA256SUMS.95e5d26.txt"
    assert orig_p.is_file(), "Missing CODE_SHA256SUMS.95e5d26.txt provenance file"
    bijection_checked = 0
    for ln in orig_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        orig_sha, old_rel = ln.split()
        if old_rel == "arena_core/__init__.py":
            continue  # PEP 562 lazy re-export wrapper (0 executable math)
        new_rel = old_rel.replace("arena_core/", "nullspace_lora/", 1)
        inv_sha = hashlib.sha256(invert_rename((repo_root / new_rel).read_bytes())).hexdigest()
        assert inv_sha == orig_sha, f"95e5d26 byte-bijection mismatch on {new_rel}: {inv_sha} != {orig_sha}"
        bijection_checked += 1
    assert bijection_checked == 12, f"Expected 12 byte-reversible files, checked {bijection_checked}"
    return checked, bijection_checked


def _verify_data_cache_shas(repo_root: Path) -> dict[str, str]:
    sums_p = repo_root / "nullspace_lora" / "SHA256SUMS.txt"
    verified: dict[str, str] = {}
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp, rel = ln.split()
        fp = repo_root / rel
        assert fp.is_file(), f"Missing dataset cache file: {fp}"
        got = sha256_file(fp)
        assert got == exp, f"Dataset cache SHA mismatch on {rel}: {got} != {exp}"
        verified[Path(rel).name] = got
    assert len(verified) == 4
    return verified


def _verify_cross_dist_probe(results_dir: Path) -> None:
    p_path = results_dir / "cross_dist_probe_v134.json"
    assert p_path.is_file(), f"Missing required {p_path}"
    probe = _load_strict_json(p_path)
    meta = probe.get("meta")
    assert isinstance(meta, dict) and meta.get("git_sha") == EXPECTED_GIT_SHA
    assert meta.get("backend") == "mlx" and int(meta.get("seed", -1)) == 42
    full_st = _load_strict_json(results_dir / "mlx_full_seed42" / "gen_state.json")
    noaf_st = _load_strict_json(results_dir / "mlx_no_arm_f_seed42" / "gen_state.json")
    assert meta.get("full_m4_adapter_sha256") == full_st["training_adapter_sha256"]
    assert meta.get("no_arm_f_m4_adapter_sha256") == noaf_st["training_adapter_sha256"]
    assert isinstance(meta.get("python_version"), str) and meta["python_version"].startswith("3.")
    psets = meta.get("probe_sets") or {}
    assert len(psets.get("hf_math500_64", {}).get("text_sha256_prefix16") or []) == 64
    assert len(psets.get("nonmath_stdlib_prose_64", {}).get("modules_used") or []) == 64
    assert len(psets.get("nonmath_stdlib_prose_64", {}).get("text_sha256_prefix16") or []) == 64

    for key in ("hf_math500_64", "nonmath_stdlib_prose_64"):
        block = probe[key]
        pf = [float(x) for x in block["full_per_item_kl"]]
        pn = [float(x) for x in block["no_arm_f_per_item_kl"]]
        n = int(block["n"])
        assert n == 64 and len(pf) == 64 and len(pn) == 64
        wins = sum(1 for a, b in zip(pf, pn, strict=True) if a < b)
        assert wins == int(block["paired_wins_full_lt_noaf"]) == 64
        f_kl = float(block["full"]["anchor_kl_vs_gen0"])
        n_kl = float(block["no_arm_f"]["anchor_kl_vs_gen0"])
        f_nll = float(block["full"]["anchor_nll_delta"])
        n_nll = float(block["no_arm_f"]["anchor_nll_delta"])
        assert abs(float(block["kl_ratio_noaf_over_full"]) - round(n_kl / f_kl, 4)) <= 1e-4
        assert abs(float(block["kl_reduction_pct"]) - round(100.0 * (1.0 - f_kl / n_kl), 2)) <= 1e-2
        assert abs(float(block["nll_delta_ratio"]) - round(n_nll / f_nll, 4)) <= 1e-4
        ratios = [b / max(a, 1e-12) for a, b in zip(pf, pn, strict=True)]
        assert abs(float(block["min_ratio"]) - round(min(ratios), 4)) <= 1e-4
        assert abs(float(block["median_ratio"]) - round(float(statistics.median(ratios)), 4)) <= 1e-4
        assert abs(float(block["max_ratio"]) - round(max(ratios), 4)) <= 1e-4
        diffs = [b - a for a, b in zip(pf, pn, strict=True)]
        mean_d = math.fsum(diffs) / n
        sd_d = math.sqrt(math.fsum((d - mean_d) ** 2 for d in diffs) / (n - 1))
        t_stat = mean_d / (sd_d / math.sqrt(n))
        assert abs(float(block["paired_t"]) - round(t_stat, 4)) <= 1e-3
        assert abs(float(block["within_run_sign_p_1s"]) - (0.5**64)) <= 1e-30


def _verify_shootout_json(results_dir: Path, repo_root: Path, *, have_manifest: bool) -> None:
    s_path = results_dir / "shootout_4model_v134.json"
    assert s_path.is_file(), f"Missing required {s_path}"
    sh = _load_strict_json(s_path)
    assert sh.get("git_sha") == EXPECTED_GIT_SHA
    models = sh.get("models")
    assert isinstance(models, dict) and len(models) == 5
    for name, entry in models.items():
        for suite in ("minif2f", "pooled_ood", "hf_math500"):
            sub = entry[suite]
            assert int(sub["total"]) == 128, f"{name}.{suite}: total != 128"
            assert abs(float(sub["rate"]) - float(sub["passed"]) / 128.0) <= 1e-5, f"{name}.{suite}: rate mismatch"
        for p8_key, exp_n in (("minif2f_pass8", 36), ("pooled_ood_pass8", 34)):
            p8 = entry[p8_key]
            assert int(p8["n"]) == exp_n and int(p8["k"]) == 8, f"{name}.{p8_key}: expected n={exp_n}, k=8"
            assert abs(float(p8["pass_at_k"]) - float(p8["any_solved"]) / float(exp_n)) <= 1e-5, f"{name}.{p8_key}: pass_at_k mismatch"

    if have_manifest:
        man = _load_strict_json(repo_root / ".arena_cache" / "arena_core" / "holdout_manifest_v1.json")
        mf128 = [r["id"] for r in man["minif2f"][:128]]
        ood128 = [r["id"] for r in man["pooled_ood"] if r.get("suite") != "fimo_easy"][:128]
        math128 = [r["id"] for r in man["hf_math500"][:128]]
        for model_key, default_slug in (
            ("deepseek-ai/DeepSeek-Prover-V1.5-SFT (MLX)", "mlx_full_seed42"),
            ("deepseek-ai/DeepSeek-Prover-V1.5-SFT (CUDA)", "cuda_dft_sft_seed42"),
        ):
            entry = models[model_key]
            src_rel = str(entry.get("source_run") or f"results/{default_slug}/gen_state.json")
            src_p = results_dir / Path(src_rel).relative_to("results") if src_rel.startswith("results/") else (repo_root / src_rel)
            st = _load_strict_json(src_p)
            g0 = st["gen0_eval"]
            assert int(entry["minif2f"]["passed"]) == sum(int(bool(g0["minif2f"]["outcomes"][k])) for k in mf128)
            assert int(entry["pooled_ood"]["passed"]) == sum(int(bool(g0["pooled_ood"]["outcomes"][k])) for k in ood128)
            assert int(entry["hf_math500"]["passed"]) == sum(int(bool(g0["hf_math500"]["outcomes"][k])) for k in math128)
            mf_oa = g0["minif2f_pass8"]["outcomes_any"]
            ood_oa = g0["pooled_ood_pass8"]["outcomes_any"]
            assert int(entry["minif2f_pass8"]["any_solved"]) == sum(int(bool(mf_oa[k])) for k in mf128 if k in mf_oa)
            assert int(entry["pooled_ood_pass8"]["any_solved"]) == sum(int(bool(ood_oa[k])) for k in ood128 if k in ood_oa)


def _find_adapter_dir(adapter_roots: list[Path], slug: str) -> Path | None:
    for root in adapter_roots:
        for cand in (root / slug, root / "results" / slug):
            if cand.is_dir() and any(d.is_dir() and (d / "adapter_model.safetensors").is_file() for d in cand.iterdir()):
                return cand
    return None


def _mount_dir_readonly_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    try:
        os.symlink(src.resolve(), dst, target_is_directory=True)
    except (OSError, NotImplementedError):
        shutil.copytree(src, dst, dirs_exist_ok=True)


def verify_all(
    results_dir: Path,
    *,
    repo_root: Path,
    with_adapters: list[Path] | None = None,
    require_data: bool = False,
    require_all_adapters: bool = False,
    selected_runs: list[str] | None = None,
) -> dict[str, Any]:
    code_checked, bij_checked = _verify_code_shas(repo_root)
    man_p = repo_root / ".arena_cache" / "arena_core" / "holdout_manifest_v1.json"
    adapter_roots = [Path(p) for p in (with_adapters or [])]
    if adapter_roots and not man_p.is_file():
        raise FileNotFoundError(
            "Tier-2 `--with-adapters` requires `.arena_cache/arena_core/holdout_manifest_v1.json`. "
            "Run `NULLSPACE_LORA_SKIP_LEAN=1 bash scripts/reproduce.sh setup` first."
        )
    if require_data and not man_p.is_file():
        raise FileNotFoundError(
            "`--require-data` set but `.arena_cache/arena_core/holdout_manifest_v1.json` is missing. "
            "Fetch and unpack `nullspace-lora-data-v1.0.tar.gz` first."
        )

    cache_shas: dict[str, str] = {}
    if man_p.is_file():
        cache_shas = _verify_data_cache_shas(repo_root)
        holdout_idx = HoldoutIndex.from_manifest(man_p)
        decontam_checked = True
    else:
        holdout_idx = HoldoutIndex(set(), set(), 0, 0)
        decontam_checked = False

    _verify_cross_dist_probe(results_dir)
    _verify_shootout_json(results_dir, repo_root, have_manifest=decontam_checked)

    slugs = tuple(selected_runs) if selected_runs else RUN_SLUGS
    for s in slugs:
        if s not in RUN_SLUGS:
            raise ValueError(f"Unknown run slug {s!r}; valid: {RUN_SLUGS}")

    run_reports: dict[str, Any] = {}
    total_prov = 0
    tier2_verified_count = 0

    for slug in slugs:
        rdir = results_dir / slug
        cfg = ArenaCoreConfig.from_yaml(rdir / "frozen_config.yaml")
        cfg_sha = cfg.config_sha256()
        st_raw = _load_strict_json(rdir / "gen_state.json")
        state = GenState(**st_raw)
        led = _load_strict_jsonl(rdir / "ledger.jsonl")
        prov = _load_strict_jsonl(rdir / "provenance.jsonl")
        snap = _load_strict_json(rdir / "audit_report.snapshot.json")

        assert snap["ok"] is True and snap["violations"] == [], f"{slug}: snapshot audit not ok"
        assert state.git_sha == EXPECTED_GIT_SHA and snap["git_sha"] == EXPECTED_GIT_SHA, f"{slug}: git_sha mismatch"
        assert state.config_sha256 == cfg_sha == snap["config_sha256"], f"{slug}: config_sha256 mismatch"
        assert state.lean_version and state.lean_version.strip(), f"{slug}: empty state lean_version"
        for field_name in ("seed_sha256", "holdout_manifest_sha256", "anchor_sha256"):
            val = str(getattr(state, field_name) or "")
            assert len(val) == 64 and all(c in "0123456789abcdef" for c in val), f"{slug}: invalid {field_name}={val!r}"

        g0_rows = [r for r in led if r.get("event") == "gen0_baseline"]
        rd_rows = [r for r in led if r.get("event") == "round_complete"]
        assert len(g0_rows) == 1, f"{slug}: expected exactly 1 gen0_baseline row, got {len(g0_rows)}"
        assert all(
            not r.get("git_dirty")
            and r.get("git_sha") == EXPECTED_GIT_SHA
            and r.get("config_sha256") == cfg_sha
            and str(r.get("lean_version") or "").strip() == state.lean_version
            for r in led
        ), f"{slug}: ledger header/version immutability check failed"
        assert [r["round_index"] for r in rd_rows] == list(range(5)) and state.round_index == 5

        prom_rows = [r for r in rd_rows if bool(r.get("promoted"))]
        assert state.generation == len(state.promoted_history) == len(prom_rows) == int(snap["final_generation"])
        assert int(rd_rows[-1]["generation_after"]) == state.generation
        assert str(rd_rows[-1].get("training_adapter_sha256") or "") == state.training_adapter_sha256
        exp_act = str(prom_rows[-1]["active_adapter_sha256"]) if prom_rows else "base"
        assert state.active_adapter_sha256 == exp_act == str(rd_rows[-1].get("active_adapter_sha256") or "")
        for suite in ("minif2f", "pooled_ood", "hf_math500"):
            assert int(state.gen0_eval[suite]["passed"]) == int(g0_rows[0]["eval"][suite]["passed"])
            ref_ev = prom_rows[-1]["eval"] if prom_rows else g0_rows[0]["eval"]
            assert int(state.baseline_eval[suite]["passed"]) == int(ref_ev[suite]["passed"])
            g0_out = state.gen0_eval[suite].get("outcomes") or {}
            fin_out = state.baseline_eval[suite].get("outcomes") or {}
            assert set(g0_out) == set(fin_out) and len(g0_out) == int(state.gen0_eval[suite]["total"])
            assert sum(int(bool(v)) for v in g0_out.values()) == int(state.gen0_eval[suite]["passed"])
            assert sum(int(bool(v)) for v in fin_out.values()) == int(state.baseline_eval[suite]["passed"])

        if cache_shas:
            assert state.seed_sha256 == cache_shas["arena_seed_v1.jsonl"]
            assert state.holdout_manifest_sha256 == cache_shas["holdout_manifest_v1.json"]
            assert state.anchor_sha256 == cache_shas["pure_nl_anchors_v1.jsonl"]

        pz_p = rdir / "arm_f_pz_gen0.safetensors"
        if cfg.use_arm_f:
            assert pz_p.is_file() and sha256_file(pz_p) == state.arm_f_pz_sha256, f"{slug}: arm_f_pz sha256 mismatch"
        else:
            assert not pz_p.exists() and not state.arm_f_pz_sha256, f"{slug}: unexpected arm_f_pz on no_arm_f"

        prov_res = verify_provenance_chain(
            prov,
            holdout_idx,
            expected_git_sha=state.git_sha,
            expected_config_sha256=cfg_sha,
            expected_lean_version=state.lean_version,
            expected_seed_sha256=state.seed_sha256,
            expected_holdout_manifest_sha256=state.holdout_manifest_sha256,
            expected_anchor_sha256=state.anchor_sha256,
            allowed_adapter_sha256s=set(state.lineage_adapter_sha256s),
            require_chain=True,
        )
        assert prov_res["ok"] and prov_res["checked"] == len(prov) == snap["provenance_checked"], f"{slug}: provenance failure {prov_res}"
        total_prov += len(prov)

        g0_ev, fin_ev = state.gen0_eval or {}, state.baseline_eval or {}
        mf_10, mf_01, _ = paired_discordant_counts(g0_ev["minif2f"]["outcomes"], fin_ev["minif2f"]["outcomes"])
        ood_10, ood_01, _ = paired_discordant_counts(g0_ev["pooled_ood"]["outcomes"], fin_ev["pooled_ood"]["outcomes"])
        if state.generation == 0:
            assert (mf_10, mf_01, ood_10, ood_01) == (0, 0, 0, 0), f"{slug}: Gen-0 run has discordant outcomes"
        comb_e, comb_p = mcnemar_e_value(mf_10 + ood_10, mf_01 + ood_01)
        assert snap["cumulative"]["combined"]["n10"] == mf_10 + ood_10
        assert snap["cumulative"]["combined"]["n01"] == mf_01 + ood_01
        assert abs(float(snap["cumulative"]["combined"]["e"]) - comb_e) <= 1e-5
        assert abs(float(snap["cumulative"]["combined"]["p1s"]) - comb_p) <= 1e-5
        if prom_rows:
            assert abs(float(prom_rows[-1]["gate"]["gen0_combined_e"]) - comb_e) <= 1e-4

        wins_p = rdir / "new_holdout_wins.jsonl"
        wins_checked = 0
        if state.generation > 0:
            assert wins_p.is_file(), f"{slug}: missing new_holdout_wins.jsonl for generation={state.generation}"
            wins = _load_strict_jsonl(wins_p)
            assert len(wins) == mf_10 + ood_10, f"{slug}: win count {len(wins)} != {mf_10 + ood_10}"
            prom_shas = {str(h["adapter_sha256"]) for h in state.promoted_history}
            seen_wins: set[tuple[str, str]] = set()
            for w in wins:
                assert w.get("git_sha") == EXPECTED_GIT_SHA, f"{slug}: win git_sha forged"
                assert int(w.get("generation", -1)) >= 1 and int(w["generation"]) <= state.generation, f"{slug}: win generation invalid"
                assert str(w.get("adapter_sha256") or "") in prom_shas, f"{slug}: win adapter_sha256 not in promoted_history"
                pid, suite = str(w["id"]), str(w["suite"])
                assert (suite, pid) not in seen_wins, f"{slug}: duplicate holdout win ({suite}, {pid})"
                seen_wins.add((suite, pid))
                eval_bucket = "minif2f" if suite == "minif2f" else "pooled_ood"
                assert not bool(g0_ev[eval_bucket]["outcomes"][pid]) and bool(fin_ev[eval_bucket]["outcomes"][pid]), f"{slug}: win {pid} not a 0->1 transition"
                hdr_ok = is_safe_lean_header(str(w["theorem_header"]))
                assert hdr_ok[0] if isinstance(hdr_ok, tuple) else bool(hdr_ok)
                ok_body, err = static_check_proof_body(str(w["proof_body"]))
                assert ok_body, f"{slug}: win failed static check: {pid} -> {err}"
                assert not (set(w.get("axioms") or []) - ALLOWED_AXIOMS), f"{slug}: bad axioms on {pid}"
            wins_checked = len(wins)
        else:
            assert not wins_p.exists(), f"{slug}: unexpected new_holdout_wins.jsonl on Gen-0 run"

        tier2_ok = False
        if adapter_roots:
            ad_src = _find_adapter_dir(adapter_roots, slug)
            if ad_src is None:
                if require_all_adapters:
                    raise FileNotFoundError(f"Missing adapter dir for {slug} across {adapter_roots}")
            else:
                with tempfile.TemporaryDirectory(prefix=f"nsl_tier2_{slug}_") as tmp:
                    tmp_run = Path(tmp) / slug
                    tmp_run.mkdir(parents=True, exist_ok=True)
                    for item in rdir.iterdir():
                        if item.is_file() and item.name != "audit_report.json":
                            shutil.copy2(item, tmp_run / item.name)
                    for sub in ad_src.iterdir():
                        if sub.is_dir() and (sub / "adapter_model.safetensors").is_file():
                            _mount_dir_readonly_or_copy(sub, tmp_run / sub.name)
                    st_copy = json.loads((tmp_run / "gen_state.json").read_text(encoding="utf-8"))
                    prefix_old = f"results/{slug}/"
                    prefix_new = str(tmp_run.resolve()).replace("\\", "/") + "/"
                    for key in ("active_adapter_path", "training_adapter_path"):
                        if isinstance(st_copy.get(key), str) and st_copy[key].startswith(prefix_old):
                            st_copy[key] = prefix_new + st_copy[key][len(prefix_old) :]
                    for h in st_copy.get("promoted_history") or []:
                        if isinstance(h.get("adapter_path"), str) and h["adapter_path"].startswith(prefix_old):
                            h["adapter_path"] = prefix_new + h["adapter_path"][len(prefix_old) :]
                    (tmp_run / "gen_state.json").write_text(json.dumps(st_copy, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                    t2 = audit_run_dir(tmp_run, repo_root=repo_root)
                    assert t2["ok"] is True and t2["violations"] == [], f"{slug}: Tier-2 audit_run_dir failed: {t2['violations']}"
                    tier2_ok = True
                    tier2_verified_count += 1

        run_reports[slug] = {
            "ok": True,
            "generation": state.generation,
            "provenance_checked": len(prov),
            "new_holdout_wins_checked": wins_checked,
            "tier2_audit_ok": tier2_ok,
        }

    if adapter_roots and tier2_verified_count == 0:
        raise FileNotFoundError(f"No matching run adapter directories found under {adapter_roots}")

    return {
        "ok": True,
        "code_sha256_checked": code_checked,
        "bijection_95e5d26_verified": bij_checked,
        "runs_verified": len(run_reports),
        "total_provenance_verified": total_prov,
        "holdout_decontam_checked": decontam_checked,
        "adapters_verified": tier2_verified_count > 0,
        "tier2_runs_verified": tier2_verified_count,
        "runs": run_reports,
    }


def main(argv: list[str] | None = None) -> None:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Read-only verifier for NullSpace-LoRA committed results/ and 95e5d26 bijection")
    ap.add_argument("--repo-root", type=Path, default=default_root)
    ap.add_argument("--results-dir", type=Path, default=None, help="Defaults to <repo-root>/results")
    ap.add_argument("--with-adapters", type=Path, action="append", default=None, help="Repeatable path to unpacked adapter tarball dir(s) for Tier-2 native audit_run_dir")
    ap.add_argument("--require-data", action="store_true", help="Fail if .arena_cache/arena_core/ dataset bundle is absent")
    ap.add_argument("--require-all-adapters", action="store_true", help="With --with-adapters, fail unless all selected runs pass Tier-2")
    ap.add_argument("--runs", type=str, default="", help="Optional comma-separated subset of run slugs to verify")
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    results_dir = args.results_dir.resolve() if args.results_dir is not None else (repo_root / "results")
    selected = [s.strip() for s in args.runs.split(",") if s.strip()] or None
    res = verify_all(
        results_dir,
        repo_root=repo_root,
        with_adapters=args.with_adapters,
        require_data=args.require_data,
        require_all_adapters=args.require_all_adapters,
        selected_runs=selected,
    )
    print(json.dumps(res, indent=2, allow_nan=False))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
