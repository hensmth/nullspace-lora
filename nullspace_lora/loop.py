"""Atomic crash-safe frozen-SHA NullSpace-LoRA v1.3.4 orchestrator, auditor, and CLI."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import shutil
import signal
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from nullspace_lora import config as _cfg
from nullspace_lora import eval_gate as _eg
from nullspace_lora import verifier as _vf
from nullspace_lora.config import ArenaCoreConfig, GenState, resolve_git_sha, sha256_file
from nullspace_lora.eval_gate import evaluate_promotion_gate, run_full_eval
from nullspace_lora.miner import ProofBank, build_nullspace_lora_datasets, load_arena_seed
from nullspace_lora.train import (
    eval_heldout_anchor_kl,
    materialize_gen0_basis_and_pz,
    train_bank_rest_em,
    train_dr_grpo,
)
from nullspace_lora.verifier import (
    HoldoutIndex,
    LeanVerifierPool,
    compute_lora_a_sha256_from_file,
    get_lean_version,
    verify_provenance_chain,
)


def _default_repo_root(repo_root: Path | None = None) -> Path:
    return Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant: {token!r}")
def _read_strict_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(s, parse_constant=_reject_json_constant) for ln in path.read_text(encoding="utf-8").splitlines() if (s := ln.strip())]
    if any(not isinstance(r, dict) for r in rows):
        raise ValueError(f"Expected JSON object in {path}")
    return rows
def _load_strict_gen_state(path: Path) -> GenState:
    json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    return GenState.load(path)
def _load_anchor_texts(anchor_path: Path) -> list[str]:
    return [t for r in _read_strict_jsonl(anchor_path) if (t := str(r.get("text") or "").strip())] if anchor_path.is_file() else []
def _resolve_hf_model_revision(model_id: str) -> str:
    """Best-effort local HF snapshot revision SHA (zero network calls; `""` if unavailable)."""
    if not (mid := str(model_id or "").strip()):
        return ""
    if (p := Path(mid)).is_dir():
        return p.name if (p.parent.name == "snapshots" and len(p.name) >= 7) else ""
    hub = Path(os.environ.get("HF_HUB_CACHE") or (Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface" / "hub"))
    if "/" in mid and (ref := hub / f"models--{mid.replace('/', '--')}" / "refs" / "main").is_file():
        with contextlib.suppress(OSError):
            return ref.read_text(encoding="utf-8").strip()
    with contextlib.suppress(Exception):
        from huggingface_hub import try_to_load_from_cache
        if isinstance(c := try_to_load_from_cache(mid, "config.json"), str) and Path(c).parent.parent.name == "snapshots":
            return Path(c).parent.name
    return ""
def _get_active_adapter_path(state: GenState) -> str | None:
    ap = state.active_adapter_path if isinstance(state.active_adapter_path, str) and state.active_adapter_path.strip() else (state.promoted_history[-1].get("adapter_path") if state.promoted_history else None)
    return ap if isinstance(ap, str) and ap.strip() else None
def _get_training_adapter_path(state: GenState) -> str | None:
    tp = state.training_adapter_path if isinstance(state.training_adapter_path, str) and state.training_adapter_path.strip() else None
    return tp if tp is not None else _get_active_adapter_path(state)
def _record_lineage_sha(state: GenState, sha: str | None) -> None:
    if (val := str(sha or "").strip()) and val not in ("unknown", "grpo_explore") and val not in state.lineage_adapter_sha256s:
        state.lineage_adapter_sha256s.append(val)
def _eval_passed_count(ev: Mapping[str, Any], suite: str) -> int | None:
    sub = ev.get(suite)
    return None if not isinstance(sub, Mapping) else (int(p) if (p := sub.get("passed")) is not None and not isinstance(p, bool) else (sum(int(bool(v)) for v in out.values()) if isinstance((out := sub.get("outcomes")), Mapping) else None))
def _compact_eval_for_ledger(ev: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (v if "passed" in v or (p := _eval_passed_count(ev, k)) is None else {**v, "passed": p}) for k, v in _eg.summarize_eval_compact(ev).items()}
def _atomic_promote_dir(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}.{time.time_ns()}"
    stage_dir, backup_dir = dst_dir.parent / f".{dst_dir.name}.stage.{nonce}", dst_dir.parent / f".{dst_dir.name}.old.{nonce}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    try:
        shutil.copytree(src_dir, stage_dir)
        if dst_dir.exists():
            os.replace(dst_dir, backup_dir)
        os.replace(stage_dir, dst_dir)
        shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if backup_dir.exists() and not dst_dir.exists():
            os.replace(backup_dir, dst_dir)
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise
@contextlib.contextmanager
def _verifier_signal_guard(verifier: LeanVerifierPool) -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    prev: dict[int, Any] = {}
    def _on_signal(signum: int, _frame: Any) -> None:
        try:
            verifier.close()
        finally:
            raise KeyboardInterrupt(f"Received signal {signum}; closed LeanVerifierPool cleanly.")
    for sig_name in ("SIGINT", "SIGTERM"):
        if (sig := getattr(signal, sig_name, None)) is not None:
            with contextlib.suppress(OSError, ValueError):
                prev[int(sig)] = signal.signal(sig, _on_signal)
    try:
        yield
    finally:
        for sig_num, handler in prev.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig_num, handler)
def _sync_provenance_chain(provenance_path: Path, bank_rows: list[dict[str, Any]], *, lean_version: str, seed_sha256: str, holdout_manifest_sha256: str, anchor_sha256: str) -> int:
    recorded = {(str(r.get("statement_hash") or ""), str(r.get("proof_sha256") or "")) for r in _read_strict_jsonl(provenance_path)} if provenance_path.is_file() else set()
    appended = 0
    for rec in bank_rows:
        if (key := (str(rec.get("statement_hash") or ""), str(rec.get("proof_sha256") or ""))) not in recorded:
            _vf.append_provenance_record(provenance_path, rec, lean_version=lean_version, seed_sha256=seed_sha256, holdout_manifest_sha256=holdout_manifest_sha256, anchor_sha256=anchor_sha256)
            recorded.add(key)
            appended += 1
    if not provenance_path.is_file():
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        provenance_path.touch()
    return appended
def run_base_shootout(*, models: list[str], cfg: ArenaCoreConfig, out_path: Path, max_items_per_suite: int | None = 128) -> dict[str, Any]:
    """1-Day BF16 shootout before SHA freeze."""
    results: dict[str, Any] = {}
    with LeanVerifierPool(_cfg.resolve_lean_project_dir(cfg), num_workers=cfg.lean_workers) as verifier, _verifier_signal_guard(verifier):
        for model_id in models:
            t0 = time.perf_counter()
            ev = run_full_eval(model_path=model_id, lora_path=None, manifest_path=Path(cfg.holdout_manifest_path), verifier=verifier, cfg=cfg, include_passk=True, max_items_per_suite=max_items_per_suite)
            elapsed = round(time.perf_counter() - t0, 1)
            c = results[model_id] = {**_eg.summarize_eval_compact(ev), "elapsed_sec": elapsed}
            print(f"[shootout] {model_id} ({elapsed}s): MiniF2F={c['minif2f']['rate']:.3f} (pass@8={c.get('minif2f_pass8', {}).get('pass_at_k', 0.0):.3f}, syn={c['minif2f']['syntax_clean_rate']:.3f}) | OOD={c['pooled_ood']['rate']:.3f} | MATH500={c['hf_math500']['rate']:.3f}", flush=True)
    _cfg.atomic_write_text(out_path, json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results
def _run_milestone_training(*, cfg: ArenaCoreConfig, state: GenState, m_idx: int, rd_dir: Path, basis_dir: Path, pz_path: Path | None, bank: ProofBank, seed_rows: list[dict[str, Any]], anchor_texts: list[str], verifier: LeanVerifierPool, git_sha: str, cfg_sha: str, lean_version: str, seed_sha256: str, manifest_sha256: str, anchor_sha256: str) -> tuple[Path, str, dict[str, Any] | None, list[dict[str, Any]]]:
    """Execute blind continual milestone training: optional `dft_sft` + fused online `Dr.GRPO` micro-iters."""
    train_ad, basis_w = _get_training_adapter_path(state), basis_dir / "adapter_model.safetensors"
    milestone_start_ad = basis_dir if not train_ad else Path(train_ad)
    t_sha = str(state.training_adapter_sha256 or "").strip()
    milestone_start_sha = t_sha if (t_sha and t_sha != "base") else (sha256_file(basis_w) if (milestone_start_ad == basis_dir and basis_w.is_file()) else (sha256_file(mw) if (mw := milestone_start_ad / "adapter_model.safetensors").is_file() else state.active_adapter_sha256))
    _record_lineage_sha(state, milestone_start_sha)
    cur_ad, cur_sha, grpo_ref_ad, eff_pz, sft_meta = milestone_start_ad, milestone_start_sha, milestone_start_ad, (pz_path if cfg.use_arm_f else None), None
    if cfg.ablation == "dft_sft" and len(bank) > 0 and (bank_snapshot := bank.sample_curated_for_training(random.Random(cfg.seed + m_idx * 4099), max_rows=512, new_round_id=f"round-{m_idx - 1:03d}" if m_idx > 0 else None)):
        sft_ad = rd_dir / "sft_adapter"
        sft_meta = train_bank_rest_em(base_model_path=cfg.base_model, bank_rows=bank_snapshot, anchor_texts=anchor_texts, adapter_out_dir=sft_ad, cfg=cfg, branch_seed=cfg.seed + m_idx * 101, init_adapter_dir=cur_ad, pz_cache_path=eff_pz)
        cur_ad, cur_sha, grpo_ref_ad = sft_ad, str(sft_meta.get("adapter_sha256") or cur_sha), sft_ad
        _record_lineage_sha(state, cur_sha)
    prev_ad, prev_sha = cur_ad, cur_sha
    n_micro, min_active, micro_summaries = max(1, int(cfg.mine_prompts_per_round) // max(1, int(cfg.grpo_steps))), (4 if int(cfg.grpo_steps) >= 16 else 1), []
    for u in range(n_micro):
        cooldown_set, micro_ad = {sh for sh, rem in state.zero_cooldown.items() if int(rem) > 0}, rd_dir / f"micro_{u:02d}_adapter"
        gm = train_dr_grpo(
            base_model_path=cfg.base_model, init_adapter_dir=cur_ad, init_adapter_sha256=cur_sha, seed_rows=seed_rows, frontier_rows=None, anchor_texts=anchor_texts, bank=bank, verifier=verifier, adapter_out_dir=micro_ad, cfg=cfg,
            round_index=m_idx * n_micro + u, branch_seed=cfg.seed + m_idx * 1000 + u * 31, generation=state.generation, git_sha=git_sha, config_sha256=cfg_sha, ref_adapter_dir=grpo_ref_ad, pz_cache_path=eff_pz,
            cooldown_hashes=cooldown_set, lean_version=lean_version, seed_sha256=seed_sha256, holdout_manifest_sha256=manifest_sha256, anchor_sha256=anchor_sha256, minimize_for_sft=(cfg.ablation == "dft_sft"), round_id_tag=f"round-{m_idx:03d}-u{u:02d}-grpo",
        )
        state.zero_cooldown = {**{sh: int(rem) - 1 for sh, rem in state.zero_cooldown.items() if int(rem) - 1 > 0}, **{s: 2 for sh in (gm.get("zero_solve_hashes") or ()) if (s := str(sh or "").strip())}}
        state.mine_cursor += int(gm.get("prompts_sampled", cfg.grpo_steps))
        rollout_bad = (float(gm.get("train_trunc_frac", 0.0)) > 0.25) or (float(gm.get("train_loop_frac", 0.0)) > 0.15)
        reverted_prev = False
        if rollout_bad:
            cur_ad, cur_sha, accepted, reverted_prev = prev_ad, prev_sha, False, True
        else:
            accepted = int(gm.get("active_groups", 0)) >= min_active and float(gm.get("mean_kl", 0.0)) <= 0.50 and float(gm.get("end_kl", gm.get("mean_kl", 0.0))) <= 0.65
            if accepted:
                m_sha = str(gm.get("adapter_sha256") or (sha256_file(w) if (w := micro_ad / "adapter_model.safetensors").is_file() else cur_sha))
                prev_ad, prev_sha, cur_ad, cur_sha = cur_ad, cur_sha, micro_ad, m_sha
                _record_lineage_sha(state, cur_sha)
        micro_summaries.append({**{k: v for k, v in gm.items() if k not in ("zero_solve_hashes", "frontier_hashes")}, "micro_index": u, "zero_solve_count": len(gm.get("zero_solve_hashes") or ()), "frontier_count": len(gm.get("frontier_hashes") or ()), "micro_skipped": not accepted, "reverted_prev": reverted_prev})
    cand_ad = rd_dir / "candidate_adapter"
    _atomic_promote_dir(cur_ad, cand_ad)
    return cand_ad, cur_sha, sft_meta, micro_summaries
def _verify_or_materialize_gen0_basis(*, cfg: ArenaCoreConfig, state: GenState, resuming: bool, work: Path, anchor_texts: list[str], lean_version: str, seed_sha256: str, manifest_sha256: str, anchor_sha256: str) -> tuple[Path, Path]:
    """Verify frozen data/basis SHAs on resume, or materialize immutable `gen-0` basis + `P_z` once."""
    basis_dir, pz_path = work / "gen_000_basis_adapter", work / "arm_f_pz_gen0.safetensors"
    basis_w = basis_dir / "adapter_model.safetensors"
    if resuming:
        for label, saved, cur in (("lean_version", state.lean_version, lean_version), ("seed_sha256", state.seed_sha256, seed_sha256), ("holdout_manifest_sha256", state.holdout_manifest_sha256, manifest_sha256), ("anchor_sha256", state.anchor_sha256, anchor_sha256)):
            if saved and saved != cur:
                raise RuntimeError(f"Frozen-SHA violation on resume: {label} mismatch ({saved[:32]} != {cur[:32]})")
        if state.arm_f_pz_sha256 and cfg.use_arm_f and (not pz_path.is_file() or sha256_file(pz_path) != state.arm_f_pz_sha256):
            raise RuntimeError("Frozen-SHA violation on resume: arm_f_pz_gen0.safetensors missing or modified")
        if basis_w.is_file() and len(state.lineage_adapter_sha256s) > 1 and sha256_file(basis_w) not in state.lineage_adapter_sha256s:
            raise RuntimeError("Frozen-SHA violation on resume: gen_000_basis_adapter modified")
    state.lean_version, state.seed_sha256, state.holdout_manifest_sha256, state.anchor_sha256 = state.lean_version or lean_version, state.seed_sha256 or seed_sha256, state.holdout_manifest_sha256 or manifest_sha256, state.anchor_sha256 or anchor_sha256
    for sha in ("base", state.active_adapter_sha256, state.training_adapter_sha256):
        _record_lineage_sha(state, sha)
    if not basis_w.is_file() or (cfg.use_arm_f and bool(anchor_texts) and not pz_path.is_file()):
        if resuming and state.gen0_eval:
            raise RuntimeError("Frozen-SHA violation on resume: gen_000_basis_adapter or P_z cache missing")
        b_meta = materialize_gen0_basis_and_pz(base_model_path=cfg.base_model, anchor_texts=anchor_texts, basis_adapter_dir=basis_dir, pz_cache_path=pz_path, cfg=cfg)
        _record_lineage_sha(state, str(b_meta.get("basis_adapter_sha256") or b_meta.get("adapter_sha256") or (sha256_file(basis_w) if basis_w.is_file() else "")))
        if pz_sha := str(b_meta.get("arm_f_pz_sha256") or b_meta.get("pz_sha256") or (sha256_file(pz_path) if pz_path.is_file() else "")):
            state.arm_f_pz_sha256 = pz_sha
    else:
        _record_lineage_sha(state, sha256_file(basis_w))
        state.arm_f_pz_sha256 = state.arm_f_pz_sha256 or (sha256_file(pz_path) if pz_path.is_file() else "")
    return basis_dir, pz_path
def run_nullspace_lora_loop(cfg: ArenaCoreConfig, *, repo_root: Path | None = None, require_clean_git: bool = True) -> dict[str, Any]:
    """Execute frozen-SHA blind continual online RLVR milestones (`gen-0 -> gen-K`, zero holdout rollback)."""
    git_sha, is_dirty = resolve_git_sha(_default_repo_root(repo_root), require_clean=require_clean_git)
    cfg_sha, work, hf_rev = cfg.config_sha256(), Path(cfg.work_dir), _resolve_hf_model_revision(cfg.base_model)
    work.mkdir(parents=True, exist_ok=True)
    state_path, ledger_path, provenance_path, frozen_cfg_path, wins_path, bank_path = work / "gen_state.json", work / "ledger.jsonl", work / "provenance.jsonl", work / "frozen_config.yaml", work / "new_holdout_wins.jsonl", work / "proof_bank.jsonl"
    seed_path, manifest_path, anchor_path = Path(cfg.seed_path), Path(cfg.holdout_manifest_path), Path(cfg.anchor_path)
    seed_rows, holdout_index, anchor_texts = load_arena_seed(seed_path), HoldoutIndex.from_manifest(manifest_path), _load_anchor_texts(anchor_path)
    seed_sha256, manifest_sha256, anchor_sha256 = sha256_file(seed_path), sha256_file(manifest_path), (sha256_file(anchor_path) if anchor_path.is_file() else "")
    lean_dir, resuming = _cfg.resolve_lean_project_dir(cfg), state_path.is_file()
    lean_version = get_lean_version(lean_dir)
    if resuming:
        state = _load_strict_gen_state(state_path)
        if state.git_sha != git_sha or state.config_sha256 != cfg_sha:
            raise RuntimeError(f"Frozen-SHA violation on resume: state=({state.git_sha[:10]}, {state.config_sha256[:10]}) != current=({git_sha[:10]}, {cfg_sha[:10]})")
        state.active_adapter_path, state.hf_model_revision = _get_active_adapter_path(state), state.hf_model_revision or hf_rev
    else:
        state = GenState(generation=0, round_index=0, mine_cursor=0, active_model_path=cfg.base_model, active_adapter_path=None, active_adapter_sha256="base", training_adapter_path=None, training_adapter_sha256="", git_sha=git_sha, config_sha256=cfg_sha, hf_model_revision=hf_rev, lean_version=lean_version, seed_sha256=seed_sha256, holdout_manifest_sha256=manifest_sha256, anchor_sha256=anchor_sha256, arm_f_pz_sha256="", lineage_adapter_sha256s=["base"])
    basis_dir, pz_path = _verify_or_materialize_gen0_basis(cfg=cfg, state=state, resuming=resuming, work=work, anchor_texts=anchor_texts, lean_version=lean_version, seed_sha256=seed_sha256, manifest_sha256=manifest_sha256, anchor_sha256=anchor_sha256)
    if not resuming or not frozen_cfg_path.is_file():
        cfg.save_yaml(frozen_cfg_path)
    bank = ProofBank(bank_path, holdout_index)
    stamp = {"git_sha": git_sha, "git_dirty": is_dirty, "config_sha256": cfg_sha, "hf_model_revision": state.hf_model_revision, "seed": cfg.seed, "lean_version": lean_version, "seed_sha256": seed_sha256, "holdout_manifest_sha256": manifest_sha256, "anchor_sha256": anchor_sha256, "arm_f_pz_sha256": state.arm_f_pz_sha256, "ablation": cfg.ablation}
    with LeanVerifierPool(lean_dir, num_workers=cfg.lean_workers) as verifier, _verifier_signal_guard(verifier):
        if not state.gen0_eval:
            print(f"[nullspace-lora] Evaluating gen-0 base model: {cfg.base_model}", flush=True)
            g0_ev = run_full_eval(model_path=cfg.base_model, lora_path=None, manifest_path=manifest_path, verifier=verifier, cfg=cfg, include_passk=True, include_fimo_report=True)
            state.gen0_eval, state.baseline_eval, state.active_model_path = g0_ev, g0_ev, cfg.base_model
            _eg.append_strict_ledger_row(ledger_path, {"event": "gen0_baseline", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **stamp, "base_model": cfg.base_model, "generation": 0, "anchor_retention": {"anchor_kl_vs_gen0": 0.0, "n_anchors": len(anchor_texts)}, "eval": _compact_eval_for_ledger(g0_ev)})
            state.save(state_path)
        while state.round_index < cfg.max_rounds:
            t_rd, m_idx = time.perf_counter(), state.round_index
            rd_dir = work / f"round_{m_idx:03d}"
            shutil.rmtree(rd_dir, ignore_errors=True)
            rd_dir.mkdir(parents=True, exist_ok=True)
            try:
                staging_bank_p, staging_prov_p = rd_dir / "proof_bank.staging.jsonl", rd_dir / "provenance.staging.jsonl"
                if bank_path.is_file():
                    shutil.copy2(bank_path, staging_bank_p)
                stage_bank = ProofBank(staging_bank_p, holdout_index)
                print(f"[nullspace-lora] === Milestone {m_idx:03d} | gen-{state.generation} -> gen-{state.generation + 1} | ablation={cfg.ablation} | bank={len(stage_bank)} | cursor={state.mine_cursor} ===", flush=True)
                cand_ad, cur_sha, sft_meta, micro_summaries = _run_milestone_training(cfg=cfg, state=state, m_idx=m_idx, rd_dir=rd_dir, basis_dir=basis_dir, pz_path=pz_path, bank=stage_bank, seed_rows=seed_rows, anchor_texts=anchor_texts, verifier=verifier, git_sha=git_sha, cfg_sha=cfg_sha, lean_version=lean_version, seed_sha256=seed_sha256, manifest_sha256=manifest_sha256, anchor_sha256=anchor_sha256)
                cand_ev = run_full_eval(model_path=cfg.base_model, lora_path=str(cand_ad), manifest_path=manifest_path, verifier=verifier, cfg=cfg, include_passk=True, include_fimo_report=(m_idx + 1 >= cfg.max_rounds))
                anchor_ret = eval_heldout_anchor_kl(base_model_path=cfg.base_model, adapter_dir=cand_ad, anchor_texts=anchor_texts, cfg=cfg)
                gate = evaluate_promotion_gate(baseline_eval=state.baseline_eval, gen0_eval=state.gen0_eval, candidate_eval=cand_ev, e_threshold=cfg.e_gate_threshold, check_passk=True)
                if provenance_path.is_file():
                    shutil.copy2(provenance_path, staging_prov_p)
                _sync_provenance_chain(staging_prov_p, stage_bank.rows(), lean_version=lean_version, seed_sha256=seed_sha256, holdout_manifest_sha256=manifest_sha256, anchor_sha256=anchor_sha256)
                prov_rows = _read_strict_jsonl(staging_prov_p) if staging_prov_p.is_file() else []
                prov_audit = verify_provenance_chain(prov_rows, holdout_index, expected_git_sha=git_sha, expected_config_sha256=cfg_sha, expected_lean_version=lean_version, expected_seed_sha256=seed_sha256, expected_holdout_manifest_sha256=manifest_sha256, expected_anchor_sha256=anchor_sha256, allowed_adapter_sha256s=set(state.lineage_adapter_sha256s), require_chain=True)
                if not prov_audit["ok"]:
                    raise RuntimeError(f"Provenance audit failed at milestone {m_idx:03d}: {prov_audit['violations'][:3]}")
                gate_passed, ms_dir, new_wins = bool(gate["promote"]), work / f"milestone_{m_idx + 1:03d}_adapter", []
                _atomic_promote_dir(cand_ad, ms_dir)
                state.training_adapter_path, state.training_adapter_sha256 = str(ms_dir), cur_sha
                _record_lineage_sha(state, cur_sha)
                if gate_passed:
                    next_gen, champ_dir = state.generation + 1, work / f"gen_{state.generation + 1:03d}_adapter"
                    _atomic_promote_dir(cand_ad, champ_dir)
                    state.generation, state.active_model_path, state.active_adapter_path, state.active_adapter_sha256, state.baseline_eval = next_gen, cfg.base_model, str(champ_dir), cur_sha, cand_ev
                    state.promoted_history.append({"generation": next_gen, "round_index": m_idx, "model_path": cfg.base_model, "adapter_path": str(champ_dir), "adapter_sha256": cur_sha, "gate_passed": True, "combined_e": gate["combined_e"], "gen0_combined_e": gate["gen0_combined_e"], "anchor_kl_vs_gen0": float(anchor_ret.get("anchor_kl_vs_gen0", 0.0))})
                    existing_wins = {(str(r.get("suite")), str(r.get("id"))) for r in _read_strict_jsonl(wins_path)} if wins_path.is_file() else set()
                    new_wins = _eg.extract_new_holdout_wins(state.gen0_eval, cand_ev, generation=next_gen, round_index=m_idx, adapter_sha256=cur_sha, git_sha=git_sha, existing_keys=existing_wins)
                    for win in new_wins:
                        _eg.append_strict_ledger_row(wins_path, win)
                if len(stage_bank) > 0 and not staging_bank_p.is_file():
                    stage_bank.save()
                wall_sec, bank_total = round(time.perf_counter() - t_rd, 1), len(stage_bank)
                train_summary = {"adapter_sha256": cur_sha, "n_micro": len(micro_summaries), "micro_accepted": sum(1 for m in micro_summaries if not m["micro_skipped"]), **({"sft": sft_meta} if sft_meta is not None else {})}
                if staging_bank_p.is_file():
                    os.replace(staging_bank_p, bank_path)
                os.replace(staging_prov_p, provenance_path)
                _eg.append_strict_ledger_row(ledger_path, {
                    "event": "round_complete", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "round_index": m_idx, "generation_after": state.generation,
                    "gate_passed": gate_passed, "promoted": gate_passed, "milestone_advanced": True, **stamp, "mine_cursor_after": state.mine_cursor, "bank_total": bank_total,
                    "active_model_path": state.active_model_path, "active_adapter_path": _get_active_adapter_path(state), "active_adapter_sha256": state.active_adapter_sha256,
                    "training_adapter_path": str(ms_dir), "training_adapter_sha256": cur_sha,
                    "wall_sec": wall_sec, "train": train_summary, "micro_iters": micro_summaries, "anchor_retention": anchor_ret, "new_holdout_wins_count": len(new_wins),
                    "gate": gate, "provenance_ok": True, "eval": _compact_eval_for_ledger(cand_ev),
                })
                state.round_index = m_idx + 1
                state.save(state_path)
                bank = ProofBank(bank_path, holdout_index)
                print(f"[nullspace-lora] Milestone {m_idx:03d} DONE ({wall_sec}s) | gen={state.generation} | gate_passed={gate_passed} | comb_e={gate['combined_e']:.2f} | g0_e={gate['gen0_combined_e']:.2f} | mf=+{gate['minif2f_n10']}/-{gate['minif2f_n01']} | ood=+{gate['ood_n10']}/-{gate['ood_n01']} | anc_kl={float(anchor_ret.get('anchor_kl_vs_gen0', 0.0)):.4f} | math_drop={gate['math500_drop_vs_gen0']:+.4f}", flush=True)
            finally:
                shutil.rmtree(rd_dir, ignore_errors=True)
    return {"final_generation": state.generation, "rounds_completed": state.round_index, "bank_total": len(bank), "git_sha": git_sha, "config_sha256": cfg_sha, "ledger_path": str(ledger_path)}
def _resolve_audit_path(raw_path: str, root: Path) -> Path:
    return p if ((p := Path(raw_path)).is_file() or p.is_absolute()) else (root / p)
def _try_load(path: Path, loader: Any, missing_tag: str, err_tag: str, violations: list[str]) -> Any:
    if not path.is_file():
        violations.append(missing_tag)
        return None
    try:
        return loader(path)
    except Exception as exc:
        violations.append(f"{err_tag}:{exc}")
        return None
def _audit_proof_bank(bank_rows: list[dict[str, Any]], prov_rows: list[dict[str, Any]], prov_ok: bool, holdout_index: HoldoutIndex | None, violations: list[str]) -> None:
    prov_keys, flagged = ({(str(r.get("statement_hash") or ""), str(r.get("proof_sha256") or "")) for r in prov_rows} if prov_ok else set()), False
    for i, br in enumerate(bank_rows):
        hdr, body, sh, psha = str(br.get("theorem_header") or ""), str(br.get("proof_body") or ""), str(br.get("statement_hash") or ""), str(br.get("proof_sha256") or "")
        hdr_ok, (ok_s, s_err), bad_ax = _vf.is_safe_lean_header(hdr), _vf.static_check_proof_body(body), set(br.get("axioms") or []) - _vf.ALLOWED_AXIOMS
        violations.extend(f"proof_bank[{i}]:{tag}" for bad, tag in (
            (br.get("external_teacher") is not False, "external_teacher_not_false"), (sh != _vf.statement_hash(hdr), "statement_hash_mismatch"),
            (psha != hashlib.sha256(body.encode("utf-8")).hexdigest(), "proof_sha256_mismatch"), (not (hdr_ok[0] if isinstance(hdr_ok, tuple) else bool(hdr_ok)), "unsafe_header"),
            (not ok_s, f"static:{s_err}"), (holdout_index is not None and (holdout_index.is_contaminated(hdr) or holdout_index.is_contaminated(body)), "holdout_contamination"),
            (bool(bad_ax), f"disallowed_axioms:{sorted(bad_ax)}"),
        ) if bad)
        if (sh, psha) not in prov_keys and not flagged:
            violations.append("proof_bank_unprovenanced_row")
            flagged = True
def _audit_adapters_and_ledger(work: Path, root: Path, state: GenState, ledger_rows: list[dict[str, Any]], violations: list[str], paired: tuple[int, int, int, int, float]) -> None:
    basis_w, checked_a0 = work / "gen_000_basis_adapter" / "adapter_model.safetensors", set()
    basis_a0 = compute_lora_a_sha256_from_file(basis_w) if basis_w.is_file() else ""
    if state.round_index > 0 or state.generation > 0:
        if not basis_w.is_file():
            violations.append("missing_gen0_basis_adapter")
        else:
            if len(state.lineage_adapter_sha256s) > 1 and sha256_file(basis_w) not in state.lineage_adapter_sha256s:
                violations.append("gen0_basis_adapter_not_in_lineage")
            if not basis_a0:
                violations.append("missing_basis_lora_a")
    def _check_ad(raw_path: Any, exp_sha: str, tag: str) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip() or not (ad_w := (p if ((p := Path(raw_path)).is_dir() or p.is_absolute()) else (root / p)) / "adapter_model.safetensors").is_file():
            violations.append(f"missing_adapter:{tag}")
            return
        if not exp_sha or sha256_file(ad_w) != exp_sha:
            violations.append(f"adapter_sha256_mismatch:{tag}")
        checked_a0.add(ad_w.resolve())
        if basis_a0 and compute_lora_a_sha256_from_file(ad_w) != basis_a0:
            violations.append(f"lora_a_invariance_violation:{tag}")
    for i, entry in enumerate(state.promoted_history):
        _check_ad(entry.get("adapter_path"), str(entry.get("adapter_sha256") or ""), f"promoted[{i}]")
    for raw_p, exp_s, tag in ((state.active_adapter_path, state.active_adapter_sha256, "active"), (state.training_adapter_path, state.training_adapter_sha256, "training")):
        if isinstance(raw_p, str) and raw_p.strip():
            _check_ad(raw_p, str(exp_s or ""), tag)
    if basis_a0:
        violations.extend(f"lora_a_invariance_violation:{g.name}" for g in sorted(work.glob("gen_[0-9][0-9][0-9]_adapter")) if (gw := g / "adapter_model.safetensors").is_file() and gw.resolve() not in checked_a0 and compute_lora_a_sha256_from_file(gw) != basis_a0)
    def _check_ev(st_ev: Mapping[str, Any], led_ev: Mapping[str, Any], pfx: str, *, req: bool) -> None:
        for suite in ("minif2f", "pooled_ood"):
            if (lr_p := _eval_passed_count(led_ev, suite)) is None and not req:
                continue
            st_sub, st_p = st_ev.get(suite), _eval_passed_count(st_ev, suite)
            st_out = sum(int(bool(v)) for v in st_sub["outcomes"].values()) if isinstance(st_sub, Mapping) and isinstance(st_sub.get("outcomes"), Mapping) else st_p
            if st_p is None or lr_p is None or st_p != lr_p or st_out != lr_p:
                violations.append(f"{pfx}:{suite}:{st_p}/{st_out}!={lr_p}")
    round_rows, g0_rows = [r for r in ledger_rows if r.get("event") == "round_complete"], [r for r in ledger_rows if r.get("event") == "gen0_baseline"]
    promoted_rows, (mf_10, mf_01, ood_10, ood_01, comb_e) = [r for r in round_rows if bool(r.get("promoted"))], paired
    last_rd, last_prom = (round_rows[-1] if round_rows else None), (promoted_rows[-1] if promoted_rows else None)
    g0_led = g0_rows[0].get("eval") if (g0_rows and isinstance(g0_rows[0].get("eval"), Mapping)) else None
    exp_act = str(last_prom.get("active_adapter_sha256") or "") if last_prom else "base"
    lg = last_prom.get("gate") if (last_prom and isinstance(last_prom.get("gate"), Mapping)) else {}
    ga, last_t = (last_rd.get("generation_after") if last_rd else None), (str(last_rd.get("training_adapter_sha256") or "") if last_rd else "")
    lg_e, hg_e = lg.get("gen0_combined_e"), (state.promoted_history[-1].get("gen0_combined_e") if state.promoted_history else None)
    def _e_bad(raw: Any) -> bool:
        return isinstance(raw, bool) or not isinstance(raw, (int, float)) or abs(float(raw) - comb_e) > 1e-4 * max(1.0, abs(comb_e))
    violations.extend(tag for bad, tag in (
        (len(state.promoted_history) != state.generation or (bool(ledger_rows) and state.generation != len(promoted_rows)), f"state_ledger_promoted_count_mismatch:hist={len(state.promoted_history)},gen={state.generation},ledger={len(promoted_rows)}"),
        (last_rd is not None and (isinstance(ga, bool) or not isinstance(ga, int) or ga != state.generation), f"state_ledger_generation_mismatch:{state.generation}!={ga}"),
        ((bool(ledger_rows) and str(state.active_adapter_sha256 or "") != exp_act) or (last_rd is not None and str(last_rd.get("active_adapter_sha256") or "") != str(state.active_adapter_sha256 or "")), "state_ledger_adapter_sha256_mismatch"),
        (bool(last_t) and bool(state.training_adapter_sha256) and last_t != state.training_adapter_sha256, "state_ledger_training_adapter_sha256_mismatch"),
        (state.generation == 0 and any((mf_10, mf_01, ood_10, ood_01)), f"forged_discordant_counts_zero_gen:{mf_10},{mf_01},{ood_10},{ood_01}"),
        (lg_e is not None and _e_bad(lg_e), f"state_ledger_gen0_e_mismatch:{comb_e:.6g}!={lg_e}"),
        (state.generation == 1 and all(k in lg for k in ("minif2f_n10", "minif2f_n01", "ood_n10", "ood_n01")) and (lg["minif2f_n10"], lg["minif2f_n01"], lg["ood_n10"], lg["ood_n01"]) != (mf_10, mf_01, ood_10, ood_01), "state_ledger_discordant_counts_mismatch"),
        (hg_e is not None and _e_bad(hg_e), f"state_history_gen0_e_mismatch:{comb_e:.6g}!={hg_e}"),
    ) if bad)
    if last_prom is not None:
        _check_ev(state.baseline_eval or {}, last_prom.get("eval") if isinstance(last_prom.get("eval"), Mapping) else {}, "state_ledger_eval_mismatch", req=True)
    elif g0_led is not None:
        _check_ev(state.baseline_eval or {}, g0_led, "state_ledger_eval_mismatch", req=bool(state.gen0_eval))
    if g0_led is not None:
        _check_ev(state.gen0_eval or {}, g0_led, "state_ledger_gen0_eval_mismatch", req=False)
    for suite in ("minif2f", "pooled_ood"):
        g0_o, fin_o = ((state.gen0_eval or {}).get(suite) or {}).get("outcomes"), ((state.baseline_eval or {}).get(suite) or {}).get("outcomes")
        if isinstance(g0_o, Mapping) and isinstance(fin_o, Mapping):
            if set(g0_o) != set(fin_o):
                violations.append(f"eval_outcome_keys_mismatch:{suite}")
            elif any(not isinstance(v, (bool, int)) or int(v) not in (0, 1) for v in (*g0_o.values(), *fin_o.values())):
                violations.append(f"invalid_eval_outcome_values:{suite}")
def audit_run_dir(work_dir: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    """Fail-closed auditor closing all 8 red-team vectors across config, state, ledger, bank, adapters, and provenance."""
    work, root = Path(work_dir), _default_repo_root(repo_root)
    if not work.is_dir():
        return {"ok": False, "work_dir": str(work), "violations": ["missing_work_dir"]}
    violations: list[str] = []
    cfg: ArenaCoreConfig | None = _try_load(work / "frozen_config.yaml", ArenaCoreConfig.from_yaml, "missing_frozen_config", "invalid_frozen_config", violations)
    state: GenState | None = _try_load(work / "gen_state.json", _load_strict_gen_state, "missing_gen_state", "invalid_gen_state", violations)
    cfg_sha = cfg.config_sha256() if cfg is not None else ""
    if state is not None:
        violations.extend(tag for bad, tag in ((not state.git_sha or state.git_sha == "unknown", "invalid_state_git_sha"), (bool(cfg_sha and state.config_sha256 != cfg_sha), "state_config_sha256_mismatch")) if bad)
    ledger_rows: list[dict[str, Any]] = _try_load(work / "ledger.jsonl", _read_strict_jsonl, "missing_ledger", "ledger_strict_json_error", violations) or []
    round_rows = [r for r in ledger_rows if r.get("event") == "round_complete"]
    if any_dirty := any(bool(r.get("git_dirty")) for r in ledger_rows):
        violations.append("dirty_git_history")
    if (work / "ledger.jsonl").is_file() and not ledger_rows and not any(v.startswith("ledger_strict_json_error") for v in violations):
        violations.append("empty_ledger")
    elif ledger_rows:
        git_shas, cfg_shas = {str(r.get("git_sha") or "") for r in ledger_rows}, {str(r.get("config_sha256") or "") for r in ledger_rows}
        lean_vers = {lv for r in ledger_rows if (lv := str(r.get("lean_version") or "").strip())}
        rd_idxs, has_g0 = [r.get("round_index") for r in round_rows], any(r.get("event") == "gen0_baseline" for r in ledger_rows)
        bad_rds = any(isinstance(x, bool) or not isinstance(x, int) for x in rd_idxs) or rd_idxs != list(range(len(rd_idxs)))
        violations.extend(tag for bad, tag in (
            (not has_g0, "missing_gen0_baseline"), (len(git_shas) != 1 or "" in git_shas or "unknown" in git_shas, f"ledger_non_immutable_git_sha:{sorted(git_shas)}"),
            (len(cfg_shas) != 1 or "" in cfg_shas, f"ledger_non_immutable_config_sha:{sorted(cfg_shas)}"),
            (bool(lean_vers) and (len(lean_vers) != 1 or (state is not None and bool(state.lean_version) and lean_vers != {state.lean_version})), f"ledger_lean_version_mismatch:{sorted(lean_vers)}"),
            (state is not None and git_shas != {state.git_sha}, "ledger_state_git_sha_mismatch"), (bool(cfg_sha and cfg_shas != {cfg_sha}), "ledger_config_sha256_mismatch"),
            (bad_rds, f"ledger_non_contiguous_rounds:{rd_idxs}"), (state is not None and len(rd_idxs) != state.round_index, f"ledger_round_count_mismatch:{len(rd_idxs)}!={state.round_index if state else 0}"),
        ) if bad)
    holdout_index: HoldoutIndex | None = None
    if cfg is not None:
        man_p, seed_p, anc_p, pz_p = _resolve_audit_path(cfg.holdout_manifest_path, root), _resolve_audit_path(cfg.seed_path, root), _resolve_audit_path(cfg.anchor_path, root), work / "arm_f_pz_gen0.safetensors"
        holdout_index = _try_load(man_p, HoldoutIndex.from_manifest, "missing_holdout_manifest", "invalid_holdout_manifest", violations)
        has_run = state is not None and (state.round_index > 0 or state.generation > 0 or bool(ledger_rows))
        violations.extend(tag for bad, tag in (
            (has_run and not state.holdout_manifest_sha256, "missing_state_holdout_manifest_sha256"),
            (holdout_index is not None and state is not None and bool(state.holdout_manifest_sha256) and sha256_file(man_p) != state.holdout_manifest_sha256, "holdout_manifest_sha256_mismatch"),
            (not seed_p.is_file(), "missing_seed_file"),
            (has_run and not state.seed_sha256, "missing_state_seed_sha256"),
            (seed_p.is_file() and state is not None and bool(state.seed_sha256) and sha256_file(seed_p) != state.seed_sha256, "seed_sha256_mismatch"),
            ((cfg.use_arm_f or (state is not None and bool(state.anchor_sha256))) and not anc_p.is_file(), "missing_anchor_file"),
            (has_run and cfg.use_arm_f and not state.anchor_sha256, "missing_state_anchor_sha256"),
            (anc_p.is_file() and state is not None and bool(state.anchor_sha256) and sha256_file(anc_p) != state.anchor_sha256, "anchor_sha256_mismatch"),
            (has_run and cfg.use_arm_f and (state.round_index > 0 or state.generation > 0) and not state.arm_f_pz_sha256, "missing_state_arm_f_pz_sha256"),
            (state is not None and cfg.use_arm_f and bool(state.arm_f_pz_sha256) and (not pz_p.is_file() or sha256_file(pz_p) != state.arm_f_pz_sha256), "arm_f_pz_sha256_mismatch"),
            (state is not None and (state.round_index > 0 or state.generation > 0) and not state.lean_version, "missing_state_lean_version"),
        ) if bad)
    bank_p, prov_p = work / "proof_bank.jsonl", work / "provenance.jsonl"
    bank_rows: list[dict[str, Any]] = (_try_load(bank_p, _read_strict_jsonl, "missing_proof_bank", "proof_bank_strict_json_error", violations) or []) if bank_p.is_file() else []
    need_prov, prov_rows, prov_load_err = bool(bank_rows) or (state is not None and (state.round_index > 0 or state.generation > 0)), [], False
    if prov_p.is_file():
        n_before = len(violations)
        prov_rows = _try_load(prov_p, _read_strict_jsonl, "missing_provenance", "provenance_strict_json_error", violations) or []
        prov_load_err = len(violations) > n_before
    elif need_prov:
        violations.append("missing_provenance")
    prov_audit: dict[str, Any] = {"checked": 0, "ok": (not need_prov and not prov_p.is_file()), "violations": []}
    if prov_p.is_file() and not prov_load_err and holdout_index is not None and state is not None:
        prov_audit = verify_provenance_chain(prov_rows, holdout_index, expected_git_sha=state.git_sha, expected_config_sha256=cfg_sha or None, expected_lean_version=state.lean_version or None, expected_seed_sha256=state.seed_sha256 or None, expected_holdout_manifest_sha256=state.holdout_manifest_sha256 or None, expected_anchor_sha256=state.anchor_sha256 or None, allowed_adapter_sha256s=set(state.lineage_adapter_sha256s), require_chain=True)
        if not prov_audit["ok"]:
            violations.extend(f"provenance:{v}" for v in prov_audit["violations"])
        if state.generation > 0 and not prov_rows:
            violations.append("missing_provenance_for_promoted_run")
            prov_audit["ok"] = False
    if bank_rows:
        _audit_proof_bank(bank_rows, prov_rows, bool(prov_audit.get("ok", False)), holdout_index, violations)
    g0_ev, fin_ev = (state.gen0_eval if state else {}) or {}, (state.baseline_eval if state else {}) or {}
    mf_10, mf_01, mf_n = _eg.paired_discordant_counts((g0_ev.get("minif2f") or {}).get("outcomes") or {}, (fin_ev.get("minif2f") or {}).get("outcomes") or {})
    ood_10, ood_01, ood_n = _eg.paired_discordant_counts((g0_ev.get("pooled_ood") or {}).get("outcomes") or {}, (fin_ev.get("pooled_ood") or {}).get("outcomes") or {})
    (mf_e, mf_p), (ood_e, ood_p), (comb_e, comb_p) = _eg.mcnemar_e_value(mf_10, mf_01), _eg.mcnemar_e_value(ood_10, ood_01), _eg.mcnemar_e_value(mf_10 + ood_10, mf_01 + ood_01)
    if state is not None:
        _audit_adapters_and_ledger(work, root, state, ledger_rows, violations, (mf_10, mf_01, ood_10, ood_01, comb_e))
    report = {
        "ok": len(violations) == 0, "work_dir": str(work), "git_sha": state.git_sha if state else "", "config_sha256": cfg_sha, "clean_git": not any_dirty,
        "final_generation": state.generation if state else 0, "rounds_completed": state.round_index if state else 0, "milestones_gate_passed": sum(1 for r in round_rows if r.get("gate_passed") or r.get("promoted")),
        "ledger_rows": len(ledger_rows), "provenance_checked": int(prov_audit.get("checked", 0)), "provenance_ok": bool(prov_audit.get("ok", False)),
        "cumulative": {"minif2f": {"n10": mf_10, "n01": mf_01, "net": mf_10 - mf_01, "n": mf_n, "e": mf_e, "p1s": mf_p}, "pooled_ood": {"n10": ood_10, "n01": ood_01, "net": ood_10 - ood_01, "n": ood_n, "e": ood_e, "p1s": ood_p}, "combined": {"n10": mf_10 + ood_10, "n01": mf_01 + ood_01, "net": (mf_10 + ood_10) - (mf_01 + ood_01), "e": comb_e, "p1s": comb_p}},
        "violations": violations[:50],
    }
    _cfg.atomic_write_text(work / "audit_report.json", json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NullSpace-LoRA v1.3.4 (< 4K LOC) Lean 4 BF16 Continual Engine")
    parser.add_argument("mode", choices=["build-data", "shootout", "run", "audit"])
    parser.add_argument("--config", type=Path, default=None)
    for flag, tp in (("--base-model", str), ("--work-dir", str), ("--ablation", str), ("--max-rounds", int), ("--seed", int), ("--lean-project-dir", str), ("--lean-workers", int)):
        parser.add_argument(flag, type=tp, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--shootout-models", type=str, default="deepseek-ai/DeepSeek-Prover-V1.5-SFT")
    parser.add_argument("--shootout-max-items", type=int, default=128)
    args = parser.parse_args(argv)
    if args.mode == "build-data":
        print(json.dumps(build_nullspace_lora_datasets(seed=args.seed or 42, **{k: v for k in ("lean_project_dir", "lean_workers") if (v := getattr(args, k)) is not None}), indent=2), flush=True)
        return 0
    if args.mode == "audit":
        report = audit_run_dir(Path(args.work_dir or (ArenaCoreConfig.from_yaml(args.config).work_dir if args.config else ArenaCoreConfig().work_dir)))
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
        return 0 if report["ok"] else 1
    cfg = ArenaCoreConfig(**{**(ArenaCoreConfig.from_yaml(args.config).to_dict() if args.config else ArenaCoreConfig().to_dict()), **{f: v for f in ("base_model", "work_dir", "ablation", "max_rounds", "seed", "lean_project_dir", "lean_workers") if (v := getattr(args, f)) is not None}})
    if args.mode == "shootout":
        run_base_shootout(models=[m.strip() for m in args.shootout_models.split(",") if m.strip()], cfg=cfg, out_path=Path(cfg.work_dir) / "shootout_results.json", max_items_per_suite=args.shootout_max_items if args.shootout_max_items > 0 else None)
        return 0
    print(json.dumps(run_nullspace_lora_loop(cfg, require_clean_git=not args.allow_dirty), indent=2), flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
