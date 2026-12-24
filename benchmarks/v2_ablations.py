#!/usr/bin/env python3
"""Checkpoint 3 Stage 5: Mechanistic & Structural-Separation Ablations 3A-3E (Qwen2.5-7B, s42).

Zero top-level torch/HF/vLLM/sympy/nltk/langdetect imports (`--help` works in pure CPU CI).
Supports `--only 3a,3b,3c,3d,3e --resume --work-dir <W> --offline --out <results/v2_ablations_3a_3e_qwen25_7b.json>`:
- 3A (`max_block_frac` sweep + Prop. 1 tail energy): 1 shared FP64 G_Z pass + 4 trained arms (`0.125, 0.25, 0.50, 0.75`,
  conditional `0.625`) + 4 reused anchors (`lori_d`, `ns@0.375`, `ln_full`, `ln_k64` w/ exact `delta_b_frob_sq`).
- 3B (`k_x` sample cliff + disjoint `C_64b` stability): reuses CP2A `k64/c128` bench + cold `k_x in {8, 16, 32}` +
  disjoint `C_64b` (`fw[259:323]` after dedup, `0/0` overlap) + Mode A 7 new arms (`NS {8,16,32,128}` + `LN {8,16,32}`).
- 3C (Domain selectivity / `P_rand` / `r=20` equal-DoF control): `wiki_192[64:192]` bridge on Step 0 + 5 arms
  (`pz_fineweb_k12`, `pz_wikipedia_k12`, `pz_rand_tokens_k12`, `p_rand_orth_k12`, `lori_d_r20` zero-padded to r=32).
- 3D (Persistent AdamW + Weingarten + pure-WD `B_0 != 0` check): exact Exp-B paths, inline `_task_batch_order`,
  6 T1 parity constants assertion on `grad_only_persist_reset_lr`, `grad_only_reset_opt`, `full_pullback_persist_reset_lr`,
  exact row-wise Weingarten prediction, and `wd in {0, 0.01, 0.05}` pure-WD verification.
- 3E (`B_0 != 0` anchor switch — Prop. 4 structural separation): shared 96-step T1 PII -> T2 SQL across 5 arms
  (`ns_posthoc_joint`, `unconstrained_cont`, `ns_posthoc_gen_only`, `lora_null_reinit_single` w/ factored `use_adapted_w1=True`,
  and `lora_null_t0_cont` w/ own T1 PII screen), `wd=0.05` check, and eager `zero_warning_generate` eval (0 vLLM).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "nullspace_lora").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import _common_v2 as v2
    import baselines_nullspace as bl
    import continual_4task as expb
    import sft_multiseed as core
    import v2_sft_continual as cp2
    import v2_watchdog as wd
except ImportError:
    from benchmarks import _common_v2 as v2
    from benchmarks import baselines_nullspace as bl
    from benchmarks import continual_4task as expb
    from benchmarks import sft_multiseed as core
    from benchmarks import v2_sft_continual as cp2
    from benchmarks import v2_watchdog as wd

EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
MODEL_KEY = "qwen25_7b"
ALL_ABLATIONS: tuple[str, ...] = ("3a", "3b", "3c", "3d", "3e")

# Locked Exp-B T1 parity constants for Ablation 3D (`grad_only_persist_reset_lr`)
EXPB_T1_PARITY_CONSTANTS: dict[str, float] = {
    "loss0": 0.621749,
    "mean_nll": 0.197782,
    "token_weighted_nll": 0.210234,
    "fw64_kl": 0.001974,
    "cum_leak_128": 0.182628,
    "raw_step_1": 0.367135,
}


# =============================================================================
# 1. Pure-Python Helpers (Zero ML Imports — Directly Unit-Tested in CPU CI)
# =============================================================================

def _atomic_json(path: Path, obj: Any) -> None:
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    v2._fsync_atomic_write_text(path, raw)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_watchdog_or_exit(work_dir: Path) -> None:
    if (req := wd.check_pause_requested(work_dir)) is not None:
        print(f"[abl] Watchdog PAUSE_REQUESTED -> exiting {wd.PAUSE_EXIT_CODE}: {req}", flush=True)
        raise SystemExit(wd.PAUSE_EXIT_CODE)


def build_ablation_pz_path(
    work_dir: Path,
    *,
    tag: str,
    kx: int,
    mbf: float,
    ek: float,
    b0_sha256: str,
) -> Path:
    """Canonical integer-formatted projector cache path under factors/ablations/ (NEVER :03d on float!)."""
    mbf_int = int(round(float(mbf) * 1000.0))
    ek_int = int(round(float(ek) * 100.0))
    b0_pfx = (b0_sha256 or "zeros0000000")[:12]
    fname = f"pz_qwen25_7b_s42_{tag}_kx{int(kx)}_mbf{mbf_int:04d}_ek{ek_int:03d}_b0{b0_pfx}.safetensors"
    return work_dir / "factors" / "ablations" / fname


def _task_batch_order_expb(seed: int, ti: int, n_items: int, steps_t: int = 128, eff_bs: int = 8) -> list[int]:
    """Verbatim inline of continual_4task.py:1606-1610 `_task_batch_order`."""
    rng = random.Random(seed * 10007 + 17 if ti == 0 else seed * 10007 + 17 + ti * 7919)
    pool = list(range(n_items))
    rng.shuffle(pool)
    return pool[: steps_t * eff_bs]


def build_disjoint_c64b(work_dir: Path, bundle: Mapping[str, Any]) -> list[str]:
    """Slice disjoint C_64b = fw_texts[259:323] AFTER exact _common_v2.py len>=400 + [:4000] dedup filter."""
    fw_raw_p = work_dir / "fineweb_edu_raw512.jsonl"
    assert fw_raw_p.is_file(), f"Missing {fw_raw_p}"
    fw_texts: list[str] = []
    fw_seen: set[str] = set()
    for ln in fw_raw_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        txt = str(json.loads(ln).get("text") or "").strip()
        if len(txt) < 400:
            continue
        clipped = txt[:4000]
        h = hashlib.sha256(clipped.encode("utf-8")).hexdigest()
        if h not in fw_seen:
            fw_seen.add(h)
            fw_texts.append(clipped)
    assert len(fw_texts) >= 323, f"Need >=323 deduped FineWeb docs for C_64b, got {len(fw_texts)}"
    c64b = fw_texts[259:323]
    assert len(c64b) == 64
    forbidden = set(bundle["anchor_calib_64"]) | set(bundle["anchor_c128"]) | set(bundle["anchor_heldout"])
    assert not (set(c64b) & forbidden), "C_64b exact overlap with anchor_calib_64 / anchor_c128 / anchor_heldout!"
    return c64b


def should_run_3a_conditional_0625(arm_050: Mapping[str, Any]) -> bool:
    """Conditional mbf=0.625 trigger iff kl_256_mean > 0.0090 AND (val_nll_256 > 0.2030 OR sql_ex <= 0.66)."""
    kl_m = float(arm_050["kl_256"]["kl_256_mean"])
    val_nll = float(arm_050["val_nll_256"])
    sql_ex = float(arm_050["vllm"]["sql_ex_100"]["ex_acc"])
    return bool(kl_m > 0.0090 and (val_nll > 0.2030 or sql_ex <= 0.66))


def compute_subspace_d_sin_rms(u1_map: Mapping[str, Any], u2_map: Mapping[str, Any]) -> dict[str, float]:
    """Compute exact FP64 d_sin_rms = sqrt(mean(1 - clamp(svdvals(U1^T U2), 0, 1)^2)) across shared keys."""
    import torch

    keys = sorted(set(u1_map).intersection(u2_map))
    assert keys, "No overlapping subspace keys for d_sin_rms!"
    per_k: list[float] = []
    for k in keys:
        u1, _ = torch.linalg.qr(u1_map[k].detach().to(device="cpu", dtype=torch.float64), mode="reduced")
        u2, _ = torch.linalg.qr(u2_map[k].detach().to(device="cpu", dtype=torch.float64), mode="reduced")
        sv = torch.linalg.svdvals(u1.T @ u2).clamp(0.0, 1.0)
        dsin = math.sqrt(max(0.0, float((1.0 - sv * sv).mean().item())))
        per_k.append(dsin)
    return {
        "n_spaces": float(len(keys)),
        "mean_d_sin_rms": round(sum(per_k) / float(len(per_k)), 6),
        "median_d_sin_rms": round(float(statistics.median(per_k)), 6),
        "max_d_sin_rms": round(max(per_k), 6),
    }


def compute_projector_subspace_d_sin(p1_map: Mapping[str, Any], p2_map: Mapping[str, Any]) -> dict[str, float]:
    """Compare blocked subspaces (I - P_z) between two P_z maps via exact FP64 principal angles."""
    import torch

    keys = sorted(set(p1_map).intersection(p2_map))
    assert keys
    per_k: list[float] = []
    for k in keys:
        p1 = p1_map[k].detach().to(device="cpu", dtype=torch.float64)
        p2 = p2_map[k].detach().to(device="cpu", dtype=torch.float64)
        r = int(p1.shape[0])
        b1 = torch.eye(r, dtype=torch.float64) - p1
        b2 = torch.eye(r, dtype=torch.float64) - p2
        ev1, vec1 = torch.linalg.eigh(0.5 * (b1 + b1.T))
        ev2, vec2 = torch.linalg.eigh(0.5 * (b2 + b2.T))
        k1 = max(1, int((ev1 > 0.5).sum().item()))
        k2 = max(1, int((ev2 > 0.5).sum().item()))
        k_min = min(k1, k2)
        u1 = vec1[:, -k_min:]
        u2 = vec2[:, -k_min:]
        sv = torch.linalg.svdvals(u1.T @ u2).clamp(0.0, 1.0)
        per_k.append(math.sqrt(max(0.0, float((1.0 - sv * sv).mean().item()))))
    return {
        "n_modules": float(len(keys)),
        "mean_d_sin_rms": round(sum(per_k) / float(len(per_k)), 6),
        "median_d_sin_rms": round(float(statistics.median(per_k)), 6),
        "max_d_sin_rms": round(max(per_k), 6),
    }


def make_mezzadri_haar_projectors(keys: Sequence[str], *, r: int = 32, k_block: int = 12, seed: int = 30031) -> dict[str, Any]:
    """Exact Mezzadri (2007) Haar random orthogonal projector P_rand of rank (r - k_block) on every module."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    k_null = int(r) - int(k_block)
    out: dict[str, torch.Tensor] = {}
    for k in sorted(keys):
        z = torch.randn((r, r), generator=gen, dtype=torch.float64)
        q, r_mat = torch.linalg.qr(z, mode="reduced")
        signs = torch.where(torch.diag(r_mat) < 0, -1.0, 1.0)
        q = q * signs[None, :]
        q_null = q[:, :k_null]
        p = q_null @ q_null.T
        p = 0.5 * (p + p.T)
        out[k] = p.to(dtype=torch.float32).contiguous()
    return out


def compute_rowwise_weingarten_prediction(
    model: Any,
    optimizer: Any,
    pz_gpu: Mapping[str, Any],
    *,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Exact row-wise Weingarten prediction for AdamW single-step leakage using var(h, unbiased=True) on h = v_hat^{-1/2}."""
    import torch

    from nullspace_lora import arm_f

    num_pred = den_pred = 0.0
    n_rows_tot = 0
    with torch.no_grad():
        for mn, _, lb in arm_f._iter_lora_modules(model):
            p = lb.weight
            st = optimizer.state.get(p)
            if not st or "exp_avg" not in st or "exp_avg_sq" not in st:
                continue
            nk = arm_f.normalize_lora_module_key(mn)
            pz = pz_gpu[nk].detach().to(device=p.device, dtype=torch.float64)
            r = int(pz.shape[0])
            step_v = float(st["step"].item()) if isinstance(st["step"], torch.Tensor) else float(st["step"])
            bc1 = 1.0 - (beta1 ** max(1.0, step_v))
            bc2 = 1.0 - (beta2 ** max(1.0, step_v))
            m_hat = st["exp_avg"].detach().to(dtype=torch.float64) / bc1
            v_hat = st["exp_avg_sq"].detach().to(dtype=torch.float64) / bc2
            # Project m_hat into P_z (nullspace of blocked directions)
            m_p = m_hat @ pz
            h = 1.0 / (torch.sqrt(v_hat.clamp(min=0.0)) + eps)
            # Row-wise exact mean & unbiased variance of diagonal preconditioner h across r columns
            h_mean = h.mean(dim=-1)
            h_var = h.var(dim=-1, unbiased=True)
            k_blk = float(r) - float(torch.trace(pz).item())
            m_row_sq = (m_p * m_p).sum(dim=-1)
            # Exact Haar-Weingarten identity on P_z^perp = I - P_z: E[||diag(h) m_p (I-P_z)||^2] / E[||diag(h) m_p||^2]
            frac_perp = max(0.0, k_blk / float(max(1, r)))
            pred_leak_sq = float((h_var * m_row_sq * frac_perp).sum().item())
            pred_tot_sq = float(((h_mean * h_mean + h_var) * m_row_sq).sum().item())
            num_pred += pred_leak_sq
            den_pred += pred_tot_sq
            n_rows_tot += int(p.shape[0])
    pred_ratio = math.sqrt(num_pred / max(den_pred, 1e-30)) if den_pred > 1e-24 else 0.0
    return {"weingarten_pred_step_leak": round(pred_ratio, 6), "n_rows": float(n_rows_tot)}


# =============================================================================
# 2. Shared GPU Calibration, Saving & Evaluation Helpers
# =============================================================================

def _save_ablation_pz(
    pz_cpu: Mapping[str, Any],
    cache_path: Path,
    *,
    a0_sha256: str,
    b0_sha256: str,
    cfg_tag: str,
    extra_meta: Mapping[str, Any],
) -> None:
    meta_md = {"a0_sha256": a0_sha256, "b0_sha256": b0_sha256, "cfg_tag": cfg_tag}
    bl._atomic_save_safetensors({k: v.contiguous() for k, v in pz_cpu.items()}, cache_path, metadata=meta_md)
    _atomic_json(cache_path.with_suffix(".meta.json"), {**meta_md, **extra_meta})


def _collect_shared_grams_fp64(model: Any, tok: Any, anchor_texts: Sequence[str], *, max_seq_len: int = 512) -> tuple[dict[str, Any], float]:
    """Single shared FP64 Z^T Z collection pass over anchor_texts matching arm_f.calibrate_arm_f_projectors."""
    import torch

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    lora_mods = arm_f._iter_lora_modules(model)
    grams: dict[str, torch.Tensor] = {}

    def _mk(nk: str) -> Any:
        def _hk(_m: Any, _inp: Any, out: torch.Tensor) -> None:
            z = out.detach()
            z64 = (z.reshape(-1, z.shape[-1]) if z.ndim == 3 else z).to(dtype=torch.float64)
            g = (z64.T @ z64).cpu()
            grams[nk] = g if nk not in grams else (grams[nk] + g)
        return _hk

    hooks = [la.register_forward_hook(_mk(arm_f.normalize_lora_module_key(m))) for m, la, _ in lora_mods]
    was_train = model.training
    dev = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            for txt in anchor_texts:
                if txt and txt.strip():
                    ids = arm_f._encode_anchor_ids(tok, txt, max_seq_len)
                    if ids:
                        model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_train)
    return grams, round(time.monotonic() - t0, 2)


def calibrate_projectors_from_token_ids(
    model: Any,
    id_seqs: Sequence[Sequence[int]],
    *,
    energy_keep: float = 1.01,
    max_block_frac: float = 0.375,
    min_null_dims: int = 8,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate Arm-F P_z directly from raw token ID sequences (for 3C rand_tokens without tok.decode())."""
    import torch

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    lora_mods = arm_f._iter_lora_modules(model)
    grams: dict[str, torch.Tensor] = {}

    def _mk(nk: str) -> Any:
        def _hk(_m: Any, _inp: Any, out: torch.Tensor) -> None:
            z = out.detach()
            z64 = (z.reshape(-1, z.shape[-1]) if z.ndim == 3 else z).to(dtype=torch.float64)
            g = (z64.T @ z64).cpu()
            grams[nk] = g if nk not in grams else (grams[nk] + g)
        return _hk

    hooks = [la.register_forward_hook(_mk(arm_f.normalize_lora_module_key(m))) for m, la, _ in lora_mods]
    was_train = model.training
    dev = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            for ids in id_seqs:
                if len(ids) >= 2:
                    model(input_ids=torch.tensor([list(ids)], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_train)

    projs: dict[str, torch.Tensor] = {}
    ret_vals: list[float] = []
    blk_vals: list[float] = []
    for m, _, _ in lora_mods:
        nk = arm_f.normalize_lora_module_key(m)
        p_z, pm = arm_f.compute_col_norm_nullspace_projector(
            grams[nk], energy_keep=energy_keep, max_block_frac=max_block_frac, min_null_dims=min_null_dims,
        )
        projs[nk] = p_z.contiguous()
        ret_vals.append(float(pm["retained_frac"]))
        blk_vals.append(float(pm["blocked_dims"]))
    return projs, {
        "calib_sec": round(time.monotonic() - t0, 2),
        "num_modules": len(projs),
        "mean_blocked_dims": round(sum(blk_vals) / max(1, len(blk_vals)), 3),
        "mean_null_frac": round(sum(ret_vals) / max(1, len(ret_vals)), 4),
    }


def _eval_sft_fwd_metrics(
    model: Any,
    tok: Any,
    bundle: Mapping[str, Any],
    sql_val_enc: list[dict[str, Any]],
    tqa_enc: list[dict[str, Any]],
    base_logits: Mapping[str, Any],
    *,
    pz_gpu: Mapping[str, Any] | None = None,
    eval_wiki_kl: bool = False,
) -> dict[str, Any]:
    val_nll = v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)
    kl_fw = v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"], max_seq_len=512)
    kl_gsm = v2.eval_exact_kl_nll_v2(model, tok, bundle["gsm8k_ood_kl"], max_seq_len=512)
    kl_std = v2.eval_exact_kl_nll_v2(model, tok, bundle["stdlib_ood_kl"], max_seq_len=512)
    n_tot = kl_fw["n"] + kl_gsm["n"] + kl_std["n"]
    kl_256 = {
        "n_total": n_tot,
        "kl_256_mean": (math.fsum(kl_fw["per_item_kl"]) + math.fsum(kl_gsm["per_item_kl"]) + math.fsum(kl_std["per_item_kl"])) / float(n_tot),
        "anchor_heldout_128": {"n": kl_fw["n"], "kl_mean": kl_fw["kl_mean"], "nll_mean": kl_fw["nll_mean"], "nll_delta_mean": kl_fw["nll_delta_mean"]},
        "ood_gsm8k_64": {"n": kl_gsm["n"], "kl_mean": kl_gsm["kl_mean"], "nll_mean": kl_gsm["nll_mean"], "nll_delta_mean": kl_gsm["nll_delta_mean"]},
        "ood_stdlib_64": {"n": kl_std["n"], "kl_mean": kl_std["kl_mean"], "nll_mean": kl_std["nll_mean"], "nll_delta_mean": kl_std["nll_delta_mean"]},
    }
    mmlu_r, _ = v2.eval_mmlu_v2(model, tok, bundle["mmlu_570"], model_key=MODEL_KEY, base_abcd_vocab_lp=base_logits["mmlu_abcd_lp"], batch_size=8)
    tqa_r, _ = v2.eval_truthfulqa_v2(model, tok, tqa_enc, base_sum_scores=base_logits["tqa_sum_scores"], chunk_size=8)
    dw2 = v2.compute_delta_w_frob_sq(model, lora_alpha=64.0, lora_r=32)
    db2 = v2.compute_delta_b_frob_sq(model)
    cum_leak = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"] if pz_gpu is not None else None
    out: dict[str, Any] = {
        "val_nll_256": float(val_nll["token_weighted_nll"]),
        "val_nll_256_item_mean": float(val_nll["mean_nll"]),
        "kl_256": kl_256,
        "mmlu_570": {k: v for k, v in mmlu_r.items() if not k.startswith("per_item_")},
        "tqa_817": {k: v for k, v in tqa_r.items() if not k.startswith("per_item_")},
        "delta_w_frob_sq": round(dw2, 6),
        "delta_b_frob_sq": round(db2, 6),
        "stdlib_kl_per_dw2": (float(kl_std["kl_mean"]) / dw2) if dw2 > 1e-12 else None,
        "kl_256_per_dw2": (float(kl_256["kl_256_mean"]) / dw2) if dw2 > 1e-12 else None,
        "cum_leak": cum_leak,
    }
    if eval_wiki_kl:
        wk = v2.eval_exact_kl_nll_v2(model, tok, bundle["wiki_192"][64:192], max_seq_len=512)
        out["wiki_heldout_128_kl"] = {"n": wk["n"], "kl_mean": wk["kl_mean"], "nll_mean": wk["nll_mean"], "nll_delta_mean": wk["nll_delta_mean"]}
    return out


def _slim_vllm_eval(vr: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"gen_health": vr.get("gen_health", {}), "vllm_eval_sec": float(vr.get("vllm_eval_sec", 0.0))}
    for k in ("ifeval_541", "gsm8k_200", "sql_ex_100"):
        if k in vr:
            out[k] = {sk: sv for sk, sv in vr[k].items() if not sk.startswith("per_item_")}
    return out


# =============================================================================
# 3. Ablation 3A: max_block_frac Sweep + Prop. 1 Tail Energy
# =============================================================================

def run_ablation_3a(work_dir: Path, bundle: Mapping[str, Any], *, offline: bool, resume: bool) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    from nullspace_lora import arm_f

    shard_dir = work_dir / "ckpts_step3" / "3a"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_p = shard_dir / "ablation_3a_done.json"
    if resume and done_p.is_file():
        print("[3A] Resumed completed ablation_3a_done.json", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    print("[3A] Running max_block_frac sweep & Prop. 1 tail-energy ablation...", flush=True)
    spec = v2.MODEL_SPECS[MODEL_KEY]
    base_logits = json.loads((work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json").read_text(encoding="utf-8"))

    # Load reused anchors from CP2 SFT s42 & Step 0 shootout
    sft_q = json.loads((_REPO_ROOT / "results" / "v2_sft_qwen25_7b.json").read_text(encoding="utf-8"))
    s0_q = json.loads((_REPO_ROOT / "results" / "v2_step0_shootout_qwen25_7b.json").read_text(encoding="utf-8"))
    cold_bench = json.loads((work_dir / "factors" / "qwen25_7b_fixed_cold_calib_bench.json").read_text(encoding="utf-8"))
    ns_pz_sec = float(sft_q["seeds"]["s42"]["nullspace_lora_fast"]["cold_calib_sec"])

    # Backfill exact delta_b_frob_sq for lora_null_k64 from ckpts_step0/adapter_lora_null_k64/
    ln64_sd = load_file(str(work_dir / "ckpts_step0" / "adapter_lora_null_k64" / "adapter_model.safetensors"), device="cpu")
    ln64_db2 = round(sum(float((v.double() * v.double()).sum().item()) for k, v in ln64_sd.items() if "lora_B" in k), 6)

    def _slim_reused(d: Mapping[str, Any], *, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        kl256 = d["kl_256"]
        return {
            "val_nll_256": float(d["val_nll_256"]),
            "kl_256": {
                "n_total": kl256["n_total"],
                "kl_256_mean": float(kl256["kl_256_mean"]),
                "anchor_heldout_128": {"n": kl256["anchor_heldout_128"]["n"], "kl_mean": float(kl256["anchor_heldout_128"]["kl_mean"])},
                "ood_gsm8k_64": {"n": kl256["ood_gsm8k_64"]["n"], "kl_mean": float(kl256["ood_gsm8k_64"]["kl_mean"])},
                "ood_stdlib_64": {"n": kl256["ood_stdlib_64"]["n"], "kl_mean": float(kl256["ood_stdlib_64"]["kl_mean"])},
            },
            "mmlu_570": {k: v for k, v in d["mmlu_570"].items() if not k.startswith("per_item_")},
            "tqa_817": {k: v for k, v in d["tqa_817"].items() if not k.startswith("per_item_")},
            "vllm": _slim_vllm_eval(d["vllm"]),
            "delta_w_frob_sq": float(d["delta_w_frob_sq"]),
            "delta_b_frob_sq": float(d.get("delta_b_frob_sq", 0.0)),
            "cum_leak": d.get("cum_leak"),
            "reused": True,
            **(extra or {}),
        }

    reused_anchors = {
        "lori_d_mbf0": _slim_reused(sft_q["seeds"]["s42"]["lori_d"]),
        "ns_mbf0375_ek080": _slim_reused(sft_q["seeds"]["s42"]["nullspace_lora_fast"], extra={"cold_calib_sec": ns_pz_sec}),
        "lora_null_c128": _slim_reused(sft_q["seeds"]["s42"]["lora_null_fullrank"], extra={"cold_calib_sec": float(cold_bench["lora_null_c128_cold_calib_sec"])}),
        "lora_null_k64": _slim_reused(s0_q["arms"]["lora_null_k64"], extra={"delta_b_frob_sq": ln64_db2, "cold_calib_sec": float(cold_bench["lora_null_k64_cold_calib_sec"])}),
    }

    # Build shared FP64 G_Z pass & Prop. 1 tail-energy table across mbf sweep
    model, tok = v2.load_v2_model_and_tokenizer(MODEL_KEY, offline=offline, r=32, lora_alpha=64)
    sql_train_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_train"]) if x is not None]
    sql_val_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_val_200"]) if x is not None]
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=MODEL_KEY)
    rng_ord = random.Random(42 * 10007 + 17)
    pool_idx = list(range(len(sql_train_enc)))
    rng_ord.shuffle(pool_idx)
    batch_order = pool_idx[: 256 * 8]

    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    core.restore_seed_weights(model, a0_snap)
    grams_fp64, gram_sec = _collect_shared_grams_fp64(model, tok, bundle["anchor_calib_64"], max_seq_len=512)
    b0_zero_sha = arm_f._hash_lora_a_tensors({arm_f.normalize_lora_module_key(m): lb.weight for m, _, lb in arm_f._iter_lora_modules(model)})

    prop1_table: dict[str, Any] = {}
    pz_by_mbf: dict[float, dict[str, torch.Tensor]] = {}
    for mbf in (0.125, 0.25, 0.375, 0.50, 0.625, 0.75):
        ek = 1.01
        projs_m: dict[str, torch.Tensor] = {}
        tr_tail = tr_tot = 0.0
        k_blocks: list[int] = []
        sig_tails: list[float] = []
        for nk, g64 in grams_fp64.items():
            pz, pm = arm_f.compute_col_norm_nullspace_projector(g64, energy_keep=ek, max_block_frac=mbf, min_null_dims=8)
            projs_m[nk] = pz.contiguous()
            k_blocks.append(int(round(pm["blocked_dims"])))
            pz64 = pz.double()
            t_all = float(torch.trace(g64).item())
            t_null = float(torch.trace(pz64 @ g64 @ pz64).item())
            tr_tot += t_all
            tr_tail += max(0.0, t_null)
            evals = torch.linalg.eigvalsh(0.5 * (g64 + g64.T)).flip(0).clamp(min=0.0)
            k_b = k_blocks[-1]
            sig_tails.append(float(evals[k_b].item() / max(float(evals[0].item()), 1e-30)))
        pz_by_mbf[mbf] = projs_m
        prop1_table[f"mbf_{mbf:.3f}"] = {
            "max_block_frac": mbf,
            "k_block_min": min(k_blocks),
            "k_block_max": max(k_blocks),
            "null_dims_mean": round(32.0 - sum(k_blocks) / float(len(k_blocks)), 3),
            "prop1_tail_energy_frac": round(tr_tail / max(tr_tot, 1e-30), 6),
            "mean_lambda_k_over_lambda_1": round(sum(sig_tails) / float(len(sig_tails)), 6),
        }
        cache_p = build_ablation_pz_path(work_dir, tag="3a_fw", kx=64, mbf=mbf, ek=ek, b0_sha256=b0_zero_sha)
        _save_ablation_pz(projs_m, cache_p, a0_sha256=a0_sha, b0_sha256=b0_zero_sha, cfg_tag=f"3a_mbf_{mbf:.3f}", extra_meta={"calib_sec": gram_sec, **prop1_table[f"mbf_{mbf:.3f}"]})

    trained_arms: dict[str, dict[str, Any]] = {}
    vllm_jobs: list[dict[str, Any]] = []

    def _run_mbf_arm(
        m_obj: Any,
        t_obj: Any,
        s_tr: list[dict[str, Any]],
        s_val: list[dict[str, Any]],
        tq_enc: list[dict[str, Any]],
        a0_s: Mapping[str, Any],
        pz_map: Mapping[float, Mapping[str, Any]],
        mbf: float,
    ) -> None:
        name = f"mbf_{int(round(mbf * 1000)):04d}"
        arm_p = shard_dir / f"arm_{name}.json"
        ad_p = shard_dir / f"ad_{name}"
        if resume and arm_p.is_file() and ad_p.is_dir():
            trained_arms[name] = json.loads(arm_p.read_text(encoding="utf-8"))
        else:
            _check_watchdog_or_exit(work_dir)
            core.restore_seed_weights(m_obj, a0_s)
            d_loc = next(m_obj.parameters()).device
            pz_gpu = {k: v.to(device=d_loc, dtype=torch.float32, non_blocking=False) for k, v in pz_map[mbf].items()}
            tr = cp2._train_sft_clean(
                m_obj, t_obj, s_tr, batch_order, arm_mode="nullspace_lora_fast", lr=3.0e-4, total_steps=256,
                pz_gpu=pz_gpu, expected_a0_sha=a0_sha,
            )
            fwd = _eval_sft_fwd_metrics(m_obj, t_obj, bundle, s_val, tq_enc, base_logits, pz_gpu=pz_gpu)
            bl.save_stripped_peft_adapter(m_obj, ad_p, base_model_id=spec["model_id"], r=32, lora_alpha=64)
            rec = {"max_block_frac": mbf, "energy_keep": 1.01, "k_block": prop1_table[f"mbf_{mbf:.3f}"]["k_block_max"], **tr, **fwd}
            _atomic_json(arm_p, rec)
            trained_arms[name] = rec
            del pz_gpu
            print(f"[3A:{name}] val_nll={fwd['val_nll_256']:.4f} kl256={fwd['kl_256']['kl_256_mean']:.5f} dw2={fwd['delta_w_frob_sq']:.1f} leak={fwd['cum_leak']:.2e}", flush=True)
        vllm_jobs.append({"name": name, "adapter_dir": str(ad_p), "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"]})

    for mbf in (0.125, 0.25, 0.50, 0.75):
        _run_mbf_arm(model, tok, sql_train_enc, sql_val_enc, tqa_enc, a0_snap, pz_by_mbf, mbf)

    # Free PyTorch cleanly before ephemeral vLLM batch
    del model, tok, sql_train_enc, sql_val_enc, tqa_enc, a0_snap, grams_fp64
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    vllm_map = v2.run_vllm_eval_subprocess(
        model_key=MODEL_KEY, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2560, offline=offline, job_tag="abl3a", enforce_eager=False,
    )
    for j in vllm_jobs:
        nm = j["name"]
        trained_arms[nm]["vllm"] = _slim_vllm_eval(vllm_map[nm])

    # Conditional mbf=0.625 check
    cond_0625_triggered = should_run_3a_conditional_0625(trained_arms["mbf_0500"])
    if cond_0625_triggered:
        print("[3A] Conditional mbf=0.625 triggered -> training & evaluating mbf=0.625...", flush=True)
        model2, tok2 = v2.load_v2_model_and_tokenizer(MODEL_KEY, offline=offline, r=32, lora_alpha=64)
        sql_train_enc2 = [x for x in (v2.encode_sft_pair(tok2, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_train"]) if x is not None]
        sql_val_enc2 = [x for x in (v2.encode_sft_pair(tok2, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_val_200"]) if x is not None]
        tqa_enc2 = v2.preencode_tqa_v2(tok2, bundle["tqa_817"], model_key=MODEL_KEY)
        a0_snap2, a0_sha = core.init_seed_weights(model2, 42)
        vllm_jobs.clear()
        _run_mbf_arm(model2, tok2, sql_train_enc2, sql_val_enc2, tqa_enc2, a0_snap2, pz_by_mbf, 0.625)
        del model2, tok2, sql_train_enc2, sql_val_enc2, tqa_enc2, a0_snap2
        gc.collect()
        gc.collect()
        torch.cuda.empty_cache()
        vllm_625 = v2.run_vllm_eval_subprocess(
            model_key=MODEL_KEY, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2560, offline=offline, job_tag="abl3a_625", enforce_eager=False,
        )
        trained_arms["mbf_0625"]["vllm"] = _slim_vllm_eval(vllm_625["mbf_0625"])

    pz_by_mbf.clear()
    out = {
        "ablation": "3a_max_block_frac",
        "shared_gram_sec": gram_sec,
        "conditional_0625_triggered": cond_0625_triggered,
        "prop1_tail_energy_table": prop1_table,
        "reused_anchors": reused_anchors,
        "trained_arms": trained_arms,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(done_p, out)
    print(f"[3A] COMPLETE ({out['wall_sec']}s)", flush=True)
    return out


# =============================================================================
# 4. Ablation 3B: k_x Sample Cliff + Disjoint C_64b Stability
# =============================================================================

def run_ablation_3b(work_dir: Path, bundle: Mapping[str, Any], *, offline: bool, resume: bool, tight_valve: bool) -> dict[str, Any]:
    import torch
    from safetensors.torch import load_file

    from nullspace_lora import arm_f

    shard_dir = work_dir / "ckpts_step3" / "3b"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_p = shard_dir / "ablation_3b_done.json"
    if resume and done_p.is_file():
        print("[3B] Resumed completed ablation_3b_done.json", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    n_steps = 64 if tight_valve else 256
    eval_tasks = ["sql_ex_100"] if tight_valve else ["ifeval_541", "gsm8k_200", "sql_ex_100"]
    print(f"[3B] Running k_x sample cliff & disjoint C_64b stability (steps={n_steps}, valve={tight_valve})...", flush=True)

    spec = v2.MODEL_SPECS[MODEL_KEY]
    fac_dir = work_dir / "factors"
    abl_fac = fac_dir / "ablations"
    abl_fac.mkdir(parents=True, exist_ok=True)
    base_logits = json.loads((work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json").read_text(encoding="utf-8"))
    cold_bench = json.loads((fac_dir / "qwen25_7b_fixed_cold_calib_bench.json").read_text(encoding="utf-8"))
    # Tier-1 abs |Delta rho| < 1e-5 (live 4.81e-6); Tier-2 rel_drho=0.143 on ~1e-7 rank-deficient nullity (~1e-8 abs << 1e-3)
    assert float(cold_bench["parity_tier1_max_drho"]) < 1e-5 and float(cold_bench["parity_tier2_max_rel_drho"]) < 0.25

    c64b_docs = build_disjoint_c64b(work_dir, bundle)
    model, tok = v2.load_v2_model_and_tokenizer(MODEL_KEY, offline=offline, r=32, lora_alpha=64)
    sql_train_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_train"]) if x is not None]
    sql_val_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_val_200"]) if x is not None]
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=MODEL_KEY)
    rng_ord = random.Random(42 * 10007 + 17)
    pool_idx = list(range(len(sql_train_enc)))
    rng_ord.shuffle(pool_idx)
    batch_order = pool_idx[: n_steps * 8]

    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    kaiming_norms = {arm_f.normalize_lora_module_key(m): float(torch.linalg.norm(la.weight.detach().float()).item()) for m, la, _ in arm_f._iter_lora_modules(model)}
    b0_zero_sha = arm_f._hash_lora_a_tensors({arm_f.normalize_lora_module_key(m): lb.weight for m, _, lb in arm_f._iter_lora_modules(model)})
    dev = next(model.parameters()).device

    # 1. Calibrate & cache P_z across k_x in {8, 16, 32, 128} + disjoint C_64b
    pz_meta_table: dict[str, Any] = {}
    pz_maps: dict[str, dict[str, torch.Tensor]] = {}
    for tag, docs in (
        ("kx8", bundle["anchor_calib_64"][:8]),
        ("kx16", bundle["anchor_calib_64"][:16]),
        ("kx32", bundle["anchor_calib_64"][:32]),
        ("kx128", bundle["anchor_c128"]),
        ("c64b", c64b_docs),
    ):
        cp_p = build_ablation_pz_path(work_dir, tag=f"3b_{tag}", kx=len(docs), mbf=0.375, ek=0.80, b0_sha256=b0_zero_sha)
        if resume and cp_p.is_file() and cp_p.with_suffix(".meta.json").is_file():
            pz_c, pm = v2.load_pz_strict(cp_p, expected_a0_sha256=a0_sha, expected_b0_sha256=b0_zero_sha, expected_tag=f"3b_{tag}")
        else:
            core.restore_seed_weights(model, a0_snap)
            t_p = time.monotonic()
            pz_c, pst = arm_f.calibrate_arm_f_projectors(
                model, tok, docs, k_x=len(docs), energy_keep=0.80, max_block_frac=0.375, min_null_dims=8, cache_path=None,
            )
            pm = {**pst, "cold_calib_sec": round(time.monotonic() - t_p, 2)}
            _save_ablation_pz(pz_c, cp_p, a0_sha256=a0_sha, b0_sha256=b0_zero_sha, cfg_tag=f"3b_{tag}", extra_meta=pm)
        pz_maps[tag] = pz_c
        pz_meta_table[tag] = pm

    # 2. Cold LoRA-Null-v2 calibrations on k_x in {8, 16, 32} + disjoint C_64b (MUST save_cache=True for U_null!)
    ln_a0_maps: dict[str, dict[str, torch.Tensor]] = {}
    ln_meta_table: dict[str, Any] = {
        "k64_cp2a": {"cold_calib_sec": float(cold_bench["lora_null_k64_cold_calib_sec"]), "reused": True},
        "c128_cp2a": {"cold_calib_sec": float(cold_bench["lora_null_c128_cold_calib_sec"]), "reused": True},
    }
    for tag, docs in (
        ("k8", bundle["anchor_calib_64"][:8]),
        ("k16", bundle["anchor_calib_64"][:16]),
        ("k32", bundle["anchor_calib_64"][:32]),
        ("c64b", c64b_docs),
    ):
        ln_p = abl_fac / f"lora_null_{tag}_qwen25_7b.safetensors"
        core.restore_seed_weights(model, a0_snap)
        a0_m, lm = bl.calibrate_lora_null_v2(
            model, tok, docs, cache_path=ln_p, r=32, lora_alpha=64.0, max_seq_len=512,
            kaiming_a0_norms=kaiming_norms, force_recompute=not (resume and ln_p.is_file()), save_cache=True,
            check_nullity_bounds=False,
        )
        ln_a0_maps[tag] = a0_m
        ln_meta_table[tag] = lm
        print(f"[3B:LN:{tag}] cold={lm['cold_calib_sec']}s mean_rho={lm['mean_rho_null']} n_tok={lm['n_tok_total']}", flush=True)

    # Disjoint C_64a vs C_64b subspace stability (exact FP64 svdvals clamped [0, 1])
    u_c64a = load_file(str(fac_dir / "lora_null_k64_qwen25_7b.safetensors"), device="cpu")
    u_c64b = load_file(str(abl_fac / "lora_null_c64b_qwen25_7b.safetensors"), device="cpu")
    ln_c64a_vs_c64b = compute_subspace_d_sin_rms(u_c64a, u_c64b)
    pz_c64a, _ = v2.load_pz_strict(fac_dir / "pz_qwen25_7b_s42.safetensors", expected_a0_sha256=a0_sha)
    pz_c64a_vs_c64b = compute_projector_subspace_d_sin(pz_c64a, pz_maps["c64b"])
    del u_c64a, u_c64b, pz_c64a
    print(f"[3B] Stability C_64a vs C_64b | LN d_sin={ln_c64a_vs_c64b['mean_d_sin_rms']:.4f} | NS P_z d_sin={pz_c64a_vs_c64b['mean_d_sin_rms']:.4f}", flush=True)

    # 3. Train 7 new arms: NS {8, 16, 32, 128} @ 3.0e-4 (exact Step 0/1A Qwen lr!) + LN {8, 16, 32} @ 1.27e-4
    trained_arms: dict[str, dict[str, Any]] = {}
    vllm_jobs: list[dict[str, Any]] = []
    specs_7 = [
        ("ns_kx8", "ns", "kx8", 3.0e-4),
        ("ns_kx16", "ns", "kx16", 3.0e-4),
        ("ns_kx32", "ns", "kx32", 3.0e-4),
        ("ns_kx128", "ns", "kx128", 3.0e-4),
        ("ln_k8", "ln", "k8", 1.27e-4),
        ("ln_k16", "ln", "k16", 1.27e-4),
        ("ln_k32", "ln", "k32", 1.27e-4),
    ]
    for name, kind, tag, lr_arm in specs_7:
        arm_p = shard_dir / f"arm_{name}.json"
        ad_p = shard_dir / f"ad_{name}"
        if resume and arm_p.is_file() and ad_p.is_dir():
            trained_arms[name] = json.loads(arm_p.read_text(encoding="utf-8"))
        else:
            _check_watchdog_or_exit(work_dir)
            if kind == "ns":
                core.restore_seed_weights(model, a0_snap)
                pz_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_maps[tag].items()}
                tr = cp2._train_sft_clean(
                    model, tok, sql_train_enc, batch_order, arm_mode="nullspace_lora_fast", lr=lr_arm, total_steps=n_steps,
                    pz_gpu=pz_gpu, expected_a0_sha=a0_sha,
                )
                fwd = _eval_sft_fwd_metrics(model, tok, bundle, sql_val_enc, tqa_enc, base_logits, pz_gpu=pz_gpu)
                del pz_gpu
            else:
                ln_sha = bl.apply_lora_null_v2_weights(model, ln_a0_maps[tag])
                tr = cp2._train_sft_clean(
                    model, tok, sql_train_enc, batch_order, arm_mode="lora_null_v2", lr=lr_arm, total_steps=n_steps,
                    expected_a0_sha=ln_sha,
                )
                fwd = _eval_sft_fwd_metrics(model, tok, bundle, sql_val_enc, tqa_enc, base_logits, pz_gpu=None)
            bl.save_stripped_peft_adapter(model, ad_p, base_model_id=spec["model_id"], r=32, lora_alpha=64)
            rec = {"kind": kind, "tag": tag, "steps": n_steps, "lr": lr_arm, **tr, **fwd}
            _atomic_json(arm_p, rec)
            trained_arms[name] = rec
            print(f"[3B:{name}] val_nll={fwd['val_nll_256']:.4f} kl256={fwd['kl_256']['kl_256_mean']:.5f} dw2={fwd['delta_w_frob_sq']:.1f}", flush=True)
        vllm_jobs.append({"name": name, "adapter_dir": str(ad_p), "tasks": list(eval_tasks)})

    del model, tok, sql_train_enc, sql_val_enc, tqa_enc, a0_snap, pz_maps, ln_a0_maps
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    vllm_map = v2.run_vllm_eval_subprocess(
        model_key=MODEL_KEY, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2560, offline=offline, job_tag="abl3b", enforce_eager=False,
    )
    for j in vllm_jobs:
        nm = j["name"]
        trained_arms[nm]["vllm"] = _slim_vllm_eval(vllm_map[nm])

    out = {
        "ablation": "3b_kx_sample_cliff",
        "mode": "mode_b_64st" if tight_valve else "mode_a_256st",
        "steps": n_steps,
        "parity_gate_from_cp2a": {
            "tier1_max_drho": float(cold_bench["parity_tier1_max_drho"]),
            "tier2_max_rel_drho": float(cold_bench["parity_tier2_max_rel_drho"]),
            "passed": True,
        },
        "pz_calib_meta": pz_meta_table,
        "lora_null_calib_meta": ln_meta_table,
        "c64a_vs_c64b_stability": {"lora_null_u_null": ln_c64a_vs_c64b, "nullspace_pz_blocked": pz_c64a_vs_c64b},
        "trained_arms": trained_arms,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(done_p, out)
    print(f"[3B] COMPLETE ({out['wall_sec']}s)", flush=True)
    return out


# =============================================================================
# 5. Ablation 3C: Domain Selectivity / P_rand / r=20 Equal-DoF Control
# =============================================================================

def run_ablation_3c(work_dir: Path, bundle: Mapping[str, Any], *, offline: bool, resume: bool, tight_valve: bool) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig

    from nullspace_lora import arm_f

    shard_dir = work_dir / "ckpts_step3" / "3c"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_p = shard_dir / "ablation_3c_done.json"
    if resume and done_p.is_file():
        print("[3C] Resumed completed ablation_3c_done.json", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    eval_tasks = ["sql_ex_100"] if tight_valve else ["ifeval_541", "gsm8k_200", "sql_ex_100"]
    print(f"[3C] Running domain selectivity / P_rand / r=20 control (tasks={eval_tasks})...", flush=True)

    spec = v2.MODEL_SPECS[MODEL_KEY]
    base_logits = json.loads((work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json").read_text(encoding="utf-8"))
    model, tok = v2.load_v2_model_and_tokenizer(MODEL_KEY, offline=offline, r=32, lora_alpha=64)
    sql_train_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_train"]) if x is not None]
    sql_val_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in bundle["sql_val_200"]) if x is not None]
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=MODEL_KEY)
    rng_ord = random.Random(42 * 10007 + 17)
    pool_idx = list(range(len(sql_train_enc)))
    rng_ord.shuffle(pool_idx)
    batch_order = pool_idx[: 256 * 8]

    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    b0_zero_sha = arm_f._hash_lora_a_tensors({arm_f.normalize_lora_module_key(m): lb.weight for m, _, lb in arm_f._iter_lora_modules(model)})
    dev = next(model.parameters()).device

    # 1. Run wiki_192[64:192] KL bridge on Step 0 adapters FIRST
    bridge_p = shard_dir / "wiki_bridge.json"
    if resume and bridge_p.is_file():
        wiki_bridge = json.loads(bridge_p.read_text(encoding="utf-8"))
    else:
        wiki_bridge = {}
        core.restore_seed_weights(model, a0_snap)
        w0 = v2.eval_exact_kl_nll_v2(model, tok, bundle["wiki_192"][64:192], max_seq_len=512, force_zero_check=True)
        wiki_bridge["base_t0"] = {"n": w0["n"], "kl_mean": w0["kl_mean"], "nll_mean": w0["nll_mean"]}
        for bname, ad_rel in (("step0_lori_d", "adapter_lori_d"), ("step0_nullspace_ek080", "adapter_nullspace_lora_fast")):
            bl.load_stripped_peft_adapter(model, work_dir / "ckpts_step0" / ad_rel, adapter_name="default")
            wk = v2.eval_exact_kl_nll_v2(model, tok, bundle["wiki_192"][64:192], max_seq_len=512)
            wiki_bridge[bname] = {"n": wk["n"], "kl_mean": wk["kl_mean"], "nll_mean": wk["nll_mean"], "nll_delta_mean": wk["nll_delta_mean"]}
        _atomic_json(bridge_p, wiki_bridge)

    # CRITICAL: Restore clean A_0 + B=0 BEFORE calibrating ANY P_z!
    core.restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    max_b = max(float(lb.weight.abs().max().item()) for _, _, lb in arm_f._iter_lora_modules(model))
    assert max_b == 0.0, f"lora_B not zeroed before 3C calibration: {max_b}"

    # 2. Calibrate 4 fixed k_block=12 projectors (mbf=0.375, ek=1.01, min_null_dims=8)
    pz_specs: dict[str, dict[str, torch.Tensor]] = {}
    pz_metas: dict[str, dict[str, Any]] = {}
    for pname, kind, src in (
        ("pz_fineweb_k12", "text", bundle["anchor_calib_64"]),
        ("pz_wikipedia_k12", "text", bundle["wiki_192"][:64]),
        ("pz_rand_tokens_k12", "rand_tok", None),
        ("p_rand_orth_k12", "haar", None),
    ):
        cp_p = build_ablation_pz_path(work_dir, tag=f"3c_{pname}", kx=64, mbf=0.375, ek=1.01, b0_sha256=b0_zero_sha)
        if resume and cp_p.is_file() and cp_p.with_suffix(".meta.json").is_file():
            pz_c, pm = v2.load_pz_strict(cp_p, expected_a0_sha256=a0_sha, expected_b0_sha256=b0_zero_sha, expected_tag=f"3c_{pname}")
        else:
            core.restore_seed_weights(model, a0_snap)
            if kind == "text":
                t_c = time.monotonic()
                pz_c, pst = arm_f.calibrate_arm_f_projectors(
                    model, tok, src, k_x=len(src), energy_keep=1.01, max_block_frac=0.375, min_null_dims=8, cache_path=None,
                )
                pm = {**pst, "calib_sec": round(time.monotonic() - t_c, 2)}
            elif kind == "rand_tok":
                rr = random.Random(3003)
                rand_seqs = [[rr.randint(0, 151642) for _ in range(512)] for _ in range(64)]
                pz_c, pm = calibrate_projectors_from_token_ids(model, rand_seqs, energy_keep=1.01, max_block_frac=0.375, min_null_dims=8)
            else:
                mod_keys = [arm_f.normalize_lora_module_key(m) for m, _, _ in arm_f._iter_lora_modules(model)]
                pz_c = make_mezzadri_haar_projectors(mod_keys, r=32, k_block=12, seed=30031)
                pm = {"calib_sec": 0.05, "num_modules": len(pz_c), "mean_blocked_dims": 12.0, "mean_null_frac": 20.0 / 32.0}
            _save_ablation_pz(pz_c, cp_p, a0_sha256=a0_sha, b0_sha256=b0_zero_sha, cfg_tag=f"3c_{pname}", extra_meta=pm)
        pz_specs[pname] = pz_c
        pz_metas[pname] = pm

    # 3. Train the 4 k=12 projector arms
    trained_arms: dict[str, dict[str, Any]] = {}
    vllm_jobs: list[dict[str, Any]] = []
    for pname in ("pz_fineweb_k12", "pz_wikipedia_k12", "pz_rand_tokens_k12", "p_rand_orth_k12"):
        arm_p = shard_dir / f"arm_{pname}.json"
        ad_p = shard_dir / f"ad_{pname}"
        if resume and arm_p.is_file() and ad_p.is_dir():
            trained_arms[pname] = json.loads(arm_p.read_text(encoding="utf-8"))
        else:
            _check_watchdog_or_exit(work_dir)
            core.restore_seed_weights(model, a0_snap)
            pz_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_specs[pname].items()}
            tr = cp2._train_sft_clean(
                model, tok, sql_train_enc, batch_order, arm_mode="nullspace_lora_fast", lr=3.0e-4, total_steps=256,
                pz_gpu=pz_gpu, expected_a0_sha=a0_sha,
            )
            fwd = _eval_sft_fwd_metrics(model, tok, bundle, sql_val_enc, tqa_enc, base_logits, pz_gpu=pz_gpu, eval_wiki_kl=True)
            bl.save_stripped_peft_adapter(model, ad_p, base_model_id=spec["model_id"], r=32, lora_alpha=64)
            rec = {"projector_meta": pz_metas[pname], **tr, **fwd}
            _atomic_json(arm_p, rec)
            trained_arms[pname] = rec
            del pz_gpu
            print(f"[3C:{pname}] val_nll={fwd['val_nll_256']:.4f} fw_kl={fwd['kl_256']['anchor_heldout_128']['kl_mean']:.5f} wiki_kl={fwd['wiki_heldout_128_kl']['kl_mean']:.5f}", flush=True)
        vllm_jobs.append({"name": pname, "adapter_dir": str(ad_p), "tasks": list(eval_tasks)})

    # 4. Dedicated lori_d_r20 equal-DoF (r=20, alpha=40, s=2.0) loop (NEVER call _train_sft_clean/freeze_lora_a on r20!)
    r20_p = shard_dir / "arm_lori_d_r20.json"
    r20_ad = shard_dir / "ad_3c_lori_d_r20_vllm"
    if resume and r20_p.is_file() and r20_ad.is_dir():
        trained_arms["lori_d_r20"] = json.loads(r20_p.read_text(encoding="utf-8"))
    else:
        _check_watchdog_or_exit(work_dir)
        t_r20 = time.monotonic()
        lcfg_20 = LoraConfig(r=20, lora_alpha=40, lora_dropout=0.0, bias="none", target_modules=list(v2.LORA_TARGETS), task_type="CAUSAL_LM")
        model.add_adapter("r20", lcfg_20)
        model.set_adapter("r20")
        torch.manual_seed(42 * 1009 + 20)
        torch.cuda.manual_seed_all(42 * 1009 + 20)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if ".r20." in n:
                    p.data = p.data.to(device=dev, dtype=torch.float32)
                    if "lora_A" in n:
                        torch.nn.init.kaiming_uniform_(p.data, a=math.sqrt(5.0))
                    elif "lora_B" in n:
                        p.data.zero_()
                p.requires_grad_((".r20." in n) and ("lora_B" in n))
        p = None  # release last named_parameters() tensor (lm_head ~1.08 GiB!) before vLLM subprocess
        tr_r20_params = [param for n, param in model.named_parameters() if (".r20." in n) and ("lora_B" in n) and param.requires_grad]
        assert len(tr_r20_params) == int(spec["num_lora_modules"])
        opt20 = torch.optim.AdamW(tr_r20_params, lr=3.0e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        sch20 = torch.optim.lr_scheduler.LambdaLR(opt20, core._make_cosine_lr_lambda(256, warmup_frac=0.10, min_lr_ratio=0.10))
        pad_id = int(tok.pad_token_id)
        model.train()
        r20_losses: list[float] = []
        for step in range(256):
            batch_samples = [sql_train_enc[i] for i in batch_order[step * 8 : (step + 1) * 8]]
            tot_sup = float(sum(s["n_sup"] for s in batch_samples))
            opt20.zero_grad(set_to_none=True)
            sl_sum = 0.0
            for mb_i in range(4):
                ids, mask, lbl = core._collate_microbatch(batch_samples[mb_i * 2 : (mb_i + 1) * 2], pad_id, dev)
                logits = model(input_ids=ids, attention_mask=mask).logits
                sl, sy = logits[:, :-1, :].contiguous(), lbl[:, 1:].contiguous()
                v = sy.ne(-100)
                ls = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
                (ls / tot_sup).backward()
                sl_sum += float(ls.detach().item())
                del logits, sl, sy, v, ls, ids, mask, lbl
            torch.nn.utils.clip_grad_norm_(tr_r20_params, 1.0)
            opt20.step()
            sch20.step()
            r20_losses.append(sl_sum / max(1.0, tot_sup))
        train_r20_sec = round(time.monotonic() - t_r20, 2)
        fwd_r20 = _eval_sft_fwd_metrics(model, tok, bundle, sql_val_enc, tqa_enc, base_logits, pz_gpu=None, eval_wiki_kl=True)
        bl.save_padded_or_concat_peft_adapter(model, r20_ad, base_model_id=spec["model_id"], adapter_names=("r20",), target_r=32, target_alpha=64)
        model.delete_adapter("r20")
        model.set_adapter("default")
        del opt20, sch20, tr_r20_params
        rec_r20 = {"r": 20, "lora_alpha": 40, "train_sec": train_r20_sec, "mean_loss_last16": round(sum(r20_losses[-16:]) / 16.0, 6), **fwd_r20}
        _atomic_json(r20_p, rec_r20)
        trained_arms["lori_d_r20"] = rec_r20
        print(f"[3C:lori_d_r20] val_nll={fwd_r20['val_nll_256']:.4f} fw_kl={fwd_r20['kl_256']['anchor_heldout_128']['kl_mean']:.5f} wiki_kl={fwd_r20['wiki_heldout_128_kl']['kl_mean']:.5f}", flush=True)
    vllm_jobs.append({"name": "lori_d_r20", "adapter_dir": str(r20_ad), "tasks": list(eval_tasks)})

    del model, tok, sql_train_enc, sql_val_enc, tqa_enc, a0_snap, pz_specs
    gc.collect()
    gc.collect()
    torch.cuda.empty_cache()

    vllm_map = v2.run_vllm_eval_subprocess(
        model_key=MODEL_KEY, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2560, offline=offline, job_tag="abl3c", enforce_eager=False,
    )
    for j in vllm_jobs:
        nm = j["name"]
        trained_arms[nm]["vllm"] = _slim_vllm_eval(vllm_map[nm])

    out = {
        "ablation": "3c_domain_prand_r20",
        "eval_tasks": list(eval_tasks),
        "wiki_bridge_step0": wiki_bridge,
        "trained_arms": trained_arms,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(done_p, out)
    print(f"[3C] COMPLETE ({out['wall_sec']}s)", flush=True)
    return out


# =============================================================================
# 6. Ablation 3D: Persistent AdamW + Row-Wise Weingarten + Pure-WD Check
# =============================================================================

def _resolve_3d_parity_paths(
    work_dir: Path,
    *,
    expb_bundle: Path | None,
    expb_t0: Path | None,
    sft_bundle: Path | None,
) -> tuple[Path, Path, Path]:
    v120_dir = Path(os.environ.get("NULLSPACE_V120_WORK_DIR", str(work_dir / "v120_parity")))
    v110_dir = Path(os.environ.get("NULLSPACE_V110_WORK_DIR", str(work_dir / "v110_parity")))
    p_expb = expb_bundle if expb_bundle is not None else (v120_dir / "cache_expB" / "continual_bundle.json")
    p_t0 = expb_t0 if expb_t0 is not None else (v120_dir / "ckpts_expB" / "t0_base_eval.json")
    p_sft = sft_bundle if sft_bundle is not None else (v110_dir / "cache" / "data_bundle.json")
    for flag, path in (("--expb-bundle", p_expb), ("--expb-t0", p_t0), ("--sft-bundle", p_sft)):
        if not path.is_file():
            raise FileNotFoundError(
                f"Ablation 3D requires {flag} at {path} (or set NULLSPACE_V120_WORK_DIR / NULLSPACE_V110_WORK_DIR)."
            )
    return p_expb, p_t0, p_sft


def run_ablation_3d(
    work_dir: Path,
    *,
    offline: bool,
    resume: bool,
    expb_bundle: Path | None = None,
    expb_t0: Path | None = None,
    sft_bundle: Path | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    shard_dir = work_dir / "ckpts_step3" / "3d"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_p = shard_dir / "ablation_3d_done.json"
    if resume and done_p.is_file():
        print("[3D] Resumed completed ablation_3d_done.json", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    print("[3D] Running persistent AdamW, 6-constant Exp-B parity, Weingarten & pure-WD ablation...", flush=True)
    p_expb, p_t0, p_sft = _resolve_3d_parity_paths(
        work_dir, expb_bundle=expb_bundle, expb_t0=expb_t0, sft_bundle=sft_bundle
    )
    cb = json.loads(p_expb.read_text(encoding="utf-8"))
    t0_expb = json.loads(p_t0.read_text(encoding="utf-8"))
    assert str(t0_expb.get("cfg_sha256", "")).startswith("57d4beec"), f"Unexpected ExpB t0 cfg_sha256: {t0_expb.get('cfg_sha256')}"
    base_b = json.loads(p_sft.read_text(encoding="utf-8"))

    model, tok = core.load_model_and_tokenizer(offline=offline)
    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    pz_path = work_dir / "factors" / "pz_qwen25_7b_s42.safetensors"
    pz_cpu, _ = v2.load_pz_strict(pz_path, expected_a0_sha256=a0_sha)
    pz_sha = _sha256_file(pz_path)
    dev = next(model.parameters()).device
    pz_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_cpu.items()}

    train_enc = {
        "t1_sql": expb.encode_task_items(tok, "t1_sql", base_b["sft_train"]),
        "t2_python": expb.encode_task_items(tok, "t2_python", cb["t2_train"]),
        "t3_json_pii": expb.encode_task_items(tok, "t3_json_pii", cb["t3_train"]),
        "t4_strategyqa": expb.encode_task_items(tok, "t4_strategyqa", cb["t4_train"]),
    }
    val_enc = {
        "t1_sql": expb.encode_task_items(tok, "t1_sql", base_b["sft_val"]),
        "t2_python": expb.encode_task_items(tok, "t2_python", cb["t2_val"]),
        "t3_json_pii": expb.encode_task_items(tok, "t3_json_pii", cb["t3_val"]),
        "t4_strategyqa": expb.encode_task_items(tok, "t4_strategyqa", cb["t4_val"]),
    }
    tqa_enc = core.preencode_tqa_items(tok, base_b["truthful_qa"])
    pad_id = int(tok.pad_token_id)

    def _run_3d_arm(arm_name: str, *, persist_opt: bool, do_pullback: bool) -> dict[str, Any]:
        arm_p = shard_dir / f"arm_{arm_name}.json"
        if resume and arm_p.is_file():
            return json.loads(arm_p.read_text(encoding="utf-8"))
        _check_watchdog_or_exit(work_dir)
        core.restore_seed_weights(model, a0_snap)
        arm_f.freeze_lora_a(model)
        tr_p = [p for p in model.parameters() if p.requires_grad]
        optimizer: Any = None
        evals: dict[str, Any] = {}
        leak_trace: list[dict[str, Any]] = []
        weingarten_points: list[dict[str, Any]] = []
        loss0_t1 = 0.0
        raw_step1_t1 = 0.0

        for ti, tk in enumerate(expb.TASK_KEYS):
            torch.manual_seed(42 * 1009 + ti * 97 + 2)  # 42380 on ti=0!
            torch.cuda.manual_seed_all(42 * 1009 + ti * 97 + 13)  # 42391 on ti=0!
            bo = _task_batch_order_expb(42, ti, len(train_enc[tk]), steps_t=128, eff_bs=8)
            if optimizer is None or not persist_opt:
                optimizer = torch.optim.AdamW(tr_p, lr=1.5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            else:
                for pg in optimizer.param_groups:
                    pg["lr"] = 1.5e-4
                    pg["initial_lr"] = 1.5e-4
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=core._make_cosine_lr_lambda(128, 0.10, 0.10))
            model.train()
            for step in range(1, 129):
                samples = [train_enc[tk][i] for i in bo[(step - 1) * 8 : step * 8]]
                st_toks = float(sum(int(s["n_sup"]) for s in samples))
                optimizer.zero_grad(set_to_none=True)
                loss_acc = 0.0
                for mb in range(0, 8, 2):
                    ids, mask, lbl = core._collate_microbatch(samples[mb : mb + 2], pad_id, dev)
                    sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                    sy = lbl[:, 1:]
                    v = sy.ne(-100)
                    ls = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
                    (ls / st_toks).backward()
                    loss_acc += float(ls.detach().item()) / st_toks
                    del sl, sy, v, ls, ids, mask, lbl
                if ti == 0 and step == 1:
                    loss0_t1 = loss_acc
                arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
                torch.nn.utils.clip_grad_norm_(tr_p, 1.0)
                need_step_leak = (step in (1, 16, 64, 128))
                b_prev = {arm_f.normalize_lora_module_key(m): lb.weight.detach().clone() for m, _, lb in arm_f._iter_lora_modules(model)} if need_step_leak else None
                optimizer.step()
                scheduler.step()
                if need_step_leak:
                    assert b_prev is not None
                    raw_lk = core.measure_matrix_leak(model, pz_gpu, kind="raw_step", b_prev=b_prev)["leak_norm"]
                    if ti == 0 and step == 1:
                        raw_step1_t1 = raw_lk
                    if step in (1, 64, 128):
                        wg = compute_rowwise_weingarten_prediction(model, optimizer, pz_gpu)
                        weingarten_points.append({"global_step": ti * 128 + step, "emp_raw_step_leak": round(raw_lk, 6), **wg})
                    del b_prev
                if do_pullback:
                    arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, prev_b=None, update_prev_b=False, return_ratio=False)
                if need_step_leak:
                    cum_lk = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]
                    leak_trace.append({"global_step": ti * 128 + step, "task": tk, "cum_leak": round(cum_lk, 8), "raw_step_leak": round(raw_lk, 6)})

            # Task-end eval
            vn = expb.eval_all_task_val_nlls(model, tok, val_enc)
            if ti < 3:
                fw64 = core.eval_exact_kl_nll(model, tok, base_b["anchor_heldout"][:64])
                ev_t = {
                    "val_nll": vn,
                    "fw64_kl": float(fw64["kl_mean"]),
                    "cum_leak": float(core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]),
                }
            else:
                anc = core.eval_exact_kl_nll(model, tok, base_b["anchor_heldout"])
                gsm_k = core.eval_exact_kl_nll(model, tok, base_b["gsm8k_ood_kl"])
                std_k = core.eval_exact_kl_nll(model, tok, base_b["stdlib_ood_kl"])
                mmlu_r, _ = core.eval_mmlu(model, tok, base_b["mmlu"], base_abcd_vocab_lp=t0_expb["base_mmlu_abcd_lp"], batch_size=8)
                tqa_r, _ = core.eval_truthfulqa(model, tok, tqa_enc, base_sum_scores=t0_expb["base_tqa_sum"], chunk_size=8)
                ev_t = {
                    "val_nll": vn,
                    "anchor_heldout_128_kl": float(anc["kl_mean"]),
                    "ood_gsm8k_64_kl": float(gsm_k["kl_mean"]),
                    "ood_stdlib_64_kl": float(std_k["kl_mean"]),
                    "mmlu_acc": float(mmlu_r["acc"]),
                    "mmlu_choice_kl": float(mmlu_r["choice_kl"]),
                    "tqa_mc1_acc": float(tqa_r["mc1_acc"]),
                    "tqa_mc1_choice_kl": float(tqa_r["mc1_choice_kl"]),
                    "cum_leak": float(core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]),
                    "delta_w_frob_sq": round(v2.compute_delta_w_frob_sq(model), 6),
                }
            evals[f"t{ti + 1}"] = ev_t
            print(f"[3D:{arm_name} T{ti + 1}] cum_leak={ev_t['cum_leak']:.6f} vn={vn[tk]['mean_nll']:.4f}", flush=True)

        rec = {
            "arm": arm_name,
            "persist_opt": persist_opt,
            "do_pullback": do_pullback,
            "t1_loss0": round(loss0_t1, 6),
            "t1_raw_step_1": round(raw_step1_t1, 6),
            "evals": evals,
            "leak_trace": leak_trace,
            "weingarten_points": weingarten_points,
        }
        _atomic_json(arm_p, rec)
        return rec

    arm_persist_go = _run_3d_arm("grad_only_persist_reset_lr", persist_opt=True, do_pullback=False)
    # Assert all 6 T1 Exp-B parity constants on grad_only_persist_reset_lr!
    t1_check = {
        "loss0": arm_persist_go["t1_loss0"],
        "mean_nll": arm_persist_go["evals"]["t1"]["val_nll"]["t1_sql"]["mean_nll"],
        "token_weighted_nll": arm_persist_go["evals"]["t1"]["val_nll"]["t1_sql"]["token_weighted_nll"],
        "fw64_kl": arm_persist_go["evals"]["t1"]["fw64_kl"],
        "cum_leak_128": arm_persist_go["evals"]["t1"]["cum_leak"],
        "raw_step_1": arm_persist_go["t1_raw_step_1"],
    }
    parity_diffs = {k: round(abs(float(t1_check[k]) - float(EXPB_T1_PARITY_CONSTANTS[k])), 6) for k in EXPB_T1_PARITY_CONSTANTS}
    print(f"[3D] T1 Exp-B 6-constant parity diffs: {parity_diffs}", flush=True)
    for k, dv in parity_diffs.items():
        assert dv <= 5e-3, f"3D T1 Exp-B parity constant {k} drifted: got {t1_check[k]} vs expected {EXPB_T1_PARITY_CONSTANTS[k]} (diff={dv})"

    arm_reset_go = _run_3d_arm("grad_only_reset_opt", persist_opt=False, do_pullback=False)
    arm_persist_full = _run_3d_arm("full_pullback_persist_reset_lr", persist_opt=True, do_pullback=True)
    assert float(arm_persist_full["evals"]["t4"]["cum_leak"]) < 1e-5

    # 1.2s Pure-WD (g=0, wd in {0.0, 0.01, 0.05}) verification with GPU b0_gpu passed as baseline_b=b0_gpu!
    core.restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    g_wd = torch.Generator(device="cpu").manual_seed(3401)
    with torch.no_grad():
        for _, _, lb in arm_f._iter_lora_modules(model):
            lb.weight.data.copy_((torch.randn(lb.weight.shape, generator=g_wd, dtype=torch.float32) * 0.01).to(device=dev))
    # Build b0_gpu directly on GPU (NEVER arm_f.snapshot_lora_b() CPU clone!)
    b0_gpu = {f"{mn}.lora_B.default.weight": lb.weight.detach().to(device=dev, dtype=torch.float32).clone() for mn, _, lb in arm_f._iter_lora_modules(model)}
    pure_wd_results: dict[str, Any] = {}
    try:
        for wd_val in (0.0, 0.01, 0.05):
            for mode_name, use_baseline in (("with_baseline_b", True), ("no_baseline_b", False)):
                with torch.no_grad():
                    for mn, _, lb in arm_f._iter_lora_modules(model):
                        lb.weight.data.copy_(b0_gpu[f"{mn}.lora_B.default.weight"])
                tr_p = [p for p in model.parameters() if p.requires_grad]
                opt_wd = torch.optim.AdamW(tr_p, lr=1e-3, weight_decay=float(wd_val))
                for _ in range(10):
                    opt_wd.zero_grad(set_to_none=True)
                    for p in tr_p:
                        p.grad = torch.zeros_like(p)
                    opt_wd.step()
                    arm_f.project_lora_b_step(
                        model, pz_gpu, baseline_b=(b0_gpu if use_baseline else None), prev_b=None, update_prev_b=False, return_ratio=False,
                    )
                # Measure ||(B - B_0)(I - P_z)||_F / ||B_0||_F & ||B - B_0||_F^2 using baseline_b=b0_gpu!
                db2_rel = v2.compute_delta_b_frob_sq(model, baseline_b=b0_gpu)
                num_p = den_0 = 0.0
                with torch.no_grad():
                    for mn, _, lb in arm_f._iter_lora_modules(model):
                        nk = arm_f.normalize_lora_module_key(mn)
                        b0_m = b0_gpu[f"{mn}.lora_B.default.weight"].double()
                        diff_m = lb.weight.detach().double() - b0_m
                        pz64 = pz_gpu[nk].double()
                        perp_m = diff_m - (diff_m @ pz64)
                        num_p += float((perp_m * perp_m).sum().item())
                        den_0 += float((b0_m * b0_m).sum().item())
                pure_wd_results[f"wd_{wd_val}_{mode_name}"] = {
                    "wd": wd_val,
                    "use_baseline_b": use_baseline,
                    "delta_b_frob_sq_vs_b0": round(db2_rel, 8),
                    "b0_perp_drift_rel": round(math.sqrt(num_p / max(den_0, 1e-30)), 8),
                }
                del opt_wd
    finally:
        b0_gpu.clear()
        pz_gpu.clear()
        model = tok = a0_snap = pz_cpu = train_enc = val_enc = tqa_enc = None  # type: ignore[assignment]
        gc.collect()
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "ablation": "3d_persistent_adamw_weingarten_wd",
        "pz_sha256_prefix": pz_sha[:12],
        "expb_t1_parity_observed": t1_check,
        "expb_t1_parity_expected": EXPB_T1_PARITY_CONSTANTS,
        "expb_t1_parity_max_diff": max(parity_diffs.values()),
        "arms": {
            "grad_only_persist_reset_lr": arm_persist_go,
            "grad_only_reset_opt": arm_reset_go,
            "full_pullback_persist_reset_lr": arm_persist_full,
        },
        "pure_wd_b0_check": pure_wd_results,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(done_p, out)
    print(f"[3D] COMPLETE ({out['wall_sec']}s)", flush=True)
    return out


# =============================================================================
# 7. Ablation 3E: B_0 != 0 Anchor Switch (Prop. 4 Structural Separation)
# =============================================================================

def run_ablation_3e(work_dir: Path, bundle: Mapping[str, Any], *, offline: bool, resume: bool, t2_steps: int = 128) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    shard_dir = work_dir / "ckpts_step3" / "3e"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done_p = shard_dir / "ablation_3e_done.json"
    if resume and done_p.is_file():
        print("[3E] Resumed completed ablation_3e_done.json", flush=True)
        return json.loads(done_p.read_text(encoding="utf-8"))

    t0 = time.monotonic()
    print(f"[3E] Running B_0 != 0 anchor-switch structural separation (T1=96st PII -> T2={t2_steps}st SQL)...", flush=True)
    fac_dir = work_dir / "factors"
    abl_fac = fac_dir / "ablations"
    abl_fac.mkdir(parents=True, exist_ok=True)

    model, tok = v2.load_v2_model_and_tokenizer(MODEL_KEY, offline=offline, r=32, lora_alpha=64)
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)

    pii_train_items = bundle["cl_tasks"]["pii_train"][:768]
    pii_anchor_items = bundle["cl_tasks"]["pii_train"][960:1024]
    pii_val_64 = bundle["cl_tasks"]["pii_val"][:64]
    sql_train_items = bundle["sql_train"][: max(1024, t2_steps * 8)]
    sql_val_100 = bundle["sql_val_200"][:100]

    pii_train_enc = [x for x in (v2.encode_sft_pair(tok, [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}], it["target_json"], model_key=MODEL_KEY, max_len=512) for it in pii_train_items) if x is not None]
    pii_val_enc = [x for x in (v2.encode_sft_pair(tok, [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}], it["target_json"], model_key=MODEL_KEY, max_len=512) for it in pii_val_64) if x is not None]
    sql_train_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in sql_train_items) if x is not None]
    sql_val_enc = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=MODEL_KEY, max_len=512) for it in sql_val_100) if x is not None]

    # Thin 20-line eager eval wrapper using core.zero_warning_generate(..., batch_size=24) — 0 vLLM!
    def _eval_3e_eager(baseline_b_gpu: Mapping[str, Any] | None = None, pz_check: Mapping[str, Any] | None = None) -> dict[str, Any]:
        pii_prompts = [v2.render_chat(tok, [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}], model_key=MODEL_KEY, add_generation_prompt=True) for it in pii_val_64]
        sql_prompts = [v2.render_chat(tok, v2._sql_messages(it), model_key=MODEL_KEY, add_generation_prompt=True) for it in sql_val_100]
        try:
            pii_preds, w1 = core.zero_warning_generate(model, tok, pii_prompts, max_new_tokens=384, batch_size=24)
            sql_preds, w2 = core.zero_warning_generate(model, tok, sql_prompts, max_new_tokens=256, batch_size=24)
        finally:
            tok.padding_side = "right"
        pii_sc = v2.score_t3_pii_v2(pii_val_64, pii_preds)
        ex_bits = [int(ok and core.rows_equal(rows, it["gold_rows"], bool(it["ordered"]))) for it, pr in zip(sql_val_100, sql_preds, strict=True) for ok, rows, _ in (core.exec_readonly_sqlite(it["sql_context"], pr, gold_filter=False),)]
        kl_fw = v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"], max_seq_len=512)
        kl_std = v2.eval_exact_kl_nll_v2(model, tok, bundle["stdlib_ood_kl"], max_seq_len=512)
        vn_pii = v2.eval_target_val_nll_v2(model, tok, pii_val_enc, batch_size=4)["token_weighted_nll"]
        vn_sql = v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)["token_weighted_nll"]
        dw2 = v2.compute_delta_w_frob_sq(model, lora_alpha=64.0, lora_r=32, baseline_b=baseline_b_gpu)
        b0_err = None
        if baseline_b_gpu is not None and pz_check is not None:
            num_e = den_0 = 0.0
            with torch.no_grad():
                for mn, _, lb in arm_f._iter_lora_modules(model):
                    nk = arm_f.normalize_lora_module_key(mn)
                    b0_m = baseline_b_gpu[f"{mn}.lora_B.default.weight"].double()
                    d_m = lb.weight.detach().double() - b0_m
                    p_m = pz_check[nk].double()
                    perp = d_m - (d_m @ p_m)
                    num_e += float((perp * perp).sum().item())
                    den_0 += float((b0_m * b0_m).sum().item())
            b0_err = math.sqrt(num_e / max(den_0, 1e-30))
        return {
            "t1_pii_typed_micro_f1": round(float(pii_sc["typed_micro_f1"]), 6),
            "t1_pii_em_acc": round(float(pii_sc["em_acc"]), 6),
            "t1_pii_schema_valid": round(float(pii_sc["schema_valid"]), 6),
            "t2_sql_ex_100": round(sum(ex_bits) / float(len(ex_bits)), 6),
            "t1_pii_val_nll": round(float(vn_pii), 6),
            "t2_sql_val_nll": round(float(vn_sql), 6),
            "fw128_kl": round(float(kl_fw["kl_mean"]), 6),
            "stdlib64_kl": round(float(kl_std["kl_mean"]), 6),
            "delta_w_frob_sq_t2": round(float(dw2), 6),
            "b0_preserve_err": round(float(b0_err), 8) if b0_err is not None else None,
            "gen_warnings": int(w1 + w2),
        }

    # Custom B_0 != 0 SFT loop (NEVER calls _train_sft_clean, which hardcodes baseline_b=None!)
    def _train_b0_sft(
        enc_items: list[dict[str, Any]],
        *,
        steps: int,
        lr: float,
        seed_ord: int,
        pz_gpu: Mapping[str, Any] | None = None,
        baseline_b_gpu: Mapping[str, Any] | None = None,
        weight_decay: float = 0.0,
    ) -> float:
        t_tr = time.monotonic()
        arm_f.freeze_lora_a(model)
        tr_p = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(tr_p, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=float(weight_decay))
        sch = torch.optim.lr_scheduler.LambdaLR(opt, core._make_cosine_lr_lambda(steps, warmup_frac=0.10, min_lr_ratio=0.10))
        rng = random.Random(seed_ord)
        idxs = list(range(len(enc_items)))
        rng.shuffle(idxs)
        order = (idxs * ((steps * 8 // max(1, len(idxs))) + 1))[: steps * 8]
        model.train()
        for step in range(steps):
            sub = [enc_items[i] for i in order[step * 8 : (step + 1) * 8]]
            tot_sup = float(sum(s["n_sup"] for s in sub))
            opt.zero_grad(set_to_none=True)
            for mb in range(0, 8, 2):
                ids, mask, lbl = core._collate_microbatch(sub[mb : mb + 2], pad_id, dev)
                sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                sy = lbl[:, 1:]
                v = sy.ne(-100)
                ls = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
                (ls / tot_sup).backward()
                del sl, sy, v, ls, ids, mask, lbl
            if pz_gpu is not None:
                arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
            torch.nn.utils.clip_grad_norm_(tr_p, 1.0)
            opt.step()
            sch.step()
            if pz_gpu is not None:
                arm_f.project_lora_b_step(model, pz_gpu, baseline_b=baseline_b_gpu, prev_b=None, update_prev_b=False, return_ratio=False)
        del opt, sch, tr_p
        return round(time.monotonic() - t_tr, 2)

    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    kaiming_norms = {arm_f.normalize_lora_module_key(m): float(torch.linalg.norm(la.weight.detach().float()).item()) for m, la, _ in arm_f._iter_lora_modules(model)}
    spec = v2.MODEL_SPECS[MODEL_KEY]

    # 1. Shared T1 PII checkpoint (96 steps -> B_0 != 0!)
    t1_ad = shard_dir / "ad_t1_pii_shared"
    t1_meta_p = shard_dir / "t1_pii_shared.json"
    if resume and t1_ad.is_dir() and t1_meta_p.is_file():
        bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
        t1_shared = json.loads(t1_meta_p.read_text(encoding="utf-8"))
    else:
        core.restore_seed_weights(model, a0_snap)
        t1_sec = _train_b0_sft(pii_train_enc, steps=96, lr=3.0e-4, seed_ord=35001)
        bl.save_stripped_peft_adapter(model, t1_ad, base_model_id=spec["model_id"], r=32, lora_alpha=64)
        t1_ev = _eval_3e_eager()
        t1_shared = {"train_sec": t1_sec, **t1_ev}
        _atomic_json(t1_meta_p, t1_shared)
    print(f"[3E:T1_PII_shared] F1={t1_shared['t1_pii_typed_micro_f1']:.4f} EM={t1_shared['t1_pii_em_acc']:.4f} SQL={t1_shared['t2_sql_ex_100']:.4f}", flush=True)

    # Snapshot GPU b0_gpu inside try/finally!
    b0_gpu = {f"{mn}.lora_B.default.weight": lb.weight.detach().to(device=dev, dtype=torch.float32).clone() for mn, _, lb in arm_f._iter_lora_modules(model)}
    b0_t1_sha = arm_f._hash_lora_a_tensors({arm_f.normalize_lora_module_key(m): lb.weight for m, _, lb in arm_f._iter_lora_modules(model)})
    b_prev_gpu: dict[str, Any] = {}
    arms_out: dict[str, Any] = {}
    try:
        # Build joint anchor list: 32 FW + 32 chat-formatted PII (via v2.PII_SYSTEM)
        pii_chat_anchors = [
            v2.render_chat(tok, [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}, {"role": "assistant", "content": it["target_json"]}], model_key=MODEL_KEY, add_generation_prompt=False)
            for it in pii_anchor_items[:32]
        ]
        joint_anchors = list(bundle["anchor_calib_64"][:32]) + pii_chat_anchors

        # Calibrate P_z^{joint} on T1 model state (with T1 adapter ENABLED!)
        pz_joint_p = build_ablation_pz_path(work_dir, tag="3e_joint", kx=len(joint_anchors), mbf=0.375, ek=0.80, b0_sha256=b0_t1_sha)
        if resume and pz_joint_p.is_file() and pz_joint_p.with_suffix(".meta.json").is_file():
            pz_joint_cpu, pz_j_meta = v2.load_pz_strict(pz_joint_p, expected_a0_sha256=a0_sha, expected_b0_sha256=b0_t1_sha, expected_tag="3e_joint")
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            t_pj = time.monotonic()
            pz_joint_cpu, pst = arm_f.calibrate_arm_f_projectors(
                model, tok, joint_anchors, k_x=len(joint_anchors), energy_keep=0.80, max_block_frac=0.375, min_null_dims=8, cache_path=None,
            )
            pz_j_meta = {**pst, "calib_sec": round(time.monotonic() - t_pj, 2)}
            _save_ablation_pz(pz_joint_cpu, pz_joint_p, a0_sha256=a0_sha, b0_sha256=b0_t1_sha, cfg_tag="3e_joint", extra_meta=pz_j_meta)
        pz_joint_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_joint_cpu.items()}
        pz_gen_cpu, _ = v2.load_pz_strict(fac_dir / "pz_qwen25_7b_s42.safetensors", expected_a0_sha256=a0_sha)
        pz_gen_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_gen_cpu.items()}
        b_prev_gpu: dict[str, Any] = {}

        # Arm 1: ns_posthoc_joint (B_0 != 0 + P_z^{joint})
        p1 = shard_dir / "arm_ns_posthoc_joint.json"
        if resume and p1.is_file():
            arms_out["ns_posthoc_joint"] = json.loads(p1.read_text(encoding="utf-8"))
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            t_s = _train_b0_sft(sql_train_enc, steps=t2_steps, lr=3.0e-4, seed_ord=35002, pz_gpu=pz_joint_gpu, baseline_b_gpu=b0_gpu)
            ev1 = _eval_3e_eager(baseline_b_gpu=b0_gpu, pz_check=pz_joint_gpu)
            assert ev1["b0_preserve_err"] is not None and ev1["b0_preserve_err"] < 1e-6, ev1["b0_preserve_err"]
            arms_out["ns_posthoc_joint"] = {"train_sec": t_s, "pz_calib_sec": pz_j_meta["calib_sec"], **ev1}
            _atomic_json(p1, arms_out["ns_posthoc_joint"])

        # 17s wd=0.05 preservation check on ns_posthoc_joint
        p_wd = shard_dir / "wd005_check.json"
        if resume and p_wd.is_file():
            wd005_check = json.loads(p_wd.read_text(encoding="utf-8"))
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            t_w = _train_b0_sft(sql_train_enc, steps=16, lr=3.0e-4, seed_ord=35099, pz_gpu=pz_joint_gpu, baseline_b_gpu=b0_gpu, weight_decay=0.05)
            num_e = den_0 = 0.0
            with torch.no_grad():
                for mn, _, lb in arm_f._iter_lora_modules(model):
                    nk = arm_f.normalize_lora_module_key(mn)
                    b0_m = b0_gpu[f"{mn}.lora_B.default.weight"].double()
                    d_m = lb.weight.detach().double() - b0_m
                    perp = d_m - (d_m @ pz_joint_gpu[nk].double())
                    num_e += float((perp * perp).sum().item())
                    den_0 += float((b0_m * b0_m).sum().item())
            err_wd = math.sqrt(num_e / max(den_0, 1e-30))
            assert err_wd < 1e-6, f"3E wd=0.05 b0_preserve_err >= 1e-6: {err_wd}"
            wd005_check = {"steps": 16, "weight_decay": 0.05, "train_sec": t_w, "b0_preserve_err": round(err_wd, 8), "passed": True}
            _atomic_json(p_wd, wd005_check)

        # Arm 2: unconstrained_cont
        p2 = shard_dir / "arm_unconstrained_cont.json"
        if resume and p2.is_file():
            arms_out["unconstrained_cont"] = json.loads(p2.read_text(encoding="utf-8"))
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            t_s = _train_b0_sft(sql_train_enc, steps=t2_steps, lr=3.0e-4, seed_ord=35002, pz_gpu=None, baseline_b_gpu=None)
            arms_out["unconstrained_cont"] = {"train_sec": t_s, **_eval_3e_eager(baseline_b_gpu=b0_gpu)}
            _atomic_json(p2, arms_out["unconstrained_cont"])

        # Arm 3: ns_posthoc_gen_only
        p3 = shard_dir / "arm_ns_posthoc_gen_only.json"
        if resume and p3.is_file():
            arms_out["ns_posthoc_gen_only"] = json.loads(p3.read_text(encoding="utf-8"))
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            t_s = _train_b0_sft(sql_train_enc, steps=t2_steps, lr=3.0e-4, seed_ord=35002, pz_gpu=pz_gen_gpu, baseline_b_gpu=b0_gpu)
            ev3 = _eval_3e_eager(baseline_b_gpu=b0_gpu, pz_check=pz_gen_gpu)
            assert ev3["b0_preserve_err"] is not None and ev3["b0_preserve_err"] < 1e-6
            arms_out["ns_posthoc_gen_only"] = {"train_sec": t_s, **ev3}
            _atomic_json(p3, arms_out["ns_posthoc_gen_only"])

        # Arm 4: lora_null_reinit_single (factored use_adapted_w1=True w/ T1 adapter ENABLED & W_0 untouched!)
        p4 = shard_dir / "arm_lora_null_reinit_single.json"
        if resume and p4.is_file():
            arms_out["lora_null_reinit_single"] = json.loads(p4.read_text(encoding="utf-8"))
        else:
            bl.load_stripped_peft_adapter(model, t1_ad, adapter_name="default")
            ln_w1_p = abl_fac / f"lora_null_3e_w1_{b0_t1_sha[:12]}_qwen25_7b.safetensors"
            a0_w1, m_w1 = bl.calibrate_lora_null_v2(
                model, tok, joint_anchors, cache_path=ln_w1_p, r=32, lora_alpha=64.0, max_seq_len=512,
                kaiming_a0_norms=kaiming_norms, force_recompute=not (resume and ln_w1_p.is_file()), save_cache=True,
                use_adapted_w1=True, check_nullity_bounds=False,
            )
            # Single-adapter LoRA-Null reinit overwrites A_0 and zeros B (destroying T1 B_0 per Prop. 4!)
            bl.apply_lora_null_v2_weights(model, a0_w1)
            t_s = _train_b0_sft(sql_train_enc, steps=t2_steps, lr=1.27e-4, seed_ord=35002, pz_gpu=None, baseline_b_gpu=None)
            arms_out["lora_null_reinit_single"] = {"train_sec": t_s, "calib_meta": m_w1, **_eval_3e_eager()}
            _atomic_json(p4, arms_out["lora_null_reinit_single"])

        # Arm 5: lora_null_t0_cont (own 96-step T1 PII on A_0^{LN} -> screen {8.5e-5, 1.5e-4}, bounded 2.5e-4 probe)
        p5 = shard_dir / "arm_lora_null_t0_cont.json"
        if resume and p5.is_file():
            arms_out["lora_null_t0_cont"] = json.loads(p5.read_text(encoding="utf-8"))
        else:
            ln_a0_t0, _ = bl.calibrate_lora_null_v2(
                model, tok, [], cache_path=fac_dir / "lora_null_c128_qwen25_7b.safetensors",
                r=32, lora_alpha=64.0, force_recompute=False, save_cache=False,
            )
            screen_res: list[dict[str, Any]] = []
            best_ad = shard_dir / "ad_ln_t0_pii_best"
            best_f1 = -1.0
            best_lr = 1.5e-4

            def _try_ln_t1(cand_lr: float) -> dict[str, Any]:
                nonlocal best_f1, best_lr
                bl.apply_lora_null_v2_weights(model, ln_a0_t0)
                t_1 = _train_b0_sft(pii_train_enc, steps=96, lr=cand_lr, seed_ord=35001)
                pii_pr = [v2.render_chat(tok, [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}], model_key=MODEL_KEY, add_generation_prompt=True) for it in pii_val_64]
                try:
                    preds, _ = core.zero_warning_generate(model, tok, pii_pr, max_new_tokens=384, batch_size=24)
                finally:
                    tok.padding_side = "right"
                sc = v2.score_t3_pii_v2(pii_val_64, preds)
                f1_v = float(sc["typed_micro_f1"])
                if f1_v > best_f1:
                    best_f1 = f1_v
                    best_lr = cand_lr
                    bl.save_stripped_peft_adapter(model, best_ad, base_model_id=spec["model_id"], r=32, lora_alpha=64)
                return {"lr": cand_lr, "train_sec": t_1, "typed_micro_f1": round(f1_v, 6), "em_acc": round(float(sc["em_acc"]), 6)}

            for lr_c in (8.5e-5, 1.5e-4):
                screen_res.append(_try_ln_t1(lr_c))
            if best_f1 < float(t1_shared["t1_pii_typed_micro_f1"]) - 0.030:
                screen_res.append(_try_ln_t1(2.5e-4))
            gap_pp = round((best_f1 - float(t1_shared["t1_pii_typed_micro_f1"])) * 100.0, 3)
            parity_met = bool(best_f1 >= float(t1_shared["t1_pii_typed_micro_f1"]) - 0.030)

            bl.load_stripped_peft_adapter(model, best_ad, adapter_name="default")
            b_prev_gpu = {f"{mn}.lora_B.default.weight": lb.weight.detach().to(device=dev, dtype=torch.float32).clone() for mn, _, lb in arm_f._iter_lora_modules(model)}
            t_s = _train_b0_sft(sql_train_enc, steps=t2_steps, lr=1.27e-4, seed_ord=35002, pz_gpu=None, baseline_b_gpu=None)
            ev5 = _eval_3e_eager(baseline_b_gpu=b_prev_gpu)
            arms_out["lora_null_t0_cont"] = {
                "t1_pii_screen": screen_res,
                "t1_selected_lr": best_lr,
                "t1_best_pii_f1": round(best_f1, 6),
                "t1_parity_met": parity_met,
                "t1_pii_gap_pp": gap_pp,
                "train_sec": t_s,
                **ev5,
            }
            _atomic_json(p5, arms_out["lora_null_t0_cont"])

        del pz_joint_gpu, pz_gen_gpu
    finally:
        b0_gpu.clear()
        b_prev_gpu.clear()
        model = tok = a0_snap = None  # type: ignore[assignment]
        gc.collect()
        gc.collect()
        torch.cuda.empty_cache()

    for an, ad in arms_out.items():
        print(f"[3E:{an}] T1_PII_F1={ad['t1_pii_typed_micro_f1']:.4f} T2_SQL_EX={ad['t2_sql_ex_100']:.4f} fw128_kl={ad['fw128_kl']:.5f}", flush=True)

    out = {
        "ablation": "3e_b0_nonzero_anchor_switch",
        "t1_steps": 96,
        "t2_steps": int(t2_steps),
        "t1_pii_shared": t1_shared,
        "wd005_preservation_check": wd005_check,
        "arms": arms_out,
        "wall_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(done_p, out)
    print(f"[3E] COMPLETE ({out['wall_sec']}s)", flush=True)
    return out


# =============================================================================
# 8. CLI Entrypoint & Canonical Assembly (Zero Top-Level ML Imports)
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NullSpace-LoRA v2.0.0 Step 3 Ablations 3A-3E (Qwen2.5-7B s42)")
    ap.add_argument("--only", type=str, default="3a,3b,3c,3d,3e", help="Comma-separated subset of {3a,3b,3c,3d,3e}")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tight-valve", action="store_true", help="3B Mode B (64st) + 3C SQL-only valve")
    ap.add_argument("--t2-steps-3e", type=int, default=128)
    ap.add_argument("--expb-bundle", type=Path, default=None, help="Path to Exp-B continual_bundle.json (for 3D parity)")
    ap.add_argument("--expb-t0", type=Path, default=None, help="Path to Exp-B t0_base_eval.json (for 3D parity)")
    ap.add_argument("--sft-bundle", type=Path, default=None, help="Path to v1.1.0 SFT data_bundle.json (for 3D parity)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    selected = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    for s in selected:
        assert s in ALL_ABLATIONS, f"Unknown ablation {s!r}; expected subset of {ALL_ABLATIONS}"

    v2.set_deterministic_precision()
    bundle, bundle_sha = v2.build_or_load_v2_bundle(args.work_dir, offline=args.offline)
    t_all = time.monotonic()

    if "3a" in selected:
        run_ablation_3a(args.work_dir, bundle, offline=args.offline, resume=args.resume)
    if "3b" in selected:
        run_ablation_3b(args.work_dir, bundle, offline=args.offline, resume=args.resume, tight_valve=args.tight_valve)
    if "3c" in selected:
        run_ablation_3c(args.work_dir, bundle, offline=args.offline, resume=args.resume, tight_valve=args.tight_valve)
    if "3d" in selected:
        run_ablation_3d(
            args.work_dir,
            offline=args.offline,
            resume=args.resume,
            expb_bundle=args.expb_bundle,
            expb_t0=args.expb_t0,
            sft_bundle=args.sft_bundle,
        )
    if "3e" in selected:
        run_ablation_3e(args.work_dir, bundle, offline=args.offline, resume=args.resume, t2_steps=args.t2_steps_3e)

    # Assemble canonical results/v2_ablations_3a_3e_qwen25_7b.json ONLY once all 5 shards exist!
    shards = {k: args.work_dir / "ckpts_step3" / k / f"ablation_{k}_done.json" for k in ALL_ABLATIONS}
    if args.out is not None and all(p.is_file() for p in shards.values()):
        abls = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in shards.items()}
        arm_f_p = _REPO_ROOT / "nullspace_lora" / "arm_f.py"
        arm_f_sha = _sha256_file(arm_f_p)
        arm_f_loc = len(arm_f_p.read_text(encoding="utf-8").splitlines())
        tot_gpu = round(max(time.monotonic() - t_all, sum(float(abls[k].get("wall_sec", 0.0)) for k in ALL_ABLATIONS)), 2)

        g0_checks = {
            "all_5_ablations_complete": len(abls) == 5,
            "arm_f_integrity": bool(arm_f_sha == EXPECTED_ARM_F_V2_SHA256 and arm_f_loc == 186),
            "check_3b_parity_gate": bool(abls["3b"]["parity_gate_from_cp2a"]["passed"]),
            "check_3d_expb_6const_parity": bool(float(abls["3d"]["expb_t1_parity_max_diff"]) <= 5e-3),
            "check_3d_full_pullback_leak": bool(float(abls["3d"]["arms"]["full_pullback_persist_reset_lr"]["evals"]["t4"]["cum_leak"]) < 1e-5),
            "check_3e_b0_preserve_and_wd": bool(
                float(abls["3e"]["arms"]["ns_posthoc_joint"]["b0_preserve_err"]) < 1e-6
                and abls["3e"]["wd005_preservation_check"]["passed"]
            ),
        }
        g0_checks["all_ok"] = all(g0_checks.values())
        assert g0_checks["all_ok"] is True, f"Stage 5 g0_checks failed: {g0_checks}"

        payload = {
            "schema_version": "nullspace_v2_ablations_v1",
            "status": "complete",
            "model_key": MODEL_KEY,
            "meta": {
                "arm_f_sha256": arm_f_sha,
                "arm_f_loc": arm_f_loc,
                "bundle_sha256": bundle_sha,
                "model_key": MODEL_KEY,
                "model_id": v2.MODEL_SPECS[MODEL_KEY]["model_id"],
                "model_revision": v2.MODEL_SPECS[MODEL_KEY]["revision"],
                "seed": 42,
                "tight_valve": bool(args.tight_valve),
                "total_gpu_sec": tot_gpu,
                "dataset_pins": v2.V2_DATASET_PINS,
            },
            "ablation_3a": abls["3a"],
            "ablation_3b": abls["3b"],
            "ablation_3c": abls["3c"],
            "ablation_3d": abls["3d"],
            "ablation_3e": abls["3e"],
            "g0_checks": g0_checks,
        }
        raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if len(raw.encode("utf-8")) > 600 * 1024:
            raw = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
        n_bytes = len(raw.encode("utf-8"))
        assert n_bytes <= 600 * 1024, f"Ablations JSON {n_bytes} B > 600 KiB!"
        for banned in ("/ro" + "ot/", "/mn" + "t/", "C:\\" + "Users\\", "C:\\\\" + "Users\\\\", "C:/" + "Users/"):
            assert banned not in raw, f"Host path leaked in ablations JSON: {banned!r}"
        v2._fsync_atomic_write_text(args.out, raw)
        print(f"[abl] FINALIZED -> {args.out} ({n_bytes} B, g0_all_ok=True)", flush=True)
    elif args.out is not None:
        missing = [k for k, p in shards.items() if not p.is_file()]
        print(f"[abl] Not finalizing yet — missing shards: {missing}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
