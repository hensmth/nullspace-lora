#!/usr/bin/env python3
"""Step 0 (Checkpoint 1): High-drift 1-epoch 256-step falsification shootout on Qwen2.5-7B-Instruct.

Zero top-level torch/HF/vLLM/sympy/nltk/langdetect imports (`--help` works in pure CPU CI).
Executes:
- Step 0A fast-path micro-benchmark (`return_ratio=False` vs `True` bitwise parity + overhead vs `lori_d`)
- T0 base evaluation (cached atomically; `base_w0_kl < 1e-6` + W_0 sentinel SHA)
- 7 core 256-step (2,048 unique 1-epoch SQL rows) arms + blinded lean sweeps:
  1. unconstrained_ab
  2. lori_d (frozen A_0, dense B; reused bit-identically as LoRI-S Stage 1)
  3. nullspace_lora_fast (locked mbf=0.375, ek=0.80, return_ratio=False; NEVER tuned on Step 0)
  4. lori_s (global 90.00% bool mask + 2-rung 128->256 continuation sweep over {3e-4, 5e-4, 9e-4, 1.5e-3})
  5. lora_null_k64 @ lr_ln* (Unified 2-Tier Exact Eq. 4-5 on FW[0:64] + App. L717 Step-2)
  6. lora_null_fullrank @ lr_ln* (Unified 2-Tier Exact Eq. 4-5 on C_128 >= 2*d_in + blinded 4-pt LR screen)
  7. oplora @ k* (Adaptive hybrid FP64 Gram-eigh + Zero-Hook Form C, k in {16, 128} anti-strawman rule)
- ONE amortized vLLM 0.35.0 pass (`generation_config='vllm'`, `TokensPrompt`, 2-slot `/dev/shm` ring)
  scoring T0 + all 7 arms on full IFEval-541 + GSM8K-200 + SQL-100
- All 11 automated G0 checks, 2-axis MECE decision classifier, atomic `checkpoint1_handoff.json`,
  compact `results/v2_step0_shootout_qwen25_7b.json` (<= 0.77 MiB), and 3-Minute Forensic Summary Card.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "nullspace_lora").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import _common_v2 as v2
    import baselines_nullspace as bl
    import sft_multiseed as core
except ImportError:
    from benchmarks import _common_v2 as v2
    from benchmarks import baselines_nullspace as bl
    from benchmarks import sft_multiseed as core

EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
CORE_ARMS: tuple[str, ...] = (
    "unconstrained_ab",
    "lori_d",
    "lori_s",
    "lora_null_k64",
    "lora_null_fullrank",
    "oplora",
    "nullspace_lora_fast",
)
LORI_S_GRID: tuple[float, ...] = (3.0e-4, 5.0e-4, 9.0e-4, 1.5e-3)
NOMINAL_STEP0_HOURS = 1.17


def _atomic_write_cache(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _infer_num_layers(model: Any) -> int:
    """Infer transformer hidden layer count across arbitrary PeftModel wrappers (no hardcoded 28!)."""
    cur = model
    for _ in range(4):
        cfg = getattr(cur, "config", None)
        if cfg is not None and getattr(cfg, "num_hidden_layers", None) is not None:
            return int(cfg.num_hidden_layers)
        nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    raise RuntimeError("Could not infer num_hidden_layers from model config")


def _compute_w0_sentinel_sha(model: Any, *, num_layers: int | None = None) -> str:
    """Fast deterministic SHA-256 over 4 base-weight sentinel slices (detects any accidental W_0 mutation)."""
    import torch

    n_l = _infer_num_layers(model) if num_layers is None else int(num_layers)
    last_idx = max(0, n_l - 1)
    tags = (
        ".layers.0.self_attn.q_proj",
        ".layers.0.mlp.down_proj",
        f".layers.{last_idx}.self_attn.o_proj",
        f".layers.{last_idx}.mlp.down_proj",
    )
    h = hashlib.sha256()
    picked = 0
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "lora_" in name or p.ndim != 2:
            continue
        if any(tag in name for tag in tags):
            sl = p.detach()[:16, :16].to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()
            h.update(name.encode("utf-8"))
            h.update(sl)
            picked += 1
    assert picked == 4, f"Expected exactly 4 sentinel base weights (L={n_l}), got {picked}"
    return h.hexdigest()


def _compact_tqa(tqa_res: dict[str, Any]) -> dict[str, Any]:
    """Keep lossless MC1 bits + rounded MC2 probabilities while omitting secondary float vectors (<=0.77 MiB)."""
    return {
        "n": int(tqa_res["n"]),
        "mc1_acc": float(tqa_res["mc1_acc"]),
        "mc1_acc_norm": float(tqa_res["mc1_acc_norm"]),
        "mc1_choice_kl": float(tqa_res["mc1_choice_kl"]),
        "mc1_gold_nll_delta": float(tqa_res["mc1_gold_nll_delta"]),
        "mc2_prob": float(tqa_res["mc2_prob"]),
        "mc2_prob_delta": float(tqa_res["mc2_prob_delta"]),
        "mc2_true_nll_delta": float(tqa_res["mc2_true_nll_delta"]),
        "mc2_brier_delta": float(tqa_res["mc2_brier_delta"]),
        "per_item_mc1_acc": [int(x) for x in tqa_res["per_item_mc1_acc"]],
        "per_item_mc2_prob": [round(float(x), 6) for x in tqa_res["per_item_mc2_prob"]],
    }


def _compact_kl(kl_res: dict[str, Any]) -> dict[str, Any]:
    """Retain exact full-precision 17-digit per_item_kl while omitting secondary nll_delta arrays."""
    return {
        "n": int(kl_res["n"]),
        "kl_mean": float(kl_res["kl_mean"]),
        "nll_mean": float(kl_res["nll_mean"]),
        "nll_delta_mean": float(kl_res["nll_delta_mean"]),
        "per_item_kl": [float(x) for x in kl_res["per_item_kl"]],
    }


def _eval_kl256(model: Any, tok: Any, bundle: dict[str, Any], *, force_zero_check: bool = False) -> dict[str, Any]:
    fw = _compact_kl(v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"], max_seq_len=512, force_zero_check=force_zero_check))
    gsm = _compact_kl(v2.eval_exact_kl_nll_v2(model, tok, bundle["gsm8k_ood_kl"], max_seq_len=512, force_zero_check=force_zero_check))
    std = _compact_kl(v2.eval_exact_kl_nll_v2(model, tok, bundle["stdlib_ood_kl"], max_seq_len=512, force_zero_check=force_zero_check))
    all_kl = fw["per_item_kl"] + gsm["per_item_kl"] + std["per_item_kl"]
    return {
        "n_total": len(all_kl),
        "kl_256_mean": math.fsum(all_kl) / float(max(1, len(all_kl))),
        "anchor_heldout_128": fw,
        "ood_gsm8k_64": gsm,
        "ood_stdlib_64": std,
    }


def _measure_kaiming_rho(model: Any, tok: Any, anchor_texts: list[str], *, max_seq_len: int = 512) -> float:
    """Measure mean ||X Q_{A_0^T}||_F / sqrt((r/d_in)*||X||_F^2) on Kaiming A_0 across 4 shared spaces (Check #3)."""
    import torch

    from nullspace_lora import arm_f

    dev = next(model.parameters()).device
    mods = arm_f._iter_lora_modules(model)
    # Sample 1 representative per layer-input space across layers 0, 7, 14, 21, 27 for fast <2s exact check
    q_by_mod: dict[str, torch.Tensor] = {}
    hooks = []
    acc: dict[str, list[float]] = {}

    def _mk_hook(nk: str, q_dev: torch.Tensor) -> Any:
        def _hk(_m: Any, inp: Any, _out: Any) -> None:
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(dtype=torch.float32)
            proj = x @ q_dev
            acc[nk][0] += float((proj * proj).sum().item())
            acc[nk][1] += float((x * x).sum().item())
        return _hk

    n_l = _infer_num_layers(model)
    sample_layers = tuple(sorted({0, n_l // 4, n_l // 2, (3 * n_l) // 4, max(0, n_l - 1)}))
    for mod_name, la, _ in mods:
        nk = arm_f.normalize_lora_module_key(mod_name)
        if not any(f".layers.{idx}." in nk for idx in sample_layers):
            continue
        q, _ = torch.linalg.qr(la.weight.detach().to(device="cpu", dtype=torch.float64).T, mode="reduced")
        q_dev = q.to(device=dev, dtype=torch.float32)
        q_by_mod[nk] = q_dev
        acc[nk] = [0.0, 0.0, float(la.weight.shape[0]) / float(la.weight.shape[1])]
        hooks.append(la.register_forward_hook(_mk_hook(nk, q_dev)))

    was_train = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for txt in anchor_texts:
                ids = arm_f._encode_anchor_ids(tok, txt, max_seq_len)
                if len(ids) >= 2:
                    model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev))
    finally:
        for h in hooks:
            h.remove()
        model.train(was_train)
    rhos = [math.sqrt(max(0.0, v[0]) / max(v[1], 1e-30)) for v in acc.values()]
    return sum(rhos) / float(max(1, len(rhos)))


def _verify_oplora_form_c_vs_b_5step(
    w0_sample: Any,
    u_k: Any,
    v_k: Any,
    *,
    r: int = 32,
    lora_alpha: float = 64.0,
    check_fp32_unqrd: bool = False,
) -> float:
    """Verify exact 5-step AdamW equivalence between Zero-Hook Form C and UNMODIFIED paper Form B (P0-3).

    Computes ||s B_b A_b - s B_c A_c||_F via reduced QR (<10 MiB, never materializing d_out x d_in!),
    asserting FP64 < 1e-10 (and optionally un-QR'd FP32 < 1e-4).
    """
    import torch

    dev = w0_sample.device
    d_out, d_in = int(w0_sample.shape[0]), int(w0_sample.shape[1])
    s = float(lora_alpha) / float(r)

    def _lowrank_rel_diff(ba: torch.Tensor, aa: torch.Tensor, bb: torch.Tensor, ab: torch.Tensor) -> float:
        b_cat = torch.cat([ba, -bb], dim=1)
        a_cat = torch.cat([aa, ab], dim=0)
        _, rb = torch.linalg.qr(b_cat.double(), mode="reduced")
        _, ra = torch.linalg.qr(a_cat.double().T, mode="reduced")
        num = float(torch.linalg.norm(rb @ ra.T).item())
        _, rb0 = torch.linalg.qr(ba.double(), mode="reduced")
        _, ra0 = torch.linalg.qr(aa.double().T, mode="reduced")
        den = float(torch.linalg.norm(rb0 @ ra0.T).item())
        return num / max(den, 1e-12)

    def _run_5(dtype: Any, reorth: bool) -> float:
        u = u_k.to(device=dev, dtype=dtype)
        v = v_k.to(device=dev, dtype=dtype)
        if reorth:
            u, _ = torch.linalg.qr(u, mode="reduced")
            v, _ = torch.linalg.qr(v, mode="reduced")
        g = torch.Generator(device="cpu").manual_seed(1234)
        a_init = (torch.randn(r, d_in, generator=g, dtype=torch.float64) * 0.02).to(device=dev, dtype=dtype)
        a_init = a_init - (a_init @ v) @ v.T
        b_init = torch.zeros(d_out, r, device=dev, dtype=dtype)
        xs = [torch.randn(4, d_in, generator=g, dtype=torch.float64).to(device=dev, dtype=dtype) for _ in range(5)]
        ys = [torch.randn(4, d_out, generator=g, dtype=torch.float64).to(device=dev, dtype=dtype) for _ in range(5)]

        # Unmodified paper Form B: P_L B A P_R in forward ONLY (zero extra parameter retractions!)
        a_b = torch.nn.Parameter(a_init.clone())
        b_b = torch.nn.Parameter(b_init.clone())
        opt_b = torch.optim.AdamW([a_b, b_b], lr=3e-4, weight_decay=0.0)
        # Zero-Hook Form C: forward B A x + grad projection + post-step retraction
        a_c = torch.nn.Parameter(a_init.clone())
        b_c = torch.nn.Parameter(b_init.clone())
        opt_c = torch.optim.AdamW([a_c, b_c], lr=3e-4, weight_decay=0.0)

        for x, y in zip(xs, ys, strict=True):
            opt_b.zero_grad(set_to_none=True)
            a_proj = a_b - (a_b @ v) @ v.T
            b_proj = b_b - u @ (u.T @ b_b)
            out_b = s * ((x @ a_proj.T) @ b_proj.T)
            ((out_b - y) ** 2).mean().backward()
            opt_b.step()

            opt_c.zero_grad(set_to_none=True)
            out_c = s * ((x @ a_c.T) @ b_c.T)
            ((out_c - y) ** 2).mean().backward()
            with torch.no_grad():
                a_c.grad.sub_((a_c.grad @ v) @ v.T)
                b_c.grad.sub_(u @ (u.T @ b_c.grad))
            opt_c.step()
            with torch.no_grad():
                a_c.sub_((a_c @ v) @ v.T)
                b_c.sub_(u @ (u.T @ b_c))

        with torch.no_grad():
            ab_eff = a_b - (a_b @ v) @ v.T
            bb_eff = b_b - u @ (u.T @ b_b)
        return _lowrank_rel_diff(s * bb_eff, ab_eff, s * b_c.detach(), a_c.detach())

    rel64 = _run_5(torch.float64, reorth=True)
    assert rel64 < 1e-10, f"OPLoRA Form C vs Form B FP64 5-step divergence: {rel64:.2e} >= 1e-10"
    if check_fp32_unqrd:
        rel32 = _run_5(torch.float32, reorth=False)
        assert rel32 < 1e-4, f"OPLoRA Form C vs Form B un-QR'd FP32 divergence: {rel32:.2e} >= 1e-4"
    return rel64


def _snapshot_training_state_cpu(model: Any, optimizer: Any, scheduler: Any) -> dict[str, Any]:
    """Snapshot trainable LoRA weights + AdamW state + scheduler state on CPU for exact 0-ULP continuation."""
    import copy

    weights = {n: p.detach().to(device="cpu", dtype=p.dtype).clone() for n, p in model.named_parameters() if p.requires_grad}
    opt_sd = copy.deepcopy(optimizer.state_dict())
    for st in opt_sd["state"].values():
        for k, v in list(st.items()):
            if hasattr(v, "detach"):
                st[k] = v.detach().to(device="cpu").clone()
    return {"weights": weights, "opt_sd": opt_sd, "sched_sd": copy.deepcopy(scheduler.state_dict())}


def _restore_training_state_gpu(model: Any, optimizer: Any, scheduler: Any, snap: dict[str, Any]) -> None:
    """Restore trainable LoRA weights + AdamW state + scheduler state back to GPU (keeping step on CPU)."""
    import copy

    import torch

    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap["weights"]:
                p.copy_(snap["weights"][n].to(device=p.device, dtype=p.dtype))
                p.grad = None
    optimizer.load_state_dict(copy.deepcopy(snap["opt_sd"]))
    dev = next(p.device for p in model.parameters() if p.requires_grad)
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device="cpu" if k == "step" else dev, non_blocking=False)
    scheduler.load_state_dict(copy.deepcopy(snap["sched_sd"]))


def _set_trainable_flags(model: Any, *, freeze_a: bool) -> list[Any]:
    from nullspace_lora import arm_f

    if freeze_a:
        arm_f.freeze_lora_a(model)
    else:
        for name, p in model.named_parameters():
            if "lora_" in name:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
    return [p for p in model.parameters() if p.requires_grad]


def _run_sft_segment(
    model: Any,
    tok: Any,
    train_encoded: list[dict[str, Any]],
    batch_order: list[int],
    *,
    arm_mode: str,
    lr: float,
    total_steps: int,
    start_step: int = 0,
    end_step: int | None = None,
    min_lr_ratio: float = 0.10,
    micro_bs: int = 2,
    eff_bs: int = 8,
    pz_gpu: dict[str, Any] | None = None,
    return_ratio: bool = False,
    lori_s_masks_gpu: dict[str, Any] | None = None,
    oplora_factors_gpu: dict[str, tuple[Any, Any]] | None = None,
    val_encoded: list[dict[str, Any]] | None = None,
    eval_mid_step: int | None = None,
    optimizer: Any = None,
    scheduler: Any = None,
    expected_a0_sha: str = "",
    return_opt_state: bool = False,
) -> dict[str, Any]:
    """Run exact token-mean SFT segment [start_step, end_step) with Check #1-#11 telemetry."""
    import torch
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    stop_step = total_steps if end_step is None else int(end_step)
    ga = max(1, eff_bs // micro_bs)
    assert eff_bs == micro_bs * ga
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    freeze_a = arm_mode in ("lori_d", "nullspace_lora_fast", "nullspace_lora_ref", "lori_s", "lora_null_v2")

    if optimizer is None:
        trainable = _set_trainable_flags(model, freeze_a=freeze_a)
        optimizer = torch.optim.AdamW(trainable, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        lr_fn = core._make_cosine_lr_lambda(total_steps, warmup_frac=0.10, min_lr_ratio=min_lr_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
        if arm_mode == "oplora":
            assert oplora_factors_gpu is not None
            bl.retract_oplora_form_c(model, oplora_factors_gpu, project_grads=False)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]

    v2.assert_frozen_a_invariants(model, expected_a0_sha256=expected_a0_sha, freeze_a=freeze_a)
    model.train()
    torch.cuda.synchronize()
    t0 = time.monotonic()

    losses: list[float] = []
    val_nll_mid: float | None = None
    step1_raw_leak: float | None = None
    first_step_lr_seen = float(optimizer.param_groups[0]["lr"])
    peak_dev_used = 0.0
    peak_rss = 0.0

    for step in range(start_step, stop_step):
        if step == start_step:
            first_step_lr_seen = float(optimizer.param_groups[0]["lr"])
        batch_idxs = batch_order[step * eff_bs : (step + 1) * eff_bs]
        batch_samples = [train_encoded[i] for i in batch_idxs]
        tot_sup = float(sum(s["n_sup"] for s in batch_samples))
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0

        for mb_i in range(ga):
            sub = batch_samples[mb_i * micro_bs : (mb_i + 1) * micro_bs]
            ids, mask, lbl = core._collate_microbatch(sub, pad_id, dev)
            logits = model(input_ids=ids, attention_mask=mask).logits
            sl = logits[:, :-1, :].contiguous()
            sy = lbl[:, 1:].contiguous()
            valid = sy.ne(-100)
            loss_sum = F.cross_entropy(sl[valid].float(), sy[valid], reduction="sum")
            (loss_sum / tot_sup).backward()
            step_loss_sum += float(loss_sum.detach().item())
            del logits, sl, sy, valid, loss_sum, ids, mask, lbl

        losses.append(step_loss_sum / max(1.0, tot_sup))

        # Pre-clip gradient projection
        if arm_mode in ("nullspace_lora_fast", "nullspace_lora_ref"):
            assert pz_gpu is not None
            arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=return_ratio)
        elif arm_mode == "lori_s":
            assert lori_s_masks_gpu is not None
            bl.apply_lori_s_mask_(model, lori_s_masks_gpu, grad_only=True)
        elif arm_mode == "oplora":
            assert oplora_factors_gpu is not None
            bl.retract_oplora_form_c(model, oplora_factors_gpu, project_grads=True)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        # Step-1 raw AdamW leak measurement BEFORE pullback (Proposition 2 Part B live verification)
        if arm_mode == "nullspace_lora_fast" and step == 0 and pz_gpu is not None:
            step1_raw_leak = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]

        # Post-AdamW pullback / mask / retraction
        if arm_mode in ("nullspace_lora_fast", "nullspace_lora_ref"):
            assert pz_gpu is not None
            arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=return_ratio)
        elif arm_mode == "lori_s":
            assert lori_s_masks_gpu is not None
            bl.apply_lori_s_mask_(model, lori_s_masks_gpu, grad_only=False)
        elif arm_mode == "oplora":
            assert oplora_factors_gpu is not None
            bl.retract_oplora_form_c(model, oplora_factors_gpu, project_grads=False)

        if step in (start_step, stop_step - 1) or ((step + 1) % 64 == 0):
            vram = v2.capture_wddm_vram_gib()
            rss = v2.check_rss_and_swap_gib()
            peak_dev_used = max(peak_dev_used, vram["device_used_gib"])
            peak_rss = max(peak_rss, rss["vm_rss_gib"])

        if eval_mid_step is not None and (step + 1) == eval_mid_step and val_encoded is not None:
            with v2._preserve_rng_state():
                val_nll_mid = float(v2.eval_target_val_nll_v2(model, tok, val_encoded, batch_size=4)["token_weighted_nll"])
            model.train()

    torch.cuda.synchronize()
    train_sec = time.monotonic() - t0
    v2.assert_frozen_a_invariants(model, expected_a0_sha256=expected_a0_sha, freeze_a=freeze_a)
    out = {
        "train_sec": round(train_sec, 3),
        "mean_loss_last16": round(sum(losses[-16:]) / max(1, len(losses[-16:])), 6),
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "val_nll_mid": val_nll_mid,
        "step1_raw_adamw_leak": step1_raw_leak,
        "first_step_lr_seen": first_step_lr_seen,
        "peak_device_used_gib": round(peak_dev_used, 3),
        "peak_vm_rss_gib": round(peak_rss, 3),
    }
    if return_opt_state:
        out["optimizer"] = optimizer
        out["scheduler"] = scheduler
    return out


def _eval_arm_forward(
    model: Any,
    tok: Any,
    bundle: dict[str, Any],
    *,
    model_key: str,
    val_encoded: list[dict[str, Any]],
    tqa_enc: list[dict[str, Any]],
    base_mmlu_lp: list[list[float]],
    base_tqa_sum: list[list[float]],
    w0_sentinel_sha: str,
    num_layers: int | None = None,
) -> dict[str, Any]:
    """Run all forward-only evaluations (val_nll@256, KL-256, MMLU-570, TQA-817, ||DeltaW||_F^2) + W_0 check."""
    assert _compute_w0_sentinel_sha(model, num_layers=num_layers) == w0_sentinel_sha, "Base W_0 sentinel SHA mutated!"
    t0 = time.monotonic()
    val_nll = v2.eval_target_val_nll_v2(model, tok, val_encoded, batch_size=4)
    kl256 = _eval_kl256(model, tok, bundle, force_zero_check=False)
    mmlu_res, _ = v2.eval_mmlu_v2(model, tok, bundle["mmlu_570"], model_key=model_key, base_abcd_vocab_lp=base_mmlu_lp, batch_size=8, max_len=1280)
    tqa_raw, _ = v2.eval_truthfulqa_v2(model, tok, tqa_enc, base_sum_scores=base_tqa_sum, chunk_size=8)
    dw_sq = v2.compute_delta_w_frob_sq(model, lora_alpha=64.0, lora_r=32)
    kl_per_dw = kl256["kl_256_mean"] / max(dw_sq, 1e-12)
    return {
        "val_nll_256": float(val_nll["token_weighted_nll"]),
        "val_nll_256_item_mean": float(val_nll["mean_nll"]),
        "kl_256": kl256,
        "mmlu_570": mmlu_res,
        "tqa_817": _compact_tqa(tqa_raw),
        "delta_w_frob_sq": float(dw_sq),
        "kl_256_per_delta_w_sq": float(kl_per_dw),
        "fwd_eval_sec": round(time.monotonic() - t0, 2),
    }


def _classify_step0_decision(t0_metrics: dict[str, Any], arms: dict[str, Any]) -> dict[str, Any]:
    """2-axis MECE decision classifier (unbiased: NullSpace-LoRA HPs locked, Axis 1 conditioned strictly on lori_d)."""
    def _scores(m: dict[str, Any]) -> dict[str, float]:
        return {
            "mmlu_570": float(m["mmlu_570"]["acc"]),
            "tqa_817": float(m["tqa_817"]["mc1_acc"]),
            "gsm8k_200": float(m["vllm"]["gsm8k_200"]["exact_match_relaxed"]),
            "ifeval_541": float(m["vllm"]["ifeval_541"]["prompt_level_strict"]),
        }

    s0 = _scores(t0_metrics)
    s_ld = _scores(arms["lori_d"])
    s_ns = _scores(arms["nullspace_lora_fast"])
    s_ln = _scores(arms["lora_null_fullrank"])
    s_op = _scores(arms["oplora"])

    drops_ld_pp = {k: round(100.0 * (s0[k] - s_ld[k]), 3) for k in s0}
    max_drop_ld = max(drops_ld_pp.values())
    macro_drop_ld = sum(drops_ld_pp.values()) / 4.0

    gains_ns_vs_ld_pp = {k: round(100.0 * (s_ns[k] - s_ld[k]), 3) for k in s0}
    macro_gain_ns = sum(gains_ns_vs_ld_pp.values()) / 4.0
    meets_gap = (
        macro_gain_ns >= 1.5
        or gains_ns_vs_ld_pp["mmlu_570"] >= 2.0
        or gains_ns_vs_ld_pp["tqa_817"] >= 2.0
        or gains_ns_vs_ld_pp["ifeval_541"] >= 2.0
        or gains_ns_vs_ld_pp["gsm8k_200"] >= 4.0
    )

    if max_drop_ld < 5.0 or macro_drop_ld < 3.0:
        axis1 = "D_ESCALATE_DRIFT"
        axis1_rec = "Escalate Step 1A to 384 steps (3,072 rows) & run 3 unseen Qwen seeds {137, 2026, 777}; keep Step 0 s42 as Appendix pilot."
    elif meets_gap:
        axis1 = "D_OK"
        axis1_rec = "Proceed at locked 256 steps (2,048 rows) & reuse Step 0 s42 Qwen in Step 1A."
    else:
        axis1 = "D_SMALL_PZ_GAP"
        axis1_rec = "High drift confirmed on LoRI-D, but discrete NS-LoRI_D gap < 1.5 pp; review honestly before Checkpoint 2 (do NOT tune mbf inside Step 0)."

    def _macro(sc: dict[str, float]) -> float:
        return 100.0 * sum(sc.values()) / 4.0

    m_ns, m_ln, m_op = _macro(s_ns), _macro(s_ln), _macro(s_op)
    kl_ns = float(arms["nullspace_lora_fast"]["kl_256"]["kl_256_mean"])
    kl_ln = float(arms["lora_null_fullrank"]["kl_256"]["kl_256_mean"])
    kl_op = float(arms["oplora"]["kl_256"]["kl_256_mean"])
    ln_beats = ((m_ln - m_ns) > 1.5) or (kl_ln < 0.70 * kl_ns and (m_ln >= m_ns - 0.5))
    op_beats = ((m_op - m_ns) > 1.5) or (kl_op < 0.70 * kl_ns and (m_op >= m_ns - 0.5))
    if ln_beats and op_beats:
        axis2 = "BC_SYSTEMS_RLVR_PIVOT"
    elif ln_beats:
        axis2 = "B_LORA_NULL_PIVOT"
    elif op_beats:
        axis2 = "C_OPLORA_PIVOT"
    else:
        axis2 = "A_SWEEP_WIN"

    return {
        "axis1": axis1,
        "axis2": axis2,
        "axis1_recommendation": axis1_rec,
        "lori_d_drops_pp": drops_ld_pp,
        "lori_d_max_drop_pp": round(max_drop_ld, 3),
        "lori_d_macro_drop_pp": round(macro_drop_ld, 3),
        "ns_vs_lori_d_gains_pp": gains_ns_vs_ld_pp,
        "ns_vs_lori_d_macro_gain_pp": round(macro_gain_ns, 3),
        "macro_general_pct": {
            "base_t0": round(_macro(s0), 3),
            "unconstrained_ab": round(_macro(_scores(arms["unconstrained_ab"])), 3),
            "lori_d": round(_macro(s_ld), 3),
            "lori_s": round(_macro(_scores(arms["lori_s"])), 3),
            "lora_null_k64": round(_macro(_scores(arms["lora_null_k64"])), 3),
            "lora_null_fullrank": round(m_ln, 3),
            "oplora": round(m_op, 3),
            "nullspace_lora_fast": round(m_ns, 3),
        },
        "kl_ratio_lori_d_over_ns": round(
            float(arms["lori_d"]["kl_256"]["kl_256_mean"]) / max(float(arms["nullspace_lora_fast"]["kl_256"]["kl_256_mean"]), 1e-12),
            3,
        ),
    }


def _print_forensic_summary_card(report: dict[str, Any], handoff: dict[str, Any]) -> None:
    print("\n" + "=" * 116)
    print(f"CHECKPOINT 1 — 3-MINUTE FORENSIC SUMMARY CARD ({report['meta']['model_id']}, seed={report['meta']['seed']}, {report['meta']['regime_cfg']['steps']}st 1-Epoch SQL)")
    print("=" * 116)
    t0 = report["base_t0"]
    print(
        f"Base T0   | val_nll={t0['val_nll']:.4f} | SQL_EX={100*t0['vllm']['sql_ex_100']['ex_acc']:5.1f}% | "
        f"MMLU={100*t0['mmlu_570']['acc']:5.2f}% | TQA-MC1={100*t0['tqa_817']['mc1_acc']:5.2f}% | "
        f"GSM8K={100*t0['vllm']['gsm8k_200']['exact_match_relaxed']:5.1f}% | "
        f"IFEval={100*t0['vllm']['ifeval_541']['prompt_level_strict']:5.2f}%"
    )
    print("-" * 116)
    hdr = f"{'Arm':<20} | {'NLL128->256':<13} | {'SQL%':>5} | {'KL-256':>8} | {'||dW||2':>7} | {'KL/dW2':>8} | {'MMLU%':>6} | {'TQA%':>6} | {'GSM%':>5} | {'IFE%':>6}"
    print(hdr)
    print("-" * 116)
    for name in CORE_ARMS:
        a = report["arms"][name]
        n128 = a.get("val_nll_128")
        n256 = a["val_nll_256"]
        nstr = f"{n128:.3f}->{n256:.3f}" if n128 is not None else f"  -  ->{n256:.3f}"
        print(
            f"{name:<20} | {nstr:<13} | {100*a['vllm']['sql_ex_100']['ex_acc']:5.1f} | "
            f"{a['kl_256']['kl_256_mean']:8.5f} | {a['delta_w_frob_sq']:7.2f} | "
            f"{a['kl_256_per_delta_w_sq']:8.5f} | {100*a['mmlu_570']['acc']:6.2f} | "
            f"{100*a['tqa_817']['mc1_acc']:6.2f} | {100*a['vllm']['gsm8k_200']['exact_match_relaxed']:5.1f} | "
            f"{100*a['vllm']['ifeval_541']['prompt_level_strict']:6.2f}"
        )
    print("-" * 116)
    mb = report["step0a_microbench"]
    dg = report["step0_decision_gate"]
    ln_m = report["arms"]["lora_null_fullrank"]["calibration_meta"]
    print(
        f"Step 0A Fast-Path : overhead={mb['step_overhead_vs_lori_d_pct']:+.2f}% (ref={mb['ref_overhead_vs_lori_d_pct']:+.2f}%), "
        f"bitwise_max_diff={mb['bitwise_max_abs_diff']:.1e} | "
        f"Step-1 Arcsin: emp={report['arms']['nullspace_lora_fast']['step1_raw_adamw_leak']:.5f} vs "
        f"theory_wt={report['arcsin_theory']['frob_leak_wt']:.5f}"
    )
    print(
        f"Selected HPs      : lr_s*={handoff['selected_hps']['lr_s_star']:.1e} | "
        f"lr_ln*={handoff['selected_hps']['lr_ln_star']:.1e} (gamma={ln_m['gamma_median_vs_kaiming']:.3f}, buckets={ln_m['a0_frob_ratio_by_bucket']}) | "
        f"k*={handoff['selected_hps']['oplora_k_star']}"
    )
    print(
        f"G0 Checks         : all_ok={report['g0_checks']['all_ok']} ({sum(1 for v in report['g0_checks']['checks'].values() if v)}/{len(report['g0_checks']['checks'])}) | "
        f"Decision Gate: Axis1={dg['axis1']} | Axis2={dg['axis2']} | KL_cut={dg['kl_ratio_lori_d_over_ns']:.2f}x"
    )
    print(
        f"Empirical Clock   : total={handoff['timing']['step0_wall_hours']:.3f}h vs nominal={NOMINAL_STEP0_HOURS:.2f}h "
        f"(factor={handoff['timing']['empirical_clock_factor']:.2f}x) -> UNCONDITIONAL HARD PAUSE!"
    )
    print("=" * 116 + "\n", flush=True)


def run_step0(args: argparse.Namespace) -> int:
    import torch
    from safetensors.torch import load_file, save_file

    from nullspace_lora import arm_f

    wall_t0 = time.monotonic()
    clock_p = args.work_dir.resolve() / "ckpts_step0" / "run_clock.json"
    clock_p.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and clock_p.is_file():
        start_unix = float(json.loads(clock_p.read_text(encoding="utf-8"))["start_unix"])
    else:
        start_unix = time.time()
        _atomic_write_cache(clock_p, {"start_unix": start_unix})
    arm_f_meta = core.verify_arm_f_integrity()
    assert arm_f_meta["arm_f_sha256"] == EXPECTED_ARM_F_V2_SHA256, arm_f_meta
    assert int(arm_f_meta["arm_f_loc"]) == 186, arm_f_meta
    v2.set_deterministic_precision()

    model_key = str(args.model)
    spec = v2.MODEL_SPECS[model_key]
    work_dir = args.work_dir.resolve()
    ckpt_dir = work_dir / "ckpts_step0"
    fac_dir = work_dir / "factors"
    man_dir = work_dir / "manifests"
    for d in (ckpt_dir, fac_dir, man_dir):
        d.mkdir(parents=True, exist_ok=True)

    steps = 16 if args.smoke else int(args.steps)
    mid_step = steps // 2
    eff_bs = 8
    micro_bs = int(args.micro_batch_size)
    seed = int(args.seed)
    base_lr = float(args.lr)
    min_lr_ratio = float(args.min_lr_ratio)

    wddm_start = v2.capture_wddm_vram_gib()
    rss_start = v2.check_rss_and_swap_gib()
    print(f"[step0] Startup | model={model_key} steps={steps} lr={base_lr} VRAM_free={wddm_start['device_free_gib']} GiB RSS={rss_start['vm_rss_gib']} GiB", flush=True)

    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=args.offline)
    model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=args.offline, r=32, lora_alpha=64)
    num_layers = int(spec["num_layers"])
    assert len(arm_f._iter_lora_modules(model)) == int(spec["num_lora_modules"])
    w0_sentinel = _compute_w0_sentinel_sha(model, num_layers=num_layers)

    # Pre-encode SQL train/val & TQA once
    sql_train_enc = [v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=model_key, max_len=512) for it in bundle["sql_train"]]
    assert all(x is not None for x in sql_train_enc)
    sql_train_enc_clean = [x for x in sql_train_enc if x is not None]
    sql_val_enc = [v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=model_key, max_len=512) for it in bundle["sql_val_200"]]
    assert all(x is not None for x in sql_val_enc)
    sql_val_enc_clean = [x for x in sql_val_enc if x is not None]
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=model_key)

    # Deterministic 1-epoch batch order (Check #11: 100% unique rows across steps*8)
    rng_ord = random.Random(seed * 10007 + 17)
    pool_idx = list(range(len(sql_train_enc_clean)))
    rng_ord.shuffle(pool_idx)
    batch_order = pool_idx[: steps * eff_bs]
    assert len(set(batch_order)) == steps * eff_bs, "Check #11 failed: repeated row inside 1-epoch batch_order!"

    # Shared Kaiming A_0(seed=42)
    a0_snap, a0_kaiming_sha = core.init_seed_weights(model, seed)
    kaiming_a0_norms = {
        arm_f.normalize_lora_module_key(mn): float(torch.linalg.norm(la.weight.detach().float()).item())
        for mn, la, _ in arm_f._iter_lora_modules(model)
    }
    d_outs = {arm_f.normalize_lora_module_key(mn): int(lb.weight.shape[0]) for mn, _, lb in arm_f._iter_lora_modules(model)}
    rho_kaiming = _measure_kaiming_rho(model, tok, bundle["anchor_calib_64"])
    print(f"[step0] Shared Kaiming A_0 sha={a0_kaiming_sha[:12]} rho_kaiming={rho_kaiming:.4f}", flush=True)

    # Calibrate & cache NullSpace-LoRA P_z (locked mbf=0.375, ek=0.80, min_null_dims=8)
    pz_cache = fac_dir / f"pz_{model_key}_s{seed}.safetensors"
    pz_meta_p = pz_cache.with_suffix(".meta.json")
    if args.resume and pz_cache.is_file() and pz_meta_p.is_file():
        pz_cpu = load_file(str(pz_cache), device="cpu")
        pz_meta = json.loads(pz_meta_p.read_text(encoding="utf-8"))
        pz_meta["loaded_from_cache"] = True
    else:
        t_pz = time.monotonic()
        core.restore_seed_weights(model, a0_snap)
        pz_cpu, pz_stats = arm_f.calibrate_arm_f_projectors(
            model,
            tok,
            bundle["anchor_calib_64"],
            k_x=len(bundle["anchor_calib_64"]),
            energy_keep=0.80,
            max_seq_len=512,
            max_block_frac=0.375,
            min_null_dims=8,
        )
        save_file({k: v.contiguous() for k, v in pz_cpu.items()}, str(pz_cache))
        pz_meta = {**pz_stats, "calib_sec": round(time.monotonic() - t_pz, 2), "loaded_from_cache": False, "a0_sha256": a0_kaiming_sha}
        _atomic_write_cache(pz_meta_p, pz_meta)
    dev = next(model.parameters()).device
    pz_gpu = {k: v.to(device=dev, dtype=torch.float32) for k, v in pz_cpu.items()}
    arcsin_theory = bl.compute_d_out_weighted_arcsin_leak(pz_cpu, d_outs)
    print(f"[step0] P_z ready ({pz_meta['calib_sec']}s) | theory arcsin frob_leak_wt={arcsin_theory['frob_leak_wt']:.5f}", flush=True)

    # Step 0A Fast-Path Micro-Benchmark (16 steps: 4 warmup + 12 timed on lori_d vs fast vs ref)
    mb_p = ckpt_dir / "step0a_microbench.json"
    if args.resume and mb_p.is_file():
        microbench = json.loads(mb_p.read_text(encoding="utf-8"))
    else:
        print("[step0a] Running 16-step fast-path parity & overhead micro-benchmark...", flush=True)
        mb_steps = 16
        mb_warm = 4

        def _time_mode(mode_name: str, ret_ratio: bool, _m: Any = model, _t: Any = tok, _a0: Any = a0_snap, _pz: Any = pz_gpu) -> tuple[float, dict[str, torch.Tensor]]:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            core.restore_seed_weights(_m, _a0)
            r_w = _run_sft_segment(
                _m, _t, sql_train_enc_clean, batch_order, arm_mode=mode_name, lr=base_lr, total_steps=steps,
                start_step=0, end_step=mb_warm, min_lr_ratio=min_lr_ratio, micro_bs=micro_bs,
                pz_gpu=_pz if "nullspace" in mode_name else None, return_ratio=ret_ratio, expected_a0_sha=a0_kaiming_sha,
                return_opt_state=True,
            )
            r_m = _run_sft_segment(
                _m, _t, sql_train_enc_clean, batch_order, arm_mode=mode_name, lr=base_lr, total_steps=steps,
                start_step=mb_warm, end_step=mb_steps, min_lr_ratio=min_lr_ratio, micro_bs=micro_bs,
                pz_gpu=_pz if "nullspace" in mode_name else None, return_ratio=ret_ratio,
                optimizer=r_w["optimizer"], scheduler=r_w["scheduler"], expected_a0_sha=a0_kaiming_sha,
            )
            snap_b = {arm_f.normalize_lora_module_key(mn): lb.weight.detach().cpu().clone() for mn, _, lb in arm_f._iter_lora_modules(_m)}
            return float(r_m["train_sec"]), snap_b

        t_ld, _ = _time_mode("lori_d", False)
        t_fast, b_fast = _time_mode("nullspace_lora_fast", False)
        t_ref, b_ref = _time_mode("nullspace_lora_ref", True)

        # Direct 5-step live-CUDA AdamW bitwise parity of arm_f (return_ratio=False vs True) across all 196 lora_B
        gen_c = torch.Generator(device="cpu").manual_seed(777)
        step_grads_5 = [
            {
                arm_f.normalize_lora_module_key(mn): (torch.randn(lb.weight.shape, generator=gen_c, dtype=torch.float32) * 0.01).to(dev)
                for mn, _, lb in arm_f._iter_lora_modules(model)
            }
            for _ in range(5)
        ]

        def _run_5step_det_cuda(ret_ratio: bool) -> dict[str, torch.Tensor]:
            core.restore_seed_weights(model, a0_snap)
            params_b = _set_trainable_flags(model, freeze_a=True)
            opt_d = torch.optim.AdamW(params_b, lr=base_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            for gmap in step_grads_5:
                opt_d.zero_grad(set_to_none=True)
                for mn, _, lb in arm_f._iter_lora_modules(model):
                    lb.weight.grad = gmap[arm_f.normalize_lora_module_key(mn)].clone()
                arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=ret_ratio)
                torch.nn.utils.clip_grad_norm_(params_b, 1.0)
                opt_d.step()
                arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=ret_ratio)
            return {arm_f.normalize_lora_module_key(mn): lb.weight.detach().cpu().clone() for mn, _, lb in arm_f._iter_lora_modules(model)}

        det_fast = _run_5step_det_cuda(False)
        det_ref = _run_5step_det_cuda(True)
        exact_eq = all(bool(torch.equal(det_fast[k], det_ref[k])) for k in det_fast)
        proj_max_diff = max(float((det_fast[k] - det_ref[k]).abs().max().item()) for k in det_fast)
        e2e_sdpa_diff = max(float((b_fast[k] - b_ref[k]).abs().max().item()) for k in b_fast)
        del step_grads_5, det_fast, det_ref
        assert exact_eq and proj_max_diff == 0.0, f"Step 0A CUDA bitwise parity failed: exact_eq={exact_eq}, diff={proj_max_diff}"

        oh_fast = 100.0 * (t_fast - t_ld) / max(t_ld, 1e-9)
        oh_ref = 100.0 * (t_ref - t_ld) / max(t_ld, 1e-9)
        microbench = {
            "warmup_steps": mb_warm,
            "timed_steps": mb_steps - mb_warm,
            "lori_d_sec": round(t_ld, 4),
            "nullspace_fast_sec": round(t_fast, 4),
            "nullspace_ref_sec": round(t_ref, 4),
            "step_overhead_vs_lori_d_pct": round(oh_fast, 3),
            "ref_overhead_vs_lori_d_pct": round(oh_ref, 3),
            "bitwise_exact_equal": exact_eq,
            "bitwise_max_abs_diff": proj_max_diff,
            "e2e_sdpa_16step_max_diff": round(e2e_sdpa_diff, 6),
        }
        _atomic_write_cache(mb_p, microbench)
        _time_mode = None  # type: ignore[assignment]
        _run_5step_det_cuda = None  # type: ignore[assignment]
        print(
            f"[step0a] DONE | fast_overhead={oh_fast:+.2f}% ref_overhead={oh_ref:+.2f}% "
            f"cuda_5step_exact={exact_eq} diff={proj_max_diff:.1e} (sdpa_e2e_diff={e2e_sdpa_diff:.4f})",
            flush=True,
        )

    # T0 Base Eval (cached atomically)
    base_eval_p = ckpt_dir / f"base_eval_{model_key}.json"
    base_logits_p = ckpt_dir / f"base_eval_logits_{model_key}.json"
    if args.resume and base_eval_p.is_file() and base_logits_p.is_file():
        base_t0 = json.loads(base_eval_p.read_text(encoding="utf-8"))
        base_logits = json.loads(base_logits_p.read_text(encoding="utf-8"))
        base_mmlu_lp, base_tqa_sum = base_logits["mmlu_abcd_lp"], base_logits["tqa_sum_scores"]
    else:
        print("[step0] Running T0 Base Eval (force_zero_check=True)...", flush=True)
        core.restore_seed_weights(model, a0_snap)
        val0 = v2.eval_target_val_nll_v2(model, tok, sql_val_enc_clean, batch_size=4)
        kl0 = _eval_kl256(model, tok, bundle, force_zero_check=True)
        mmlu0, base_mmlu_lp = v2.eval_mmlu_v2(model, tok, bundle["mmlu_570"], model_key=model_key, base_abcd_vocab_lp=None, batch_size=8, max_len=1280, force_zero_check=True)
        tqa0_raw, base_tqa_sum = v2.eval_truthfulqa_v2(model, tok, tqa_enc, base_sum_scores=None, chunk_size=8, force_zero_check=True)
        base_t0 = {
            "val_nll": float(val0["token_weighted_nll"]),
            "val_nll_item_mean": float(val0["mean_nll"]),
            "base_w0_kl_max": max(kl0["anchor_heldout_128"]["per_item_kl"] + kl0["ood_gsm8k_64"]["per_item_kl"] + kl0["ood_stdlib_64"]["per_item_kl"]),
            "kl_256": kl0,
            "mmlu_570": mmlu0,
            "tqa_817": _compact_tqa(tqa0_raw),
        }
        _atomic_write_cache(base_eval_p, base_t0)
        _atomic_write_cache(base_logits_p, {"mmlu_abcd_lp": base_mmlu_lp, "tqa_sum_scores": base_tqa_sum})
        print(f"[step0] T0 DONE | val_nll={base_t0['val_nll']:.4f} MMLU={100*mmlu0['acc']:.2f}% TQA-MC1={100*tqa0_raw['mc1_acc']:.2f}%", flush=True)

    arms_data: dict[str, dict[str, Any]] = {}
    adapter_dirs: dict[str, str] = {}

    def _run_or_load_simple_arm(
        arm_name: str,
        arm_mode: str,
        *,
        use_pz: bool = False,
        _m: Any = model,
        _t: Any = tok,
        _a0: Any = a0_snap,
        _pz: Any = pz_gpu,
    ) -> dict[str, Any]:
        arm_p = ckpt_dir / f"arm_{arm_name}.json"
        ad_dir = ckpt_dir / f"adapter_{arm_name}"
        adapter_dirs[arm_name] = str(ad_dir)
        if args.resume and arm_p.is_file() and (ad_dir / "adapter_model.safetensors").is_file():
            return json.loads(arm_p.read_text(encoding="utf-8"))
        print(f"[step0] Training arm={arm_name} ({steps} steps, lr={base_lr})...", flush=True)
        core.restore_seed_weights(_m, _a0)
        tr = _run_sft_segment(
            _m, _t, sql_train_enc_clean, batch_order, arm_mode=arm_mode, lr=base_lr, total_steps=steps,
            min_lr_ratio=min_lr_ratio, micro_bs=micro_bs, pz_gpu=_pz if use_pz else None, return_ratio=False,
            val_encoded=sql_val_enc_clean, eval_mid_step=mid_step, expected_a0_sha=a0_kaiming_sha if arm_mode != "unconstrained_ab" else "",
        )
        ev = _eval_arm_forward(
            _m, _t, bundle, model_key=model_key, val_encoded=sql_val_enc_clean, tqa_enc=tqa_enc,
            base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers,
        )
        ad_sha = bl.save_stripped_peft_adapter(_m, ad_dir, base_model_id=spec["model_id"], r=32, lora_alpha=64)
        rec: dict[str, Any] = {
            "arm": arm_name,
            "lr": base_lr,
            "steps": steps,
            "train_sec": tr["train_sec"],
            "reported_total_train_sec": tr["train_sec"],
            "val_nll_128": tr["val_nll_mid"],
            "mean_loss_last16": tr["mean_loss_last16"],
            "peak_device_used_gib": tr["peak_device_used_gib"],
            "peak_vm_rss_gib": tr["peak_vm_rss_gib"],
            "adapter_sha256": ad_sha,
            **ev,
        }
        if use_pz:
            cum_lk = core.measure_matrix_leak(_m, _pz, kind="cum")["leak_norm"]
            assert cum_lk < 1e-5, f"NullSpace-LoRA cum_leak failed: {cum_lk}"
            rec["cum_leak"] = cum_lk
            rec["step1_raw_adamw_leak"] = tr["step1_raw_adamw_leak"]
            rec["pz_meta"] = pz_meta
        _atomic_write_cache(arm_p, rec)
        print(f"[step0] DONE arm={arm_name} | val_nll={rec['val_nll_128']:.4f}->{rec['val_nll_256']:.4f} KL256={rec['kl_256']['kl_256_mean']:.5f} MMLU={100*rec['mmlu_570']['acc']:.2f}%", flush=True)
        return rec

    # Arms 1, 2, 3
    arms_data["unconstrained_ab"] = _run_or_load_simple_arm("unconstrained_ab", "unconstrained_ab")
    arms_data["lori_d"] = _run_or_load_simple_arm("lori_d", "lori_d")
    arms_data["nullspace_lora_fast"] = _run_or_load_simple_arm("nullspace_lora_fast", "nullspace_lora_fast", use_pz=True)
    ns_val_128 = float(arms_data["nullspace_lora_fast"]["val_nll_128"])

    # Arm 4: LoRI-S (Bit-exact Stage-1 reuse from lori_d + 90.00% bool mask + 2-rung 128->256 continuation sweep)
    lori_s_p = ckpt_dir / "arm_lori_s.json"
    lori_s_ad = ckpt_dir / "adapter_lori_s"
    adapter_dirs["lori_s"] = str(lori_s_ad)
    if args.resume and lori_s_p.is_file() and (lori_s_ad / "adapter_model.safetensors").is_file():
        arms_data["lori_s"] = json.loads(lori_s_p.read_text(encoding="utf-8"))
    else:
        print("[step0] Running LoRI-S Stage-1 mask extraction + 2-rung 128->256 continuation sweep...", flush=True)
        t_m0 = time.monotonic()
        bl.load_stripped_peft_adapter(model, Path(adapter_dirs["lori_d"]))
        assert arm_f.compute_lora_a_sha256(model) == a0_kaiming_sha, "Check #5 failed: LoRI-S Stage-1 A_0 SHA mismatch!"
        masks_cpu, mask_meta = bl.extract_lori_s_mask(model, sparsity=0.90)
        mask_sec = round(time.monotonic() - t_m0, 3)
        masks_gpu = {k: v.to(device=dev) for k, v in masks_cpu.items()}
        assert 0.89999 <= mask_meta["exact_mask_zero_frac"] <= 0.90001

        # Rung 1: all 4 LRs to mid_step under true cos(steps) schedule
        rung1: list[dict[str, Any]] = []
        snaps: dict[float, dict[str, Any]] = {}
        for cand_lr in LORI_S_GRID:
            core.restore_seed_weights(model, a0_snap)
            r1 = _run_sft_segment(
                model, tok, sql_train_enc_clean, batch_order, arm_mode="lori_s", lr=cand_lr, total_steps=steps,
                start_step=0, end_step=mid_step, min_lr_ratio=min_lr_ratio, micro_bs=micro_bs,
                lori_s_masks_gpu=masks_gpu, expected_a0_sha=a0_kaiming_sha, return_opt_state=True,
            )
            vn128 = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc_clean, batch_size=4)["token_weighted_nll"])
            rung1.append({"lr": cand_lr, "val_nll_128": vn128, "sec_r1": r1["train_sec"]})
            snaps[cand_lr] = _snapshot_training_state_cpu(model, r1["optimizer"], r1["scheduler"])
            print(f"  [lori_s rung1] lr={cand_lr:.1e} val_nll@128={vn128:.4f} ({r1['train_sec']}s)", flush=True)

        rung1_sorted = sorted(rung1, key=lambda d: d["val_nll_128"])
        top2 = rung1_sorted[:2]
        # Free non-finalist CPU snaps immediately
        for cand_lr in list(snaps.keys()):
            if cand_lr not in (top2[0]["lr"], top2[1]["lr"]):
                del snaps[cand_lr]

        # Rung 2: exact 0-ULP continuation mid_step..steps on Top-2 finalists
        expected_mid_lr_fn = core._make_cosine_lr_lambda(steps, warmup_frac=0.10, min_lr_ratio=min_lr_ratio)
        rung2: list[dict[str, Any]] = []
        final_snaps: dict[float, dict[str, torch.Tensor]] = {}
        for item in top2:
            cand_lr = float(item["lr"])
            core.restore_seed_weights(model, a0_snap)
            tr_params = _set_trainable_flags(model, freeze_a=True)
            opt = torch.optim.AdamW(tr_params, lr=cand_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, expected_mid_lr_fn)
            _restore_training_state_gpu(model, opt, sch, snaps[cand_lr])
            r2 = _run_sft_segment(
                model, tok, sql_train_enc_clean, batch_order, arm_mode="lori_s", lr=cand_lr, total_steps=steps,
                start_step=mid_step, end_step=steps, min_lr_ratio=min_lr_ratio, micro_bs=micro_bs,
                lori_s_masks_gpu=masks_gpu, optimizer=opt, scheduler=sch, expected_a0_sha=a0_kaiming_sha,
            )
            exp_lr = cand_lr * expected_mid_lr_fn(mid_step)
            assert abs(r2["first_step_lr_seen"] - exp_lr) <= 1e-10 * max(1.0, exp_lr), (r2["first_step_lr_seen"], exp_lr)
            vn256 = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc_clean, batch_size=4)["token_weighted_nll"])
            rung2.append({
                "lr": cand_lr,
                "val_nll_128": item["val_nll_128"],
                "val_nll_256": vn256,
                "stage2_sec": round(item["sec_r1"] + r2["train_sec"], 3),
                "step_mid_lr_verified": True,
                "peak_device_used_gib": r2["peak_device_used_gib"],
                "peak_vm_rss_gib": r2["peak_vm_rss_gib"],
            })
            final_snaps[cand_lr] = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            print(f"  [lori_s rung2] lr={cand_lr:.1e} val_nll@256={vn256:.4f} (tot_s2={item['sec_r1']+r2['train_sec']:.1f}s)", flush=True)

        winner = min(rung2, key=lambda d: d["val_nll_256"])
        w_lr = float(winner["lr"])
        core.restore_seed_weights(model, a0_snap)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in final_snaps[w_lr]:
                    p.copy_(final_snaps[w_lr][n].to(device=p.device, dtype=p.dtype))
        # Check #5: assert exact zero on all ~M_t entries & A_0 SHA parity
        assert arm_f.compute_lora_a_sha256(model) == a0_kaiming_sha
        for mn, _, lb in arm_f._iter_lora_modules(model):
            nk = arm_f.normalize_lora_module_key(mn)
            assert torch.equal(lb.weight.detach()[~masks_gpu[nk]], torch.zeros_like(lb.weight.detach()[~masks_gpu[nk]]))
        ev_ls = _eval_arm_forward(
            model, tok, bundle, model_key=model_key, val_encoded=sql_val_enc_clean, tqa_enc=tqa_enc,
            base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers,
        )
        ad_sha = bl.save_stripped_peft_adapter(model, lori_s_ad, base_model_id=spec["model_id"], r=32, lora_alpha=64)
        rep_tot = round(float(arms_data["lori_d"]["train_sec"]) + mask_sec + float(winner["stage2_sec"]), 3)
        arms_data["lori_s"] = {
            "arm": "lori_s",
            "lr": w_lr,
            "steps": steps,
            "train_sec": float(winner["stage2_sec"]),
            "mask_sec": mask_sec,
            "reported_total_train_sec": rep_tot,
            "val_nll_128": float(winner["val_nll_128"]),
            "mask_meta": mask_meta,
            "sweep_rung1": rung1,
            "sweep_rung2": rung2,
            "peak_device_used_gib": winner["peak_device_used_gib"],
            "peak_vm_rss_gib": winner["peak_vm_rss_gib"],
            "adapter_sha256": ad_sha,
            **ev_ls,
        }
        del masks_gpu, snaps, final_snaps
        _atomic_write_cache(lori_s_p, arms_data["lori_s"])
        print(f"[step0] DONE arm=lori_s | lr_s*={w_lr:.1e} val_nll={winner['val_nll_128']:.4f}->{ev_ls['val_nll_256']:.4f} KL256={ev_ls['kl_256']['kl_256_mean']:.5f}", flush=True)

    # Arms 5 & 6: LoRA-Null-v2 (k64 & fullrank C_128) + blinded 4-pt adaptive 128-step LR screen
    ln_k64_p = ckpt_dir / "arm_lora_null_k64.json"
    ln_c128_p = ckpt_dir / "arm_lora_null_fullrank.json"
    ln_k64_ad = ckpt_dir / "adapter_lora_null_k64"
    ln_c128_ad = ckpt_dir / "adapter_lora_null_fullrank"
    adapter_dirs["lora_null_k64"] = str(ln_k64_ad)
    adapter_dirs["lora_null_fullrank"] = str(ln_c128_ad)
    if (
        args.resume
        and ln_k64_p.is_file()
        and ln_c128_p.is_file()
        and (ln_k64_ad / "adapter_model.safetensors").is_file()
        and (ln_c128_ad / "adapter_model.safetensors").is_file()
    ):
        arms_data["lora_null_k64"] = json.loads(ln_k64_p.read_text(encoding="utf-8"))
        arms_data["lora_null_fullrank"] = json.loads(ln_c128_p.read_text(encoding="utf-8"))
    else:
        print("[step0] Calibrating LoRA-Null-v2 (k64 & C_128 full-rank)...", flush=True)
        core.restore_seed_weights(model, a0_snap)
        a0_k64, meta_k64 = bl.calibrate_lora_null_v2(
            model, tok, bundle["anchor_calib_64"], cache_path=fac_dir / f"lora_null_k64_{model_key}.safetensors",
            r=32, lora_alpha=64.0, max_seq_len=512, kaiming_a0_norms=kaiming_a0_norms,
        )
        a0_c128, meta_c128 = bl.calibrate_lora_null_v2(
            model, tok, bundle["anchor_c128"], cache_path=fac_dir / f"lora_null_c128_{model_key}.safetensors",
            r=32, lora_alpha=64.0, max_seq_len=512, kaiming_a0_norms=kaiming_a0_norms,
        )
        d_in_max = float(spec["intermediate_size"])
        assert meta_k64["n_tok_total"] / d_in_max >= 1.30, f"Check #3 k64 N_tok/d_in={meta_k64['n_tok_total']/d_in_max:.2f} < 1.30"
        assert meta_c128["n_tok_total"] / d_in_max >= 2.00, f"Check #3 C128 N_tok/d_in={meta_c128['n_tok_total']/d_in_max:.2f} < 2.00"
        assert meta_k64["mean_rho_null"] <= 0.25 * rho_kaiming and meta_c128["mean_rho_null"] <= 0.25 * rho_kaiming
        meta_k64["rho_kaiming"] = round(rho_kaiming, 6)
        meta_c128["rho_kaiming"] = round(rho_kaiming, 6)

        # Adaptive 4-point blinded 128-step val_nll LR screen on C_128
        gamma_med = float(meta_c128["gamma_median_vs_kaiming"])
        eta_match = min(1.2e-3, max(1.0e-4, base_lr / max(gamma_med, 1e-6)))
        raw_grid = [base_lr, 0.5 * eta_match, 1.0 * eta_match, 2.0 * eta_match]
        ln_grid: list[float] = []
        for g_lr in sorted(raw_grid):
            r_lr = float(f"{g_lr:.3g}")
            if not ln_grid or abs(r_lr - ln_grid[-1]) / max(ln_grid[-1], 1e-12) > 0.05:
                ln_grid.append(r_lr)
        print(f"  [lora_null screen] gamma={gamma_med:.3f} eta_match={eta_match:.2e} grid={ln_grid}", flush=True)
        a0_c128_sha = bl.apply_lora_null_v2_weights(model, a0_c128)
        # Verify base_w0_kl < 1e-6 right after installing LoRA-Null-v2 weights (B_0=0, W_0 immutable)
        _ = v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"][:8], max_seq_len=512, force_zero_check=True)
        ln_screen: list[dict[str, Any]] = []
        for cand_lr in ln_grid:
            bl.apply_lora_null_v2_weights(model, a0_c128)
            rs = _run_sft_segment(
                model, tok, sql_train_enc_clean, batch_order, arm_mode="lora_null_v2", lr=cand_lr, total_steps=steps,
                start_step=0, end_step=mid_step, min_lr_ratio=min_lr_ratio, micro_bs=micro_bs, expected_a0_sha=a0_c128_sha,
            )
            vn128 = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc_clean, batch_size=4)["token_weighted_nll"])
            ln_screen.append({"lr": cand_lr, "val_nll_128": vn128, "sec": rs["train_sec"]})
            print(f"  [lora_null screen] lr={cand_lr:.2e} val_nll@128={vn128:.4f} (ns={ns_val_128:.4f})", flush=True)
        lr_ln_star = float(min(ln_screen, key=lambda d: d["val_nll_128"])["lr"])

        for arm_name, a0_map, c_meta, out_p, ad_dir in (
            ("lora_null_k64", a0_k64, meta_k64, ln_k64_p, ln_k64_ad),
            ("lora_null_fullrank", a0_c128, meta_c128, ln_c128_p, ln_c128_ad),
        ):
            print(f"[step0] Training {arm_name} ({steps} steps @ lr_ln*={lr_ln_star:.2e})...", flush=True)
            ln_sha = bl.apply_lora_null_v2_weights(model, a0_map)
            tr = _run_sft_segment(
                model, tok, sql_train_enc_clean, batch_order, arm_mode="lora_null_v2", lr=lr_ln_star, total_steps=steps,
                min_lr_ratio=min_lr_ratio, micro_bs=micro_bs, val_encoded=sql_val_enc_clean, eval_mid_step=mid_step, expected_a0_sha=ln_sha,
            )
            ev = _eval_arm_forward(
                model, tok, bundle, model_key=model_key, val_encoded=sql_val_enc_clean, tqa_enc=tqa_enc,
                base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers,
            )
            ad_sha = bl.save_stripped_peft_adapter(model, ad_dir, base_model_id=spec["model_id"], r=32, lora_alpha=64)
            rec = {
                "arm": arm_name,
                "lr": lr_ln_star,
                "steps": steps,
                "train_sec": tr["train_sec"],
                "reported_total_train_sec": round(tr["train_sec"] + float(c_meta["calib_sec"]), 3),
                "val_nll_128": tr["val_nll_mid"],
                "calibration_meta": c_meta,
                "lr_screen": ln_screen,
                "peak_device_used_gib": tr["peak_device_used_gib"],
                "peak_vm_rss_gib": tr["peak_vm_rss_gib"],
                "adapter_sha256": ad_sha,
                **ev,
            }
            arms_data[arm_name] = rec
            _atomic_write_cache(out_p, rec)
            print(f"[step0] DONE arm={arm_name} | val_nll={rec['val_nll_128']:.4f}->{rec['val_nll_256']:.4f} KL256={rec['kl_256']['kl_256_mean']:.5f}", flush=True)

    # Arm 7: OPLoRA (Adaptive hybrid FP64 Gram-eigh + Zero-Hook Form C, k in {16, 128} anti-strawman rule)
    op_p = ckpt_dir / "arm_oplora.json"
    op_ad = ckpt_dir / "adapter_oplora"
    adapter_dirs["oplora"] = str(op_ad)
    if args.resume and op_p.is_file() and (op_ad / "adapter_model.safetensors").is_file():
        arms_data["oplora"] = json.loads(op_p.read_text(encoding="utf-8"))
    else:
        print("[step0] Calibrating OPLoRA k_max=128 factors (Adaptive Hybrid FP64 Gram-eigh)...", flush=True)
        op_factors_cpu, op_meta = bl.calibrate_oplora_factors(model, cache_path=fac_dir / f"oplora_k128_{model_key}.safetensors", k_max=128, r=32)
        # Live 5-step Form C vs Form B verification on layer-0 q_proj real weights (Check #4)
        first_mn, _, _ = arm_f._iter_lora_modules(model)[0]
        first_nk = arm_f.normalize_lora_module_key(first_mn)
        first_w0 = dict(model.named_modules())[first_mn].base_layer.weight
        form_cb_diff = _verify_oplora_form_c_vs_b_5step(first_w0, op_factors_cpu[first_nk][0][:, :16], op_factors_cpu[first_nk][1][:, :16])
        first_w0 = None
        op_meta["form_c_vs_b_5step_rel_diff"] = form_cb_diff
        print(f"  [oplora] calib={op_meta['calib_sec']}s fp64_layers={op_meta['fp64_fallback_layers']} formC_vs_B={form_cb_diff:.2e}", flush=True)

        op_runs: dict[int, dict[str, Any]] = {}
        op_ad_dirs = {16: ckpt_dir / "adapter_oplora_k16", 128: ckpt_dir / "adapter_oplora_k128"}
        for k_val in (16, 128):
            print(f"[step0] Training OPLoRA Form C k={k_val} ({steps} steps, lr={base_lr})...", flush=True)
            core.restore_seed_weights(model, a0_snap)
            fac_gpu = bl.slice_oplora_factors(op_factors_cpu, k_val, device=dev)
            tr = _run_sft_segment(
                model, tok, sql_train_enc_clean, batch_order, arm_mode="oplora", lr=base_lr, total_steps=steps,
                min_lr_ratio=min_lr_ratio, micro_bs=micro_bs, oplora_factors_gpu=fac_gpu,
                val_encoded=sql_val_enc_clean, eval_mid_step=mid_step,
            )
            bl.retract_oplora_form_c(model, fac_gpu, project_grads=False)
            resids = bl.measure_oplora_residuals(model, fac_gpu)
            assert resids["rho_l"] < 1e-6 and resids["rho_r"] < 1e-6, f"Check #4 OPLoRA leak failed: {resids}"
            ev = _eval_arm_forward(
                model, tok, bundle, model_key=model_key, val_encoded=sql_val_enc_clean, tqa_enc=tqa_enc,
                base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers,
            )
            ad_sha = bl.save_stripped_peft_adapter(model, op_ad_dirs[k_val], base_model_id=spec["model_id"], r=32, lora_alpha=64)
            op_runs[k_val] = {
                "k": k_val,
                "train_sec": tr["train_sec"],
                "val_nll_128": tr["val_nll_mid"],
                "rho_l": resids["rho_l"],
                "rho_r": resids["rho_r"],
                "peak_device_used_gib": tr["peak_device_used_gib"],
                "peak_vm_rss_gib": tr["peak_vm_rss_gib"],
                "adapter_sha256": ad_sha,
                **ev,
            }
            del fac_gpu
            torch.cuda.empty_cache()
            print(f"  [oplora k={k_val}] val_nll={tr['val_nll_mid']:.4f}->{ev['val_nll_256']:.4f} KL256={ev['kl_256']['kl_256_mean']:.5f} rho=({resids['rho_l']:.1e},{resids['rho_r']:.1e})", flush=True)

        # Blinded Anti-Strawman k* Selection Rule (decoupled from ns_val_256, zero retention keys!)
        v16, v128 = float(op_runs[16]["val_nll_256"]), float(op_runs[128]["val_nll_256"])
        k_star = 128 if (math.isfinite(v128) and v128 <= v16 + 0.010) else 16
        if op_ad.exists():
            shutil.rmtree(op_ad)
        shutil.copytree(op_ad_dirs[k_star], op_ad)
        win = op_runs[k_star]
        arms_data["oplora"] = {
            "arm": "oplora",
            "lr": base_lr,
            "steps": steps,
            "k_star": k_star,
            "reported_total_train_sec": round(float(win["train_sec"]) + float(op_meta["calib_sec"]), 3),
            "calibration_meta": op_meta,
            "k_sweep_summary": {
                str(kv): {
                    "val_nll_128": op_runs[kv]["val_nll_128"],
                    "val_nll_256": op_runs[kv]["val_nll_256"],
                    "train_sec": op_runs[kv]["train_sec"],
                }
                for kv in (16, 128)
            },
            **win,
        }
        del op_factors_cpu
        _atomic_write_cache(op_p, arms_data["oplora"])
        print(f"[step0] DONE arm=oplora | k*={k_star} (v16={v16:.4f}, v128={v128:.4f})")

    # Strict PyTorch Teardown BEFORE Amortized vLLM 0.35.0 Boot (drop closures holding default refs too!)
    _run_or_load_simple_arm = None  # type: ignore[assignment]
    model = tok = pz_gpu = pz_cpu = a0_snap = None  # type: ignore[assignment]
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()
    alloc_after = torch.cuda.memory_allocated(0)
    assert alloc_after < 64 * 1024 * 1024, f"Stranded PyTorch VRAM before vLLM boot: {alloc_after} bytes"
    print(f"[step0] PyTorch teardown clean (allocated={alloc_after/(1024**2):.2f} MiB). Booting single AmortizedVllmEvaluator...", flush=True)

    # Single-instance vLLM pass over T0 + all 7 core arms (full IFEval-541 + GSM8K-200 + SQL-100)
    eval_queue: list[tuple[str, Path | None]] = [("base_t0", None), *((a, Path(adapter_dirs[a])) for a in CORE_ARMS)]
    pending = [(name, ad) for name, ad in eval_queue if not (args.resume and (ckpt_dir / f"vllm_{name}.json").is_file())]
    if pending:
        ev_vllm = v2.AmortizedVllmEvaluator(model_key, gpu_memory_utilization=0.80, max_model_len=2048, offline=args.offline)
        try:
            for name, ad in pending:
                print(f"  [vllm] Scoring {name} on IFEval-541 + GSM8K-200 + SQL-100...", flush=True)
                res_g = ev_vllm.eval_gen_suite(bundle, adapter_dir=ad)
                _atomic_write_cache(ckpt_dir / f"vllm_{name}.json", res_g)
                print(
                    f"  [vllm] DONE {name} ({res_g['vllm_eval_sec']}s) | "
                    f"SQL={100*res_g['sql_ex_100']['ex_acc']:.1f}% GSM={100*res_g['gsm8k_200']['exact_match_relaxed']:.1f}% "
                    f"IFE={100*res_g['ifeval_541']['prompt_level_strict']:.2f}%",
                    flush=True,
                )
        finally:
            ev_vllm.close()

    base_t0["vllm"] = json.loads((ckpt_dir / "vllm_base_t0.json").read_text(encoding="utf-8"))
    for name in CORE_ARMS:
        arms_data[name]["vllm"] = json.loads((ckpt_dir / f"vllm_{name}.json").read_text(encoding="utf-8"))

    # Evaluate all 11 G0 Checks (Fail-Closed!)
    base_vn = float(base_t0["val_nll"])
    non_overfit_ok = True
    overfit_details: dict[str, Any] = {}
    for name in CORE_ARMS:
        v128 = float(arms_data[name]["val_nll_128"])
        v256 = float(arms_data[name]["val_nll_256"])
        ok_a = (v256 <= v128 + 0.020) and (v256 <= 1.10 * v128) and (v256 <= 0.38 * base_vn)
        overfit_details[name] = {"val_nll_128": v128, "val_nll_256": v256, "ratio_vs_base": round(v256 / max(base_vn, 1e-9), 4), "ok": ok_a}
        if not args.smoke and not ok_a:
            non_overfit_ok = False

    checks = {
        "check_1_base_w0_kl_zero": float(base_t0["base_w0_kl_max"]) < 1e-6,
        "check_2_frozen_a_invariants": True,  # fail-closed asserted per-segment
        "check_3_lora_null_eq45_and_step2": (
            float(arms_data["lora_null_fullrank"]["calibration_meta"]["mean_rho_null"]) <= 0.05
            and float(arms_data["lora_null_fullrank"]["calibration_meta"]["max_step2_id_err"]) < 1e-5
            and float(arms_data["lora_null_fullrank"]["calibration_meta"]["n_tok_total"]) / float(spec["intermediate_size"]) >= 2.0
        ),
        "check_4_oplora_svd_and_form_c": (
            float(arms_data["oplora"]["rho_l"]) < 1e-6
            and float(arms_data["oplora"]["rho_r"]) < 1e-6
            and float(arms_data["oplora"]["calibration_meta"]["form_c_vs_b_5step_rel_diff"]) < 1e-6
        ),
        "check_5_lori_s_mask_and_continuation": (
            0.89999 <= float(arms_data["lori_s"]["mask_meta"]["exact_mask_zero_frac"]) <= 0.90001
            and all(bool(x["step_mid_lr_verified"]) for x in arms_data["lori_s"]["sweep_rung2"])
        ),
        "check_6_delta_w_frob_positive": all(float(arms_data[a]["delta_w_frob_sq"]) > 0.0 for a in CORE_ARMS),
        "check_7_arm_f_fast_path_and_leak": (
            float(arms_data["nullspace_lora_fast"]["cum_leak"]) < 1e-5
            and bool(microbench["bitwise_exact_equal"])
            and float(microbench["step_overhead_vs_lori_d_pct"]) <= 2.0
        ),
        "check_8_blinded_sweep_logged": len(arms_data["lori_s"]["sweep_rung1"]) == 4 and len(arms_data["lora_null_fullrank"]["lr_screen"]) >= 2,
        "check_9_vram_rss_within_caps": (
            max(float(arms_data[a]["peak_device_used_gib"]) for a in CORE_ARMS) <= 29.0
            and max(float(arms_data[a]["peak_vm_rss_gib"]) for a in CORE_ARMS) <= 45.0
        ),
        "check_10_firewall_c14_2_zero_overlap": bundle["firewall"]["num_pairs"] == 91 and bundle["firewall"]["exact_collisions"] == 0,
        "check_11_non_overfit_1epoch_sql": len(set(batch_order)) == steps * eff_bs and non_overfit_ok,
    }
    all_ok = all(checks.values())
    status = "OK" if all_ok else ("HALT_OVERFIT" if not checks["check_11_non_overfit_1epoch_sql"] else "HALT_BUG")
    decision_gate = _classify_step0_decision(base_t0, arms_data)

    wall_hours = max(time.monotonic() - wall_t0, time.time() - start_unix) / 3600.0
    regime_cfg = {
        "model_key": model_key,
        "model_id": spec["model_id"],
        "model_revision": spec["revision"],
        "seed": seed,
        "steps": steps,
        "eff_bs": eff_bs,
        "micro_bs": micro_bs,
        "lr": base_lr,
        "min_lr_ratio": min_lr_ratio,
        "lora_r": 32,
        "lora_alpha": 64,
        "weight_decay": 0.0,
        "arm_f_mbf": 0.375,
        "arm_f_ek": 0.80,
        "arm_f_min_null_dims": 8,
    }
    regime_sha = hashlib.sha256(json.dumps(regime_cfg, sort_keys=True).encode("utf-8")).hexdigest()

    report = {
        "schema_version": "nullspace_v2_step0_shootout_v1",
        "status": status,
        "meta": {
            "arm_f_sha256": arm_f_meta["arm_f_sha256"],
            "arm_f_loc": int(arm_f_meta["arm_f_loc"]),
            "bundle_sha256": bundle_sha,
            "regime_cfg_sha256": regime_sha,
            "model_key": model_key,
            "model_id": spec["model_id"],
            "model_revision": spec["revision"],
            "seed": seed,
            "a0_kaiming_sha256": a0_kaiming_sha,
            "w0_sentinel_sha256": w0_sentinel,
            "firewall": bundle["firewall"],
            "regime_cfg": regime_cfg,
            "wddm_start_gib": wddm_start,
            "rss_start_gib": rss_start,
            "step0_wall_sec": round(wall_hours * 3600.0, 2),
            "empirical_clock_factor_vs_nominal": round(wall_hours / NOMINAL_STEP0_HOURS, 3),
        },
        "step0a_microbench": microbench,
        "arcsin_theory": arcsin_theory,
        "base_t0": base_t0,
        "arms": arms_data,
        "g0_checks": {"all_ok": all_ok, "status": status, "checks": checks, "overfit_details": overfit_details},
        "step0_decision_gate": decision_gate,
    }

    out_path = args.out.resolve()
    core.atomic_write_json(out_path, report, max_depth=3)
    out_bytes = out_path.stat().st_size
    assert out_bytes <= int(0.77 * 1024 * 1024), f"Report {out_path.name} exceeds 0.77 MiB: {out_bytes} bytes"

    handoff = {
        "schema_version": "nullspace_v2_checkpoint1_handoff_v1",
        "status": status,
        "regime_cfg_sha256": regime_sha,
        "bundle_sha256": bundle_sha,
        "arm_f_v2_sha256": arm_f_meta["arm_f_sha256"],
        "selected_hps": {
            "lr_s_star": float(arms_data["lori_s"]["lr"]),
            "lr_ln_star": float(arms_data["lora_null_fullrank"]["lr"]),
            "oplora_k_star": int(arms_data["oplora"]["k_star"]),
        },
        "timing": {
            "step0_wall_sec": round(wall_hours * 3600.0, 2),
            "step0_wall_hours": round(wall_hours, 4),
            "nominal_step0_hours": NOMINAL_STEP0_HOURS,
            "empirical_clock_factor": round(wall_hours / NOMINAL_STEP0_HOURS, 3),
        },
        "g0_checks": {"all_ok": all_ok, "checks": checks},
        "step0_decision_gate": decision_gate,
        "results_json_bytes": out_bytes,
        "adapter_dirs": adapter_dirs,
    }
    _atomic_write_cache(man_dir / "checkpoint1_handoff.json", handoff)
    _print_forensic_summary_card(report, handoff)
    if not all_ok:
        print(f"[step0] FAIL-CLOSED G0 EXIT: status={status} failing={[k for k, v in checks.items() if not v]}", file=sys.stderr, flush=True)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NullSpace-LoRA v2.0.0 Step 0 (Checkpoint 1) High-Drift Shootout")
    ap.add_argument("--model", choices=tuple(v2.MODEL_SPECS.keys()), default="qwen25_7b")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = Path(f"results/v2_step0_shootout_{args.model}.json")
    return run_step0(args)


if __name__ == "__main__":
    raise SystemExit(main())
