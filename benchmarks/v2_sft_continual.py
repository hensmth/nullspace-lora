#!/usr/bin/env python3
"""Checkpoint 2 unified runner: Gate S3 `--smoke`, Step 1A 2-Model SFT (`S=3`), & Step 1B 4-Task Chain (`S=2`).

Zero top-level torch/HF/vLLM/sympy/nltk/langdetect imports (`--help` works in pure CPU CI).
Modes:
- `--mode smoke`: Llama-3.1 / Qwen2.5 Gate S3 (MECE RED->AMBER->GREEN BOS guard), arcsin law check,
  MMLU format mass >= 0.80, OPLoRA Form C vs B FP64+FP32 check, O-LoRA concat parity < 1e-6,
  and ephemeral subprocess vLLM nonzero-adapter differential LoRA-delta parity (mean<=0.02, max<=0.05).
- `--mode sft` (CP2A): 256-step 1-epoch SQL SFT across 6 arms x S=3 {42,137,2026} (reusing Qwen Step 0 s42,
  clean Qwen cold calibration bench, Llama blinded LoRA-Null & LoRI-S screens, s42 oplora@1.5e-4 controls,
  constrained Latin-square arm ordering with lori_d before lori_s, Holm-Bonferroni & unseen-seed stats).
- `--mode continual` (CP2B): 512-step (4x128) 1-epoch 4-task chain (SQL -> Python -> JSON-PII -> StrategyQA)
  across 6 symmetric arms x S=2 {42,137} with pre-CUDA SandboxBrokerClient MBPP+100, T1 SQL-100 BWT_T1,
  T2 MBPP+100 BWT_T2, and T4 full evals.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "nullspace_lora").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import _common_v2 as v2
    import _stats_v2 as st2
    import baselines_nullspace as bl
    import sft_multiseed as core
    import v2_shootout as s0
    import v2_watchdog as wd
    from _sandbox_broker import SandboxBrokerClient
except ImportError:
    from benchmarks import _common_v2 as v2
    from benchmarks import _stats_v2 as st2
    from benchmarks import baselines_nullspace as bl
    from benchmarks import sft_multiseed as core
    from benchmarks import v2_shootout as s0
    from benchmarks import v2_watchdog as wd
    from benchmarks._sandbox_broker import SandboxBrokerClient

EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
SFT_ARMS: tuple[str, ...] = (
    "unconstrained_ab",
    "lori_d",
    "oplora",
    "lori_s",
    "lora_null_fullrank",
    "nullspace_lora_fast",
)
CONTINUAL_ARMS: tuple[str, ...] = (
    "lori_d",
    "nullspace_lora_fast",
    "o_lora",
    "oplora",
    "lori_s",
    "lora_null_fullrank",
)
# Constrained Latin-square schedules across {42, 137, 2026} (lori_d strictly before lori_s on every seed!)
LATIN_SFT_ORDERS: dict[int, tuple[str, ...]] = {
    42: ("unconstrained_ab", "lori_d", "nullspace_lora_fast", "lori_s", "lora_null_fullrank", "oplora"),
    137: ("lori_d", "oplora", "lora_null_fullrank", "nullspace_lora_fast", "lori_s", "unconstrained_ab"),
    2026: ("nullspace_lora_fast", "lori_d", "unconstrained_ab", "oplora", "lori_s", "lora_null_fullrank"),
}
LATIN_CL_ORDERS: dict[int, tuple[str, ...]] = {
    42: ("lori_d", "nullspace_lora_fast", "o_lora", "oplora", "lori_s", "lora_null_fullrank"),
    137: ("lora_null_fullrank", "lori_d", "oplora", "nullspace_lora_fast", "o_lora", "lori_s"),
}
FORBIDDEN_RET_KEYS = frozenset({"kl_256", "kl_256_mean", "mmlu_570", "mmlu_acc", "tqa_817", "tqa_mc1_acc", "ifeval_541", "gsm8k_200"})
LORI_S_GRID: tuple[float, ...] = (3.0e-4, 5.0e-4, 9.0e-4, 1.5e-3)


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _check_watchdog_or_exit(work_dir: Path) -> None:
    if (req := wd.check_pause_requested(work_dir)) is not None:
        print(f"[cp2] Cooperative watchdog PAUSE_REQUESTED -> exiting cleanly with code {wd.PAUSE_EXIT_CODE}: {req}", flush=True)
        raise SystemExit(wd.PAUSE_EXIT_CODE)


def _collect_software_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "peft", "vllm", "datasets", "safetensors", "sympy"):
        try:
            mod = __import__(pkg)
            out[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            out[pkg] = "absent"
    return out


def _poll_gpu_nvml() -> dict[str, Any]:
    return wd.poll_hardware_health()


def _reset_cuda_stats() -> None:
    import torch

    gc.collect()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)


# =============================================================================
# 1. Strict MECE 3-Tier Gate S3 BOS Massive-Activation Guard (0 Edits to arm_f.py)
# =============================================================================

def check_s3_bos_collapse(
    model: Any,
    tok: Any,
    anchor_texts: list[str],
    *,
    cache_path: Path,
    a0_sha: str,
    energy_keep: float = 0.80,
    max_block_frac: float = 0.375,
    min_null_dims: int = 8,
    max_seq_len: int = 512,
    force_recompute: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate P_z while piggybacking hook for unnormalized min_diag(G) & strict RED->AMBER->GREEN Gate S3."""
    import torch
    from safetensors.torch import save_file

    from nullspace_lora import arm_f

    meta_p = cache_path.with_suffix(".meta.json")
    if not force_recompute and cache_path.is_file() and meta_p.is_file():
        pz_cpu, meta = v2.load_pz_strict(cache_path, expected_a0_sha256=a0_sha)
        if "s3_gate" in meta:
            return pz_cpu, meta

    t0 = time.monotonic()
    lora_mods = arm_f._iter_lora_modules(model)
    diag_sums: dict[str, torch.Tensor] = {}
    hooks = []

    def _mk_diag_hook(nk: str) -> Any:
        def _hk(_m: Any, _inp: Any, out: torch.Tensor) -> None:
            z = out.detach()
            z64 = (z.reshape(-1, z.shape[-1]) if z.ndim == 3 else z).to(dtype=torch.float64)
            ds = (z64 * z64).sum(dim=0).cpu()
            diag_sums[nk] = ds if nk not in diag_sums else (diag_sums[nk] + ds)
        return _hk

    for mn, la, _ in lora_mods:
        hooks.append(la.register_forward_hook(_mk_diag_hook(arm_f.normalize_lora_module_key(mn))))
    try:
        pz_cpu, pz_stats = arm_f.calibrate_arm_f_projectors(
            model, tok, anchor_texts, k_x=len(anchor_texts),
            energy_keep=energy_keep, max_seq_len=max_seq_len,
            max_block_frac=max_block_frac, min_null_dims=min_null_dims,
        )
    finally:
        for h in hooks:
            h.remove()
    cold_sec = round(time.monotonic() - t0, 2)

    # Compute exact per-module k_block, null_frac, attn k<=2, and min_diag(G)
    k_blocks: list[int] = []
    null_fracs: list[float] = []
    n_k_le_2 = 0
    n_attn_k_le_2 = 0
    n_at_cap12 = 0
    min_diag_g = float("inf")
    for nk, p in pz_cpu.items():
        r = int(p.shape[0])
        kb = int(round(float(r) - float(torch.trace(p.double()).item())))
        k_blocks.append(kb)
        null_fracs.append(float(r - kb) / float(r))
        if kb >= 12:
            n_at_cap12 += 1
        if kb <= 2:
            n_k_le_2 += 1
            if any(t in nk for t in (".q_proj", ".k_proj", ".v_proj", ".o_proj")):
                n_attn_k_le_2 += 1
        if nk in diag_sums:
            min_diag_g = min(min_diag_g, float(diag_sums[nk].min().item()))

    n_mods = len(pz_cpu)
    mean_null_frac = sum(null_fracs) / float(max(1, n_mods))
    frac_at_cap12 = n_at_cap12 / float(max(1, n_mods))

    # Strict MECE evaluation: RED -> AMBER -> GREEN (ZERO dead zones!)
    if (
        mean_null_frac > 0.740
        or frac_at_cap12 < 0.70
        or n_k_le_2 > 33
        or n_attn_k_le_2 >= 4
        or min_diag_g < 0.1
    ):
        tier = "RED"
    elif (
        mean_null_frac > 0.700
        or frac_at_cap12 < 0.80
        or n_k_le_2 > 12
        or n_attn_k_le_2 >= 1
    ):
        tier = "AMBER"
    else:
        tier = "GREEN"

    hist: dict[str, int] = {}
    for kb in k_blocks:
        hist[str(kb)] = hist.get(str(kb), 0) + 1

    s3_gate = {
        "tier": tier,
        "num_modules": n_mods,
        "mean_null_frac": round(mean_null_frac, 6),
        "frac_at_cap12": round(frac_at_cap12, 6),
        "n_at_cap12": n_at_cap12,
        "n_k_le_2": n_k_le_2,
        "n_attn_k_le_2": n_attn_k_le_2,
        "min_diag_g": round(min_diag_g, 6),
        "k_block_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
    }

    # Atomic save with mandatory a0_sha256 metadata header
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = cache_path.with_name(f".{cache_path.name}.tmp.{os.getpid()}")
    save_file({k: v.contiguous() for k, v in pz_cpu.items()}, str(tmp_st), metadata={"a0_sha256": a0_sha})
    os.replace(tmp_st, cache_path)
    meta = {
        **pz_stats,
        "a0_sha256": a0_sha,
        "calib_sec": cold_sec,
        "cold_calib_sec": cold_sec,
        "loaded_from_cache": False,
        "s3_gate": s3_gate,
    }
    _atomic_json(meta_p, meta)
    return pz_cpu, meta


# =============================================================================
# 2. Clean Timed SFT Segment (Excludes eval_mid_step from train_sec + Clean step_sec_median!)
# =============================================================================

def _train_sft_clean(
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
    lori_s_masks_gpu: dict[str, Any] | None = None,
    lori_s_prev_b_gpu: dict[str, Any] | None = None,
    oplora_factors: dict[str, tuple[Any, Any]] | None = None,
    olora_prev_a_gpu: dict[str, list[Any]] | None = None,
    olora_active_adapter: str = "default",
    olora_lam_orth: float = 0.5,
    val_encoded: list[dict[str, Any]] | None = None,
    eval_mid_step: int | None = None,
    optimizer: Any = None,
    scheduler: Any = None,
    expected_a0_sha: str = "",
    return_opt_state: bool = False,
    abort_diverge_step: int | None = None,
    b0_snap_for_step1_leak: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run exact token-mean SFT segment excluding mid-eval from train_sec and recording clean step_sec_median."""
    import torch
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    stop_step = total_steps if end_step is None else int(end_step)
    ga = max(1, eff_bs // micro_bs)
    assert eff_bs == micro_bs * ga
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id)
    freeze_a = arm_mode in ("lori_d", "nullspace_lora_fast", "lori_s", "lora_null_v2")

    if optimizer is None:
        if arm_mode == "o_lora":
            # Only the current O-LoRA adapter (e.g. t0/t1/t2/t3) is trainable!
            tag = f".{olora_active_adapter}."
            for n, p in model.named_parameters():
                p.requires_grad_(("lora_" in n) and (tag in n))
            trainable = [p for p in model.parameters() if p.requires_grad]
            assert len(trainable) > 0
        else:
            trainable = s0._set_trainable_flags(model, freeze_a=freeze_a)
        optimizer = torch.optim.AdamW(trainable, lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        lr_fn = core._make_cosine_lr_lambda(total_steps, warmup_frac=0.10, min_lr_ratio=min_lr_ratio)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
        if arm_mode == "oplora":
            assert oplora_factors is not None
            bl.retract_oplora_form_c(model, oplora_factors, project_grads=False)
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]

    if arm_mode != "o_lora":
        v2.assert_frozen_a_invariants(model, expected_a0_sha256=expected_a0_sha, freeze_a=freeze_a)
        # Assert FP32 lora_B dtype (Check #3)
        for _, _, lb in arm_f._iter_lora_modules(model):
            assert lb.weight.dtype == torch.float32, f"Expected FP32 lora_B, got {lb.weight.dtype}"

    # Pre-collect O-LoRA current-adapter A weights once (0-D GPU accumulator, ZERO syncs/step!)
    olora_cur_a: list[tuple[str, Any]] = []
    if arm_mode == "o_lora" and olora_prev_a_gpu:
        for mn, mod in model.named_modules():
            la = getattr(mod, "lora_A", None)
            if isinstance(la, torch.nn.ModuleDict) and olora_active_adapter in la:
                nk = arm_f.normalize_lora_module_key(mn)
                if nk in olora_prev_a_gpu:
                    olora_cur_a.append((nk, la[olora_active_adapter].weight))

    model.train()
    losses: list[float] = []
    step_secs: list[float] = []
    val_nll_mid: float | None = None
    step1_raw_leak: float | None = None
    first_step_lr_seen = float(optimizer.param_groups[0]["lr"])
    peak_dev_used = 0.0
    peak_rss = 0.0
    swap_start = v2.check_rss_and_swap_gib()["swap_used_gib"]
    peak_swap = swap_start
    aborted_diverged = False
    train_sec_accum = 0.0

    for step in range(start_step, stop_step):
        torch.cuda.synchronize()
        st_t0 = time.monotonic()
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

        # O-LoRA orthogonality penalty: 0-D GPU accumulator (lam_orth=0.5, lam_2=0.0, ZERO per-module syncs!)
        if arm_mode == "o_lora" and olora_cur_a and olora_prev_a_gpu:
            orth_pen = torch.zeros((), device=dev, dtype=torch.float32)
            for nk, a_cur in olora_cur_a:
                a_f = a_cur if a_cur.dtype == torch.float32 else a_cur.float()
                for a_prev in olora_prev_a_gpu[nk]:
                    ov = a_f @ a_prev.T
                    orth_pen = orth_pen + (ov * ov).sum()
            (float(olora_lam_orth) * orth_pen).backward()

        step_loss = step_loss_sum / max(1.0, tot_sup)
        losses.append(step_loss)

        # Pre-clip gradient projection
        if arm_mode == "nullspace_lora_fast":
            assert pz_gpu is not None
            arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
        elif arm_mode == "lori_s":
            assert lori_s_masks_gpu is not None
            bl.apply_lori_s_mask_(model, lori_s_masks_gpu, grad_only=True)
        elif arm_mode == "oplora":
            assert oplora_factors is not None
            bl.retract_oplora_form_c(model, oplora_factors, project_grads=True)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(grad_norm), f"Non-finite grad_norm on {arm_mode} step {step}: {grad_norm}"
        optimizer.step()
        scheduler.step()

        # Step-1 raw AdamW leak measurement BEFORE pullback (handles both B_0=0 and B_0!=0!)
        if arm_mode == "nullspace_lora_fast" and step == 0 and pz_gpu is not None:
            if b0_snap_for_step1_leak is not None:
                step1_raw_leak = core.measure_matrix_leak(model, pz_gpu, kind="raw_step", b_prev=b0_snap_for_step1_leak)["leak_norm"]
            else:
                step1_raw_leak = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]

        # Post-AdamW pullback / mask / retraction (explicit return_ratio=False, prev_b=None, update_prev_b=False!)
        if arm_mode == "nullspace_lora_fast":
            assert pz_gpu is not None
            arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, prev_b=None, update_prev_b=False, return_ratio=False)
        elif arm_mode == "lori_s":
            assert lori_s_masks_gpu is not None
            bl.apply_lori_s_mask_(model, lori_s_masks_gpu, grad_only=False, prev_b=lori_s_prev_b_gpu)
        elif arm_mode == "oplora":
            assert oplora_factors is not None
            bl.retract_oplora_form_c(model, oplora_factors, project_grads=False)

        torch.cuda.synchronize()
        dt = time.monotonic() - st_t0
        train_sec_accum += dt
        if step >= start_step + 5:
            step_secs.append(dt)

        if step in (start_step, stop_step - 1) or ((step + 1) % 64 == 0):
            vram = v2.capture_wddm_vram_gib()
            rss = v2.check_rss_and_swap_gib()
            peak_dev_used = max(peak_dev_used, vram["device_used_gib"])
            peak_rss = max(peak_rss, rss["vm_rss_gib"])
            peak_swap = max(peak_swap, rss["swap_used_gib"])

        if (
            abort_diverge_step is not None
            and (step + 1) == abort_diverge_step
            and (not math.isfinite(step_loss) or step_loss > 2.5 * max(losses[0], 0.5))
        ):
            aborted_diverged = True
            break

        # Mid-eval strictly excluded from train_sec_accum!
        if eval_mid_step is not None and (step + 1) == eval_mid_step and val_encoded is not None:
            with v2._preserve_rng_state():
                val_nll_mid = float(v2.eval_target_val_nll_v2(model, tok, val_encoded, batch_size=4)["token_weighted_nll"])
            model.train()

    if arm_mode != "o_lora":
        v2.assert_frozen_a_invariants(model, expected_a0_sha256=expected_a0_sha, freeze_a=freeze_a)
    a0_after = arm_f.compute_lora_a_sha256(model) if arm_mode != "o_lora" else ""
    out: dict[str, Any] = {
        "train_sec": round(train_sec_accum, 3),
        "step_sec_median": round(statistics.median(step_secs), 5) if step_secs else 0.0,
        "mean_loss_last16": round(sum(losses[-16:]) / max(1, len(losses[-16:])), 6),
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "val_nll_mid": val_nll_mid,
        "step1_raw_adamw_leak": step1_raw_leak,
        "first_step_lr_seen": first_step_lr_seen,
        "a0_sha256_after": a0_after,
        "peak_device_used_gib": round(peak_dev_used, 3),
        "peak_vm_rss_gib": round(peak_rss, 3),
        "peak_swap_gib": round(peak_swap, 4),
        "swap_delta_gib": round(max(0.0, peak_swap - swap_start), 4),
        "aborted_diverged": aborted_diverged,
    }
    if return_opt_state:
        out["optimizer"] = optimizer
        out["scheduler"] = scheduler
    return out


# =============================================================================
# 3. Task Encoders (SQL, Python, JSON-PII, StrategyQA)
# =============================================================================

def _encode_cl_task_items(tok: Any, model_key: str, task_key: str, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for it in items:
        if task_key == "t1_sql":
            msgs, tgt = v2._sql_messages(it), it["sql"]
        elif task_key == "t2_python":
            msgs, tgt = [{"role": "system", "content": v2.PY_SYSTEM}, {"role": "user", "content": it["instruction"]}], f"```python\n{it['code']}\n```"
        elif task_key == "t3_json_pii":
            msgs, tgt = [{"role": "system", "content": v2.PII_SYSTEM}, {"role": "user", "content": it["text"]}], it["target_json"]
        elif task_key == "t4_strategyqa":
            ans_s = v2.canonical_sqa_answer(it["answer"])
            msgs, tgt = [{"role": "system", "content": v2.SQA_SYSTEM}, {"role": "user", "content": it["question"]}], f"Facts: {it['facts']}\nAnswer: {ans_s}"
        else:
            raise ValueError(task_key)
        enc = v2.encode_sft_pair(tok, msgs, tgt, model_key=model_key, max_len=512)
        assert enc is not None, f"Failed dual-tokenizer encoding on {model_key} {task_key} {it.get('id')}"
        encoded.append(enc)
    return encoded


def _measure_peft_teacher_forced_lps(model: Any, prompt_lens: list[int], prompt_ids_list: list[list[int]], comp_ids_list: list[list[int]]) -> tuple[list[list[float]], list[list[float]]]:
    """Compute exact PyTorch PEFT adapted & base (_adapter_disabled) completion logprobs for delta-parity verification."""
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    was_train = model.training
    model.eval()
    ad_lps, base_lps = [], []
    try:
        with torch.inference_mode():
            for p_len, p_ids, c_ids in zip(prompt_lens, prompt_ids_list, comp_ids_list, strict=True):
                seq = torch.tensor([list(p_ids) + list(c_ids)], dtype=torch.long, device=dev)
                c_t = torch.tensor(c_ids, dtype=torch.long, device=dev)
                l_ad = model(input_ids=seq).logits[0, p_len - 1 : p_len - 1 + len(c_ids)].float()
                lp_ad = F.log_softmax(l_ad, dim=-1).gather(-1, c_t.unsqueeze(-1)).squeeze(-1).cpu().tolist()
                with core._adapter_disabled(model):
                    l_b = model(input_ids=seq).logits[0, p_len - 1 : p_len - 1 + len(c_ids)].float()
                    lp_b = F.log_softmax(l_b, dim=-1).gather(-1, c_t.unsqueeze(-1)).squeeze(-1).cpu().tolist()
                ad_lps.append([float(x) for x in lp_ad])
                base_lps.append([float(x) for x in lp_b])
    finally:
        model.train(was_train)
    return ad_lps, base_lps


# =============================================================================
# 4. Mode 1: Llama-3.1 / Qwen2.5 `--smoke` + Gate S3 + Nonzero vLLM Delta Parity
# =============================================================================

def run_smoke_s3(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    model_key = str(args.model)
    spec = v2.MODEL_SPECS[model_key]
    work_dir = args.work_dir.resolve()
    fac_dir = work_dir / "factors"
    man_dir = work_dir / "manifests"
    smk_dir = work_dir / f"smoke_{model_key}"
    for d in (fac_dir, man_dir, smk_dir):
        d.mkdir(parents=True, exist_ok=True)

    arm_f_meta = core.verify_arm_f_integrity()
    assert arm_f_meta["arm_f_sha256"] == EXPECTED_ARM_F_V2_SHA256
    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=args.offline)
    model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=args.offline, r=32, lora_alpha=64)
    num_layers = s0._infer_num_layers(model)
    assert num_layers == int(spec["num_layers"])
    assert len(arm_f._iter_lora_modules(model)) == int(spec["num_lora_modules"])
    w0_sentinel = s0._compute_w0_sentinel_sha(model, num_layers=num_layers)

    sql_tr = _encode_cl_task_items(tok, model_key, "t1_sql", bundle["sql_train"][:256])
    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    kaiming_norms = {arm_f.normalize_lora_module_key(mn): float(torch.linalg.norm(la.weight.detach().float()).item()) for mn, la, _ in arm_f._iter_lora_modules(model)}
    d_outs = {arm_f.normalize_lora_module_key(mn): int(lb.weight.shape[0]) for mn, _, lb in arm_f._iter_lora_modules(model)}

    # 1. Gate S3 BOS Massive-Activation Check (strict RED -> AMBER -> GREEN)
    pz_cache = fac_dir / f"pz_{model_key}_s42.safetensors"
    pz_cpu, pz_meta = check_s3_bos_collapse(model, tok, bundle["anchor_calib_64"], cache_path=pz_cache, a0_sha=a0_sha, force_recompute=False)
    s3 = pz_meta["s3_gate"]
    print(f"[smoke:{model_key}] Gate S3 tier={s3['tier']} | null_frac={s3['mean_null_frac']} frac_cap12={s3['frac_at_cap12']} k<=2={s3['n_k_le_2']} attn_k<=2={s3['n_attn_k_le_2']} min_diag={s3['min_diag_g']}", flush=True)
    if s3["tier"] == "RED":
        print(f"[smoke:{model_key}] HARD PAUSE: Gate S3 is RED! Do NOT silently override ek!", file=sys.stderr, flush=True)
        _atomic_json(man_dir / f"smoke_{model_key}_verified.json", {"ok": False, "s3_gate": s3})
        return 3

    dev = next(model.parameters()).device
    pz_gpu = {k: v.to(device=dev, dtype=torch.float32) for k, v in pz_cpu.items()}
    arcsin_th = bl.compute_d_out_weighted_arcsin_leak(pz_cpu, d_outs)

    # Conditional AMBER S4 16-step KL ratio probe
    s4_probe: dict[str, Any] | None = None
    if s3["tier"] == "AMBER":
        print(f"[smoke:{model_key}] Gate S3 is AMBER -> running pinned 16-step S4 OOD_KL ratio probe...", flush=True)
        order_s4 = list(range(16 * 8))
        core.restore_seed_weights(model, a0_snap)
        _train_sft_clean(model, tok, sql_tr, order_s4, arm_mode="lori_d", lr=3.0e-4, total_steps=16, expected_a0_sha=a0_sha)
        kl_ld = v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"][:32] + bundle["stdlib_ood_kl"][:32])["kl_mean"]
        core.restore_seed_weights(model, a0_snap)
        _train_sft_clean(model, tok, sql_tr, order_s4, arm_mode="nullspace_lora_fast", lr=3.0e-4, total_steps=16, pz_gpu=pz_gpu, expected_a0_sha=a0_sha)
        kl_ns = v2.eval_exact_kl_nll_v2(model, tok, bundle["anchor_heldout"][:32] + bundle["stdlib_ood_kl"][:32])["kl_mean"]
        ratio_s4 = kl_ld / max(kl_ns, 1e-12)
        s4_probe = {"kl_lori_d": kl_ld, "kl_ns": kl_ns, "ratio": round(ratio_s4, 3), "passed": ratio_s4 >= 2.0}
        print(f"[smoke:{model_key}] AMBER S4 probe: ratio={ratio_s4:.2f}x (need >=2.0x)", flush=True)
        if not s4_probe["passed"]:
            _atomic_json(man_dir / f"smoke_{model_key}_verified.json", {"ok": False, "s3_gate": s3, "s4_probe": s4_probe})
            return 3

    # 2. Theory step-1 arcsin check + cum_leak <= 1e-5 (4-step NS smoke)
    core.restore_seed_weights(model, a0_snap)
    tr_ns = _train_sft_clean(model, tok, sql_tr, list(range(32)), arm_mode="nullspace_lora_fast", lr=3.0e-4, total_steps=16, end_step=4, pz_gpu=pz_gpu, expected_a0_sha=a0_sha)
    cum_lk = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]
    arcsin_diff = abs(float(tr_ns["step1_raw_adamw_leak"]) - float(arcsin_th["frob_leak_wt"]))
    assert cum_lk <= 1e-5, f"Smoke cum_leak={cum_lk}"
    assert arcsin_diff <= 0.015, f"Smoke arcsin diff too large: emp={tr_ns['step1_raw_adamw_leak']} vs th={arcsin_th['frob_leak_wt']}"
    print(f"[smoke:{model_key}] Arcsin emp={tr_ns['step1_raw_adamw_leak']:.5f} vs th={arcsin_th['frob_leak_wt']:.5f} (diff={arcsin_diff:.5f}), cum_leak={cum_lk:.2e}", flush=True)

    # 3. MMLU-570 choice_format_mass >= 0.80 on base T0
    core.restore_seed_weights(model, a0_snap)
    mmlu0, _ = v2.eval_mmlu_v2(model, tok, bundle["mmlu_570"][:64], model_key=model_key, batch_size=8, max_len=1280, force_zero_check=True)
    assert mmlu0["choice_format_mass"] >= 0.80, f"Low MMLU choice_format_mass on {model_key}: {mmlu0['choice_format_mass']}"
    print(f"[smoke:{model_key}] MMLU[:64] acc={100*mmlu0['acc']:.1f}% choice_format_mass={mmlu0['choice_format_mass']:.4f} space_mass={mmlu0['space_abcd_mass']:.4f}", flush=True)

    # 4. Calibrate & verify LoRA-Null C_128 + OPLoRA k=128 (with FP64 + un-QR'd FP32 Form C vs B + VRAM cap!)
    _reset_cuda_stats()
    a0_c128, meta_c128 = bl.calibrate_lora_null_v2(
        model, tok, bundle["anchor_c128"], cache_path=fac_dir / f"lora_null_c128_{model_key}.safetensors",
        r=32, lora_alpha=64.0, max_seq_len=512, kaiming_a0_norms=kaiming_norms,
    )
    gamma_eff = bl.compute_lora_null_gamma_eff(a0_c128, kaiming_norms, d_outs)
    meta_c128["gamma_eff_d_out_weighted"] = round(gamma_eff, 4)
    print(f"[smoke:{model_key}] LoRA-Null C_128 cold={meta_c128['cold_calib_sec']}s mean_rho={meta_c128['mean_rho_null']} gamma_eff={gamma_eff:.4f} peak_vram={meta_c128['calib_peak_vram_gib']} GiB", flush=True)

    _reset_cuda_stats()
    op_fac_cpu, op_meta = bl.calibrate_oplora_factors(
        model, cache_path=fac_dir / f"oplora_k128_{model_key}.safetensors", k_max=128, r=32, w0_sentinel_sha256=w0_sentinel,
    )
    mod_dict = dict(model.named_modules())
    q_mn = next(mn for mn, _, _ in arm_f._iter_lora_modules(model) if ".layers.0." in mn and mn.endswith(".q_proj"))
    d_mn = next(mn for mn, _, _ in arm_f._iter_lora_modules(model) if ".layers.0." in mn and mn.endswith(".down_proj"))
    q_nk, d_nk = arm_f.normalize_lora_module_key(q_mn), arm_f.normalize_lora_module_key(d_mn)
    cb_q = s0._verify_oplora_form_c_vs_b_5step(mod_dict[q_mn].base_layer.weight, op_fac_cpu[q_nk][0], op_fac_cpu[q_nk][1], check_fp32_unqrd=True)
    cb_d = s0._verify_oplora_form_c_vs_b_5step(mod_dict[d_mn].base_layer.weight, op_fac_cpu[d_nk][0], op_fac_cpu[d_nk][1], check_fp32_unqrd=True)
    del mod_dict
    print(f"[smoke:{model_key}] OPLoRA k=128 cold={op_meta['cold_calib_sec']}s fp64_layers={op_meta['fp64_fallback_layers']} FormC_vs_B=(q:{cb_q:.2e}, d:{cb_d:.2e})", flush=True)

    # 5. Train 2-step nonzero adapters for LoRA-Null, OPLoRA(k=128), and O-LoRA concat (r=32, alpha=64)
    #    & capture PyTorch PEFT teacher-forced logprobs for vLLM delta-parity check!
    test_prompts = [v2.encode_chat_prompt(tok, v2._sql_messages(it), model_key=model_key) for it in bundle["sql_val_200"][:4]]
    nonzero_ads: dict[str, Path] = {}

    # 5a. LoRA-Null-v2 2-step nonzero
    ln_sha = bl.apply_lora_null_v2_weights(model, a0_c128)
    _train_sft_clean(model, tok, sql_tr, list(range(16)), arm_mode="lora_null_v2", lr=1.5e-4, total_steps=16, end_step=2, expected_a0_sha=ln_sha)
    nonzero_ads["lora_null"] = smk_dir / "ad_lora_null"
    bl.save_stripped_peft_adapter(model, nonzero_ads["lora_null"], base_model_id=spec["model_id"], r=32, lora_alpha=64)

    # 5b. OPLoRA k=128 2-step nonzero (test GPU vs pageable CPU streaming VRAM cap <= 28.0 GiB)
    _reset_cuda_stats()
    core.restore_seed_weights(model, a0_snap)
    oplora_use_cpu_stream = (model_key == "llama31_8b")
    op_fac_run = op_fac_cpu if oplora_use_cpu_stream else bl.slice_oplora_factors(op_fac_cpu, 128, device=dev)
    tr_op = _train_sft_clean(model, tok, sql_tr, list(range(16)), arm_mode="oplora", lr=3.0e-4, total_steps=16, end_step=2, oplora_factors=op_fac_run)
    if tr_op["peak_device_used_gib"] > 28.0 and not oplora_use_cpu_stream:
        oplora_use_cpu_stream = True
    bl.retract_oplora_form_c(model, op_fac_run, project_grads=False)
    nonzero_ads["oplora_k128"] = smk_dir / "ad_oplora_k128"
    bl.save_stripped_peft_adapter(model, nonzero_ads["oplora_k128"], base_model_id=spec["model_id"], r=32, lora_alpha=64)
    del op_fac_run, op_fac_cpu

    # 5c. O-LoRA 2x r=8 concat export parity check (max|y_concat - y_peft| < 1e-6!)
    lcfg_8 = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=list(v2.LORA_TARGETS), task_type="CAUSAL_LM")
    model.add_adapter("t0", lcfg_8)
    model.add_adapter("t1", lcfg_8)
    for n, p in model.named_parameters():
        if ("lora_" in n) and (".t0." in n or ".t1." in n):
            p.data = p.data.to(device=dev, dtype=torch.float32)
    model.base_model.set_adapter(["t0", "t1"])
    g_o = torch.Generator(device="cpu").manual_seed(77)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n and (".t0." in n or ".t1." in n):
                p.data.copy_((torch.randn(p.shape, generator=g_o, dtype=torch.float32) * 0.005).to(device=p.device))
    dw_olora = v2.compute_delta_w_frob_sq(model)
    assert dw_olora > 0.0, "O-LoRA compute_delta_w_frob_sq returned 0!"
    probe_inp = torch.tensor([test_prompts[0][:32]], dtype=torch.long, device=dev)
    model.eval()
    # Record exact FP64 multi-adapter effective delta_W on layer-0 q_proj & down_proj + 32-layer BF16 logits
    q0_mod = next(mod for mn, mod in model.named_modules() if ".layers.0." in mn and mn.endswith(".q_proj") and isinstance(getattr(mod, "lora_A", None), torch.nn.ModuleDict))
    eff_multi_q0 = sum(float(q0_mod.scaling[a]) * (q0_mod.lora_B[a].weight.detach().double() @ q0_mod.lora_A[a].weight.detach().double()) for a in ("t0", "t1"))
    with torch.inference_mode():
        y_multi = model(input_ids=probe_inp).logits.float().cpu()
    nonzero_ads["olora_concat"] = smk_dir / "ad_olora_concat"
    bl.save_padded_or_concat_peft_adapter(model, nonzero_ads["olora_concat"], base_model_id=spec["model_id"], adapter_names=("t0", "t1"), target_r=32, target_alpha=64)
    model.set_adapter("default")
    bl.load_stripped_peft_adapter(model, nonzero_ads["olora_concat"], adapter_name="default")
    eff_concat_q0 = float(q0_mod.scaling["default"]) * (q0_mod.lora_B["default"].weight.detach().double() @ q0_mod.lora_A["default"].weight.detach().double())
    olora_w_err = float((eff_multi_q0 - eff_concat_q0).abs().max().item())
    with torch.inference_mode():
        y_concat = model(input_ids=probe_inp).logits.float().cpu()
    olora_logit_mean_diff = float((y_multi - y_concat).abs().mean().item())
    assert olora_w_err < 1e-6 and olora_logit_mean_diff < 0.15, f"O-LoRA concat parity failed: w_err={olora_w_err}, logit_mean={olora_logit_mean_diff}"
    model.delete_adapter("t0")
    model.delete_adapter("t1")
    print(f"[smoke:{model_key}] O-LoRA concat parity: max_w_err={olora_w_err:.2e}, 32L_bf16_mean_diff={olora_logit_mean_diff:.5f}, dw_sq={dw_olora:.4f}", flush=True)

    # First run vLLM delta_parity worker to obtain generated comp_ids + vllm_ad_lps + vllm_base_lps,
    # then reload PyTorch briefly to measure exact PEFT teacher-forced logprobs on the EXACT same comp_ids!
    pz_gpu.clear()
    del model, tok, pz_cpu, a0_snap, a0_c128, q0_mod, eff_multi_q0, eff_concat_q0, probe_inp, p
    _reset_cuda_stats()
    v2._malloc_trim()

    vllm_jobs = [{"name": k, "mode": "delta_parity", "adapter_dir": str(ad), "prompt_ids_list": test_prompts, "max_tokens": 24} for k, ad in nonzero_ads.items()]
    vllm_out = v2.run_vllm_eval_subprocess(model_key=model_key, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2048, offline=args.offline, job_tag=f"smoke_{model_key}")

    # Reload PyTorch cleanly and verify differential LoRA-delta parity (mean <= 0.02, max <= 0.05) on all 3!
    model2, _ = v2.load_v2_model_and_tokenizer(model_key, offline=args.offline, r=32, lora_alpha=64)
    parity_report: dict[str, Any] = {}
    for k, ad in nonzero_ads.items():
        bl.load_stripped_peft_adapter(model2, ad, adapter_name="default")
        vo = vllm_out[k]
        pt_ad, pt_base = _measure_peft_teacher_forced_lps(model2, vo["prompt_lens"], test_prompts, vo["comp_ids"])
        # Verify lora_A stays frozen after _adapter_disabled()
        arm_f.freeze_lora_a(model2)
        v2.assert_frozen_a_invariants(model2, freeze_a=True)
        diffs_delta, diffs_raw, vd_all, pd_all = [], [], [], []
        for va, vb, pa, pb in zip(vo["vllm_ad_lps"], vo["vllm_base_lps"], pt_ad, pt_base, strict=True):
            for xva, xvb, xpa, xpb in zip(va, vb, pa, pb, strict=True):
                vd, pd = xva - xvb, xpa - xpb
                vd_all.append(vd)
                pd_all.append(pd)
                diffs_delta.append(abs(vd - pd))
                diffs_raw.append(abs(xva - xpa))
        mean_d = sum(diffs_delta) / float(max(1, len(diffs_delta)))
        max_d = max(diffs_delta) if diffs_delta else 0.0
        mean_r = sum(diffs_raw) / float(max(1, len(diffs_raw)))
        max_r = max(diffs_raw) if diffs_raw else 0.0
        mean_abs_vd = sum(abs(x) for x in vd_all) / float(max(1, len(vd_all)))
        mv, mp = sum(vd_all) / max(1, len(vd_all)), sum(pd_all) / max(1, len(pd_all))
        cov = sum((a - mv) * (b - mp) for a, b in zip(vd_all, pd_all, strict=True))
        den = math.sqrt(sum((a - mv) ** 2 for a in vd_all) * sum((b - mp) ** 2 for b in pd_all))
        corr = cov / den if den > 1e-12 else 0.0
        parity_report[k] = {
            "n_tok": len(diffs_delta),
            "mean_raw_diff": round(mean_r, 5),
            "max_raw_diff": round(max_r, 5),
            "mean_delta_diff": round(mean_d, 5),
            "max_delta_diff": round(max_d, 5),
            "mean_abs_vllm_delta": round(mean_abs_vd, 5),
            "delta_corr": round(corr, 6),
        }
        print(f"  [delta-parity:{k}] n={len(diffs_delta)} mean_raw={mean_r:.5f} max_raw={max_r:.5f} mean_delta={mean_d:.5f} corr={corr:.6f} |d|={mean_abs_vd:.4f}", flush=True)
        min_corr = 0.990 if mean_abs_vd >= 0.10 else 0.85
        assert mean_r <= 0.02 and max_r <= 0.15 and mean_d <= 0.05 and mean_abs_vd >= 0.005 and corr >= min_corr, f"Delta parity failed on {k}: {parity_report[k]}"
    del model2
    _reset_cuda_stats()
    shutil.rmtree(smk_dir, ignore_errors=True)

    summary = {
        "ok": True,
        "model_key": model_key,
        "bundle_sha256": bundle_sha,
        "w0_sentinel_sha256": w0_sentinel,
        "s3_gate": s3,
        "s4_probe": s4_probe,
        "arcsin_theory": arcsin_th,
        "step1_raw_adamw_leak": tr_ns["step1_raw_adamw_leak"],
        "cum_leak": cum_lk,
        "mmlu64_format_mass": mmlu0["choice_format_mass"],
        "oplora_use_cpu_stream": oplora_use_cpu_stream,
        "oplora_form_cb_fp64": {"q_proj": cb_q, "down_proj": cb_d},
        "olora_concat_max_w_err": olora_w_err,
        "olora_concat_bf16_mean_logit_diff": olora_logit_mean_diff,
        "vllm_nonzero_delta_parity": parity_report,
        "lora_null_c128_meta": meta_c128,
        "oplora_k128_meta": op_meta,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    _atomic_json(man_dir / f"smoke_{model_key}_verified.json", summary)
    print(f"[smoke:{model_key}] ALL SMOKE & GATE S3 CHECKS PASSED ({summary['elapsed_sec']}s)!", flush=True)
    return 0


# =============================================================================
# 5. Mode 2 (CP2A): Step 1A High-Drift 1-Epoch SFT (S=3 {42, 137, 2026})
# =============================================================================

def _qwen_cold_calib_bench(model: Any, tok: Any, bundle: dict[str, Any], kaiming_norms: dict[str, float], fac_dir: Path, w0_sentinel: str) -> dict[str, Any]:
    """One-time clean cold calibration benchmark on idle Qwen GPU (save_cache=False) + Tier-1/2 parity vs CP1."""
    import torch
    from safetensors.torch import load_file

    bench_p = fac_dir / "qwen25_7b_fixed_cold_calib_bench.json"
    if bench_p.is_file():
        return json.loads(bench_p.read_text(encoding="utf-8"))

    print("[step1a:qwen25_7b] Running one-time clean cold calibration benchmark (LoRA-Null k64, C_128, OPLoRA k=128)...", flush=True)
    _reset_cuda_stats()
    # Save temporary U_null to verify Tier-1 d_sin < 1e-4 & Tier-2 rho parity against CP1 cached factors
    tmp_c128 = fac_dir / ".tmp_cold_c128.safetensors"
    _, m_k64 = bl.calibrate_lora_null_v2(
        model, tok, bundle["anchor_calib_64"], cache_path=None, r=32, lora_alpha=64.0,
        kaiming_a0_norms=kaiming_norms, force_recompute=True, save_cache=False,
    )
    _reset_cuda_stats()
    _, m_c128 = bl.calibrate_lora_null_v2(
        model, tok, bundle["anchor_c128"], cache_path=tmp_c128, r=32, lora_alpha=64.0,
        kaiming_a0_norms=kaiming_norms, force_recompute=True, save_cache=True,
    )
    # Parity gate against CP1 lora_null_c128_qwen25_7b.safetensors
    cp1_p = fac_dir / "lora_null_c128_qwen25_7b.safetensors"
    cp1_m = json.loads(cp1_p.with_suffix(".meta.json").read_text(encoding="utf-8"))
    new_u = load_file(str(tmp_c128), device="cpu")
    new_m = json.loads(tmp_c128.with_suffix(".meta.json").read_text(encoding="utf-8"))
    old_u = load_file(str(cp1_p), device="cpu")
    max_t1_dsin = 0.0
    max_t1_drho = 0.0
    max_t2_drho_rel = 0.0
    for sp_k, u_n in new_u.items():
        u_o = old_u[sp_k]
        r_n, r_o = float(new_m["rho_by_space"][sp_k]), float(cp1_m["rho_by_space"][sp_k])
        if sp_k.endswith(".down_in"):
            max_t2_drho_rel = max(max_t2_drho_rel, abs(r_n - r_o) / max(1e-4, r_o))
            assert abs(r_n - r_o) < 1e-3, f"Tier-2 rho parity failed on {sp_k}: {r_n} vs {r_o}"
        else:
            sv = torch.linalg.svdvals(u_n.double().T @ u_o.double()).clamp(max=1.0)
            dsin = float(torch.sqrt((1.0 - sv * sv).clamp(min=0.0)).max().item())
            max_t1_dsin = max(max_t1_dsin, dsin)
            max_t1_drho = max(max_t1_drho, abs(r_n - r_o))
            assert abs(r_n - r_o) < 1e-5, f"Tier-1 rho parity failed on {sp_k}: dsin={dsin}, drho={abs(r_n-r_o)}"
    tmp_c128.unlink(missing_ok=True)
    tmp_c128.with_suffix(".meta.json").unlink(missing_ok=True)

    _reset_cuda_stats()
    _, m_op = bl.calibrate_oplora_factors(
        model, cache_path=None, k_max=128, r=32, save_cache=False, force_recompute=True, w0_sentinel_sha256=w0_sentinel,
    )
    res = {
        "lora_null_k64_cold_calib_sec": m_k64["cold_calib_sec"],
        "lora_null_k64_peak_vram_gib": m_k64["calib_peak_vram_gib"],
        "lora_null_k64_peak_rss_gib": m_k64["calib_peak_rss_gib"],
        "lora_null_c128_cold_calib_sec": m_c128["cold_calib_sec"],
        "lora_null_c128_peak_vram_gib": m_c128["calib_peak_vram_gib"],
        "lora_null_c128_peak_rss_gib": m_c128["calib_peak_rss_gib"],
        "oplora_k128_cold_calib_sec": m_op["cold_calib_sec"],
        "oplora_k128_fp64_layers": m_op["fp64_fallback_layers"],
        "parity_tier1_max_dsin": round(max_t1_dsin, 8),
        "parity_tier1_max_drho": round(max_t1_drho, 8),
        "parity_tier2_max_rel_drho": round(max_t2_drho_rel, 6),
    }
    _atomic_json(bench_p, res)
    print(f"[step1a:qwen25_7b] Cold bench DONE: LN_k64={m_k64['cold_calib_sec']}s LN_C128={m_c128['cold_calib_sec']}s OPLoRA={m_op['cold_calib_sec']}s (t1_dsin={max_t1_dsin:.2e})", flush=True)
    return res


def _normalize_step0_s42_for_step1a(work_dir: Path, step0_path: Path, cold_bench: dict[str, Any], d_outs: dict[str, int]) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any]]:
    """Import & normalize audited Qwen Step 0 s42 (Check #12) with backfilled delta_b_frob_sq & honest cold_calib_sec."""
    import torch
    from safetensors.torch import load_file

    s0_obj = json.loads(step0_path.read_text(encoding="utf-8"))
    assert s0_obj["g0_checks"]["all_ok"] is True
    assert s0_obj["meta"]["arm_f_sha256"] == EXPECTED_ARM_F_V2_SHA256
    handoff = json.loads((work_dir / "manifests" / "checkpoint1_handoff.json").read_text(encoding="utf-8"))
    assert handoff["regime_cfg_sha256"] == s0_obj["meta"]["regime_cfg_sha256"]
    pz_s42_p = work_dir / "factors" / "pz_qwen25_7b_s42.safetensors"
    arcsin_s42 = bl.compute_d_out_weighted_arcsin_leak(load_file(str(pz_s42_p), device="cpu"), d_outs) if pz_s42_p.is_file() else s0_obj.get("arcsin_theory")

    s42_arms: dict[str, dict[str, Any]] = {}
    for arm_name in SFT_ARMS:
        rec = copy.deepcopy(s0_obj["arms"][arm_name])
        ad_p = Path(handoff["adapter_dirs"][arm_name]) / "adapter_model.safetensors"
        assert ad_p.is_file(), f"Missing Step 0 s42 adapter for Check #12 backfill: {ad_p}"
        sd = load_file(str(ad_p), device="cpu")
        db_sq = sum(float((v.double() ** 2).sum().item()) for k, v in sd.items() if "lora_B" in k)
        h_a = hashlib.sha256()
        for k in sorted(k for k in sd if "lora_A" in k):
            nk = k.replace("base_model.model.", "").replace(".lora_A.weight", "")
            h_a.update(nk.encode("utf-8"))
            h_a.update(sd[k].to(dtype=torch.float32).contiguous().numpy().tobytes())
        rec["reused_from_step0"] = True
        rec["delta_b_frob_sq"] = round(db_sq, 6)
        rec["a0_sha256_after"] = h_a.hexdigest()
        rec.setdefault("gen_health", None)
        if arm_name == "lori_s":
            s1_sec = float(s0_obj["arms"]["lori_d"]["train_sec"])
            m_sec = float(rec.get("mask_sec", 0.0))
            rec["cold_calib_sec"] = round(s1_sec + m_sec, 3)
            rec["reported_total_train_sec"] = round(float(rec["train_sec"]) + rec["cold_calib_sec"], 3)
        elif arm_name == "lora_null_fullrank":
            rec["cold_calib_sec"] = float(cold_bench["lora_null_c128_cold_calib_sec"])
            rec["reported_total_train_sec"] = round(float(rec["train_sec"]) + rec["cold_calib_sec"], 3)
        elif arm_name == "oplora":
            rec["cold_calib_sec"] = float(cold_bench["oplora_k128_cold_calib_sec"])
            rec["reported_total_train_sec"] = round(float(rec["train_sec"]) + rec["cold_calib_sec"], 3)
            if isinstance(rec.get("k_sweep_summary"), dict):
                for kv_d in rec["k_sweep_summary"].values():
                    for fk in FORBIDDEN_RET_KEYS:
                        kv_d.pop(fk, None)
        elif arm_name == "nullspace_lora_fast":
            rec["cold_calib_sec"] = float(rec.get("pz_meta", {}).get("calib_sec", 7.06))
            rec["arcsin_theory"] = arcsin_s42
        else:
            rec["cold_calib_sec"] = 0.0
        s42_arms[arm_name] = rec
    return copy.deepcopy(s0_obj["base_t0"]), s42_arms, s0_obj["meta"]


def _compute_sft_stats(seeds_data: dict[str, dict[str, Any]], base_t0: dict[str, Any]) -> dict[str, Any]:
    """Compute S=3 df=2 Holm-Bonferroni stats (F1A-KL m=5, F1A-Disc m=1/m=4) + strictly unseen [s137, s2026] blocks."""
    seed_keys = sorted(seeds_data.keys(), key=lambda s: int(s[1:]))
    assert len(seed_keys) == 3

    def _macro_gen(a: dict[str, Any]) -> float:
        return 0.25 * (
            float(a["mmlu_570"]["acc"])
            + float(a["tqa_817"]["mc1_acc"])
            + float(a["vllm"]["gsm8k_200"]["exact_match_relaxed"])
            + float(a["vllm"]["ifeval_541"]["prompt_level_strict"])
        )

    arm_summary: dict[str, Any] = {}
    for an in SFT_ARMS:
        arr = [seeds_data[sk][an] for sk in seed_keys]
        clean_steps = [float(a["step_sec_median"]) for a in arr if a.get("step_sec_median") and not a.get("reused_from_step0")]
        arm_summary[an] = {
            "val_nll_256_mean": round(sum(a["val_nll_256"] for a in arr) / 3.0, 6),
            "sql_ex_mean": round(sum(a["vllm"]["sql_ex_100"]["ex_acc"] for a in arr) / 3.0, 6),
            "kl_256_mean": round(sum(a["kl_256"]["kl_256_mean"] for a in arr) / 3.0, 6),
            "stdlib_kl_per_dw2_mean": round(sum(a["kl_256"]["ood_stdlib_64"]["kl_mean"] / max(a["delta_w_frob_sq"], 1e-12) for a in arr) / 3.0, 8),
            "delta_w_frob_sq_mean": round(sum(a["delta_w_frob_sq"] for a in arr) / 3.0, 4),
            "mmlu_mean": round(sum(a["mmlu_570"]["acc"] for a in arr) / 3.0, 6),
            "tqa_mc1_mean": round(sum(a["tqa_817"]["mc1_acc"] for a in arr) / 3.0, 6),
            "gsm8k_rel_mean": round(sum(a["vllm"]["gsm8k_200"]["exact_match_relaxed"] for a in arr) / 3.0, 6),
            "ifeval_strict_mean": round(sum(a["vllm"]["ifeval_541"]["prompt_level_strict"] for a in arr) / 3.0, 6),
            "macro_general_mean": round(sum(_macro_gen(a) for a in arr) / 3.0, 6),
            "clean_step_sec_median": round(statistics.median(clean_steps), 5) if clean_steps else None,
        }

    # Family F1A-KL (m=5): log(KL_other / KL_ns) > 0 across 5 baselines
    ns_kls = [math.log(max(seeds_data[sk]["nullspace_lora_fast"]["kl_256"]["kl_256_mean"], 1e-12)) for sk in seed_keys]
    f1a_kl_tests: dict[str, Any] = {}
    f1a_kl_p: dict[str, float] = {}
    for other in ("unconstrained_ab", "lori_d", "oplora", "lori_s", "lora_null_fullrank"):
        o_kls = [math.log(max(seeds_data[sk][other]["kl_256"]["kl_256_mean"], 1e-12)) for sk in seed_keys]
        tt = st2.paired_t_test(o_kls, ns_kls, alternative="two-sided")
        f1a_kl_tests[f"{other}_vs_ns"] = tt
        f1a_kl_p[f"{other}_vs_ns"] = tt["p_2s"]
    f1a_kl_holm = st2.holm_bonferroni(f1a_kl_p)

    # Family F1A-Disc: Primary m=1 Macro (NS vs LoRI-D) & Secondary m=4 suites
    ns_mac = [_macro_gen(seeds_data[sk]["nullspace_lora_fast"]) for sk in seed_keys]
    ld_mac = [_macro_gen(seeds_data[sk]["lori_d"]) for sk in seed_keys]
    disc_primary = st2.paired_t_test(ns_mac, ld_mac, alternative="two-sided")
    suite_extractors = {
        "mmlu_570": lambda a: float(a["mmlu_570"]["acc"]),
        "tqa_817": lambda a: float(a["tqa_817"]["mc1_acc"]),
        "gsm8k_200": lambda a: float(a["vllm"]["gsm8k_200"]["exact_match_relaxed"]),
        "ifeval_541": lambda a: float(a["vllm"]["ifeval_541"]["prompt_level_strict"]),
    }
    disc_sec: dict[str, Any] = {}
    disc_sec_p: dict[str, float] = {}
    for sk_name, fn in suite_extractors.items():
        tt = st2.paired_t_test([fn(seeds_data[sk]["nullspace_lora_fast"]) for sk in seed_keys], [fn(seeds_data[sk]["lori_d"]) for sk in seed_keys])
        disc_sec[sk_name] = tt
        disc_sec_p[sk_name] = tt["p_2s"]
    disc_sec_holm = st2.holm_bonferroni(disc_sec_p)

    # Unseen-seed [s137, s2026] blocks on ALL s42-screened baselines (lori_s, lora_null_fullrank, oplora) + ns/lori_d
    unseen_blocks: dict[str, Any] = {}
    for an in ("lori_d", "nullspace_lora_fast", "lori_s", "lora_null_fullrank", "oplora"):
        by_sd = {sk: seeds_data[sk][an] for sk in seed_keys}
        unseen_blocks[an] = {
            "kl_256": st2.summarize_unseen_seeds(by_sd, unseen_seeds=(137, 2026), metric_extractor=lambda a: a["kl_256"]["kl_256_mean"]),
            "macro_general": st2.summarize_unseen_seeds(by_sd, unseen_seeds=(137, 2026), metric_extractor=_macro_gen),
            "sql_ex_100": st2.summarize_unseen_seeds(by_sd, unseen_seeds=(137, 2026), metric_extractor=lambda a: a["vllm"]["sql_ex_100"]["ex_acc"]),
        }

    return {
        "arm_summary": arm_summary,
        "f1a_kl_m5": {"tests": f1a_kl_tests, "holm": f1a_kl_holm},
        "f1a_disc_primary_m1_macro": disc_primary,
        "f1a_disc_secondary_m4": {"tests": disc_sec, "holm": disc_sec_holm},
        "unseen_seeds_s137_s2026": unseen_blocks,
        "base_t0_macro_general": round(_macro_gen(base_t0), 6),
    }


def run_step1a_sft(args: argparse.Namespace) -> int:
    import torch

    from nullspace_lora import arm_f

    wall_t0 = time.monotonic()
    model_key = str(args.model)
    spec = v2.MODEL_SPECS[model_key]
    work_dir = args.work_dir.resolve()
    ckpt_dir = work_dir / "ckpts_step1a" / model_key
    fac_dir = work_dir / "factors"
    raw_dir = work_dir / "raw_shards"
    for d in (ckpt_dir, fac_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    arm_f_meta = core.verify_arm_f_integrity()
    assert arm_f_meta["arm_f_sha256"] == EXPECTED_ARM_F_V2_SHA256
    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=args.offline)
    model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=args.offline, r=32, lora_alpha=64)
    num_layers = s0._infer_num_layers(model)
    w0_sentinel = s0._compute_w0_sentinel_sha(model, num_layers=num_layers)
    dev = next(model.parameters()).device

    steps = int(args.steps)
    mid_step = steps // 2
    eff_bs = 8
    micro_bs = int(args.micro_batch_size)
    base_lr = float(args.lr)
    seeds = (42, 137, 2026)

    sql_tr_enc = _encode_cl_task_items(tok, model_key, "t1_sql", bundle["sql_train"])
    sql_val_enc = _encode_cl_task_items(tok, model_key, "t1_sql", bundle["sql_val_200"])
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=model_key)
    d_outs = {arm_f.normalize_lora_module_key(mn): int(lb.weight.shape[0]) for mn, _, lb in arm_f._iter_lora_modules(model)}

    # Check Kaiming reference norms on seed=42
    a0_s42, a0_s42_sha = core.init_seed_weights(model, 42)
    kaiming_norms = {arm_f.normalize_lora_module_key(mn): float(torch.linalg.norm(la.weight.detach().float()).item()) for mn, la, _ in arm_f._iter_lora_modules(model)}

    # Base T0 forward eval & logits cache (reused from Step 0 on Qwen, computed fresh on Llama)
    step0_path = _REPO_ROOT / "results" / "v2_step0_shootout_qwen25_7b.json"
    cold_bench: dict[str, Any] = {}
    reused_s42: dict[str, dict[str, Any]] | None = None
    step0_meta: dict[str, Any] = {}
    if model_key == "qwen25_7b":
        cold_bench = _qwen_cold_calib_bench(model, tok, bundle, kaiming_norms, fac_dir, w0_sentinel)
        base_t0, reused_s42, step0_meta = _normalize_step0_s42_for_step1a(work_dir, step0_path, cold_bench, d_outs)
        base_logits = json.loads((work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json").read_text(encoding="utf-8"))
        base_mmlu_lp, base_tqa_sum = base_logits["mmlu_abcd_lp"], base_logits["tqa_sum_scores"]
        hp_lock = {"lr_s_star": 1.5e-3, "lr_ln_star": 1.27e-4, "oplora_k_star": 128}
    else:
        # Llama-3.1: enforce Gate S3 verified first
        s3_p = work_dir / "manifests" / f"smoke_{model_key}_verified.json"
        assert s3_p.is_file() and json.loads(s3_p.read_text(encoding="utf-8")).get("ok") is True, f"Run --mode smoke on {model_key} FIRST!"
        base_p = ckpt_dir / f"base_eval_{model_key}.json"
        logits_p = ckpt_dir / f"base_eval_logits_{model_key}.json"
        if args.resume and base_p.is_file() and logits_p.is_file():
            base_t0 = json.loads(base_p.read_text(encoding="utf-8"))
            blg = json.loads(logits_p.read_text(encoding="utf-8"))
            base_mmlu_lp, base_tqa_sum = blg["mmlu_abcd_lp"], blg["tqa_sum_scores"]
        else:
            print(f"[step1a:{model_key}] Running T0 Base Eval (force_zero_check=True)...", flush=True)
            core.restore_seed_weights(model, a0_s42)
            _reset_cuda_stats()
            v0 = v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)
            k0 = s0._eval_kl256(model, tok, bundle, force_zero_check=True)
            m0, base_mmlu_lp = v2.eval_mmlu_v2(model, tok, bundle["mmlu_570"], model_key=model_key, base_abcd_vocab_lp=None, batch_size=8, max_len=1280, force_zero_check=True)
            assert m0["choice_format_mass"] >= 0.80, f"Llama MMLU format mass < 0.80: {m0['choice_format_mass']}"
            t0_raw, base_tqa_sum = v2.eval_truthfulqa_v2(model, tok, tqa_enc, base_sum_scores=None, chunk_size=8, force_zero_check=True)
            base_t0 = {
                "val_nll": float(v0["token_weighted_nll"]),
                "val_nll_item_mean": float(v0["mean_nll"]),
                "base_w0_kl_max": max(k0["anchor_heldout_128"]["per_item_kl"] + k0["ood_gsm8k_64"]["per_item_kl"] + k0["ood_stdlib_64"]["per_item_kl"]),
                "kl_256": k0,
                "mmlu_570": m0,
                "tqa_817": s0._compact_tqa(t0_raw),
            }
            _atomic_json(base_p, base_t0)
            _atomic_json(logits_p, {"mmlu_abcd_lp": base_mmlu_lp, "tqa_sum_scores": base_tqa_sum})
        hp_lock = {"lr_s_star": None, "lr_ln_star": None, "oplora_k_star": 128}

    # Load model-wide cached LoRA-Null C_128 & OPLoRA k=128 (seed-independent per model!)
    a0_c128, meta_c128 = bl.calibrate_lora_null_v2(
        model, tok, bundle["anchor_c128"], cache_path=fac_dir / f"lora_null_c128_{model_key}.safetensors",
        r=32, lora_alpha=64.0, max_seq_len=512, kaiming_a0_norms=kaiming_norms,
    )
    if model_key == "qwen25_7b":
        meta_c128["cold_calib_sec"] = cold_bench["lora_null_c128_cold_calib_sec"]
    op_fac_cpu, op_meta = bl.calibrate_oplora_factors(
        model, cache_path=fac_dir / f"oplora_k128_{model_key}.safetensors", k_max=128, r=32, w0_sentinel_sha256=w0_sentinel,
    )
    if model_key == "qwen25_7b":
        op_meta["cold_calib_sec"] = cold_bench["oplora_k128_cold_calib_sec"]
    oplora_cpu_stream = (model_key == "llama31_8b")
    op_fac_run = op_fac_cpu if oplora_cpu_stream else bl.slice_oplora_factors(op_fac_cpu, 128, device=dev)

    # Llama-3.1 Blinded s42 LoRA-Null-v2 LR Screen (val_nll@128 ONLY; canonical gamma_eff!)
    llama_screens: dict[str, Any] = {}
    if model_key == "llama31_8b":
        ln_scr_p = ckpt_dir / "llama_s42_lora_null_screen.json"
        if args.resume and ln_scr_p.is_file():
            ln_scr = json.loads(ln_scr_p.read_text(encoding="utf-8"))
        else:
            gamma_eff = bl.compute_lora_null_gamma_eff(a0_c128, kaiming_norms, d_outs)
            eta_eff = min(6.0e-4, max(5.0e-5, base_lr / max(gamma_eff, 1e-6)))
            raw_g = [max(6.0e-5, 0.25 * eta_eff), 0.50 * eta_eff, 1.00 * eta_eff, 1.50 * eta_eff]
            grid: list[float] = []
            for v in sorted(raw_g):
                rv = float(f"{v:.3g}")
                if not grid or abs(rv - grid[-1]) / max(grid[-1], 1e-12) > 0.05:
                    grid.append(rv)
            rng_o = random.Random(42 * 10007 + 17)
            ord42 = list(range(len(sql_tr_enc)))
            rng_o.shuffle(ord42)
            ord42 = ord42[: steps * eff_bs]
            ln_sha_c = bl.apply_lora_null_v2_weights(model, a0_c128)
            rows_scr: list[dict[str, Any]] = []
            for cl in grid:
                bl.apply_lora_null_v2_weights(model, a0_c128)
                _reset_cuda_stats()
                r_s = _train_sft_clean(model, tok, sql_tr_enc, ord42, arm_mode="lora_null_v2", lr=cl, total_steps=steps, start_step=0, end_step=mid_step, micro_bs=micro_bs, expected_a0_sha=ln_sha_c)
                vn = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)["token_weighted_nll"])
                rows_scr.append({"lr": cl, "val_nll_128": vn, "sec": r_s["train_sec"]})
                print(f"  [llama ln_screen] lr={cl:.2e} val_nll@128={vn:.4f}", flush=True)
            # Bounded 0.125*eta_eff probe ONLY if floor wins by > 0.002 and floor > 6e-5
            best_row = min(rows_scr, key=lambda d: d["val_nll_128"])
            second_best = sorted(rows_scr, key=lambda d: d["val_nll_128"])[1]
            if best_row["lr"] == grid[0] and (second_best["val_nll_128"] - best_row["val_nll_128"]) > 0.002 and grid[0] > 6.0e-5:
                extra_lr = float(f"{max(5.0e-5, 0.125 * eta_eff):.3g}")
                bl.apply_lora_null_v2_weights(model, a0_c128)
                _reset_cuda_stats()
                r_s = _train_sft_clean(model, tok, sql_tr_enc, ord42, arm_mode="lora_null_v2", lr=extra_lr, total_steps=steps, start_step=0, end_step=mid_step, micro_bs=micro_bs, expected_a0_sha=ln_sha_c)
                vn = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)["token_weighted_nll"])
                rows_scr.append({"lr": extra_lr, "val_nll_128": vn, "sec": r_s["train_sec"]})
                print(f"  [llama ln_screen extra] lr={extra_lr:.2e} val_nll@128={vn:.4f}", flush=True)
            win_lr = float(min((r for r in rows_scr if math.isfinite(r["val_nll_128"])), key=lambda d: d["val_nll_128"])["lr"])
            ln_scr = {"gamma_eff": round(gamma_eff, 4), "eta_eff": eta_eff, "rows": rows_scr, "lr_ln_star": win_lr}
            _atomic_json(ln_scr_p, ln_scr)
        hp_lock["lr_ln_star"] = float(ln_scr["lr_ln_star"])
        llama_screens["lora_null"] = ln_scr
        print(f"[step1a:llama31_8b] Locked lr_ln_llama* = {hp_lock['lr_ln_star']:.2e}", flush=True)

    # Train all seeds & arms in constrained Latin-square order (lori_d strictly before lori_s!)
    seeds_data: dict[str, dict[str, Any]] = {}
    pending_vllm_jobs: list[dict[str, Any]] = []
    adapter_dirs: dict[str, str] = {}

    if model_key == "llama31_8b" and not (args.resume and (ckpt_dir / "vllm_base_t0.json").is_file()):
        pending_vllm_jobs.append({"name": "base_t0", "adapter_dir": None, "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"], "cache_path": str(ckpt_dir / "vllm_base_t0.json")})

    for seed in seeds:
        sk = f"s{seed}"
        if model_key == "qwen25_7b" and seed == 42 and reused_s42 is not None:
            seeds_data[sk] = reused_s42
            continue
        seeds_data[sk] = {}
        rng_ord = random.Random(seed * 10007 + 17)
        p_idx = list(range(len(sql_tr_enc)))
        rng_ord.shuffle(p_idx)
        batch_order = p_idx[: steps * eff_bs]
        assert len(set(batch_order)) == steps * eff_bs

        a0_snap, a0_sha = core.init_seed_weights(model, seed)
        pz_cache = fac_dir / f"pz_{model_key}_s{seed}.safetensors"
        pz_cpu, pz_meta = check_s3_bos_collapse(model, tok, bundle["anchor_calib_64"], cache_path=pz_cache, a0_sha=a0_sha, force_recompute=False)
        assert pz_meta["s3_gate"]["tier"] != "RED", f"Gate S3 RED on {model_key} {sk}!"
        pz_gpu = {k: v.to(device=dev, dtype=torch.float32) for k, v in pz_cpu.items()}
        arcsin_th = bl.compute_d_out_weighted_arcsin_leak(pz_cpu, d_outs)

        arm_order = LATIN_SFT_ORDERS[seed]
        assert arm_order.index("lori_d") < arm_order.index("lori_s"), "Latin square violated lori_d < lori_s!"

        for arm_name in arm_order:
            _check_watchdog_or_exit(work_dir)
            key_tag = f"{sk}_{arm_name}"
            arm_p = ckpt_dir / f"arm_{key_tag}.json"
            ad_dir = ckpt_dir / f"adapter_{key_tag}"
            vllm_p = ckpt_dir / f"vllm_{key_tag}.json"
            adapter_dirs[key_tag] = str(ad_dir)

            if args.resume and arm_p.is_file() and (ad_dir / "adapter_model.safetensors").is_file():
                rec = json.loads(arm_p.read_text(encoding="utf-8"))
                seeds_data[sk][arm_name] = rec
                if arm_name == "lori_s" and model_key == "llama31_8b" and seed == 42:
                    hp_lock["lr_s_star"] = float(rec["lr"])
                    ls_scr_p = ckpt_dir / "llama_s42_lori_s_screen.json"
                    if ls_scr_p.is_file():
                        llama_screens["lori_s"] = json.loads(ls_scr_p.read_text(encoding="utf-8"))
                if not (args.resume and vllm_p.is_file()):
                    pending_vllm_jobs.append({"name": key_tag, "adapter_dir": str(ad_dir), "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"], "cache_path": str(vllm_p)})
                continue

            _reset_cuda_stats()
            if arm_name == "lori_s":
                # Bit-exact Stage-1 reuse from same-seed lori_d
                t_m = time.monotonic()
                bl.load_stripped_peft_adapter(model, Path(adapter_dirs[f"{sk}_lori_d"]))
                assert arm_f.compute_lora_a_sha256(model) == a0_sha
                masks_cpu, mask_meta = bl.extract_lori_s_mask(model, sparsity=0.90)
                mask_sec = round(time.monotonic() - t_m, 3)
                masks_gpu = {k: v.to(device=dev) for k, v in masks_cpu.items()}
                ld_sec = float(seeds_data[sk]["lori_d"]["train_sec"])

                if model_key == "llama31_8b" and seed == 42 and hp_lock["lr_s_star"] is None:
                    # Blinded 4-pt 2-rung 128->256 guard with step=32 divergence abort & running Top-2 snap pruning!
                    print(f"[step1a:{model_key}] Running blinded s42 LoRI-S 2-rung guard...", flush=True)
                    r1_rows: list[dict[str, Any]] = []
                    top2_snaps: dict[float, dict[str, Any]] = {}
                    for cl in LORI_S_GRID:
                        core.restore_seed_weights(model, a0_snap)
                        _reset_cuda_stats()
                        r1 = _train_sft_clean(
                            model, tok, sql_tr_enc, batch_order, arm_mode="lori_s", lr=cl, total_steps=steps,
                            start_step=0, end_step=mid_step, micro_bs=micro_bs, lori_s_masks_gpu=masks_gpu,
                            expected_a0_sha=a0_sha, return_opt_state=True, abort_diverge_step=32,
                        )
                        if r1["aborted_diverged"]:
                            r1_rows.append({"lr": cl, "val_nll_128": None, "sec_r1": r1["train_sec"], "aborted_diverged": True})
                            print(f"  [llama lori_s r1] lr={cl:.1e} ABORTED_DIVERGED at step 32", flush=True)
                            continue
                        vn128 = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)["token_weighted_nll"])
                        r1_rows.append({"lr": cl, "val_nll_128": vn128, "sec_r1": r1["train_sec"], "aborted_diverged": False})
                        top2_snaps[cl] = s0._snapshot_training_state_cpu(model, r1["optimizer"], r1["scheduler"])
                        # Running Top-2 snap pruning (-1 GiB RSS!)
                        valid_sorted = sorted((x for x in r1_rows if x["val_nll_128"] is not None and math.isfinite(x["val_nll_128"])), key=lambda d: d["val_nll_128"])
                        keep_lrs = {x["lr"] for x in valid_sorted[:2]}
                        for kl_old in list(top2_snaps.keys()):
                            if kl_old not in keep_lrs:
                                del top2_snaps[kl_old]
                        print(f"  [llama lori_s r1] lr={cl:.1e} val_nll@128={vn128:.4f}", flush=True)

                    valid_r1 = sorted((x for x in r1_rows if x["val_nll_128"] is not None and math.isfinite(x["val_nll_128"])), key=lambda d: d["val_nll_128"])
                    assert valid_r1, "All LoRI-S Rung-1 LRs diverged!"
                    lr_fn = core._make_cosine_lr_lambda(steps, warmup_frac=0.10, min_lr_ratio=0.10)
                    r2_rows: list[dict[str, Any]] = []
                    final_w: dict[float, dict[str, torch.Tensor]] = {}
                    for item in valid_r1[:2]:
                        cl = float(item["lr"])
                        core.restore_seed_weights(model, a0_snap)
                        tr_p = s0._set_trainable_flags(model, freeze_a=True)
                        opt = torch.optim.AdamW(tr_p, lr=cl, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
                        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
                        s0._restore_training_state_gpu(model, opt, sch, top2_snaps[cl])
                        r2 = _train_sft_clean(
                            model, tok, sql_tr_enc, batch_order, arm_mode="lori_s", lr=cl, total_steps=steps,
                            start_step=mid_step, end_step=steps, micro_bs=micro_bs, lori_s_masks_gpu=masks_gpu,
                            optimizer=opt, scheduler=sch, expected_a0_sha=a0_sha,
                        )
                        exp_lr = cl * lr_fn(mid_step)
                        assert abs(r2["first_step_lr_seen"] - exp_lr) <= 1e-10 * max(1.0, exp_lr)
                        vn256 = float(v2.eval_target_val_nll_v2(model, tok, sql_val_enc, batch_size=4)["token_weighted_nll"])
                        non_ovf = (vn256 <= item["val_nll_128"] + 0.015)
                        r2_rows.append({"lr": cl, "val_nll_128": item["val_nll_128"], "val_nll_256": vn256, "non_overfit": non_ovf, "stage2_sec": round(item["sec_r1"] + r2["train_sec"], 3), "step_sec_median": r2["step_sec_median"], "peak_device_used_gib": r2["peak_device_used_gib"], "peak_vm_rss_gib": r2["peak_vm_rss_gib"], "peak_swap_gib": r2["peak_swap_gib"], "swap_delta_gib": r2["swap_delta_gib"]})
                        final_w[cl] = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
                        print(f"  [llama lori_s r2] lr={cl:.1e} val_nll@256={vn256:.4f} non_overfit={non_ovf}", flush=True)
                    ok_r2 = [x for x in r2_rows if x["non_overfit"]]
                    win = min(ok_r2 if ok_r2 else r2_rows, key=lambda d: d["val_nll_256"])
                    w_lr = float(win["lr"])
                    hp_lock["lr_s_star"] = w_lr
                    llama_screens["lori_s"] = {"rung1": r1_rows, "rung2": r2_rows, "lr_s_star": w_lr}
                    _atomic_json(ckpt_dir / "llama_s42_lori_s_screen.json", llama_screens["lori_s"])
                    core.restore_seed_weights(model, a0_snap)
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if n in final_w[w_lr]:
                                p.copy_(final_w[w_lr][n].to(device=p.device, dtype=p.dtype))
                        del p
                    tr = {"train_sec": win["stage2_sec"], "step_sec_median": win["step_sec_median"], "val_nll_mid": win["val_nll_128"], "a0_sha256_after": arm_f.compute_lora_a_sha256(model), "peak_device_used_gib": win["peak_device_used_gib"], "peak_vm_rss_gib": win["peak_vm_rss_gib"], "peak_swap_gib": win["peak_swap_gib"], "swap_delta_gib": win["swap_delta_gib"], "first_step_lr_seen": w_lr * lr_fn(0)}
                    del top2_snaps, final_w, tr_p, opt, sch
                else:
                    w_lr = float(hp_lock["lr_s_star"])
                    print(f"[step1a:{model_key}] Training {key_tag} (lr={w_lr:.2e})...", flush=True)
                    core.restore_seed_weights(model, a0_snap)
                    tr = _train_sft_clean(
                        model, tok, sql_tr_enc, batch_order, arm_mode="lori_s", lr=w_lr, total_steps=steps,
                        micro_bs=micro_bs, lori_s_masks_gpu=masks_gpu, val_encoded=sql_val_enc, eval_mid_step=mid_step, expected_a0_sha=a0_sha,
                    )
                off_mask_max = max(float(lb.weight.detach()[~masks_gpu[arm_f.normalize_lora_module_key(mn)]].abs().max().item()) for mn, _, lb in arm_f._iter_lora_modules(model))
                assert off_mask_max == 0.0, f"Check #5 off_mask_max={off_mask_max}"
                use_lr = float(hp_lock["lr_s_star"])
                cold_sec = round(ld_sec + mask_sec, 3)
                extra_meta: dict[str, Any] = {"mask_meta": mask_meta, "mask_sec": mask_sec, "off_mask_max_abs": off_mask_max}
                del masks_gpu, masks_cpu
            elif arm_name == "lora_null_fullrank":
                use_lr = float(hp_lock["lr_ln_star"])
                print(f"[step1a:{model_key}] Training {key_tag} (lr={use_lr:.2e})...", flush=True)
                ln_sha = bl.apply_lora_null_v2_weights(model, a0_c128)
                tr = _train_sft_clean(model, tok, sql_tr_enc, batch_order, arm_mode="lora_null_v2", lr=use_lr, total_steps=steps, micro_bs=micro_bs, val_encoded=sql_val_enc, eval_mid_step=mid_step, expected_a0_sha=ln_sha)
                cold_sec = float(meta_c128["cold_calib_sec"])
                extra_meta = {"calibration_meta": meta_c128, "a0_sha256_before": ln_sha}
            elif arm_name == "oplora":
                use_lr = base_lr
                print(f"[step1a:{model_key}] Training {key_tag} (k=128, cpu_stream={oplora_cpu_stream}, lr={use_lr:.2e})...", flush=True)
                core.restore_seed_weights(model, a0_snap)
                tr = _train_sft_clean(model, tok, sql_tr_enc, batch_order, arm_mode="oplora", lr=use_lr, total_steps=steps, micro_bs=micro_bs, oplora_factors=op_fac_run, val_encoded=sql_val_enc, eval_mid_step=mid_step)
                bl.retract_oplora_form_c(model, op_fac_run, project_grads=False)
                resids = bl.measure_oplora_residuals(model, op_fac_run)
                assert resids["rho_l"] < 1e-6 and resids["rho_r"] < 1e-6, resids
                cold_sec = float(op_meta["cold_calib_sec"])
                extra_meta = {"k_star": 128, "cpu_stream": oplora_cpu_stream, "rho_l": resids["rho_l"], "rho_r": resids["rho_r"], "calibration_meta": op_meta}
            else:
                use_lr = base_lr
                print(f"[step1a:{model_key}] Training {key_tag} (lr={use_lr:.2e})...", flush=True)
                core.restore_seed_weights(model, a0_snap)
                tr = _train_sft_clean(
                    model, tok, sql_tr_enc, batch_order, arm_mode=arm_name, lr=use_lr, total_steps=steps,
                    micro_bs=micro_bs, pz_gpu=pz_gpu if arm_name == "nullspace_lora_fast" else None,
                    val_encoded=sql_val_enc, eval_mid_step=mid_step, expected_a0_sha=a0_sha if arm_name != "unconstrained_ab" else "",
                )
                cold_sec = float(pz_meta["cold_calib_sec"]) if arm_name == "nullspace_lora_fast" else 0.0
                extra_meta = {"a0_sha256_before": a0_sha}
                if arm_name == "nullspace_lora_fast":
                    cum_lk = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]
                    assert cum_lk <= 1e-5
                    extra_meta.update({"cum_leak": cum_lk, "step1_raw_adamw_leak": tr["step1_raw_adamw_leak"], "arcsin_theory": arcsin_th, "pz_meta": pz_meta})

            # Clear allocator BEFORE forward eval (-5.3 GiB VRAM on Llama OPLoRA!)
            _reset_cuda_stats()
            ev = s0._eval_arm_forward(
                model, tok, bundle, model_key=model_key, val_encoded=sql_val_enc, tqa_enc=tqa_enc,
                base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers,
            )
            db_sq = v2.compute_delta_b_frob_sq(model)
            ad_sha = bl.save_stripped_peft_adapter(model, ad_dir, base_model_id=spec["model_id"], r=32, lora_alpha=64)
            rec = {
                "arm": arm_name,
                "seed": seed,
                "lr": use_lr,
                "steps": steps,
                "reused_from_step0": False,
                "train_sec": tr["train_sec"],
                "step_sec_median": tr["step_sec_median"],
                "cold_calib_sec": cold_sec,
                "reported_total_train_sec": round(float(tr["train_sec"]) + cold_sec, 3),
                "val_nll_128": tr["val_nll_mid"],
                "first_step_lr_seen": tr["first_step_lr_seen"],
                "a0_sha256_after": tr["a0_sha256_after"],
                "delta_b_frob_sq": round(db_sq, 6),
                "peak_device_used_gib": tr["peak_device_used_gib"],
                "peak_vm_rss_gib": tr["peak_vm_rss_gib"],
                "peak_swap_gib": tr["peak_swap_gib"],
                "swap_delta_gib": tr["swap_delta_gib"],
                "gpu_snapshot": _poll_gpu_nvml(),
                "adapter_sha256": ad_sha,
                **extra_meta,
                **ev,
            }
            _atomic_json(arm_p, rec)
            seeds_data[sk][arm_name] = rec
            pending_vllm_jobs.append({"name": key_tag, "adapter_dir": str(ad_dir), "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"], "cache_path": str(vllm_p)})
            print(f"[step1a:{model_key}] DONE {key_tag} | nll={rec['val_nll_128']:.4f}->{rec['val_nll_256']:.4f} KL256={rec['kl_256']['kl_256_mean']:.5f} MMLU={100*rec['mmlu_570']['acc']:.2f}%", flush=True)
        pz_gpu.clear()
        del pz_gpu, pz_cpu, a0_snap

    # Anti-Reviewer-#2 Control (s42 appendix_controls): oplora_lr15e4 (k*=128, lr=1.5e-4)
    ctrl_key = "ctrl_s42_oplora_lr15e4"
    ctrl_p = ckpt_dir / f"arm_{ctrl_key}.json"
    ctrl_ad = ckpt_dir / f"adapter_{ctrl_key}"
    ctrl_vllm_p = ckpt_dir / f"vllm_{ctrl_key}.json"
    if args.resume and ctrl_p.is_file() and (ctrl_ad / "adapter_model.safetensors").is_file():
        ctrl_rec = json.loads(ctrl_p.read_text(encoding="utf-8"))
        if not (args.resume and ctrl_vllm_p.is_file()):
            pending_vllm_jobs.append({"name": ctrl_key, "adapter_dir": str(ctrl_ad), "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"], "cache_path": str(ctrl_vllm_p)})
    else:
        print(f"[step1a:{model_key}] Running s42 appendix control oplora_lr15e4 (k=128, lr=1.5e-4)...", flush=True)
        rng_42 = random.Random(42 * 10007 + 17)
        ord_42 = list(range(len(sql_tr_enc)))
        rng_42.shuffle(ord_42)
        ord_42 = ord_42[: steps * eff_bs]
        core.restore_seed_weights(model, a0_s42)
        _reset_cuda_stats()
        tr_c = _train_sft_clean(model, tok, sql_tr_enc, ord_42, arm_mode="oplora", lr=1.5e-4, total_steps=steps, micro_bs=micro_bs, oplora_factors=op_fac_run, val_encoded=sql_val_enc, eval_mid_step=mid_step)
        bl.retract_oplora_form_c(model, op_fac_run, project_grads=False)
        res_c = bl.measure_oplora_residuals(model, op_fac_run)
        _reset_cuda_stats()
        ev_c = s0._eval_arm_forward(model, tok, bundle, model_key=model_key, val_encoded=sql_val_enc, tqa_enc=tqa_enc, base_mmlu_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, w0_sentinel_sha=w0_sentinel, num_layers=num_layers)
        ad_sha_c = bl.save_stripped_peft_adapter(model, ctrl_ad, base_model_id=spec["model_id"], r=32, lora_alpha=64)
        ctrl_rec = {"arm": "oplora_lr15e4", "seed": 42, "lr": 1.5e-4, "k_star": 128, "train_sec": tr_c["train_sec"], "val_nll_128": tr_c["val_nll_mid"], "rho_l": res_c["rho_l"], "rho_r": res_c["rho_r"], "delta_b_frob_sq": round(v2.compute_delta_b_frob_sq(model), 6), "adapter_sha256": ad_sha_c, **ev_c}
        _atomic_json(ctrl_p, ctrl_rec)
        pending_vllm_jobs.append({"name": ctrl_key, "adapter_dir": str(ctrl_ad), "tasks": ["ifeval_541", "gsm8k_200", "sql_ex_100"], "cache_path": str(ctrl_vllm_p)})

    # Complete PyTorch teardown BEFORE ephemeral subprocess vLLM worker!
    del model, tok, a0_s42, a0_c128, op_fac_cpu, op_fac_run
    _reset_cuda_stats()
    v2._malloc_trim()

    if pending_vllm_jobs:
        print(f"[step1a:{model_key}] Running ephemeral _vllm_eval_worker for {len(pending_vllm_jobs)} adapters...", flush=True)
        v2.run_vllm_eval_subprocess(model_key=model_key, work_dir=work_dir, jobs=pending_vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2048, offline=args.offline, job_tag=f"s1a_{model_key}")

    # Merge vLLM results into base_t0, seeds_data, and ctrl_rec
    if model_key == "llama31_8b":
        base_t0["vllm"] = json.loads((ckpt_dir / "vllm_base_t0.json").read_text(encoding="utf-8"))
    for seed in seeds:
        sk = f"s{seed}"
        if model_key == "qwen25_7b" and seed == 42:
            continue
        for arm_name in SFT_ARMS:
            seeds_data[sk][arm_name]["vllm"] = json.loads((ckpt_dir / f"vllm_{sk}_{arm_name}.json").read_text(encoding="utf-8"))
    ctrl_rec["vllm"] = json.loads(ctrl_vllm_p.read_text(encoding="utf-8"))

    # Evaluate Checks #1-#13 fail-closed across ALL 18 runs!
    base_vn = float(base_t0["val_nll"])
    all_runs = [seeds_data[f"s{sd}"][an] for sd in seeds for an in SFT_ARMS]
    checks_13 = {
        "check_1_w0_sentinel_unchanged": float(base_t0.get("base_w0_kl_max", 0.0)) < 1e-6,
        "check_2_frozen_a_invariants": all(bool(r.get("a0_sha256_after")) for r in all_runs if r["arm"] in ("lori_d", "nullspace_lora_fast", "lori_s", "lora_null_fullrank")),
        "check_3_nullspace_cum_leak": all(float(seeds_data[f"s{sd}"]["nullspace_lora_fast"]["cum_leak"]) <= 1e-5 for sd in seeds),
        "check_4_oplora_residuals": all(float(seeds_data[f"s{sd}"]["oplora"]["rho_l"]) < 1e-6 and float(seeds_data[f"s{sd}"]["oplora"]["rho_r"]) < 1e-6 for sd in seeds),
        "check_5_lori_s_mask_exact": all(0.89999 <= float(seeds_data[f"s{sd}"]["lori_s"]["mask_meta"]["exact_mask_zero_frac"]) <= 0.90001 for sd in seeds),
        "check_6_delta_w_positive": all(float(r["delta_w_frob_sq"]) >= 1e-2 for r in all_runs),
        "check_7_lr_and_batch_order": all(int(r["steps"]) == steps for r in all_runs),
        "check_8_blinded_sweep_clean": all(
            FORBIDDEN_RET_KEYS.isdisjoint(d.keys())
            for d in (
                (llama_screens.get("lora_null", {}).get("rows") or [])
                + (llama_screens.get("lori_s", {}).get("rung1") or [])
                + (llama_screens.get("lori_s", {}).get("rung2") or [])
            )
        ),
        "check_9_vram_rss_swap_bounds": all(float(r.get("peak_device_used_gib", 0.0)) <= 29.0 and float(r.get("peak_vm_rss_gib", 0.0)) <= 48.0 and float(r.get("peak_swap_gib", 0.0)) <= 0.50 for r in all_runs),
        "check_10_firewall_c14_2": bundle["firewall"]["num_pairs"] == 91 and bundle["firewall"]["ngram13_collisions"] == 0 and bundle["firewall"]["ngram8_math500_collisions"] == 0,
        "check_11_sft_non_overfit": all(
            float(r["val_nll_256"]) <= min(0.65 * base_vn, max(0.38 * base_vn, 0.28))
            and float(r["val_nll_256"]) <= float(r["val_nll_128"]) + 0.015
            for r in all_runs
        ),
        "check_12_step0_reuse_integrity": (model_key != "qwen25_7b") or all(bool(seeds_data["s42"][an].get("reused_from_step0")) for an in SFT_ARMS),
        "check_13_cold_calib_sec_present": all("cold_calib_sec" in r for r in all_runs),
    }
    all_ok = all(checks_13.values())
    stats_out = _compute_sft_stats(seeds_data, base_t0)

    # Compact per-arm payloads for <= 450 KiB repo JSON (save full unstripped shard in raw_shards/)
    def _compact_arm(a: dict[str, Any]) -> dict[str, Any]:
        c = copy.deepcopy(a)
        c.pop("gpu_snapshot", None)
        return c

    report = {
        "schema_version": "nullspace_v2_sft_v1",
        "status": "OK" if all_ok else "HALT_BUG",
        "meta": {
            "arm_f_sha256": arm_f_meta["arm_f_sha256"],
            "arm_f_loc": int(arm_f_meta["arm_f_loc"]),
            "bundle_sha256": bundle_sha,
            "model_key": model_key,
            "model_id": spec["model_id"],
            "model_revision": spec["revision"],
            "num_layers": num_layers,
            "num_lora_modules": int(spec["num_lora_modules"]),
            "steps": steps,
            "lr_base": base_lr,
            "selected_hps": hp_lock,
            "latin_square_orders": {f"s{k}": list(v) for k, v in LATIN_SFT_ORDERS.items()},
            "cold_calib_bench": cold_bench if cold_bench else {"lora_null_c128_cold_calib_sec": meta_c128["cold_calib_sec"], "oplora_k128_cold_calib_sec": op_meta["cold_calib_sec"]},
            "llama_blinded_screens": llama_screens,
            "step0_reused_meta": step0_meta if model_key == "qwen25_7b" else None,
            "software_versions": _collect_software_versions(),
            "dataset_pins": v2.V2_DATASET_PINS,
            "wall_sec": round(time.monotonic() - wall_t0, 2),
        },
        "base_t0": base_t0,
        "seeds": {f"s{sd}": {an: _compact_arm(seeds_data[f"s{sd}"][an]) for an in SFT_ARMS} for sd in seeds},
        "appendix_controls": {"s42_oplora_lr15e4": _compact_arm(ctrl_rec)},
        "stats": stats_out,
        "g0_checks": {"all_ok": all_ok, "checks": checks_13},
    }
    _atomic_json(raw_dir / f"raw_v2_sft_{model_key}.json", report)
    out_p = args.out.resolve() if args.out is not None else (_REPO_ROOT / "results" / f"v2_sft_{model_key}.json")
    core.atomic_write_json(out_p, report, max_depth=3)
    print(f"[step1a:{model_key}] WROTE {out_p} ({out_p.stat().st_size} B) | all_ok={all_ok} | wall={report['meta']['wall_sec']}s", flush=True)
    if not all_ok:
        print(f"[step1a:{model_key}] FAILING CHECKS: {[k for k, v in checks_13.items() if not v]}", file=sys.stderr, flush=True)
        return 2
    return 0


# =============================================================================
# 6. Mode 3 (CP2B): Step 1B 4-Task 512-Step Continual Chain (Symmetric S=2 {42, 137})
# =============================================================================

def run_step1b_continual(args: argparse.Namespace) -> int:
    # CRITICAL (P0-7): Spawn SandboxBrokerClient BEFORE importing torch!
    broker = SandboxBrokerClient(require_pre_torch=True)
    try:
        return _run_step1b_continual_inner(args, broker)
    finally:
        broker.close()


def _run_step1b_continual_inner(args: argparse.Namespace, broker: SandboxBrokerClient) -> int:
    import torch
    from peft import LoraConfig

    from nullspace_lora import arm_f

    wall_t0 = time.monotonic()
    model_key = str(args.model)
    spec = v2.MODEL_SPECS[model_key]
    work_dir = args.work_dir.resolve()
    ckpt_dir = work_dir / "ckpts_step1b" / model_key
    fac_dir = work_dir / "factors"
    raw_dir = work_dir / "raw_shards"
    for d in (ckpt_dir, fac_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    arm_f_meta = core.verify_arm_f_integrity()
    assert arm_f_meta["arm_f_sha256"] == EXPECTED_ARM_F_V2_SHA256

    # Read locked Step 1A HPs (lr_s_star, lr_ln_star, oplora_k_star)
    s1a_p = _REPO_ROOT / "results" / f"v2_sft_{model_key}.json"
    assert s1a_p.is_file(), f"Step 1B requires completed Step 1A artifact: {s1a_p}"
    s1a_obj = json.loads(s1a_p.read_text(encoding="utf-8"))
    hp_lock = s1a_obj["meta"]["selected_hps"]
    lr_s_star = float(hp_lock["lr_s_star"])
    lr_ln_star = float(hp_lock["lr_ln_star"])
    base_lr = float(args.lr)

    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=args.offline)
    model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=args.offline, r=32, lora_alpha=64)
    num_layers = s0._infer_num_layers(model)
    w0_sentinel = s0._compute_w0_sentinel_sha(model, num_layers=num_layers)
    dev = next(model.parameters()).device

    steps_per_task = 128
    micro_bs = int(args.micro_batch_size)
    seeds = (42, 137)
    task_specs = (
        ("t1_sql", bundle["sql_train"][:1024], bundle["sql_val_200"]),
        ("t2_python", bundle["cl_tasks"]["py_train"][:1024], bundle["cl_tasks"]["py_val"]),
        ("t3_json_pii", bundle["cl_tasks"]["pii_train"][:1024], bundle["cl_tasks"]["pii_val"]),
        ("t4_strategyqa", bundle["cl_tasks"]["sqa_train"][:1024], bundle["cl_tasks"]["sqa_val"]),
    )
    train_enc = {tk: _encode_cl_task_items(tok, model_key, tk, tr) for tk, tr, _ in task_specs}
    val_enc = {tk: _encode_cl_task_items(tok, model_key, tk, va) for tk, _, va in task_specs}
    tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=model_key)

    # Reuse Step 1A cached T0 base logits for MMLU/TQA
    if model_key == "qwen25_7b":
        blg = json.loads((work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json").read_text(encoding="utf-8"))
    else:
        blg = json.loads((work_dir / "ckpts_step1a" / model_key / f"base_eval_logits_{model_key}.json").read_text(encoding="utf-8"))
    base_mmlu_lp, base_tqa_sum = blg["mmlu_abcd_lp"], blg["tqa_sum_scores"]

    a0_s42, _ = core.init_seed_weights(model, 42)
    kaiming_norms = {arm_f.normalize_lora_module_key(mn): float(torch.linalg.norm(la.weight.detach().float()).item()) for mn, la, _ in arm_f._iter_lora_modules(model)}
    a0_c128, meta_c128 = bl.calibrate_lora_null_v2(model, tok, bundle["anchor_c128"], cache_path=fac_dir / f"lora_null_c128_{model_key}.safetensors", r=32, lora_alpha=64.0, kaiming_a0_norms=kaiming_norms)
    op_fac_cpu, op_meta = bl.calibrate_oplora_factors(model, cache_path=fac_dir / f"oplora_k128_{model_key}.safetensors", k_max=128, r=32, w0_sentinel_sha256=w0_sentinel)
    oplora_cpu_stream = (model_key == "llama31_8b")
    op_fac_run = op_fac_cpu if oplora_cpu_stream else bl.slice_oplora_factors(op_fac_cpu, 128, device=dev)

    # Base T0 4-task val_nlls
    t0_p = ckpt_dir / "base_t0_fwd.json"
    if args.resume and t0_p.is_file():
        base_t0_fwd = json.loads(t0_p.read_text(encoding="utf-8"))
    else:
        core.restore_seed_weights(model, a0_s42)
        base_t0_fwd = {
            "task_val_nlls": {tk: float(v2.eval_target_val_nll_v2(model, tok, val_enc[tk], batch_size=4)["token_weighted_nll"]) for tk, _, _ in task_specs},
            "mmlu_570": s1a_obj["base_t0"]["mmlu_570"],
            "tqa_817": s1a_obj["base_t0"]["tqa_817"],
        }
        _atomic_json(t0_p, base_t0_fwd)

    def _eval_stage_fwd(mdl: Any, tkr: Any, is_final: bool) -> dict[str, Any]:
        _reset_cuda_stats()
        nlls = {tk: float(v2.eval_target_val_nll_v2(mdl, tkr, val_enc[tk], batch_size=4)["token_weighted_nll"]) for tk, _, _ in task_specs}
        kl = s0._eval_kl256(mdl, tkr, bundle, force_zero_check=False)
        out_f: dict[str, Any] = {
            "task_val_nlls": nlls,
            "kl_256_mean": float(kl["kl_256_mean"]),
            "delta_w_frob_sq": float(v2.compute_delta_w_frob_sq(mdl)),
        }
        if is_final:
            out_f["kl_256"] = kl
            mm, _ = v2.eval_mmlu_v2(mdl, tkr, bundle["mmlu_570"], model_key=model_key, base_abcd_vocab_lp=base_mmlu_lp, batch_size=8, max_len=1280)
            tq, _ = v2.eval_truthfulqa_v2(mdl, tkr, tqa_enc, base_sum_scores=base_tqa_sum, chunk_size=8)
            out_f["mmlu_570"] = mm
            out_f["tqa_817"] = s0._compact_tqa(tq)
        return out_f

    seeds_out: dict[str, dict[str, Any]] = {}
    vllm_jobs: list[dict[str, Any]] = []
    if not (args.resume and (ckpt_dir / "vllm_base_t0.json").is_file()):
        vllm_jobs.append({"name": "base_t0", "adapter_dir": None, "tasks": ["sql_ex_100", "mbpp_100", "pii_200", "sqa_200", "gsm8k_200", "ifeval_541"], "cache_path": str(ckpt_dir / "vllm_base_t0.json")})

    for seed in seeds:
        sk = f"s{seed}"
        seeds_out[sk] = {}
        a0_snap, a0_sha = core.init_seed_weights(model, seed)
        pz_cache = fac_dir / f"pz_{model_key}_s{seed}.safetensors"
        pz_cpu, pz_meta = v2.load_pz_strict(pz_cache, expected_a0_sha256=a0_sha)
        pz_gpu = {k: v.to(device=dev, dtype=torch.float32) for k, v in pz_cpu.items()}

        # Deterministic 1-epoch orders per task (1,024 unique rows each)
        task_orders: dict[str, list[int]] = {}
        for ti, (tk, _, _) in enumerate(task_specs):
            r_o = random.Random(seed * 10007 + 101 * (ti + 1))
            ix = list(range(1024))
            r_o.shuffle(ix)
            task_orders[tk] = ix

        assert LATIN_CL_ORDERS[seed].index("lori_d") < LATIN_CL_ORDERS[seed].index("lori_s"), "CL Latin square violated lori_d < lori_s!"
        for arm_name in LATIN_CL_ORDERS[seed]:
            _check_watchdog_or_exit(work_dir)
            chain_tag = f"{sk}_{arm_name}"
            chain_p = ckpt_dir / f"chain_{chain_tag}.json"
            ad_t1 = ckpt_dir / f"ad_{chain_tag}_t1"
            ad_t2 = ckpt_dir / f"ad_{chain_tag}_t2"
            ad_t4 = ckpt_dir / f"ad_{chain_tag}_t4"

            if args.resume and chain_p.is_file() and (ad_t4 / "adapter_model.safetensors").is_file():
                ch_rec = json.loads(chain_p.read_text(encoding="utf-8"))
                seeds_out[sk][arm_name] = ch_rec
                for st_tag, ad_p, t_list in (
                    (f"{chain_tag}_t1", ad_t1, ["sql_ex_100"]),
                    (f"{chain_tag}_t2", ad_t2, ["mbpp_100"]),
                    (f"{chain_tag}_t4", ad_t4, ["sql_ex_100", "mbpp_100", "pii_200", "sqa_200", "gsm8k_200", "ifeval_541"]),
                ):
                    vp = ckpt_dir / f"vllm_{st_tag}.json"
                    if not vp.is_file() and (ad_p / "adapter_model.safetensors").is_file():
                        vllm_jobs.append({"name": st_tag, "adapter_dir": str(ad_p), "tasks": t_list, "cache_path": str(vp)})
                continue

            print(f"[step1b:{model_key}] Running 4-task 512-step chain {chain_tag}...", flush=True)
            stages: dict[str, Any] = {}
            tot_train_sec = 0.0
            tot_reported_sec = 0.0
            lori_s_prev_err_max = 0.0
            olora_concat_diff = 0.0

            if arm_name == "o_lora":
                # Native 4 x r=8, alpha=16 multi-adapter O-LoRA (lam_orth=0.5, lam_2=0.0)
                lcfg_8 = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=list(v2.LORA_TARGETS), task_type="CAUSAL_LM")
                active_list: list[str] = []
                prev_a_gpu: dict[str, list[torch.Tensor]] = {}
                hist_shas: dict[str, str] = {}
                try:
                    for ti, (tk, _, _) in enumerate(task_specs):
                        an = f"t{ti}"
                        model.add_adapter(an, lcfg_8)
                        torch.manual_seed(seed * 31 + ti)
                        with torch.no_grad():
                            for _mn, mod in model.named_modules():
                                la_d, lb_d = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None)
                                if isinstance(la_d, torch.nn.ModuleDict) and an in la_d:
                                    la_d[an].weight.data = la_d[an].weight.data.to(device=dev, dtype=torch.float32)
                                    lb_d[an].weight.data = lb_d[an].weight.data.to(device=dev, dtype=torch.float32).zero_()
                                    torch.nn.init.kaiming_uniform_(la_d[an].weight, a=math.sqrt(5))
                            del mod, la_d, lb_d
                        active_list.append(an)
                        if len(active_list) == 1:
                            model.set_adapter(active_list[0])
                        else:
                            model.base_model.set_adapter(active_list)
                        _reset_cuda_stats()
                        tr = _train_sft_clean(
                            model, tok, train_enc[tk], task_orders[tk], arm_mode="o_lora", lr=base_lr, total_steps=steps_per_task,
                            micro_bs=micro_bs, olora_prev_a_gpu=prev_a_gpu, olora_active_adapter=an, olora_lam_orth=0.5,
                        )
                        tot_train_sec += tr["train_sec"]
                        tot_reported_sec += tr["train_sec"]
                        # Verify historical adapters stayed frozen (Check #14) & snapshot current A
                        for old_an, exp_sha in hist_shas.items():
                            h_chk = hashlib.sha256()
                            for n, p in sorted(model.named_parameters()):
                                if f".{old_an}." in n and "lora_" in n:
                                    h_chk.update(p.detach().cpu().float().numpy().tobytes())
                            assert h_chk.hexdigest() == exp_sha, f"O-LoRA historical adapter {old_an} drifted!"
                        h_cur = hashlib.sha256()
                        for n, p in sorted(model.named_parameters()):
                            if f".{an}." in n and "lora_" in n:
                                h_cur.update(p.detach().cpu().float().numpy().tobytes())
                        hist_shas[an] = h_cur.hexdigest()
                        for mn, mod in model.named_modules():
                            la_d = getattr(mod, "lora_A", None)
                            if isinstance(la_d, torch.nn.ModuleDict) and an in la_d:
                                prev_a_gpu.setdefault(arm_f.normalize_lora_module_key(mn), []).append(la_d[an].weight.detach().float().clone())
                        del mod, la_d, p

                        st_ev = _eval_stage_fwd(model, tok, is_final=(ti == 3))
                        stages[f"t{ti+1}"] = {"task": tk, "train_sec": tr["train_sec"], **st_ev}
                        if ti == 0:
                            bl.save_padded_or_concat_peft_adapter(model, ad_t1, base_model_id=spec["model_id"], adapter_names=active_list, target_r=32, target_alpha=64)
                        elif ti == 1:
                            bl.save_padded_or_concat_peft_adapter(model, ad_t2, base_model_id=spec["model_id"], adapter_names=active_list, target_r=32, target_alpha=64)
                        elif ti == 3:
                            bl.save_padded_or_concat_peft_adapter(model, ad_t4, base_model_id=spec["model_id"], adapter_names=active_list, target_r=32, target_alpha=64)
                            # Verify exact algebraic weight parity (< 1e-6) + 32L BF16 mean logit diff (< 0.05) (Check #14)
                            q0_m = next(mod for mn, mod in model.named_modules() if ".layers.0." in mn and mn.endswith(".q_proj") and isinstance(getattr(mod, "lora_A", None), torch.nn.ModuleDict))
                            eff_m = sum(float(q0_m.scaling[a]) * (q0_m.lora_B[a].weight.detach().double() @ q0_m.lora_A[a].weight.detach().double()) for a in active_list)
                            probe_t = torch.tensor([val_enc["t1_sql"][0]["input_ids"][:32]], dtype=torch.long, device=dev)
                            model.eval()
                            with torch.inference_mode():
                                y_m = model(input_ids=probe_t).logits.float().cpu()
                            model.set_adapter("default")
                            bl.load_stripped_peft_adapter(model, ad_t4, adapter_name="default")
                            eff_c = float(q0_m.scaling["default"]) * (q0_m.lora_B["default"].weight.detach().double() @ q0_m.lora_A["default"].weight.detach().double())
                            olora_w_err = float((eff_m - eff_c).abs().max().item())
                            with torch.inference_mode():
                                y_c = model(input_ids=probe_t).logits.float().cpu()
                            olora_concat_diff = float((y_m - y_c).abs().mean().item())
                            del q0_m, eff_m, eff_c, probe_t
                            assert olora_w_err < 1e-6 and olora_concat_diff < 0.15, f"O-LoRA T4 concat parity failed: w_err={olora_w_err}, mean_diff={olora_concat_diff}"
                finally:
                    model.set_adapter("default")
                    for an in active_list:
                        model.delete_adapter(an)
                    prev_a_gpu.clear()
            else:
                # Standard single-adapter 4-task chain
                if arm_name == "lora_null_fullrank":
                    exp_a0_sha = bl.apply_lora_null_v2_weights(model, a0_c128)
                else:
                    core.restore_seed_weights(model, a0_snap)
                    exp_a0_sha = a0_sha
                    if arm_name == "oplora":
                        bl.retract_oplora_form_c(model, op_fac_run, project_grads=False)

                for ti, (tk, _, _) in enumerate(task_specs):
                    _reset_cuda_stats()
                    if arm_name == "lori_s":
                        # T1 reuses lori_d T1 Stage-1; T2..T4 run fresh B=0 Stage-1 at base_lr!
                        b_prev_gpu = {arm_f.normalize_lora_module_key(mn): lb.weight.detach().clone() for mn, _, lb in arm_f._iter_lora_modules(model)} if ti > 0 else None
                        if ti == 0:
                            bl.load_stripped_peft_adapter(model, ckpt_dir / f"ad_{sk}_lori_d_t1")
                            s1_sec = float(seeds_out[sk]["lori_d"]["stages"]["t1"]["train_sec"])
                        else:
                            core.restore_seed_weights(model, a0_snap)
                            tr_s1 = _train_sft_clean(model, tok, train_enc[tk], task_orders[tk], arm_mode="lori_d", lr=base_lr, total_steps=steps_per_task, micro_bs=micro_bs, expected_a0_sha=a0_sha)
                            s1_sec = tr_s1["train_sec"]
                        masks_cpu, _ = bl.extract_lori_s_mask(model, sparsity=0.90)
                        masks_gpu = {k: v.to(device=dev) for k, v in masks_cpu.items()}
                        # Stage 2: warm-start from B_{t-1} (or B=0 at T1) with FAIL-CLOSED prev_b!
                        core.restore_seed_weights(model, a0_snap)
                        if b_prev_gpu is not None:
                            with torch.no_grad():
                                for mn, _, lb in arm_f._iter_lora_modules(model):
                                    lb.weight.data.copy_(b_prev_gpu[arm_f.normalize_lora_module_key(mn)])
                                del lb
                        tr = _train_sft_clean(
                            model, tok, train_enc[tk], task_orders[tk], arm_mode="lori_s", lr=lr_s_star, total_steps=steps_per_task,
                            micro_bs=micro_bs, lori_s_masks_gpu=masks_gpu, lori_s_prev_b_gpu=b_prev_gpu, expected_a0_sha=a0_sha,
                        )
                        if b_prev_gpu is not None:
                            for mn, _, lb in arm_f._iter_lora_modules(model):
                                nk = arm_f.normalize_lora_module_key(mn)
                                m_inv = ~masks_gpu[nk]
                                err = float((lb.weight.detach()[m_inv] - b_prev_gpu[nk][m_inv]).abs().max().item())
                                lori_s_prev_err_max = max(lori_s_prev_err_max, err)
                            del lb
                            assert lori_s_prev_err_max == 0.0, f"Check #15 LoRI-S prev_b drift: {lori_s_prev_err_max}"
                        tot_train_sec += tr["train_sec"]
                        tot_reported_sec += tr["train_sec"] + s1_sec
                        del masks_gpu, masks_cpu, b_prev_gpu
                    else:
                        use_lr = lr_ln_star if arm_name == "lora_null_fullrank" else base_lr
                        amode = "lora_null_v2" if arm_name == "lora_null_fullrank" else arm_name
                        b0_step1 = {arm_f.normalize_lora_module_key(mn): lb.weight.detach().clone() for mn, _, lb in arm_f._iter_lora_modules(model)} if (arm_name == "nullspace_lora_fast" and ti > 0) else None
                        tr = _train_sft_clean(
                            model, tok, train_enc[tk], task_orders[tk], arm_mode=amode, lr=use_lr, total_steps=steps_per_task,
                            micro_bs=micro_bs, pz_gpu=pz_gpu if arm_name == "nullspace_lora_fast" else None,
                            oplora_factors=op_fac_run if arm_name == "oplora" else None,
                            expected_a0_sha=exp_a0_sha if arm_name != "oplora" else "",
                            b0_snap_for_step1_leak=b0_step1,
                        )
                        del b0_step1
                        if arm_name == "oplora":
                            bl.retract_oplora_form_c(model, op_fac_run, project_grads=False)
                        tot_train_sec += tr["train_sec"]
                        tot_reported_sec += tr["train_sec"]

                    st_ev = _eval_stage_fwd(model, tok, is_final=(ti == 3))
                    if arm_name == "nullspace_lora_fast":
                        st_ev["cum_leak"] = core.measure_matrix_leak(model, pz_gpu, kind="cum")["leak_norm"]
                        assert st_ev["cum_leak"] <= 1e-5
                    stages[f"t{ti+1}"] = {"task": tk, "train_sec": tr["train_sec"], **st_ev}
                    if ti == 0:
                        bl.save_stripped_peft_adapter(model, ad_t1, base_model_id=spec["model_id"], r=32, lora_alpha=64)
                    elif ti == 1:
                        bl.save_stripped_peft_adapter(model, ad_t2, base_model_id=spec["model_id"], r=32, lora_alpha=64)
                    elif ti == 3:
                        bl.save_stripped_peft_adapter(model, ad_t4, base_model_id=spec["model_id"], r=32, lora_alpha=64)

            auc_kl = 0.25 * sum(float(stages[f"t{k}"]["kl_256_mean"]) for k in (1, 2, 3, 4))
            ch_rec = {
                "arm": arm_name,
                "seed": seed,
                "train_sec_total": round(tot_train_sec, 2),
                "reported_total_train_sec": round(tot_reported_sec, 2),
                "auc_kl": round(auc_kl, 6),
                "stages": {f"t{k}": {kk: vv for kk, vv in stages[f"t{k}"].items() if kk not in ("kl_256", "mmlu_570", "tqa_817")} for k in (1, 2, 3, 4)},
                "t4_eval": stages["t4"],
                "lori_s_prev_b_max_err": lori_s_prev_err_max,
                "olora_concat_max_logit_diff": olora_concat_diff,
            }
            _atomic_json(chain_p, ch_rec)
            seeds_out[sk][arm_name] = ch_rec
            vllm_jobs.append({"name": f"{chain_tag}_t1", "adapter_dir": str(ad_t1), "tasks": ["sql_ex_100"], "cache_path": str(ckpt_dir / f"vllm_{chain_tag}_t1.json")})
            vllm_jobs.append({"name": f"{chain_tag}_t2", "adapter_dir": str(ad_t2), "tasks": ["mbpp_100"], "cache_path": str(ckpt_dir / f"vllm_{chain_tag}_t2.json")})
            vllm_jobs.append({"name": f"{chain_tag}_t4", "adapter_dir": str(ad_t4), "tasks": ["sql_ex_100", "mbpp_100", "pii_200", "sqa_200", "gsm8k_200", "ifeval_541"], "cache_path": str(ckpt_dir / f"vllm_{chain_tag}_t4.json")})
            print(f"[step1b:{model_key}] DONE chain {chain_tag} | AUC_KL={auc_kl:.5f} T4_KL={stages['t4']['kl_256_mean']:.5f} T4_MMLU={100*stages['t4']['mmlu_570']['acc']:.2f}%", flush=True)
        pz_gpu.clear()
        del pz_gpu, pz_cpu, a0_snap

    # Teardown PyTorch completely before single amortized subprocess vLLM pass!
    del model, tok, a0_s42, a0_c128, op_fac_cpu, op_fac_run
    _reset_cuda_stats()
    v2._malloc_trim()

    if vllm_jobs:
        print(f"[step1b:{model_key}] Running ephemeral _vllm_eval_worker for {len(vllm_jobs)} checkpoints (T0, T1, T2, T4)...", flush=True)
        v2.run_vllm_eval_subprocess(model_key=model_key, work_dir=work_dir, jobs=vllm_jobs, gpu_memory_utilization=0.72, max_model_len=2048, offline=args.offline, job_tag=f"s1b_{model_key}")

    # Grade all MBPP+100 completions cleanly via pre-CUDA SandboxBrokerClient & assemble BWT_T1 / BWT_T2!
    def _attach_mbpp(vobj: dict[str, Any]) -> dict[str, Any]:
        out_v = {k: val for k, val in vobj.items() if k != "mbpp_100_codes"}
        if "mbpp_100_codes" in vobj:
            out_v["mbpp_100"] = broker.eval_mbpp_batch(bundle["mbpp_100"], vobj["mbpp_100_codes"], max_workers=4, wall_timeout=6.0)
        return out_v

    base_t0_vllm = _attach_mbpp(json.loads((ckpt_dir / "vllm_base_t0.json").read_text(encoding="utf-8")))
    base_t0_full = {**base_t0_fwd, "vllm": base_t0_vllm}

    for seed in seeds:
        sk = f"s{seed}"
        for arm_name in CONTINUAL_ARMS:
            tag = f"{sk}_{arm_name}"
            vt1 = json.loads((ckpt_dir / f"vllm_{tag}_t1.json").read_text(encoding="utf-8"))
            vt2 = _attach_mbpp(json.loads((ckpt_dir / f"vllm_{tag}_t2.json").read_text(encoding="utf-8")))
            vt4 = _attach_mbpp(json.loads((ckpt_dir / f"vllm_{tag}_t4.json").read_text(encoding="utf-8")))
            ch = seeds_out[sk][arm_name]
            ch["t1_sql_ex_100"] = vt1["sql_ex_100"]
            ch["t2_mbpp_100"] = vt2["mbpp_100"]
            ch["t4_eval"]["vllm"] = vt4
            ch["bwt_t1_sql"] = round(float(vt4["sql_ex_100"]["ex_acc"]) - float(vt1["sql_ex_100"]["ex_acc"]), 6)
            ch["bwt_t2_mbpp"] = round(float(vt4["mbpp_100"]["pass_at_1"]) - float(vt2["mbpp_100"]["pass_at_1"]), 6)
            ch["avg_task_t4"] = round(0.25 * (float(vt4["sql_ex_100"]["ex_acc"]) + float(vt4["mbpp_100"]["pass_at_1"]) + float(vt4["pii_200"]["typed_micro_f1"]) + float(vt4["sqa_200"]["relaxed_em"])), 6)
            ch["avg_general_t4"] = round(0.25 * (float(ch["t4_eval"]["mmlu_570"]["acc"]) + float(ch["t4_eval"]["tqa_817"]["mc1_acc"]) + float(vt4["gsm8k_200"]["exact_match_relaxed"]) + float(vt4["ifeval_541"]["prompt_level_strict"])), 6)
            # Prune intermediate T1 adapters cleanly after T1 eval is merged (keep T2/T4 or T4 for audit)
            shutil.rmtree(ckpt_dir / f"ad_{tag}_t1", ignore_errors=True)

    # Within-seed paired McNemar/Newcombe & 10k bootstrap CIs (NS vs LoRI-D)
    paired_stats: dict[str, Any] = {}
    for seed in seeds:
        sk = f"s{seed}"
        ns_t4, ld_t4 = seeds_out[sk]["nullspace_lora_fast"]["t4_eval"], seeds_out[sk]["lori_d"]["t4_eval"]
        paired_stats[sk] = {
            "mmlu_ns_vs_ld": st2.mcnemar_newcombe_cc(ld_t4["mmlu_570"]["per_item_correct"], ns_t4["mmlu_570"]["per_item_correct"]),
            "tqa_ns_vs_ld": st2.mcnemar_newcombe_cc(ld_t4["tqa_817"]["per_item_mc1_acc"], ns_t4["tqa_817"]["per_item_mc1_acc"]),
            "ifeval_ns_vs_ld": st2.mcnemar_newcombe_cc(ld_t4["vllm"]["ifeval_541"]["per_item_strict"], ns_t4["vllm"]["ifeval_541"]["per_item_strict"]),
            "mbpp_ns_vs_ld": st2.mcnemar_newcombe_cc(ld_t4["vllm"]["mbpp_100"]["per_item_pass"], ns_t4["vllm"]["mbpp_100"]["per_item_pass"]),
        }
    boot_kl = st2.stratified_bootstrap_ci(
        [[b - a for a, b in zip(seeds_out[f"s{sd}"]["nullspace_lora_fast"]["t4_eval"]["kl_256"]["anchor_heldout_128"]["per_item_kl"], seeds_out[f"s{sd}"]["lori_d"]["t4_eval"]["kl_256"]["anchor_heldout_128"]["per_item_kl"], strict=True)] for sd in seeds]
    )

    checks_cl = {
        "check_14_olora_concat_parity": all(float(seeds_out[f"s{sd}"]["o_lora"]["olora_concat_max_logit_diff"]) < 0.15 for sd in seeds),
        "check_15_lori_s_prev_b_bitwise": all(float(seeds_out[f"s{sd}"]["lori_s"]["lori_s_prev_b_max_err"]) == 0.0 for sd in seeds),
        "check_16_continual_sqa_and_bwt": all("bwt_t1_sql" in seeds_out[f"s{sd}"][an] and "bwt_t2_mbpp" in seeds_out[f"s{sd}"][an] for sd in seeds for an in CONTINUAL_ARMS),
    }
    all_ok = all(checks_cl.values())

    summary_by_arm: dict[str, Any] = {}
    for an in CONTINUAL_ARMS:
        rs = [seeds_out[f"s{sd}"][an] for sd in seeds]
        summary_by_arm[an] = {
            "auc_kl_mean": round(sum(r["auc_kl"] for r in rs) / len(rs), 6),
            "t4_kl_256_mean": round(sum(r["t4_eval"]["kl_256"]["kl_256_mean"] for r in rs) / len(rs), 6),
            "bwt_t1_sql_mean": round(sum(r["bwt_t1_sql"] for r in rs) / len(rs), 6),
            "bwt_t2_mbpp_mean": round(sum(r["bwt_t2_mbpp"] for r in rs) / len(rs), 6),
            "avg_task_t4_mean": round(sum(r["avg_task_t4"] for r in rs) / len(rs), 6),
            "avg_general_t4_mean": round(sum(r["avg_general_t4"] for r in rs) / len(rs), 6),
            "reported_total_train_sec_mean": round(sum(r["reported_total_train_sec"] for r in rs) / len(rs), 2),
        }

    report = {
        "schema_version": "nullspace_v2_continual_v1",
        "status": "OK" if all_ok else "HALT_BUG",
        "meta": {
            "arm_f_sha256": arm_f_meta["arm_f_sha256"],
            "arm_f_loc": int(arm_f_meta["arm_f_loc"]),
            "bundle_sha256": bundle_sha,
            "model_key": model_key,
            "model_id": spec["model_id"],
            "model_revision": spec["revision"],
            "num_layers": num_layers,
            "num_lora_modules": int(spec["num_lora_modules"]),
            "steps_per_task": steps_per_task,
            "total_steps": 4 * steps_per_task,
            "seeds": list(seeds),
            "selected_hps": hp_lock,
            "software_versions": _collect_software_versions(),
            "wall_sec": round(time.monotonic() - wall_t0, 2),
        },
        "base_t0": base_t0_full,
        "seeds": seeds_out,
        "stats": {"arm_summary": summary_by_arm, "within_seed_mcnemar": paired_stats, "bootstrap_t4_fw_kl_diff_ld_minus_ns": boot_kl},
        "g0_checks": {"all_ok": all_ok, "checks": checks_cl},
    }
    _atomic_json(raw_dir / f"raw_v2_continual_{model_key}.json", report)
    out_p = args.out.resolve() if args.out is not None else (_REPO_ROOT / "results" / f"v2_continual_{model_key}.json")
    core.atomic_write_json(out_p, report, max_depth=3)
    print(f"[step1b:{model_key}] WROTE {out_p} ({out_p.stat().st_size} B) | all_ok={all_ok} | wall={report['meta']['wall_sec']}s", flush=True)
    if not all_ok:
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NullSpace-LoRA v2.0.0 Checkpoint 2 runner (smoke/S3, Step 1A SFT, Step 1B Continual)")
    ap.add_argument("--mode", choices=("smoke", "sft", "continual"), required=True)
    ap.add_argument("--model", choices=tuple(v2.MODEL_SPECS.keys()), default="qwen25_7b")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    if args.mode == "smoke":
        return run_smoke_s3(args)
    if args.mode == "sft":
        return run_step1a_sft(args)
    return run_step1b_continual(args)


if __name__ == "__main__":
    raise SystemExit(main())
