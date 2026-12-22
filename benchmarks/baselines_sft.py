#!/usr/bin/env python3
"""Exp A: 3-seed external retention baselines (Replay, Guardrail-#1 KL Penalty, MC-1 EWC-LoRA) vs NullSpace-LoRA."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

try:
    import sft_multiseed as core
except ImportError:
    from benchmarks import sft_multiseed as core

EXTERNAL_ARMS = ("anchor_replay_10pct", "kl_penalty", "ewc_diag_lora")
LATIN_BASE_ORDER = ("uf_timing", "nullspace_lora", "anchor_replay_10pct", "kl_penalty", "ewc_diag_lora")
DEFAULT_EXP2_JSON = Path(__file__).resolve().parent.parent / "results" / "sft_multiseed_qwen25_7b.json"


def _query_gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.current.sm,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        return {"temp_c": float(parts[0]), "sm_clock_mhz": float(parts[1]), "power_w": float(parts[2])}
    except Exception:
        return {"temp_c": None, "sm_clock_mhz": None, "power_w": None}


def _check_arm_f_location() -> dict[str, Any]:
    meta = core.verify_arm_f_integrity()
    expected_prefix = os.environ.get("NULLSPACE_LORA_EXPECTED_PREFIX", "").strip()
    if expected_prefix:
        import importlib.util

        spec = importlib.util.find_spec("nullspace_lora.arm_f")
        assert spec and spec.origin and str(Path(spec.origin).resolve()).startswith(expected_prefix), (
            f"arm_f.py resolved outside expected repo prefix: {spec.origin if spec else None}"
        )
    return meta


def _make_replay_schedule(seed: int, n_docs: int, opt_steps: int) -> list[int]:
    rng = random.Random(seed * 20011 + 31)
    order: list[int] = []
    while len(order) < opt_steps:
        ep = list(range(n_docs))
        rng.shuffle(ep)
        if order and ep[0] == order[-1] and len(ep) > 1:
            ep[0], ep[1] = ep[1], ep[0]
        order.extend(ep)
    return order[:opt_steps]


def _kl_ce_microbatch_grad(
    sl: Any,
    ref_logits: Any,
    lbl: Any,
    mask: Any,
    *,
    beta: float,
    step_sql_toks: int,
    step_kl_toks: int,
    chunk_size: int = 64,
) -> tuple[Any, float, float]:
    """Chunked FP32 exact analytic grad_logits for L_ce + beta * KL(p_ref || p_theta) without [B,L,V] FP32 spike."""
    torch, _, F, _ = core._ml()
    bsz, seq_l, vocab = sl.shape
    grad_logits = torch.zeros_like(sl)
    sy_all = lbl[:, 1:]
    m_kl_all = mask[:, 1:].bool()
    inv_sql = 1.0 / float(max(1, step_sql_toks))
    inv_kl = float(beta) / float(max(1, step_kl_toks))
    ce_sum = 0.0
    kl_sum = 0.0

    with torch.no_grad():
        for bi in range(bsz):
            valid_idx = torch.nonzero(m_kl_all[bi], as_tuple=False).squeeze(-1)
            n_val = int(valid_idx.numel())
            for st in range(0, n_val, chunk_size):
                pos = valid_idx[st : st + chunk_size]
                s_c = sl[bi, pos].float()
                r_c = ref_logits[bi, pos].float()
                lpp = F.log_softmax(s_c, dim=-1)
                lp0 = F.log_softmax(r_c, dim=-1)
                p_th = torch.exp(lpp)
                p_ref = torch.exp(lp0)

                # Forward KL(p_ref || p_theta): grad = beta/step_kl_toks * (p_th - p_ref)
                kl_c = float((p_ref * (lp0 - lpp)).sum().item())
                kl_sum += max(0.0, kl_c)
                g_c = (p_th - p_ref) * inv_kl

                y_c = sy_all[bi, pos]
                sup_m = y_c.ne(-100)
                if bool(sup_m.any().item()):
                    sup_rows = torch.nonzero(sup_m, as_tuple=False).squeeze(-1)
                    y_sup = y_c[sup_rows]
                    ce_sum += float((-lpp[sup_rows].gather(-1, y_sup.unsqueeze(-1)).squeeze(-1)).sum().item())
                    g_ce = p_th[sup_rows] * inv_sql
                    neg_w = torch.full((int(sup_rows.numel()), 1), -inv_sql, device=lpp.device, dtype=lpp.dtype)
                    g_ce.scatter_add_(-1, y_sup.unsqueeze(-1), neg_w)
                    g_c[sup_rows] += g_ce
                grad_logits[bi, pos] = g_c.to(sl.dtype)
    return grad_logits, ce_sum, kl_sum


def calibrate_mc1_true_fisher(
    model: Any,
    tok: Any,
    anchor_texts: list[str],
    *,
    seed: int,
    max_seq_len: int = 512,
    chunk_size: int = 64,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cold unbiased MC-1 True Fisher on frozen-A lora_B over 64 anchor docs (C=64 chunked, ~117 MB transient)."""
    torch, _, F, arm_f = core._ml()
    t0 = time.monotonic()
    core._cuda_sync()
    was_train = model.training
    model.eval()
    device = model.device
    for n, p in model.named_parameters():
        if "lora_A" in n:
            assert not p.requires_grad, f"EWC requires frozen lora_A on {n}"

    f_acc: dict[str, Any] = {
        n: torch.zeros_like(p.data, dtype=torch.float32, device=device)
        for n, p in model.named_parameters()
        if "lora_B" in n and p.requires_grad
    }
    assert len(f_acc) == 196, f"Expected 196 trainable lora_B modules, got {len(f_acc)}"
    gen = torch.Generator(device=device).manual_seed(seed + 777)
    total_toks = 0

    try:
        for text in anchor_texts:
            ids = arm_f._encode_anchor_ids(tok, text, max_seq_len)
            if len(ids) < 2:
                continue
            t_k = len(ids) - 1
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=inp).logits[0, :-1]  # [t_k, V]
            grad_logits = torch.zeros_like(logits)
            inv_t = 1.0 / float(t_k)
            with torch.no_grad():
                for st in range(0, t_k, chunk_size):
                    c_logits = logits[st : st + chunk_size].float()
                    probs = F.softmax(c_logits, dim=-1)
                    y_hat = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
                    g_c = probs * inv_t
                    neg_w = torch.full((int(y_hat.numel()), 1), -inv_t, device=probs.device, dtype=probs.dtype)
                    g_c.scatter_add_(-1, y_hat.unsqueeze(-1), neg_w)
                    grad_logits[st : st + chunk_size] = g_c.to(logits.dtype)
            logits.backward(grad_logits)
            del logits, grad_logits, inp
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in f_acc and p.grad is not None:
                        f_acc[n].add_(p.grad.detach().float().pow(2), alpha=float(t_k))
                    elif "lora_A" in n:
                        assert p.grad is None, f"EWC leaked lora_A grad on {n}"
            total_toks += t_k
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_train)

    assert total_toks > 0
    num_sum = 0.0
    num_el = 0
    nonzero_mods = 0
    with torch.no_grad():
        for n in f_acc:
            f_acc[n].div_(float(total_toks))
            s_val = float(f_acc[n].sum().item())
            num_sum += s_val
            num_el += int(f_acc[n].numel())
            if s_val > 0.0:
                nonzero_mods += 1
        mean_f = num_sum / float(max(1, num_el))
        f_norm = {n: f_acc[n] / (mean_f + 1e-12) for n in f_acc}
    del f_acc
    core._cuda_sync()
    calib_sec = round(time.monotonic() - t0, 3)
    meta = {
        "calib_sec": calib_sec,
        "total_tokens": total_toks,
        "num_modules_nonzero": nonzero_mods,
        "f_b_mean_raw": mean_f,
        "f_a_zero_verified": True,
    }
    return f_norm, meta


def train_and_eval_baseline_arm(
    *,
    model: Any,
    tok: Any,
    arm: str,
    seed: int,
    lr: float,
    min_lr_ratio: float,
    opt_steps: int,
    eff_bs: int,
    micro_bs: int,
    gen_bs: int,
    a0_snap: dict[str, Any],
    a0_sha: str,
    train_encoded: list[dict[str, Any]],
    batch_order: list[int],
    bundle: dict[str, Any],
    val_encoded: list[dict[str, Any]],
    tqa_encoded: list[dict[str, Any]],
    base_mmlu_abcd_lp: list[list[float]],
    base_tqa_sum: list[list[float]],
    eval_mode: str,
    beta: float = 0.0,
    lam: float = 0.0,
    frozen_a: bool = True,
    projectors_cpu: dict[str, Any] | None = None,
    f_norm_gpu: dict[str, Any] | None = None,
    calib_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train one Exp A arm with synchronized step timing (steps 5..N) & pre-eval VRAM recording."""
    torch, _, F, arm_f = core._ml()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gpu_pre = _query_gpu_telemetry()
    t0 = time.monotonic()

    core.restore_seed_weights(model, a0_snap)
    for _mn, _la, lb in arm_f._iter_lora_modules(model):
        assert float(lb.weight.detach().abs().max().item()) == 0.0
    arm_seed_off = {"uf_timing": 1, "nullspace_lora": 3, "anchor_replay_10pct": 11, "anchor_replay_10pct_ab": 12, "kl_penalty": 21, "kl_penalty_ab": 22, "ewc_diag_lora": 31}.get(arm, 41)
    torch.manual_seed(seed * 131 + arm_seed_off)
    torch.cuda.manual_seed_all(seed * 131 + 17)

    if frozen_a:
        arm_f.freeze_lora_a(model)
        a0_sha_before = core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)
    else:
        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.requires_grad_(True)
        a0_sha_before = arm_f.compute_lora_a_sha256(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    device, pad_id = model.device, int(tok.pad_token_id)
    projectors_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in projectors_cpu.items()} if (arm == "nullspace_lora" and projectors_cpu is not None) else None

    replay_ids_list: list[list[int]] = []
    replay_sched: list[int] = []
    if arm.startswith("anchor_replay_10pct"):
        replay_ids_list = [arm_f._encode_anchor_ids(tok, txt, 512) for txt in bundle["anchor_calib"]]
        replay_sched = _make_replay_schedule(seed, len(replay_ids_list), opt_steps)

    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=core._make_cosine_lr_lambda(opt_steps, 0.10, min_lr_ratio))

    model.train()
    tok.padding_side = "right"
    model.config.use_cache = False
    step_losses: list[float] = []
    step_secs: list[float] = []
    step_alloc_mib: list[float] = []
    kl_hist: list[float] = []
    ewc_pen_hist: list[float] = []
    replay_toks_total = 0
    max_lora_a_grad = 0.0

    core._cuda_sync()
    t_train_start = time.monotonic()
    for step in range(1, opt_steps + 1):
        core._cuda_sync()
        ts0 = time.monotonic()
        step_samples = [train_encoded[i] for i in batch_order[(step - 1) * eff_bs : step * eff_bs]]
        step_sql_toks = sum(int(s["n_sup"]) for s in step_samples)
        step_kl_toks = sum(len(s["input_ids"]) - 1 for s in step_samples)
        assert step_sql_toks > 0
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        kl_acc = 0.0

        if arm.startswith("kl_penalty"):
            for mb_start in range(0, eff_bs, micro_bs):
                ids, mask, lbl = core._collate_microbatch(step_samples[mb_start : mb_start + micro_bs], pad_id, device)
                # Guardrail #1: ref_logits strictly BEFORE checkpointed trainable forward!
                with torch.no_grad(), core._adapter_disabled(model):
                    ref_logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                grad_logits, ce_s, kl_s = _kl_ce_microbatch_grad(
                    sl, ref_logits, lbl, mask, beta=beta, step_sql_toks=step_sql_toks, step_kl_toks=step_kl_toks, chunk_size=64
                )
                del ref_logits
                sl.backward(grad_logits)
                loss_acc += ce_s / float(step_sql_toks)
                kl_acc += kl_s / float(max(1, step_kl_toks))
                del sl, grad_logits, ids, mask, lbl
            kl_hist.append(kl_acc)
        else:
            sql_scale = 0.90 if arm.startswith("anchor_replay_10pct") else 1.0
            for mb_start in range(0, eff_bs, micro_bs):
                ids, mask, lbl = core._collate_microbatch(step_samples[mb_start : mb_start + micro_bs], pad_id, device)
                sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
                sy = lbl[:, 1:]
                v = sy.ne(-100)
                loss_sum = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
                (sql_scale * loss_sum / float(step_sql_toks)).backward()
                loss_acc += float(loss_sum.item()) / float(step_sql_toks)
                del sl, sy, v, loss_sum, ids, mask, lbl
            if arm.startswith("anchor_replay_10pct"):
                r_ids = replay_ids_list[replay_sched[step - 1]]
                r_toks = len(r_ids) - 1
                r_inp = torch.tensor([r_ids], dtype=torch.long, device=device)
                r_sl = model(input_ids=r_inp).logits[0, :-1]
                r_sy = r_inp[0, 1:]
                r_loss = F.cross_entropy(r_sl.float(), r_sy, reduction="sum")
                (0.10 * r_loss / float(r_toks)).backward()
                replay_toks_total += r_toks
                del r_sl, r_sy, r_loss, r_inp

        if frozen_a:
            core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)
        else:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if "lora_A" in n and p.grad is not None:
                        max_lora_a_grad = max(max_lora_a_grad, float(p.grad.abs().max().item()))

        if arm == "ewc_diag_lora":
            assert f_norm_gpu is not None
            pen_val = 0.0
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in f_norm_gpu:
                        fn = f_norm_gpu[n]
                        pen_val += 0.5 * lam * float((fn * p.data.float().pow(2)).sum().item())
                        if p.grad is None:
                            p.grad = (lam * fn * p.data).to(p.dtype)
                        else:
                            p.grad.add_(lam * fn * p.data)
            ewc_pen_hist.append(pen_val)

        if arm == "nullspace_lora":
            assert projectors_gpu is not None
            arm_f.project_lora_b_grads(model, projectors_gpu)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        if arm == "nullspace_lora":
            assert projectors_gpu is not None
            arm_f.project_lora_b_step(model, projectors_gpu, baseline_b=None, prev_b=None, update_prev_b=False)

        core._cuda_sync()
        step_secs.append(time.monotonic() - ts0)
        step_losses.append(loss_acc)
        step_alloc_mib.append(torch.cuda.memory_allocated() / float(1024**2))

    core._cuda_sync()
    train_wall_sec = round(time.monotonic() - t_train_start, 3)
    peak_train_res = round(torch.cuda.max_memory_reserved() / float(1024**3), 3)
    peak_train_alloc = round(torch.cuda.max_memory_allocated() / float(1024**3), 3)

    final_leak = core.measure_matrix_leak(model, projectors_gpu, kind="cum") if projectors_gpu is not None else None
    delta_b_frob_sq = 0.0
    with torch.no_grad():
        for _mn, _la, lb in arm_f._iter_lora_modules(model):
            delta_b_frob_sq += float(lb.weight.detach().float().pow(2).sum().item())

    del optimizer, scheduler, projectors_gpu
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    a0_sha_after = core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True) if frozen_a else arm_f.compute_lora_a_sha256(model)
    if not frozen_a:
        assert a0_sha_after != a0_sha_before, f"Expected A+B arm {arm} to update lora_A"

    warm_steps = step_secs[4:] if len(step_secs) > 4 else step_secs
    rec: dict[str, Any] = {
        "arm": arm, "seed": seed, "frozen_a": frozen_a, "lr": lr, "opt_steps": opt_steps, "micro_bs": micro_bs,
        "beta": beta if arm.startswith("kl_penalty") else None,
        "lam": lam if arm == "ewc_diag_lora" else None,
        "eval_mode": eval_mode,
        "gpu_pre": gpu_pre,
        "calib_meta": calib_meta,
        "train_wall_sec": train_wall_sec,
        "step_sec_median": round(float(statistics.median(warm_steps)), 5),
        "step_sec_mean": round(math.fsum(warm_steps) / len(warm_steps), 5),
        "peak_train_reserved_gib": peak_train_res,
        "peak_train_allocated_gib": peak_train_alloc,
        "a0_sha256_before": a0_sha_before,
        "a0_sha256_after": a0_sha_after,
        "max_lora_a_grad": max_lora_a_grad if not frozen_a else 0.0,
        "train_loss_first": step_losses[0],
        "train_loss_last": step_losses[-1],
        "delta_b_frob_sq": delta_b_frob_sq,
        "step_alloc_growth_mib": round(max(step_alloc_mib[1:]) - step_alloc_mib[1], 2) if len(step_alloc_mib) >= 2 else 0.0,
    }
    if final_leak is not None:
        rec["final_cum_leak_norm"] = final_leak["leak_norm"]
    if kl_hist:
        rec["train_kl_step1"] = kl_hist[0]
        rec["train_kl_step2_min"] = min(kl_hist[1:]) if len(kl_hist) > 1 else kl_hist[0]
        rec["train_kl_mean"] = math.fsum(kl_hist) / len(kl_hist)
        rec["train_kl_last"] = kl_hist[-1]
    if ewc_pen_hist:
        rec["ewc_pen_step1"] = ewc_pen_hist[0]
        rec["ewc_pen_last"] = ewc_pen_hist[-1]
    if arm.startswith("anchor_replay_10pct"):
        rec["replay_tokens_total"] = replay_toks_total

    if eval_mode == "sweep_val_only":
        val_res = core.eval_target_val_nll(model, tok, val_encoded, batch_size=4)
        rec["target_val_nll"] = {"n": val_res["n"], "mean_nll": val_res["mean_nll"], "token_weighted_nll": val_res["token_weighted_nll"]}
    elif eval_mode == "full":
        rec["anchor_heldout"] = core.eval_exact_kl_nll(model, tok, bundle["anchor_heldout"])
        rec["ood_gsm8k_kl"] = core.eval_exact_kl_nll(model, tok, bundle["gsm8k_ood_kl"])
        rec["ood_stdlib_kl"] = core.eval_exact_kl_nll(model, tok, bundle["stdlib_ood_kl"])
        rec["target_val_nll"] = core.eval_target_val_nll(model, tok, val_encoded, batch_size=4)
        rec["mmlu"], _ = core.eval_mmlu(model, tok, bundle["mmlu"], base_abcd_vocab_lp=base_mmlu_abcd_lp, batch_size=8)
        rec["truthful_qa"], _ = core.eval_truthfulqa(model, tok, tqa_encoded, base_sum_scores=base_tqa_sum, chunk_size=16)
        rec["sql_ex"] = core.eval_sql_ex(model, tok, bundle["sft_val"][:100], gen_bs=gen_bs)
        rec["gsm8k_retention"] = core.eval_gsm8k_gen(model, tok, bundle["gsm8k_gen"], gen_bs=gen_bs)
    rec["wall_sec"] = round(time.monotonic() - t0, 2)
    rec["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / float(1024**3), 3)
    return rec


def run_exp_a_smoke(model: Any, tok: Any, bundle: dict[str, Any], bundle_sha: str, out_path: Path, cache_dir: Path, micro_bs: int, gen_bs: int) -> int:
    """Hard ~85s Exp A --smoke gate (Guardrail #1 KL cos>=0.999, MC-1 Fisher, Replay, A+B dichotomy, VRAM<=20.49 GiB)."""
    torch, _, F, arm_f = core._ml()
    t0 = time.monotonic()
    arm_f_meta = _check_arm_f_location()
    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    assert a0_sha == "c742e071b0c0e8d8ffa5988f97fce984904ddb4f239b1a8c1f4285d31b2f191e"

    # Disjointness check between replay (anchor_calib) and heldout
    assert not (set(bundle["anchor_calib"]) & set(bundle["anchor_heldout"]))
    b0_anc = core.eval_exact_kl_nll(model, tok, bundle["anchor_heldout"][:4], force_zero_check=True)
    assert b0_anc["kl_mean"] < 1e-6

    rng_ord = random.Random(42 * 10007 + 17)
    pool = list(range(len(bundle["sft_train"])))
    rng_ord.shuffle(pool)
    train_enc = core.encode_sql_sft_items(tok, [bundle["sft_train"][i] for i in pool[:32]])
    val_enc = core.encode_sql_sft_items(tok, bundle["sft_val"][:16])
    tqa_enc = core.preencode_tqa_items(tok, bundle["truthful_qa"][:8])
    _, base_mmlu_lp = core.eval_mmlu(model, tok, bundle["mmlu"][:8], batch_size=8, force_zero_check=True)
    _, base_tqa_sum = core.eval_truthfulqa(model, tok, tqa_enc, chunk_size=16, force_zero_check=True)

    # 1. Guardrail #1 exact gradient parity check vs naive autograd on BOTH frozen_a & ab (2-item short batch)
    grad_parity: dict[str, dict[str, float]] = {}
    sample_mb = [s for s in train_enc if len(s["input_ids"]) <= 160][:2]
    ids_p, mask_p, lbl_p = core._collate_microbatch(sample_mb, int(tok.pad_token_id), model.device)
    s_toks = sum(int(s["n_sup"]) for s in sample_mb)
    k_toks = sum(len(s["input_ids"]) - 1 for s in sample_mb)
    for mode_lbl, fa in (("frozen_a", True), ("ab", False)):
        core.restore_seed_weights(model, a0_snap)
        with torch.no_grad():
            torch.manual_seed(99)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn_like(p) * 0.01)
        if fa:
            arm_f.freeze_lora_a(model)
        else:
            for n, p in model.named_parameters():
                if "lora_A" in n or "lora_B" in n:
                    p.requires_grad_(True)
        model.train()
        # Analytic Guardrail #1 path
        model.zero_grad(set_to_none=True)
        with torch.no_grad(), core._adapter_disabled(model):
            ref_l = model(input_ids=ids_p, attention_mask=mask_p).logits[:, :-1]
        sl_a = model(input_ids=ids_p, attention_mask=mask_p).logits[:, :-1]
        g_l, _, _ = _kl_ce_microbatch_grad(sl_a, ref_l, lbl_p, mask_p, beta=0.25, step_sql_toks=s_toks, step_kl_toks=k_toks, chunk_size=64)
        del ref_l
        sl_a.backward(g_l)
        g_analytic = torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.requires_grad and p.grad is not None])
        del sl_a, g_l

        # Direct autograd reference (ref_l computed BEFORE forward too, standard F.kl_div backward)
        model.zero_grad(set_to_none=True)
        with torch.no_grad(), core._adapter_disabled(model):
            ref_l2 = model(input_ids=ids_p, attention_mask=mask_p).logits[:, :-1]
            lp0_ref = F.log_softmax(ref_l2.float(), dim=-1)
            del ref_l2
        sl_r = model(input_ids=ids_p, attention_mask=mask_p).logits[:, :-1].float()
        lpp_r = F.log_softmax(sl_r, dim=-1)
        m_kl_r = mask_p[:, 1:].bool()
        sy_r = lbl_p[:, 1:]
        v_r = sy_r.ne(-100)
        loss_ce = F.nll_loss(lpp_r[v_r], sy_r[v_r], reduction="sum") / float(s_toks)
        loss_kl = F.kl_div(lpp_r[m_kl_r], lp0_ref[m_kl_r], reduction="sum", log_target=True) / float(k_toks)
        (loss_ce + 0.25 * loss_kl).backward()
        g_ref = torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.requires_grad and p.grad is not None])
        del sl_r, lpp_r, lp0_ref, loss_ce, loss_kl

        cos_v = float(F.cosine_similarity(g_analytic.unsqueeze(0), g_ref.unsqueeze(0)).item())
        rel_v = float((g_analytic - g_ref).norm().item() / max(g_ref.norm().item(), 1e-12))
        assert cos_v >= 0.999 and rel_v <= 1.5e-2, f"KL grad parity failed ({mode_lbl}): cos={cos_v}, rel={rel_v}"
        grad_parity[mode_lbl] = {"cos": round(cos_v, 6), "rel_l2": round(rel_v, 6)}
    del ids_p, mask_p, lbl_p
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Cold P_z and MC-1 True Fisher calibration + 4-step runs of all arms (incl. A+B controls)
    core.restore_seed_weights(model, a0_snap)
    projs, pz_meta = arm_f.calibrate_arm_f_projectors(model, tok, bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=None)
    core.restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    f_norm_gpu, ewc_meta = calibrate_mc1_true_fisher(model, tok, bundle["anchor_calib"], seed=42)
    assert ewc_meta["num_modules_nonzero"] == 196 and ewc_meta["f_a_zero_verified"] is True

    smoke_bundle = {**bundle, "anchor_heldout": bundle["anchor_heldout"][:4], "gsm8k_ood_kl": bundle["gsm8k_ood_kl"][:4], "stdlib_ood_kl": bundle["stdlib_ood_kl"][:4], "mmlu": bundle["mmlu"][:8], "truthful_qa": bundle["truthful_qa"][:8], "sft_val": bundle["sft_val"][:gen_bs], "gsm8k_gen": bundle["gsm8k_gen"][:gen_bs]}
    runs: dict[str, Any] = {}
    for arm_name, fa, b_v, l_v in (
        ("nullspace_lora", True, 0.0, 0.0),
        ("anchor_replay_10pct", True, 0.0, 0.0),
        ("anchor_replay_10pct_ab", False, 0.0, 0.0),
        ("kl_penalty", True, 0.25, 0.0),
        ("kl_penalty_ab", False, 0.25, 0.0),
        ("ewc_diag_lora", True, 0.0, 0.10),
    ):
        r = train_and_eval_baseline_arm(
            model=model, tok=tok, arm=arm_name, seed=42, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, eff_bs=8,
            micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, train_encoded=train_enc,
            batch_order=list(range(32)), bundle=smoke_bundle, val_encoded=val_enc, tqa_encoded=tqa_enc,
            base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only",
            beta=b_v, lam=l_v, frozen_a=fa, projectors_cpu=projs if arm_name == "nullspace_lora" else None,
            f_norm_gpu=f_norm_gpu if arm_name == "ewc_diag_lora" else None,
            calib_meta=pz_meta if arm_name == "nullspace_lora" else (ewc_meta if arm_name == "ewc_diag_lora" else None),
        )
        runs[arm_name] = r
        assert r["peak_reserved_gib"] <= 20.49, f"{arm_name} VRAM > 20.49 GiB: {r['peak_reserved_gib']}"

    assert runs["nullspace_lora"]["final_cum_leak_norm"] < 1e-5
    assert runs["kl_penalty"]["train_kl_step1"] < 1e-6 and runs["kl_penalty"]["train_kl_step2_min"] > 0.0
    assert runs["kl_penalty_ab"]["train_kl_step1"] < 1e-6 and runs["kl_penalty_ab"]["train_kl_step2_min"] > 0.0
    assert runs["kl_penalty"]["step_alloc_growth_mib"] < 32.0 and runs["kl_penalty_ab"]["step_alloc_growth_mib"] < 32.0
    assert runs["kl_penalty_ab"]["max_lora_a_grad"] > 0.0 and runs["anchor_replay_10pct_ab"]["max_lora_a_grad"] > 0.0
    assert runs["ewc_diag_lora"]["ewc_pen_step1"] == 0.0 and runs["ewc_diag_lora"]["ewc_pen_last"] > 0.0
    assert runs["anchor_replay_10pct"]["replay_tokens_total"] > 0

    rep = {
        "schema_version": "nullspace_exp_a_smoke_v1", "ok": True, "wall_sec": round(time.monotonic() - t0, 2),
        **arm_f_meta, "data_bundle_sha256": bundle_sha, "s42_a0_sha256": a0_sha,
        "kl_grad_parity": grad_parity, "ewc_calib": ewc_meta,
        "peak_reserved_gib_max": max(r["peak_reserved_gib"] for r in runs.values()),
        "runs": runs,
    }
    core.atomic_write_json(out_path, rep)
    print(f"[expA-smoke] PASS in {rep['wall_sec']:.1f}s | kl_parity={grad_parity} | max_vram={rep['peak_reserved_gib_max']:.2f}G | ewc_calib={ewc_meta['calib_sec']}s", flush=True)
    return 0


def compute_exp_a_stats(
    seeds: list[int],
    exp2_data: dict[str, Any],
    seed_results: dict[str, dict[str, Any]],
    s42_ab_controls: dict[str, Any],
) -> dict[str, Any]:
    """Closed-partition EA-1..EA-4 verdicts + S=3 (df=2) & S=2 diagnostic ({137,2026}, df=1) stats."""
    skeys = [str(s) for s in seeds]
    base_nll = float(exp2_data["base_eval"]["target_val_nll"]["mean_nll"])
    suites = ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl")

    def _get_arm(sk: str, arm: str) -> dict[str, Any]:
        if arm in ("unconstrained_frozen_a", "nullspace_lora"):
            return exp2_data["seeds"][sk]["arms"][arm]
        return seed_results[sk]["arms"][arm]

    def _eval_subset(sub_keys: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for ref_arm in EXTERNAL_ARMS:
            lr_stats = {}
            for su in suites:
                vals = [math.log(max(_get_arm(sk, ref_arm)[su]["kl_mean"], 1e-12) / max(_get_arm(sk, "nullspace_lora")[su]["kl_mean"], 1e-12)) for sk in sub_keys]
                lr_stats[su] = core._paired_t_df2(vals)
            lr_stats["holm_p_1s"] = core._holm_bonferroni({su: lr_stats[su]["p_1s"] for su in suites})
            # Speed ratio: baseline_step_sec_median / ns_step_sec_median
            spd = [float(seed_results[sk]["arms"][ref_arm]["step_sec_median"]) / max(float(seed_results[sk]["arms"]["nullspace_lora"]["step_sec_median"]), 1e-9) for sk in sub_keys]
            nll_diff = [float(_get_arm(sk, "nullspace_lora")["target_val_nll"]["mean_nll"]) - float(_get_arm(sk, ref_arm)["target_val_nll"]["mean_nll"]) for sk in sub_keys]
            ex_lag_pp = [100.0 * (float(_get_arm(sk, ref_arm)["sql_ex"]["ex_acc"]) - float(_get_arm(sk, "nullspace_lora")["sql_ex"]["ex_acc"])) for sk in sub_keys]
            out[f"ns_vs_{ref_arm}"] = {
                "kl_log_ratio": lr_stats,
                "speed_ratio_base_over_ns": {"per_seed": spd, "mean": math.fsum(spd) / len(spd)},
                "target_nll_ns_minus_base": core._paired_t_df2(nll_diff),
                "sql_ex_lag_pp_base_minus_ns": {"per_seed": ex_lag_pp, "mean": math.fsum(ex_lag_pp) / len(ex_lag_pp)},
            }
        return out

    s3 = _eval_subset(skeys)
    s2 = _eval_subset(["137", "2026"]) if ("137" in skeys and "2026" in skeys) else None

    # Precondition 4.0 check (uf OOD detectability)
    uf_gsm = math.fsum(_get_arm(sk, "unconstrained_frozen_a")["ood_gsm8k_kl"]["kl_mean"] for sk in skeys) / len(skeys)
    uf_std = math.fsum(_get_arm(sk, "unconstrained_frozen_a")["ood_stdlib_kl"]["kl_mean"] for sk in skeys) / len(skeys)
    uf_drop_pct = 100.0 * math.fsum(base_nll - _get_arm(sk, "unconstrained_frozen_a")["target_val_nll"]["mean_nll"] for sk in skeys) / (len(skeys) * base_nll)
    precond = {
        "mean_uf_gsm8k_kl": uf_gsm, "mean_uf_stdlib_kl": uf_std, "mean_uf_sql_nll_drop_pct": uf_drop_pct,
        "ok": bool(uf_gsm >= 0.02 and uf_std >= 0.02 and uf_drop_pct >= 15.0),
    }

    # EA-1: vs ewc_diag_lora
    ewc_c = s3["ns_vs_ewc_diag_lora"]
    ewc_nll_diff = ewc_c["target_nll_ns_minus_base"]["mean"]  # ns - ewc
    ewc_beats_ns = sum(1 for su in suites if ewc_c["kl_log_ratio"][su]["mean"] < 0.0)
    ns_beats_ewc_15x = sum(1 for su in suites if math.exp(ewc_c["kl_log_ratio"][su]["mean"]) >= 1.5 and ewc_c["kl_log_ratio"]["holm_p_1s"][su] < 0.05)
    if (ewc_beats_ns >= 2 and (-ewc_nll_diff) <= 0.015) or ewc_nll_diff > 0.03:
        v_ea1 = "FALSIFIED"
    elif ns_beats_ewc_15x >= 2 and ewc_nll_diff <= 0.015:
        v_ea1 = "PASS"
    else:
        v_ea1 = "PARTIAL"

    # EA-2: vs kl_penalty (r_max = max(KL_ns / KL_klp) on {GSM8K, stdlib})
    klp_c = s3["ns_vs_kl_penalty"]
    klp_nll_diff = klp_c["target_nll_ns_minus_base"]["mean"]
    klp_speed = klp_c["speed_ratio_base_over_ns"]["mean"]
    r_max_klp = max(math.exp(-klp_c["kl_log_ratio"][su]["mean"]) for su in ("ood_gsm8k_kl", "ood_stdlib_kl"))
    if klp_speed < 1.0 or r_max_klp > 1.50 or klp_nll_diff > 0.03:
        v_ea2 = "FALSIFIED"
    elif klp_speed >= 1.35 and r_max_klp <= 1.15 and klp_nll_diff <= 0.015:
        v_ea2 = "PASS"
    else:
        v_ea2 = "PARTIAL"

    # EA-3: vs anchor_replay_10pct (OOD ratios = KL_ns / KL_rep; two-sided p_2s on in-dist fineweb)
    rep_c = s3["ns_vs_anchor_replay_10pct"]
    rep_nll_diff = rep_c["target_nll_ns_minus_base"]["mean"]
    rep_speed = rep_c["speed_ratio_base_over_ns"]["mean"]
    ood_rs = [math.exp(-rep_c["kl_log_ratio"][su]["mean"]) for su in ("ood_gsm8k_kl", "ood_stdlib_kl")]
    min_ood_r, max_ood_r = min(ood_rs), max(ood_rs)
    any_ood_p1s = any(rep_c["kl_log_ratio"][su]["p_1s"] < 0.05 for su in ("ood_gsm8k_kl", "ood_stdlib_kl"))
    if min_ood_r > 1.50 or (min_ood_r > 1.0 and rep_speed < 1.0):
        v_ea3 = "FALSIFIED"
    elif rep_nll_diff <= 0.015 and ((max_ood_r < 1.0 and any_ood_p1s) or (max_ood_r <= 1.15 and rep_speed >= 1.15)):
        v_ea3 = "PASS"
    else:
        v_ea3 = "PARTIAL"

    # EA-4: Target SQL Non-Inferiority vs uf
    ret_uf = [100.0 * (base_nll - _get_arm(sk, "nullspace_lora")["target_val_nll"]["mean_nll"]) / max(base_nll - _get_arm(sk, "unconstrained_frozen_a")["target_val_nll"]["mean_nll"], 1e-9) for sk in skeys]
    ex_lags_uf = [100.0 * (_get_arm(sk, "unconstrained_frozen_a")["sql_ex"]["ex_acc"] - _get_arm(sk, "nullspace_lora")["sql_ex"]["ex_acc"]) for sk in skeys]
    if (sum(ret_uf) / len(ret_uf)) < 80.0 or (sum(ex_lags_uf) / len(ex_lags_uf)) > 5.0:
        v_ea4 = "FALSIFIED"
    elif all(x >= 90.0 for x in ret_uf) and all(x <= 3.0 for x in ex_lags_uf):
        v_ea4 = "PASS"
    else:
        v_ea4 = "PARTIAL"

    # Level-1 per-seed item-level stats for all 3 external baselines
    l1: dict[str, Any] = {}
    for sk in skeys:
        ns_d = _get_arm(sk, "nullspace_lora")
        l1[sk] = {}
        for ref_arm in EXTERNAL_ARMS:
            rd = _get_arm(sk, ref_arm)
            l1[sk][f"ns_vs_{ref_arm}"] = {su: core._paired_item_kl_stats(rd[su], ns_d[su]) for su in suites}

    # Timing overhead anchor: nullspace_lora vs uf_timing across all 3 seeds
    ns_vs_uf_step_overhead_pct = [
        100.0 * (float(seed_results[sk]["arms"]["nullspace_lora"]["step_sec_median"]) / max(float(seed_results[sk]["arms"]["uf_timing"]["step_sec_median"]), 1e-9) - 1.0)
        for sk in skeys
    ]

    return {
        "precondition_4_0": precond,
        "s3_df2": s3,
        "s2_137_2026_df1_diagnostic": s2,
        "in_dist_fineweb_replay_p_2s": rep_c["kl_log_ratio"]["anchor_heldout"]["p_2s"],
        "ns_vs_uf_step_overhead_pct": {"per_seed": ns_vs_uf_step_overhead_pct, "mean": math.fsum(ns_vs_uf_step_overhead_pct) / len(ns_vs_uf_step_overhead_pct)},
        "level1_within_seed": l1,
        "s42_ab_controls_summary": {
            k: {
                "val_nll": v["target_val_nll"]["mean_nll"],
                "sql_ex": v["sql_ex"]["ex_acc"],
                "anchor_kl": v["anchor_heldout"]["kl_mean"],
                "ood_gsm8k_kl": v["ood_gsm8k_kl"]["kl_mean"],
                "ood_stdlib_kl": v["ood_stdlib_kl"]["kl_mean"],
                "step_sec_median": v["step_sec_median"],
            }
            for k, v in s42_ab_controls.items()
        },
        "ea4_target_nll_retention_pct": ret_uf,
        "ea4_sql_ex_lag_pp": ex_lags_uf,
        "verdicts": {"EA-1": v_ea1, "EA-2": v_ea2, "EA-3": v_ea3, "EA-4": v_ea4},
    }


def _strip_per_item_except_kl(arm_d: dict[str, Any]) -> dict[str, Any]:
    """Keep full per_item_kl on the 3 KL suites & sql_ex per_item_ex; drop heavy MMLU/TQA/val_nll per-item lists so Exp A JSON stays ~773 KiB."""
    out = dict(arm_d)
    for su in ("target_val_nll", "mmlu", "truthful_qa", "gsm8k_retention"):
        if isinstance(out.get(su), dict):
            out[su] = {k: v for k, v in out[su].items() if not k.startswith("per_item_")}
    for su in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl"):
        if isinstance(out.get(su), dict):
            out[su] = {k: v for k, v in out[su].items() if k != "per_item_nll_delta"}
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Exp A: 3-seed external retention baselines vs NullSpace-LoRA")
    ap.add_argument("--smoke", action="store_true", help="Run ~85s Guardrail-#1 KL parity, MC-1 EWC & VRAM<=20.49 GiB gate")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--gen-batch-size", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=Path(".sft_bench_cache"))
    ap.add_argument("--data-bundle", type=Path, default=None)
    ap.add_argument("--exp2-json", type=Path, default=DEFAULT_EXP2_JSON)
    ap.add_argument("--out", type=Path, default=Path(".sft_bench_cache/sft_baselines_qwen25_7b.json"))
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    arm_f_meta = _check_arm_f_location()
    torch, _, _, arm_f = core._ml()

    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    eff_bs = 8
    micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else (2 if tot_vram_gib >= 26.0 else 1)
    gen_bs = args.gen_batch_size if args.gen_batch_size > 0 else (12 if tot_vram_gib >= 26.0 else 8)
    assert eff_bs % micro_bs == 0

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    model, tok = core.load_model_and_tokenizer(offline=args.offline)
    bundle, bundle_sha = core.build_or_load_data_bundle(args.cache_dir, tok, data_bundle=args.data_bundle, offline=args.offline)
    if args.smoke:
        return run_exp_a_smoke(model, tok, bundle, bundle_sha, args.out, args.cache_dir, micro_bs, gen_bs)

    exp2_data = json.loads(args.exp2_json.read_text(encoding="utf-8"))
    assert exp2_data["meta"]["data_bundle_sha256"] == bundle_sha, "Exp 2 JSON bundle SHA mismatch"
    ns_s42_nll = float(exp2_data["seeds"]["42"]["arms"]["nullspace_lora"]["target_val_nll"]["mean_nll"])
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    steps = int(args.steps)
    cfg_sha = core.make_cfg_sha256({"exp": "A_v3", "model_rev": core.MODEL_REV, "bundle_sha": bundle_sha, "arm_f_sha": arm_f_meta["arm_f_sha256"], "steps": steps, "lr": args.lr, "micro_bs": micro_bs})

    train_enc = core.encode_sql_sft_items(tok, bundle["sft_train"])
    val_enc = core.encode_sql_sft_items(tok, bundle["sft_val"])
    tqa_enc = core.preencode_tqa_items(tok, bundle["truthful_qa"])
    ckpt_dir = args.out.parent / "ckpts_expA"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Base logits cache for batched MMLU / TQA
    base_ckpt = ckpt_dir / "base_eval_logits.json"
    base_loaded = core.load_ckpt_if_matching(base_ckpt, cfg_sha, args.resume)
    a0_42, a0_42_sha = core.init_seed_weights(model, 42)
    core.restore_seed_weights(model, a0_42)
    if base_loaded is not None:
        base_mmlu_lp, base_tqa_sum = base_loaded["base_mmlu_abcd_lp"], base_loaded["base_tqa_sum"]
        print("[expA] Resumed base_eval_logits.json", flush=True)
    else:
        print("[expA] Computing base MMLU/TQA caches...", flush=True)
        _, base_mmlu_lp = core.eval_mmlu(model, tok, bundle["mmlu"], batch_size=8, force_zero_check=True)
        _, base_tqa_sum = core.eval_truthfulqa(model, tok, tqa_enc, chunk_size=16, force_zero_check=True)
        core.atomic_write_json(base_ckpt, {"cfg_sha256": cfg_sha, "base_mmlu_abcd_lp": base_mmlu_lp, "base_tqa_sum": base_tqa_sum})

    def _batch_order(s: int) -> list[int]:
        rng = random.Random(s * 10007 + 17)
        pool = list(range(len(train_enc)))
        rng.shuffle(pool)
        return pool[: steps * eff_bs]

    # Phase A1: Blinded seed=42 sweeps (val_nll-only) + guaranteed GPU thermal soak
    sweep_ckpt = ckpt_dir / "phase_a1_sweeps.json"
    sw_loaded = core.load_ckpt_if_matching(sweep_ckpt, cfg_sha, args.resume)
    if sw_loaded is not None:
        sweeps = sw_loaded["sweeps"]
        beta_star, lam_star = float(sw_loaded["beta_star"]), float(sw_loaded["lam_star"])
        print(f"[expA] Resumed Phase A1 sweeps: beta*={beta_star}, lam*={lam_star}", flush=True)
    else:
        print("[expA] Phase A1: Running blinded seed=42 beta/lambda sweeps (thermal soak)...", flush=True)
        bo42 = _batch_order(42)
        sweeps: dict[str, list[dict[str, Any]]] = {"kl_penalty": [], "ewc_diag_lora": []}

        def _select_hparam(rows: list[dict[str, Any]], key: str) -> float:
            elig = [r for r in rows if float(r["val_nll"]) <= ns_s42_nll + 0.010]
            if elig:
                return float(max(elig, key=lambda r: float(r[key]))[key])
            return float(min(rows, key=lambda r: float(r["val_nll"]))[key])

        # KL penalty sweep
        for bv in (0.05, 0.25, 1.00):
            print(f"[expA] Sweep kl_penalty beta={bv}...", flush=True)
            r = train_and_eval_baseline_arm(
                model=model, tok=tok, arm="kl_penalty", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc,
                batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp,
                base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", beta=bv, frozen_a=True,
            )
            sweeps["kl_penalty"].append({"beta": bv, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        if sweeps["kl_penalty"][-1]["val_nll"] <= ns_s42_nll + 0.005:
            print("[expA] Sweep kl_penalty ceiling extension beta=4.0...", flush=True)
            r = train_and_eval_baseline_arm(model=model, tok=tok, arm="kl_penalty", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc, batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", beta=4.0, frozen_a=True)
            sweeps["kl_penalty"].append({"beta": 4.0, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        elif sweeps["kl_penalty"][0]["val_nll"] > ns_s42_nll + 0.010:
            print("[expA] Sweep kl_penalty floor extension beta=0.01...", flush=True)
            r = train_and_eval_baseline_arm(model=model, tok=tok, arm="kl_penalty", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc, batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", beta=0.01, frozen_a=True)
            sweeps["kl_penalty"].append({"beta": 0.01, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        beta_star = _select_hparam(sweeps["kl_penalty"], "beta")

        # EWC sweep (calibrate F_B once for sweep; Phase A2 recalibrates cold per seed!)
        core.restore_seed_weights(model, a0_42)
        arm_f.freeze_lora_a(model)
        f42_sw, _ = calibrate_mc1_true_fisher(model, tok, bundle["anchor_calib"], seed=42)
        for lv in (0.01, 0.05, 0.25, 1.0):
            print(f"[expA] Sweep ewc_diag_lora lam={lv}...", flush=True)
            r = train_and_eval_baseline_arm(
                model=model, tok=tok, arm="ewc_diag_lora", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc,
                batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp,
                base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", lam=lv, frozen_a=True, f_norm_gpu=f42_sw,
            )
            sweeps["ewc_diag_lora"].append({"lam": lv, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        if sweeps["ewc_diag_lora"][-1]["val_nll"] <= ns_s42_nll + 0.005:
            print("[expA] Sweep ewc_diag_lora ceiling extension lam=4.0...", flush=True)
            r = train_and_eval_baseline_arm(model=model, tok=tok, arm="ewc_diag_lora", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc, batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", lam=4.0, frozen_a=True, f_norm_gpu=f42_sw)
            sweeps["ewc_diag_lora"].append({"lam": 4.0, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        elif sweeps["ewc_diag_lora"][0]["val_nll"] > ns_s42_nll + 0.010:
            print("[expA] Sweep ewc_diag_lora floor extension lam=0.002...", flush=True)
            r = train_and_eval_baseline_arm(model=model, tok=tok, arm="ewc_diag_lora", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc, batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="sweep_val_only", lam=0.002, frozen_a=True, f_norm_gpu=f42_sw)
            sweeps["ewc_diag_lora"].append({"lam": 0.002, "val_nll": r["target_val_nll"]["mean_nll"], "train_loss_last": r["train_loss_last"], "wall_sec": r["wall_sec"], "peak_train_reserved_gib": r["peak_train_reserved_gib"]})
        del f42_sw
        gc.collect()
        torch.cuda.empty_cache()
        lam_star = _select_hparam(sweeps["ewc_diag_lora"], "lam")
        core.atomic_write_json(sweep_ckpt, {"cfg_sha256": cfg_sha, "ns_s42_val_nll": ns_s42_nll, "sweeps": sweeps, "beta_star": beta_star, "lam_star": lam_star})
        print(f"[expA] Phase A1 complete: beta*={beta_star}, lam*={lam_star} (ns_s42_nll={ns_s42_nll:.5f})", flush=True)

    # Phase A2: Pure 5-Arm Latin Square across all 3 seeds
    seed_results: dict[str, dict[str, Any]] = {}
    s42_parity_bridge: dict[str, Any] = {}
    for s_idx, seed in enumerate(seeds):
        sk = str(seed)
        a0_snap, a0_sha = core.init_seed_weights(model, seed)
        assert a0_sha == exp2_data["seeds"][sk]["a0_sha256"], f"Seed {seed} a0_sha mismatch vs Exp 2"
        bo = _batch_order(seed)
        order = list(LATIN_BASE_ORDER[s_idx:] + LATIN_BASE_ORDER[:s_idx])
        arms_out: dict[str, Any] = {}

        for arm in order:
            ac_p = ckpt_dir / f"s{seed}_{arm}.json"
            loaded = core.load_ckpt_if_matching(ac_p, cfg_sha, args.resume)
            if loaded is not None:
                arms_out[arm] = loaded["arm_data"]
                print(f"[expA] Resumed s{seed} {arm}", flush=True)
                continue

            ev_mode = "train_only" if (arm == "uf_timing" or (arm == "nullspace_lora" and seed != 42)) else "full"
            projs, f_gpu, c_meta = None, None, None
            if arm == "nullspace_lora":
                core.restore_seed_weights(model, a0_snap)
                t_c = time.monotonic()
                core._cuda_sync()
                projs, c_meta = arm_f.calibrate_arm_f_projectors(model, tok, bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=None)
                core._cuda_sync()
                c_meta["calib_sec"] = round(time.monotonic() - t_c, 3)
            elif arm == "ewc_diag_lora":
                core.restore_seed_weights(model, a0_snap)
                arm_f.freeze_lora_a(model)
                f_gpu, c_meta = calibrate_mc1_true_fisher(model, tok, bundle["anchor_calib"], seed=seed)

            print(f"[expA] Phase A2 seed={seed} arm={arm} eval_mode={ev_mode} (Latin order pos={order.index(arm)})...", flush=True)
            res = train_and_eval_baseline_arm(
                model=model, tok=tok, arm=arm, seed=seed, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, train_encoded=train_enc,
                batch_order=bo, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp,
                base_tqa_sum=base_tqa_sum, eval_mode=ev_mode, beta=beta_star, lam=lam_star, frozen_a=True,
                projectors_cpu=projs, f_norm_gpu=f_gpu, calib_meta=c_meta,
            )
            del projs, f_gpu
            gc.collect()
            torch.cuda.empty_cache()
            res_slim = _strip_per_item_except_kl(res)
            arms_out[arm] = res_slim
            core.atomic_write_json(ac_p, {"cfg_sha256": cfg_sha, "arm_data": res_slim})

        if seed == 42:
            ns_br = arms_out["nullspace_lora"]
            ns_e2 = exp2_data["seeds"]["42"]["arms"]["nullspace_lora"]
            d_loss0 = abs(ns_br["train_loss_first"] - ns_e2["train_loss_first"])
            d_kl = abs(ns_br["anchor_heldout"]["kl_mean"] - ns_e2["anchor_heldout"]["kl_mean"])
            d_nll = abs(ns_br["target_val_nll"]["mean_nll"] - ns_e2["target_val_nll"]["mean_nll"])
            d_ex = abs(ns_br["sql_ex"]["ex_acc"] - ns_e2["sql_ex"]["ex_acc"])
            s42_parity_bridge = {
                "a0_sha_match": ns_br["a0_sha256_after"] == ns_e2["a0_sha256_after"] == a0_sha,
                "abs_diff_loss0": d_loss0, "abs_diff_anchor_kl": d_kl, "abs_diff_val_nll": d_nll, "abs_diff_sql_ex": d_ex,
                "passed": bool(d_loss0 <= 1e-4 and d_kl <= 1e-4 and d_nll <= 1.5e-3 and d_ex <= 0.01),
            }
            print(f"[expA] s42 parity bridge: {s42_parity_bridge}", flush=True)
            assert s42_parity_bridge["passed"], f"s42 parity bridge failed: {s42_parity_bridge}"

        seed_results[sk] = {"seed": seed, "a0_sha256": a0_sha, "latin_order": order, "arms": arms_out}

    # 2 seed=42 trainable-A+B controls
    s42_ab_controls: dict[str, Any] = {}
    bo42 = _batch_order(42)
    for ab_arm, bv in (("anchor_replay_10pct_ab", 0.0), ("kl_penalty_ab", beta_star)):
        ac_p = ckpt_dir / f"s42_{ab_arm}.json"
        loaded = core.load_ckpt_if_matching(ac_p, cfg_sha, args.resume)
        if loaded is not None:
            s42_ab_controls[ab_arm] = loaded["arm_data"]
            print(f"[expA] Resumed {ab_arm}", flush=True)
        else:
            print(f"[expA] Running s42 A+B control {ab_arm} (beta={bv})...", flush=True)
            r = train_and_eval_baseline_arm(
                model=model, tok=tok, arm=ab_arm, seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc,
                batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp,
                base_tqa_sum=base_tqa_sum, eval_mode="full", beta=bv, frozen_a=False,
            )
            r_slim = _strip_per_item_except_kl(r)
            s42_ab_controls[ab_arm] = r_slim
            core.atomic_write_json(ac_p, {"cfg_sha256": cfg_sha, "arm_data": r_slim})

    # Optional +1 adjacent beta point for kl_penalty_ab ONLY if val_nll > ns+0.010 or < ns-0.003
    kl_ab_nll = float(s42_ab_controls["kl_penalty_ab"]["target_val_nll"]["mean_nll"])
    adj_beta = (beta_star * 0.25) if kl_ab_nll > ns_s42_nll + 0.010 else ((beta_star * 4.0) if kl_ab_nll < ns_s42_nll - 0.003 else None)
    if adj_beta is not None:
        ab_key = f"kl_penalty_ab_beta{adj_beta:g}"
        ac_p = ckpt_dir / f"s42_{ab_key}.json"
        loaded = core.load_ckpt_if_matching(ac_p, cfg_sha, args.resume)
        if loaded is not None:
            s42_ab_controls[ab_key] = loaded["arm_data"]
        else:
            print(f"[expA] Running adjacent s42 A+B control {ab_key}...", flush=True)
            r = train_and_eval_baseline_arm(
                model=model, tok=tok, arm="kl_penalty_ab", seed=42, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_42, a0_sha=a0_42_sha, train_encoded=train_enc,
                batch_order=bo42, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp,
                base_tqa_sum=base_tqa_sum, eval_mode="full", beta=adj_beta, frozen_a=False,
            )
            r_slim = _strip_per_item_except_kl(r)
            s42_ab_controls[ab_key] = r_slim
            core.atomic_write_json(ac_p, {"cfg_sha256": cfg_sha, "arm_data": r_slim})

    stats = compute_exp_a_stats(seeds, exp2_data, seed_results, s42_ab_controls)
    final_obj = {
        "schema_version": "nullspace_sft_baselines_v1",
        "wall_sec": round(time.monotonic() - t0, 2),
        "meta": {
            "model_id": core.MODEL_ID, "model_revision": core.MODEL_REV, "python_version": platform.python_version(),
            "torch_version": torch.__version__, "gpu_name": torch.cuda.get_device_name(0), "gpu_vram_gib": round(tot_vram_gib, 2),
            **arm_f_meta, "data_bundle_sha256": bundle_sha, "exp2_json_sha256": core.sha256_file(args.exp2_json),
            "script_sha256": core.sha256_file(Path(__file__).resolve()), "run_config_sha256": cfg_sha,
            "seeds": seeds, "opt_steps": steps, "lr": args.lr, "eff_bs": eff_bs, "micro_bs": micro_bs, "gen_bs": gen_bs,
            "beta_star": beta_star, "lam_star": lam_star, "s42_parity_bridge": s42_parity_bridge,
        },
        "phase_a1_sweeps_s42": sweeps,
        "seeds": seed_results,
        "s42_ab_controls": s42_ab_controls,
        "stats": stats,
    }
    out_sha = core.atomic_write_json(args.out, final_obj, max_depth=3)
    size_b = args.out.stat().st_size
    print(f"[expA] COMPLETE in {final_obj['wall_sec']:.1f}s | sha={out_sha[:16]} | size={size_b} B | verdicts={stats['verdicts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
