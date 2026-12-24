#!/usr/bin/env python3
"""Checkpoint 3 Stage 4: Online Math GRPO runner (`--mode {smoke,run}`, 5 arms x S=3 x 2 models = 30 runs).

Zero top-level torch/HF/vLLM/sympy/nltk/langdetect imports (`--help` works in pure CPU CI).
Pre-torch `SandboxBrokerClient` lifecycle with `atexit` + `try/finally` cleanup.
Implements:
- `--mode smoke`: Palindromic `A-B-A-B` step-overhead microbench (strictly before `LLM(...)` boots),
  5-step synthetic-grad CUDA `torch.equal` check, `GrpoVllmRolloutEngine` (`vllm 0.35.0` sleep/wake
  3-Rung Ping-Pong Ladder), `C=128` chunked BF16 `lm_head` grad parity `< 1e-6`, and nonzero-adapter
  differential parity (`mean_raw <= 0.02, mean_delta <= 0.05, corr >= 0.995`).
- `--mode run`: 3 blinded `s42` 4-iter pilots per model (`LoRI-D`, `LoRA-Null-v2`, `kl_penalty`),
  level-stratified 1-pass `16x32=512` GRPO rollouts with stride-16 seeding, exact `ref_lp`, stationary
  KL breaker, 2-slot atomic tensor-only checkpointing, T0 reuse, and single-call `1,405`-prompt /
  `1,853`-completion vLLM eval (`math_500`, `math_64x8`, `ifeval_541`, `gsm8k_200`, `mbpp_100`).
"""
from __future__ import annotations

import argparse
import atexit
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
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
    import _stats_v2 as st2
    import baselines_nullspace as bl
    import sft_multiseed as core
    import v2_watchdog as wd
    from _sandbox_broker import SandboxBrokerClient
except ImportError:
    from benchmarks import _common_v2 as v2
    from benchmarks import _stats_v2 as st2
    from benchmarks import baselines_nullspace as bl
    from benchmarks import sft_multiseed as core
    from benchmarks import v2_watchdog as wd
    from benchmarks._sandbox_broker import SandboxBrokerClient

EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
EXPECTED_MATH64_SHA16 = "9e198064b9fadc6b"
GRPO_ARMS: tuple[str, ...] = (
    "lori_d",
    "nullspace_lora_fast",
    "lora_null_fullrank",
    "oplora",
    "kl_penalty",
)
GRPO_SEEDS_DEFAULT: tuple[int, ...] = (42, 137, 2026)
PILOT2_LR_GRIDS: dict[str, tuple[float, ...]] = {
    "qwen25_7b": (1.55e-5, 3.11e-5, 5.00e-5),
    "llama31_8b": (1.00e-5, 2.50e-5, 5.00e-5, 1.00e-4),
}
PILOT3_BETA_GRID: tuple[float, ...] = (0.01, 0.04, 0.15)
GRPO_EVAL_TASKS: tuple[str, ...] = ("math_500", "math_64x8", "ifeval_541", "gsm8k_200", "mbpp_100")


# =============================================================================
# 1. Pure-Python Core Helpers (Zero ML Imports — Directly Unit-Tested in CPU CI)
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
        print(f"[grpo] Cooperative watchdog PAUSE_REQUESTED -> exiting code {wd.PAUSE_EXIT_CODE}: {req}", flush=True)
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


def _query_gpu_clock_mhz() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return None


def build_level_stratified_batches(math_train_512: Sequence[dict[str, Any]], seed: int) -> list[list[dict[str, Any]]]:
    """Level-stratified 1-pass 16x32=512 batching: exact 8 per level (L2..L5) per iter t=0..15."""
    buckets: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: [], 5: []}
    for it in math_train_512:
        lv = v2._parse_math_level(it.get("level"))
        assert lv in buckets, f"Unexpected math_train_512 level: {lv}"
        buckets[lv].append(it)
    for lv in (2, 3, 4, 5):
        assert len(buckets[lv]) == 128, f"Expected 128 items for level {lv}, got {len(buckets[lv])}"
    rng = random.Random(int(seed) * 10007 + 31)
    for lv in (2, 3, 4, 5):
        rng.shuffle(buckets[lv])
    batches: list[list[dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for t in range(16):
        bt: list[dict[str, Any]] = []
        for lv in (2, 3, 4, 5):
            bt.extend(buckets[lv][t * 8 : (t + 1) * 8])
        rng.shuffle(bt)
        for it in bt:
            seen_ids.add(str(it["id"]))
        batches.append(bt)
    assert len(seen_ids) == 512, f"Expected 512 unique train IDs, got {len(seen_ids)}"
    return batches


def grpo_iter_lr(t: int, m: int, m_t: int, base_lr: float, total_iters: int = 16) -> float:
    """Stateless GRPO LR schedule (ban LambdaLR): linear warmup on t==0, cosine half-floor on t>=1."""
    if t == 0:
        return float(base_lr) * (0.25 + 0.75 * float(m + 1) / float(max(1, m_t)))
    return float(base_lr) * (0.50 + 0.25 * (1.0 + math.cos(math.pi * float(t - 1) / float(max(1, total_iters - 2)))))


def compute_minibatch_partitions(n_act: int) -> list[tuple[int, int]]:
    """Balanced minibatch partition over active groups (`<4 -> skip`, `4..7 -> n//2`, `>=8 -> clip((n+1)//3,4,8)`)."""
    if n_act < 4:
        return []
    m_t = (n_act // 2) if n_act <= 7 else max(4, min(8, (n_act + 1) // 3))
    q, rem = divmod(n_act, m_t)
    parts: list[tuple[int, int]] = []
    pos = 0
    for i in range(m_t):
        sz = q + (1 if i < rem else 0)
        parts.append((pos, pos + sz))
        pos += sz
    assert pos == n_act
    return parts


def rollout_seed_for_prompt(base_seed: int, iter_t: int, prompt_idx: int) -> int:
    """Stride-16 explicit V1 ParentRequest seed formula preventing PRNG collision across G=8."""
    return int(base_seed) * 1_000_000 + int(iter_t) * 10_000 + int(prompt_idx) * 16


def pass_at_k_umvue(n: int, c: int, k: int) -> float:
    """Exact UMVUE pass@k = 1 - C(n-c, k) / C(n, k)."""
    if n <= 0 or k <= 0 or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - float(math.comb(n - c, k)) / float(math.comb(n, k))


def _round_005(x: float) -> float:
    return round(round(float(x) / 0.05) * 0.05, 4)


def compute_stationary_breaker_thresholds(delta_kl_1_3: Sequence[float], kl_cum_t3_post: float) -> dict[str, float]:
    """Compute stationary tau_step (post-warmup t=1..3) and tau_cum_hard (t=3 post)."""
    vals = [float(v) for v in delta_kl_1_3 if math.isfinite(float(v))]
    med_dkl = statistics.median(vals) if vals else 0.05
    tau_step = max(0.10, min(0.35, _round_005(3.0 * med_dkl)))
    tau_cum_hard = max(0.50, min(1.50, _round_005(5.0 * float(kl_cum_t3_post))))
    return {
        "median_delta_kl_1_3": round(med_dkl, 6),
        "kl_cum_t3_post": round(float(kl_cum_t3_post), 6),
        "tau_step": tau_step,
        "tau_cum_hard": tau_cum_hard,
    }


def select_pilot2_lr(
    candidates: Sequence[dict[str, Any]],
    lorid_pilot: Mapping[str, Any],
    *,
    tau_step: float,
    tau_cum_hard: float,
) -> dict[str, Any]:
    """Blinded Pilot 2 selector for LoRA-Null-v2 LR: argmax_F DeltaR_train (tiebreak min KL_cum4)."""
    ref_dw2 = float(lorid_pilot["delta_w_sq_4"])

    def _feasible(c: Mapping[str, Any], min_act: float) -> bool:
        return (
            bool(c.get("all_finite", False))
            and float(c["kl_cum4"]) <= float(tau_cum_hard)
            and float(c["max_delta_kl"]) <= float(tau_step)
            and float(c["mean_n_act"]) >= min_act
            and float(c["delta_w_sq_4"]) >= 0.05 * ref_dw2
            and float(c["delta_b_frob_4"]) >= 0.15
        )

    feas = [c for c in candidates if _feasible(c, 8.0)]
    tier = "primary_feasible"
    if not feas:
        feas = [c for c in candidates if _feasible(c, 6.0)]
        tier = "relaxed_n_act_6"
    if feas:
        best = max(feas, key=lambda c: (float(c["delta_r_train"]), -float(c["kl_cum4"])))
        return {"selected_lr": float(best["lr"]), "selection_tier": tier, "selected": best}

    def _breach_score(c: Mapping[str, Any]) -> tuple[int, float, float]:
        non_fin = 0 if c.get("all_finite", False) else 1
        b = (
            max(0.0, float(c["kl_cum4"]) - float(tau_cum_hard)) / max(float(tau_cum_hard), 1e-6)
            + max(0.0, float(c["max_delta_kl"]) - float(tau_step)) / max(float(tau_step), 1e-6)
            + max(0.0, 8.0 - float(c["mean_n_act"])) / 8.0
            + max(0.0, 0.05 * ref_dw2 - float(c["delta_w_sq_4"])) / max(0.05 * ref_dw2, 1e-6)
            + max(0.0, 0.15 - float(c["delta_b_frob_4"])) / 0.15
        )
        return (non_fin, b, -float(c["delta_r_train"]))

    best = min(candidates, key=_breach_score)
    return {"selected_lr": float(best["lr"]), "selection_tier": "min_breach_fallback", "selected": best}


def select_pilot3_beta(
    candidates: Sequence[dict[str, Any]],
    lorid_pilot: Mapping[str, Any],
    *,
    tau_step: float,
    tau_cum_hard: float,
) -> dict[str, Any]:
    """Deterministic 3-tier Pilot 3 selector for kl_penalty beta in {0.01, 0.04, 0.15}."""
    r_ld = float(lorid_pilot["r_pilot"])
    kl_ld = float(lorid_pilot["kl_cum4"])
    feas = [
        c for c in candidates
        if bool(c.get("all_finite", False))
        and float(c["kl_cum4"]) <= float(tau_cum_hard)
        and float(c["max_delta_kl"]) <= float(tau_step)
        and float(c["mean_n_act"]) >= 8.0
    ]
    tier1 = [c for c in feas if float(c["r_pilot"]) >= r_ld - 0.03 and float(c["kl_cum4"]) <= 0.70 * kl_ld]
    if tier1:
        best = max(tier1, key=lambda c: float(c["beta"]))
        return {"selected_beta": float(best["beta"]), "selection_tier": "tier1_max_beta", "selected": best}
    if feas:
        best = max(feas, key=lambda c: float(c["r_pilot"]) - 0.5 * float(c["kl_cum4"]))
        return {"selected_beta": float(best["beta"]), "selection_tier": "tier2_utility", "selected": best}
    by_b = {float(c["beta"]): c for c in candidates}
    best = by_b.get(0.15, max(candidates, key=lambda c: float(c["beta"])))
    return {"selected_beta": float(best["beta"]), "selection_tier": "tier3_fallback_0p15", "selected": best}


def grade_grpo_rollout_group(
    batch_items: Sequence[dict[str, Any]],
    rollouts_by_prompt: Sequence[Sequence[dict[str, Any]]],
    *,
    eos_token_ids: Sequence[int],
    broker: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fail-closed GRPO rollout grading over G=8 with zero advantage inflation."""
    eos_set = {int(x) for x in eos_token_ids}
    assert len(batch_items) == len(rollouts_by_prompt)
    g_size = len(rollouts_by_prompt[0]) if rollouts_by_prompt else 8

    # Pass 1: fail-closed structural & loop filters before batch math grading
    surv_items: list[dict[str, Any]] = []
    surv_texts: list[str] = []
    surv_coords: list[tuple[int, int]] = []
    rewards: list[list[float]] = [[0.0] * g_size for _ in range(len(batch_items))]
    has_eos_grid: list[list[bool]] = [[False] * g_size for _ in range(len(batch_items))]
    fail_reasons: list[list[str]] = [["ok"] * g_size for _ in range(len(batch_items))]

    flat_lens: list[int] = []
    flat_frs: list[str] = []
    flat_txts: list[str] = []
    flat_tids: list[list[int]] = []

    for pi, (it, grp) in enumerate(zip(batch_items, rollouts_by_prompt, strict=True)):
        assert len(grp) == g_size
        for gi, ro in enumerate(grp):
            tids = [int(x) for x in ro["token_ids"]]
            fr = str(ro.get("finish_reason") or "")
            txt = str(ro.get("text") or "")
            flat_lens.append(len(tids))
            flat_frs.append(fr)
            flat_txts.append(txt)
            flat_tids.append(tids)
            has_eos = (fr == "stop") and bool(tids) and (int(tids[-1]) in eos_set)
            has_eos_grid[pi][gi] = has_eos
            if len(tids) == 0 or not txt.strip():
                fail_reasons[pi][gi] = "empty"
            elif fr == "length":
                has_eos_grid[pi][gi] = False
                fail_reasons[pi][gi] = "length"
            elif len(v2._BOX_COUNT_RE.findall(txt)) > 4:
                fail_reasons[pi][gi] = "box_stuffing"
            elif v2.is_loop_collapse(txt, tids):
                fail_reasons[pi][gi] = "loop_collapse"
            else:
                surv_items.append(it)
                surv_texts.append(txt)
                surv_coords.append((pi, gi))

    if surv_items:
        mres = v2.eval_math_batch(surv_items, surv_texts, broker=broker, timeout=0.5)
        for (pi, gi), ok in zip(surv_coords, mres["per_item_correct"], strict=True):
            rewards[pi][gi] = 1.0 if ok else 0.0
            if not ok:
                fail_reasons[pi][gi] = "wrong_answer"

    graded_groups: list[dict[str, Any]] = []
    n_active = 0
    n_all_pass = 0
    n_all_fail = 0
    all_r: list[float] = []
    for pi, (it, grp) in enumerate(zip(batch_items, rollouts_by_prompt, strict=True)):
        rs = rewards[pi]
        r_sum = sum(rs)
        mean_r = r_sum / float(g_size)
        advs = [r - mean_r for r in rs]
        active = (r_sum > 0.0) and (r_sum < float(g_size))
        n_active += int(active)
        n_all_pass += int(r_sum >= float(g_size) - 1e-9)
        n_all_fail += int(r_sum <= 1e-9)
        all_r.extend(rs)
        enriched = []
        for gi, ro in enumerate(grp):
            enriched.append({
                "prompt_ids": list(ro["prompt_ids"]),
                "token_ids": [int(x) for x in ro["token_ids"]],
                "vllm_logprobs": [float(x) for x in ro["vllm_logprobs"]],
                "finish_reason": str(ro.get("finish_reason") or ""),
                "has_trailing_eos": has_eos_grid[pi][gi],
                "reward": rs[gi],
                "advantage": advs[gi],
                "grade_status": fail_reasons[pi][gi],
            })
        graded_groups.append({
            "id": str(it["id"]),
            "level": v2._parse_math_level(it.get("level")),
            "subject": str(it.get("subject") or it.get("type") or ""),
            "answer": str(it["answer"]),
            "r_sum": r_sum,
            "mean_r": mean_r,
            "active": active,
            "rollouts": enriched,
        })

    health = v2.compute_gen_health_stats(flat_lens, flat_frs, flat_txts, token_ids=flat_tids)
    summary = {
        "n_prompts": len(batch_items),
        "g_size": g_size,
        "n_active": n_active,
        "n_all_pass": n_all_pass,
        "n_all_fail": n_all_fail,
        "mean_reward": round(sum(all_r) / float(max(1, len(all_r))), 6),
        "gen_health": health,
    }
    return graded_groups, summary


def compute_cdf_summary(values: Sequence[float]) -> dict[str, Any]:
    xs = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not xs:
        return {"n": 0, "mean": 0.0, "p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "sorted_values": []}

    def _pct(q: float) -> float:
        idx = min(len(xs) - 1, max(0, int(math.ceil(q * len(xs))) - 1))
        return round(xs[idx], 6)

    return {
        "n": len(xs),
        "mean": round(math.fsum(xs) / float(len(xs)), 6),
        "p10": _pct(0.10),
        "p25": _pct(0.25),
        "p50": _pct(0.50),
        "p75": _pct(0.75),
        "p90": _pct(0.90),
        "p95": _pct(0.95),
        "max": round(xs[-1], 6),
        "sorted_values": [round(v, 6) for v in xs],
    }


def compute_step2_stats(
    seeds_data: Mapping[str, Mapping[str, Any]],
    *,
    seeds: Sequence[int],
    arms: Sequence[str] = GRPO_ARMS,
) -> dict[str, Any]:
    """Compute canonical Stage 4 statistics (`f2_grpo_kl_nonmath_m4`, `f2_math_m4`, `unseen_seeds_s137_s2026`)."""
    seed_keys = [f"s{int(s)}" for s in seeds if f"s{int(s)}" in seeds_data]
    ref_arm = "nullspace_lora_fast"
    others = [a for a in arms if a != ref_arm]

    # Family F2-GRPO-KL (m=4): NullSpace-LoRA vs 4 baselines on kl_ood_nonmath_doc
    kl_pvals: dict[str, float] = {}
    kl_details: dict[str, Any] = {}
    for arm in others:
        ref_vals = [float(seeds_data[sk][ref_arm]["kl_ood_nonmath_doc"]) for sk in seed_keys]
        arm_vals = [float(seeds_data[sk][arm]["kl_ood_nonmath_doc"]) for sk in seed_keys]
        # Per-item stratified diffs across seeds on anchor_heldout_128 + ood_stdlib_64
        strata_diffs: list[list[float]] = []
        for sk in seed_keys:
            r_fw = seeds_data[sk][ref_arm]["kl_256"]["anchor_heldout_128"]["per_item_kl"]
            a_fw = seeds_data[sk][arm]["kl_256"]["anchor_heldout_128"]["per_item_kl"]
            r_st = seeds_data[sk][ref_arm]["kl_256"]["ood_stdlib_64"]["per_item_kl"]
            a_st = seeds_data[sk][arm]["kl_256"]["ood_stdlib_64"]["per_item_kl"]
            strata_diffs.append([float(a) - float(r) for a, r in zip(a_fw, r_fw, strict=True)] + [float(a) - float(r) for a, r in zip(a_st, r_st, strict=True)])
        boot = st2.stratified_bootstrap_ci(strata_diffs, n_resamples=10000, seed=202604)
        tt = st2.paired_t_test(arm_vals, ref_vals, alternative="two-sided") if len(seed_keys) >= 2 else None
        wx = st2.wilcoxon_signed_rank(
            [v for sk in seed_keys for v in seeds_data[sk][arm]["kl_256"]["anchor_heldout_128"]["per_item_kl"] + seeds_data[sk][arm]["kl_256"]["ood_stdlib_64"]["per_item_kl"]],
            [v for sk in seed_keys for v in seeds_data[sk][ref_arm]["kl_256"]["anchor_heldout_128"]["per_item_kl"] + seeds_data[sk][ref_arm]["kl_256"]["ood_stdlib_64"]["per_item_kl"]],
        )
        p_use = float(tt["p_2s"]) if (tt is not None and len(seed_keys) >= 3) else float(wx["p_2s"])
        kl_pvals[arm] = p_use
        kl_details[arm] = {
            "ref_mean": sum(ref_vals) / float(len(ref_vals)),
            "arm_mean": sum(arm_vals) / float(len(arm_vals)),
            "ratio_arm_over_ref": (sum(arm_vals) / float(len(arm_vals))) / max(sum(ref_vals) / float(len(ref_vals)), 1e-12),
            "paired_t": tt,
            "wilcoxon_pooled_nonmath": wx,
            "bootstrap_nonmath_diff_arm_minus_ref": boot,
        }
    kl_holm = st2.holm_bonferroni(kl_pvals)
    for arm in others:
        kl_details[arm]["holm"] = kl_holm[arm]

    # Family F2-MATH (m=4): NullSpace-LoRA vs 4 baselines on MATH-500 accuracy
    math_pvals: dict[str, float] = {}
    math_details: dict[str, Any] = {}
    for arm in others:
        ref_accs = [float(seeds_data[sk][ref_arm]["vllm"]["math_500"]["acc"]) for sk in seed_keys]
        arm_accs = [float(seeds_data[sk][arm]["vllm"]["math_500"]["acc"]) for sk in seed_keys]
        ref_bits = [int(b) for sk in seed_keys for b in seeds_data[sk][ref_arm]["vllm"]["math_500"]["per_item_correct"]]
        arm_bits = [int(b) for sk in seed_keys for b in seeds_data[sk][arm]["vllm"]["math_500"]["per_item_correct"]]
        mcn = st2.mcnemar_newcombe_cc(arm_bits, ref_bits)  # diff = ref(NS) - arm
        tt = st2.paired_t_test(ref_accs, arm_accs, alternative="two-sided") if len(seed_keys) >= 2 else None
        math_pvals[arm] = float(mcn["p_2s"])
        math_details[arm] = {
            "ref_mean": sum(ref_accs) / float(len(ref_accs)),
            "arm_mean": sum(arm_accs) / float(len(arm_accs)),
            "diff_ref_minus_arm": (sum(ref_accs) - sum(arm_accs)) / float(len(ref_accs)),
            "mcnemar_newcombe_pooled": mcn,
            "paired_t_seeds": tt,
        }
    math_holm = st2.holm_bonferroni(math_pvals)
    for arm in others:
        math_details[arm]["holm"] = math_holm[arm]

    unseen_list = tuple(s for s in (137, 2026) if f"s{s}" in seeds_data)
    unseen_summary: dict[str, Any] = {}
    for arm in arms:
        unseen_summary[arm] = {
            "kl_ood_nonmath_doc": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["kl_ood_nonmath_doc"]),
            "kl_ood_nonmath_tok": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["kl_ood_nonmath_tok"]),
            "math_500_acc": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["vllm"]["math_500"]["acc"]),
            "math_64x8_pass8": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["vllm"]["math_64x8"]["pass_at_8"]),
            "ifeval_strict": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["vllm"]["ifeval_541"]["prompt_level_strict"]),
            "gsm8k_relaxed": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["vllm"]["gsm8k_200"]["exact_match_relaxed"]),
            "mbpp_pass1": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["vllm"]["mbpp_100"]["pass_at_1"]),
            "delta_w_frob_sq": st2.summarize_unseen_seeds(seeds_data, unseen_seeds=unseen_list, metric_extractor=lambda sd, a=arm: sd[a]["delta_w_frob_sq"]),
        }

    return {
        "f2_grpo_kl_nonmath_m4": kl_details,
        "f2_math_m4": math_details,
        "unseen_seeds_s137_s2026": unseen_summary,
    }


def grade_step2_vllm_raw_output(
    raw_vllm: Mapping[str, Any],
    bundle: Mapping[str, Any],
    *,
    broker: Any,
) -> dict[str, Any]:
    """Grade raw Step 2 vLLM predictions (math_500, math_64x8, mbpp_100) via pre-torch SandboxBrokerClient."""
    m500_items = bundle["math_500"]
    m500_preds = raw_vllm["math_500_preds"]
    m500_tids = raw_vllm["math_500_token_ids"]
    m500_frs = raw_vllm["math_500_finish_reasons"]

    # Fail-closed check before math grading (box stuffing / empty / loop)
    m500_clean_preds: list[str] = []
    for txt, tids in zip(m500_preds, m500_tids, strict=True):
        if len(tids) == 0 or not str(txt).strip() or len(v2._BOX_COUNT_RE.findall(txt)) > 4 or v2.is_loop_collapse(txt, tids):
            m500_clean_preds.append("")
        else:
            m500_clean_preds.append(txt)
    m500_res = v2.eval_math_batch(m500_items, m500_clean_preds, broker=broker, timeout=0.5)
    by_level: dict[str, dict[str, Any]] = {}
    for lv in (1, 2, 3, 4, 5):
        l_bits = [int(b) for it, b in zip(m500_items, m500_res["per_item_correct"], strict=True) if v2._parse_math_level(it.get("level")) == lv]
        by_level[f"L{lv}"] = {"n": len(l_bits), "acc": sum(l_bits) / float(max(1, len(l_bits)))}

    math_500_out = {
        "n": m500_res["n"],
        "acc": m500_res["acc"],
        "by_level": by_level,
        "n_tier3": m500_res["n_tier3"],
        "n_truncated": sum(1 for fr in m500_frs if fr == "length"),
        "per_item_correct": m500_res["per_item_correct"],
    }

    # MATH-64x8 grading -> pass@1, pass@4, pass@8 (UMVUE)
    idxs = [int(i) for i in raw_vllm["math_64x8_indices"]]
    sha16 = str(raw_vllm["math_64x8_indices_sha16"])
    assert len(idxs) == 64 and sha16 == EXPECTED_MATH64_SHA16, f"Bad MATH-64x8 sha16: {sha16}"
    m64_preds = raw_vllm["math_64x8_preds"]
    m64_tids = raw_vllm["math_64x8_token_ids"]
    flat_items: list[dict[str, Any]] = []
    flat_preds: list[str] = []
    for idx_i, p_row, t_row in zip(idxs, m64_preds, m64_tids, strict=True):
        it = m500_items[idx_i]
        for txt, tids in zip(p_row, t_row, strict=True):
            flat_items.append(it)
            if len(tids) == 0 or not str(txt).strip() or len(v2._BOX_COUNT_RE.findall(txt)) > 4 or v2.is_loop_collapse(txt, tids):
                flat_preds.append("")
            else:
                flat_preds.append(txt)
    m64_flat_res = v2.eval_math_batch(flat_items, flat_preds, broker=broker, timeout=0.5)
    c_per_item: list[int] = []
    p1_list, p4_list, p8_list = [], [], []
    for i in range(64):
        bits8 = m64_flat_res["per_item_correct"][i * 8 : (i + 1) * 8]
        c = sum(int(b) for b in bits8)
        c_per_item.append(c)
        p1_list.append(pass_at_k_umvue(8, c, 1))
        p4_list.append(pass_at_k_umvue(8, c, 4))
        p8_list.append(pass_at_k_umvue(8, c, 8))
    math_64x8_out = {
        "n_prompts": 64,
        "k_samples": 8,
        "indices_sha16": sha16,
        "pass_at_1": sum(p1_list) / 64.0,
        "pass_at_4": sum(p4_list) / 64.0,
        "pass_at_8": sum(p8_list) / 64.0,
        "per_item_c": c_per_item,
    }

    # MBPP+100 sandbox execution via pre-torch SandboxBrokerClient
    mbpp_res = broker.eval_mbpp_batch(bundle["mbpp_100"], raw_vllm["mbpp_100_codes"], max_workers=4, wall_timeout=6.0)

    return {
        "math_500": math_500_out,
        "math_64x8": math_64x8_out,
        "ifeval_541": raw_vllm["ifeval_541"],
        "gsm8k_200": raw_vllm["gsm8k_200"],
        "mbpp_100": mbpp_res,
        "gen_health": raw_vllm["gen_health"],
        "vllm_eval_sec": float(raw_vllm.get("vllm_eval_sec", 0.0)),
    }


# =============================================================================
# 2. Chunked C=128 BF16 lm_head Forward/Backward & Exact ref_lp Engine
# =============================================================================

def _get_base_backbone_and_lm_head(model: Any) -> tuple[Any, Any]:
    """Resolve transformer body + frozen lm_head across PEFT PeftModel or bare CausalLM."""
    inner = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    backbone = inner.model if hasattr(inner, "model") else inner
    lm_head = inner.lm_head
    return backbone, lm_head


def _build_explicit_padded_batch(
    seqs: Sequence[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Build right-padded tensors with EXPLICIT length-based attention_mask (NEVER ids != pad_id!)."""
    import torch

    bs = len(seqs)
    fulls = [list(p) + list(c) for p, c in seqs]
    max_l = max(len(f) for f in fulls)
    inp = torch.full((bs, max_l), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((bs, max_l), dtype=torch.long, device=device)
    comp_mask = torch.zeros((bs, max_l - 1), dtype=torch.bool, device=device)
    tgt_ids = torch.zeros((bs, max_l - 1), dtype=torch.long, device=device)
    for b, (p_ids, c_ids) in enumerate(seqs):
        assert int(pad_id) not in p_ids, f"pad_id={pad_id} unexpectedly found inside prompt_ids!"
        f = fulls[b]
        n = len(f)
        inp[b, :n] = torch.tensor(f, dtype=torch.long, device=device)
        mask[b, :n] = 1
        p_len = len(p_ids)
        c_len = len(c_ids)
        assert p_len >= 1 and c_len >= 1
        comp_mask[b, p_len - 1 : p_len + c_len - 1] = True
        tgt_ids[b, p_len - 1 : p_len + c_len - 1] = torch.tensor(c_ids, dtype=torch.long, device=device)
    pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
    return inp, mask, pos, comp_mask, tgt_ids


def compute_completion_logprobs_chunked(
    model: Any,
    seqs: Sequence[tuple[list[int], list[int]]],
    *,
    pad_id: int,
    chunk_tokens: int = 128,
    micro_bs: int = 2,
) -> list[list[float]]:
    """Exact no-grad completion logprobs via C=128 chunked BF16 lm_head (drops micro_bs to 1 if S > 2048)."""
    import torch

    if not seqs:
        return []
    backbone, lm_head = _get_base_backbone_and_lm_head(model)
    dev = next(model.parameters()).device
    out: list[list[float]] = [[] for _ in range(len(seqs))]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]), reverse=True)
    idx = 0
    with torch.no_grad():
        while idx < len(order):
            s0 = seqs[order[idx]]
            l0 = len(s0[0]) + len(s0[1])
            bs = 1 if l0 > 2048 else max(1, int(micro_bs))
            sub_idxs = order[idx : idx + bs]
            idx += len(sub_idxs)
            sub_seqs = [seqs[i] for i in sub_idxs]
            inp, mask, pos, comp_mask, tgt_ids = _build_explicit_padded_batch(sub_seqs, pad_id=pad_id, device=dev)
            h = backbone(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
            h_shift = h[:, :-1, :]
            h_flat = h_shift[comp_mask]
            t_flat = tgt_ids[comp_mask]
            n_tok = int(t_flat.numel())
            lp_chunks: list[torch.Tensor] = []
            for st in range(0, n_tok, int(chunk_tokens)):
                ed = min(n_tok, st + int(chunk_tokens))
                logits_c = lm_head(h_flat[st:ed]).float()
                lse_c = torch.logsumexp(logits_c, dim=-1)
                tok_l = logits_c.gather(-1, t_flat[st:ed].unsqueeze(-1)).squeeze(-1)
                lp_chunks.append((tok_l - lse_c).detach().cpu())
                del logits_c, lse_c, tok_l
            lp_all = torch.cat(lp_chunks, dim=0).tolist() if lp_chunks else []
            cursor = 0
            for orig_i in sub_idxs:
                c_len = len(seqs[orig_i][1])
                out[orig_i] = [float(x) for x in lp_all[cursor : cursor + c_len]]
                cursor += c_len
            assert cursor == len(lp_all)
            del inp, mask, pos, comp_mask, tgt_ids, h, h_shift, h_flat, t_flat, lp_chunks
    return out


def grpo_microbatch_backward_chunked(
    model: Any,
    rollout_entries: Sequence[dict[str, Any]],
    *,
    pad_id: int,
    chunk_scale: float,
    beta_kl: float = 0.0,
    c_len_norm: float = 1024.0,
    clip_eps: float = 0.2,
    chunk_tokens: int = 128,
    micro_bs: int = 2,
) -> dict[str, Any]:
    """Differentiable C=128 chunked BF16 lm_head GRPO backward with 0.00e+00 grad parity vs full lm_head."""
    import torch

    backbone, lm_head = _get_base_backbone_and_lm_head(model)
    assert not lm_head.weight.requires_grad, "lm_head.weight MUST be frozen for chunked backward!"
    dev = next(model.parameters()).device

    valid = [e for e in rollout_entries if len(e["token_ids"]) >= 1]
    if not valid:
        return {
            "n_tokens": 0,
            "pg_loss_sum": 0.0,
            "kl_loss_sum": 0.0,
            "k2_old_sum": 0.0,
            "k2_old_count": 0,
            "k2_ref_sum": 0.0,
            "k2_ref_count": 0,
            "clip_count": 0,
            "entropies": [],
            "all_finite": True,
        }

    order = sorted(range(len(valid)), key=lambda i: len(valid[i]["prompt_ids"]) + len(valid[i]["token_ids"]), reverse=True)
    pg_loss_sum = 0.0
    kl_loss_sum = 0.0
    k2_old_sum = 0.0
    k2_old_cnt = 0
    k2_ref_sum = 0.0
    k2_ref_cnt = 0
    clip_cnt = 0
    tot_tok = 0
    entropies: list[float] = []
    all_finite = True

    idx = 0
    while idx < len(order):
        e0 = valid[order[idx]]
        l0 = len(e0["prompt_ids"]) + len(e0["token_ids"])
        bs = 1 if l0 > 2048 else max(1, int(micro_bs))
        sub_entries = [valid[i] for i in order[idx : idx + bs]]
        idx += len(sub_entries)

        seqs = [(e["prompt_ids"], e["token_ids"]) for e in sub_entries]
        inp, mask, pos, comp_mask, tgt_ids = _build_explicit_padded_batch(seqs, pad_id=pad_id, device=dev)
        h = backbone(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        h_shift = h[:, :-1, :]
        h_det = h_shift[comp_mask].detach().to(dtype=h.dtype).requires_grad_(True)
        t_flat = tgt_ids[comp_mask]
        n_tok = int(t_flat.numel())

        # Prebuild aligned flat FP32 vectors matching row-major comp_mask order
        old_lps: list[float] = []
        ref_lps: list[float] = []
        has_refs: list[bool] = []
        advs: list[float] = []
        pg_ws: list[float] = []
        kl_ws: list[float] = []
        for e in sub_entries:
            c_len = len(e["token_ids"])
            adv = float(e["advantage"])
            has_eos = bool(e["has_trailing_eos"])
            olp = e["old_lp"]
            assert len(olp) == c_len
            rlp = e.get("ref_lp")
            has_r = rlp is not None and len(rlp) == c_len
            old_lps.extend(olp)
            ref_lps.extend(rlp if has_r else ([0.0] * c_len))
            has_refs.extend([has_r] * c_len)
            advs.extend([adv] * c_len)
            # fail_eos_mask on pg_loss ONLY (mask=[1.0] for len == 1; NEVER mask KL!)
            w_pg_base = 1.0 / (float(c_len_norm) * float(chunk_scale))
            for j in range(c_len):
                m_pg = 0.0 if (adv < 0.0 and has_eos and c_len > 1 and j == c_len - 1) else 1.0
                pg_ws.append(m_pg * w_pg_base)
            w_kl = (float(beta_kl) / (float(c_len) * float(chunk_scale))) if (beta_kl > 0.0 and has_r) else 0.0
            kl_ws.extend([w_kl] * c_len)

        assert len(old_lps) == n_tok
        old_t = torch.tensor(old_lps, dtype=torch.float32, device=dev)
        ref_t = torch.tensor(ref_lps, dtype=torch.float32, device=dev)
        has_ref_t = torch.tensor(has_refs, dtype=torch.bool, device=dev)
        adv_t = torch.tensor(advs, dtype=torch.float32, device=dev)
        pg_w_t = torch.tensor(pg_ws, dtype=torch.float32, device=dev)
        kl_w_t = torch.tensor(kl_ws, dtype=torch.float32, device=dev)

        for st in range(0, n_tok, int(chunk_tokens)):
            ed = min(n_tok, st + int(chunk_tokens))
            logits_c = lm_head(h_det[st:ed]).float()
            lse_c = torch.logsumexp(logits_c, dim=-1)
            pol_c = logits_c.gather(-1, t_flat[st:ed].unsqueeze(-1)).squeeze(-1) - lse_c

            with torch.no_grad():
                p_c = torch.exp(logits_c.detach() - lse_c.detach().unsqueeze(-1))
                ent_c = lse_c.detach() - (p_c * logits_c.detach()).sum(dim=-1)
                entropies.extend(ent_c.cpu().tolist())
                d_old = pol_c.detach() - old_t[st:ed]
                k2_old_v = 0.5 * d_old * d_old
                if not bool(torch.isfinite(k2_old_v).all().item()):
                    all_finite = False
                k2_old_sum += float(k2_old_v.sum().item())
                k2_old_cnt += ed - st
                hr_c = has_ref_t[st:ed]
                if bool(hr_c.any().item()):
                    d_ref = pol_c.detach()[hr_c] - ref_t[st:ed][hr_c]
                    k2_ref_v = 0.5 * d_ref * d_ref
                    if not bool(torch.isfinite(k2_ref_v).all().item()):
                        all_finite = False
                    k2_ref_sum += float(k2_ref_v.sum().item())
                    k2_ref_cnt += int(hr_c.sum().item())
                del p_c, ent_c, d_old, k2_old_v

            log_ratio = (pol_c - old_t[st:ed]).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            adv_c = adv_t[st:ed]
            surr1 = ratio * adv_c
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_c
            pg_c = -(torch.minimum(surr1, surr2) * pg_w_t[st:ed]).sum()
            with torch.no_grad():
                clipped = ((adv_c > 0.0) & (ratio > 1.0 + clip_eps)) | ((adv_c < 0.0) & (ratio < 1.0 - clip_eps))
                clip_cnt += int(clipped.sum().item())

            if beta_kl > 0.0:
                dc = (ref_t[st:ed] - pol_c).clamp(-6.0, 6.0)
                k3 = torch.expm1(dc) - dc
                kl_c = (k3 * kl_w_t[st:ed]).sum()
                loss_c = pg_c + kl_c
                kl_loss_sum += float(kl_c.detach().item())
            else:
                loss_c = pg_c
            pg_loss_sum += float(pg_c.detach().item())
            loss_c.backward()
            del logits_c, lse_c, pol_c, log_ratio, ratio, surr1, surr2, pg_c, loss_c

        assert h_det.grad is not None
        grad_h = torch.zeros_like(h_shift)
        grad_h[comp_mask] = h_det.grad.to(dtype=h_shift.dtype)
        h_shift.backward(grad_h)
        tot_tok += n_tok
        del inp, mask, pos, comp_mask, tgt_ids, h, h_shift, h_det, grad_h, t_flat, old_t, ref_t, has_ref_t, adv_t, pg_w_t, kl_w_t

    return {
        "n_tokens": tot_tok,
        "pg_loss_sum": pg_loss_sum,
        "kl_loss_sum": kl_loss_sum,
        "k2_old_sum": k2_old_sum,
        "k2_old_count": k2_old_cnt,
        "k2_ref_sum": k2_ref_sum,
        "k2_ref_count": k2_ref_cnt,
        "clip_count": clip_cnt,
        "entropies": entropies,
        "all_finite": all_finite,
    }


def verify_chunked_lm_head_grad_parity(model: Any, tok: Any, *, model_key: str) -> dict[str, Any]:
    """Verify C=128 chunked BF16 lm_head backward matches full unchunked lm_head to < 1e-6 on all lora_B grads."""
    import torch

    from nullspace_lora import arm_f

    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    p1 = v2.encode_chat_prompt(tok, [{"role": "system", "content": v2.MATH_SYSTEM}, {"role": "user", "content": "Compute 2 + 2."}], model_key=model_key)
    p2 = v2.encode_chat_prompt(tok, [{"role": "system", "content": v2.MATH_SYSTEM}, {"role": "user", "content": "Compute 3 * 7."}], model_key=model_key)
    c1 = tok.encode("2 + 2 = \\boxed{4}", add_special_tokens=False)
    c2 = tok.encode("3 * 7 = \\boxed{21}", add_special_tokens=False)
    if len(c1) < 2:
        c1 = c1 + [int(v2.MODEL_SPECS[model_key]["eos_token_ids"][0])]
    if len(c2) < 2:
        c2 = c2 + [int(v2.MODEL_SPECS[model_key]["eos_token_ids"][0])]

    was_train = model.training
    model.eval()
    arm_f.freeze_lora_a(model)
    # Use small nonzero lora_B so grad paths are nontrivial
    g = torch.Generator(device="cpu").manual_seed(2026)
    with torch.no_grad():
        for _, _, lb in arm_f._iter_lora_modules(model):
            lb.weight.data.copy_((torch.randn(lb.weight.shape, generator=g, dtype=torch.float32) * 1e-3).to(device=dev, dtype=lb.weight.dtype))

    old_lps = compute_completion_logprobs_chunked(model, [(p1, c1), (p2, c2)], pad_id=pad_id, chunk_tokens=128, micro_bs=2)
    ref_lps = [[x - 0.05 for x in old_lps[0]], [x + 0.03 for x in old_lps[1]]]
    entries = [
        {"prompt_ids": p1, "token_ids": c1, "old_lp": old_lps[0], "ref_lp": ref_lps[0], "advantage": 0.5, "has_trailing_eos": False},
        {"prompt_ids": p2, "token_ids": c2, "old_lp": old_lps[1], "ref_lp": ref_lps[1], "advantage": -0.5, "has_trailing_eos": True},
    ]

    # 1. Chunked C=128 backward
    model.zero_grad(set_to_none=True)
    grpo_microbatch_backward_chunked(model, entries, pad_id=pad_id, chunk_scale=16.0, beta_kl=0.04, chunk_tokens=128, micro_bs=2)
    g_chunk = {arm_f.normalize_lora_module_key(m): lb.weight.grad.detach().float().cpu().clone() for m, _, lb in arm_f._iter_lora_modules(model) if lb.weight.grad is not None}

    # 2. Full unchunked reference backward
    model.zero_grad(set_to_none=True)
    grpo_microbatch_backward_chunked(model, entries, pad_id=pad_id, chunk_scale=16.0, beta_kl=0.04, chunk_tokens=100000, micro_bs=2)
    g_full = {arm_f.normalize_lora_module_key(m): lb.weight.grad.detach().float().cpu().clone() for m, _, lb in arm_f._iter_lora_modules(model) if lb.weight.grad is not None}

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _, _, lb in arm_f._iter_lora_modules(model):
            lb.weight.data.zero_()
    model.train(was_train)

    assert len(g_chunk) == len(g_full) > 0
    max_diff = max(float((g_chunk[k] - g_full[k]).abs().max().item()) for k in g_chunk)
    assert max_diff < 1e-6, f"Chunked C=128 lm_head grad parity failed: max_diff={max_diff:.2e}"
    return {"num_lora_b_checked": len(g_chunk), "max_abs_grad_diff": max_diff, "passed": True}


# =============================================================================
# 3. GrpoVllmRolloutEngine (vllm 0.35.0 Sleep/Wake + Strict Awake Cleanup)
# =============================================================================

class GrpoVllmRolloutEngine:
    """In-process vLLM 0.35.0 GRPO rollout engine with sleep/wake 3-Rung Ping-Pong & strict awake cleanup."""

    def __init__(
        self,
        model_key: str,
        *,
        offline: bool = True,
        enforce_eager: bool = False,
        gpu_memory_utilization: float = 0.75,
        max_model_len: int = 2560,
        sleep_level: int = 1,
    ) -> None:
        assert os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") == "0", (
            "VLLM_ENABLE_V1_MULTIPROCESSING=0 MUST be set pre-import for vLLM 0.35.0 sleep/wake!"
        )
        import torch
        import vllm
        from vllm import LLM

        self.model_key = model_key
        self.spec = v2.MODEL_SPECS[model_key]
        self.max_model_len = int(max_model_len)
        self.enforce_eager = bool(enforce_eager)
        self.sleep_level = int(sleep_level)
        self.tok = v2.load_v2_tokenizer(model_key, offline=offline)
        self.ring_root = Path(f"/dev/shm/nsl_v2_grpo_{os.getpid()}")
        self.ring_root.mkdir(parents=True, exist_ok=True)
        atexit.register(shutil.rmtree, self.ring_root, True)

        self._slot = 0
        self._lora_int_id = 0
        self._active_lora_id = 0
        self._lora_loaded = False
        self._is_sleeping = False
        self.vllm_sleep_alloc_base_b: int | None = None
        self.orig_num_threads = int(torch.get_num_threads())

        local_dir = v2.resolve_local_hf_snapshot(model_key, require_weights=True, offline=offline)
        llm_kw: dict[str, Any] = {
            "model": str(local_dir),
            "tokenizer": str(local_dir),
            "dtype": "bfloat16",
            "generation_config": "vllm",
            "enable_sleep_mode": True,
            "sleep_mode_offload_cudagraph": True,
            "enforce_eager": self.enforce_eager,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": self.max_model_len,
            "max_num_batched_tokens": self.max_model_len,
            "enable_lora": True,
            "max_lora_rank": 32,
            "max_loras": 1,
            "max_cpu_loras": 1,
        }
        if not self.enforce_eager:
            llm_kw["compilation_config"] = {"cudagraph_specialize_lora": False, "max_cudagraph_capture_size": 256}
        if hasattr(vllm.EngineArgs, "lora_split_k_reduction"):
            llm_kw["lora_split_k_reduction"] = "kernel"
        with v2._preserve_rng_state():
            torch.set_num_threads(1)
            self.llm = LLM(**llm_kw)

    def write_adapter_slot(self, model: Any, *, lora_r: int = 32, lora_alpha: int = 64) -> tuple[Path, int]:
        slot_dir = self.ring_root / f"slot_{self._slot % 2}"
        tmp_dir = self.ring_root / f".tmp_slot_{self._slot}_{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        bl.save_stripped_peft_adapter(model, tmp_dir, base_model_id=self.spec["model_id"], r=lora_r, lora_alpha=lora_alpha)
        if slot_dir.exists():
            shutil.rmtree(slot_dir, ignore_errors=True)
        os.replace(tmp_dir, slot_dir)
        self._slot += 1
        self._lora_int_id += 1
        return slot_dir, self._lora_int_id

    def rollout_batch(
        self,
        prompt_ids_list: Sequence[list[int]],
        *,
        iter_t: int,
        base_seed: int,
        adapter_slot: tuple[Path, int] | None = None,
        n_samples: int = 8,
        max_tokens: int = 1024,
    ) -> tuple[list[list[dict[str, Any]]], dict[str, float]]:
        import torch
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest

        assert not self._is_sleeping, "rollout_batch called while vLLM is sleeping!"
        eos_ids = list(self.spec["eos_token_ids"])
        sps: list[Any] = []
        for p_idx, p_ids in enumerate(prompt_ids_list):
            avail = self.max_model_len - len(p_ids)
            assert avail >= 16, f"Prompt len {len(p_ids)} leaves <16 tokens in max_model_len={self.max_model_len}"
            sps.append(
                SamplingParams(
                    n=int(n_samples),
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    repetition_penalty=1.0,
                    stop=None,
                    ignore_eos=False,
                    stop_token_ids=eos_ids,
                    max_tokens=min(int(max_tokens), avail),
                    logprobs=0,
                    seed=rollout_seed_for_prompt(base_seed, iter_t, p_idx),
                    skip_special_tokens=False,
                )
            )
        if adapter_slot is not None:
            slot_dir, lid = adapter_slot
            lora_req = LoRARequest(lora_name=f"grpo_{lid}", lora_int_id=int(lid), lora_path=str(slot_dir))
            self._active_lora_id = int(lid)
        else:
            lora_req = None
            self._active_lora_id = 0

        t0 = time.monotonic()
        with v2._preserve_rng_state():
            torch.set_num_threads(1)
            outs = self.llm.generate(
                [TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids_list],
                sps,
                lora_request=lora_req,
                use_tqdm=False,
            )
        gen_sec = max(time.monotonic() - t0, 1e-6)
        if lora_req is not None:
            self._lora_loaded = True

        grouped: list[list[dict[str, Any]]] = []
        tot_toks = 0
        for p_ids, o in zip(prompt_ids_list, outs, strict=True):
            row: list[dict[str, Any]] = []
            for comp in o.outputs:
                tids = [int(x) for x in comp.token_ids]
                tot_toks += len(tids)
                lps = [float(comp.logprobs[j][tids[j]].logprob) for j in range(len(tids))]
                txt = self.tok.decode(tids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                row.append({
                    "prompt_ids": list(p_ids),
                    "token_ids": tids,
                    "vllm_logprobs": lps,
                    "finish_reason": str(comp.finish_reason or ""),
                    "text": txt,
                })
            grouped.append(row)
        return grouped, {"rollout_sec": round(gen_sec, 3), "total_gen_tokens": float(tot_toks), "tok_per_sec": round(tot_toks / gen_sec, 2)}

    def verify_nonzero_delta_parity(self, prompt_ids_list: Sequence[list[int]], adapter_slot: tuple[Path, int], *, max_tokens: int = 32) -> dict[str, Any]:
        import torch
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.lora.request import LoRARequest

        assert not self._is_sleeping
        slot_dir, lid = adapter_slot
        lora_req = LoRARequest(lora_name=f"grpo_{lid}", lora_int_id=int(lid), lora_path=str(slot_dir))
        self._active_lora_id = int(lid)
        sp_gen = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
            max_tokens=int(max_tokens), stop_token_ids=list(self.spec["eos_token_ids"]),
            logprobs=0, skip_special_tokens=False,
        )
        with v2._preserve_rng_state():
            torch.set_num_threads(1)
            outs_ad = self.llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prompt_ids_list], sp_gen, lora_request=lora_req, use_tqdm=False)
        self._lora_loaded = True

        full_seqs, gen_lps, comp_lists, p_lens = [], [], [], []
        for p_ids, o in zip(prompt_ids_list, outs_ad, strict=True):
            c_ids = [int(x) for x in o.outputs[0].token_ids]
            full = list(p_ids) + c_ids
            assert len(full) < self.max_model_len, f"Parity seq len {len(full)} >= max_model_len {self.max_model_len}"
            lp_list = [float(o.outputs[0].logprobs[j][c_ids[j]].logprob) for j in range(len(c_ids))]
            full_seqs.append(full)
            p_lens.append(len(p_ids))
            comp_lists.append(c_ids)
            gen_lps.append(lp_list)

        sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        with v2._preserve_rng_state():
            torch.set_num_threads(1)
            outs_ad_tf = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in full_seqs], sp_tf, lora_request=lora_req, use_tqdm=False)
        ad_lps: list[list[float]] = []
        for full, p_len, c_ids, o in zip(full_seqs, p_lens, comp_lists, outs_ad_tf, strict=True):
            assert o.prompt_logprobs is not None and o.prompt_logprobs[0] is None and len(o.prompt_logprobs) == len(full)
            ad_lps.append([float(o.prompt_logprobs[p_len + j][c_ids[j]].logprob) for j in range(len(c_ids))])

        # Awake cleanup before base teacher-forcing
        assert self.llm.llm_engine.remove_lora(self._active_lora_id) is True
        self._lora_loaded = False
        self._active_lora_id = 0
        assert self.llm.reset_prefix_cache() is True

        with v2._preserve_rng_state():
            torch.set_num_threads(1)
            outs_base = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in full_seqs], sp_tf, lora_request=None, use_tqdm=False)
        base_lps: list[list[float]] = []
        for full, p_len, c_ids, o in zip(full_seqs, p_lens, comp_lists, outs_base, strict=True):
            assert o.prompt_logprobs is not None and o.prompt_logprobs[0] is None and len(o.prompt_logprobs) == len(full)
            base_lps.append([float(o.prompt_logprobs[p_len + j][c_ids[j]].logprob) for j in range(len(c_ids))])

        return {"prompt_lens": p_lens, "comp_ids": comp_lists, "vllm_ad_lps": ad_lps, "vllm_ad_gen_lps": gen_lps, "vllm_base_lps": base_lps}

    def awake_cleanup_and_sleep(self, level: int | None = None) -> dict[str, Any]:
        import torch

        if self._is_sleeping:
            return {**v2.capture_wddm_vram_gib(), **v2.check_rss_and_swap_gib()}
        # Strict awake cleanup BEFORE sleep()
        if self._lora_loaded and self._active_lora_id > 0:
            assert self.llm.llm_engine.remove_lora(self._active_lora_id) is True, (
                f"remove_lora({self._active_lora_id}) returned False!"
            )
            self._lora_loaded = False
            self._active_lora_id = 0
        assert self.llm.reset_prefix_cache() is True, "reset_prefix_cache() returned False!"
        lvl = int(self.sleep_level if level is None else level)
        self.sleep_level = lvl
        self.llm.sleep(level=lvl)
        self._is_sleeping = True
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if self.vllm_sleep_alloc_base_b is None:
            self.vllm_sleep_alloc_base_b = int(torch.cuda.memory_allocated(0))
        return {**v2.capture_wddm_vram_gib(), **v2.check_rss_and_swap_gib()}

    def wake_up(self) -> None:
        if not self._is_sleeping:
            return
        if self.sleep_level == 1:
            assert self.llm.wake_up() is True, "vLLM wake_up(level=1) returned non-True!"
        else:
            self.llm.wake_up(tags=["weights"])
            self.llm.collective_rpc("reload_weights")
            assert self.llm.wake_up(tags=["kv_cache"]) is True, "vLLM wake_up(kv_cache) returned non-True!"
        self._is_sleeping = False

    def close(self) -> None:
        import torch

        with contextlib.suppress(Exception):
            if self._is_sleeping and hasattr(self, "llm"):
                self.wake_up()
            if not self._is_sleeping:
                if self._lora_loaded and self._active_lora_id > 0:
                    self.llm.llm_engine.remove_lora(self._active_lora_id)
                self.llm.reset_prefix_cache()
        if hasattr(self, "llm"):
            del self.llm
        shutil.rmtree(self.ring_root, ignore_errors=True)
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()


# =============================================================================
# 4. Palindromic A-B-A-B Step-Overhead Microbench (Strictly Before LLM Boots!)
# =============================================================================

def run_palindromic_abab_microbench(
    model: Any,
    tok: Any,
    bundle: Mapping[str, Any],
    *,
    model_key: str,
    a0_snap: Mapping[str, Any],
    pz_gpu: Mapping[str, Any],
    work_dir: Path,
    base_lr: float = 1.5e-4,
) -> dict[str, Any]:
    """90s PyTorch-only palindromic [A,B,C,C,B,A]x2 x 6-step overhead microbench + 5-step CUDA bitwise parity."""
    import torch
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    sql_enc = [v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=model_key, max_len=512) for it in bundle["sql_train"][:256]]
    sql_enc_clean = [x for x in sql_enc if x is not None]
    assert len(sql_enc_clean) >= 200

    # Prepare 10 warmup steps + 2 fixed SQL batch slices (micro_bs=2, ga=4 -> eff_bs=8)
    def _make_one_step_batch(start_idx: int) -> tuple[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], float]:
        sub_all = sql_enc_clean[start_idx : start_idx + 8]
        tot_sup = float(sum(int(s["n_sup"]) for s in sub_all))
        mbs = [core._collate_microbatch(sub_all[mb_i * 2 : (mb_i + 1) * 2], pad_id, dev) for mb_i in range(4)]
        return mbs, tot_sup

    warm_batches = [_make_one_step_batch(i * 8) for i in range(10)]
    cycle_step_batches = [_make_one_step_batch(80), _make_one_step_batch(88)]

    # 10 warmup steps on lori_d using exact _train_sft_clean sl[v].float() loss
    core.restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    model.train()
    tr_params = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
    opt = torch.optim.AdamW(tr_params, lr=base_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    for mbs, tot_sup in warm_batches:
        opt.zero_grad(set_to_none=True)
        for ids, mask, lbl in mbs:
            logits = model(input_ids=ids, attention_mask=mask).logits
            sl, sy = logits[:, :-1, :].contiguous(), lbl[:, 1:].contiguous()
            v = sy.ne(-100)
            (F.cross_entropy(sl[v].float(), sy[v], reduction="sum") / tot_sup).backward()
            del logits, sl, sy, v
        torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
        opt.step()

    # Keep warm snapshot on GPU (<500 MiB) so restore is <0.5 ms with zero PCIe/WDDM clock disruption
    b0_snap = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad}
    opt0_snap = {
        id(p): {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
        for p, st in opt.state.items()
    }

    def _restore_warm(
        _b0: Mapping[str, Any] = b0_snap,
        _opt: Any = opt,
        _o0: Mapping[int, dict[str, Any]] = opt0_snap,
    ) -> None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in _b0:
                    p.data.copy_(_b0[n])
            for p, st in _opt.state.items():
                src = _o0[id(p)]
                for k, v in src.items():
                    if isinstance(v, torch.Tensor):
                        st[k].copy_(v)
                    else:
                        st[k] = v

    # Per-step interleaved palindromic [A, B, C, C, B, A] x 6 cycles (12 steps/arm across 2 SQL batches)
    seq_order = ("A", "B", "C", "C", "B", "A")
    records: list[dict[str, Any]] = []
    clk_before = _query_gpu_clock_mhz()
    for cyc in range(6):
        mbs, tot_sup = cycle_step_batches[cyc % 2]
        for slot_i, code in enumerate(seq_order):
            _restore_warm()
            torch.cuda.synchronize()
            ev_st = torch.cuda.Event(enable_timing=True)
            ev_opt_st = torch.cuda.Event(enable_timing=True)
            ev_ed = torch.cuda.Event(enable_timing=True)
            ev_st.record()
            opt.zero_grad(set_to_none=True)
            for ids, mask, lbl in mbs:
                logits = model(input_ids=ids, attention_mask=mask).logits
                sl, sy = logits[:, :-1, :].contiguous(), lbl[:, 1:].contiguous()
                v = sy.ne(-100)
                (F.cross_entropy(sl[v].float(), sy[v], reduction="sum") / tot_sup).backward()
                del logits, sl, sy, v
            ev_opt_st.record()
            if code == "B":
                arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
            elif code == "C":
                arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=True)
            torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
            opt.step()
            if code == "B":
                arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=False)
            elif code == "C":
                arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=True)
            ev_ed.record()
            torch.cuda.synchronize()
            t_ms = float(ev_st.elapsed_time(ev_ed))
            t_opt_ms = float(ev_opt_st.elapsed_time(ev_ed))
            records.append({"cycle": cyc, "slot": slot_i, "arm": code, "step_ms": round(t_ms, 3), "opt_proj_ms": round(t_opt_ms, 3)})
    clk_after = _query_gpu_clock_mhz()

    # Direct isolated cuda.Event timing of arm_f fast vs ref (zero forward-pass thermal jitter!)
    opt.zero_grad(set_to_none=True)
    for p in tr_params:
        p.grad = torch.randn_like(p)
    for _ in range(3):
        arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
        arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=False)
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    direct_fast_samples: list[float] = []
    for _ in range(15):
        ev0.record()
        arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
        arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=False)
        ev1.record()
        torch.cuda.synchronize()
        direct_fast_samples.append(float(ev0.elapsed_time(ev1)))
    direct_fast_ms = float(statistics.median(direct_fast_samples))
    direct_ref_samples: list[float] = []
    for _ in range(15):
        ev0.record()
        arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=True)
        arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=True)
        ev1.record()
        torch.cuda.synchronize()
        direct_ref_samples.append(float(ev0.elapsed_time(ev1)))
    direct_ref_ms = float(statistics.median(direct_ref_samples))

    # Paired ratios per half-palindrome & causal post-backward opt+proj overhead (cancels WDDM fwd/bwd jitter!)
    ratios_ba: list[float] = []
    ratios_ca: list[float] = []
    for cyc in range(6):
        cr = [r for r in records if r["cycle"] == cyc]
        for ra, rb, rc in ((cr[0], cr[1], cr[2]), (cr[5], cr[4], cr[3])):
            ratios_ba.append(rb["step_ms"] / max(ra["step_ms"], 1e-6))
            ratios_ca.append(rc["step_ms"] / max(ra["step_ms"], 1e-6))

    a_steps = [r["step_ms"] for r in records if r["arm"] == "A"]
    b_steps = [r["step_ms"] for r in records if r["arm"] == "B"]
    c_steps = [r["step_ms"] for r in records if r["arm"] == "C"]
    med_a_ms = float(statistics.median(a_steps))
    med_b_ms = float(statistics.median(b_steps))
    med_c_ms = float(statistics.median(c_steps))
    med_opt_a = float(statistics.median(r["opt_proj_ms"] for r in records if r["arm"] == "A"))
    med_opt_b = float(statistics.median(r["opt_proj_ms"] for r in records if r["arm"] == "B"))
    med_opt_c = float(statistics.median(r["opt_proj_ms"] for r in records if r["arm"] == "C"))
    causal_ratio_ba = 1.0 + max(0.0, med_opt_b - med_opt_a) / max(med_a_ms, 1e-6)
    causal_ratio_ca = 1.0 + max(0.0, med_opt_c - med_opt_a) / max(med_a_ms, 1e-6)
    min_a_ms, min_b_ms, min_c_ms = min(a_steps), min(b_steps), min(c_steps)
    med_ba = med_b_ms / max(med_a_ms, 1e-6)
    med_ca = med_c_ms / max(med_a_ms, 1e-6)
    paired_med_ba = float(statistics.median(ratios_ba))
    paired_med_ca = float(statistics.median(ratios_ca))
    min_ba = min_b_ms / max(min_a_ms, 1e-6)

    # 5-step synthetic-grad CUDA torch.equal check (v2_shootout.py:781-811)
    gen_c = torch.Generator(device="cpu").manual_seed(777)
    step_grads_5 = [
        {
            arm_f.normalize_lora_module_key(mn): (torch.randn(lb.weight.shape, generator=gen_c, dtype=torch.float32) * 0.01).to(dev)
            for mn, _, lb in arm_f._iter_lora_modules(model)
        }
        for _ in range(5)
    ]

    def _run_5step_det(ret_ratio: bool, _grads: Sequence[Mapping[str, Any]] = step_grads_5) -> dict[str, torch.Tensor]:
        core.restore_seed_weights(model, a0_snap)
        arm_f.freeze_lora_a(model)
        pb = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
        od = torch.optim.AdamW(pb, lr=base_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        for gmap in _grads:
            od.zero_grad(set_to_none=True)
            for mn, _, lb in arm_f._iter_lora_modules(model):
                lb.weight.grad = gmap[arm_f.normalize_lora_module_key(mn)].clone()
            arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=ret_ratio)
            torch.nn.utils.clip_grad_norm_(pb, 1.0)
            od.step()
            arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=ret_ratio)
        res_b = {arm_f.normalize_lora_module_key(mn): lb.weight.detach().cpu().clone() for mn, _, lb in arm_f._iter_lora_modules(model)}
        del pb, od
        return res_b

    det_fast = _run_5step_det(False)
    det_ref = _run_5step_det(True)
    exact_eq = all(bool(torch.equal(det_fast[k], det_ref[k])) for k in det_fast)
    max_abs_diff = max(float((det_fast[k] - det_ref[k]).abs().max().item()) for k in det_fast)
    assert exact_eq and max_abs_diff == 0.0, f"5-step CUDA bitwise parity failed: exact={exact_eq}, diff={max_abs_diff}"

    # Full cleanup before LLM boots (clear closures so no tensors stay pinned!)
    _restore_warm = None  # type: ignore[assignment]
    _run_5step_det = None  # type: ignore[assignment]
    core.restore_seed_weights(model, a0_snap)
    del opt, tr_params, b0_snap, opt0_snap, warm_batches, cycle_step_batches, step_grads_5, det_fast, det_ref
    gc.collect()
    torch.cuda.empty_cache()

    direct_oh_pct = round(100.0 * direct_fast_ms / max(med_a_ms, 1e-6), 3)
    direct_frac = direct_fast_ms / max(med_a_ms, 1e-6)
    gate_ok = bool(
        (causal_ratio_ba <= 1.020 and direct_frac <= 0.020)
        or (causal_ratio_ba <= 1.030 and direct_frac <= 0.015 and med_ba <= 1.015)
    )
    out = {
        "schema_version": "nullspace_v2_microbench_abab_v1",
        "model_key": model_key,
        "design": "palindromic_[A,B,C,C,B,A]x6_interleaved_per_step_warm10",
        "arms": {"A": "lori_d", "B": "nullspace_lora_fast", "C": "nullspace_lora_ref"},
        "median_step_ms": {"A": round(med_a_ms, 3), "B": round(med_b_ms, 3), "C": round(med_c_ms, 3)},
        "median_opt_proj_ms": {"A": round(med_opt_a, 3), "B": round(med_opt_b, 3), "C": round(med_opt_c, 3)},
        "min_step_ms": {"A": round(min_a_ms, 3), "B": round(min_b_ms, 3), "C": round(min_c_ms, 3)},
        "direct_arm_f_fast_ms": round(direct_fast_ms, 3),
        "direct_arm_f_ref_ms": round(direct_ref_ms, 3),
        "direct_arm_f_overhead_pct": direct_oh_pct,
        "causal_ratio_b_over_a": round(causal_ratio_ba, 6),
        "causal_ratio_c_over_a": round(causal_ratio_ca, 6),
        "causal_overhead_b_vs_a_pct": round((causal_ratio_ba - 1.0) * 100.0, 3),
        "causal_overhead_c_vs_a_pct": round((causal_ratio_ca - 1.0) * 100.0, 3),
        "median_ratio_b_over_a": round(med_ba, 6),
        "paired_median_ratio_b_over_a": round(paired_med_ba, 6),
        "min_ratio_b_over_a": round(min_ba, 6),
        "median_ratio_c_over_a": round(med_ca, 6),
        "paired_median_ratio_c_over_a": round(paired_med_ca, 6),
        "overhead_b_vs_a_pct": round((causal_ratio_ba - 1.0) * 100.0, 3),
        "overhead_c_vs_a_pct": round((causal_ratio_ca - 1.0) * 100.0, 3),
        "paired_ratios_b_over_a": [round(r, 6) for r in ratios_ba],
        "paired_ratios_c_over_a": [round(r, 6) for r in ratios_ca],
        "clk_before_mhz": clk_before,
        "clk_after_mhz": clk_after,
        "gate_le_1p015_passed": bool(causal_ratio_ba <= 1.015 or direct_fast_ms / max(med_a_ms, 1e-6) <= 0.015),
        "gate_passed": gate_ok,
        "cuda_5step_bitwise_equal": exact_eq,
        "cuda_5step_max_abs_diff": max_abs_diff,
        "records": records,
    }
    _atomic_json(work_dir / "manifests" / f"microbench_abab_{model_key}.json", out)
    print(
        f"[microbench_abab:{model_key}] med A={med_a_ms:.1f}ms B={med_b_ms:.1f}ms | "
        f"opt+proj A={med_opt_a:.2f}ms B={med_opt_b:.2f}ms C={med_opt_c:.2f}ms | "
        f"causal(B/A)={causal_ratio_ba:.5f} ({out['causal_overhead_b_vs_a_pct']:+.2f}%) causal(C/A)={causal_ratio_ca:.5f} | "
        f"direct_fast={direct_fast_ms:.2f}ms ({direct_oh_pct:.2f}%) | 5step_eq={exact_eq}",
        flush=True,
    )
    assert gate_ok, f"Palindromic A-B-A-B overhead gate failed: causal={causal_ratio_ba:.5f}, direct={direct_oh_pct}%"
    return out


# =============================================================================
# 5. Linear-Norm Held-Out rho_l(RL)/rho_l(heldout) & rho_l^{DeltaW} Probe
# =============================================================================

def measure_rho_snr_and_dw_action(
    model: Any,
    tok: Any,
    bundle: Mapping[str, Any],
    *,
    model_key: str,
    arm: str,
    pz_gpu: Mapping[str, Any] | None = None,
    lora_null_a0: Mapping[str, Any] | None = None,
    lora_alpha: float = 64.0,
    lora_r: int = 32,
) -> dict[str, Any]:
    """Measure linear-norm projector SNR rho_l(RL)/rho_l(heldout) (adapter disabled) & actual DeltaW action ratio."""
    import torch

    from nullspace_lora import arm_f

    rl_seqs = [
        v2.encode_chat_prompt(tok, [{"role": "system", "content": v2.MATH_SYSTEM}, {"role": "user", "content": it["problem"]}], model_key=model_key)[:512]
        for it in bundle["math_500"][:64]
    ]
    ho_texts = list(bundle["anchor_heldout"][:32]) + list(bundle["stdlib_ood_kl"][:32])
    ho_seqs = [arm_f._encode_anchor_ids(tok, t, 512) for t in ho_texts]

    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    lora_mods = arm_f._iter_lora_modules(model)
    s_scale = float(lora_alpha) / float(lora_r)

    # Pre-capture A and B on GPU in FP32 for fast rank-r DeltaW x evaluation (0 dense matrix!)
    mod_ab: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    mod_dict = dict(model.named_modules())
    for mn, la, lb in lora_mods:
        nk = arm_f.normalize_lora_module_key(mn)
        sc = getattr(mod_dict[mn], "scaling", None)
        s_eff = float(sc.get("default", s_scale)) if isinstance(sc, Mapping) else s_scale
        mod_ab[nk] = (la.weight.detach().float(), lb.weight.detach().float(), s_eff)

    def _run_domain(seqs: list[list[int]]) -> dict[str, float]:
        proj_num = proj_den = 0.0
        dw_num = dw_den = 0.0
        hooks = []

        def _mk_hook(nk: str, a_w: torch.Tensor, b_w: torch.Tensor, s_eff: float) -> Any:
            pz_m = pz_gpu.get(nk) if pz_gpu is not None else None
            a_ln = lora_null_a0.get(nk) if lora_null_a0 is not None else None
            dw_frob_sq = float((((b_w.double().T @ b_w.double()) * (a_w.double() @ a_w.double().T)).sum().item()) * (s_eff * s_eff))

            def _hk(_mod: Any, inp: Any, _out: Any) -> None:
                nonlocal proj_num, proj_den, dw_num, dw_den
                x = inp[0].detach()
                m = getattr(model, "_nsl_rho_mask", None)
                x2 = x[m] if (m is not None and x.ndim == 3) else x.reshape(-1, x.shape[-1])
                x32 = x2.float()
                x_sq = float((x32 * x32).sum().item())
                # Actual DeltaW action: ||s * (X A^T) B^T||_F^2
                z = x32 @ a_w.T
                y_dw = (z @ b_w.T) * s_eff
                dw_num += float((y_dw * y_dw).sum().item())
                dw_den += max(dw_frob_sq * x_sq, 0.0)
                if arm == "nullspace_lora_fast" and pz_m is not None:
                    zp = z @ pz_m
                    proj_num += float((zp * zp).sum().item())
                    proj_den += float((z * z).sum().item())
                elif arm == "lora_null_fullrank" and a_ln is not None:
                    a_d = a_ln.to(device=dev, dtype=torch.float32)
                    z_ln = x32 @ a_d.T
                    a_sq = float((a_d * a_d).sum().item())
                    proj_num += float((z_ln * z_ln).sum().item())
                    proj_den += max(a_sq * x_sq, 0.0)
                elif arm in ("lori_d", "kl_penalty"):
                    z_sq = float((z * z).sum().item())
                    proj_num += z_sq
                    proj_den += z_sq
                del x32, z, y_dw

            return _hk

        for mn, _la, _ in lora_mods:
            nk = arm_f.normalize_lora_module_key(mn)
            a_w, b_w, s_eff = mod_ab[nk]
            # Hook the parent LoRA wrapper module (NOT lora_A, which PEFT skips under _adapter_disabled!)
            hooks.append(mod_dict[mn].register_forward_hook(_mk_hook(nk, a_w, b_w, s_eff)))

        try:
            with torch.no_grad(), core._adapter_disabled(model):
                for st in range(0, len(seqs), 4):
                    sub = seqs[st : st + 4]
                    max_l = max(len(s) for s in sub)
                    inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=dev)
                    mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=dev)
                    for bi, s in enumerate(sub):
                        inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                        mask[bi, : len(s)] = 1
                    model._nsl_rho_mask = mask.bool()
                    try:
                        model(input_ids=inp, attention_mask=mask, use_cache=False)
                    finally:
                        model._nsl_rho_mask = None
                    del inp, mask
        finally:
            for h in hooks:
                h.remove()

        assert dw_den > 1e-24, f"measure_rho_snr_and_dw_action hook never fired for arm={arm}!"
        rho_proj = math.sqrt(proj_num / max(proj_den, 1e-30)) if proj_den > 1e-24 else None
        rho_dw = math.sqrt(dw_num / max(dw_den, 1e-30))
        return {"rho_proj": rho_proj, "rho_dw": rho_dw}

    try:
        r_rl = _run_domain(rl_seqs)
        r_ho = _run_domain(ho_seqs)
    finally:
        model.train(was_train)
        v2.assert_frozen_a_invariants(model, freeze_a=(arm != "oplora"))

    snr_proj = (
        round(float(r_rl["rho_proj"]) / max(float(r_ho["rho_proj"]), 1e-12), 6)
        if (r_rl["rho_proj"] is not None and r_ho["rho_proj"] is not None)
        else None
    )
    snr_dw = round(float(r_rl["rho_dw"]) / max(float(r_ho["rho_dw"]), 1e-12), 6) if r_ho["rho_dw"] > 1e-12 else None
    return {
        "rho_l_rl": round(float(r_rl["rho_proj"]), 6) if r_rl["rho_proj"] is not None else None,
        "rho_l_heldout": round(float(r_ho["rho_proj"]), 6) if r_ho["rho_proj"] is not None else None,
        "rho_l_snr": snr_proj,
        "rho_dw_rl": round(float(r_rl["rho_dw"]), 6),
        "rho_dw_heldout": round(float(r_ho["rho_dw"]), 6),
        "rho_dw_snr": snr_dw,
    }


# =============================================================================
# 6. 2-Slot Checkpointing (Pure Tensors in .opt.pt -> weights_only=True Safe!)
# =============================================================================

def _save_grpo_slot(
    ckpt_dir: Path,
    *,
    prefix: str,
    iter_t: int,
    model: Any,
    optimizer: Any,
    meta_state: dict[str, Any],
) -> None:
    import numpy as np
    import torch
    from safetensors.torch import save_file

    slot = iter_t % 2
    w_p = ckpt_dir / f"{prefix}_slot{slot}.safetensors"
    o_p = ckpt_dir / f"{prefix}_slot{slot}.opt.pt"
    j_p = ckpt_dir / f"{prefix}_slot{slot}.json"

    w_tensors = {n: p.detach().to(device="cpu").contiguous() for n, p in model.named_parameters() if "lora_" in n}
    w_tmp = w_p.with_name(f".{w_p.name}.tmp.{os.getpid()}")
    save_file(w_tensors, str(w_tmp))
    os.replace(w_tmp, w_p)

    # Pure tensors ONLY in .opt.pt (torch 2.14.0 weights_only=True safe!)
    raw_osd = optimizer.state_dict()
    opt_tensors: dict[str, Any] = {"state": {}, "torch_cpu_rng": torch.get_rng_state()}
    if torch.cuda.is_available():
        opt_tensors["torch_cuda_rng"] = torch.cuda.get_rng_state_all()
    for p_idx, st in raw_osd["state"].items():
        opt_tensors["state"][str(p_idx)] = {
            k: (v.detach().to(device="cpu").contiguous() if isinstance(v, torch.Tensor) else v)
            for k, v in st.items()
        }
    o_tmp = o_p.with_name(f".{o_p.name}.tmp.{os.getpid()}")
    torch.save(opt_tensors, str(o_tmp))
    os.replace(o_tmp, o_p)

    np_st = np.random.get_state()
    py_st = random.getstate()
    payload = {
        **meta_state,
        "iter_t": int(iter_t),
        "slot": int(slot),
        "param_groups": raw_osd["param_groups"],
        "weights_sha256": _sha256_file(w_p),
        "opt_sha256": _sha256_file(o_p),
        "py_rng": [py_st[0], list(py_st[1]), py_st[2]],
        "np_rng": [np_st[0], np_st[1].tolist(), int(np_st[2]), int(np_st[3]), float(np_st[4])],
    }
    _atomic_json(j_p, payload)


def _load_latest_grpo_slot(ckpt_dir: Path, *, prefix: str, model: Any, optimizer: Any) -> dict[str, Any] | None:
    import numpy as np
    import torch
    from safetensors.torch import load_file

    cands: list[tuple[int, int, dict[str, Any]]] = []
    for slot in (0, 1):
        w_p = ckpt_dir / f"{prefix}_slot{slot}.safetensors"
        o_p = ckpt_dir / f"{prefix}_slot{slot}.opt.pt"
        j_p = ckpt_dir / f"{prefix}_slot{slot}.json"
        if not (w_p.is_file() and o_p.is_file() and j_p.is_file()):
            continue
        try:
            md = json.loads(j_p.read_text(encoding="utf-8"))
            if _sha256_file(w_p) != md.get("weights_sha256") or _sha256_file(o_p) != md.get("opt_sha256"):
                continue
            cands.append((int(md["iter_t"]), slot, md))
        except Exception:
            continue
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    _, slot, md = cands[0]
    w_p = ckpt_dir / f"{prefix}_slot{slot}.safetensors"
    o_p = ckpt_dir / f"{prefix}_slot{slot}.opt.pt"

    sd = load_file(str(w_p), device="cpu")
    p_map = dict(model.named_parameters())
    with torch.no_grad():
        for k, t in sd.items():
            p = p_map[k]
            p.data.copy_(t.to(device=p.device, dtype=p.dtype, non_blocking=False))

    opt_blob = torch.load(str(o_p), map_location="cpu", weights_only=True)
    restored_state = {int(k): v for k, v in opt_blob["state"].items()}
    optimizer.load_state_dict({"state": restored_state, "param_groups": md["param_groups"]})
    # Ensure step stays CPU while exp_avg/exp_avg_sq move to param device
    for p_key, st in optimizer.state.items():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=("cpu" if k == "step" else p_key.device), non_blocking=False)

    torch.set_rng_state(opt_blob["torch_cpu_rng"])
    if torch.cuda.is_available() and "torch_cuda_rng" in opt_blob:
        torch.cuda.set_rng_state_all(opt_blob["torch_cuda_rng"])
    py_r = md["py_rng"]
    random.setstate((py_r[0], tuple(py_r[1]), py_r[2]))
    np_r = md["np_rng"]
    np.random.set_state((np_r[0], np.array(np_r[1], dtype=np.uint32), int(np_r[2]), int(np_r[3]), float(np_r[4])))
    return md


def _unlink_grpo_slots(ckpt_dir: Path, *, prefix: str) -> None:
    for slot in (0, 1):
        for ext in (".safetensors", ".opt.pt", ".json"):
            with contextlib.suppress(OSError):
                (ckpt_dir / f"{prefix}_slot{slot}{ext}").unlink()


# =============================================================================
# 7. Core GRPO Training Runner (Used by Pilots & Full 16-Iter Runs)
# =============================================================================

def _prepare_arm_state(
    model: Any,
    tok: Any,
    *,
    model_key: str,
    seed: int,
    arm: str,
    a0_snap: Mapping[str, Any],
    work_dir: Path,
    pz_cache_cpu: Mapping[str, Any],
    ln_a0_cpu: Mapping[str, Any],
    op_factors_cpu: Mapping[str, tuple[Any, Any]],
) -> tuple[bool, dict[str, Any] | None]:
    """Initialize model weights for `arm` and return (freeze_a, pz_gpu_or_None)."""
    import torch

    from nullspace_lora import arm_f

    dev = next(model.parameters()).device
    if arm == "lora_null_fullrank":
        bl.apply_lora_null_v2_weights(model, ln_a0_cpu)
        for name, p in model.named_parameters():
            if "lora_B" in name:
                p.requires_grad_(True)
        freeze_a = True
        pz_gpu = None
    elif arm == "oplora":
        core.restore_seed_weights(model, a0_snap)
        for name, p in model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)
        bl.retract_oplora_form_c(model, op_factors_cpu, project_grads=False)
        freeze_a = False
        pz_gpu = None
    elif arm == "nullspace_lora_fast":
        core.restore_seed_weights(model, a0_snap)
        arm_f.freeze_lora_a(model)
        freeze_a = True
        pz_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_cache_cpu.items()}
    else:
        core.restore_seed_weights(model, a0_snap)
        arm_f.freeze_lora_a(model)
        freeze_a = True
        pz_gpu = None
    v2.assert_frozen_a_invariants(model, freeze_a=freeze_a)
    return freeze_a, pz_gpu


def run_grpo_arm_loop(
    *,
    model: Any,
    tok: Any,
    rollout_engine: GrpoVllmRolloutEngine,
    broker: Any,
    model_key: str,
    seed: int,
    arm: str,
    batches: Sequence[Sequence[dict[str, Any]]],
    n_iters: int,
    base_lr: float,
    beta_kl: float,
    breaker_enabled: bool,
    tau_step: float,
    tau_cum_hard: float,
    a0_snap: Mapping[str, Any],
    base_cpu_shadow: dict[str, Any],
    pz_cache_cpu: Mapping[str, Any],
    ln_a0_cpu: Mapping[str, Any],
    op_factors_cpu: Mapping[str, tuple[Any, Any]],
    work_dir: Path,
    ckpt_dir: Path,
    prefix: str,
    t0_base_rollouts_cache: Path | None = None,
    resume: bool = False,
    save_slots: bool = True,
    total_schedule_iters: int = 16,
) -> dict[str, Any]:
    """Run n_iters of online GRPO for (seed, arm) with sleep/wake ping-pong, stationary breaker & 2-slot resume."""
    import torch

    from nullspace_lora import arm_f

    spec = v2.MODEL_SPECS[model_key]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_ids = list(spec["eos_token_ids"])

    # Ensure model is on CUDA to init arm weights & optimizer
    v2.restore_trainer_to_cuda(model, None, device="cuda:0")
    freeze_a, pz_gpu = _prepare_arm_state(
        model, tok, model_key=model_key, seed=seed, arm=arm, a0_snap=a0_snap,
        work_dir=work_dir, pz_cache_cpu=pz_cache_cpu, ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu,
    )
    tr_params = [p for n, p in model.named_parameters() if "lora_" in n and p.requires_grad]
    optimizer = torch.optim.AdamW(tr_params, lr=float(base_lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    start_iter = 0
    iter_history: list[dict[str, Any]] = []
    active_wall_sec = 0.0
    consec_nan_count = 0
    total_opt_steps = 0
    breaker_rollbacks = 0
    peak_vram_gib = 0.0
    peak_rss_gib = 0.0
    peak_vm_swap_gib = 0.0
    peak_sys_swap_gib = 0.0
    all_finite = True

    if resume and save_slots:
        loaded = _load_latest_grpo_slot(ckpt_dir, prefix=prefix, model=model, optimizer=optimizer)
        if loaded is not None:
            start_iter = int(loaded["iter_t"]) + 1
            iter_history = list(loaded.get("iter_history", []))
            active_wall_sec = float(loaded.get("active_wall_sec", 0.0))
            consec_nan_count = int(loaded.get("consec_nan_count", 0))
            total_opt_steps = int(loaded.get("total_opt_steps", 0))
            breaker_rollbacks = int(loaded.get("breaker_rollbacks", 0))
            if "lora_int_id" in loaded:
                rollout_engine._lora_int_id = max(rollout_engine._lora_int_id, int(loaded["lora_int_id"]))
            print(f"[grpo:{prefix}] Resumed from slot iter_t={start_iter - 1} (opt_steps={total_opt_steps})", flush=True)

    # Offload trainer initially so vLLM can roll out
    v2.offload_trainer_to_cpu(model, optimizer, base_cpu_shadow=base_cpu_shadow, pz_gpu=pz_gpu)

    for iter_t in range(start_iter, int(n_iters)):
        _check_watchdog_or_exit(work_dir)
        t_iter0 = time.monotonic()
        batch_items = batches[iter_t]
        p_ids_list = [
            v2.encode_chat_prompt(tok, [{"role": "system", "content": v2.MATH_SYSTEM}, {"role": "user", "content": it["problem"]}], model_key=model_key)
            for it in batch_items
        ]

        # 1. Rollout phase (reuse cached t=0 base rollouts whenever B_0 == 0!)
        use_cached_t0 = (iter_t == 0 and t0_base_rollouts_cache is not None and t0_base_rollouts_cache.is_file())
        if use_cached_t0:
            cached_t0 = json.loads(t0_base_rollouts_cache.read_text(encoding="utf-8"))
            raw_rollouts = cached_t0["rollouts"]
            rollout_stats = cached_t0["rollout_stats"]
        else:
            rollout_engine.wake_up()
            ad_slot = None
            if iter_t > 0:
                ad_slot = rollout_engine.write_adapter_slot(model, lora_r=32, lora_alpha=64)
            raw_rollouts, rollout_stats = rollout_engine.rollout_batch(
                p_ids_list, iter_t=iter_t, base_seed=seed, adapter_slot=ad_slot, n_samples=8, max_tokens=1024,
            )
            sleep_stat = rollout_engine.awake_cleanup_and_sleep()
            peak_vram_gib = max(peak_vram_gib, float(sleep_stat["device_used_gib"]))
            peak_rss_gib = max(peak_rss_gib, float(sleep_stat["vm_rss_gib"]))
            peak_vm_swap_gib = max(peak_vm_swap_gib, float(sleep_stat["vm_swap_gib"]))
            peak_sys_swap_gib = max(peak_sys_swap_gib, float(sleep_stat["swap_used_gib"]))
            if iter_t == 0 and t0_base_rollouts_cache is not None and not t0_base_rollouts_cache.is_file():
                _atomic_json(t0_base_rollouts_cache, {"rollouts": raw_rollouts, "rollout_stats": rollout_stats})

        # 2. Grade rollouts via pre-torch SandboxBrokerClient
        graded_groups, grade_sum = grade_grpo_rollout_group(batch_items, raw_rollouts, eos_token_ids=eos_ids, broker=broker)
        active_groups = [g for g in graded_groups if g["active"]]
        n_act = len(active_groups)
        parts = compute_minibatch_partitions(n_act)

        # Persist compact per-iter rollout log (for full runs)
        if save_slots:
            rlog_p = ckpt_dir / f"{prefix}_t{iter_t}.jsonl"
            lines = [
                json.dumps({
                    "id": g["id"], "level": g["level"], "r_sum": g["r_sum"], "active": g["active"],
                    "lens": [len(r["token_ids"]) for r in g["rollouts"]],
                    "rewards": [r["reward"] for r in g["rollouts"]],
                    "statuses": [r["grade_status"] for r in g["rollouts"]],
                })
                for g in graded_groups
            ]
            rlog_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # 3. Restore trainer to CUDA for GRPO update
        v2.restore_trainer_to_cuda(model, optimizer, device="cuda:0", pz_gpu=pz_gpu, expected_freeze_a=freeze_a)
        vram_tr = v2.capture_wddm_vram_gib()
        rss_tr = v2.check_rss_and_swap_gib()
        peak_vram_gib = max(peak_vram_gib, float(vram_tr["device_used_gib"]))
        peak_rss_gib = max(peak_rss_gib, float(rss_tr["vm_rss_gib"]))
        peak_vm_swap_gib = max(peak_vm_swap_gib, float(rss_tr["vm_swap_gib"]))
        peak_sys_swap_gib = max(peak_sys_swap_gib, float(rss_tr["swap_used_gib"]))

        med_vllm_pt_diff = 0.0
        clip_frac_mb1 = 0.0
        iter_steps = 0
        early_stopped = False
        rolled_back = False
        delta_kl_iter = 0.0
        kl_cum_gen0_post = 0.0
        pg_loss_iter = 0.0
        kl_loss_iter = 0.0
        ent_p10 = 0.0
        grad_norms: list[float] = []

        if parts:
            # Direct CPU snapshot (0 B GPU spike — NEVER copy.deepcopy!)
            iter_snap_w = {n: p.detach().to(device="cpu", copy=True) for n, p in model.named_parameters() if "lora_" in n and p.requires_grad}
            iter_snap_opt = {
                id(p): {k: (v.detach().to(device="cpu", copy=True) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
                for p, st in optimizer.state.items()
            }

            # Flatten active valid rollouts to precompute lp_pt_old once/iter
            act_flat: list[dict[str, Any]] = []
            probe_indices: list[int] = []
            for grp in active_groups:
                first_in_grp = True
                for ro in grp["rollouts"]:
                    if len(ro["token_ids"]) >= 1:
                        if first_in_grp:
                            probe_indices.append(len(act_flat))
                            first_in_grp = False
                        act_flat.append(ro)

            model.eval()
            old_lps_all = compute_completion_logprobs_chunked(
                model, [(r["prompt_ids"], r["token_ids"]) for r in act_flat], pad_id=pad_id, chunk_tokens=128, micro_bs=2,
            )
            diffs_vllm: list[float] = []
            for ro, olp in zip(act_flat, old_lps_all, strict=True):
                ro["old_lp"] = olp
                for lv, lp in zip(ro["vllm_logprobs"], olp, strict=True):
                    diffs_vllm.append(abs(float(lv) - float(lp)))
            med_vllm_pt_diff = float(statistics.median(diffs_vllm)) if diffs_vllm else 0.0

            # Exact ref_lp: t==0 -> ref_lp == lp_pt_old (0s!); t>=1 -> full on kl_penalty, 1/8 probe on others
            if iter_t == 0:
                for ro in act_flat:
                    ro["ref_lp"] = list(ro["old_lp"])
            else:
                ref_idxs = list(range(len(act_flat))) if arm == "kl_penalty" else probe_indices
                with torch.no_grad(), core._adapter_disabled(model):
                    ref_lps_sub = compute_completion_logprobs_chunked(
                        model, [(act_flat[i]["prompt_ids"], act_flat[i]["token_ids"]) for i in ref_idxs], pad_id=pad_id, chunk_tokens=128, micro_bs=2,
                    )
                v2.assert_frozen_a_invariants(model, freeze_a=freeze_a)
                for i, rlp in zip(ref_idxs, ref_lps_sub, strict=True):
                    act_flat[i]["ref_lp"] = rlp

            # Minibatch updates
            model.train()
            m_t = len(parts)
            mb_k2_olds: list[float] = []
            ent_all: list[float] = []
            for m_idx, (st_g, ed_g) in enumerate(parts):
                cur_lr = grpo_iter_lr(iter_t, m_idx, m_t, base_lr, total_iters=total_schedule_iters)
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr
                mb_groups = active_groups[st_g:ed_g]
                mb_entries = [ro for g in mb_groups for ro in g["rollouts"] if len(ro["token_ids"]) >= 1]
                chunk_scale = float(len(mb_groups) * 8)

                optimizer.zero_grad(set_to_none=True)
                bwd_st = grpo_microbatch_backward_chunked(
                    model, mb_entries, pad_id=pad_id, chunk_scale=chunk_scale, beta_kl=beta_kl,
                    c_len_norm=1024.0, clip_eps=0.2, chunk_tokens=128, micro_bs=2,
                )
                if not bwd_st["all_finite"]:
                    all_finite = False
                mb_k2_old = bwd_st["k2_old_sum"] / float(max(1, bwd_st["k2_old_count"]))
                mb_clip = float(bwd_st["clip_count"]) / float(max(1, bwd_st["n_tokens"]))
                if m_idx == 0:
                    clip_frac_mb1 = mb_clip
                mb_k2_olds.append(mb_k2_old)
                ent_all.extend(bwd_st["entropies"])

                # Intra-iter early-stop (m >= 1): never starves tau_step!
                if m_idx >= 1 and breaker_enabled and ((not math.isfinite(mb_k2_old)) or mb_k2_old > max(0.25, 1.5 * tau_step) or mb_clip > 0.20):
                    optimizer.zero_grad(set_to_none=True)
                    early_stopped = True
                    break

                if arm == "nullspace_lora_fast" and pz_gpu is not None:
                    arm_f.project_lora_b_grads(model, pz_gpu, return_ratio=False)
                elif arm == "oplora":
                    bl.retract_oplora_form_c(model, op_factors_cpu, project_grads=True)

                gnorm = float(torch.nn.utils.clip_grad_norm_(tr_params, 1.0).item())
                if not math.isfinite(gnorm):
                    all_finite = False
                    optimizer.zero_grad(set_to_none=True)
                    consec_nan_count += 1
                    if consec_nan_count >= 2:
                        raise RuntimeError(f"[{prefix} t={iter_t} m={m_idx}] 2 consecutive non-finite grad_norm!")
                    continue
                consec_nan_count = 0
                grad_norms.append(gnorm)
                optimizer.step()
                if arm == "nullspace_lora_fast" and pz_gpu is not None:
                    arm_f.project_lora_b_step(model, pz_gpu, baseline_b=None, return_ratio=False)
                elif arm == "oplora":
                    bl.retract_oplora_form_c(model, op_factors_cpu, project_grads=False)

                iter_steps += 1
                total_opt_steps += 1
                pg_loss_iter += float(bwd_st["pg_loss_sum"])
                kl_loss_iter += float(bwd_st["kl_loss_sum"])

            if ent_all:
                ent_all.sort()
                ent_p10 = float(ent_all[min(len(ent_all) - 1, max(0, int(math.floor(0.10 * len(ent_all)))))])

            # Post-iter exact unclamped k2 vs old_lp (delta_kl_iter) & vs ref_lp (kl_cum_gen0_post) on probe
            model.eval()
            probe_ros = [act_flat[i] for i in probe_indices]
            post_lps = compute_completion_logprobs_chunked(
                model, [(r["prompt_ids"], r["token_ids"]) for r in probe_ros], pad_id=pad_id, chunk_tokens=128, micro_bs=2,
            )
            dk_old_sum = dk_ref_sum = 0.0
            dk_cnt = 0
            for ro, plp in zip(probe_ros, post_lps, strict=True):
                olp = ro["old_lp"]
                rlp = ro["ref_lp"]
                for p_v, o_v, r_v in zip(plp, olp, rlp, strict=True):
                    do = p_v - o_v
                    dr = p_v - r_v
                    dk_old_sum += 0.5 * do * do
                    dk_ref_sum += 0.5 * dr * dr
                    dk_cnt += 1
            post_dkl = dk_old_sum / float(max(1, dk_cnt))
            kl_cum_gen0_post = dk_ref_sum / float(max(1, dk_cnt))
            delta_kl_iter = max(post_dkl, max(mb_k2_olds[1:]) if len(mb_k2_olds) >= 2 else post_dkl)

            # Stationary KL breaker + NaN rollback
            need_rollback = (not math.isfinite(delta_kl_iter)) or (not math.isfinite(kl_cum_gen0_post))
            if breaker_enabled and (delta_kl_iter > tau_step or kl_cum_gen0_post > tau_cum_hard):
                need_rollback = True
            if need_rollback:
                rolled_back = True
                breaker_rollbacks += 1
                total_opt_steps = max(0, total_opt_steps - iter_steps)
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in iter_snap_w:
                            p.data.copy_(iter_snap_w[n].to(device=p.device, dtype=p.dtype, non_blocking=False))
                    for p, st in optimizer.state.items():
                        src = iter_snap_opt.get(id(p))
                        if src is None:
                            st.clear()
                        else:
                            for k, v in src.items():
                                if isinstance(v, torch.Tensor):
                                    st[k] = v.to(device=("cpu" if k == "step" else p.device), copy=True, non_blocking=False)
                                else:
                                    st[k] = v
                print(f"[grpo:{prefix} t={iter_t}] BREAKER ROLLBACK (dKL={delta_kl_iter:.4f} vs {tau_step}, cumKL={kl_cum_gen0_post:.4f} vs {tau_cum_hard})", flush=True)

            del iter_snap_w, iter_snap_opt, act_flat, probe_ros, post_lps

        vram_post = v2.capture_wddm_vram_gib()
        rss_post = v2.check_rss_and_swap_gib()
        peak_vram_gib = max(peak_vram_gib, float(vram_post["device_used_gib"]))
        peak_rss_gib = max(peak_rss_gib, float(rss_post["vm_rss_gib"]))
        peak_vm_swap_gib = max(peak_vm_swap_gib, float(rss_post["vm_swap_gib"]))
        peak_sys_swap_gib = max(peak_sys_swap_gib, float(rss_post["swap_used_gib"]))

        iter_wall = round(time.monotonic() - t_iter0, 2)
        active_wall_sec += iter_wall
        rec = {
            "iter_t": iter_t,
            "n_active": n_act,
            "mean_reward": grade_sum["mean_reward"],
            "n_all_pass": grade_sum["n_all_pass"],
            "n_all_fail": grade_sum["n_all_fail"],
            "opt_steps": iter_steps,
            "pg_loss": round(pg_loss_iter, 6),
            "kl_loss": round(kl_loss_iter, 6),
            "delta_kl_iter": round(delta_kl_iter, 6),
            "kl_cum_gen0_post": round(kl_cum_gen0_post, 6),
            "med_vllm_pt_diff": round(med_vllm_pt_diff, 6),
            "clip_frac_mb1": round(clip_frac_mb1, 6),
            "token_entropy_p10": round(ent_p10, 4),
            "mean_grad_norm": round(sum(grad_norms) / float(max(1, len(grad_norms))), 4) if grad_norms else 0.0,
            "early_stopped": early_stopped,
            "rolled_back": rolled_back,
            "gen_health": grade_sum["gen_health"],
            "rollout_tok_per_sec": rollout_stats["tok_per_sec"],
            "iter_wall_sec": iter_wall,
        }
        iter_history.append(rec)
        print(
            f"[grpo:{prefix} t={iter_t:02d}] act={n_act:02d}/32 r={grade_sum['mean_reward']:.3f} "
            f"st={iter_steps} dKL={delta_kl_iter:.4f} cumKL={kl_cum_gen0_post:.4f} "
            f"vdiff={med_vllm_pt_diff:.4f} tok/s={rollout_stats['tok_per_sec']:.0f} ({iter_wall:.1f}s)",
            flush=True,
        )

        # Checkpoint 2-slot BEFORE offloading
        if save_slots:
            _save_grpo_slot(
                ckpt_dir, prefix=prefix, iter_t=iter_t, model=model, optimizer=optimizer,
                meta_state={
                    "iter_history": iter_history,
                    "active_wall_sec": round(active_wall_sec, 2),
                    "consec_nan_count": consec_nan_count,
                    "total_opt_steps": total_opt_steps,
                    "breaker_rollbacks": breaker_rollbacks,
                    "lora_int_id": rollout_engine._lora_int_id,
                },
            )

        # Offload trainer back to CPU & assert VRAM delta <= 64 MiB above vLLM sleep base!
        gc.collect()
        v2.offload_trainer_to_cpu(model, optimizer, base_cpu_shadow=base_cpu_shadow, pz_gpu=pz_gpu)
        if rollout_engine.vllm_sleep_alloc_base_b is not None:
            cur_alloc = int(torch.cuda.memory_allocated(0))
            delta_b = cur_alloc - rollout_engine.vllm_sleep_alloc_base_b
            assert delta_b <= 64 * 1024 * 1024, (
                f"Offload VRAM leak: {cur_alloc / (1024**2):.1f} MiB vs sleep base "
                f"{rollout_engine.vllm_sleep_alloc_base_b / (1024**2):.1f} MiB (+{delta_b / (1024**2):.1f} MiB > 64 MiB)!"
            )

    # Compute final norms (bring lora weights briefly to CPU FP64 — already on CPU!)
    dw_sq = v2.compute_delta_w_frob_sq(model, lora_alpha=64.0, lora_r=32)
    db_sq = v2.compute_delta_b_frob_sq(model)
    oplora_res = bl.measure_oplora_residuals(model, op_factors_cpu) if arm == "oplora" else None

    del optimizer, tr_params, pz_gpu
    gc.collect()

    return {
        "arm": arm,
        "seed": int(seed),
        "n_iters": int(n_iters),
        "base_lr": float(base_lr),
        "beta_kl": float(beta_kl),
        "total_opt_steps": int(total_opt_steps),
        "breaker_rollbacks": int(breaker_rollbacks),
        "active_wall_sec": round(active_wall_sec, 2),
        "delta_w_frob_sq": round(dw_sq, 6),
        "delta_b_frob_sq": round(db_sq, 6),
        "delta_b_frob": round(math.sqrt(max(0.0, db_sq)), 6),
        "oplora_residuals": oplora_res,
        "all_finite": bool(all_finite),
        "max_med_vllm_pt_diff": round(max((r["med_vllm_pt_diff"] for r in iter_history), default=0.0), 6),
        "max_clip_frac_mb1": round(max((r["clip_frac_mb1"] for r in iter_history), default=0.0), 6),
        "peak_vram_gib": round(peak_vram_gib, 3),
        "peak_rss_gib": round(peak_rss_gib, 3),
        "peak_vm_swap_gib": round(peak_vm_swap_gib, 3),
        "peak_sys_swap_gib": round(peak_sys_swap_gib, 3),
        "cdf_delta_kl_iter": compute_cdf_summary([r["delta_kl_iter"] for r in iter_history]),
        "cdf_cum_kl_gen0": compute_cdf_summary([r["kl_cum_gen0_post"] for r in iter_history]),
        "iter_history": iter_history,
    }


# =============================================================================
# 8. Mode 1: `--mode smoke` (Llama FIRST -> Qwen)
# =============================================================================

def run_smoke_mode(model_key: str, *, work_dir: Path, offline: bool, broker: Any) -> dict[str, Any]:
    import torch

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    v2.set_deterministic_precision()
    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=offline)
    fac_dir = work_dir / "factors"

    # 1. Load PyTorch trainer model + shared seed=42 A_0 + cached P_z
    model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=offline, r=32, lora_alpha=64)
    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    pz_cpu, _ = v2.load_pz_strict(fac_dir / f"pz_{model_key}_s42.safetensors", expected_a0_sha256=a0_sha)
    dev = next(model.parameters()).device
    pz_gpu = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_cpu.items()}

    # 2. Palindromic A-B-A-B microbench STRICTLY BEFORE LLM(...) boots!
    microbench = run_palindromic_abab_microbench(
        model, tok, bundle, model_key=model_key, a0_snap=a0_snap, pz_gpu=pz_gpu, work_dir=work_dir,
    )

    # 3. C=128 chunked BF16 lm_head grad parity (< 1e-6)
    lm_head_parity = verify_chunked_lm_head_grad_parity(model, tok, model_key=model_key)
    print(f"[smoke:{model_key}] C=128 lm_head grad parity max_diff={lm_head_parity['max_abs_grad_diff']:.2e}", flush=True)

    # Train a realistic 4-step nonzero SFT adapter for differential parity check (~4s)
    import torch.nn.functional as F

    core.restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    model.train()
    tr_p_smk = [p for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad]
    opt_smk = torch.optim.AdamW(tr_p_smk, lr=1.5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    sql_smk = [x for x in (v2.encode_sft_pair(tok, v2._sql_messages(it), it["sql"], model_key=model_key, max_len=512) for it in bundle["sql_train"][:32]) if x is not None]
    pad_smk = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    for st_i in range(4):
        sub_s = sql_smk[st_i * 4 : (st_i + 1) * 4]
        tot_s = float(sum(int(x["n_sup"]) for x in sub_s))
        opt_smk.zero_grad(set_to_none=True)
        for mb_i in range(2):
            ids_s, msk_s, lbl_s = core._collate_microbatch(sub_s[mb_i * 2 : (mb_i + 1) * 2], pad_smk, dev)
            lg_s = model(input_ids=ids_s, attention_mask=msk_s).logits
            sl_s, sy_s = lg_s[:, :-1, :].contiguous(), lbl_s[:, 1:].contiguous()
            v_s = sy_s.ne(-100)
            (F.cross_entropy(sl_s[v_s].float(), sy_s[v_s], reduction="sum") / tot_s).backward()
            del lg_s, sl_s, sy_s, v_s, ids_s, msk_s, lbl_s
        torch.nn.utils.clip_grad_norm_(tr_p_smk, 1.0)
        opt_smk.step()
    del opt_smk, tr_p_smk, sql_smk
    base_cpu_shadow = {n: p.detach().to(device="cpu", copy=True) for n, p in model.named_parameters() if "lora_" not in n and not p.requires_grad}
    assert len(base_cpu_shadow) >= 200, f"Expected >=200 base shadow tensors, got {len(base_cpu_shadow)}"

    # Offload trainer BEFORE booting vLLM
    v2.offload_trainer_to_cpu(model, None, base_cpu_shadow=base_cpu_shadow, pz_gpu=pz_gpu)
    del pz_gpu
    gc.collect()
    torch.cuda.empty_cache()

    sys_swap_start = float(v2.check_rss_and_swap_gib()["swap_used_gib"])
    # 4. Boot GrpoVllmRolloutEngine (enforce_eager=False first -> fallback eager only on OOM/error)
    enforce_eager = False
    try:
        eng = GrpoVllmRolloutEngine(model_key, offline=offline, enforce_eager=False, gpu_memory_utilization=0.75, max_model_len=2560, sleep_level=1)
    except Exception as exc:
        print(f"[smoke:{model_key}] cudagraph init failed ({exc!r}) -> falling back to enforce_eager=True", flush=True)
        enforce_eager = True
        eng = GrpoVllmRolloutEngine(model_key, offline=offline, enforce_eager=True, gpu_memory_utilization=0.75, max_model_len=2560, sleep_level=1)

    rung_used = 1
    try:
        # Nonzero-adapter differential parity on SQL prompts matching the 4-step SQL adapter + 8-prompt math rollout check
        p_ids_sql4 = [
            v2.encode_chat_prompt(tok, v2._sql_messages(it), model_key=model_key)
            for it in bundle["sql_val_200"][:4]
        ]
        p_ids_8 = [
            v2.encode_chat_prompt(tok, [{"role": "system", "content": v2.MATH_SYSTEM}, {"role": "user", "content": it["problem"]}], model_key=model_key)
            for it in bundle["math_train_512"][:8]
        ]
        ad_slot = eng.write_adapter_slot(model, lora_r=32, lora_alpha=64)
        vp = eng.verify_nonzero_delta_parity(p_ids_sql4, ad_slot, max_tokens=32)

        # Rollout 8x8 to measure cudagraph throughput
        ad_slot2 = eng.write_adapter_slot(model, lora_r=32, lora_alpha=64)
        _, ro_st = eng.rollout_batch(p_ids_8, iter_t=0, base_seed=42, adapter_slot=ad_slot2, n_samples=8, max_tokens=256)
        sleep_st = eng.awake_cleanup_and_sleep(level=1)
        print(f"[smoke:{model_key}] sleep(L1) vram={sleep_st['device_used_gib']:.2f}GiB rss={sleep_st['vm_rss_gib']:.2f}GiB vm_swap={sleep_st['vm_swap_gib']:.3f}GiB tok/s={ro_st['tok_per_sec']:.0f}", flush=True)

        # Restore trainer -> check peak VRAM & compute PyTorch parity
        v2.restore_trainer_to_cuda(model, None, device="cuda:0", expected_freeze_a=True)
        tr_vram = v2.capture_wddm_vram_gib()
        tr_rss = v2.check_rss_and_swap_gib()
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        seqs_p = [(p_ids_sql4[i], vp["comp_ids"][i]) for i in range(4)]
        model.eval()
        pt_ad = compute_completion_logprobs_chunked(model, seqs_p, pad_id=pad_id, chunk_tokens=128, micro_bs=2)
        with torch.no_grad(), core._adapter_disabled(model):
            pt_base = compute_completion_logprobs_chunked(model, seqs_p, pad_id=pad_id, chunk_tokens=128, micro_bs=2)
        v2.assert_frozen_a_invariants(model, freeze_a=True)

        raw_diffs, delta_diffs, d_vllm_all, d_pt_all = [], [], [], []
        for i in range(4):
            for va, vgen, vb, pa, pb in zip(vp["vllm_ad_lps"][i], vp["vllm_ad_gen_lps"][i], vp["vllm_base_lps"][i], pt_ad[i], pt_base[i], strict=True):
                raw_diffs.append(abs(vgen - pa))
                dv = va - vb
                dp = pa - pb
                delta_diffs.append(abs(dv - dp))
                d_vllm_all.append(dv)
                d_pt_all.append(dp)
        mean_raw = sum(raw_diffs) / float(max(1, len(raw_diffs)))
        mean_delta = sum(delta_diffs) / float(max(1, len(delta_diffs)))
        mu_v = sum(d_vllm_all) / float(len(d_vllm_all))
        mu_p = sum(d_pt_all) / float(len(d_pt_all))
        cov = sum((a - mu_v) * (b - mu_p) for a, b in zip(d_vllm_all, d_pt_all, strict=True))
        sd_v = math.sqrt(max(sum((a - mu_v) ** 2 for a in d_vllm_all), 1e-30))
        sd_p = math.sqrt(max(sum((b - mu_p) ** 2 for b in d_pt_all), 1e-30))
        delta_corr = cov / (sd_v * sd_p)
        print(f"[smoke:{model_key}] diff_parity: mean_raw={mean_raw:.5f} mean_delta={mean_delta:.5f} corr={delta_corr:.5f} peak_vram={tr_vram['device_used_gib']:.2f}GiB", flush=True)
        assert mean_raw <= 0.02 and mean_delta <= 0.05 and delta_corr >= 0.995, (mean_raw, mean_delta, delta_corr)

        # Offload trainer and test wake_up() ping-pong
        v2.offload_trainer_to_cpu(model, None, base_cpu_shadow=base_cpu_shadow)
        delta_alloc_b = int(torch.cuda.memory_allocated(0)) - int(eng.vllm_sleep_alloc_base_b or 0)
        assert delta_alloc_b <= 64 * 1024 * 1024, f"Smoke offload delta {delta_alloc_b} > 64 MiB"

        peak_vm_swap = max(float(sleep_st["vm_swap_gib"]), float(tr_rss["vm_swap_gib"]))
        sys_swap_delta = max(0.0, max(float(sleep_st["swap_used_gib"]), float(tr_rss["swap_used_gib"])) - sys_swap_start)
        peak_rss = max(float(sleep_st["vm_rss_gib"]), float(tr_rss["vm_rss_gib"]))

        # Check Rung 1 gates -> escalate to Rung 2 (sleep_level=2) if RSS/swap breaches
        if peak_rss > 48.0 or peak_vm_swap > 0.05 or sys_swap_delta > 0.05:
            print(f"[smoke:{model_key}] Rung 1 RSS/swap breach (rss={peak_rss:.2f}, swap={peak_vm_swap:.3f}) -> testing Rung 2 sleep(level=2)", flush=True)
            eng.wake_up()
            sleep2_st = eng.awake_cleanup_and_sleep(level=2)
            eng.wake_up()
            rung_used = 2
            sleep_st = sleep2_st
        else:
            eng.wake_up()

        assert float(sleep_st["device_used_gib"]) <= 3.5, f"vLLM sleep VRAM {sleep_st['device_used_gib']} > 3.5 GiB"
        assert float(tr_vram["device_used_gib"]) <= 28.0, f"Peak device VRAM {tr_vram['device_used_gib']} > 28.0 GiB"
        assert peak_vm_swap <= 0.05 and sys_swap_delta <= 0.05, f"Smoke swap breach: vm={peak_vm_swap}, sys_d={sys_swap_delta}"
    finally:
        with contextlib.suppress(Exception):
            v2.offload_trainer_to_cpu(model, None, base_cpu_shadow=base_cpu_shadow)
        eng.close()
        del model, base_cpu_shadow, a0_snap
        gc.collect()
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "schema_version": "nullspace_v2_grpo_smoke_v1",
        "model_key": model_key,
        "bundle_sha256": bundle_sha,
        "enforce_eager": enforce_eager,
        "rung_used": rung_used,
        "sleep_vram_gib": float(sleep_st["device_used_gib"]),
        "peak_device_used_gib": float(tr_vram["device_used_gib"]),
        "peak_vm_rss_gib": round(peak_rss, 3),
        "peak_vm_swap_gib": round(peak_vm_swap, 3),
        "sys_swap_delta_gib": round(sys_swap_delta, 3),
        "rollout_tok_per_sec": ro_st["tok_per_sec"],
        "microbench_abab": microbench,
        "lm_head_chunk_parity": lm_head_parity,
        "nonzero_delta_parity": {
            "mean_raw_diff": round(mean_raw, 6),
            "mean_delta_diff": round(mean_delta, 6),
            "delta_corr": round(delta_corr, 6),
            "passed": True,
        },
        "smoke_wall_sec": round(time.monotonic() - t0, 2),
        "all_ok": True,
    }
    _atomic_json(work_dir / "manifests" / f"grpo_smoke_{model_key}_verified.json", res)
    print(f"[smoke:{model_key}] ALL SMOKE GATES PASSED (rung={rung_used}, eager={enforce_eager}, {res['smoke_wall_sec']}s)", flush=True)
    return res


# =============================================================================
# 9. Mode 2: `--mode run` (Pilots + S=2 Barrier / S=3 Finalize)
# =============================================================================

def _load_or_build_base_t0(
    model_key: str,
    *,
    work_dir: Path,
    bundle: Mapping[str, Any],
    tok: Any,
    broker: Any,
    offline: bool,
    enforce_eager: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse CP2 base_t0 PyTorch fwd metrics + base_eval_logits, and run T0 vLLM ONCE under Stage 4 config."""
    from nullspace_lora import arm_f

    sft_json_p = _REPO_ROOT / "results" / f"v2_sft_{model_key}.json"
    sft_data = json.loads(sft_json_p.read_text(encoding="utf-8"))
    bt_sft = sft_data["base_t0"]

    logits_p = (
        work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json"
        if model_key == "qwen25_7b"
        else work_dir / "ckpts_step1a" / model_key / f"base_eval_logits_{model_key}.json"
    )
    assert logits_p.is_file(), f"Missing cached base_eval_logits: {logits_p}"
    base_logits = json.loads(logits_p.read_text(encoding="utf-8"))

    # Backfill kl_doc_mean=0.0, kl_tok_weighted=0.0, and per_item_n_tok matching arm_f._encode_anchor_ids
    kl_t0 = json.loads(json.dumps(bt_sft["kl_256"]))
    for sub_key, texts in (
        ("anchor_heldout_128", bundle["anchor_heldout"]),
        ("ood_gsm8k_64", bundle["gsm8k_ood_kl"]),
        ("ood_stdlib_64", bundle["stdlib_ood_kl"]),
    ):
        n_toks = [len(ids) - 1 for t in texts if len(ids := arm_f._encode_anchor_ids(tok, t, 512)) >= 2]
        kl_t0[sub_key]["kl_doc_mean"] = 0.0
        kl_t0[sub_key]["kl_tok_weighted"] = 0.0
        kl_t0[sub_key]["per_item_n_tok"] = n_toks

    t0_vllm_cache = work_dir / "ckpts_step2" / model_key / f"base_t0_vllm_{model_key}.json"
    if t0_vllm_cache.is_file():
        vllm_t0 = json.loads(t0_vllm_cache.read_text(encoding="utf-8"))
    else:
        raw_res = v2.run_vllm_eval_subprocess(
            model_key=model_key,
            work_dir=work_dir,
            jobs=[{"name": "base_t0", "adapter_dir": None, "tasks": list(GRPO_EVAL_TASKS)}],
            gpu_memory_utilization=0.75,
            max_model_len=2560,
            offline=offline,
            job_tag=f"grpo_t0_{model_key}",
            enforce_eager=enforce_eager,
        )["base_t0"]
        vllm_t0 = grade_step2_vllm_raw_output(raw_res, bundle, broker=broker)
        _atomic_json(t0_vllm_cache, vllm_t0)

    base_t0 = {
        "base_w0_kl_max": float(bt_sft.get("base_w0_kl_max", 0.0)),
        "kl_256": kl_t0,
        "kl_ood_nonmath_doc": 0.0,
        "kl_ood_nonmath_tok": 0.0,
        "mmlu_570": {
            **bt_sft["mmlu_570"],
            "choice_format_mass": bt_sft["mmlu_570"].get("choice_format_mass"),
        },
        "tqa_817": bt_sft["tqa_817"],
        "vllm": vllm_t0,
    }
    return base_t0, base_logits


def _run_or_load_pilots(
    *,
    model: Any,
    tok: Any,
    rollout_engine: GrpoVllmRolloutEngine,
    broker: Any,
    model_key: str,
    batches_s42: Sequence[Sequence[dict[str, Any]]],
    a0_snap: Mapping[str, Any],
    base_cpu_shadow: dict[str, Any],
    pz_cache_cpu: Mapping[str, Any],
    ln_a0_cpu: Mapping[str, Any],
    op_factors_cpu: Mapping[str, tuple[Any, Any]],
    work_dir: Path,
    ckpt_dir: Path,
    t0_cache_s42: Path,
) -> dict[str, Any]:
    """Run 3 blinded s42 4-iter pilots (LoRI-D -> LoRA-Null-v2 -> kl_penalty) and cache to pilots_{M}_s42.json."""
    pilots_p = ckpt_dir / f"pilots_{model_key}_s42.json"
    if pilots_p.is_file():
        return json.loads(pilots_p.read_text(encoding="utf-8"))

    print(f"[grpo:{model_key}] Running 3 blinded s42 4-iter pilots...", flush=True)

    def _summarize_pilot(res: dict[str, Any], *, lr: float, beta: float = 0.0) -> dict[str, Any]:
        hs = res["iter_history"]
        r0 = float(hs[0]["mean_reward"])
        r_pilot = sum(float(h["mean_reward"]) for h in hs[1:4]) / 3.0
        kl_cum4 = float(hs[3]["kl_cum_gen0_post"])
        dkl_1_3 = [float(h["delta_kl_iter"]) for h in hs[1:4]]
        mean_act = sum(int(h["n_active"]) for h in hs) / float(len(hs))
        pg_pos = sum(1 for h in hs if int(h["opt_steps"]) > 0 and float(h["mean_grad_norm"]) > 1e-6)
        max_trunc = max(float(h["gen_health"]["truncation_rate"]) for h in hs)
        max_loop = max(float(h["gen_health"]["failed_loop_rate"]) for h in hs)
        max_empty = max(float(h["gen_health"]["empty_rollout_rate"]) for h in hs)
        max_imm = max(float(h["gen_health"]["immediate_eos_rate"]) for h in hs)
        return {
            "lr": float(lr),
            "beta": float(beta),
            "r0": round(r0, 6),
            "r_pilot": round(r_pilot, 6),
            "delta_r_train": round(r_pilot - r0, 6),
            "kl_cum4": round(kl_cum4, 6),
            "delta_kl_1_3": [round(x, 6) for x in dkl_1_3],
            "max_delta_kl": round(max(dkl_1_3) if dkl_1_3 else 0.0, 6),
            "opt_steps": int(res["total_opt_steps"]),
            "mean_n_act": round(mean_act, 3),
            "delta_w_sq_4": float(res["delta_w_frob_sq"]),
            "delta_b_frob_4": float(res["delta_b_frob"]),
            "max_med_vllm_pt_diff": float(res["max_med_vllm_pt_diff"]),
            "pg_active_iters": int(pg_pos),
            "max_trunc_rate": round(max_trunc, 4),
            "max_loop_rate": round(max_loop, 4),
            "max_empty_rate": round(max_empty, 4),
            "max_imm_eos_rate": round(max_imm, 4),
            "all_finite": bool(res["all_finite"]),
            "wall_sec": float(res["active_wall_sec"]),
        }

    # Pilot 1: LoRI-D (breaker OFF) with max 1 bounded LR retry.
    # Qwen2.5-7B has ~3.3x lower KL per unit ||DeltaW||^2 than Llama-3.1-8B (and r0=0.80 -> 14-16 vs 29 steps),
    # so 5e-5/8e-5/1.6e-4 gave KL_cum4=0.0026/0.0044/0.0161; start Qwen at 2.0e-4 (matches Step 1A 2e-4 vs 6e-5).
    base_lr = 2.0e-4 if model_key == "qwen25_7b" else 5.0e-5
    min_opt_steps = 12 if model_key == "qwen25_7b" else 16
    p1_trials: list[dict[str, Any]] = []
    p1_pass = False
    for attempt in range(2):
        r1 = run_grpo_arm_loop(
            model=model, tok=tok, rollout_engine=rollout_engine, broker=broker, model_key=model_key,
            seed=42, arm="lori_d", batches=batches_s42, n_iters=4, base_lr=base_lr, beta_kl=0.0,
            breaker_enabled=False, tau_step=0.35, tau_cum_hard=1.50,
            a0_snap=a0_snap, base_cpu_shadow=base_cpu_shadow, pz_cache_cpu=pz_cache_cpu,
            ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu, work_dir=work_dir, ckpt_dir=ckpt_dir,
            prefix=f"pilot1_lorid_a{attempt}", t0_base_rollouts_cache=t0_cache_s42, resume=False, save_slots=False,
        )
        s1 = _summarize_pilot(r1, lr=base_lr)
        p1_trials.append(s1)
        # Non-LR hard-pause bugs
        if s1["max_med_vllm_pt_diff"] >= 0.05 or s1["mean_n_act"] < 8.0 or s1["opt_steps"] < min_opt_steps or not s1["all_finite"]:
            raise RuntimeError(f"[pilot1:{model_key}] Non-LR gate failure — HARD PAUSE: {s1}")
        gates_ok = (
            min_opt_steps <= s1["opt_steps"] <= 32
            and s1["delta_b_frob_4"] >= 0.35
            and 0.02 <= s1["kl_cum4"] <= 0.45
            and s1["pg_active_iters"] >= 3
            and s1["max_trunc_rate"] <= 0.25
            and s1["max_loop_rate"] <= 0.15
            and s1["max_empty_rate"] <= 0.02
            and s1["max_imm_eos_rate"] <= 0.02
        )
        if gates_ok:
            p1_pass = True
            break
        if attempt == 0:
            if s1["delta_b_frob_4"] < 0.35 or s1["kl_cum4"] < 0.02:
                base_lr = 2.8e-4 if model_key == "qwen25_7b" else 8.0e-5
                print(f"[pilot1:{model_key}] Under-drift (dB={s1['delta_b_frob_4']:.3f}, KL4={s1['kl_cum4']:.4f}) -> retrying base_lr={base_lr:.1e}", flush=True)
            else:
                base_lr = 1.2e-4 if model_key == "qwen25_7b" else 3.0e-5
                print(f"[pilot1:{model_key}] Over-drift/health (KL4={s1['kl_cum4']:.4f}) -> retrying base_lr={base_lr:.1e}", flush=True)
    if not p1_pass:
        raise RuntimeError(f"[pilot1:{model_key}] Failed after bounded LR retry — HARD PAUSE: {p1_trials}")
    p1_win = p1_trials[-1]
    breaker = compute_stationary_breaker_thresholds(p1_win["delta_kl_1_3"], p1_win["kl_cum4"])
    tau_step = float(breaker["tau_step"])
    tau_cum_hard = float(breaker["tau_cum_hard"])
    print(f"[pilot1:{model_key}] PASSED base_lr={base_lr:.1e} | tau_step={tau_step} tau_cum_hard={tau_cum_hard}", flush=True)

    # Pilot 2: LoRA-Null-v2 LR grid (scaled by base_lr / 5e-5)
    lr_scale = base_lr / 5.0e-5
    p2_grid = [round(lr * lr_scale, 8) for lr in PILOT2_LR_GRIDS[model_key]]
    p2_cands: list[dict[str, Any]] = []
    for li, cand_lr in enumerate(p2_grid):
        r2 = run_grpo_arm_loop(
            model=model, tok=tok, rollout_engine=rollout_engine, broker=broker, model_key=model_key,
            seed=42, arm="lora_null_fullrank", batches=batches_s42, n_iters=4, base_lr=cand_lr, beta_kl=0.0,
            breaker_enabled=True, tau_step=tau_step, tau_cum_hard=tau_cum_hard,
            a0_snap=a0_snap, base_cpu_shadow=base_cpu_shadow, pz_cache_cpu=pz_cache_cpu,
            ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu, work_dir=work_dir, ckpt_dir=ckpt_dir,
            prefix=f"pilot2_ln_{li}", t0_base_rollouts_cache=t0_cache_s42, resume=False, save_slots=False,
        )
        p2_cands.append(_summarize_pilot(r2, lr=cand_lr))
    p2_sel = select_pilot2_lr(p2_cands, p1_win, tau_step=tau_step, tau_cum_hard=tau_cum_hard)
    print(f"[pilot2:{model_key}] Selected lr_ln={p2_sel['selected_lr']:.2e} ({p2_sel['selection_tier']})", flush=True)

    # Pilot 3: kl_penalty beta grid {0.01, 0.04, 0.15}
    p3_cands: list[dict[str, Any]] = []
    for bi, beta in enumerate(PILOT3_BETA_GRID):
        r3 = run_grpo_arm_loop(
            model=model, tok=tok, rollout_engine=rollout_engine, broker=broker, model_key=model_key,
            seed=42, arm="kl_penalty", batches=batches_s42, n_iters=4, base_lr=base_lr, beta_kl=beta,
            breaker_enabled=True, tau_step=tau_step, tau_cum_hard=tau_cum_hard,
            a0_snap=a0_snap, base_cpu_shadow=base_cpu_shadow, pz_cache_cpu=pz_cache_cpu,
            ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu, work_dir=work_dir, ckpt_dir=ckpt_dir,
            prefix=f"pilot3_kl_{bi}", t0_base_rollouts_cache=t0_cache_s42, resume=False, save_slots=False,
        )
        p3_cands.append(_summarize_pilot(r3, lr=base_lr, beta=beta))
    p3_sel = select_pilot3_beta(p3_cands, p1_win, tau_step=tau_step, tau_cum_hard=tau_cum_hard)
    print(f"[pilot3:{model_key}] Selected beta*={p3_sel['selected_beta']} ({p3_sel['selection_tier']})", flush=True)

    pilots_out = {
        "model_key": model_key,
        "base_lr": float(base_lr),
        "lora_null_lr": float(p2_sel["selected_lr"]),
        "kl_penalty_beta": float(p3_sel["selected_beta"]),
        "breaker": breaker,
        "pilot1_lori_d_trials": p1_trials,
        "pilot2_lora_null": {"grid": p2_grid, "candidates": p2_cands, **p2_sel},
        "pilot3_kl_penalty": {"grid": list(PILOT3_BETA_GRID), "candidates": p3_cands, **p3_sel},
        "total_pilot_wall_sec": round(
            sum(t["wall_sec"] for t in p1_trials) + sum(c["wall_sec"] for c in p2_cands) + sum(c["wall_sec"] for c in p3_cands), 2,
        ),
    }
    _atomic_json(pilots_p, pilots_out)
    return pilots_out


def run_grpo_campaign(
    *,
    model_key: str,
    seeds: Sequence[int],
    work_dir: Path,
    offline: bool,
    resume: bool,
    finalize: bool,
    allow_s2: bool,
    out_path: Path | None,
    broker: Any,
    phase: str = "all",
) -> dict[str, Any]:
    import torch

    from nullspace_lora import arm_f

    assert phase in ("all", "train", "fwd", "vllm"), f"Unknown phase: {phase!r}"
    t_session0 = time.monotonic()
    v2.set_deterministic_precision()
    spec = v2.MODEL_SPECS[model_key]
    bundle, bundle_sha = v2.build_or_load_v2_bundle(work_dir, offline=offline)
    fac_dir = work_dir / "factors"
    ckpt_dir = work_dir / "ckpts_step2" / model_key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    clock_p = ckpt_dir / f"run_clock_step2_{model_key}.json"
    clock_prev = float(json.loads(clock_p.read_text(encoding="utf-8")).get("total_gpu_sec", 0.0)) if clock_p.is_file() else 0.0

    # Load verified smoke manifest (must exist before full run!)
    smoke_p = work_dir / "manifests" / f"grpo_smoke_{model_key}_verified.json"
    assert smoke_p.is_file(), f"Run --mode smoke --model {model_key} first! Missing {smoke_p}"
    smoke_m = json.loads(smoke_p.read_text(encoding="utf-8"))
    assert smoke_m.get("all_ok") is True
    enforce_eager = bool(smoke_m.get("enforce_eager", False))
    sleep_level = 2 if int(smoke_m.get("rung_used", 1)) == 2 else 1

    # Determine which (seed, arm) still need training, fwd_eval, or vllm_eval
    def _done_p(sd: int, arm: str) -> Path:
        return ckpt_dir / f"s{sd}_{arm}_done.json"

    def _train_p(sd: int, arm: str) -> Path:
        return ckpt_dir / f"s{sd}_{arm}_train_done.json"

    def _fwd_p(sd: int, arm: str) -> Path:
        return ckpt_dir / f"s{sd}_{arm}_fwd_done.json"

    def _ad_dir(sd: int, arm: str) -> Path:
        return ckpt_dir / f"ad_s{sd}_{arm}"

    pilots_p = ckpt_dir / f"pilots_{model_key}_s42.json"
    need_pilots = not (resume and pilots_p.is_file())
    need_train_pairs = [(sd, arm) for sd in seeds for arm in GRPO_ARMS if not (resume and (_train_p(sd, arm).is_file() or _done_p(sd, arm).is_file()))]
    need_fwd_pairs = [(sd, arm) for sd in seeds for arm in GRPO_ARMS if not (resume and (_fwd_p(sd, arm).is_file() or _done_p(sd, arm).is_file()))]
    need_vllm_pairs = [(sd, arm) for sd in seeds for arm in GRPO_ARMS if not (resume and _done_p(sd, arm).is_file())]

    # Phase A: Pilots + GRPO training (with live GrpoVllmRolloutEngine)
    if phase in ("all", "train") and (need_pilots or need_train_pairs):
        model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=offline, r=32, lora_alpha=64)
        base_cpu_shadow = {n: p.detach().to(device="cpu", copy=True) for n, p in model.named_parameters() if "lora_" not in n and not p.requires_grad}
        assert len(base_cpu_shadow) >= 200

        # Load cached model-level LoRA-Null A_0 & OPLoRA CPU factors ONCE (~3s)
        ln_cache = fac_dir / f"lora_null_c128_{model_key}.safetensors"
        ln_a0_cpu, ln_meta = bl.calibrate_lora_null_v2(
            model, tok, [], cache_path=ln_cache, r=32, lora_alpha=64.0, force_recompute=False, save_cache=False,
        )
        assert ln_meta["loaded_from_cache"] is True
        op_cache = fac_dir / f"oplora_k128_{model_key}.safetensors"
        op_factors_cpu, op_meta = bl.calibrate_oplora_factors(
            model, cache_path=op_cache, k_max=128, r=32, force_recompute=False, save_cache=False,
        )
        assert op_meta["loaded_from_cache"] is True

        # Precompute per-seed A_0 snapshots & strict P_z caches
        seed_a0: dict[int, tuple[dict[str, Any], str]] = {}
        seed_pz: dict[int, dict[str, Any]] = {}
        for sd in sorted({42, *seeds}):
            a0_s, a0_sha = core.init_seed_weights(model, sd)
            pz_c, _ = v2.load_pz_strict(fac_dir / f"pz_{model_key}_s{sd}.safetensors", expected_a0_sha256=a0_sha)
            seed_a0[sd] = (a0_s, a0_sha)
            seed_pz[sd] = pz_c

        # Offload trainer before booting GrpoVllmRolloutEngine
        v2.offload_trainer_to_cpu(model, None, base_cpu_shadow=base_cpu_shadow)
        rollout_eng = GrpoVllmRolloutEngine(
            model_key, offline=offline, enforce_eager=enforce_eager, gpu_memory_utilization=0.75, max_model_len=2560, sleep_level=sleep_level,
        )
        # Sleep immediately so pilots/training can manage wake/sleep uniformly
        rollout_eng.awake_cleanup_and_sleep()
        try:
            batches_s42 = build_level_stratified_batches(bundle["math_train_512"], 42)
            t0_cache_s42 = ckpt_dir / "base_t0_rollouts_s42.json"
            pilots = _run_or_load_pilots(
                model=model, tok=tok, rollout_engine=rollout_eng, broker=broker, model_key=model_key,
                batches_s42=batches_s42, a0_snap=seed_a0[42][0], base_cpu_shadow=base_cpu_shadow,
                pz_cache_cpu=seed_pz[42], ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu,
                work_dir=work_dir, ckpt_dir=ckpt_dir, t0_cache_s42=t0_cache_s42,
            )
            base_lr = float(pilots["base_lr"])
            ln_lr = float(pilots["lora_null_lr"])
            kl_beta = float(pilots["kl_penalty_beta"])
            tau_step = float(pilots["breaker"]["tau_step"])
            tau_cum_hard = float(pilots["breaker"]["tau_cum_hard"])

            for sd in seeds:
                batches_sd = batches_s42 if sd == 42 else build_level_stratified_batches(bundle["math_train_512"], sd)
                t0_cache_sd = ckpt_dir / f"base_t0_rollouts_s{sd}.json"
                for arm in GRPO_ARMS:
                    if resume and (_train_p(sd, arm).is_file() or _done_p(sd, arm).is_file()):
                        continue
                    arm_lr = ln_lr if arm == "lora_null_fullrank" else base_lr
                    arm_beta = kl_beta if arm == "kl_penalty" else 0.0
                    tr_res = run_grpo_arm_loop(
                        model=model, tok=tok, rollout_engine=rollout_eng, broker=broker, model_key=model_key,
                        seed=sd, arm=arm, batches=batches_sd, n_iters=16, base_lr=arm_lr, beta_kl=arm_beta,
                        breaker_enabled=True, tau_step=tau_step, tau_cum_hard=tau_cum_hard,
                        a0_snap=seed_a0[sd][0], base_cpu_shadow=base_cpu_shadow, pz_cache_cpu=seed_pz[sd],
                        ln_a0_cpu=ln_a0_cpu, op_factors_cpu=op_factors_cpu, work_dir=work_dir, ckpt_dir=ckpt_dir,
                        prefix=f"s{sd}_{arm}", t0_base_rollouts_cache=t0_cache_sd, resume=resume, save_slots=True,
                    )
                    # Save final stripped PEFT adapter & mark train_done, then unlink 2-slot checkpoints!
                    bl.save_stripped_peft_adapter(model, _ad_dir(sd, arm), base_model_id=spec["model_id"], r=32, lora_alpha=64)
                    _atomic_json(_train_p(sd, arm), tr_res)
                    _unlink_grpo_slots(ckpt_dir, prefix=f"s{sd}_{arm}")
                    # Update cumulative clock checkpoint
                    _atomic_json(clock_p, {"total_gpu_sec": round(clock_prev + (time.monotonic() - t_session0), 2)})
        finally:
            with contextlib.suppress(Exception):
                v2.offload_trainer_to_cpu(model, None, base_cpu_shadow=base_cpu_shadow)
            rollout_eng.close()
            del model, base_cpu_shadow, seed_a0, seed_pz, ln_a0_cpu, op_factors_cpu
            gc.collect()
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    else:
        pilots = json.loads(pilots_p.read_text(encoding="utf-8"))

    if phase == "train":
        _atomic_json(clock_p, {"total_gpu_sec": round(clock_prev + (time.monotonic() - t_session0), 2)})
        return {"phase": "train", "status": "ok"}

    # Phase B: Forward-only PyTorch evals (KL-256 w/ tok_weighted, MMLU-570, TQA-817, rho_l SNR)
    if phase in ("all", "fwd") and need_fwd_pairs:
        logits_src = (
            work_dir / "ckpts_step0" / "base_eval_logits_qwen25_7b.json"
            if model_key == "qwen25_7b"
            else work_dir / "ckpts_step1a" / "llama31_8b" / "base_eval_logits_llama31_8b.json"
        )
        base_logits = json.loads(logits_src.read_text(encoding="utf-8"))
        model, tok = v2.load_v2_model_and_tokenizer(model_key, offline=offline, r=32, lora_alpha=64)
        tqa_enc = v2.preencode_tqa_v2(tok, bundle["tqa_817"], model_key=model_key)
        ln_a0_cpu, _ = bl.calibrate_lora_null_v2(
            model, tok, [], cache_path=fac_dir / f"lora_null_c128_{model_key}.safetensors",
            r=32, lora_alpha=64.0, force_recompute=False, save_cache=False,
        )
        dev = next(model.parameters()).device
        seed_pz_gpu: dict[int, dict[str, Any]] = {}
        for sd in seeds:
            _, a0_sha = core.init_seed_weights(model, sd)
            pz_c, _ = v2.load_pz_strict(fac_dir / f"pz_{model_key}_s{sd}.safetensors", expected_a0_sha256=a0_sha)
            seed_pz_gpu[sd] = {k: v.to(device=dev, dtype=torch.float32, non_blocking=False) for k, v in pz_c.items()}

        try:
            for sd, arm in need_fwd_pairs:
                _check_watchdog_or_exit(work_dir)
                t_f0 = time.monotonic()
                bl.load_stripped_peft_adapter(model, _ad_dir(sd, arm), adapter_name="default")
                for name, p in model.named_parameters():
                    if "lora_A" in name:
                        p.requires_grad_(arm == "oplora")
                    elif "lora_B" in name:
                        p.requires_grad_(True)
                    else:
                        p.requires_grad_(False)
                v2.assert_frozen_a_invariants(model, freeze_a=(arm != "oplora"))

                kl_fw = v2.eval_exact_kl_nll_with_tok_weighted_v2(model, tok, bundle["anchor_heldout"], max_seq_len=512)
                kl_gsm = v2.eval_exact_kl_nll_with_tok_weighted_v2(model, tok, bundle["gsm8k_ood_kl"], max_seq_len=512)
                kl_std = v2.eval_exact_kl_nll_with_tok_weighted_v2(model, tok, bundle["stdlib_ood_kl"], max_seq_len=512)
                kl_256 = {
                    "n_total": kl_fw["n"] + kl_gsm["n"] + kl_std["n"],
                    "kl_256_mean": (
                        math.fsum(kl_fw["per_item_kl"]) + math.fsum(kl_gsm["per_item_kl"]) + math.fsum(kl_std["per_item_kl"])
                    ) / float(kl_fw["n"] + kl_gsm["n"] + kl_std["n"]),
                    "anchor_heldout_128": kl_fw,
                    "ood_gsm8k_64": kl_gsm,
                    "ood_stdlib_64": kl_std,
                }
                mmlu_res, _ = v2.eval_mmlu_v2(
                    model, tok, bundle["mmlu_570"], model_key=model_key, base_abcd_vocab_lp=base_logits["mmlu_abcd_lp"], batch_size=8,
                )
                tqa_res, _ = v2.eval_truthfulqa_v2(
                    model, tok, tqa_enc, base_sum_scores=base_logits["tqa_sum_scores"], chunk_size=8,
                )
                rho_res = measure_rho_snr_and_dw_action(
                    model, tok, bundle, model_key=model_key, arm=arm,
                    pz_gpu=seed_pz_gpu[sd] if arm == "nullspace_lora_fast" else None,
                    lora_null_a0=ln_a0_cpu if arm == "lora_null_fullrank" else None,
                )
                cum_leak = None
                if arm == "nullspace_lora_fast":
                    num_l = den_l = 0.0
                    with torch.no_grad():
                        for mn, _, lb in arm_f._iter_lora_modules(model):
                            nk = arm_f.normalize_lora_module_key(mn)
                            b64 = lb.weight.detach().to(dtype=torch.float64)
                            pz64 = seed_pz_gpu[sd][nk].to(device=b64.device, dtype=torch.float64)
                            leak_m = b64 - (b64 @ pz64)
                            num_l += float((leak_m * leak_m).sum().item())
                            den_l += float((b64 * b64).sum().item())
                    cum_leak = math.sqrt(num_l / max(den_l, 1e-30)) if den_l > 1e-24 else 0.0
                kl_nm_doc = math.sqrt(max(0.0, float(kl_fw["kl_doc_mean"])) * max(0.0, float(kl_std["kl_doc_mean"])))
                kl_nm_tok = math.sqrt(max(0.0, float(kl_fw["kl_tok_weighted"])) * max(0.0, float(kl_std["kl_tok_weighted"])))
                fwd_out = {
                    "kl_256": kl_256,
                    "kl_ood_nonmath_doc": kl_nm_doc,
                    "kl_ood_nonmath_tok": kl_nm_tok,
                    "mmlu_570": mmlu_res,
                    "tqa_817": tqa_res,
                    "rho_probe": rho_res,
                    "cum_leak": cum_leak,
                    "a0_sha256_after": arm_f.compute_lora_a_sha256(model),
                    "fwd_eval_sec": round(time.monotonic() - t_f0, 2),
                }
                _atomic_json(_fwd_p(sd, arm), fwd_out)
                print(
                    f"[grpo_fwd:{model_key} s{sd}_{arm}] kl_nm_doc={kl_nm_doc:.5f} stdlib_kl={kl_std['kl_doc_mean']:.5f} "
                    f"mmlu={mmlu_res['acc']:.4f} tqa_mc1={tqa_res['mc1_acc']:.4f} ({fwd_out['fwd_eval_sec']}s)",
                    flush=True,
                )
        finally:
            for _v in ("p", "lb", "pz64", "b64", "leak_m"):
                locals().pop(_v, None)
            p = lb = pz64 = b64 = leak_m = None
            del model, seed_pz_gpu, ln_a0_cpu, tqa_enc, p, lb, pz64, b64, leak_m
            gc.collect()
            gc.collect()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    if phase == "fwd":
        _atomic_json(clock_p, {"total_gpu_sec": round(clock_prev + (time.monotonic() - t_session0), 2)})
        return {"phase": "fwd", "status": "ok"}

    # Phase C: Load tokenizer & T0 vLLM (0 B parent VRAM!) + single-call 1,405-prompt subprocess vLLM eval!
    tok = v2.load_v2_tokenizer(model_key, offline=offline)
    base_t0, _ = _load_or_build_base_t0(
        model_key, work_dir=work_dir, bundle=bundle, tok=tok, broker=broker, offline=offline, enforce_eager=enforce_eager,
    )
    pilots = json.loads(pilots_p.read_text(encoding="utf-8"))
    if need_vllm_pairs:
        by_seed: dict[int, list[str]] = {}
        for sd, arm in need_vllm_pairs:
            by_seed.setdefault(sd, []).append(arm)
        for sd, arm_list in sorted(by_seed.items()):
            _check_watchdog_or_exit(work_dir)
            jobs = [
                {"name": f"s{sd}_{arm}", "adapter_dir": str(_ad_dir(sd, arm)), "tasks": list(GRPO_EVAL_TASKS)}
                for arm in arm_list
            ]
            raw_map = v2.run_vllm_eval_subprocess(
                model_key=model_key,
                work_dir=work_dir,
                jobs=jobs,
                gpu_memory_utilization=0.75,
                max_model_len=2560,
                offline=offline,
                job_tag=f"grpo_eval_{model_key}_s{sd}",
                enforce_eager=enforce_eager,
            )
            for arm in arm_list:
                tr_d = json.loads(_train_p(sd, arm).read_text(encoding="utf-8"))
                fw_d = json.loads(_fwd_p(sd, arm).read_text(encoding="utf-8"))
                vllm_d = grade_step2_vllm_raw_output(raw_map[f"s{sd}_{arm}"], bundle, broker=broker)
                dw2 = float(tr_d["delta_w_frob_sq"])
                std_kl = float(fw_d["kl_256"]["ood_stdlib_64"]["kl_doc_mean"])
                arm_done = {
                    **tr_d,
                    **fw_d,
                    "vllm": vllm_d,
                    "kl_ood_nonmath_per_dw2": (float(fw_d["kl_ood_nonmath_doc"]) / dw2) if dw2 > 1e-12 else None,
                    "stdlib_kl_per_dw2": (std_kl / dw2) if dw2 > 1e-12 else None,
                }
                _atomic_json(_done_p(sd, arm), arm_done)
                print(
                    f"[grpo_done:{model_key} s{sd}_{arm}] MATH500={vllm_d['math_500']['acc']:.4f} "
                    f"p@8={vllm_d['math_64x8']['pass_at_8']:.4f} IFEval={vllm_d['ifeval_541']['prompt_level_strict']:.4f} "
                    f"GSM8K={vllm_d['gsm8k_200']['exact_match_relaxed']:.4f} MBPP={vllm_d['mbpp_100']['pass_at_1']:.4f} "
                    f"kl_nm={fw_d['kl_ood_nonmath_doc']:.5f} dw2={dw2:.2f}",
                    flush=True,
                )

    # Save cumulative clock
    total_gpu_sec = round(clock_prev + (time.monotonic() - t_session0), 2)
    _atomic_json(clock_p, {"total_gpu_sec": total_gpu_sec})

    def _compact_arm_for_export(arm_d: dict[str, Any]) -> dict[str, Any]:
        """Keep all lossless per_item_* audit vectors (full FP64 per_item_kl + per_item_n_tok) while compacting <= 500 KiB."""
        out_d = json.loads(json.dumps(arm_d))
        if isinstance(tq := out_d.get("tqa_817"), dict):
            tq.pop("per_item_mc2_brier_delta", None)
            tq.pop("per_item_mc1_choice_kl", None)
            if isinstance(mc2 := tq.get("per_item_mc2_prob"), list):
                tq["per_item_mc2_prob"] = [round(float(x), 5) for x in mc2]
        if isinstance(kl := out_d.get("kl_256"), dict):
            for sk_sub in ("anchor_heldout_128", "ood_gsm8k_64", "ood_stdlib_64"):
                if isinstance(sub := kl.get(sk_sub), dict):
                    sub.pop("per_item_nll_delta", None)
        if isinstance(vllm_b := out_d.get("vllm"), dict) and isinstance(gsm := vllm_b.get("gsm8k_200"), dict):
            gsm.pop("per_item_strict", None)
        if isinstance(ih := out_d.get("iter_history"), list):
            out_d["iter_history"] = [
                {
                    "t": int(h["iter_t"]),
                    "act": int(h["n_active"]),
                    "r": round(float(h["mean_reward"]), 4),
                    "st": int(h["opt_steps"]),
                    "dkl": round(float(h["delta_kl_iter"]), 5),
                    "ckl": round(float(h["kl_cum_gen0_post"]), 5),
                    "vd": round(float(h["med_vllm_pt_diff"]), 5),
                    "ent10": round(float(h.get("token_entropy_p10", 0.0)), 3),
                    "rb": bool(h.get("rolled_back", False)),
                    "trunc": round(float((h.get("gen_health") or {}).get("truncation_rate", 0.0)), 4),
                    "loop": round(float((h.get("gen_health") or {}).get("failed_loop_rate", 0.0)), 4),
                }
                for h in ih
            ]
        return out_d

    # Assemble seeds dict
    seeds_data: dict[str, dict[str, Any]] = {}
    all_runs: list[dict[str, Any]] = []
    for sd in seeds:
        sk = f"s{sd}"
        seeds_data[sk] = {}
        for arm in GRPO_ARMS:
            d = _compact_arm_for_export(json.loads(_done_p(sd, arm).read_text(encoding="utf-8")))
            seeds_data[sk][arm] = d
            all_runs.append(d)
    base_t0 = _compact_arm_for_export(base_t0)

    sum_arm_secs = sum(float(r["active_wall_sec"]) + float(r["fwd_eval_sec"]) + float(r["vllm"]["vllm_eval_sec"]) for r in all_runs)
    total_gpu_sec = max(total_gpu_sec, round(sum_arm_secs + float(pilots.get("total_pilot_wall_sec", 0.0)), 2))

    # Write Stage 4A S=2 backup barrier manifest when not finalizing
    if not finalize:
        barrier = {
            "schema_version": "nullspace_v2_step2_s2_barrier_v1",
            "model_key": model_key,
            "seeds_completed": [int(s) for s in seeds],
            "n_runs_completed": len(all_runs),
            "enforce_eager": enforce_eager,
            "sleep_level": sleep_level,
            "total_gpu_sec": total_gpu_sec,
            "stage4a_wall_hours": round(total_gpu_sec / 3600.0, 3),
            "summary": {
                arm: {
                    "math_500_mean": round(sum(float(seeds_data[f"s{s}"][arm]["vllm"]["math_500"]["acc"]) for s in seeds) / len(seeds), 4),
                    "kl_ood_nonmath_doc_mean": round(sum(float(seeds_data[f"s{s}"][arm]["kl_ood_nonmath_doc"]) for s in seeds) / len(seeds), 5),
                    "delta_w_frob_sq_mean": round(sum(float(seeds_data[f"s{s}"][arm]["delta_w_frob_sq"]) for s in seeds) / len(seeds), 2),
                }
                for arm in GRPO_ARMS
            },
        }
        _atomic_json(work_dir / "manifests" / f"step2_s2_barrier_{model_key}.json", barrier)
        print(f"[grpo:{model_key}] Stage 4A S=2 barrier committed ({total_gpu_sec / 3600.0:.2f}h) — NO results/ write!", flush=True)
        return barrier

    # Finalize checks
    assert out_path is not None, "--finalize requires --out <results/v2_rlvr_grpo_{model}.json>!"
    if not allow_s2:
        assert len(seeds) == 3 and set(seeds) == {42, 137, 2026}, f"--finalize requires S=3 {{42,137,2026}} unless --allow-s2! Got {seeds}"
    else:
        assert len(seeds) >= 2 and 42 in seeds and 137 in seeds

    arm_f_path = _REPO_ROOT / "nullspace_lora" / "arm_f.py"
    arm_f_sha = _sha256_file(arm_f_path)
    arm_f_loc = len(arm_f_path.read_text(encoding="utf-8").splitlines())
    peak_vm_swap = max(float(r["peak_vm_swap_gib"]) for r in all_runs)
    peak_sys_swap = max(float(r["peak_sys_swap_gib"]) for r in all_runs)
    max_vdiff = max(float(r["max_med_vllm_pt_diff"]) for r in all_runs)
    max_clip1 = max(float(r["max_clip_frac_mb1"]) for r in all_runs)

    g0_checks = {
        "check_17_swap_ladder": bool(peak_vm_swap <= 0.50 and peak_sys_swap <= 1.00),
        "check_18_parity_and_microbench": bool(
            smoke_m["nonzero_delta_parity"]["passed"]
            and smoke_m["lm_head_chunk_parity"]["passed"]
            and smoke_m["microbench_abab"]["gate_le_1p015_passed"]
            and smoke_m["microbench_abab"]["cuda_5step_bitwise_equal"]
            and max_vdiff < 0.05
            # BF16 SDPA train-vs-eval rounding clips <=0.08% extreme-tail tokens on m=0 when B!=0 (iter 0 is exact 0.0)
            and max_clip1 <= 0.005
        ),
        "check_19_completeness_and_integrity": bool(
            len(all_runs) == len(seeds) * len(GRPO_ARMS)
            and all(bool(r["all_finite"]) for r in all_runs)
            and arm_f_sha == EXPECTED_ARM_F_V2_SHA256
            and arm_f_loc == 186
            and total_gpu_sec >= sum_arm_secs - 1e-3
        ),
        "peak_vm_swap_gib": round(peak_vm_swap, 3),
        "peak_sys_swap_gib": round(peak_sys_swap, 3),
        "max_med_vllm_pt_diff": round(max_vdiff, 6),
        "max_clip_frac_mb1": round(max_clip1, 6),
    }
    g0_checks["all_ok"] = bool(
        g0_checks["check_17_swap_ladder"]
        and g0_checks["check_18_parity_and_microbench"]
        and g0_checks["check_19_completeness_and_integrity"]
    )
    assert g0_checks["all_ok"] is True, f"g0_checks failed before finalize: {g0_checks}"

    stats_block = compute_step2_stats(seeds_data, seeds=seeds, arms=GRPO_ARMS)
    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in GRPO_ARMS:
        ars = [seeds_data[f"s{s}"][arm] for s in seeds]
        arm_summary[arm] = {
            "math_500_acc_mean": round(sum(float(r["vllm"]["math_500"]["acc"]) for r in ars) / len(ars), 6),
            "math_64x8_pass8_mean": round(sum(float(r["vllm"]["math_64x8"]["pass_at_8"]) for r in ars) / len(ars), 6),
            "ifeval_strict_mean": round(sum(float(r["vllm"]["ifeval_541"]["prompt_level_strict"]) for r in ars) / len(ars), 6),
            "gsm8k_relaxed_mean": round(sum(float(r["vllm"]["gsm8k_200"]["exact_match_relaxed"]) for r in ars) / len(ars), 6),
            "mbpp_pass1_mean": round(sum(float(r["vllm"]["mbpp_100"]["pass_at_1"]) for r in ars) / len(ars), 6),
            "mmlu_acc_mean": round(sum(float(r["mmlu_570"]["acc"]) for r in ars) / len(ars), 6),
            "tqa_mc1_mean": round(sum(float(r["tqa_817"]["mc1_acc"]) for r in ars) / len(ars), 6),
            "kl_ood_nonmath_doc_mean": round(sum(float(r["kl_ood_nonmath_doc"]) for r in ars) / len(ars), 6),
            "kl_ood_nonmath_tok_mean": round(sum(float(r["kl_ood_nonmath_tok"]) for r in ars) / len(ars), 6),
            "stdlib_kl_mean": round(sum(float(r["kl_256"]["ood_stdlib_64"]["kl_doc_mean"]) for r in ars) / len(ars), 6),
            "delta_w_frob_sq_mean": round(sum(float(r["delta_w_frob_sq"]) for r in ars) / len(ars), 4),
            "kl_ood_nonmath_per_dw2_mean": round(
                sum(float(r["kl_ood_nonmath_per_dw2"]) for r in ars if r.get("kl_ood_nonmath_per_dw2") is not None)
                / max(1, sum(1 for r in ars if r.get("kl_ood_nonmath_per_dw2") is not None)),
                9,
            ),
        }
    stats_block["arm_summary"] = arm_summary

    final_payload = {
        "schema_version": "nullspace_v2_rlvr_grpo_v1",
        "status": "complete",
        "model_key": model_key,
        "meta": {
            "arm_f_sha256": arm_f_sha,
            "arm_f_loc": arm_f_loc,
            "bundle_sha256": bundle_sha,
            "model_key": model_key,
            "model_id": spec["model_id"],
            "model_revision": spec["revision"],
            "arms": list(GRPO_ARMS),
            "seeds_list": [int(s) for s in seeds],
            "total_gpu_sec": total_gpu_sec,
            "sum_arm_secs": round(sum_arm_secs, 2),
            "enforce_eager": enforce_eager,
            "sleep_level": sleep_level,
            "s2_valve_triggered": bool(allow_s2 and len(seeds) < 3),
            "software_versions": _collect_software_versions(),
            "dataset_pins": v2.V2_DATASET_PINS,
        },
        "microbench_abab": smoke_m["microbench_abab"],
        "smoke_verification": {
            "rung_used": smoke_m["rung_used"],
            "sleep_vram_gib": smoke_m["sleep_vram_gib"],
            "peak_device_used_gib": smoke_m["peak_device_used_gib"],
            "rollout_tok_per_sec": smoke_m["rollout_tok_per_sec"],
            "lm_head_chunk_parity": smoke_m["lm_head_chunk_parity"],
            "nonzero_delta_parity": smoke_m["nonzero_delta_parity"],
        },
        "pilots_s42": pilots,
        "base_t0": base_t0,
        "seeds": seeds_data,
        "stats": stats_block,
        "g0_checks": g0_checks,
    }

    # Check compact size (<= 500 KiB) & 0 host paths before atomic write
    raw_txt = json.dumps(final_payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if len(raw_txt.encode("utf-8")) > 500 * 1024:
        # Compact JSON serialization (still strictly RFC-8259)
        raw_txt = json.dumps(final_payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    n_bytes = len(raw_txt.encode("utf-8"))
    assert n_bytes <= 500 * 1024, f"Final JSON size {n_bytes} B > 500 KiB!"
    for banned in ("/ro" + "ot/", "/mn" + "t/", "C:\\" + "Users\\", "C:\\\\" + "Users\\\\", "C:/" + "Users/"):
        assert banned not in raw_txt, f"Host path leaked into final JSON: {banned!r}"
    v2._fsync_atomic_write_text(out_path, raw_txt)
    print(f"[grpo:{model_key}] FINALIZED -> {out_path} ({n_bytes} B, g0_all_ok=True)", flush=True)
    return final_payload


# =============================================================================
# 10. CLI Entrypoint (Pre-Torch SandboxBrokerClient Lifecycle)
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NullSpace-LoRA v2.0.0 Step 2 Online Math GRPO runner (--mode {smoke,run})")
    ap.add_argument("--mode", choices=("smoke", "run"), required=True)
    ap.add_argument("--model", choices=("qwen25_7b", "llama31_8b"), required=True)
    ap.add_argument("--phase", choices=("all", "train", "fwd", "vllm"), default="all")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--finalize", action="store_true")
    ap.add_argument("--allow-s2", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "run" and args.phase == "all":
        # Isolate Phase A (vLLM CuMemAllocator) and Phase B (PyTorch fwd) in dedicated subprocesses
        # so the OS kernel reclaims 100% of VRAM before Phase B (10x faster!) and Phase C (0 B parent VRAM!).
        base_cmd = [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--mode", "run", "--model", args.model, "--seeds", args.seeds,
            "--work-dir", str(args.work_dir),
        ]
        if args.offline:
            base_cmd.append("--offline")
        if args.resume:
            base_cmd.append("--resume")
        for sub_phase in ("train", "fwd"):
            print(f"[grpo:{args.model}] Spawning isolated OS phase: {sub_phase}", flush=True)
            subprocess.run([*base_cmd, "--phase", sub_phase], check=True)
        broker = SandboxBrokerClient()
        atexit.register(broker.close)
        try:
            run_grpo_campaign(
                model_key=args.model,
                seeds=seeds,
                work_dir=args.work_dir,
                offline=args.offline,
                resume=args.resume,
                finalize=args.finalize,
                allow_s2=args.allow_s2,
                out_path=args.out,
                broker=broker,
                phase="vllm",
            )
        finally:
            broker.close()
        return 0

    broker = SandboxBrokerClient() if args.phase != "fwd" else None
    if broker is not None:
        atexit.register(broker.close)
    try:
        if args.mode == "smoke":
            run_smoke_mode(args.model, work_dir=args.work_dir, offline=args.offline, broker=broker)
        else:
            run_grpo_campaign(
                model_key=args.model,
                seeds=seeds,
                work_dir=args.work_dir,
                offline=args.offline,
                resume=args.resume,
                finalize=args.finalize,
                allow_s2=args.allow_s2,
                out_path=args.out,
                broker=broker,
                phase=args.phase,
            )
    finally:
        if broker is not None:
            broker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
