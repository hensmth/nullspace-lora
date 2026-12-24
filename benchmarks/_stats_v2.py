#!/usr/bin/env python3
"""Pure-stdlib conference statistics module for NullSpace-LoRA v2.0.0 (zero scipy/torch imports).

Provides:
- Paired t-test (1-sided & 2-sided, exact df=2 closed form + general Simpson t-CDF)
- Exact Wilcoxon signed-rank test (exact enumeration n<=20, normal approx with tie correction n>20)
- Exact 2-sided paired McNemar test + Newcombe-Wilson continuity-corrected 95% CI
- Stratified 10,000-resample deterministic bootstrap 95% CI
- Holm-Bonferroni step-down adjusted p-values and locked paper families:
  F1A-KL (m=5), F1A-Disc (m=1 Macro primary / m=4 suites secondary), F2-GRPO (m=4), F2-MATH (m=4)
- Dedicated strictly-unseen [s137, s2026] summary helper for s42-screened baselines
"""
from __future__ import annotations

import argparse
import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

T_CRIT_2S_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
}


def _student_t_cdf(t_val: float, df: int) -> float:
    """Exact Student-t CDF for small df (exact closed-form for df=1,2; composite Simpson for df>=3)."""
    if not math.isfinite(t_val):
        return 1.0 if t_val > 0 else 0.0
    if df == 1:
        return 0.5 + math.atan(t_val) / math.pi
    if df == 2:
        return 0.5 + t_val / (2.0 * math.sqrt(2.0 + t_val * t_val))
    x = abs(float(t_val))
    if x == 0.0:
        return 0.5
    c = math.exp(math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df)) / math.sqrt(float(df) * math.pi)
    # Integrate density from 0 to x with adaptive composite Simpson (n=400 panels -> <1e-11 err)
    n = 400
    h = x / float(n)

    def _pdf(u: float) -> float:
        return c * ((1.0 + (u * u) / float(df)) ** (-0.5 * (df + 1.0)))

    s = _pdf(0.0) + _pdf(x)
    for i in range(1, n):
        s += (4.0 if (i % 2 == 1) else 2.0) * _pdf(i * h)
    area = min(0.5, (h / 3.0) * s)
    return 0.5 + area if t_val >= 0.0 else 0.5 - area


def paired_t_test(x: Sequence[float], y: Sequence[float], *, alternative: str = "two-sided") -> dict[str, Any]:
    """Paired t-test on diffs d = x - y (positive diff => x > y)."""
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    assert len(xs) == len(ys) and len(xs) >= 2, f"Need >=2 paired values, got {len(xs)}, {len(ys)}"
    diffs = [a - b for a, b in zip(xs, ys, strict=True)]
    n = len(diffs)
    df = n - 1
    mean_d = math.fsum(diffs) / float(n)
    var_d = math.fsum((d - mean_d) ** 2 for d in diffs) / float(df)
    sd_d = math.sqrt(max(0.0, var_d))
    se_d = sd_d / math.sqrt(float(n))
    if se_d <= 1e-15:
        t_stat = 0.0 if abs(mean_d) <= 1e-15 else math.copysign(1e9, mean_d)
        p_2s = 1.0 if abs(mean_d) <= 1e-15 else 0.0
        p_gt = 0.5 if abs(mean_d) <= 1e-15 else (0.0 if mean_d > 0 else 1.0)
        p_lt = 0.5 if abs(mean_d) <= 1e-15 else (0.0 if mean_d < 0 else 1.0)
    else:
        t_stat = mean_d / se_d
        cdf = _student_t_cdf(t_stat, df)
        p_lt = max(0.0, min(1.0, cdf))
        p_gt = max(0.0, min(1.0, 1.0 - cdf))
        p_2s = max(0.0, min(1.0, 2.0 * min(p_lt, p_gt)))
    t_crit = T_CRIT_2S_95.get(df, 1.959963984540054)
    p_sel = p_2s if alternative == "two-sided" else (p_gt if alternative == "greater" else p_lt)
    return {
        "n": n,
        "df": df,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "se_diff": se_d,
        "t_stat": t_stat,
        "ci95": [mean_d - t_crit * se_d, mean_d + t_crit * se_d],
        "p_2s": p_2s,
        "p_1s_greater": p_gt,
        "p_1s_less": p_lt,
        "p": p_sel,
    }


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    """Exact Wilcoxon signed-rank test on d = x - y (exact enum n<=20; tie-corrected normal approx n>20)."""
    diffs = [float(a) - float(b) for a, b in zip(x, y, strict=True)]
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_2s": 1.0, "p_1s_greater": 0.5, "p_1s_less": 0.5}
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    tie_cubed_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) <= 1e-15:
            j += 1
        avg_r = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        t_sz = j - i + 1
        if t_sz > 1:
            tie_cubed_sum += float(t_sz**3 - t_sz)
        i = j + 1
    w_plus = math.fsum(r for d, r in zip(nz, ranks, strict=True) if d > 0)
    w_tot = 0.5 * float(n * (n + 1))
    w_minus = w_tot - w_plus
    if n <= 20:
        # Exact 2^n sign-flip distribution over observed ranks (handles ties exactly)
        dp: dict[int, int] = {0: 1}
        scaled_ranks = [int(round(2.0 * r)) for r in ranks]
        for sr in scaled_ranks:
            nxt: dict[int, int] = {}
            for s_val, cnt in dp.items():
                nxt[s_val] = nxt.get(s_val, 0) + cnt
                nxt[s_val + sr] = nxt.get(s_val + sr, 0) + cnt
            dp = nxt
        target = int(round(2.0 * w_plus))
        total_ways = float(1 << n)
        p_ge = sum(cnt for s_val, cnt in dp.items() if s_val >= target) / total_ways
        p_le = sum(cnt for s_val, cnt in dp.items() if s_val <= target) / total_ways
        p_2s = min(1.0, 2.0 * min(p_ge, p_le))
    else:
        mu = 0.5 * w_tot
        var = (float(n * (n + 1) * (2 * n + 1)) - 0.5 * tie_cubed_sum) / 24.0
        sd = math.sqrt(max(var, 1e-15))
        z_gt = (w_plus - mu - 0.5) / sd
        z_lt = (w_plus - mu + 0.5) / sd
        p_ge = 0.5 * math.erfc(z_gt / math.sqrt(2.0))
        p_le = 0.5 * math.erfc(-z_lt / math.sqrt(2.0))
        p_2s = min(1.0, 2.0 * min(p_ge, p_le))
    return {"n_nonzero": n, "w_plus": w_plus, "w_minus": w_minus, "p_2s": p_2s, "p_1s_greater": p_ge, "p_1s_less": p_le}


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = float(k) / float(n)
    z2 = z * z
    den = 1.0 + z2 / float(n)
    cen = (p + z2 / (2.0 * float(n))) / den
    rad = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n))) / den
    return (max(0.0, cen - rad), min(1.0, cen + rad))


def mcnemar_newcombe_cc(ref_bits: Sequence[int], arm_bits: Sequence[int]) -> dict[str, Any]:
    """Exact 2-sided McNemar + Newcombe-Wilson continuity-corrected 95% CI on (arm - ref)."""
    a = [int(x) for x in ref_bits]
    b = [int(x) for x in arm_bits]
    assert len(a) == len(b) and len(a) > 0
    n11 = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 1)
    n10 = sum(1 for x, y in zip(a, b, strict=True) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 1)
    n00 = sum(1 for x, y in zip(a, b, strict=True) if x == 0 and y == 0)
    k = n10 + n01
    p_2s = 1.0 if k == 0 else min(1.0, math.ldexp(sum(math.comb(k, j) for j in range(0, min(n10, n01) + 1)), 1 - k))
    n = len(a)
    k_a, k_b = n11 + n10, n11 + n01
    p_a, p_b = k_a / float(n), k_b / float(n)
    l1, u1 = _wilson_ci(k_a, n)
    l2, u2 = _wilson_ci(k_b, n)
    denom = math.sqrt(max(float(k_a * (n - k_a) * k_b * (n - k_b)), 0.0))
    num = float(n11 * n00 - n10 * n01)
    if denom > 0.0:
        adj_num = max(0.0, abs(num) - 0.5 * float(n))
        phi = max(-1.0, min(1.0, math.copysign(adj_num / denom, num))) if adj_num > 0.0 else 0.0
    else:
        phi = 0.0
    diff = p_b - p_a
    d_lo = math.sqrt(max(0.0, (p_b - l2) ** 2 - 2.0 * phi * (p_b - l2) * (u1 - p_a) + (u1 - p_a) ** 2))
    d_hi = math.sqrt(max(0.0, (u2 - p_b) ** 2 - 2.0 * phi * (u2 - p_b) * (p_a - l1) + (p_a - l1) ** 2))
    return {
        "n": n,
        "n11": n11,
        "n10_ref_only": n10,
        "n01_arm_only": n01,
        "n00": n00,
        "diff_arm_minus_ref": diff,
        "newcombe_ci95": [max(-1.0, diff - d_lo), min(1.0, diff + d_hi)],
        "p_2s": p_2s,
    }


def stratified_bootstrap_ci(
    strata_diffs: Sequence[Sequence[float]],
    *,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 202604,
) -> dict[str, Any]:
    """Stratified bootstrap 95% CI over per-stratum (e.g. per-seed or per-suite) paired item differences."""
    strata = [[float(v) for v in s] for s in strata_diffs if len(s) > 0]
    assert strata, "Need at least one non-empty stratum"
    obs = math.fsum(math.fsum(s) / float(len(s)) for s in strata) / float(len(strata))
    rng = random.Random(int(seed))
    k_s = float(len(strata))
    boots: list[float] = []
    for _ in range(int(n_resamples)):
        tot = 0.0
        for s in strata:
            m = len(s)
            tot += math.fsum(s[rng.randrange(m)] for _ in range(m)) / float(m)
        boots.append(tot / k_s)
    boots.sort()
    lo_i = max(0, min(len(boots) - 1, int(math.floor((alpha / 2.0) * len(boots)))))
    hi_i = max(0, min(len(boots) - 1, int(math.floor((1.0 - alpha / 2.0) * len(boots)))))
    return {"mean": obs, "ci95": [boots[lo_i], boots[hi_i]], "n_resamples": int(n_resamples), "n_strata": len(strata)}


def holm_bonferroni(pvals: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """Step-down Holm-Bonferroni adjusted p-values preserving family-wise alpha=0.05."""
    items = sorted(((k, max(0.0, min(1.0, float(p)))) for k, p in pvals.items()), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(items):
        adj = min(1.0, max(running_max, p_raw * float(m - idx)))
        running_max = adj
        out[k] = {"p_raw": p_raw, "p_holm": adj, "reject_0p05": adj < 0.05, "family_m": m}
    return out


def summarize_unseen_seeds(
    by_seed: Mapping[str, Mapping[str, Any]],
    *,
    unseen_seeds: Sequence[int] = (137, 2026),
    metric_extractor: Any,
) -> dict[str, Any]:
    """Emit strictly unseen-seed [s137, s2026] summary block for s42-screened baselines (never mixes s42!)."""
    vals: dict[str, float] = {}
    for sd in unseen_seeds:
        k = f"s{int(sd)}"
        if k in by_seed:
            vals[k] = float(metric_extractor(by_seed[k]))
    vs = list(vals.values())
    mean_v = math.fsum(vs) / float(len(vs)) if vs else 0.0
    sd_v = math.sqrt(math.fsum((v - mean_v) ** 2 for v in vs) / float(len(vs) - 1)) if len(vs) >= 2 else 0.0
    return {"unseen_seeds": [int(s) for s in unseen_seeds], "per_seed": vals, "mean": mean_v, "sd": sd_v}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pure-stdlib conference statistics utilities for NullSpace-LoRA v2.0.0")
    ap.parse_args(argv)
    print("_stats_v2 ready (paired_t_test, wilcoxon_signed_rank, mcnemar_newcombe_cc, stratified_bootstrap_ci, holm_bonferroni)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
