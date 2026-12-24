"""CPU unit tests for Stage 4 Online Math GRPO helpers, math equivalence, loop guards, and pilot selectors."""

from __future__ import annotations

import math

import pytest
from benchmarks import _common_v2 as v2
from benchmarks import v2_rlvr_grpo as grpo


def test_grpo_iter_lr_warmup_and_cosine() -> None:
    base = 1e-4
    # t=0 linear warmup over M_0=4 minibatches
    lrs_t0 = [grpo.grpo_iter_lr(0, m, 4, base, total_iters=16) for m in range(4)]
    assert lrs_t0[0] == pytest.approx(base * 0.4375)
    assert lrs_t0[-1] == pytest.approx(base * 1.0)
    assert lrs_t0 == sorted(lrs_t0)
    # t=1 starts at base_lr, t=15 decays to 0.5 * base_lr
    assert grpo.grpo_iter_lr(1, 0, 4, base, total_iters=16) == pytest.approx(base)
    assert grpo.grpo_iter_lr(15, 0, 4, base, total_iters=16) == pytest.approx(0.5 * base)


def test_compute_minibatch_partitions_and_stride16_seeds() -> None:
    assert grpo.compute_minibatch_partitions(0) == []
    assert grpo.compute_minibatch_partitions(3) == []
    p4 = grpo.compute_minibatch_partitions(4)
    assert len(p4) == 2 and sum(ed - st for st, ed in p4) == 4
    p24 = grpo.compute_minibatch_partitions(24)
    assert 4 <= len(p24) <= 8 and sum(ed - st for st, ed in p24) == 24
    s0 = grpo.rollout_seed_for_prompt(42, 0, 0)
    s1 = grpo.rollout_seed_for_prompt(42, 0, 1)
    assert s1 - s0 == 16


def test_pass_at_k_umvue_exact() -> None:
    assert grpo.pass_at_k_umvue(8, 0, 8) == 0.0
    assert grpo.pass_at_k_umvue(8, 1, 8) == 1.0
    assert grpo.pass_at_k_umvue(8, 2, 1) == pytest.approx(0.25)
    assert grpo.pass_at_k_umvue(8, 4, 4) == pytest.approx(1.0 - math.comb(4, 4) / math.comb(8, 4))


def test_stationary_breaker_and_pilot_selectors() -> None:
    br = grpo.compute_stationary_breaker_thresholds([0.04, 0.05, 0.06], kl_cum_t3_post=0.18)
    assert 0.10 <= br["tau_step"] <= 0.35
    assert 0.50 <= br["tau_cum_hard"] <= 1.50
    lorid_pilot = {"delta_w_sq_4": 20.0, "r_pilot": 0.55, "kl_cum4": 0.16}
    cands = [
        {"lr": 1e-5, "kl_cum4": 0.05, "max_delta_kl": 0.03, "mean_n_act": 12.0, "delta_w_sq_4": 5.0, "delta_b_frob_4": 0.5, "all_finite": True, "delta_r_train": 0.02, "r_pilot": 0.52},
        {"lr": 3e-5, "kl_cum4": 0.10, "max_delta_kl": 0.06, "mean_n_act": 14.0, "delta_w_sq_4": 12.0, "delta_b_frob_4": 0.9, "all_finite": True, "delta_r_train": 0.06, "r_pilot": 0.56},
    ]
    sel2 = grpo.select_pilot2_lr(cands, lorid_pilot, tau_step=0.15, tau_cum_hard=0.90)
    assert sel2["selected_lr"] == pytest.approx(3e-5)

    p3_cands = [
        {"beta": 0.01, "kl_cum4": 0.15, "max_delta_kl": 0.05, "mean_n_act": 12.0, "all_finite": True, "r_pilot": 0.55},
        {"beta": 0.04, "kl_cum4": 0.08, "max_delta_kl": 0.03, "mean_n_act": 12.0, "all_finite": True, "r_pilot": 0.54},
        {"beta": 0.15, "kl_cum4": 0.03, "max_delta_kl": 0.01, "mean_n_act": 12.0, "all_finite": True, "r_pilot": 0.48},
    ]
    sel3 = grpo.select_pilot3_beta(p3_cands, lorid_pilot, tau_step=0.15, tau_cum_hard=0.90)
    assert sel3["selected_beta"] == pytest.approx(0.04)


def test_math_grader_mixed_braces_intervals_and_complex_i() -> None:
    # Mixed-brace LaTeX fractions
    assert v2.check_math_equivalent_bounded(r"\frac{16}{3}", r"\tfrac{16}3") is True
    assert v2.check_math_equivalent_bounded(r"\frac{270}{7}", r"\frac{270}7") is True
    assert v2.check_math_equivalent_bounded(r"\frac{9}{19}", r"\frac9{19}") is True
    # Interval vs tuple strict type distinction
    assert v2.check_math_equivalent_bounded("(3, 4)", "[3, 4]") is False
    assert v2.check_math_equivalent_bounded("(3, 4)", "(3, 4)") is True
    # Unordered unbracketed comma list vs thousands comma
    assert v2.check_math_equivalent_bounded("1, -2", "-2, 1") is True
    assert v2.check_math_equivalent_bounded("24000", "24{,}000") is True
    # Complex i preserved
    assert v2.check_math_equivalent_bounded("3 + 2i", "2i + 3") is True


def test_loop_guard_zero_false_positive_on_valid_latex_math() -> None:
    valid_math = (
        "Step 1: Compute $S_1 = \\frac{1}{2}$.\n"
        "Step 2: Compute $S_2 = \\frac{2}{3}$.\n"
        "Step 3: Compute $S_3 = \\frac{3}{4}$.\n"
        "Step 4: Compute $S_4 = \\frac{4}{5}$.\n"
        "Step 5: Compute $S_5 = \\frac{5}{6}$.\n"
        "Step 6: Compute $S_6 = \\frac{6}{7}$.\n"
        "Therefore the final answer is \\boxed{\\frac{6}{7}}."
    )
    assert v2.is_loop_collapse(list(range(90)), valid_math) is False
    repeated_phrase = "Therefore we see that x equals zero. " * 10
    assert v2.is_loop_collapse([10, 20, 30, 40] * 30, repeated_phrase) is True


def test_level_stratified_batches_exact_quota() -> None:
    synth = [{"id": f"m_{lv}_{i}", "level": f"Level {lv}", "problem": f"p{i}", "answer": "1"} for lv in (2, 3, 4, 5) for i in range(128)]
    batches = grpo.build_level_stratified_batches(synth, seed=42)
    assert len(batches) == 16
    seen: set[str] = set()
    for b in batches:
        assert len(b) == 32
        counts = {lv: sum(1 for r in b if r["level"] == f"Level {lv}") for lv in (2, 3, 4, 5)}
        assert counts == {2: 8, 3: 8, 4: 8, 5: 8}
        seen.update(r["id"] for r in b)
    assert len(seen) == 512
