"""Strictly read-only Tier-1 / Tier-2 verifier for committed NullSpace-LoRA `results/` artifacts & 95e5d26 byte-bijection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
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
EXPECTED_ARM_F_V1_SHA256 = "0d48ca8dbb751c2a257eaa3e11ba5319b890b9642a1136f0a6cb327937d8c674"
EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
EXPECTED_ARM_F_SHA256 = EXPECTED_ARM_F_V2_SHA256
EXPECTED_DATA_SUMS_SHA256 = "3618d5ab066b6385bb8c39914f0c90bf56ce0f2d76fc51641ccf0e4feee65725"
V2_CANONICAL_FILES = (
    "v2_step0_shootout_qwen25_7b.json",
    "v2_sft_qwen25_7b.json",
    "v2_sft_llama31_8b.json",
    "v2_continual_qwen25_7b.json",
    "v2_continual_llama31_8b.json",
    "v2_rlvr_grpo_qwen25_7b.json",
    "v2_rlvr_grpo_llama31_8b.json",
    "v2_ablations_3a_3e_qwen25_7b.json",
    "v2_cold_calib_bench.json",
)
EXPECTED_V2_SCHEMA_BY_FILE: dict[str, str] = {
    "v2_step0_shootout_qwen25_7b.json": "nullspace_v2_step0_shootout_v1",
    "v2_sft_qwen25_7b.json": "nullspace_v2_sft_v1",
    "v2_sft_llama31_8b.json": "nullspace_v2_sft_v1",
    "v2_continual_qwen25_7b.json": "nullspace_v2_continual_v1",
    "v2_continual_llama31_8b.json": "nullspace_v2_continual_v1",
    "v2_rlvr_grpo_qwen25_7b.json": "nullspace_v2_rlvr_grpo_v1",
    "v2_rlvr_grpo_llama31_8b.json": "nullspace_v2_rlvr_grpo_v1",
    "v2_ablations_3a_3e_qwen25_7b.json": "nullspace_v2_ablations_v1",
    "v2_cold_calib_bench.json": "nullspace_v2_cold_calib_bench_v1",
}
RUN_SLUGS = (
    "mlx_full_seed42",
    "mlx_no_arm_f_seed42",
    "cuda_full_seed137",
    "cuda_no_arm_f_seed137",
    "cuda_dft_sft_seed42",
)
CROSS_DIST_PROBES = (
    ("cross_dist_probe_v134.json", "mlx", 42, "mlx_full_seed42", "mlx_no_arm_f_seed42"),
    ("cross_dist_probe_cuda_seed137.json", "cuda", 137, "cuda_full_seed137", "cuda_no_arm_f_seed137"),
)
T_CRIT_1S_95_DF2 = 2.919985580355516
T_CRIT_2S_95_DF2 = 4.302652729911275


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


def _is_hex64(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _verify_code_shas(repo_root: Path) -> tuple[int, int]:
    sums_p = repo_root / "CODE_SHA256SUMS.txt"
    assert b"\r\n" not in sums_p.read_bytes(), "CRLF detected in CODE_SHA256SUMS.txt"
    checked = 0
    seen_rels: set[str] = set()
    for ln in sums_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        expected, rel = ln.split()
        assert rel not in seen_rels, f"Duplicate entry in CODE_SHA256SUMS.txt: {rel}"
        seen_rels.add(rel)
        raw = (repo_root / rel).read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in frozen file: {rel}"
        got = hashlib.sha256(raw).hexdigest()
        if got != expected:
            raise AssertionError(f"CODE_SHA256SUMS mismatch on {rel}: {got} != {expected}")
        checked += 1
    assert checked == 13, f"Expected 13 frozen files in CODE_SHA256SUMS.txt, got {checked}"

    arm_f_got = hashlib.sha256((repo_root / "nullspace_lora" / "arm_f.py").read_bytes()).hexdigest()
    assert arm_f_got == EXPECTED_ARM_F_V2_SHA256, f"arm_f.py v2 SHA mismatch: {arm_f_got}"
    sums_got = hashlib.sha256((repo_root / "nullspace_lora" / "SHA256SUMS.txt").read_bytes()).hexdigest()
    assert sums_got == EXPECTED_DATA_SUMS_SHA256, f"SHA256SUMS.txt raw 95e5d26 SHA mismatch: {sums_got}"

    orig_p = repo_root / "CODE_SHA256SUMS.95e5d26.txt"
    assert orig_p.is_file(), "Missing CODE_SHA256SUMS.95e5d26.txt provenance file"
    assert b"\r\n" not in orig_p.read_bytes(), "CRLF detected in CODE_SHA256SUMS.95e5d26.txt"
    v11_p = repo_root / "CODE_SHA256SUMS.v1.1.0.txt"
    assert v11_p.is_file(), "Missing archived CODE_SHA256SUMS.v1.1.0.txt provenance file"
    assert b"\r\n" not in v11_p.read_bytes(), "CRLF detected in CODE_SHA256SUMS.v1.1.0.txt"
    v11_checked = 0
    seen_v11: set[str] = set()
    for ln in v11_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp_v11, rel_v11 = ln.split()
        assert rel_v11 not in seen_v11, f"Duplicate entry in CODE_SHA256SUMS.v1.1.0.txt: {rel_v11}"
        seen_v11.add(rel_v11)
        if rel_v11 == "nullspace_lora/arm_f.py":
            assert exp_v11 == EXPECTED_ARM_F_V1_SHA256, f"v1.1.0 archive arm_f SHA mismatch: {exp_v11}"
        else:
            got_v11 = hashlib.sha256((repo_root / rel_v11).read_bytes()).hexdigest()
            assert got_v11 == exp_v11, f"v1.1.0 archive mismatch on {rel_v11}: {got_v11} != {exp_v11}"
        v11_checked += 1
    assert v11_checked == 13 and seen_v11 == seen_rels, (
        f"Expected exact 13-file parity in CODE_SHA256SUMS.v1.1.0.txt, got {v11_checked}"
    )
    bijection_checked = 0
    seen_orig: set[str] = set()
    for ln in orig_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        orig_sha, old_rel = ln.split()
        assert old_rel not in seen_orig, f"Duplicate entry in CODE_SHA256SUMS.95e5d26.txt: {old_rel}"
        seen_orig.add(old_rel)
        if old_rel == "arena_core/arm_f.py":
            assert orig_sha == EXPECTED_ARM_F_V1_SHA256, f"95e5d26 arm_f SHA mismatch: {orig_sha}"
            continue
        if old_rel == "arena_core/__init__.py":
            continue
        new_rel = old_rel.replace("arena_core/", "nullspace_lora/", 1)
        inv_sha = hashlib.sha256(invert_rename((repo_root / new_rel).read_bytes())).hexdigest()
        assert inv_sha == orig_sha, f"95e5d26 byte-bijection mismatch on {new_rel}: {inv_sha} != {orig_sha}"
        bijection_checked += 1
    mapped_orig = {r.replace("arena_core/", "nullspace_lora/", 1) for r in seen_orig}
    assert bijection_checked == 11 and mapped_orig == seen_rels, (
        f"Expected 11 byte-reversible engine files & exact 13-file manifest set, checked {bijection_checked}"
    )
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


def _verify_cross_dist_probes(results_dir: Path) -> int:
    verified = 0
    math500_hashes_seen: list[list[str]] = []
    for filename, exp_backend, exp_seed, full_slug, noaf_slug in CROSS_DIST_PROBES:
        p_path = results_dir / filename
        assert p_path.is_file(), f"Missing required {p_path}"
        probe = _load_strict_json(p_path)
        meta = probe.get("meta")
        assert isinstance(meta, dict) and meta.get("git_sha") == EXPECTED_GIT_SHA
        assert meta.get("backend") == exp_backend and int(meta.get("seed", -1)) == exp_seed
        full_st = _load_strict_json(results_dir / full_slug / "gen_state.json")
        noaf_st = _load_strict_json(results_dir / noaf_slug / "gen_state.json")
        assert meta.get("full_m4_adapter_sha256") == full_st["training_adapter_sha256"]
        assert meta.get("no_arm_f_m4_adapter_sha256") == noaf_st["training_adapter_sha256"]
        assert isinstance(meta.get("python_version"), str) and meta["python_version"].startswith("3.")
        psets = meta.get("probe_sets") or {}
        m500_h = psets.get("hf_math500_64", {}).get("text_sha256_prefix16") or []
        assert len(m500_h) == 64
        math500_hashes_seen.append(m500_h)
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
            assert abs(float(block["within_run_sign_p_1s"]) - math.ldexp(1.0, -64)) <= 1e-30
        verified += 1
    assert len(math500_hashes_seen) == 2 and math500_hashes_seen[0] == math500_hashes_seen[1], "Cross-dist probes hf_math500_64 item hashes differ!"
    return verified


def _paired_t_df2_stdlib(vals: list[float]) -> dict[str, Any]:
    """Cancellation-free exact df=2 paired t-test: p_2s = 2 / (r * (r + |t|)), r = hypot(t, sqrt(2)), with exact sd==0 guard."""
    n = len(vals)
    assert n == 3
    mean_v = math.fsum(vals) / n
    sd_v = math.sqrt(math.fsum((x - mean_v) ** 2 for x in vals) / (n - 1))
    se = sd_v / math.sqrt(n)
    if se > 1e-15:
        t_stat = mean_v / se
        r = math.hypot(t_stat, math.sqrt(2.0))
        p_2s = 2.0 / (r * (r + abs(t_stat)))
        p_1s = (p_2s / 2.0) if t_stat > 0.0 else (1.0 - p_2s / 2.0)
        pass_95 = bool(t_stat > T_CRIT_1S_95_DF2)
    elif mean_v > 0.0:
        t_stat, p_2s, p_1s, pass_95 = 1e9, 0.0, 0.0, True
    elif mean_v < 0.0:
        t_stat, p_2s, p_1s, pass_95 = -1e9, 0.0, 1.0, False
    else:
        t_stat, p_2s, p_1s, pass_95 = 0.0, 1.0, 0.5, False
    return {
        "mean": mean_v,
        "sd": sd_v,
        "se": se,
        "t_stat": t_stat,
        "p_1s": p_1s,
        "p_2s": p_2s,
        "ci95_2s": [mean_v - T_CRIT_2S_95_DF2 * se, mean_v + T_CRIT_2S_95_DF2 * se],
        "lcb95_1s": mean_v - T_CRIT_1S_95_DF2 * se,
        "pass_1s_95": pass_95,
    }


def _assert_t_match(got: dict[str, Any], rec: dict[str, Any], label: str) -> None:
    for k in ("mean", "sd", "se", "t_stat", "p_1s", "p_2s", "lcb95_1s"):
        assert abs(float(got[k]) - float(rec[k])) <= 1e-7 * max(1.0, abs(float(rec[k]))), f"{label}.{k}: {got[k]} != {rec[k]}"
    for idx in (0, 1):
        assert abs(float(got["ci95_2s"][idx]) - float(rec["ci95_2s"][idx])) <= 1e-7 * max(1.0, abs(float(rec["ci95_2s"][idx])))
    assert bool(got["pass_1s_95"]) == bool(rec["pass_1s_95"]), f"{label}.pass_1s_95 mismatch"


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, run = len(ordered), {}, 0.0
    for idx, (k, p) in enumerate(ordered):
        run = max(run, min(1.0, (m - idx) * p))
        adj[k] = run
    return adj


def _wilcoxon_1s_stdlib(ref_vals: list[float], arm_vals: list[float]) -> float:
    diffs = [r - a for r, a in zip(ref_vals, arm_vals, strict=True) if abs(r - a) > 1e-15]
    n = len(diffs)
    if n == 0:
        return 1.0
    indexed = sorted(((abs(d), i, d) for i, d in enumerate(diffs)), key=lambda x: x[0])
    ranks, tie_corr, i = [0.0] * n, 0.0, 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][0] == indexed[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        if j - i > 1:
            t = j - i
            tie_corr += t * (t * t - 1)
        i = j
    w_pos = sum(ranks[k] for k in range(n) if indexed[k][2] > 0)
    mu, var = n * (n + 1) / 4.0, (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    return 1.0 if var <= 0.0 else 0.5 * math.erfc((w_pos - mu - 0.5) / math.sqrt(var) / math.sqrt(2.0))


def _mcnemar_2s_p(a_bits: list[int], b_bits: list[int]) -> tuple[int, int, float]:
    n10 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 0 and b == 1)
    k = n10 + n01
    p2 = 1.0 if k == 0 else min(1.0, math.ldexp(sum(math.comb(k, j) for j in range(0, min(n10, n01) + 1)), 1 - k))
    return n10, n01, p2


def _verify_sft_multiseed(results_dir: Path) -> dict[str, Any]:
    """Pure-stdlib (<0.3s) lossless verification of results/sft_multiseed_qwen25_7b.json."""
    p = results_dir / "sft_multiseed_qwen25_7b.json"
    assert p.is_file(), f"Missing required {p}"
    size_bytes = p.stat().st_size
    assert size_bytes < 1_048_576, f"sft_multiseed_qwen25_7b.json exceeds 1.00 MiB Option A cap: {size_bytes}"
    raw_bytes = p.read_bytes()
    assert b"\r\n" not in raw_bytes, "CRLF detected in sft_multiseed_qwen25_7b.json"
    data = _load_strict_json(p)

    meta = data["meta"]
    assert meta["model_id"] == "Qwen/Qwen2.5-7B-Instruct"
    assert meta["arm_f_sha256"] == EXPECTED_ARM_F_V1_SHA256 and int(meta["arm_f_loc"]) == 179
    assert int(meta["cross_split_collisions"]) == 0 and meta["seeds"] == [42, 137, 2026]
    assert int(meta["opt_steps"]) == 128 and int(meta["mid_eval_step"]) == 64
    for sha_k in ("data_bundle_sha256", "raw_output_sha256", "execution_script_sha256", "prefetch_script_sha256", "dataset_pins_sha256"):
        assert _is_hex64(meta.get(sha_k)), f"Invalid SFT meta.{sha_k}: {meta.get(sha_k)!r}"
    assert float(meta["sqlite_selftest"]["null_query_ex"]) == 0.0

    # Base eval integrity (including zero-elided self-KL/delta vectors)
    base_eval = data["base_eval"]
    for suite, exp_n in (("anchor_heldout", 128), ("ood_gsm8k_kl", 64), ("ood_stdlib_kl", 64)):
        b = base_eval[suite]
        assert int(b["n"]) == exp_n and float(b["kl_mean"]) == 0.0 and float(b["nll_delta_mean"]) == 0.0
        assert "per_item_kl" in (b.get("zero_vectors_elided") or [])
    assert len(base_eval["target_val_nll"]["per_item_nll"]) == 200
    assert abs(math.fsum(base_eval["target_val_nll"]["per_item_nll"]) / 200.0 - float(base_eval["target_val_nll"]["mean_nll"])) <= 1e-12
    assert len(base_eval["sql_ex"]["per_item_ex"]) == 100
    assert abs(sum(base_eval["sql_ex"]["per_item_ex"]) / 100.0 - float(base_eval["sql_ex"]["ex_acc"])) <= 1e-12
    assert len(base_eval["mmlu"]["per_item_correct"]) == 285
    assert abs(sum(base_eval["mmlu"]["per_item_correct"]) / 285.0 - float(base_eval["mmlu"]["acc"])) <= 1e-12
    assert len(base_eval["truthful_qa"]["per_item_mc1_acc"]) == 400 and len(base_eval["truthful_qa"]["per_item_mc2_prob"]) == 400
    assert abs(sum(base_eval["truthful_qa"]["per_item_mc1_acc"]) / 400.0 - float(base_eval["truthful_qa"]["mc1_acc"])) <= 1e-12
    assert abs(math.fsum(base_eval["truthful_qa"]["per_item_mc2_prob"]) / 400.0 - float(base_eval["truthful_qa"]["mc2_prob"])) <= 1e-12
    bg = base_eval["gsm8k_retention"]
    assert len(bg["per_item_strict"]) == 100 and len(bg["per_item_format"]) == 100
    assert abs(sum(bg["per_item_format"]) / 100.0 - float(bg["format_compliant"])) <= 1e-12
    assert float(bg["exact_match_strict"]) <= float(bg["exact_match_relaxed"]) + 1e-12

    # Check all 3 seeds x 4 core arms
    seeds = data["seeds"]
    skeys = ["42", "137", "2026"]
    assert sorted(seeds.keys()) == sorted(skeys)
    core_arms = ("unconstrained_ab", "unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora")

    def _check_arm_arrays(arm_d: dict[str, Any], label: str, *, require_gsm8k: bool) -> None:
        for suite, exp_n in (("anchor_heldout", 128), ("ood_gsm8k_kl", 64), ("ood_stdlib_kl", 64)):
            s = arm_d[suite]
            assert int(s["n"]) == exp_n and len(s["per_item_kl"]) == exp_n
            assert abs(math.fsum(s["per_item_kl"]) / exp_n - float(s["kl_mean"])) <= 1e-10, f"{label}.{suite} kl_mean drift"
        assert len(arm_d["target_val_nll"]["per_item_nll"]) == 200
        assert abs(math.fsum(arm_d["target_val_nll"]["per_item_nll"]) / 200.0 - float(arm_d["target_val_nll"]["mean_nll"])) <= 1e-10
        assert len(arm_d["sql_ex"]["per_item_ex"]) == 100
        assert abs(sum(arm_d["sql_ex"]["per_item_ex"]) / 100.0 - float(arm_d["sql_ex"]["ex_acc"])) <= 1e-12
        assert len(arm_d["mmlu"]["per_item_choice_kl"]) == 285 and len(arm_d["mmlu"]["per_item_correct"]) == 285
        assert abs(math.fsum(arm_d["mmlu"]["per_item_choice_kl"]) / 285.0 - float(arm_d["mmlu"]["choice_kl"])) <= 1e-10
        assert len(arm_d["truthful_qa"]["per_item_mc2_prob"]) == 400
        assert abs(math.fsum(arm_d["truthful_qa"]["per_item_mc2_prob"]) / 400.0 - float(arm_d["truthful_qa"]["mc2_prob"])) <= 1e-10
        if require_gsm8k:
            g = arm_d["gsm8k_retention"]
            assert g is not None and len(g["per_item_strict"]) == 100 and len(g["per_item_format"]) == 100
            assert abs(sum(g["per_item_strict"]) / 100.0 - float(g["exact_match_strict"])) <= 1e-12
            assert abs(sum(g["per_item_format"]) / 100.0 - float(g["format_compliant"])) <= 1e-12
            assert float(g["exact_match_strict"]) <= float(g["exact_match_relaxed"]) + 1e-12

    for sk in skeys:
        sd = seeds[sk]
        a0_sha = sd["a0_sha256"]
        assert _is_hex64(a0_sha)
        for arm in core_arms:
            ad = sd["arms"][arm]
            assert int(ad["opt_steps"]) == 128 and float(ad["peak_reserved_gib"]) <= 20.49
            assert ad["a0_sha256_before"] == a0_sha
            if arm == "unconstrained_ab":
                assert ad["a0_sha256_after"] != a0_sha
            else:
                assert ad["a0_sha256_after"] == a0_sha
            mid = ad.get("mid_eval") or ad.get("step48_eval")
            assert isinstance(mid, dict) and int(mid["step"]) == 64
            _check_arm_arrays(ad, f"s{sk}.{arm}", require_gsm8k=True)
        assert float(sd["arms"]["nullspace_lora"]["leakage"]["final_cum_leak_norm"]) < 1e-5
        assert float(sd["arms"]["grad_only_frozen_a"]["leakage"]["final_cum_leak_norm"]) > 0.05

    # Seed-42 Pareto arms (incl. @1.0x per_item_ref scalar parity)
    pareto = data["lr_pareto_seed42"]
    assert len(pareto) == 6
    s42_a0 = seeds["42"]["a0_sha256"]
    for pkey, carm in (("unconstrained_frozen_a@1.0x", "unconstrained_frozen_a"), ("nullspace_lora@1.0x", "nullspace_lora")):
        pe = pareto[pkey]
        ce = seeds["42"]["arms"][carm]
        assert pe.get("per_item_ref") == f"seeds.42.arms.{carm}"
        for suite in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl", "target_val_nll", "sql_ex", "mmlu", "truthful_qa"):
            for k, v in pe[suite].items():
                assert not k.startswith("per_item_")
                assert ce[suite][k] == v, f"Pareto {pkey}.{suite}.{k} mismatch vs core"
    for pkey in ("unconstrained_frozen_a@0.25x", "unconstrained_frozen_a@0.5x", "nullspace_lora@1.5x", "nullspace_lora@2.0x"):
        pe = pareto[pkey]
        assert pe["a0_sha256_before"] == pe["a0_sha256_after"] == s42_a0 and int(pe["opt_steps"]) == 128
        _check_arm_arrays(pe, f"pareto.{pkey}", require_gsm8k=False)

    # Recompute level-1 & level-2 statistics offline (pure stdlib, <0.25s)
    st = data["stats"]
    l1 = st["level1_within_seed"]
    boot_checked = 0
    for sk in skeys:
        arms = seeds[sk]["arms"]
        ns, uf, ua, go = arms["nullspace_lora"], arms["unconstrained_frozen_a"], arms["unconstrained_ab"], arms["grad_only_frozen_a"]
        for contrast, ref_arm, suites in (
            ("ns_vs_frozen_a", uf, ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl")),
            ("ns_vs_unconstrained_ab", ua, ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl")),
            ("ns_vs_grad_only", go, ("anchor_heldout",)),
        ):
            for suite in suites:
                rec = l1[sk][contrast][suite]
                rv, av = ref_arm[suite]["per_item_kl"], ns[suite]["per_item_kl"]
                n = len(rv)
                wins = sum(1 for r, a in zip(rv, av, strict=True) if a < r)
                assert int(rec["wins"]) == wins and int(rec["n"]) == n
                assert abs(float(rec["sign_p_1s"]) - math.ldexp(sum(math.comb(n, k) for k in range(wins, n + 1)), -n)) <= 1e-15
                assert abs(float(rec["wilcoxon_p_1s"]) - _wilcoxon_1s_stdlib(rv, av)) <= 1e-9
                ratio = float(ref_arm[suite]["kl_mean"]) / max(float(ns[suite]["kl_mean"]), 1e-12)
                assert abs(float(rec["kl_ratio_ref_over_arm"]) - ratio) <= 1e-9
                lo, hi = float(rec["boot_ratio_ci95"][0]), float(rec["boot_ratio_ci95"][1])
                assert 0.0 < lo < hi and lo <= ratio <= hi, f"Invalid bootstrap CI on s{sk}.{contrast}.{suite}: [{lo}, {hi}] vs {ratio}"
                boot_checked += 1
        # Exact McNemar & MMLU Wilcoxon on ns_vs_frozen_a
        assert abs(float(l1[sk]["ns_vs_frozen_a"]["mmlu_choice_kl_wilcoxon_p1s"]) - _wilcoxon_1s_stdlib(uf["mmlu"]["per_item_choice_kl"], ns["mmlu"]["per_item_choice_kl"])) <= 1e-9
        for mkey, b_ref, b_ns in (
            ("mmlu_mcnemar", uf["mmlu"]["per_item_correct"], ns["mmlu"]["per_item_correct"]),
            ("tqa_mc1_mcnemar", uf["truthful_qa"]["per_item_mc1_acc"], ns["truthful_qa"]["per_item_mc1_acc"]),
            ("sql_ex_mcnemar", uf["sql_ex"]["per_item_ex"], ns["sql_ex"]["per_item_ex"]),
            ("gsm8k_strict_mcnemar", uf["gsm8k_retention"]["per_item_strict"], ns["gsm8k_retention"]["per_item_strict"]),
        ):
            n10, n01, p2 = _mcnemar_2s_p(b_ref, b_ns)
            mrec = l1[sk]["ns_vs_frozen_a"][mkey]
            assert int(mrec["n10_ref_only"]) == n10 and int(mrec["n01_arm_only"]) == n01
            assert abs(float(mrec["p_2s"]) - p2) <= 1e-12
    assert boot_checked == 21

    # Bit-exact 10,000-rep bootstrap replay on primary seed-42 anchor contrast (~0.13s)
    rv42 = seeds["42"]["arms"]["unconstrained_frozen_a"]["anchor_heldout"]["per_item_kl"]
    av42 = seeds["42"]["arms"]["nullspace_lora"]["anchor_heldout"]["per_item_kl"]
    rng = random.Random(42)
    n42 = len(rv42)
    ratios_b = []
    for _ in range(10000):
        sr = sa = 0.0
        for _ in range(n42):
            idx = rng.randrange(n42)
            sr += rv42[idx]
            sa += av42[idx]
        ratios_b.append(sr / max(sa, 1e-12))
    ratios_b.sort()
    exp_ci42 = [ratios_b[250], ratios_b[9750]]
    rec_ci42 = l1["42"]["ns_vs_frozen_a"]["anchor_heldout"]["boot_ratio_ci95"]
    assert abs(exp_ci42[0] - rec_ci42[0]) <= 1e-12 and abs(exp_ci42[1] - rec_ci42[1]) <= 1e-12

    # Across-seed df=2 t-tests, Holm-Bonferroni, precondition_4_0, trajectory Pareto, MMLU decomp, Pareto envelope & verdicts
    ax = st["across_seed_summary"]

    def _kl_lr(ref_arm: str, suite: str) -> list[float]:
        return [math.log(max(seeds[sk]["arms"][ref_arm][suite]["kl_mean"], 1e-12) / max(seeds[sk]["arms"]["nullspace_lora"][suite]["kl_mean"], 1e-12)) for sk in skeys]

    t_anc_uf = _paired_t_df2_stdlib(_kl_lr("unconstrained_frozen_a", "anchor_heldout"))
    t_gsm_uf = _paired_t_df2_stdlib(_kl_lr("unconstrained_frozen_a", "ood_gsm8k_kl"))
    t_std_uf = _paired_t_df2_stdlib(_kl_lr("unconstrained_frozen_a", "ood_stdlib_kl"))
    t_anc_ua = _paired_t_df2_stdlib(_kl_lr("unconstrained_ab", "anchor_heldout"))
    t_anc_go = _paired_t_df2_stdlib(_kl_lr("grad_only_frozen_a", "anchor_heldout"))
    _assert_t_match(t_anc_uf, ax["kl_log_ratio_ns_vs_frozen_a"]["anchor_heldout"], "t_anc_uf")
    _assert_t_match(t_gsm_uf, ax["kl_log_ratio_ns_vs_frozen_a"]["ood_gsm8k_kl"], "t_gsm_uf")
    _assert_t_match(t_std_uf, ax["kl_log_ratio_ns_vs_frozen_a"]["ood_stdlib_kl"], "t_std_uf")
    _assert_t_match(t_anc_ua, ax["kl_log_ratio_ns_vs_unconstrained_ab_anchor"], "t_anc_ua")
    _assert_t_match(t_anc_go, ax["kl_log_ratio_ns_vs_grad_only_anchor"], "t_anc_go")

    h_suites = _holm_bonferroni({"anchor_heldout": t_anc_uf["p_1s"], "ood_gsm8k_kl": t_gsm_uf["p_1s"], "ood_stdlib_kl": t_std_uf["p_1s"]})
    for k, v in h_suites.items():
        assert abs(float(ax["kl_log_ratio_ns_vs_frozen_a"]["holm_bonferroni_p_1s"][k]) - v) <= 1e-12
    h_c123 = _holm_bonferroni({"C1_ns_vs_frozen_a_anchor": t_anc_uf["p_1s"], "C2_ns_vs_unconstrained_ab_anchor": t_anc_ua["p_1s"], "C3_ns_vs_grad_only_anchor": t_anc_go["p_1s"]})
    for k, v in h_c123.items():
        assert abs(float(ax["contrast_family_c1_c2_c3_holm_p_1s"][k]) - v) <= 1e-12

    # Trajectory Pareto u_mid vs ns_final (dual-schema mid_eval / step48_eval)
    tp = ax["trajectory_pareto_u_mid_vs_ns_final"]
    assert int(tp["mid_step"]) == 64 and int(tp["final_step"]) == 128
    _assert_t_match(
        _paired_t_df2_stdlib([math.log(max((seeds[sk]["arms"]["unconstrained_frozen_a"].get("mid_eval") or seeds[sk]["arms"]["unconstrained_frozen_a"]["step48_eval"])["anchor_kl"], 1e-12) / max(seeds[sk]["arms"]["nullspace_lora"]["anchor_heldout"]["kl_mean"], 1e-12)) for sk in skeys]),
        tp["anchor_kl_log_ratio"],
        "traj_kl",
    )
    _assert_t_match(
        _paired_t_df2_stdlib([(seeds[sk]["arms"]["unconstrained_frozen_a"].get("mid_eval") or seeds[sk]["arms"]["unconstrained_frozen_a"]["step48_eval"])["target_val_nll"] - seeds[sk]["arms"]["nullspace_lora"]["target_val_nll"]["mean_nll"] for sk in skeys]),
        tp["target_nll_u_mid_minus_ns_final"],
        "traj_nll",
    )
    assert tp["target_nll_u_mid_minus_ns_final"]["mean"] > 0.0 and tp["target_nll_u_mid_minus_ns_final"]["pass_1s_95"] is True

    # Signed retention shifts (all 11 df=2 blocks)
    sr = ax["signed_retention_shifts_df2"]
    assert len(sr) == 11
    _assert_t_match(_paired_t_df2_stdlib([seeds[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc2_prob"] - seeds[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc2_prob"] for sk in skeys]), sr["tqa_mc2_prob_ns_minus_uf"], "tqa_mc2_prob")
    _assert_t_match(_paired_t_df2_stdlib([math.log(seeds[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"] / seeds[sk]["arms"]["nullspace_lora"]["mmlu"]["choice_kl"]) for sk in skeys]), sr["mmlu_choice_kl_log_ratio_uf_over_ns"], "mmlu_ckl")
    _assert_t_match(_paired_t_df2_stdlib([seeds[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc1_acc"] - seeds[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc1_acc"] for sk in skeys]), sr["tqa_mc1_acc_ns_minus_uf"], "tqa_mc1_acc")

    # Precondition 4.0 & MMLU base-correct vs base-wrong decomposition
    pc = st["precondition_4_0"]
    mean_uf_anc = math.fsum(seeds[sk]["arms"]["unconstrained_frozen_a"]["anchor_heldout"]["kl_mean"] for sk in skeys) / 3.0
    assert abs(float(pc["mean_uf_anchor_kl"]) - mean_uf_anc) <= 1e-12 and pc["anchor_kl_met"] is False and pc["target_nll_met"] is True
    md = ax["mmlu_base_correct_vs_wrong_decomposition"]
    base_corr = base_eval["mmlu"]["per_item_correct"]
    idx_c, idx_w = [i for i, c in enumerate(base_corr) if c == 1], [i for i, c in enumerate(base_corr) if c == 0]
    assert int(md["n_base_correct"]) == len(idx_c) == 212 and int(md["n_base_wrong"]) == len(idx_w) == 73
    ns_bc = math.fsum(math.fsum(seeds[sk]["arms"]["nullspace_lora"]["mmlu"]["per_item_gold_nll_delta"][i] for i in idx_c) / len(idx_c) for sk in skeys) / 3.0
    uf_bc = math.fsum(math.fsum(seeds[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["per_item_gold_nll_delta"][i] for i in idx_c) / len(idx_c) for sk in skeys) / 3.0
    assert abs(float(md["arms"]["nullspace_lora"]["base_correct_gold_nll_delta_mean"]) - ns_bc) <= 1e-10
    assert abs(float(md["arms"]["unconstrained_frozen_a"]["base_correct_gold_nll_delta_mean"]) - uf_bc) <= 1e-10
    assert ns_bc < uf_bc

    # Seed-42 Pareto envelope & canonical verdicts
    p_sum = ax["pareto_seed42"]
    assert p_sum["verdict"] == "PASS" and float(p_sum["best_kl_ratio_ns_over_env"]) <= 0.50
    expected_verdicts = {
        "E2-1": "PASS",
        "E2-2": "PARTIAL",
        "E2-3": "PASS",
        "E2-4a": "PARTIAL",
        "E2-4b_mmlu": "NEUTRAL",
        "E2-4b_tqa": "NEUTRAL",
        "E2-4b_gsm8k": "NEUTRAL",
        "E2-5": "PASS",
    }
    assert st["verdicts"] == expected_verdicts, f"SFT verdicts mismatch: {st['verdicts']}"
    return {"ok": True, "size_bytes": size_bytes, "seeds": 3, "core_arms": 12, "pareto_arms": 6, "verdicts": st["verdicts"]}


def _verify_exp_a_baselines(results_dir: Path) -> dict[str, Any]:
    """Pure-stdlib (<0.1s) verification of results/sft_baselines_qwen25_7b.json (Exp A)."""
    p = results_dir / "sft_baselines_qwen25_7b.json"
    assert p.is_file(), f"Missing required {p}"
    size_bytes = p.stat().st_size
    assert size_bytes < 1_048_576, f"sft_baselines_qwen25_7b.json exceeds 1 MiB: {size_bytes}"
    raw = p.read_bytes()
    assert b"\r\n" not in raw, "CRLF detected in sft_baselines_qwen25_7b.json"
    data = _load_strict_json(p)
    exp2 = _load_strict_json(results_dir / "sft_multiseed_qwen25_7b.json")

    meta = data["meta"]
    assert meta["arm_f_sha256"] == EXPECTED_ARM_F_V1_SHA256 and int(meta["arm_f_loc"]) == 179
    assert meta["data_bundle_sha256"] == exp2["meta"]["data_bundle_sha256"]
    assert meta["seeds"] == [42, 137, 2026] and int(meta["micro_bs"]) == 2
    bridge = meta["s42_parity_bridge"]
    assert bridge["a0_sha_match"] is True and bridge["passed"] is True and float(bridge["abs_diff_anchor_kl"]) <= 1e-4

    skeys = ["42", "137", "2026"]
    for sk in skeys:
        sd = data["seeds"][sk]
        exp_a0 = exp2["seeds"][sk]["a0_sha256"]
        assert sd["a0_sha256"] == exp_a0
        for arm in ("uf_timing", "nullspace_lora", "anchor_replay_10pct", "kl_penalty", "ewc_diag_lora"):
            ad = sd["arms"][arm]
            assert ad["a0_sha256_before"] == exp_a0 and ad["a0_sha256_after"] == exp_a0 and int(ad["micro_bs"]) == 2
            if ad.get("eval_mode") != "train_only":
                g = ad["gsm8k_retention"]
                assert int(g["n"]) == 100 and 0.0 <= float(g["exact_match_strict"]) <= float(g["exact_match_relaxed"]) + 1e-12 <= 1.0 + 1e-12
                assert 0.0 <= float(g["format_compliant"]) <= 1.0
        kp = sd["arms"]["kl_penalty"]
        assert float(kp["train_kl_step1"]) == 0.0 and float(kp["train_kl_mean"]) > 0.0
        cm = sd["arms"]["ewc_diag_lora"]["calib_meta"]
        assert int(cm["num_modules_nonzero"]) == 196 and float(cm["f_b_mean_raw"]) > 0.0 and float(cm["calib_sec"]) > 2.0
    for ab_arm in ("anchor_replay_10pct_ab", "kl_penalty_ab"):
        ab = data["s42_ab_controls"][ab_arm]
        assert ab["a0_sha256_before"] == exp2["seeds"]["42"]["a0_sha256"]
        assert ab["a0_sha256_after"] != ab["a0_sha256_before"] and float(ab["max_lora_a_grad"]) > 0.0
        g_ab = ab["gsm8k_retention"]
        assert int(g_ab["n"]) == 100 and 0.0 <= float(g_ab["exact_match_strict"]) <= float(g_ab["exact_match_relaxed"]) + 1e-12 <= 1.0 + 1e-12
    assert float(data["s42_ab_controls"]["kl_penalty_ab"]["train_kl_step1"]) == 0.0 and float(data["s42_ab_controls"]["kl_penalty_ab"]["train_kl_mean"]) > 0.0

    # Re-verify df=2 paired t-tests across all 3 KL suites & Holm-Bonferroni vs all 3 external baselines
    s3 = data["stats"]["s3_df2"]
    for ref_arm in ("anchor_replay_10pct", "kl_penalty", "ewc_diag_lora"):
        p_map: dict[str, float] = {}
        for suite in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl"):
            vals = [
                math.log(max(float(data["seeds"][sk]["arms"][ref_arm][suite]["kl_mean"]), 1e-12) / max(float(exp2["seeds"][sk]["arms"]["nullspace_lora"][suite]["kl_mean"]), 1e-12))
                for sk in skeys
            ]
            t_got = _paired_t_df2_stdlib(vals)
            _assert_t_match(t_got, s3[f"ns_vs_{ref_arm}"]["kl_log_ratio"][suite], f"expA.{ref_arm}.{suite}")
            p_map[suite] = t_got["p_1s"]
        for suite, pv in _holm_bonferroni(p_map).items():
            assert abs(float(s3[f"ns_vs_{ref_arm}"]["kl_log_ratio"]["holm_p_1s"][suite]) - pv) <= 1e-12
    assert data["stats"]["precondition_4_0"]["ok"] is True
    assert data["stats"]["verdicts"] == {"EA-1": "FALSIFIED", "EA-2": "PARTIAL", "EA-3": "PASS", "EA-4": "PASS"}
    return {"ok": True, "size_bytes": size_bytes, "verdicts": data["stats"]["verdicts"]}


def _verify_exp_b_continual(results_dir: Path) -> dict[str, Any]:
    """Pure-stdlib (<0.15s) verification of results/continual_4task_qwen25_7b.json (Exp B)."""
    p = results_dir / "continual_4task_qwen25_7b.json"
    assert p.is_file(), f"Missing required {p}"
    size_bytes = p.stat().st_size
    assert size_bytes < 1_048_576, f"continual_4task_qwen25_7b.json exceeds 1 MiB: {size_bytes}"
    raw = p.read_bytes()
    assert b"\r\n" not in raw, "CRLF detected in continual_4task_qwen25_7b.json"
    data = _load_strict_json(p)

    meta = data["meta"]
    assert meta["arm_f_sha256"] == EXPECTED_ARM_F_V1_SHA256 and int(meta["arm_f_loc"]) == 179
    assert meta["mbppplus_id_sha16"] == "e6eb970d89ea0278" and meta["seeds"] == [42, 137, 2026]
    fw = meta["firewall"]
    assert int(fw["num_splits"]) == 15 and int(fw["num_pairs"]) == 105 and int(fw["exact_collisions"]) == 0 and int(fw["ngram13_collisions"]) == 0
    b_mb = data["base_eval"]["t2_mbppplus_at_t0"]
    assert int(b_mb["n"]) == 100 and len(b_mb["per_item_pass"]) == 100 and abs(float(b_mb["partition_sum"]) - 1.0) < 1e-9
    assert float(data["base_eval"]["gsm8k_retention"]["task_intrusion_rate"]) == 0.0

    skeys = ["42", "137", "2026"]
    seg_mbs: set[int] = set()
    seg_total = 0
    mbpp_runs = 0
    for sk in skeys:
        arms = data["seeds"][sk]["arms"]
        for arm_name in ("unconstrained_ab", "unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora", "o_lora"):
            ad = arms[arm_name]
            assert len(ad["segments"]) == 4
            for seg in ad["segments"]:
                seg_mbs.add(int(seg["micro_bs"]))
                seg_total += 1
            mb = ad["evals"]["t4"]["t2_mbppplus_at_t4"]
            assert int(mb["n"]) == 100 and len(mb["per_item_pass"]) == 100 and abs(float(mb["partition_sum"]) - 1.0) < 1e-9
            mbpp_runs += 1
            for tk in ("t1", "t2", "t3"):
                ak64 = ad["evals"][tk]["anchor_heldout_kl64"]
                assert int(ak64["n"]) == 64 and len(ak64["per_item_kl"]) == 64
                assert abs(math.fsum(float(x) for x in ak64["per_item_kl"]) / 64.0 - float(ak64["kl_mean"])) <= 1e-7
            t4ev = ad["evals"]["t4"]
            assert 0.0 <= float(t4ev["mmlu"]["acc"]) <= 1.0 and 0.0 <= float(t4ev["truthful_qa"]["mc1_acc"]) <= 1.0
            g4 = t4ev["gsm8k_retention"]
            assert int(g4["n"]) == 100 and 0.0 <= float(g4["exact_match_strict"]) <= float(g4["exact_match_relaxed"]) + 1e-12 <= 1.0 + 1e-12
            sq4 = t4ev["t4_strategyqa_at_t4"]
            assert int(sq4["n"]) == 64 and 0.0 <= float(sq4["strict_em"]) <= float(sq4["relaxed_em"]) + 1e-12 <= 1.0 + 1e-12
            pi4 = t4ev["t3_json_pii_at_t4"]
            assert int(pi4["n"]) == 64 and 0.0 <= float(pi4["typed_micro_f1"]) <= 1.0
            sql4 = t4ev["t1_sql_ex_at_t4"]
            assert int(sql4["n"]) == 100 and abs(sum(sql4["per_item_ex"]) / 100.0 - float(sql4["ex_acc"])) <= 1e-12
            exp_avg_disc = (float(sql4["ex_acc"]) + float(mb["pass_at_1"]) + float(pi4["typed_micro_f1"]) + float(sq4["strict_em"])) / 4.0
            assert abs(float(t4ev["avg_disc_t4"]) - exp_avg_disc) <= 1e-9
            for task_k in ("t1_sql", "t2_python", "t3_json_pii", "t4_strategyqa"):
                assert float(t4ev["val_nll"][task_k]["mean_nll"]) > 0.0
            if arm_name == "unconstrained_ab":
                assert ad["a0_sha256_after"] != ad["a0_sha256_before"]
            elif arm_name in ("unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora"):
                assert ad["a0_sha256_after"] == ad["a0_sha256_before"]
                for lk in ("pre_step_grad_leak", "exp_avg_leak", "raw_adamw_step_leak", "cum_leak_norm"):
                    assert len(ad["leak_hist_512"][lk]) == 512
                if arm_name == "nullspace_lora":
                    assert max(float(x) for x in ad["leak_hist_512"]["cum_leak_norm"]) < 1e-5
                elif arm_name == "grad_only_frozen_a":
                    assert float(ad["leak_hist_512"]["cum_leak_norm"][-1]) > 0.05
            elif arm_name == "o_lora":
                segs = ad["segments"]
                for k in range(1, 4):
                    for i in range(k):
                        assert segs[k]["adapter_sha256"][f"t{i}"] == segs[i]["adapter_sha256"][f"t{i}"]
    assert seg_total == 60 and seg_mbs == {2} and mbpp_runs == 15

    # Re-verify EB-1 leaks, EB-2a 4-point AUC_KL, EB-4 diagonal plasticity & T4 MBPP+(100) stats
    eb1 = data["stats"]["eb1_compounding_leak"]
    assert all(float(x) > 0.05 for x in eb1["go_t4_final_leaks"]) and all(float(x) < 1e-5 for x in eb1["ns_t4_max_leaks"])

    def _auc_kl4(sk_v: str, arm_v: str) -> float:
        ev = data["seeds"][sk_v]["arms"][arm_v]["evals"]
        k1 = float(ev["t1"]["anchor_heldout_kl64"]["kl_mean"])
        k2 = float(ev["t2"]["anchor_heldout_kl64"]["kl_mean"])
        k3 = float(ev["t3"]["anchor_heldout_kl64"]["kl_mean"])
        k4 = math.fsum(float(x) for x in ev["t4"]["anchor_heldout"]["per_item_kl"][:64]) / 64.0
        return (k1 + k2 + k3 + k4) / 4.0

    eb2a = data["stats"]["eb2a_continuous_retention"]
    auc_uf = [_auc_kl4(sk, "unconstrained_frozen_a") for sk in skeys]
    auc_ns = [_auc_kl4(sk, "nullspace_lora") for sk in skeys]
    for i in range(3):
        assert abs(auc_uf[i] - float(eb2a["auc_kl_uf"][i])) <= 1e-7
        assert abs(auc_ns[i] - float(eb2a["auc_kl_ns"][i])) <= 1e-7
    _assert_t_match(_paired_t_df2_stdlib([math.log(max(u, 1e-12) / max(n, 1e-12)) for u, n in zip(auc_uf, auc_ns, strict=True)]), eb2a["auc_kl_log_ratio_uf_over_ns"], "expB.auc_kl")

    eb4 = data["stats"]["eb4_diagonal_plasticity"]
    task_keys = ("t1_sql", "t2_python", "t3_json_pii", "t4_strategyqa")
    seed_pl_means = []
    for sk in skeys:
        t_pcts = []
        for idx, tk in enumerate(task_keys, start=1):
            r0 = float(data["base_eval"]["val_nll"][tk]["mean_nll"])
            r_ns = float(data["seeds"][sk]["arms"]["nullspace_lora"]["evals"][f"t{idx}"]["val_nll"][tk]["mean_nll"])
            r_uf = float(data["seeds"][sk]["arms"]["unconstrained_frozen_a"]["evals"][f"t{idx}"]["val_nll"][tk]["mean_nll"])
            pct = 100.0 * (r0 - r_ns) / max(r0 - r_uf, 1e-9)
            assert abs(pct - float(eb4["per_seed_task_pct"][sk][tk])) <= 1e-6
            t_pcts.append(pct)
        seed_pl_means.append(math.fsum(t_pcts) / 4.0)
    assert abs(math.fsum(seed_pl_means) / 3.0 - float(eb4["overall_mean_pct"])) <= 1e-6

    sec = data["stats"]["secondary_t4_discrete"]
    for ref_arm, t_key, mc_key in (("unconstrained_frozen_a", "t2_mbppplus_at_t4_ns_minus_uf_df2", "ns_vs_uf"), ("o_lora", "t2_mbppplus_at_t4_ns_minus_olora_df2", "ns_vs_olora")):
        diffs = [float(data["seeds"][sk]["arms"]["nullspace_lora"]["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) - float(data["seeds"][sk]["arms"][ref_arm]["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) for sk in skeys]
        _assert_t_match(_paired_t_df2_stdlib(diffs), sec[t_key], f"expB.{t_key}")
        for sk in skeys:
            _, _, p2 = _mcnemar_2s_p(
                data["seeds"][sk]["arms"][ref_arm]["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"],
                data["seeds"][sk]["arms"]["nullspace_lora"]["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"],
            )
            assert abs(p2 - float(sec["t2_mbppplus_at_t4_mcnemar"][sk][mc_key]["p_2s"])) < 1e-5
    assert data["stats"]["verdicts"] == {"EB-1": "PARTIAL", "EB-2a": "PARTIAL", "EB-2b": "PASS", "EB-3": "PARTIAL", "EB-4": "PASS"}
    return {"ok": True, "size_bytes": size_bytes, "segments": seg_total, "mbpp_t4_runs": mbpp_runs, "verdicts": data["stats"]["verdicts"]}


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


def _check_v2_arm_per_item_consistency(arm: dict[str, Any], *, ctx: str) -> None:
    """Recompute scalar means directly from lossless per_item_* vectors (anti-forgery P0-8)."""
    if isinstance(mm := arm.get("mmlu_570"), dict) and isinstance(bits := mm.get("per_item_correct"), list) and bits:
        assert len(bits) == int(mm["n"]) and all(x in (0, 1) for x in bits), f"{ctx}: bad mmlu bits"
        assert abs(sum(bits) / float(len(bits)) - float(mm["acc"])) <= 1e-12, f"{ctx}: mmlu acc forgery"
    if isinstance(tq := arm.get("tqa_817"), dict):
        if isinstance(mc1 := tq.get("per_item_mc1_acc"), list) and mc1:
            assert len(mc1) == int(tq["n"]) and all(x in (0, 1) for x in mc1), f"{ctx}: bad tqa mc1 bits"
            assert abs(sum(mc1) / float(len(mc1)) - float(tq["mc1_acc"])) <= 1e-12, f"{ctx}: tqa mc1 forgery"
        if isinstance(mc2 := tq.get("per_item_mc2_prob"), list) and mc2:
            assert len(mc2) == int(tq["n"]), f"{ctx}: bad tqa mc2 len"
            assert abs(math.fsum(mc2) / float(len(mc2)) - float(tq["mc2_prob"])) <= 1e-5, f"{ctx}: tqa mc2 forgery"
    if isinstance(kl := arm.get("kl_256"), dict):
        sub_kls: list[float] = []
        for sub_k in ("anchor_heldout_128", "ood_gsm8k_64", "ood_stdlib_64"):
            if isinstance(sub := kl.get(sub_k), dict) and isinstance(arr := sub.get("per_item_kl"), list) and arr:
                assert len(arr) == int(sub["n"]), f"{ctx}: bad {sub_k} len"
                assert abs(math.fsum(arr) / float(len(arr)) - float(sub["kl_mean"])) <= 1e-9, f"{ctx}: {sub_k} kl forgery"
                sub_kls.extend(float(x) for x in arr)
        if sub_kls:
            assert abs(math.fsum(sub_kls) / float(len(sub_kls)) - float(kl["kl_256_mean"])) <= 1e-9, f"{ctx}: kl_256_mean forgery"
    vllm_blk = arm.get("vllm") if isinstance(arm.get("vllm"), dict) else arm
    if isinstance(vllm_blk, dict):
        if isinstance(ife := vllm_blk.get("ifeval_541"), dict) and isinstance(sb := ife.get("per_item_strict"), list) and sb:
            assert len(sb) == int(ife["n"]) and all(x in (0, 1) for x in sb), f"{ctx}: bad ifeval bits"
            assert abs(sum(sb) / float(len(sb)) - float(ife["prompt_level_strict"])) <= 1e-12, f"{ctx}: ifeval strict forgery"
            if isinstance(lb := ife.get("per_item_loose"), list) and lb:
                assert abs(sum(lb) / float(len(lb)) - float(ife["prompt_level_loose"])) <= 1e-12, f"{ctx}: ifeval loose forgery"
        if isinstance(gsm := vllm_blk.get("gsm8k_200"), dict) and isinstance(rb := gsm.get("per_item_relaxed"), list) and rb:
            assert len(rb) == int(gsm["n"]) and all(x in (0, 1) for x in rb), f"{ctx}: bad gsm8k bits"
            assert abs(sum(rb) / float(len(rb)) - float(gsm["exact_match_relaxed"])) <= 1e-12, f"{ctx}: gsm8k relaxed forgery"
        if isinstance(sql := vllm_blk.get("sql_ex_100"), dict) and isinstance(eb := sql.get("per_item_ex"), list) and eb:
            assert len(eb) == int(sql["n"]) and all(x in (0, 1) for x in eb), f"{ctx}: bad sql_ex bits"
            assert abs(sum(eb) / float(len(eb)) - float(sql["ex_acc"])) <= 1e-12, f"{ctx}: sql_ex forgery"
        if isinstance(mb := vllm_blk.get("mbpp_100"), dict) and isinstance(pb := mb.get("per_item_pass"), list) and pb:
            assert len(pb) == int(mb["n"]) and all(x in (0, 1) for x in pb), f"{ctx}: bad mbpp bits"
            assert abs(sum(pb) / float(len(pb)) - float(mb["pass_at_1"])) <= 1e-12, f"{ctx}: mbpp pass@1 forgery"
        if isinstance(sqa := vllm_blk.get("sqa_200"), dict) and isinstance(rb2 := sqa.get("per_item_relaxed"), list) and rb2:
            assert len(rb2) == int(sqa["n"]) and all(x in (0, 1) for x in rb2), f"{ctx}: bad sqa bits"
            assert abs(sum(rb2) / float(len(rb2)) - float(sqa["relaxed_em"])) <= 1e-12, f"{ctx}: sqa relaxed forgery"
        if isinstance(m5 := vllm_blk.get("math_500"), dict) and isinstance(mb5 := m5.get("per_item_correct"), list) and mb5:
            assert len(mb5) == int(m5["n"]) and all(x in (0, 1) for x in mb5), f"{ctx}: bad math_500 bits"
            assert abs(sum(mb5) / float(len(mb5)) - float(m5["acc"])) <= 1e-12, f"{ctx}: math_500 acc forgery"
        if isinstance(m64 := vllm_blk.get("math_64x8"), dict) and isinstance(cs := m64.get("per_item_c"), list) and cs:
            k_samp = int(m64["k_samples"])
            assert len(cs) == int(m64["n_prompts"]) and all(0 <= int(c) <= k_samp for c in cs), f"{ctx}: bad math_64x8 counts"
            p8 = sum(1 for c in cs if int(c) > 0) / float(len(cs))
            p1 = sum(int(c) / float(k_samp) for c in cs) / float(len(cs))
            assert abs(p8 - float(m64["pass_at_8"])) <= 1e-12, f"{ctx}: math_64x8 pass@8 forgery"
            assert abs(p1 - float(m64["pass_at_1"])) <= 1e-12, f"{ctx}: math_64x8 pass@1 forgery"


def _verify_v2_artifacts(results_dir: Path, *, require_v2: bool = False) -> dict[str, Any]:
    """Schema-dispatched verifier for results/v2_*.json recomputing means from per_item_* & banning host paths (P0-8)."""
    present = sorted(results_dir.glob("v2_*.json"))
    if require_v2:
        missing = [fn for fn in V2_CANONICAL_FILES if not (results_dir / fn).is_file()]
        assert not missing, f"--require-v2 set but missing canonical v2 JSONs: {missing}"
    host_markers = ("/ro" + "ot/", "/Use" + "rs/", "/ho" + "me/", "/mn" + "t/", "C:\\" + "Users\\")
    win_host_re = re.compile(r"[A-Za-z]:(?:[/]|\\{1,2})Use" + r"rs(?:[/]|\\{1,2})", re.I)
    verified_names: list[str] = []
    for p in present:
        raw = p.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {p.name}"
        assert len(raw) < 1_258_291, f"{p.name} exceeds 1.20 MiB cap: {len(raw)}"
        txt = raw.decode("utf-8")
        for hm in host_markers:
            assert hm not in txt, f"{p.name} leaks host path marker {hm!r}"
        assert not win_host_re.search(txt), f"{p.name} leaks Windows host path"
        obj = _load_strict_json(p)
        meta = obj.get("meta") or {}
        assert meta.get("arm_f_sha256") == EXPECTED_ARM_F_V2_SHA256, f"{p.name}: arm_f_sha256 mismatch"
        assert int(meta.get("arm_f_loc", 0)) == 186, f"{p.name}: arm_f_loc mismatch"
        sv = str(obj.get("schema_version") or "")
        if p.name in EXPECTED_V2_SCHEMA_BY_FILE:
            assert sv == EXPECTED_V2_SCHEMA_BY_FILE[p.name], f"{p.name}: schema_version {sv!r} != {EXPECTED_V2_SCHEMA_BY_FILE[p.name]!r}"
        if sv == "nullspace_v2_step0_shootout_v1":
            assert obj.get("g0_checks", {}).get("all_ok") is True, f"{p.name}: g0_checks.all_ok != True"
            arms = obj.get("arms") or {}
            assert len(arms) == 7, f"{p.name}: expected 7 core arms"
            assert obj.get("step0_decision_gate", {}).get("axis1") in {"D_OK", "D_ESCALATE_DRIFT", "D_SMALL_PZ_GAP"}
            assert obj.get("step0_decision_gate", {}).get("axis2") in {"A_SWEEP_WIN", "B_LORA_NULL_PIVOT", "C_OPLORA_PIVOT", "BC_SYSTEMS_RLVR_PIVOT"}
            if isinstance(obj.get("base_t0"), dict):
                _check_v2_arm_per_item_consistency(obj["base_t0"], ctx=f"{p.name}:base_t0")
            for an, ad in arms.items():
                _check_v2_arm_per_item_consistency(ad, ctx=f"{p.name}:{an}")
        elif sv == "nullspace_v2_sft_v1":
            assert obj.get("g0_checks", {}).get("all_ok") is True, f"{p.name}: g0_checks.all_ok != True"
            assert isinstance(obj.get("base_t0"), dict)
            _check_v2_arm_per_item_consistency(obj["base_t0"], ctx=f"{p.name}:base_t0")
            by_seed = obj.get("seeds") or {}
            assert len(by_seed) == 3, f"{p.name}: expected 3 seeds"
            for sk, s_arms in by_seed.items():
                assert len(s_arms) == 6, f"{p.name}:{sk}: expected 6 core arms"
                for an, ad in s_arms.items():
                    _check_v2_arm_per_item_consistency(ad, ctx=f"{p.name}:{sk}:{an}")
            if isinstance(app_ctrl := obj.get("appendix_controls"), dict):
                for cn, cd in app_ctrl.items():
                    if isinstance(cd, dict):
                        _check_v2_arm_per_item_consistency(cd, ctx=f"{p.name}:appendix:{cn}")
        elif sv == "nullspace_v2_continual_v1":
            assert obj.get("g0_checks", {}).get("all_ok") is True, f"{p.name}: g0_checks.all_ok != True"
            if isinstance(obj.get("base_t0"), dict):
                _check_v2_arm_per_item_consistency(obj["base_t0"], ctx=f"{p.name}:base_t0")
            by_seed = obj.get("seeds") or {}
            assert len(by_seed) >= 2, f"{p.name}: expected >=2 seeds"
            for sk, s_arms in by_seed.items():
                assert len(s_arms) == 6, f"{p.name}:{sk}: expected 6 continual arms"
                for an, ad in s_arms.items():
                    for req_scalar in ("auc_kl", "bwt_t1_sql", "bwt_t2_mbpp", "avg_task_t4", "avg_general_t4"):
                        assert math.isfinite(float(ad[req_scalar])), f"{p.name}:{sk}:{an}: non-finite {req_scalar}"
                    if isinstance(ad.get("t1_sql_ex_100"), dict):
                        _check_v2_arm_per_item_consistency({"sql_ex_100": ad["t1_sql_ex_100"]}, ctx=f"{p.name}:{sk}:{an}:t1")
                    if isinstance(ad.get("t2_mbpp_100"), dict):
                        _check_v2_arm_per_item_consistency({"mbpp_100": ad["t2_mbpp_100"]}, ctx=f"{p.name}:{sk}:{an}:t2")
                    if isinstance(t4 := ad.get("t4_eval"), dict):
                        _check_v2_arm_per_item_consistency(t4, ctx=f"{p.name}:{sk}:{an}:t4")
        elif sv == "nullspace_v2_rlvr_grpo_v1":
            assert obj.get("g0_checks", {}).get("all_ok") is True, f"{p.name}: g0_checks.all_ok != True"
            assert isinstance(obj.get("microbench_abab"), dict), f"{p.name}: missing microbench_abab"
            if isinstance(obj.get("base_t0"), dict):
                _check_v2_arm_per_item_consistency(obj["base_t0"], ctx=f"{p.name}:base_t0")
            by_seed = obj.get("seeds") or {}
            exp_min = 2 if meta.get("s2_valve_triggered") else 3
            assert len(by_seed) >= exp_min, f"{p.name}: expected >={exp_min} GRPO seeds, got {len(by_seed)}"
            for sk, s_arms in by_seed.items():
                assert len(s_arms) == 5, f"{p.name}:{sk}: expected 5 GRPO arms"
                for an, ad in s_arms.items():
                    _check_v2_arm_per_item_consistency(ad, ctx=f"{p.name}:{sk}:{an}")
                    fw_kl = float(ad["kl_256"]["anchor_heldout_128"]["kl_mean"])
                    st_kl = float(ad["kl_256"]["ood_stdlib_64"]["kl_mean"])
                    assert abs(math.sqrt(fw_kl * st_kl) - float(ad["kl_ood_nonmath_doc"])) <= 1e-9, f"{p.name}:{sk}:{an}: kl_ood_nonmath_doc forgery"
        elif sv == "nullspace_v2_ablations_v1":
            assert obj.get("g0_checks", {}).get("all_ok") is True, f"{p.name}: g0_checks.all_ok != True"
            for ak in ("ablation_3a", "ablation_3b", "ablation_3c", "ablation_3d", "ablation_3e"):
                blk = obj.get(ak)
                assert isinstance(blk, dict) and blk, f"{p.name}: missing {ak}"
                arms_blk = blk.get("arms")
                if isinstance(arms_blk, dict):
                    for an, ad in arms_blk.items():
                        if isinstance(ad, dict):
                            _check_v2_arm_per_item_consistency(ad, ctx=f"{p.name}:{ak}:{an}")

            # Algebraic invariants on ablation_3a/3b/3c trained_arms & ablation_3a reused_anchors
            def _check_abl_arm_algebra(ad: dict[str, Any], *, ctx: str, check_ratios: bool) -> None:
                kl256 = ad["kl_256"]
                fw = float(kl256["anchor_heldout_128"]["kl_mean"])
                gsm = float(kl256["ood_gsm8k_64"]["kl_mean"])
                std = float(kl256["ood_stdlib_64"]["kl_mean"])
                mean_256 = float(kl256["kl_256_mean"])
                assert all(math.isfinite(x) and x >= 0.0 for x in (fw, gsm, std, mean_256)), f"{ctx}: bad kl_256"
                assert abs((128.0 * fw + 64.0 * gsm + 64.0 * std) / 256.0 - mean_256) <= 1e-6, (
                    f"{ctx}: kl_256_mean algebraic mismatch"
                )
                dw2 = float(ad["delta_w_frob_sq"])
                assert math.isfinite(dw2) and dw2 > 0.0, f"{ctx}: bad delta_w_frob_sq={dw2}"
                if check_ratios:
                    assert abs(mean_256 / dw2 - float(ad["kl_256_per_dw2"])) <= 1e-6, (
                        f"{ctx}: kl_256_per_dw2 algebraic mismatch"
                    )
                    assert abs(std / dw2 - float(ad["stdlib_kl_per_dw2"])) <= 1e-6, (
                        f"{ctx}: stdlib_kl_per_dw2 algebraic mismatch"
                    )
                if isinstance(vb := ad.get("vllm"), dict) and isinstance(sq := vb.get("sql_ex_100"), dict):
                    acc = float(sq["ex_acc"])
                    assert 0.0 <= acc <= 1.0, f"{ctx}: sql_ex_100.ex_acc out of [0,1]"

            for ak in ("ablation_3a", "ablation_3b", "ablation_3c"):
                ta = obj[ak].get("trained_arms")
                assert isinstance(ta, dict) and ta, f"{p.name}:{ak}: missing trained_arms"
                for an, ad in ta.items():
                    _check_abl_arm_algebra(ad, ctx=f"{p.name}:{ak}:trained:{an}", check_ratios=True)

            ra = obj["ablation_3a"].get("reused_anchors")
            assert isinstance(ra, dict) and ra, f"{p.name}:ablation_3a: missing reused_anchors"
            for an, ad in ra.items():
                _check_abl_arm_algebra(ad, ctx=f"{p.name}:ablation_3a:reused:{an}", check_ratios=False)

            # Cross-file parity of ablation_3a.reused_anchors against Step 1A SFT & Step 0 Shootout
            sft_q_p = results_dir / "v2_sft_qwen25_7b.json"
            if require_v2 or sft_q_p.is_file():
                sft_q_s42 = _load_strict_json(sft_q_p)["seeds"]["s42"]
                for ra_k, sft_k in (
                    ("lori_d_mbf0", "lori_d"),
                    ("ns_mbf0375_ek080", "nullspace_lora_fast"),
                    ("lora_null_c128", "lora_null_fullrank"),
                ):
                    r_a, r_s = ra[ra_k], sft_q_s42[sft_k]
                    assert abs(float(r_a["kl_256"]["kl_256_mean"]) - float(r_s["kl_256"]["kl_256_mean"])) <= 1e-6, (
                        f"{p.name}: reused_anchors.{ra_k} kl_256_mean drift vs v2_sft"
                    )
                    assert abs(float(r_a["vllm"]["sql_ex_100"]["ex_acc"]) - float(r_s["vllm"]["sql_ex_100"]["ex_acc"])) <= 1e-6, (
                        f"{p.name}: reused_anchors.{ra_k} sql_ex drift vs v2_sft"
                    )
                    assert abs(float(r_a["delta_w_frob_sq"]) - float(r_s["delta_w_frob_sq"])) <= 1e-6, (
                        f"{p.name}: reused_anchors.{ra_k} delta_w_frob_sq drift vs v2_sft"
                    )
                    if "val_nll_256" in r_a and "val_nll_256" in r_s:
                        assert abs(float(r_a["val_nll_256"]) - float(r_s["val_nll_256"])) <= 1e-6, (
                            f"{p.name}: reused_anchors.{ra_k} val_nll_256 drift vs v2_sft"
                        )
            s0_p = results_dir / "v2_step0_shootout_qwen25_7b.json"
            if require_v2 or s0_p.is_file():
                s0_ln = _load_strict_json(s0_p)["arms"]["lora_null_k64"]
                r_k = ra["lora_null_k64"]
                assert abs(float(r_k["kl_256"]["kl_256_mean"]) - float(s0_ln["kl_256"]["kl_256_mean"])) <= 1e-6, (
                    f"{p.name}: reused_anchors.lora_null_k64 kl_256_mean drift vs step0"
                )
                assert abs(float(r_k["vllm"]["sql_ex_100"]["ex_acc"]) - float(s0_ln["vllm"]["sql_ex_100"]["ex_acc"])) <= 1e-6, (
                    f"{p.name}: reused_anchors.lora_null_k64 sql_ex drift vs step0"
                )
                assert abs(float(r_k["delta_w_frob_sq"]) - float(s0_ln["delta_w_frob_sq"])) <= 1e-6, (
                    f"{p.name}: reused_anchors.lora_null_k64 delta_w_frob_sq drift vs step0"
                )
                if "val_nll_256" in r_k and "val_nll_256" in s0_ln:
                    assert abs(float(r_k["val_nll_256"]) - float(s0_ln["val_nll_256"])) <= 1e-6, (
                        f"{p.name}: reused_anchors.lora_null_k64 val_nll_256 drift vs step0"
                    )

            # 3D Exp-B parity & 3E B0 preservation invariants
            assert float(obj["ablation_3d"]["expb_t1_parity_max_diff"]) <= 1e-6, (
                f"{p.name}: ablation_3d expb_t1_parity_max_diff > 1e-6"
            )
            a3e_arms = obj["ablation_3e"]["arms"]
            for ns_arm in ("ns_posthoc_joint", "ns_posthoc_gen_only"):
                assert float(a3e_arms[ns_arm]["b0_preserve_err"]) < 1e-6, (
                    f"{p.name}: ablation_3e.{ns_arm} b0_preserve_err >= 1e-6"
                )
            wd005 = obj["ablation_3e"]["wd005_preservation_check"]
            assert wd005.get("passed") is True and float(wd005["b0_preserve_err"]) < 1e-6, (
                f"{p.name}: ablation_3e wd005_preservation_check failed"
            )
        elif sv == "nullspace_v2_cold_calib_bench_v1":
            ccb = obj.get("cold_calib_bench")
            assert isinstance(ccb, dict) and len(ccb) >= 2, f"{p.name}: missing cold_calib_bench"
            for mk, cb in ccb.items():
                s42_s = float(cb["nullspace_lora_pz_s42_sec"])
                mean_s = float(cb["nullspace_lora_pz_3seed_mean_sec"])
                if "lora_null_k64_cold_calib_sec" in cb:
                    assert abs(float(cb["lora_null_k64_cold_calib_sec"]) / s42_s - float(cb["speedup_vs_lora_null_k64_s42"])) <= 0.01, (
                        f"{p.name}:{mk}: speedup_vs_lora_null_k64_s42 mismatch"
                    )
                    assert abs(float(cb["lora_null_k64_cold_calib_sec"]) / mean_s - float(cb["speedup_vs_lora_null_k64_mean"])) <= 0.05, (
                        f"{p.name}:{mk}: speedup_vs_lora_null_k64_mean mismatch"
                    )
                assert abs(float(cb["lora_null_c128_cold_calib_sec"]) / s42_s - float(cb["speedup_vs_lora_null_c128_s42"])) <= 0.01, (
                    f"{p.name}:{mk}: speedup_vs_lora_null_c128_s42 mismatch"
                )
                assert abs(float(cb["lora_null_c128_cold_calib_sec"]) / mean_s - float(cb["speedup_vs_lora_null_c128_mean"])) <= 0.05, (
                    f"{p.name}:{mk}: speedup_vs_lora_null_c128_mean mismatch"
                )
                pz_b = float(cb["nullspace_lora_pz_file_bytes"])
                assert abs(float(cb["lora_null_c128_file_bytes"]) / pz_b - float(cb["cache_ratio_lora_null_c128_file"])) <= 0.01, (
                    f"{p.name}:{mk}: cache_ratio_lora_null_c128_file mismatch"
                )
                assert abs(float(cb["oplora_k128_file_bytes"]) / pz_b - float(cb["cache_ratio_oplora_k128_file"])) <= 0.01, (
                    f"{p.name}:{mk}: cache_ratio_oplora_k128_file mismatch"
                )
            mb_all = obj.get("microbench_abab") or {}
            assert isinstance(mb_all, dict) and len(mb_all) >= 2, f"{p.name}: missing microbench_abab"
            for mk, mb in mb_all.items():
                assert abs(float(mb["causal_overhead_b_vs_a_pct"]) - (float(mb["causal_ratio_b_over_a"]) - 1.0) * 100.0) <= 1e-3, (
                    f"{p.name}:{mk}: microbench causal_overhead_b_vs_a_pct mismatch"
                )
                assert abs(float(mb["causal_overhead_c_vs_a_pct"]) - (float(mb["causal_ratio_c_over_a"]) - 1.0) * 100.0) <= 1e-3, (
                    f"{p.name}:{mk}: microbench causal_overhead_c_vs_a_pct mismatch"
                )
            ea = obj.get("energy_accounting")
            assert isinstance(ea, dict), f"{p.name}: missing energy_accounting"
            req_ea_pos = (
                "gpu_tdp_cap_w",
                "us_epa_kg_per_kwh",
                "iea_global_kg_per_kwh",
                "cp1_cp2_active_hours",
                "cp3_watchdog_hours",
                "cp3_json_active_hours",
                "cp3_measured_kwh",
                "cp3_mean_w",
                "cp3_peak_w",
                "cp3_peak_temp_c",
                "v2_total_gpu_hours",
                "v110_cuda_hours",
                "v110_mlx_hours",
                "cumulative_rtx5090_hours",
                "ablation_3e_pz_joint_calib_sec",
            )
            req_ea_nonneg = ("cp3_peak_vm_swap_gib", "cp3_peak_sys_swap_gib")
            assert set(ea.keys()) == set(req_ea_pos) | set(req_ea_nonneg), (
                f"{p.name}: energy_accounting key mismatch: {sorted(ea.keys())}"
            )
            for k in req_ea_pos:
                v = float(ea[k])
                assert math.isfinite(v) and v > 0.0, f"{p.name}: energy_accounting.{k} must be > 0, got {v}"
            for k in req_ea_nonneg:
                v = float(ea[k])
                assert math.isfinite(v) and v >= 0.0, f"{p.name}: energy_accounting.{k} must be >= 0, got {v}"
            assert abs(float(ea["cp1_cp2_active_hours"]) + float(ea["cp3_watchdog_hours"]) - float(ea["v2_total_gpu_hours"])) <= 0.01, (
                f"{p.name}: energy_accounting v2_total_gpu_hours sum mismatch"
            )
            assert abs(float(ea["v2_total_gpu_hours"]) + float(ea["v110_cuda_hours"]) - float(ea["cumulative_rtx5090_hours"])) <= 0.01, (
                f"{p.name}: energy_accounting cumulative_rtx5090_hours sum mismatch"
            )
            abl_p = results_dir / "v2_ablations_3a_3e_qwen25_7b.json"
            if require_v2 or abl_p.is_file():
                abl_3e_sec = float(_load_strict_json(abl_p)["ablation_3e"]["arms"]["ns_posthoc_joint"]["pz_calib_sec"])
                assert abs(float(ea["ablation_3e_pz_joint_calib_sec"]) - abl_3e_sec) <= 1e-6, (
                    f"{p.name}: energy_accounting ablation_3e_pz_joint_calib_sec drift vs v2_ablations"
                )
        else:
            raise AssertionError(f"Unknown v2 schema_version in {p.name}: {sv!r}")
        verified_names.append(p.name)
    return {"ok": True, "v2_files_verified": verified_names, "count": len(verified_names)}


def _verify_run_slug(
    slug: str,
    *,
    results_dir: Path,
    repo_root: Path,
    holdout_idx: HoldoutIndex,
    cache_shas: dict[str, str],
    adapter_roots: list[Path],
    require_all_adapters: bool,
) -> tuple[dict[str, Any], int, bool]:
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
        assert _is_hex64(val), f"{slug}: invalid {field_name}={val!r}"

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

    rep = {
        "ok": True,
        "generation": state.generation,
        "provenance_checked": len(prov),
        "new_holdout_wins_checked": wins_checked,
        "tier2_audit_ok": tier2_ok,
    }
    return rep, len(prov), tier2_ok


def verify_all(
    results_dir: Path,
    *,
    repo_root: Path,
    with_adapters: list[Path] | None = None,
    require_data: bool = False,
    require_all_adapters: bool = False,
    require_v2: bool = False,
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

    probes_verified = _verify_cross_dist_probes(results_dir)
    _verify_shootout_json(results_dir, repo_root, have_manifest=decontam_checked)
    sft_summary = _verify_sft_multiseed(results_dir)
    exp_a_summary = _verify_exp_a_baselines(results_dir)
    exp_b_summary = _verify_exp_b_continual(results_dir)
    v2_summary = _verify_v2_artifacts(results_dir, require_v2=require_v2)

    slugs = tuple(selected_runs) if selected_runs else RUN_SLUGS
    for s in slugs:
        if s not in RUN_SLUGS:
            raise ValueError(f"Unknown run slug {s!r}; valid: {RUN_SLUGS}")

    run_reports: dict[str, Any] = {}
    total_prov = 0
    tier2_verified_count = 0

    for slug in slugs:
        rep, n_prov, t2_ok = _verify_run_slug(
            slug,
            results_dir=results_dir,
            repo_root=repo_root,
            holdout_idx=holdout_idx,
            cache_shas=cache_shas,
            adapter_roots=adapter_roots,
            require_all_adapters=require_all_adapters,
        )
        run_reports[slug] = rep
        total_prov += n_prov
        if t2_ok:
            tier2_verified_count += 1

    if adapter_roots and tier2_verified_count == 0:
        raise FileNotFoundError(f"No matching run adapter directories found under {adapter_roots}")

    return {
        "ok": True,
        "code_sha256_checked": code_checked,
        "bijection_95e5d26_verified": bij_checked,
        "runs_verified": len(run_reports),
        "total_provenance_verified": total_prov,
        "cross_dist_probes_verified": probes_verified,
        "sft_multiseed_verified": sft_summary["ok"],
        "sft_multiseed_size_bytes": sft_summary["size_bytes"],
        "exp_a_baselines_verified": exp_a_summary["ok"],
        "exp_a_baselines_size_bytes": exp_a_summary["size_bytes"],
        "exp_b_continual_verified": exp_b_summary["ok"],
        "exp_b_continual_size_bytes": exp_b_summary["size_bytes"],
        "v2_artifacts_verified": v2_summary["v2_files_verified"],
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
    ap.add_argument("--require-v2", action="store_true", help="Fail unless all 9 canonical v2.0.0 results/v2_*.json artifacts exist and verify")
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
        require_v2=args.require_v2,
        selected_runs=selected,
    )
    print(json.dumps(res, indent=2, allow_nan=False))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
