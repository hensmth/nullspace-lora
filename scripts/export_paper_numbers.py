"""Offline pure-stdlib exporter for NullSpace-LoRA v2.0.0 paper numbers & cold-calib benchmark JSON.

Generates:
  1. `results/v2_cold_calib_bench.json` (schema `nullspace_v2_cold_calib_bench_v1`, 0 host paths)
  2. `paper/generated_numbers.tex` (strictly alpha-only LaTeX macros `\\[A-Za-z]+`)

With `--check`, verifies byte-exact idempotency of both files and scans `paper/**/*.tex`
(excluding `paper/build/` and `%`-comments) against the FP-free stale-number denylist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

if str(_REPO_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
MACRO_NAME_RE = re.compile(r"^[A-Za-z]+$")

# Exact measured safetensors cache footprints on disk (bytes) from frozen RTX 5090 calibration runs.
MEASURED_CACHE_BYTES: dict[str, dict[str, int]] = {
    "qwen25_7b": {
        "nullspace_lora_pz_raw_bytes": 196 * 32 * 32 * 4,
        "nullspace_lora_pz_file_bytes": 821_696,
        "lora_null_k64_file_bytes": 106_440_976,
        "lora_null_c128_file_bytes": 106_440_976,
        "oplora_k128_file_bytes": 1_291_888_152,
    },
    "llama31_8b": {
        "nullspace_lora_pz_raw_bytes": 224 * 32 * 32 * 4,
        "nullspace_lora_pz_file_bytes": 939_088,
        "lora_null_c128_file_bytes": 109_063_928,
        "oplora_k128_file_bytes": 1_342_225_984,
    },
}

# Exact measured hardware energy & wall-clock accounting from frozen RTX 5090 & M5 Max logs.
MEASURED_ENERGY_ACCOUNTING: dict[str, float] = {
    "gpu_tdp_cap_w": 402.5,
    "us_epa_kg_per_kwh": 0.40,
    "iea_global_kg_per_kwh": 0.48,
    "cp1_cp2_active_hours": 15.84,
    "cp3_watchdog_hours": 21.222,
    "cp3_json_active_hours": 18.433,
    "cp3_measured_kwh": 7.252,
    "cp3_mean_w": 341.7,
    "cp3_peak_w": 418.8,
    "cp3_peak_temp_c": 73.0,
    "cp3_peak_vm_swap_gib": 0.0,
    "cp3_peak_sys_swap_gib": 0.004,
    "v2_total_gpu_hours": 37.062,
    "v110_cuda_hours": 15.77,
    "v110_mlx_hours": 15.92,
    "cumulative_rtx5090_hours": 52.832,
    "ablation_3e_pz_joint_calib_sec": 8.01,
}

_UNIT_SEP = r"(?:\s|~|\\,|\\(?:text|mathrm)\{|\}\{)*"

# FP-free stale-number denylist split by target scope.
PAPER_TEX_ONLY_DENYLIST: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "raw_sci_notation_tex",
        re.compile(r"(?<!\\)\b\d+(?:\.\d+)?(?:\\(?:text|mathrm)\{)?[eE][+-]\d+\b"),
    ),
    (
        "stale_llama_grpo_lr_5e5",
        re.compile(r"5\.0\s*\{?\\times\}?\s*10\^\{-5\}\$?(?:\s|~)+Llama"),
    ),
)

GLOBAL_STALE_DENYLIST: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale_1058_total", re.compile(r"(?<![\d,])1,?058\.(?:65|7)(?!\d)")),
    ("stale_150x_calib", re.compile(r"(?<![\d,])150(?:\s|~|\\,)*(?:[×x](?![A-Za-z0-9])|\\times\b)")),
    ("stale_lean_7p28_7p41", re.compile(r"7\.28[×x]|7\.41[×x]")),
    ("stale_kib_803_918", re.compile(r"(?<![\d.])(?:803|802\.3|918)" + _UNIT_SEP + r"KiB\b")),
    ("stale_mib_178", re.compile(r"(?<![\d.])178" + _UNIT_SEP + r"MiB\b")),
    ("stale_gib_1p28", re.compile(r"(?<![\d.])1\.28" + _UNIT_SEP + r"GiB\b")),
    ("stale_3p32s", re.compile(r"(?<![\d.])3\.32(?:\s|~|\\,)*s\b")),
    (
        "stale_corrupted_pairs",
        re.compile(
            r"(?:0?\.0317(?!\d).{0,20}0?\.1491|0?\.1491.{0,20}0?\.1262"
            r"|0?\.0275.{0,20}0?\.1392|0?\.1392.{0,20}0?\.1009)"
        ),
    ),
    (
        "stale_148_165s",
        re.compile(
            r"(?:~|\\sim|\\approx)\s*(?:148|165)(?:\s*(?:--|–|-)\s*165)?(?:\s|~|\\,)*s\b"
            r"|\b148\s*(?:--|–|-)\s*165(?:\s|~|\\,)*s\b"
        ),
    ),
    (
        "stale_bib_authors",
        re.compile(
            r"wei2025"
            r"oplora|tang2025"
            r"loranull|Wei,\s*Yuhang|Dong,\s*Yongqi|Wang,\s*Jiaming"
            r"|\b(?:Y\.[\s~]*Wei|Y\.[\s~]*Dong|J\.[\s~]*Wang)\b"
        ),
    ),
    (
        "stale_t4_gsm8k",
        re.compile(r"T4(?:\s|~)+GSM8K|PII\s*\$?(?:->|→|\\to)\$?\s*GSM8K"),
    ),
    (
        "stale_llama_sha",
        re.compile(r"a28561923482b90c6bc3d841" + r"c004917226d27d60"),
    ),
    (
        "stale_38p8x",
        re.compile(r"(?<![\d.])38\.8(?:\s|~|\\,)*(?:[×x](?![A-Za-z0-9])|\{?\\times\}?\b)"),
    ),
    (
        "stale_6p15e5",
        re.compile(r"(?<![\d.])6\.15e-5\b"),
    ),
    (
        "stale_grpo_rounded_means",
        re.compile(r"(?<![\d.])0\.00(?:314|639)(?!\d)"),
    ),
    (
        "stale_cov_ratio_1120_830",
        re.compile(r"(?<![\d.,])(?:1(?:\{,\}|,)?120\.2|830\.3)(?!\d)"),
    ),
)

# Backward-compatible union alias for tests & external callers.
STALE_DENYLIST: tuple[tuple[str, re.Pattern[str]], ...] = GLOBAL_STALE_DENYLIST + PAPER_TEX_ONLY_DENYLIST


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln, parse_constant=_reject_nonfinite)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / float(len(xs))


def _sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / float(len(xs) - 1))


def _strip_tex_comments(text: str) -> str:
    """Strip unescaped LaTeX `%` line comments while preserving `\\%`."""
    out_lines: list[str] = []
    for ln in text.splitlines():
        i = 0
        cut = len(ln)
        while i < len(ln):
            if ln[i] == "\\":
                i += 2
                continue
            if ln[i] == "%":
                cut = i
                break
            i += 1
        out_lines.append(ln[:cut])
    return "\n".join(out_lines)


def _sci_tex(x: float, d: int = 2) -> str:
    """Format a float as LaTeX `\\ensuremath{m{\\times}10^{e}}` (safe in text & math)."""
    if x == 0.0:
        return "0"
    mant, exp = f"{x:.{d}e}".split("e")
    return rf"\ensuremath{{{mant}{{\times}}10^{{{int(exp)}}}}}"


def check_stale_denylist(paper_dir: Path, repo_root: Path | None = None) -> list[str]:
    """Scan paper sources (and optional repo docs/SVGs) against the split stale-number denylist."""
    hits: list[str] = []
    base = (repo_root if repo_root is not None else paper_dir).resolve()

    def _scan(fp: Path, rules: tuple[tuple[str, re.Pattern[str]], ...], *, strip_tex: bool) -> None:
        raw = fp.read_text(encoding="utf-8")
        cleaned = _strip_tex_comments(raw) if strip_tex else raw
        rel = fp.resolve().relative_to(base).as_posix()
        for rule_name, pat in rules:
            for m in pat.finditer(cleaned):
                hits.append(f"{rel}: [{rule_name}] matched {m.group(0)!r}")

    if paper_dir.is_dir():
        for ext, strip_tex, rules in (
            ("*.tex", True, GLOBAL_STALE_DENYLIST + PAPER_TEX_ONLY_DENYLIST),
            ("*.bbl", True, GLOBAL_STALE_DENYLIST),
            ("*.bib", False, GLOBAL_STALE_DENYLIST),
        ):
            for fp in sorted(paper_dir.rglob(ext)):
                if "build" in fp.relative_to(paper_dir).parts:
                    continue
                _scan(fp, rules, strip_tex=strip_tex)

    if repo_root is not None:
        for rel_doc in ("README.md", "PAPER.md", "MODEL_CARD.md", "results/README.md", "NOTICE"):
            fp = repo_root / rel_doc
            if fp.is_file():
                _scan(fp, GLOBAL_STALE_DENYLIST, strip_tex=False)
        assets_dir = repo_root / "assets"
        if assets_dir.is_dir():
            for fp in sorted(assets_dir.glob("*.svg")):
                _scan(fp, GLOBAL_STALE_DENYLIST, strip_tex=False)

    return hits


def build_cold_calib_bench_payload(results_dir: Path) -> dict[str, Any]:
    """Assemble canonical `results/v2_cold_calib_bench.json` strictly from committed `results/` JSONs."""
    sft_q = _load_json(results_dir / "v2_sft_qwen25_7b.json")
    sft_l = _load_json(results_dir / "v2_sft_llama31_8b.json")
    grpo_q = _load_json(results_dir / "v2_rlvr_grpo_qwen25_7b.json")
    grpo_l = _load_json(results_dir / "v2_rlvr_grpo_llama31_8b.json")
    abl = _load_json(results_dir / "v2_ablations_3a_3e_qwen25_7b.json")

    arm_f_p = _REPO_ROOT / "nullspace_lora" / "arm_f.py"
    arm_f_sha = hashlib.sha256(arm_f_p.read_bytes()).hexdigest()
    arm_f_loc = len(arm_f_p.read_text(encoding="utf-8").splitlines())
    assert arm_f_sha == EXPECTED_ARM_F_V2_SHA256 and arm_f_loc == 186

    q_pz_s42 = float(sft_q["seeds"]["s42"]["nullspace_lora_fast"]["cold_calib_sec"])
    q_pz_3s = _mean([float(sft_q["seeds"][sk]["nullspace_lora_fast"]["cold_calib_sec"]) for sk in ("s42", "s137", "s2026")])
    l_pz_s42 = float(sft_l["seeds"]["s42"]["nullspace_lora_fast"]["cold_calib_sec"])
    l_pz_3s = _mean([float(sft_l["seeds"][sk]["nullspace_lora_fast"]["cold_calib_sec"]) for sk in ("s42", "s137", "s2026")])

    q_cb = dict(sft_q["meta"]["cold_calib_bench"])
    l_cb = dict(sft_l["meta"]["cold_calib_bench"])

    def _slim_microbench(mb: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in mb.items() if k != "records"}

    q_bytes = MEASURED_CACHE_BYTES["qwen25_7b"]
    l_bytes = MEASURED_CACHE_BYTES["llama31_8b"]

    cp3_json_sec = sum(
        float(d.get("meta", {}).get("total_gpu_sec") or d.get("meta", {}).get("wall_sec") or 0.0)
        for d in (grpo_q, grpo_l, abl)
    )
    energy_accounting = dict(MEASURED_ENERGY_ACCOUNTING)
    energy_accounting["cp3_json_active_hours"] = round(cp3_json_sec / 3600.0, 3)
    energy_accounting["ablation_3e_pz_joint_calib_sec"] = float(
        abl["ablation_3e"]["arms"]["ns_posthoc_joint"]["pz_calib_sec"]
    )

    return {
        "schema_version": "nullspace_v2_cold_calib_bench_v1",
        "status": "complete",
        "meta": {
            "arm_f_sha256": arm_f_sha,
            "arm_f_loc": arm_f_loc,
            "bundle_sha256": sft_q["meta"]["bundle_sha256"],
            "hardware": "NVIDIA GeForce RTX 5090 (32 GiB GDDR7, 402.5W cap, Dense BF16)",
        },
        "cold_calib_bench": {
            "qwen25_7b": {
                "nullspace_lora_pz_s42_sec": round(q_pz_s42, 2),
                "nullspace_lora_pz_3seed_mean_sec": round(q_pz_3s, 2),
                **q_cb,
                **q_bytes,
                "speedup_vs_lora_null_k64_s42": round(float(q_cb["lora_null_k64_cold_calib_sec"]) / q_pz_s42, 2),
                "speedup_vs_lora_null_k64_mean": round(float(q_cb["lora_null_k64_cold_calib_sec"]) / q_pz_3s, 2),
                "speedup_vs_lora_null_c128_s42": round(float(q_cb["lora_null_c128_cold_calib_sec"]) / q_pz_s42, 2),
                "speedup_vs_lora_null_c128_mean": round(float(q_cb["lora_null_c128_cold_calib_sec"]) / q_pz_3s, 2),
                "cache_ratio_lora_null_c128_file": round(q_bytes["lora_null_c128_file_bytes"] / q_bytes["nullspace_lora_pz_file_bytes"], 2),
                "cache_ratio_oplora_k128_file": round(q_bytes["oplora_k128_file_bytes"] / q_bytes["nullspace_lora_pz_file_bytes"], 2),
            },
            "llama31_8b": {
                "nullspace_lora_pz_s42_sec": round(l_pz_s42, 2),
                "nullspace_lora_pz_3seed_mean_sec": round(l_pz_3s, 2),
                **l_cb,
                **l_bytes,
                "speedup_vs_lora_null_c128_s42": round(float(l_cb["lora_null_c128_cold_calib_sec"]) / l_pz_s42, 2),
                "speedup_vs_lora_null_c128_mean": round(float(l_cb["lora_null_c128_cold_calib_sec"]) / l_pz_3s, 2),
                "cache_ratio_lora_null_c128_file": round(l_bytes["lora_null_c128_file_bytes"] / l_bytes["nullspace_lora_pz_file_bytes"], 2),
                "cache_ratio_oplora_k128_file": round(l_bytes["oplora_k128_file_bytes"] / l_bytes["nullspace_lora_pz_file_bytes"], 2),
            },
        },
        "microbench_abab": {
            "qwen25_7b": _slim_microbench(grpo_q["microbench_abab"]),
            "llama31_8b": _slim_microbench(grpo_l["microbench_abab"]),
        },
        "energy_accounting": energy_accounting,
    }


def _lean_m4_norm_ratio(results_dir: Path, full_slug: str, noaf_slug: str) -> tuple[float, float, float, float]:
    """Compute Lean 4.36 M4 raw and ||Delta B||^2-normalized KL ratios filtering `not m.get('micro_skipped')`."""
    out: dict[str, tuple[float, float]] = {}
    for slug in (full_slug, noaf_slug):
        rows = _load_jsonl(results_dir / slug / "ledger.jsonl")
        rds = sorted([r for r in rows if r.get("event") == "round_complete"], key=lambda r: int(r["round_index"]))
        active_m = [m for rd in rds for m in rd["micro_iters"] if not m.get("micro_skipped")]
        b_l2 = float(active_m[-1]["total_b_l2"])
        ar = rds[-1]["anchor_retention"]
        kl = float(ar["anchor_kl_vs_gen0"]) if "anchor_kl_vs_gen0" in ar else _mean([float(x) for x in ar["per_anchor_kl"]])
        out[slug] = (kl, b_l2 * b_l2)
    kf, bf2 = out[full_slug]
    kn, bn2 = out[noaf_slug]
    return kf, kn, kn / kf, (kn / bn2) / (kf / bf2)


def compute_all_macros(results_dir: Path, cold_payload: dict[str, Any]) -> dict[str, str]:
    """Compute every alpha-only LaTeX macro strictly from committed `results/` artifacts."""
    sft_q = _load_json(results_dir / "v2_sft_qwen25_7b.json")
    sft_l = _load_json(results_dir / "v2_sft_llama31_8b.json")
    cont_q = _load_json(results_dir / "v2_continual_qwen25_7b.json")
    cont_l = _load_json(results_dir / "v2_continual_llama31_8b.json")
    grpo_q = _load_json(results_dir / "v2_rlvr_grpo_qwen25_7b.json")
    grpo_l = _load_json(results_dir / "v2_rlvr_grpo_llama31_8b.json")
    abl = _load_json(results_dir / "v2_ablations_3a_3e_qwen25_7b.json")
    sft_v1 = _load_json(results_dir / "sft_multiseed_qwen25_7b.json")
    base_v1 = _load_json(results_dir / "sft_baselines_qwen25_7b.json")
    expb_v1 = _load_json(results_dir / "continual_4task_qwen25_7b.json")

    m: dict[str, str] = {}

    def put(name: str, val: str) -> None:
        assert MACRO_NAME_RE.fullmatch(name), f"Invalid non-alpha LaTeX macro name: {name!r}"
        assert name not in m, f"Duplicate macro name: {name!r}"
        m[name] = val

    # 1. Systems & Calibration (Table 1) — compute speedups directly from raw unrounded floats
    cq = cold_payload["cold_calib_bench"]["qwen25_7b"]
    cl = cold_payload["cold_calib_bench"]["llama31_8b"]
    mbq = cold_payload["microbench_abab"]["qwen25_7b"]
    mbl = cold_payload["microbench_abab"]["llama31_8b"]
    ea = cold_payload["energy_accounting"]

    q_pz_s42_raw = float(sft_q["seeds"]["s42"]["nullspace_lora_fast"]["cold_calib_sec"])
    q_pz_3s_raw = _mean([float(sft_q["seeds"][sk]["nullspace_lora_fast"]["cold_calib_sec"]) for sk in ("s42", "s137", "s2026")])
    l_pz_s42_raw = float(sft_l["seeds"]["s42"]["nullspace_lora_fast"]["cold_calib_sec"])
    l_pz_3s_raw = _mean([float(sft_l["seeds"][sk]["nullspace_lora_fast"]["cold_calib_sec"]) for sk in ("s42", "s137", "s2026")])

    def _oplora_sft_oh_pct(d: dict[str, Any]) -> float:
        op_vals: list[float] = []
        ld_vals: list[float] = []
        for sk in ("s42", "s137", "s2026"):
            op_s = d["seeds"][sk]["oplora"].get("step_sec_median")
            ld_s = d["seeds"][sk]["lori_d"].get("step_sec_median")
            if op_s is not None and ld_s is not None:
                op_vals.append(float(op_s))
                ld_vals.append(float(ld_s))
        return (_mean(op_vals) / _mean(ld_vals) - 1.0) * 100.0

    put("SysArmFLoc", "186")
    put("SysQwenPzSec", f"{q_pz_s42_raw:.2f}")
    put("SysQwenPzMeanSec", f"{q_pz_3s_raw:.2f}")
    put("SysQwenLnKSixFourSec", f"{float(cq['lora_null_k64_cold_calib_sec']):.2f}")
    put("SysQwenLnCOneTwoEightSec", f"{float(cq['lora_null_c128_cold_calib_sec']):.2f}")
    put("SysQwenOploraSec", f"{float(cq['oplora_k128_cold_calib_sec']):.2f}")
    put("SysQwenSpeedupLnK", f"{float(cq['lora_null_k64_cold_calib_sec']) / q_pz_s42_raw:.1f}")
    put("SysQwenSpeedupLnC", f"{float(cq['lora_null_c128_cold_calib_sec']) / q_pz_s42_raw:.1f}")
    put("SysQwenSpeedupLnCMean", f"{float(cq['lora_null_c128_cold_calib_sec']) / q_pz_3s_raw:.1f}")
    put("SysQwenPzRawKiB", f"{cq['nullspace_lora_pz_raw_bytes'] / 1024.0:.1f}")
    put("SysQwenPzFileKiB", f"{cq['nullspace_lora_pz_file_bytes'] / 1024.0:.2f}")
    put("SysQwenLnFileMiB", f"{cq['lora_null_c128_file_bytes'] / (1024.0 ** 2):.2f}")
    put("SysQwenOploraFileMiB", f"{cq['oplora_k128_file_bytes'] / (1024.0 ** 2):.2f}")
    put("SysQwenOploraFileGiB", f"{cq['oplora_k128_file_bytes'] / (1024.0 ** 3):.2f}")
    put("SysQwenOploraSftOhPct", f"{_oplora_sft_oh_pct(sft_q):.1f}")
    put("SysQwenCacheRatioLn", f"{cq['cache_ratio_lora_null_c128_file']:.1f}")
    put("SysQwenCacheRatioOp", f"{cq['cache_ratio_oplora_k128_file']:.1f}")
    put("SysQwenMicroCausalPct", f"{mbq['causal_overhead_b_vs_a_pct']:.2f}")
    put("SysQwenMicroCausalMs", f"{round(float(mbq['median_opt_proj_ms']['B']) - float(mbq['median_opt_proj_ms']['A']), 3):.2f}")
    put("SysQwenMicroRefCausalMs", f"{round(float(mbq['median_opt_proj_ms']['C']) - float(mbq['median_opt_proj_ms']['A']), 3):.2f}")
    put("SysQwenMicroDirectPct", f"{mbq['direct_arm_f_overhead_pct']:.2f}")
    put("SysQwenMicroDirectMs", f"{mbq['direct_arm_f_fast_ms']:.2f}")
    put("SysQwenMicroRefMs", f"{mbq['direct_arm_f_ref_ms']:.2f}")
    put("SysQwenMicroRefPct", f"{mbq['causal_overhead_c_vs_a_pct']:.2f}")

    put("SysLlamaPzSec", f"{l_pz_s42_raw:.2f}")
    put("SysLlamaPzMeanSec", f"{l_pz_3s_raw:.2f}")
    put("SysLlamaLnCOneTwoEightSec", f"{float(cl['lora_null_c128_cold_calib_sec']):.2f}")
    put("SysLlamaOploraSec", f"{float(cl['oplora_k128_cold_calib_sec']):.2f}")
    put("SysLlamaSpeedupLnC", f"{float(cl['lora_null_c128_cold_calib_sec']) / l_pz_s42_raw:.1f}")
    put("SysLlamaSpeedupLnCMean", f"{float(cl['lora_null_c128_cold_calib_sec']) / l_pz_3s_raw:.1f}")
    put("SysLlamaPzRawKiB", f"{cl['nullspace_lora_pz_raw_bytes'] / 1024.0:.1f}")
    put("SysLlamaPzFileKiB", f"{cl['nullspace_lora_pz_file_bytes'] / 1024.0:.2f}")
    put("SysLlamaLnFileMiB", f"{cl['lora_null_c128_file_bytes'] / (1024.0 ** 2):.2f}")
    put("SysLlamaOploraFileMiB", f"{cl['oplora_k128_file_bytes'] / (1024.0 ** 2):.2f}")
    put("SysLlamaOploraFileGiB", f"{cl['oplora_k128_file_bytes'] / (1024.0 ** 3):.2f}")
    put("SysLlamaOploraSftOhPct", f"{_oplora_sft_oh_pct(sft_l):.1f}")
    put("SysLlamaCacheRatioLn", f"{cl['cache_ratio_lora_null_c128_file']:.1f}")
    put("SysLlamaCacheRatioOp", f"{cl['cache_ratio_oplora_k128_file']:.1f}")
    put("SysLlamaMicroCausalPct", f"{mbl['causal_overhead_b_vs_a_pct']:.2f}")
    put("SysLlamaMicroCausalMs", f"{round(float(mbl['median_opt_proj_ms']['B']) - float(mbl['median_opt_proj_ms']['A']), 3):.2f}")
    put("SysLlamaMicroRefCausalMs", f"{round(float(mbl['median_opt_proj_ms']['C']) - float(mbl['median_opt_proj_ms']['A']), 3):.2f}")
    put("SysLlamaMicroDirectPct", f"{mbl['direct_arm_f_overhead_pct']:.2f}")
    put("SysLlamaMicroDirectMs", f"{mbl['direct_arm_f_fast_ms']:.2f}")
    put("SysLlamaMicroRefMs", f"{mbl['direct_arm_f_ref_ms']:.2f}")
    put("SysLlamaMicroRefPct", f"{mbl['causal_overhead_c_vs_a_pct']:.2f}")

    # 2. Theorem 1 Arcsin Law (s42 + full 6-seed stats; unified delta = (pred - emp) / emp)
    q_ns42 = sft_q["seeds"]["s42"]["nullspace_lora_fast"]
    l_ns42 = sft_l["seeds"]["s42"]["nullspace_lora_fast"]
    q_emp = float(q_ns42["step1_raw_adamw_leak"])
    q_pred = float(q_ns42["arcsin_theory"]["frob_leak_wt"])
    l_emp = float(l_ns42["step1_raw_adamw_leak"])
    l_pred = float(l_ns42["arcsin_theory"]["frob_leak_wt"])
    haar_l = float(q_ns42["arcsin_theory"]["universal_haar_k12_r32"])
    put("TheoryHaarUniversal", f"{haar_l * 100.0:.2f}")
    put("TheoryHaarEnergyPct", f"{(haar_l ** 2) * 100.0:.2f}")
    put("TheoryQwenEmpPct", f"{q_emp * 100.0:.2f}")
    put("TheoryQwenPredPct", f"{q_pred * 100.0:.2f}")
    put("TheoryQwenRelErrPct", f"{(q_pred - q_emp) / q_emp * 100.0:+.2f}")
    put("TheoryQwenAbsRelErrPct", f"{abs(q_pred - q_emp) / q_emp * 100.0:.2f}")
    put("TheoryLlamaEmpPct", f"{l_emp * 100.0:.2f}")
    put("TheoryLlamaPredPct", f"{l_pred * 100.0:.2f}")
    put("TheoryLlamaRelErrPct", f"{(l_pred - l_emp) / l_emp * 100.0:+.2f}")
    put("TheoryLlamaAbsRelErrPct", f"{abs(l_pred - l_emp) / l_emp * 100.0:.2f}")
    put("TheoryQwenCumLeak", _sci_tex(float(q_ns42["cum_leak"]), 2))
    put("TheoryLlamaCumLeak", _sci_tex(float(l_ns42["cum_leak"]), 2))

    all_e: list[float] = []
    all_p: list[float] = []
    all_h: list[float] = []
    for m_tag, d in (("Qwen", sft_q), ("Llama", sft_l)):
        emps = [float(d["seeds"][sk]["nullspace_lora_fast"]["step1_raw_adamw_leak"]) for sk in ("s42", "s137", "s2026")]
        preds = [float(d["seeds"][sk]["nullspace_lora_fast"]["arcsin_theory"]["frob_leak_wt"]) for sk in ("s42", "s137", "s2026")]
        haars = [float(d["seeds"][sk]["nullspace_lora_fast"]["arcsin_theory"]["universal_haar_k12_r32"]) for sk in ("s42", "s137", "s2026")]
        max_rel = max(abs(p - e) / e for p, e in zip(preds, emps, strict=True))
        put(f"Theory{m_tag}SixSeedEmpPct", f"{_mean(emps) * 100.0:.2f}")
        put(f"Theory{m_tag}SixSeedPredPct", f"{_mean(preds) * 100.0:.2f}")
        put(f"Theory{m_tag}SixSeedMaxRelErrPct", f"{max_rel * 100.0:.2f}")
        all_e.extend(emps)
        all_p.extend(preds)
        all_h.extend(haars)
    mae_pred_6 = _mean([abs(p - e) for p, e in zip(all_p, all_e, strict=True)])
    mae_haar_6 = _mean([abs(h - e) for h, e in zip(all_h, all_e, strict=True)])
    put("TheorySixSeedHaarGainRatio", f"{mae_haar_6 / mae_pred_6:.2f}")

    # 3. Step 1A SFT S=3 (Table 2 Top)
    arm_tag_sft = {
        "unconstrained_ab": "UnconstAb",
        "lori_d": "LoriD",
        "oplora": "Oplora",
        "lori_s": "LoriS",
        "lora_null_fullrank": "LoraNull",
        "nullspace_lora_fast": "NullSpace",
    }
    for m_tag, d in (("Qwen", sft_q), ("Llama", sft_l)):
        b0 = d["base_t0"]
        put(f"SThree{m_tag}BaseSql", f"{float(b0['vllm']['sql_ex_100']['ex_acc']) * 100.0:.1f}")
        put(f"SThree{m_tag}BaseIfeval", f"{float(b0['vllm']['ifeval_541']['prompt_level_strict']) * 100.0:.1f}")
        put(f"SThree{m_tag}BaseMmlu", f"{float(b0['mmlu_570']['acc']) * 100.0:.1f}")
        put(f"SThree{m_tag}BaseTqa", f"{float(b0['tqa_817']['mc1_acc']) * 100.0:.1f}")

        kl_by_arm: dict[str, float] = {}
        for arm, atag in arm_tag_sft.items():
            rs = [d["seeds"][sk][arm] for sk in ("s42", "s137", "s2026")]
            kl256 = _mean([float(r["kl_256"]["kl_256_mean"]) for r in rs])
            fw = _mean([float(r["kl_256"]["anchor_heldout_128"]["kl_mean"]) for r in rs])
            std = _mean([float(r["kl_256"]["ood_stdlib_64"]["kl_mean"]) for r in rs])
            gsm = _mean([float(r["kl_256"]["ood_gsm8k_64"]["kl_mean"]) for r in rs])
            sql = _mean([float(r["vllm"]["sql_ex_100"]["ex_acc"]) for r in rs]) * 100.0
            ife = _mean([float(r["vllm"]["ifeval_541"]["prompt_level_strict"]) for r in rs]) * 100.0
            mmlu = _mean([float(r["mmlu_570"]["acc"]) for r in rs]) * 100.0
            tqa = _mean([float(r["tqa_817"]["mc1_acc"]) for r in rs]) * 100.0
            dw2 = _mean([float(r["delta_w_frob_sq"]) for r in rs])
            st_meds = [float(r["step_sec_median"]) for r in rs if r.get("step_sec_median") is not None]
            kl_by_arm[arm] = kl256

            put(f"SThree{m_tag}{atag}Kl", f"{kl256:.4f}")
            put(f"SThree{m_tag}{atag}FwKl", f"{fw:.4f}")
            put(f"SThree{m_tag}{atag}StdKl", f"{std:.4f}")
            put(f"SThree{m_tag}{atag}GsmKl", f"{gsm:.4f}")
            put(f"SThree{m_tag}{atag}Sql", f"{sql:.1f}")
            put(f"SThree{m_tag}{atag}Ifeval", f"{ife:.1f}")
            put(f"SThree{m_tag}{atag}Mmlu", f"{mmlu:.1f}")
            put(f"SThree{m_tag}{atag}Tqa", f"{tqa:.1f}")
            put(f"SThree{m_tag}{atag}DwSq", f"{dw2:.1f}")
            put(f"SThree{m_tag}{atag}StdPerDw", f"{float(d['stats']['arm_summary'][arm]['stdlib_kl_per_dw2_mean']) * 1e5:.2f}")
            if st_meds:
                put(f"SThree{m_tag}{atag}StepSec", f"{_mean(st_meds):.3f}")

        put(f"SThree{m_tag}NsVsLoridRatio", f"{kl_by_arm['lori_d'] / kl_by_arm['nullspace_lora_fast']:.2f}")
        put(f"SThree{m_tag}NsVsOploraRatio", f"{kl_by_arm['oplora'] / kl_by_arm['nullspace_lora_fast']:.2f}")
        # NS-advantage Holm-adjusted p-value range in family F1a (m=5)
        holm_f1a = d["stats"]["f1a_kl_m5"]["holm"]
        ns_adv_keys = (
            ("lori_d_vs_ns", "unconstrained_ab_vs_ns", "oplora_vs_ns", "lori_s_vs_ns")
            if m_tag == "Qwen"
            else ("lori_d_vs_ns", "unconstrained_ab_vs_ns", "oplora_vs_ns")
        )
        ns_adv_ps = [float(holm_f1a[k]["p_holm"]) for k in ns_adv_keys]
        put(f"SThree{m_tag}HolmPMin", f"{min(ns_adv_ps):.4f}")
        put(f"SThree{m_tag}HolmPMax", f"{max(ns_adv_ps):.4f}")
        # Unseen seeds s137+s2026 KL ratio
        ns_u = _mean([float(d["seeds"][sk]["nullspace_lora_fast"]["kl_256"]["kl_256_mean"]) for sk in ("s137", "s2026")])
        ld_u = _mean([float(d["seeds"][sk]["lori_d"]["kl_256"]["kl_256_mean"]) for sk in ("s137", "s2026")])
        put(f"UnseenSTwo{m_tag}SftRatio", f"{ld_u / ns_u:.2f}")

    # 4. Step 1B Continual 4-Task S=2 (Table 2 Bottom)
    arm_tag_cont = {
        "lori_d": "LoriD",
        "nullspace_lora_fast": "NullSpace",
        "lora_null_fullrank": "LoraNull",
        "oplora": "Oplora",
        "lori_s": "LoriS",
        "o_lora": "OLora",
    }
    for m_tag, d in (("Qwen", cont_q), ("Llama", cont_l)):
        auc_by_arm: dict[str, float] = {}
        for arm, atag in arm_tag_cont.items():
            rs = [d["seeds"][sk][arm] for sk in ("s42", "s137")]
            auc = _mean([float(r["auc_kl"]) for r in rs])
            t4kl = _mean([float(r["t4_eval"]["kl_256"]["kl_256_mean"]) for r in rs])
            avgt = _mean([float(r["avg_task_t4"]) for r in rs]) * 100.0
            avgg = _mean([float(r["avg_general_t4"]) for r in rs]) * 100.0
            bwt_sql = _mean([float(r["bwt_t1_sql"]) for r in rs]) * 100.0
            bwt_mbpp = _mean([float(r["bwt_t2_mbpp"]) for r in rs]) * 100.0
            dw2 = _mean([float(r["t4_eval"]["delta_w_frob_sq"]) for r in rs])
            mmlu = _mean([float(r["t4_eval"]["mmlu_570"]["acc"]) for r in rs]) * 100.0
            ife = _mean([float(r["t4_eval"]["vllm"]["ifeval_541"]["prompt_level_strict"]) for r in rs]) * 100.0
            auc_by_arm[arm] = auc

            put(f"STwo{m_tag}{atag}AucKl", f"{auc:.4f}")
            put(f"STwo{m_tag}{atag}TFourKl", f"{t4kl:.4f}")
            put(f"STwo{m_tag}{atag}AvgTask", f"{avgt:.2f}")
            put(f"STwo{m_tag}{atag}AvgGen", f"{avgg:.2f}")
            put(f"STwo{m_tag}{atag}BwtSql", f"{bwt_sql:+.1f}")
            put(f"STwo{m_tag}{atag}BwtMbpp", f"{bwt_mbpp:+.1f}")
            put(f"STwo{m_tag}{atag}DwSq", f"{dw2:.1f}")
            put(f"STwo{m_tag}{atag}Mmlu", f"{mmlu:.1f}")
            put(f"STwo{m_tag}{atag}Ifeval", f"{ife:.1f}")

        put(f"STwo{m_tag}NsVsLoridAucRatio", f"{auc_by_arm['lori_d'] / auc_by_arm['nullspace_lora_fast']:.2f}")
        put(f"STwo{m_tag}NsVsOloraAucRatio", f"{auc_by_arm['o_lora'] / auc_by_arm['nullspace_lora_fast']:.2f}")
        ns_at = _mean([float(d["seeds"][sk]["nullspace_lora_fast"]["avg_task_t4"]) for sk in ("s42", "s137")]) * 100.0
        ln_at = _mean([float(d["seeds"][sk]["lora_null_fullrank"]["avg_task_t4"]) for sk in ("s42", "s137")]) * 100.0
        op_at = _mean([float(d["seeds"][sk]["oplora"]["avg_task_t4"]) for sk in ("s42", "s137")]) * 100.0
        put(f"STwo{m_tag}NsMinusLnAvgTaskPp", f"{ns_at - ln_at:+.2f}")
        put(f"STwo{m_tag}NsMinusOpAvgTaskPp", f"{ns_at - op_at:+.2f}")
        mcn = d["stats"]["within_seed_mcnemar"]
        put(f"STwo{m_tag}IfevalMcNemarPSeedFourTwo", f"{float(mcn['s42']['ifeval_ns_vs_ld']['p_2s']):.4f}")
        put(f"STwo{m_tag}IfevalMcNemarPSeedOneThreeSeven", f"{float(mcn['s137']['ifeval_ns_vs_ld']['p_2s']):.4f}")
        bci = d["stats"]["bootstrap_t4_fw_kl_diff_ld_minus_ns"]["ci95"]
        put(f"STwo{m_tag}BootCiLo", f"{float(bci[0]):.4f}")
        put(f"STwo{m_tag}BootCiHi", f"{float(bci[1]):.4f}")

    # 5. Table 3 Panel A: Lean 4.36.0 Online RLVR (filtered `not micro_skipped`)
    kf_m, kn_m, raw_m, norm_m = _lean_m4_norm_ratio(results_dir, "mlx_full_seed42", "mlx_no_arm_f_seed42")
    kf_c, kn_c, raw_c, norm_c = _lean_m4_norm_ratio(results_dir, "cuda_full_seed137", "cuda_no_arm_f_seed137")
    put("LeanOneMlxFullKl", f"{kf_m:.4f}")
    put("LeanOneMlxNoAfKl", f"{kn_m:.4f}")
    put("LeanOneMlxRawRatio", f"{raw_m:.2f}")
    put("LeanOneMlxNormRatio", f"{norm_m:.2f}")
    put("LeanOneCudaFullKl", f"{kf_c:.4f}")
    put("LeanOneCudaNoAfKl", f"{kn_c:.4f}")
    put("LeanOneCudaRawRatio", f"{raw_c:.2f}")
    put("LeanOneCudaNormRatio", f"{norm_c:.2f}")

    # 6. Table 3 Panel B: Step 2 Online Math GRPO S=3 (all 5-dp means from raw unrounded seeds)
    arm_tag_grpo = {
        "lori_d": "LoriD",
        "nullspace_lora_fast": "NullSpace",
        "lora_null_fullrank": "LoraNull",
        "oplora": "Oplora",
        "kl_penalty": "KlPen",
    }
    for m_tag, d in (("Qwen", grpo_q), ("Llama", grpo_l)):
        b0 = d["base_t0"]
        put(f"Grpo{m_tag}BaseMath", f"{float(b0['vllm']['math_500']['acc']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BasePassEight", f"{float(b0['vllm']['math_64x8']['pass_at_8']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BaseIfeval", f"{float(b0['vllm']['ifeval_541']['prompt_level_strict']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BaseGsm", f"{float(b0['vllm']['gsm8k_200']['exact_match_relaxed']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BaseMbpp", f"{float(b0['vllm']['mbpp_100']['pass_at_1']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BaseMmlu", f"{float(b0['mmlu_570']['acc']) * 100.0:.2f}")
        put(f"Grpo{m_tag}BaseTqa", f"{float(b0['tqa_817']['mc1_acc']) * 100.0:.2f}")

        pil = d["pilots_s42"]
        put(f"Grpo{m_tag}PilotBaseLr", _sci_tex(float(pil["base_lr"]), 1))
        put(f"Grpo{m_tag}PilotLnLr", _sci_tex(float(pil["lora_null_lr"]), 1))
        put(f"Grpo{m_tag}PilotBeta", f"{float(pil['kl_penalty_beta']):.2f}")
        put(f"Grpo{m_tag}PilotTauStep", f"{float(pil['breaker']['tau_step']):.2f}")
        put(f"Grpo{m_tag}PilotTauCumHard", f"{float(pil['breaker']['tau_cum_hard']):.2f}")

        kpdw_raw: dict[str, float] = {}
        std_raw: dict[str, float] = {}
        for arm, atag in arm_tag_grpo.items():
            rs = [d["seeds"][sk][arm] for sk in ("s42", "s137", "s2026")]
            math_acc = _mean([float(r["vllm"]["math_500"]["acc"]) for r in rs]) * 100.0
            pass8 = _mean([float(r["vllm"]["math_64x8"]["pass_at_8"]) for r in rs]) * 100.0
            ife = _mean([float(r["vllm"]["ifeval_541"]["prompt_level_strict"]) for r in rs]) * 100.0
            gsm = _mean([float(r["vllm"]["gsm8k_200"]["exact_match_relaxed"]) for r in rs]) * 100.0
            mbpp = _mean([float(r["vllm"]["mbpp_100"]["pass_at_1"]) for r in rs]) * 100.0
            mmlu = _mean([float(r["mmlu_570"]["acc"]) for r in rs]) * 100.0
            tqa = _mean([float(r["tqa_817"]["mc1_acc"]) for r in rs]) * 100.0
            kl_nm = _mean([float(r["kl_ood_nonmath_doc"]) for r in rs])
            kl_std = _mean([float(r["kl_256"]["ood_stdlib_64"]["kl_mean"]) for r in rs])
            dw2 = _mean([float(r["delta_w_frob_sq"]) for r in rs])
            kpdw = _mean([float(r["kl_ood_nonmath_per_dw2"]) for r in rs])
            kpdw_raw[arm] = kpdw
            std_raw[arm] = kl_std

            put(f"Grpo{m_tag}{atag}Math", f"{math_acc:.2f}")
            put(f"Grpo{m_tag}{atag}PassEight", f"{pass8:.2f}")
            put(f"Grpo{m_tag}{atag}Ifeval", f"{ife:.2f}")
            put(f"Grpo{m_tag}{atag}Gsm", f"{gsm:.2f}")
            put(f"Grpo{m_tag}{atag}Mbpp", f"{mbpp:.2f}")
            put(f"Grpo{m_tag}{atag}Mmlu", f"{mmlu:.2f}")
            put(f"Grpo{m_tag}{atag}Tqa", f"{tqa:.2f}")
            put(f"Grpo{m_tag}{atag}KlNm", f"{kl_nm:.5f}")
            put(f"Grpo{m_tag}{atag}StdKl", f"{kl_std:.5f}")
            put(f"Grpo{m_tag}{atag}DwSq", f"{dw2:.2f}")
            put(f"Grpo{m_tag}{atag}KlPerDw", f"{kpdw * 1e4:.2f}")
            snrs = [float(r["rho_probe"]["rho_l_snr"]) for r in rs if r.get("rho_probe", {}).get("rho_l_snr") is not None]
            if snrs:
                put(f"Grpo{m_tag}{atag}RhoSnr", f"{_mean(snrs):.3f}")

        f2 = d["stats"]["f2_grpo_kl_nonmath_m4"]
        put(f"Grpo{m_tag}NsVsLoridRatio", f"{float(f2['lori_d']['ratio_arm_over_ref']):.2f}")
        put(f"Grpo{m_tag}NsVsOploraRatio", f"{float(f2['oplora']['ratio_arm_over_ref']):.2f}")
        put(f"Grpo{m_tag}NsVsKlPenRatio", f"{float(f2['kl_penalty']['ratio_arm_over_ref']):.2f}")
        put(f"Grpo{m_tag}NsVsLoridHolmP", f"{float(f2['lori_d']['holm']['p_holm']):.4f}")
        put(f"Grpo{m_tag}NsVsOploraHolmP", f"{float(f2['oplora']['holm']['p_holm']):.4f}")
        put(f"Grpo{m_tag}NsVsKlPenHolmP", f"{float(f2['kl_penalty']['holm']['p_holm']):.4f}")
        put(f"Grpo{m_tag}NsVsLnHolmP", f"{float(f2['lora_null_fullrank']['holm']['p_holm']):.4f}")
        put(f"Grpo{m_tag}NsVsLnNormRatio", f"{kpdw_raw['lora_null_fullrank'] / kpdw_raw['nullspace_lora_fast']:.2f}")
        put(f"Grpo{m_tag}NsVsLdNormRatio", f"{kpdw_raw['lori_d'] / kpdw_raw['nullspace_lora_fast']:.2f}")
        put(f"Grpo{m_tag}StdVsLdRatio", f"{std_raw['lori_d'] / std_raw['nullspace_lora_fast']:.2f}")

    # 7. Step 3 Ablations 3A-3E (strictly alpha-only, zero duplicates)
    a3a = abl["ablation_3a"]
    for tag, key in (("Zero", "lori_d_mbf0"), ("ThreeSevenFive", "ns_mbf0375_ek080")):
        r = a3a["reused_anchors"][key]
        put(f"AblThreeAMbf{tag}Kl", f"{float(r['kl_256']['kl_256_mean']):.4f}")
        put(f"AblThreeAMbf{tag}Sql", f"{float(r['vllm']['sql_ex_100']['ex_acc']) * 100.0:.1f}")
        put(f"AblThreeAMbf{tag}DwSq", f"{float(r['delta_w_frob_sq']):.1f}")
    for tag, key in (("OneTwoFive", "mbf_0125"), ("TwoFiveZero", "mbf_0250"), ("FiveZeroZero", "mbf_0500"), ("SevenFiveZero", "mbf_0750")):
        r = a3a["trained_arms"][key]
        put(f"AblThreeAMbf{tag}Kl", f"{float(r['kl_256']['kl_256_mean']):.4f}")
        put(f"AblThreeAMbf{tag}Sql", f"{float(r['vllm']['sql_ex_100']['ex_acc']) * 100.0:.1f}")
        put(f"AblThreeAMbf{tag}DwSq", f"{float(r['delta_w_frob_sq']):.1f}")
    put("AblThreeATailOneTwoFive", f"{float(a3a['prop1_tail_energy_table']['mbf_0.125']['prop1_tail_energy_frac']) * 100.0:.1f}")
    put("AblThreeATailThreeSevenFive", f"{float(a3a['prop1_tail_energy_table']['mbf_0.375']['prop1_tail_energy_frac']) * 100.0:.1f}")
    put("AblThreeAElimThreeSevenFive", f"{(1.0 - float(a3a['prop1_tail_energy_table']['mbf_0.375']['prop1_tail_energy_frac'])) * 100.0:.1f}")
    put("AblThreeATailSevenFiveZero", f"{float(a3a['prop1_tail_energy_table']['mbf_0.750']['prop1_tail_energy_frac']) * 100.0:.1f}")

    a3b = abl["ablation_3b"]
    ln_dsin = float(a3b["c64a_vs_c64b_stability"]["lora_null_u_null"]["mean_d_sin_rms"])
    ns_dsin = float(a3b["c64a_vs_c64b_stability"]["nullspace_pz_blocked"]["mean_d_sin_rms"])
    put("AblThreeBLnDsin", f"{ln_dsin:.3f}")
    put("AblThreeBNsDsin", f"{ns_dsin:.3f}")
    put("AblThreeBStabilityRatio", f"{ln_dsin / ns_dsin:.2f}")

    ns_3b_specs: tuple[tuple[str, dict[str, Any], float], ...] = (
        ("Eight", a3b["trained_arms"]["ns_kx8"], float(a3b["pz_calib_meta"]["kx8"]["cold_calib_sec"])),
        ("OneSix", a3b["trained_arms"]["ns_kx16"], float(a3b["pz_calib_meta"]["kx16"]["cold_calib_sec"])),
        ("ThreeTwo", a3b["trained_arms"]["ns_kx32"], float(a3b["pz_calib_meta"]["kx32"]["cold_calib_sec"])),
        ("SixFour", a3a["reused_anchors"]["ns_mbf0375_ek080"], float(a3a["reused_anchors"]["ns_mbf0375_ek080"]["cold_calib_sec"])),
        ("OneTwoEight", a3b["trained_arms"]["ns_kx128"], float(a3b["pz_calib_meta"]["kx128"]["cold_calib_sec"])),
    )
    for ktag, r, sec in ns_3b_specs:
        put(f"AblThreeBNsKx{ktag}Sec", f"{sec:.2f}")
        put(f"AblThreeBNsKx{ktag}Kl", f"{float(r['kl_256']['kl_256_mean']):.4f}")
        put(f"AblThreeBNsKx{ktag}Std", f"{float(r['kl_256']['ood_stdlib_64']['kl_mean']):.4f}")
        put(f"AblThreeBNsKx{ktag}Sql", f"{float(r['vllm']['sql_ex_100']['ex_acc']) * 100.0:.1f}")
        put(f"AblThreeBNsKx{ktag}DwSq", f"{float(r['delta_w_frob_sq']):.1f}")

    ln_3b_specs: tuple[tuple[str, dict[str, Any], float], ...] = (
        ("Eight", a3b["trained_arms"]["ln_k8"], float(a3b["lora_null_calib_meta"]["k8"]["cold_calib_sec"])),
        ("OneSix", a3b["trained_arms"]["ln_k16"], float(a3b["lora_null_calib_meta"]["k16"]["cold_calib_sec"])),
        ("ThreeTwo", a3b["trained_arms"]["ln_k32"], float(a3b["lora_null_calib_meta"]["k32"]["cold_calib_sec"])),
        ("SixFour", a3a["reused_anchors"]["lora_null_k64"], float(a3a["reused_anchors"]["lora_null_k64"]["cold_calib_sec"])),
        ("OneTwoEight", a3a["reused_anchors"]["lora_null_c128"], float(a3a["reused_anchors"]["lora_null_c128"]["cold_calib_sec"])),
    )
    for ktag, r, sec in ln_3b_specs:
        put(f"AblThreeBLnK{ktag}Sec", f"{sec:.1f}")
        put(f"AblThreeBLnK{ktag}Kl", f"{float(r['kl_256']['kl_256_mean']):.4f}")
        put(f"AblThreeBLnK{ktag}Std", f"{float(r['kl_256']['ood_stdlib_64']['kl_mean']):.4f}")
        put(f"AblThreeBLnK{ktag}Sql", f"{float(r['vllm']['sql_ex_100']['ex_acc']) * 100.0:.1f}")
        put(f"AblThreeBLnK{ktag}DwSq", f"{float(r['delta_w_frob_sq']):.1f}")

    a3c = abl["ablation_3c"]["trained_arms"]
    fw_fw = float(a3c["pz_fineweb_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"])
    fw_wk = float(a3c["pz_fineweb_k12"]["wiki_heldout_128_kl"]["kl_mean"])
    wk_fw = float(a3c["pz_wikipedia_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"])
    wk_wk = float(a3c["pz_wikipedia_k12"]["wiki_heldout_128_kl"]["kl_mean"])
    rt_fw = float(a3c["pz_rand_tokens_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"])
    rt_wk = float(a3c["pz_rand_tokens_k12"]["wiki_heldout_128_kl"]["kl_mean"])
    pr_fw = float(a3c["p_rand_orth_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"])
    pr_wk = float(a3c["p_rand_orth_k12"]["wiki_heldout_128_kl"]["kl_mean"])
    r20_fw = float(a3c["lori_d_r20"]["kl_256"]["anchor_heldout_128"]["kl_mean"])
    r20_wk = float(a3c["lori_d_r20"]["wiki_heldout_128_kl"]["kl_mean"])
    put("AblThreeCFwOnFw", f"{fw_fw:.4f}")
    put("AblThreeCFwOnWiki", f"{fw_wk:.4f}")
    put("AblThreeCWikiOnFw", f"{wk_fw:.4f}")
    put("AblThreeCWikiOnWiki", f"{wk_wk:.4f}")
    put("AblThreeCRandTokOnFw", f"{rt_fw:.4f}")
    put("AblThreeCRandTokOnWiki", f"{rt_wk:.4f}")
    put("AblThreeCPrandOnFw", f"{pr_fw:.4f}")
    put("AblThreeCPrandOnWiki", f"{pr_wk:.4f}")
    put("AblThreeCRTwentyOnFw", f"{r20_fw:.4f}")
    put("AblThreeCRTwentyOnWiki", f"{r20_wk:.4f}")
    put("AblThreeCWikiVsFwRatio", f"{wk_fw / fw_fw:.2f}")
    put("AblThreeCVsRandTokRatio", f"{rt_fw / fw_fw:.2f}")
    put("AblThreeCVsRTwentyRatio", f"{r20_fw / fw_fw:.2f}")
    put("AblThreeCVsPrandRatio", f"{pr_fw / fw_fw:.2f}")

    a3d = abl["ablation_3d"]
    d_pers = a3d["arms"]["grad_only_persist_reset_lr"]["evals"]
    d_rst = a3d["arms"]["grad_only_reset_opt"]["evals"]
    d_pb = a3d["arms"]["full_pullback_persist_reset_lr"]["evals"]
    put("AblThreeDGradOnlyPersistTOne", f"{float(d_pers['t1']['cum_leak']) * 100.0:.2f}")
    put("AblThreeDGradOnlyPersistTFour", f"{float(d_pers['t4']['cum_leak']) * 100.0:.2f}")
    put("AblThreeDGradOnlyResetTOne", f"{float(d_rst['t1']['cum_leak']) * 100.0:.2f}")
    put("AblThreeDGradOnlyResetTFour", f"{float(d_rst['t4']['cum_leak']) * 100.0:.2f}")
    put("AblThreeDFullPullbackTOne", _sci_tex(float(d_pb["t1"]["cum_leak"]), 2))
    put("AblThreeDFullPullbackTFour", _sci_tex(float(d_pb["t4"]["cum_leak"]), 2))
    put("AblThreeDPersistKl", f"{float(d_pers['t4']['anchor_heldout_128_kl']):.4f}")
    put("AblThreeDPersistDwSq", f"{float(d_pers['t4']['delta_w_frob_sq']):.1f}")
    put("AblThreeDResetKl", f"{float(d_rst['t4']['anchor_heldout_128_kl']):.4f}")
    put("AblThreeDResetDwSq", f"{float(d_rst['t4']['delta_w_frob_sq']):.1f}")
    put("AblThreeDPullbackKl", f"{float(d_pb['t4']['anchor_heldout_128_kl']):.4f}")
    put("AblThreeDPullbackDwSq", f"{float(d_pb['t4']['delta_w_frob_sq']):.1f}")
    wd_no = a3d["pure_wd_b0_check"]["wd_0.05_no_baseline_b"]
    wd_yes = a3d["pure_wd_b0_check"]["wd_0.05_with_baseline_b"]
    put("AblThreeDNoBaseWdDriftPct", f"{float(wd_no['b0_perp_drift_rel']) * 100.0:.1f}")
    put("AblThreeDWithBaseWdDrift", _sci_tex(float(wd_yes["b0_perp_drift_rel"]), 1))
    put("AblThreeDWdNoBaseDbSq", f"{float(wd_no['delta_b_frob_sq_vs_b0']):.1f}")
    put("AblThreeDWdWithBaseDbSq", _sci_tex(float(wd_yes["delta_b_frob_sq_vs_b0"]), 2))

    a3e = abl["ablation_3e"]
    t1_f1 = float(a3e["t1_pii_shared"]["t1_pii_typed_micro_f1"]) * 100.0
    nsj = a3e["arms"]["ns_posthoc_joint"]
    nsg = a3e["arms"]["ns_posthoc_gen_only"]
    unc = a3e["arms"]["unconstrained_cont"]
    lnr = a3e["arms"]["lora_null_reinit_single"]
    lnc = a3e["arms"]["lora_null_t0_cont"]
    nsj_cal = float(ea["ablation_3e_pz_joint_calib_sec"])
    lnr_cal = float(lnr["calib_meta"]["cold_calib_sec"])
    put("AblThreeETOneSharedFOne", f"{t1_f1:.2f}")
    put("AblThreeENsJointFOne", f"{float(nsj['t1_pii_typed_micro_f1']) * 100.0:.2f}")
    put("AblThreeENsJointDropPp", f"{float(nsj['t1_pii_typed_micro_f1']) * 100.0 - t1_f1:+.2f}")
    put("AblThreeENsJointSql", f"{float(nsj['t2_sql_ex_100']) * 100.0:.1f}")
    put("AblThreeENsJointKl", f"{float(nsj['fw128_kl']):.4f}")
    put("AblThreeENsJointCalibSec", f"{nsj_cal:.2f}")
    put("AblThreeENsJointPiiNll", f"{float(nsj['t1_pii_val_nll']):.4f}")
    put("AblThreeETTwoPreserveErr", _sci_tex(float(nsj["b0_preserve_err"]), 1))
    put("AblThreeENsGenFOne", f"{float(nsg['t1_pii_typed_micro_f1']) * 100.0:.2f}")
    put("AblThreeENsGenDropPp", f"{float(nsg['t1_pii_typed_micro_f1']) * 100.0 - t1_f1:+.2f}")
    put("AblThreeENsGenSql", f"{float(nsg['t2_sql_ex_100']) * 100.0:.1f}")
    put("AblThreeENsGenKl", f"{float(nsg['fw128_kl']):.4f}")
    put("AblThreeEUnconstFOne", f"{float(unc['t1_pii_typed_micro_f1']) * 100.0:.2f}")
    put("AblThreeEUnconstDropPp", f"{float(unc['t1_pii_typed_micro_f1']) * 100.0 - t1_f1:+.2f}")
    put("AblThreeEUnconstSql", f"{float(unc['t2_sql_ex_100']) * 100.0:.1f}")
    put("AblThreeEUnconstKl", f"{float(unc['fw128_kl']):.4f}")
    put("AblThreeELnReinitFOne", f"{float(lnr['t1_pii_typed_micro_f1']) * 100.0:.2f}")
    put("AblThreeELnReinitSql", f"{float(lnr['t2_sql_ex_100']) * 100.0:.1f}")
    put("AblThreeELnReinitKl", f"{float(lnr['fw128_kl']):.4f}")
    put("AblThreeELnReinitDropPp", f"{float(lnr['t1_pii_typed_micro_f1']) * 100.0 - t1_f1:+.2f}")
    put("AblThreeELnReinitDropAbsPp", f"{abs(float(lnr['t1_pii_typed_micro_f1']) * 100.0 - t1_f1):.2f}")
    put("AblThreeELnReinitCalibSec", f"{lnr_cal:.1f}")
    put("AblThreeELnReinitPiiNll", f"{float(lnr['t1_pii_val_nll']):.4f}")
    put("AblThreeECalibSpeedup", f"{lnr_cal / nsj_cal:.1f}")
    lnc_t1_f1 = float(lnc["t1_best_pii_f1"]) * 100.0
    put("AblThreeELnContTOneFOne", f"{lnc_t1_f1:.2f}")
    put("AblThreeELnContFOne", f"{float(lnc['t1_pii_typed_micro_f1']) * 100.0:.2f}")
    put("AblThreeELnContOwnDropPp", f"{float(lnc['t1_pii_typed_micro_f1']) * 100.0 - lnc_t1_f1:+.2f}")
    put("AblThreeELnContSharedDropPp", f"{float(lnc['t1_pii_typed_micro_f1']) * 100.0 - t1_f1:+.2f}")
    put("AblThreeELnContSql", f"{float(lnc['t2_sql_ex_100']) * 100.0:.1f}")
    put("AblThreeELnContKl", f"{float(lnc['fw128_kl']):.4f}")
    put("AblThreeENsVsUnconstKlRatio", f"{float(unc['fw128_kl']) / float(nsj['fw128_kl']):.2f}")
    put("AblThreeEWdPreserveErr", _sci_tex(float(a3e["wd005_preservation_check"]["b0_preserve_err"]), 1))

    # 8. Legacy v1.1.0 & Reconciled Energy / Carbon Accounting
    fw_v1_log = float(sft_v1["stats"]["across_seed_summary"]["kl_log_ratio_ns_vs_frozen_a"]["anchor_heldout"]["mean"])
    rep_v1_log = float(base_v1["stats"]["s3_df2"]["ns_vs_anchor_replay_10pct"]["kl_log_ratio"]["anchor_heldout"]["mean"])
    eb_auc_uf_raw = expb_v1["stats"]["eb2a_continuous_retention"]["auc_kl_uf"]
    eb_auc_ns_raw = expb_v1["stats"]["eb2a_continuous_retention"]["auc_kl_ns"]
    eb_auc_uf = _mean([float(x) for x in (eb_auc_uf_raw.values() if isinstance(eb_auc_uf_raw, dict) else eb_auc_uf_raw)])
    eb_auc_ns = _mean([float(x) for x in (eb_auc_ns_raw.values() if isinstance(eb_auc_ns_raw, dict) else eb_auc_ns_raw)])
    put("LegacySftFwRatio", f"{math.exp(fw_v1_log):.2f}")
    put("LegacyReplayFwRatio", f"{math.exp(rep_v1_log):.2f}")
    put("LegacyExpBAucRatio", f"{eb_auc_uf / eb_auc_ns:.2f}")

    v2_kwh_low = float(ea["v2_total_gpu_hours"]) * float(ea["cp3_mean_w"]) / 1000.0
    v2_kwh_high = float(ea["cp3_measured_kwh"]) + float(ea["cp1_cp2_active_hours"]) * float(ea["gpu_tdp_cap_w"]) / 1000.0
    tot_kwh_low = float(ea["cumulative_rtx5090_hours"]) * float(ea["cp3_mean_w"]) / 1000.0
    tot_kwh_high = (
        float(ea["cp3_measured_kwh"])
        + (float(ea["cp1_cp2_active_hours"]) + float(ea["v110_cuda_hours"])) * float(ea["gpu_tdp_cap_w"]) / 1000.0
    )
    tot_kwh_cap = float(ea["cumulative_rtx5090_hours"]) * float(ea["gpu_tdp_cap_w"]) / 1000.0
    us_f = float(ea["us_epa_kg_per_kwh"])
    iea_f = float(ea["iea_global_kg_per_kwh"])

    put("ComputeVTwoGpuHours", f"{float(ea['v2_total_gpu_hours']):.1f}")
    put("ComputeTotalGpuHours", f"{float(ea['cumulative_rtx5090_hours']):.1f}")
    put("ComputeVOneCudaHours", f"{float(ea['v110_cuda_hours']):.1f}")
    put("ComputeVOneMlxHours", f"{float(ea['v110_mlx_hours']):.1f}")
    put("ComputeCpOneTwoHours", f"{float(ea['cp1_cp2_active_hours']):.1f}")
    put("ComputeCpThreeHours", f"{float(ea['cp3_watchdog_hours']):.1f}")
    put("ComputeCpThreeMeasuredKwh", f"{float(ea['cp3_measured_kwh']):.2f}")
    put("ComputeVTwoKwhLow", f"{v2_kwh_low:.1f}")
    put("ComputeVTwoKwhHigh", f"{v2_kwh_high:.1f}")
    put("ComputeVTwoCoTwoUsLow", f"{v2_kwh_low * us_f:.1f}")
    put("ComputeVTwoCoTwoUsHigh", f"{v2_kwh_high * us_f:.1f}")
    put("ComputeVTwoCoTwoIeaLow", f"{v2_kwh_low * iea_f:.1f}")
    put("ComputeVTwoCoTwoIeaHigh", f"{v2_kwh_high * iea_f:.1f}")
    put("ComputeTotalKwhLow", f"{tot_kwh_low:.1f}")
    put("ComputeTotalKwhHigh", f"{tot_kwh_high:.1f}")
    put("ComputeTotalKwhCap", f"{tot_kwh_cap:.1f}")
    put("ComputeTotalCoTwoUsLow", f"{tot_kwh_low * us_f:.1f}")
    put("ComputeTotalCoTwoUsCap", f"{tot_kwh_cap * us_f:.1f}")
    put("ComputeTotalCoTwoIeaLow", f"{tot_kwh_low * iea_f:.1f}")
    put("ComputeTotalCoTwoIeaCap", f"{tot_kwh_cap * iea_f:.1f}")

    return m


def render_macros_tex(macros: dict[str, str]) -> str:
    lines = [
        "% AUTO-GENERATED by scripts/export_paper_numbers.py -- DO NOT EDIT BY HAND.",
        "% Strictly alpha-only macro names derived deterministically from results/ JSONs.",
    ]
    for name in sorted(macros):
        assert MACRO_NAME_RE.fullmatch(name), f"Invalid macro name: {name!r}"
        lines.append(f"\\newcommand{{\\{name}}}{{{macros[name]}}}")
    return "\n".join(lines) + "\n"


def _write_or_check_bytes(path: Path, payload: bytes, *, check: bool) -> int:
    if check:
        if not path.is_file():
            print(f"[export-paper] MISSING: {path}", file=sys.stderr)
            return 1
        existing = path.read_bytes()
        if existing != payload:
            print(f"[export-paper] DRIFT DETECTED: run `python scripts/export_paper_numbers.py` ({path})", file=sys.stderr)
            return 1
        print(f"[export-paper] OK (byte-exact): {path} ({len(payload)} B)")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(f"[export-paper] WROTE: {path} ({len(payload)} B)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export paper/generated_numbers.tex & results/v2_cold_calib_bench.json")
    ap.add_argument("--results-dir", type=Path, default=_REPO_ROOT / "results")
    ap.add_argument("--paper-dir", type=Path, default=_REPO_ROOT / "paper")
    ap.add_argument("--check", action="store_true", help="Verify byte-exact idempotency and stale-number denylist")
    args = ap.parse_args(argv)

    cold_payload = build_cold_calib_bench_payload(args.results_dir)
    cold_txt = json.dumps(cold_payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    for banned in ("/ro" + "ot/", "/mn" + "t/", "C:\\" + "Users\\", "C:\\\\" + "Users\\\\"):
        assert banned not in cold_txt, f"Host path leaked into cold_calib JSON: {banned!r}"
    cold_bytes = cold_txt.encode("utf-8")

    macros = compute_all_macros(args.results_dir, cold_payload)
    tex_bytes = render_macros_tex(macros).encode("utf-8")

    rc1 = _write_or_check_bytes(args.results_dir / "v2_cold_calib_bench.json", cold_bytes, check=args.check)
    rc2 = _write_or_check_bytes(args.paper_dir / "generated_numbers.tex", tex_bytes, check=args.check)
    if rc1 != 0 or rc2 != 0:
        return 1

    if args.check:
        scan_root = _REPO_ROOT if args.paper_dir.resolve() == (_REPO_ROOT / "paper").resolve() else None
        stale_hits = check_stale_denylist(args.paper_dir, repo_root=scan_root)
        if stale_hits:
            for h in stale_hits:
                print(f"[export-paper] STALE NUMBER VIOLATION: {h}", file=sys.stderr)
            return 1
        print(f"[export-paper] OK: {len(macros)} alpha-only macros verified, 0 stale-number denylist hits.")
    else:
        print(f"[export-paper] Exported {len(macros)} alpha-only macros.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
