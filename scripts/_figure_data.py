"""Pure-stdlib data loader shared by `generate_paper_figures.py` (PDF) and `generate_hero_chart.py --v2` (SVG).

Zero external dependencies (no torch/numpy/matplotlib/scipy) so CPU CI and zero-dep checks stay clean.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

if str(_REPO_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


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


def load_all_v2_figure_data(results_dir: Path) -> dict[str, Any]:
    """Load and aggregate all 6 publication figure datasets strictly from committed `results/` JSONs."""
    cold = _load_json(results_dir / "v2_cold_calib_bench.json")
    sft_q = _load_json(results_dir / "v2_sft_qwen25_7b.json")
    sft_l = _load_json(results_dir / "v2_sft_llama31_8b.json")
    cont_q = _load_json(results_dir / "v2_continual_qwen25_7b.json")
    cont_l = _load_json(results_dir / "v2_continual_llama31_8b.json")
    grpo_q = _load_json(results_dir / "v2_rlvr_grpo_qwen25_7b.json")
    grpo_l = _load_json(results_dir / "v2_rlvr_grpo_llama31_8b.json")
    abl = _load_json(results_dir / "v2_ablations_3a_3e_qwen25_7b.json")

    # Fig 1: Mechanism + Arcsin Law + Pullback vs Grad-Only
    q_ns = sft_q["seeds"]["s42"]["nullspace_lora_fast"]
    l_ns = sft_l["seeds"]["s42"]["nullspace_lora_fast"]
    fig1 = {
        "universal_haar": float(q_ns["arcsin_theory"]["universal_haar_k12_r32"]),
        "models": [
            {
                "label": "Qwen2.5-7B",
                "emp_step1": float(q_ns["step1_raw_adamw_leak"]),
                "pred_step1": float(q_ns["arcsin_theory"]["frob_leak_wt"]),
                "cum_pullback": float(q_ns["cum_leak"]),
            },
            {
                "label": "Llama-3.1-8B",
                "emp_step1": float(l_ns["step1_raw_adamw_leak"]),
                "pred_step1": float(l_ns["arcsin_theory"]["frob_leak_wt"]),
                "cum_pullback": float(l_ns["cum_leak"]),
            },
        ],
        "leak_trajectory_3d": {
            "tasks": ["T1", "T2", "T3", "T4"],
            "grad_only_persist": [
                float(abl["ablation_3d"]["arms"]["grad_only_persist_reset_lr"]["evals"][t]["cum_leak"]) * 100.0
                for t in ("t1", "t2", "t3", "t4")
            ],
            "grad_only_reset": [
                float(abl["ablation_3d"]["arms"]["grad_only_reset_opt"]["evals"][t]["cum_leak"]) * 100.0
                for t in ("t1", "t2", "t3", "t4")
            ],
            "full_pullback": [
                float(abl["ablation_3d"]["arms"]["full_pullback_persist_reset_lr"]["evals"][t]["cum_leak"]) * 100.0
                for t in ("t1", "t2", "t3", "t4")
            ],
        },
    }

    # Fig 2: Systems Frontier (Calibration Time, Cache Size, Palindromic Step Overhead)
    cq = cold["cold_calib_bench"]["qwen25_7b"]
    cl = cold["cold_calib_bench"]["llama31_8b"]
    fig2 = {
        "calib_sec": {
            "Qwen2.5-7B": {
                "NullSpace-LoRA": float(cq["nullspace_lora_pz_s42_sec"]),
                "OPLoRA (k=128)": float(cq["oplora_k128_cold_calib_sec"]),
                "LoRA-Null (k=64)": float(cq["lora_null_k64_cold_calib_sec"]),
                "LoRA-Null (C=128)": float(cq["lora_null_c128_cold_calib_sec"]),
            },
            "Llama-3.1-8B": {
                "NullSpace-LoRA": float(cl["nullspace_lora_pz_s42_sec"]),
                "OPLoRA (k=128)": float(cl["oplora_k128_cold_calib_sec"]),
                "LoRA-Null (C=128)": float(cl["lora_null_c128_cold_calib_sec"]),
            },
        },
        "cache_mib": {
            "Qwen2.5-7B": {
                "NullSpace-LoRA": float(cq["nullspace_lora_pz_file_bytes"]) / (1024.0 ** 2),
                "LoRA-Null (C=128)": float(cq["lora_null_c128_file_bytes"]) / (1024.0 ** 2),
                "OPLoRA (k=128)": float(cq["oplora_k128_file_bytes"]) / (1024.0 ** 2),
            },
            "Llama-3.1-8B": {
                "NullSpace-LoRA": float(cl["nullspace_lora_pz_file_bytes"]) / (1024.0 ** 2),
                "LoRA-Null (C=128)": float(cl["lora_null_c128_file_bytes"]) / (1024.0 ** 2),
                "OPLoRA (k=128)": float(cl["oplora_k128_file_bytes"]) / (1024.0 ** 2),
            },
        },
        "cache_gib": {
            "Qwen2.5-7B": {
                "NullSpace-LoRA": float(cq["nullspace_lora_pz_file_bytes"]) / (1024.0 ** 3),
                "LoRA-Null (C=128)": float(cq["lora_null_c128_file_bytes"]) / (1024.0 ** 3),
                "OPLoRA (k=128)": float(cq["oplora_k128_file_bytes"]) / (1024.0 ** 3),
            },
            "Llama-3.1-8B": {
                "NullSpace-LoRA": float(cl["nullspace_lora_pz_file_bytes"]) / (1024.0 ** 3),
                "LoRA-Null (C=128)": float(cl["lora_null_c128_file_bytes"]) / (1024.0 ** 3),
                "OPLoRA (k=128)": float(cl["oplora_k128_file_bytes"]) / (1024.0 ** 3),
            },
        },
        "causal_delta_ms": {
            "Qwen2.5-7B": {
                "fast": float(cold["microbench_abab"]["qwen25_7b"]["median_opt_proj_ms"]["B"])
                - float(cold["microbench_abab"]["qwen25_7b"]["median_opt_proj_ms"]["A"]),
                "ref": float(cold["microbench_abab"]["qwen25_7b"]["median_opt_proj_ms"]["C"])
                - float(cold["microbench_abab"]["qwen25_7b"]["median_opt_proj_ms"]["A"]),
            },
            "Llama-3.1-8B": {
                "fast": float(cold["microbench_abab"]["llama31_8b"]["median_opt_proj_ms"]["B"])
                - float(cold["microbench_abab"]["llama31_8b"]["median_opt_proj_ms"]["A"]),
                "ref": float(cold["microbench_abab"]["llama31_8b"]["median_opt_proj_ms"]["C"])
                - float(cold["microbench_abab"]["llama31_8b"]["median_opt_proj_ms"]["A"]),
            },
        },
        "microbench": cold["microbench_abab"],
    }

    # Fig 3: Step 1A SFT (KL-256 vs IFEval) + Step 1B Continual 4-Task (AUC_KL vs AvgTask)
    fig3: dict[str, Any] = {"sft": {}, "continual": {}}
    for m_label, d_sft, d_cont in (("Qwen2.5-7B", sft_q, cont_q), ("Llama-3.1-8B", sft_l, cont_l)):
        fig3["sft"][m_label] = {}
        for arm in ("lori_d", "nullspace_lora_fast", "lora_null_fullrank", "oplora", "lori_s", "unconstrained_ab"):
            rs = [d_sft["seeds"][sk][arm] for sk in ("s42", "s137", "s2026")]
            fig3["sft"][m_label][arm] = {
                "kl256_mean": _mean([float(r["kl_256"]["kl_256_mean"]) for r in rs]),
                "kl256_sd": _sd([float(r["kl_256"]["kl_256_mean"]) for r in rs]),
                "sql_mean": _mean([float(r["vllm"]["sql_ex_100"]["ex_acc"]) for r in rs]) * 100.0,
                "ifeval_mean": _mean([float(r["vllm"]["ifeval_541"]["prompt_level_strict"]) for r in rs]) * 100.0,
                "dw2_mean": _mean([float(r["delta_w_frob_sq"]) for r in rs]),
            }
        fig3["continual"][m_label] = {}
        for arm in ("lori_d", "nullspace_lora_fast", "lora_null_fullrank", "oplora", "lori_s", "o_lora"):
            rs = [d_cont["seeds"][sk][arm] for sk in ("s42", "s137")]
            fig3["continual"][m_label][arm] = {
                "auc_kl_mean": _mean([float(r["auc_kl"]) for r in rs]),
                "avg_task_mean": _mean([float(r["avg_task_t4"]) for r in rs]) * 100.0,
                "t4_kl256_mean": _mean([float(r["t4_eval"]["kl_256"]["kl_256_mean"]) for r in rs]),
                "dw2_mean": _mean([float(r["t4_eval"]["delta_w_frob_sq"]) for r in rs]),
            }

    # Fig 4: Online RLVR Centerpiece (Step 2 Math GRPO S=3 on Llama & Qwen + Lean Panel A norm ratios)
    fig4: dict[str, Any] = {"grpo": {}, "lean_panel_a": {}}
    for m_label, d_g in (("Qwen2.5-7B", grpo_q), ("Llama-3.1-8B", grpo_l)):
        b0 = d_g["base_t0"]["vllm"]
        fig4["grpo"][m_label] = {
            "base_math500": float(b0["math_500"]["acc"]) * 100.0,
            "base_pass8": float(b0["math_64x8"]["pass_at_8"]) * 100.0,
            "arms": {},
        }
        for arm in ("lori_d", "nullspace_lora_fast", "lora_null_fullrank", "oplora", "kl_penalty"):
            rs = [d_g["seeds"][sk][arm] for sk in ("s42", "s137", "s2026")]
            math_vals = [float(r["vllm"]["math_500"]["acc"]) * 100.0 for r in rs]
            kl_nm_vals = [float(r["kl_ood_nonmath_doc"]) for r in rs]
            fig4["grpo"][m_label]["arms"][arm] = {
                "math500_mean": _mean(math_vals),
                "math500_sd": _sd(math_vals),
                "pass8_mean": _mean([float(r["vllm"]["math_64x8"]["pass_at_8"]) * 100.0 for r in rs]),
                "kl_nm_mean": _mean(kl_nm_vals),
                "kl_nm_sd": _sd(kl_nm_vals),
                "stdlib_kl_mean": _mean([float(r["kl_256"]["ood_stdlib_64"]["kl_mean"]) for r in rs]),
                "dw2_mean": _mean([float(r["delta_w_frob_sq"]) for r in rs]),
                "kl_per_dw2": _mean([float(r["kl_ood_nonmath_per_dw2"]) for r in rs]),
                "ifeval_mean": _mean([float(r["vllm"]["ifeval_541"]["prompt_level_strict"]) * 100.0 for r in rs]),
            }
    for label, full_s, noaf_s in (
        ("MLX s42", "mlx_full_seed42", "mlx_no_arm_f_seed42"),
        ("CUDA s137", "cuda_full_seed137", "cuda_no_arm_f_seed137"),
    ):
        vals: dict[str, tuple[float, float]] = {}
        for slug in (full_s, noaf_s):
            rows = _load_jsonl(results_dir / slug / "ledger.jsonl")
            rds = sorted([r for r in rows if r.get("event") == "round_complete"], key=lambda r: int(r["round_index"]))
            act = [it for rd in rds for it in rd["micro_iters"] if not it.get("micro_skipped")]
            b2 = float(act[-1]["total_b_l2"]) ** 2
            ar = rds[-1]["anchor_retention"]
            kl = float(ar["anchor_kl_vs_gen0"]) if "anchor_kl_vs_gen0" in ar else _mean([float(x) for x in ar["per_anchor_kl"]])
            vals[slug] = (kl, b2)
        kf, bf2 = vals[full_s]
        kn, bn2 = vals[noaf_s]
        fig4["lean_panel_a"][label] = {
            "full_kl": kf,
            "noaf_kl": kn,
            "raw_ratio": kn / kf,
            "norm_ratio": (kn / bn2) / (kf / bf2),
        }

    # Fig 5: Ablations 3A (mbf sweep), 3B (k_x cliff + stability), 3C (domain selectivity + r=20)
    a3a = abl["ablation_3a"]
    a3b = abl["ablation_3b"]
    a3c = abl["ablation_3c"]["trained_arms"]
    fig5 = {
        "sweep_3a": [
            {"mbf": 0.0, "kl256": float(a3a["reused_anchors"]["lori_d_mbf0"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["reused_anchors"]["lori_d_mbf0"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": 1.0},
            {"mbf": 0.125, "kl256": float(a3a["trained_arms"]["mbf_0125"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["trained_arms"]["mbf_0125"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": float(a3a["prop1_tail_energy_table"]["mbf_0.125"]["prop1_tail_energy_frac"])},
            {"mbf": 0.250, "kl256": float(a3a["trained_arms"]["mbf_0250"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["trained_arms"]["mbf_0250"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": float(a3a["prop1_tail_energy_table"]["mbf_0.250"]["prop1_tail_energy_frac"])},
            {"mbf": 0.375, "kl256": float(a3a["reused_anchors"]["ns_mbf0375_ek080"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["reused_anchors"]["ns_mbf0375_ek080"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": float(a3a["prop1_tail_energy_table"]["mbf_0.375"]["prop1_tail_energy_frac"])},
            {"mbf": 0.500, "kl256": float(a3a["trained_arms"]["mbf_0500"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["trained_arms"]["mbf_0500"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": float(a3a["prop1_tail_energy_table"]["mbf_0.500"]["prop1_tail_energy_frac"])},
            {"mbf": 0.750, "kl256": float(a3a["trained_arms"]["mbf_0750"]["kl_256"]["kl_256_mean"]), "sql": float(a3a["trained_arms"]["mbf_0750"]["vllm"]["sql_ex_100"]["ex_acc"]) * 100.0, "tail_e": float(a3a["prop1_tail_energy_table"]["mbf_0.750"]["prop1_tail_energy_frac"])},
        ],
        "kx_3b": {
            "kx": [8, 16, 32, 64, 128],
            "ns_kl256": [
                float(a3b["trained_arms"]["ns_kx8"]["kl_256"]["kl_256_mean"]),
                float(a3b["trained_arms"]["ns_kx16"]["kl_256"]["kl_256_mean"]),
                float(a3b["trained_arms"]["ns_kx32"]["kl_256"]["kl_256_mean"]),
                float(a3a["reused_anchors"]["ns_mbf0375_ek080"]["kl_256"]["kl_256_mean"]),
                float(a3b["trained_arms"]["ns_kx128"]["kl_256"]["kl_256_mean"]),
            ],
            "ln_kl256": [
                float(a3b["trained_arms"]["ln_k8"]["kl_256"]["kl_256_mean"]),
                float(a3b["trained_arms"]["ln_k16"]["kl_256"]["kl_256_mean"]),
                float(a3b["trained_arms"]["ln_k32"]["kl_256"]["kl_256_mean"]),
                float(a3a["reused_anchors"]["lora_null_k64"]["kl_256"]["kl_256_mean"]),
                float(a3a["reused_anchors"]["lora_null_c128"]["kl_256"]["kl_256_mean"]),
            ],
            "stability_dsin": {
                "NullSpace P_z": float(a3b["c64a_vs_c64b_stability"]["nullspace_pz_blocked"]["mean_d_sin_rms"]),
                "LoRA-Null U_null": float(a3b["c64a_vs_c64b_stability"]["lora_null_u_null"]["mean_d_sin_rms"]),
            },
        },
        "domain_3c": [
            {"arm": "P_z FineWeb", "fw_kl": float(a3c["pz_fineweb_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"]), "wiki_kl": float(a3c["pz_fineweb_k12"]["wiki_heldout_128_kl"]["kl_mean"])},
            {"arm": "P_z Wiki", "fw_kl": float(a3c["pz_wikipedia_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"]), "wiki_kl": float(a3c["pz_wikipedia_k12"]["wiki_heldout_128_kl"]["kl_mean"])},
            {"arm": "P_z RandTok", "fw_kl": float(a3c["pz_rand_tokens_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"]), "wiki_kl": float(a3c["pz_rand_tokens_k12"]["wiki_heldout_128_kl"]["kl_mean"])},
            {"arm": "LoRI-D r=20", "fw_kl": float(a3c["lori_d_r20"]["kl_256"]["anchor_heldout_128"]["kl_mean"]), "wiki_kl": float(a3c["lori_d_r20"]["wiki_heldout_128_kl"]["kl_mean"])},
            {"arm": "P_rand Haar", "fw_kl": float(a3c["p_rand_orth_k12"]["kl_256"]["anchor_heldout_128"]["kl_mean"]), "wiki_kl": float(a3c["p_rand_orth_k12"]["wiki_heldout_128_kl"]["kl_mean"])},
        ],
    }

    # Fig 6: Ablation 3D (Persistent AdamW + Pure-WD) & Ablation 3E (B_0 != 0 Anchor Switch)
    a3e = abl["ablation_3e"]
    fig6 = {
        "pure_wd_3d": abl["ablation_3d"]["pure_wd_b0_check"],
        "leak_3d": fig1["leak_trajectory_3d"],
        "t1_shared_f1": float(a3e["t1_pii_shared"]["t1_pii_typed_micro_f1"]) * 100.0,
        "ln_t0_own_f1": float(a3e["arms"]["lora_null_t0_cont"]["t1_best_pii_f1"]) * 100.0,
        "arms_3e": [
            {"arm": "NS Post-Hoc\n(Joint P_z)", "short": "NS Joint", "pii_f1": float(a3e["arms"]["ns_posthoc_joint"]["t1_pii_typed_micro_f1"]) * 100.0, "sql_ex": float(a3e["arms"]["ns_posthoc_joint"]["t2_sql_ex_100"]) * 100.0, "fw_kl": float(a3e["arms"]["ns_posthoc_joint"]["fw128_kl"])},
            {"arm": "NS Post-Hoc\n(Gen P_z)", "short": "NS Gen", "pii_f1": float(a3e["arms"]["ns_posthoc_gen_only"]["t1_pii_typed_micro_f1"]) * 100.0, "sql_ex": float(a3e["arms"]["ns_posthoc_gen_only"]["t2_sql_ex_100"]) * 100.0, "fw_kl": float(a3e["arms"]["ns_posthoc_gen_only"]["fw128_kl"])},
            {"arm": "Unconstrained\nCont.", "short": "Unconst", "pii_f1": float(a3e["arms"]["unconstrained_cont"]["t1_pii_typed_micro_f1"]) * 100.0, "sql_ex": float(a3e["arms"]["unconstrained_cont"]["t2_sql_ex_100"]) * 100.0, "fw_kl": float(a3e["arms"]["unconstrained_cont"]["fw128_kl"])},
            {"arm": "LoRA-Null\nT0 Cont.", "short": "LN T0*", "pii_f1": float(a3e["arms"]["lora_null_t0_cont"]["t1_pii_typed_micro_f1"]) * 100.0, "sql_ex": float(a3e["arms"]["lora_null_t0_cont"]["t2_sql_ex_100"]) * 100.0, "fw_kl": float(a3e["arms"]["lora_null_t0_cont"]["fw128_kl"])},
            {"arm": "LoRA-Null\nReinit (Single)", "short": "LN Reinit", "pii_f1": float(a3e["arms"]["lora_null_reinit_single"]["t1_pii_typed_micro_f1"]) * 100.0, "sql_ex": float(a3e["arms"]["lora_null_reinit_single"]["t2_sql_ex_100"]) * 100.0, "fw_kl": float(a3e["arms"]["lora_null_reinit_single"]["fw128_kl"])},
        ],
    }

    return {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6}


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Shared pure-stdlib loader for all 6 v2.0.0 paper figures")
    ap.add_argument("--results-dir", type=Path, default=_REPO_ROOT / "results")
    args = ap.parse_args(argv)
    data = load_all_v2_figure_data(args.results_dir)
    print(f"[figure-data] OK: loaded {len(data)} figure payloads from {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
