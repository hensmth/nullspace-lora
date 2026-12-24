"""Pure-CPU unit tests for benchmarks/sft_multiseed.py (zero torch/GPU required)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_sft_multiseed_zero_torch_help_and_arm_f_integrity() -> None:
    """Verify benchmarks/sft_multiseed.py --help and verify_arm_f_integrity() never import torch."""
    probe = (
        "import sys\n"
        "for mod in ('torch', 'transformers', 'peft', 'datasets', 'huggingface_hub', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "import benchmarks.sft_multiseed as sm\n"
        "meta = sm.verify_arm_f_integrity()\n"
        "assert meta['arm_f_sha256'] == sm.EXPECTED_ARM_F_SHA256 and meta['arm_f_loc'] == sm.EXPECTED_ARM_F_LOC\n"
        "args = sm.parse_args([])\n"
        "assert args.steps == 128 and args.mid_eval_step == -1 and args.lr_pareto_auto_2x is True\n"
        "assert args.offline is False and args.cache_dir.name == '.sft_bench_cache'\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "sft_multiseed.py"), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--lr-pareto-auto-2x" in r.stdout and "--offline" in r.stdout and "--cache-dir" in r.stdout


def test_sqlite_sandbox_extractor_order_by_and_gsm8k_parser() -> None:
    import benchmarks.sft_multiseed as sm

    assert sm.extract_sql_query("```sql\n-- comment\nSELECT 1;\n```") == "SELECT 1;"
    assert not sm.has_top_level_order_by("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM t")
    assert not sm.has_top_level_order_by("SELECT 'ORDER BY x' FROM t")
    assert sm.has_top_level_order_by("SELECT id FROM t ORDER BY id DESC")

    ctx = "CREATE TABLE t (id INT, v INT); INSERT INTO t VALUES (1, 10), (2, 20);"
    ok, rows, _ = sm.exec_readonly_sqlite(ctx, "SELECT v FROM t;")
    assert ok and sm.rows_equal(rows, [[20], [10]], ordered=False)
    assert not sm.rows_equal(rows, [[20], [10]], ordered=True)
    assert not sm.exec_readonly_sqlite(ctx, "DROP TABLE t;")[0]
    assert not sm.exec_readonly_sqlite(ctx, "SELECT zeroblob(10000000);")[0]

    st = sm.run_sqlite_selftest([{"sql_context": ctx, "gold_rows": [[10], [20]], "ordered": False}])
    assert st["null_query_ex"] == 0.0 and st["authorizer_blocked"] is True and st["timeout_abort_sec"] < 0.5

    g1 = sm.parse_gsm8k_prediction("Step 1...\n#### $1,234.00", "1234")
    assert g1 == {"format_compliant": 1, "strict": 1, "relaxed": 1, "sql_intrusion": 0}
    g2 = sm.parse_gsm8k_prediction("SELECT * FROM answers WHERE x = 42", "42")
    assert g2["format_compliant"] == 0 and g2["strict"] == 0 and g2["relaxed"] == 1 and g2["sql_intrusion"] == 1


def test_cosine_schedule_3tier_resume_and_cancellation_free_stats() -> None:
    import benchmarks.sft_multiseed as sm

    # Verbatim _make_cosine_lr_lambda parity (s = step_idx + 1, warmup = round(0.10 * 128) = 13)
    fn = sm._make_cosine_lr_lambda(128, 0.10, 0.10)
    assert abs(fn(0) - 1.0 / 13.0) < 1e-12
    assert abs(fn(12) - 1.0) < 1e-12
    assert abs(fn(127) - 0.10) < 1e-12

    # 3-tier resume hashes: changing pareto_eval/auto_2x preserves base & seed hashes
    h1 = sm.make_resume_hashes(bundle_sha="a" * 64, steps=128, mid_step=64, lr=1.5e-4, min_lr_ratio=0.1, eff_bs=8, micro_bs=2, no_gsm8k_gen=False, pareto_eval="pareto_core", auto_2x=True)
    h2 = sm.make_resume_hashes(bundle_sha="a" * 64, steps=128, mid_step=64, lr=1.5e-4, min_lr_ratio=0.1, eff_bs=8, micro_bs=2, no_gsm8k_gen=False, pareto_eval="full", auto_2x=False)
    assert h1["base"] == h2["base"] and h1["seed"] == h2["seed"] and h1["pareto"] != h2["pareto"]

    # Cancellation-free df=2 t stays strictly positive and accurate even at large t (~58.2)
    t_big = sm._paired_t_df2([1.58, 1.59, 1.60])
    assert t_big["t_stat"] > 200.0 and t_big["p_2s"] > 0.0 and t_big["p_1s"] > 0.0
    # math.ldexp binomial matches exact 2^-128
    assert sm._sign_p_1s(128, 128) == math.ldexp(1.0, -128)
    assert sm._mcnemar_exact_2s([0] * 11, [1] * 11)["p_2s"] == math.ldexp(2.0, -11)


def _assert_nested_close(got: object, exp: object, path: str = "root") -> None:
    if isinstance(exp, bool) or isinstance(got, bool):
        assert type(got) is type(exp) and got == exp, f"{path}: {got!r} != {exp!r}"
    elif isinstance(exp, float) and isinstance(got, (int, float)):
        assert math.isclose(float(got), exp, rel_tol=1e-12, abs_tol=1e-12), f"{path}: {got!r} != {exp!r}"
    elif isinstance(exp, dict) and isinstance(got, dict):
        assert set(got.keys()) == set(exp.keys()), f"{path} keys mismatch"
        for k in exp:
            _assert_nested_close(got[k], exp[k], f"{path}.{k}")
    elif isinstance(exp, list) and isinstance(got, list):
        assert len(got) == len(exp), f"{path} len mismatch"
        for idx, (gv, ev) in enumerate(zip(got, exp, strict=True)):
            _assert_nested_close(gv, ev, f"{path}[{idx}]")
    else:
        assert got == exp, f"{path}: {got!r} != {exp!r}"


def test_offline_stats_zero_diff_vs_committed_results_and_mid_eval_zero_guard() -> None:
    """Recompute all stats offline on committed results/sft_multiseed_qwen25_7b.json -> cross-OS exact parity + mid_eval=0 safety."""
    import copy

    import benchmarks.sft_multiseed as sm

    data = json.loads((REPO_ROOT / "results" / "sft_multiseed_qwen25_7b.json").read_text(encoding="utf-8"))
    recomputed = sm.evaluate_all_stats_and_gates(data["meta"]["seeds"], data["base_eval"], data["seeds"], data["lr_pareto_seed42"])
    orig = data["stats"]
    assert recomputed["verdicts"] == orig["verdicts"]
    _assert_nested_close(recomputed["precondition_4_0"], orig["precondition_4_0"], "precond")
    ax_r, ax_o = recomputed["across_seed_summary"], orig["across_seed_summary"]
    for block in (
        "contrast_family_c1_c2_c3_holm_p_1s",
        "trajectory_pareto_u_mid_vs_ns_final",
        "pareto_seed42",
        "signed_retention_shifts_df2",
        "mmlu_base_correct_vs_wrong_decomposition",
    ):
        _assert_nested_close(ax_r[block], ax_o[block], block)

    # Guard --mid-eval-step 0 (mid_eval/step48_eval absent -> trajectory_pareto is None, no crash)
    seeds_no_mid = copy.deepcopy(data["seeds"])
    for sk in seeds_no_mid:
        for arm in seeds_no_mid[sk]["arms"].values():
            arm["step48_eval"] = None
            arm["mid_eval"] = None
    no_mid_stats = sm.evaluate_all_stats_and_gates(data["meta"]["seeds"], data["base_eval"], seeds_no_mid, data["lr_pareto_seed42"])
    assert no_mid_stats["across_seed_summary"]["trajectory_pareto_u_mid_vs_ns_final"] is None
    assert no_mid_stats["verdicts"] == orig["verdicts"]
