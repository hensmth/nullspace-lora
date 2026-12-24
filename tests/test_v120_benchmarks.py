"""Pure-CPU unit tests for Exp A (benchmarks/baselines_sft.py) and Exp B (benchmarks/continual_4task.py)."""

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


def test_exp_a_and_exp_b_zero_torch_help_and_arm_f_integrity() -> None:
    """Verify baselines_sft.py and continual_4task.py never import torch/HF on module load or --help."""
    probe = (
        "import sys\n"
        "for mod in ('torch', 'transformers', 'peft', 'datasets', 'huggingface_hub', 'safetensors'):\n"
        "    sys.modules[mod] = None\n"
        "import benchmarks.baselines_sft as ea\n"
        "import benchmarks.continual_4task as eb\n"
        "m1 = ea._check_arm_f_location()\n"
        "m2 = eb._check_arm_f_location()\n"
        "assert m1['arm_f_sha256'] == m2['arm_f_sha256'] and m1['arm_f_loc'] in (179, 186)\n"
        "assert ea.parse_args([]).steps == 128\n"
        "assert eb.parse_args([]).steps_per_task == 128\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)
    for script in ("baselines_sft.py", "continual_4task.py"):
        r = subprocess.run(
            [sys.executable, str(REPO_ROOT / "benchmarks" / script), "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "--smoke" in r.stdout and "--resume" in r.stdout and "--offline" in r.stdout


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


def test_exp_a_replay_schedule_and_offline_stats_parity() -> None:
    """Verify deterministic 2-epoch replay schedule and cross-OS exact (<=1e-12) offline recomputation of Exp A stats."""
    import benchmarks.baselines_sft as ea

    sched = ea._make_replay_schedule(42, 64, 128)
    assert len(sched) == 128
    assert sorted(sched[:64]) == list(range(64)) and sorted(sched[64:]) == list(range(64))
    assert sched[63] != sched[64]

    exp2 = json.loads((REPO_ROOT / "results" / "sft_multiseed_qwen25_7b.json").read_text(encoding="utf-8"))
    exp_a = json.loads((REPO_ROOT / "results" / "sft_baselines_qwen25_7b.json").read_text(encoding="utf-8"))
    recomputed = ea.compute_exp_a_stats(exp_a["meta"]["seeds"], exp2, exp_a["seeds"], exp_a["s42_ab_controls"])
    assert recomputed["verdicts"] == exp_a["stats"]["verdicts"]
    _assert_nested_close(recomputed["precondition_4_0"], exp_a["stats"]["precondition_4_0"], "precond")
    _assert_nested_close(recomputed["s3_df2"], exp_a["stats"]["s3_df2"], "s3_df2")
    _assert_nested_close(recomputed["s2_137_2026_df1_diagnostic"], exp_a["stats"]["s2_137_2026_df1_diagnostic"], "s2_diag")


def test_exp_b_parsers_newcombe_cc_and_offline_stats_parity() -> None:
    """Verify T3 PII bool-guard, T4 StrategyQA, 4-task intrusion regex, continuity-corrected McNemar, and Exp B stats parity."""
    import benchmarks.continual_4task as eb

    items = [
        {"entities": [{"entity": "Alice Smith", "types": ["name"]}, {"entity": "Guernsey", "types": ["country"]}]},
        {"entities": [{"entity": "2015-07-26", "types": ["date_of_birth"]}]},
    ]
    preds = [
        '```json\n{"entities": [{"entity": "Alice Smith", "types": ["name"]}, {"entity": "Guernsey", "types": ["country"]}]}\n```',
        '{"entities": [{"entity": true, "types": ["date_of_birth"]}]}',
    ]
    pii_r = eb.score_t3_pii_predictions(items, preds)
    assert pii_r["raw_json_valid"] == 0.5 and pii_r["json_valid"] == 1.0 and pii_r["schema_valid"] == 0.5
    assert pii_r["per_item_em"] == [1, 0] and math.isclose(pii_r["typed_micro_f1"], 4.0 / 5.0)

    sqa_r = eb.score_t4_sqa_predictions(
        [{"answer": "Yes"}, {"answer": "No"}],
        ["Facts: A is true.\nAnswer: Yes", "I think the answer is no."],
    )
    assert sqa_r["strict_em"] == 0.5 and sqa_r["relaxed_em"] == 1.0
    assert eb.parse_gsm8k_4task_intrusion("Step 1: 2 + 2 = 4.\n#### 4") == 0
    assert eb.parse_gsm8k_4task_intrusion("SELECT * FROM users;") == 1
    assert eb.parse_gsm8k_4task_intrusion("def solve(x):\n    return x") == 1
    assert eb.parse_gsm8k_4task_intrusion('{"entities": [{"entity": "x", "types": ["name"]}]}') == 1
    assert eb.parse_gsm8k_4task_intrusion("Facts: Sky is blue.\nAnswer: Yes") == 1

    # Continuity-corrected Newcombe phi keeps non-zero CI width when k == 0
    bits = [1] * 60 + [0] * 40
    mc0 = eb._mcnemar_exact_2s_cc(bits, bits)
    assert mc0["p_2s"] == 1.0 and mc0["newcombe_ci95"][0] < 0.0 < mc0["newcombe_ci95"][1]

    # Cross-OS exact (<=1e-12 libm tolerance) offline recomputation of committed results/continual_4task_qwen25_7b.json
    exp_b = json.loads((REPO_ROOT / "results" / "continual_4task_qwen25_7b.json").read_text(encoding="utf-8"))
    recomputed = eb.compute_exp_b_stats(exp_b["meta"]["seeds"], exp_b["base_eval"], exp_b["seeds"])
    assert recomputed["verdicts"] == exp_b["stats"]["verdicts"]
    for block in ("eb1_compounding_leak", "eb2a_continuous_retention", "eb2b_discrete_rescue", "eb3_ns_vs_olora", "eb4_diagonal_plasticity", "secondary_t4_discrete"):
        _assert_nested_close(recomputed[block], exp_b["stats"][block], block)
