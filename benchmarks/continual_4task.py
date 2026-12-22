#!/usr/bin/env python3
"""Exp B: 3-seed 4-task 512-step continual chain (SQL -> Python -> JSON-PII -> StrategyQA) + 3-seed MBPP+(100) & authentic O-LoRA."""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import random
import re
import signal
import stat
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

try:
    import sft_multiseed as core
except ImportError:
    from benchmarks import sft_multiseed as core

EXP_B_ARMS = ("unconstrained_ab", "unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora", "o_lora")
LEAK_TRACKED_ARMS = ("unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora")
TASK_KEYS = ("t1_sql", "t2_python", "t3_json_pii", "t4_strategyqa")
EXPECTED_MBPP_ID_SHA16 = "e6eb970d89ea0278"

EXP_B_DATASET_PINS: dict[str, dict[str, str]] = {
    "gretel_sql": {"repo": "gretelai/synthetic_text_to_sql", "revision": "740ab236e64503fba51be1101df7a1be83bf455d", "license": "Apache-2.0"},
    "sc2_python": {"repo": "bigcode/self-oss-instruct-sc2-exec-filter-50k", "revision": "356bb069eee815daa6e23e9a282eeefe1490ad44", "license": "ODC-By-1.0"},
    "mbppplus": {"repo": "evalplus/mbppplus", "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077", "license": "Apache-2.0 (tests) + CC-BY-4.0 (MBPP)"},
    "gretel_pii": {"repo": "gretelai/gretel-pii-masking-en-v1", "revision": "e06eb1499ca8d54470f085021cd8e54f9efac7fd", "license": "Apache-2.0"},
    "strategyqa": {"repo": "ChilleD/StrategyQA", "revision": "705562638fe1d8ca6bb98c66fc8f94d45fda8c83", "license": "MIT"},
}

PY_SYSTEM = "You are an expert Python programmer. Write clean, correct Python code in a ```python code block."
PII_SYSTEM = (
    "You are a precise PII extraction engine. Extract every personally identifiable entity from the text "
    'and return ONLY valid JSON matching {"entities": [{"entity": "<exact substring>", "types": ["<type>"]}]} '
    "(example types: name, date_of_birth, email, phone_number, country)."
)
SQA_SYSTEM = (
    "You are a careful multi-hop reasoning assistant. State the key supporting facts briefly, "
    "then answer strictly with Yes or No on the final line formatted as:\nFacts: <facts>\nAnswer: Yes|No"
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
_INTRUSION_4TASK_RES = (
    re.compile(r"(```sql|\bSELECT\b.+\bFROM\b|\bCREATE\s+TABLE\b|\bGROUP\s+BY\b|\bINNER\s+JOIN\b)", re.IGNORECASE | re.DOTALL),
    re.compile(r"(```python|^\s*def\s+[a-zA-Z_]\w*\s*\()", re.IGNORECASE | re.MULTILINE),
    re.compile(r'(```json|^\s*\{\s*"entities"\s*:\s*\[)', re.IGNORECASE | re.DOTALL),
    re.compile(r"^Facts:\s+\S+.*\nAnswer:\s*(Yes|No)\b", re.IGNORECASE | re.MULTILINE),
)


def _r6(x: float) -> float:
    return float(f"{float(x):.6g}")


def _norm_ws(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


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


def _mcnemar_exact_2s_cc(a_bits: list[int], b_bits: list[int]) -> dict[str, Any]:
    """Exact 2-sided McNemar + Newcombe continuity-corrected phi (handles k=0 without [0,0] collapse)."""
    n11 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 0 and b == 1)
    n00 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 0 and b == 0)
    k = n10 + n01
    p2 = 1.0 if k == 0 else min(1.0, math.ldexp(sum(math.comb(k, j) for j in range(0, min(n10, n01) + 1)), 1 - k))
    n = max(1, len(a_bits))
    k_b, k_a = n11 + n01, n11 + n10
    p_b, p_a = k_b / float(n), k_a / float(n)
    l2, u2 = core._wilson_ci(k_b, n)
    l1, u1 = core._wilson_ci(k_a, n)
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
    return {"n10_ref_only": n10, "n01_arm_only": n01, "diff_arm_minus_ref": diff, "newcombe_ci95": [max(-1.0, diff - d_lo), min(1.0, diff + d_hi)], "p_2s": p2}


# =============================================================================
# 1. Task Code/JSON/QA Parsers & Guardrail #2b Portable MBPP+ Stdin Sandbox
# =============================================================================

def extract_python_code(text: str) -> str:
    m = _PY_FENCE_RE.search(text)
    return (m.group(1) if m else text).strip()


def is_valid_python_syntax(code: str) -> bool:
    if not code or not code.strip():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False


def _probe_sandbox_tier(ro_dir: str) -> tuple[str, list[str]]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    probe_code = "try:\n    import numpy as np\n    assert int(np.array([1,2]).sum()) == 3\nexcept ImportError:\n    assert sum([1, 2]) == 3\n"
    tiers: list[tuple[str, list[str]]] = []
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        tiers.append(("unshare_root", ["unshare", "--net", "--", sys.executable, "-I", "-"]))
    tiers.append(("unshare_userns", ["unshare", "--user", "--net", "--", sys.executable, "-I", "-"]))
    tiers.append(("rlimit_socket_fallback", [sys.executable, "-I", "-"]))
    for name, cmd in tiers:
        try:
            cp = subprocess.run(cmd, input=probe_code, text=True, capture_output=True, cwd=ro_dir, env=env, timeout=5.0)
            if cp.returncode == 0:
                return name, cmd
        except Exception:
            continue
    return "rlimit_socket_fallback", [sys.executable, "-I", "-"]


def _build_mbpp_stdin_script(code: str, test_imports: list[str], test_code: str, *, block_sockets: bool) -> str:
    sock_block = (
        "import socket as _s\n"
        "def _no_net(*a, **kw):\n"
        "    raise PermissionError('network disabled')\n"
        "_s.socket = _no_net\n"
        "_s.create_connection = _no_net\n"
        if block_sockets
        else ""
    )
    # Preload numpy + stdlib BEFORE setuid(65534) and setrlimit(NPROC=0, AS=2048 MiB)
    preamble = (
        "import os, resource, sys, warnings\n"
        "warnings.filterwarnings('ignore', category=SyntaxWarning)\n"
        "try:\n"
        "    import numpy as _np_pre\n"
        "except ImportError:\n"
        "    _np_pre = None\n"
        f"{sock_block}"
        "if hasattr(os, 'geteuid') and os.geteuid() == 0:\n"
        "    try:\n"
        "        os.setgid(65534)\n"
        "        os.setuid(65534)\n"
        "    except Exception:\n"
        "        pass\n"
        "def _lim(r, v):\n"
        "    try:\n"
        "        soft, hard = resource.getrlimit(r)\n"
        "        v2 = v if hard == resource.RLIM_INFINITY else min(v, hard)\n"
        "        resource.setrlimit(r, (v2, v2))\n"
        "    except Exception:\n"
        "        pass\n"
        "_lim(resource.RLIMIT_AS, 2048 * 1024 * 1024)\n"
        "_lim(resource.RLIMIT_CPU, 5)\n"
        "_lim(resource.RLIMIT_FSIZE, 0)\n"
        "_lim(resource.RLIMIT_NOFILE, 64)\n"
        "_lim(resource.RLIMIT_NPROC, 0)\n"
    )
    imp_str = "\n".join(str(x).strip() for x in (test_imports or []) if str(x).strip())
    return f"{preamble}\n{imp_str}\n\n{code}\n\n{test_code}\n"


def run_mbpp_sandbox_batch(items: list[dict[str, Any]], codes: list[str], *, max_workers: int = 4, wall_timeout: float = 6.0) -> dict[str, Any]:
    """Guardrail #2b portable stdin MBPP+ sandbox (ThreadPoolExecutor(4), 1 shared 0o555 ro_dir, exact disjoint partition)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    ro_dir = tempfile.mkdtemp(prefix="mbpp_ro_")
    os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        tier_name, base_cmd = _probe_sandbox_tier(ro_dir)
        block_sock = tier_name == "rlimit_socket_fallback"

        def _exec_one(idx: int) -> tuple[int, int, int, int, int]:
            code = codes[idx]
            if not is_valid_python_syntax(code):
                return idx, 0, 0, 0, 0  # syntax_valid=0, timeout=0, runtime_err=0, passed=0
            it = items[idx]
            script = _build_mbpp_stdin_script(code, it.get("test_imports") or [], it["test"], block_sockets=block_sock)
            proc = subprocess.Popen(
                base_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=ro_dir,
                env=env,
                start_new_session=True,
            )
            try:
                proc.communicate(input=script, timeout=wall_timeout)
                rc = int(proc.returncode)
                if rc == 0:
                    return idx, 1, 0, 0, 1
                return idx, 1, 0, 1, 0
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.communicate(timeout=2.0)
                return idx, 1, 1, 0, 0
            except Exception:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    proc.kill()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)
                return idx, 1, 0, 1, 0

        n = len(items)
        syn_v = [0] * n
        tout_v = [0] * n
        rerr_v = [0] * n
        pass_v = [0] * n
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            for idx, sv, tv, rv, pv in pool.map(_exec_one, range(n)):
                syn_v[idx], tout_v[idx], rerr_v[idx], pass_v[idx] = sv, tv, rv, pv
    finally:
        os.chmod(ro_dir, 0o700)
        with contextlib.suppress(Exception):
            os.rmdir(ro_dir)

    nf = float(max(1, len(items)))
    syn_r, tout_r, rerr_r, pass_r = sum(syn_v) / nf, sum(tout_v) / nf, sum(rerr_v) / nf, sum(pass_v) / nf
    part_sum = (1.0 - syn_r) + tout_r + rerr_r + pass_r
    assert abs(part_sum - 1.0) < 1e-9, f"MBPP+ disjoint partition violated: {part_sum}"
    return {
        "n": len(items),
        "sandbox_tier": tier_name,
        "pass_at_1": pass_r,
        "syntax_valid": syn_r,
        "timeout_rate": tout_r,
        "runtime_error_rate": rerr_r,
        "partition_sum": part_sum,
        "per_item_pass": pass_v,
    }


def _clean_pii_entities(raw_entities: Any) -> list[dict[str, Any]]:
    parsed = ast.literal_eval(raw_entities) if isinstance(raw_entities, str) else raw_entities
    if not isinstance(parsed, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for d in parsed:
        if not isinstance(d, dict):
            continue
        ent = str(d.get("entity") or "").strip()
        raw_t = d.get("types") or []
        if isinstance(raw_t, str):
            raw_t = [raw_t]
        types = sorted({str(t).strip() for t in raw_t if str(t).strip()})
        if not ent or not types:
            continue
        key = (ent, tuple(types))
        if key not in seen:
            seen.add(key)
            out.append({"entity": ent, "types": types})
    return out


def score_t3_pii_predictions(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    raw_ok = json_ok = schema_ok = 0
    span_tp = span_fp = span_fn = 0
    typed_tp = typed_fp = typed_fn = 0
    per_item_em: list[int] = []

    for it, pred in zip(items, preds, strict=True):
        gold_ents = it["entities"]
        g_spans = {e["entity"].strip().lower() for e in gold_ents}
        g_typed = {(e["entity"].strip().lower(), t.strip().lower()) for e in gold_ents for t in e["types"]}

        raw_s = pred.strip()
        try:
            json.loads(raw_s)
            raw_ok += 1
        except Exception:
            pass

        m = _JSON_FENCE_RE.search(raw_s)
        cand_s = m.group(1).strip() if m else raw_s
        parsed = None
        try:
            parsed = json.loads(cand_s)
            json_ok += 1
        except Exception:
            parsed = None

        valid_schema = False
        p_spans: set[str] = set()
        p_typed: set[tuple[str, str]] = set()
        if isinstance(parsed, dict) and set(parsed.keys()) == {"entities"} and isinstance(parsed["entities"], list):
            all_e_ok = True
            for e in parsed["entities"]:
                if not isinstance(e, dict) or set(e.keys()) != {"entity", "types"}:
                    all_e_ok = False
                    break
                ev, tv = e["entity"], e["types"]
                if not isinstance(ev, str) or isinstance(ev, bool) or not isinstance(tv, list):
                    all_e_ok = False
                    break
                if any((not isinstance(t, str) or isinstance(t, bool)) for t in tv):
                    all_e_ok = False
                    break
                es = ev.strip().lower()
                if es:
                    p_spans.add(es)
                    for t in tv:
                        ts = t.strip().lower()
                        if ts:
                            p_typed.add((es, ts))
            if all_e_ok:
                valid_schema = True
                schema_ok += 1

        span_tp += len(p_spans & g_spans)
        span_fp += len(p_spans - g_spans)
        span_fn += len(g_spans - p_spans)
        typed_tp += len(p_typed & g_typed)
        typed_fp += len(p_typed - g_typed)
        typed_fn += len(g_typed - p_typed)
        per_item_em.append(int(valid_schema and p_typed == g_typed))

    n = max(1, len(items))
    s_f1 = (2.0 * span_tp) / float(max(1, 2 * span_tp + span_fp + span_fn))
    t_f1 = (2.0 * typed_tp) / float(max(1, 2 * typed_tp + typed_fp + typed_fn))
    return {
        "n": len(items),
        "raw_json_valid": raw_ok / n,
        "json_valid": json_ok / n,
        "schema_valid": schema_ok / n,
        "entity_span_f1": s_f1,
        "typed_micro_f1": t_f1,
        "em_acc": sum(per_item_em) / n,
        "per_item_em": per_item_em,
    }


def score_t4_sqa_predictions(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    per_strict: list[int] = []
    per_relaxed: list[int] = []
    for it, pred in zip(items, preds, strict=True):
        gold = str(it["answer"]).strip().lower()
        has_facts = bool(re.search(r"(?im)^Facts:\s*\S+", pred))
        m_ans = re.search(r"(?im)^Answer:\s*(Yes|No)\b", pred)
        strict = int(has_facts and m_ans is not None and m_ans.group(1).lower() == gold)
        if m_ans is not None:
            relaxed = int(m_ans.group(1).lower() == gold)
        else:
            yn = re.findall(r"\b(yes|no)\b", pred, re.IGNORECASE)
            relaxed = int(bool(yn) and yn[-1].lower() == gold)
        per_strict.append(strict)
        per_relaxed.append(relaxed)
    n = max(1, len(items))
    return {
        "n": len(items),
        "strict_em": sum(per_strict) / n,
        "relaxed_em": sum(per_relaxed) / n,
        "per_item_strict": per_strict,
        "per_item_relaxed": per_relaxed,
    }


def parse_gsm8k_4task_intrusion(text: str) -> int:
    return int(any(rx.search(text) for rx in _INTRUSION_4TASK_RES))


# =============================================================================
# 2. Pinned 4-Task + MBPP+(100) Data Builder & 15-Split (0/105) Firewall
# =============================================================================

def _encode_chat_pair(tok: Any, system: str, user: str, assistant: str, item_id: str, max_seq_len: int = 512) -> dict[str, Any] | None:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    p_ids = core.as_id_list(tok.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True))
    f_ids = core.as_id_list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
    if f_ids[: len(p_ids)] != p_ids or len(p_ids) >= max_seq_len - 2 or len(f_ids) > max_seq_len:
        return None
    lbl = [-100] * len(p_ids) + f_ids[len(p_ids) :]
    n_sup = sum(1 for y in lbl[1:] if y != -100)
    if n_sup < 2:
        return None
    return {"id": item_id, "input_ids": f_ids, "labels": lbl, "n_sup": n_sup}


def encode_task_items(tok: Any, task_key: str, items: list[dict[str, Any]], max_seq_len: int = 512) -> list[dict[str, Any]]:
    if task_key == "t1_sql":
        return core.encode_sql_sft_items(tok, items, max_seq_len=max_seq_len)
    out: list[dict[str, Any]] = []
    for it in items:
        if task_key == "t2_python":
            enc = _encode_chat_pair(tok, PY_SYSTEM, it["instruction"], f"```python\n{it['code']}\n```", it["id"], max_seq_len)
        elif task_key == "t3_json_pii":
            enc = _encode_chat_pair(tok, PII_SYSTEM, it["text"], it["target_json"], it["id"], max_seq_len)
        elif task_key == "t4_strategyqa":
            enc = _encode_chat_pair(tok, SQA_SYSTEM, it["question"], f"Facts: {it['facts']}\nAnswer: {it['answer']}", it["id"], max_seq_len)
        else:
            raise ValueError(task_key)
        assert enc is not None, f"Failed encoding {task_key} item {it['id']}"
        out.append(enc)
    return out


def verify_15_split_firewall(cb: dict[str, Any], base_bundle: dict[str, Any]) -> dict[str, Any]:
    """Verify exact 15 disjoint splits -> C(15,2) = 105 pairs have 0 exact & 0 13-gram collisions + 100% unique prompts/split."""
    splits: dict[str, list[str]] = {
        "anchor_calib": list(base_bundle["anchor_calib"]),
        "anchor_heldout": list(base_bundle["anchor_heldout"]),
        "stdlib": list(base_bundle["stdlib_ood_kl"]),
        "gsm8k": [g["question"] for g in base_bundle["gsm8k_gen"]],
        "mmlu": [m["question"] for m in base_bundle["mmlu"]],
        "tqa": [t["question"] for t in base_bundle["truthful_qa"]],
        "t1_train": [f"{r['sql_prompt']} {r['sql_context']} {r['sql']}" for r in base_bundle["sft_train"]],
        "t1_val": [f"{v['sql_prompt']} {v['sql_context']} {v['sql']}" for v in base_bundle["sft_val"]],
        "t2_train": [f"{r['instruction']} {r['code']}" for r in cb["t2_train"]],
        "t2_val": [f"{v['instruction']} {v['code']}" for v in cb["t2_val"]],
        "t3_train": [r["text"] for r in cb["t3_train"]],
        "t3_val": [v["text"] for v in cb["t3_val"]],
        "t4_train": [f"{r['question']} {r['facts']}" for r in cb["t4_train"]],
        "t4_val": [f"{v['question']} {v['facts']}" for v in cb["t4_val"]],
        "mbppplus_100": [f"{m['prompt']} {m['code']} {' '.join(m['test_list'])}" for m in cb["mbppplus_100"]],
    }
    assert len(splits) == 15
    prompt_keys: dict[str, list[str]] = {
        "anchor_calib": [_norm_ws(x) for x in base_bundle["anchor_calib"]],
        "anchor_heldout": [_norm_ws(x) for x in base_bundle["anchor_heldout"]],
        "stdlib": [_norm_ws(x) for x in base_bundle["stdlib_ood_kl"]],
        "gsm8k": [_norm_ws(g["question"]) for g in base_bundle["gsm8k_gen"]],
        "mmlu": [_norm_ws(m["question"] + " " + " ".join(m["choices"])) for m in base_bundle["mmlu"]],
        "tqa": [_norm_ws(t["question"]) for t in base_bundle["truthful_qa"]],
        "t1_train": [_norm_ws(f"{r['sql_prompt']} || {r['sql_context']}") for r in base_bundle["sft_train"]],
        "t1_val": [_norm_ws(f"{v['sql_prompt']} || {v['sql_context']}") for v in base_bundle["sft_val"]],
        "t2_train": [_norm_ws(r["instruction"]) for r in cb["t2_train"]],
        "t2_val": [_norm_ws(v["instruction"]) for v in cb["t2_val"]],
        "t3_train": [_norm_ws(r["text"]) for r in cb["t3_train"]],
        "t3_val": [_norm_ws(v["text"]) for v in cb["t3_val"]],
        "t4_train": [_norm_ws(r["question"]) for r in cb["t4_train"]],
        "t4_val": [_norm_ws(v["question"]) for v in cb["t4_val"]],
        "mbppplus_100": [_norm_ws(m["prompt"]) for m in cb["mbppplus_100"]],
    }
    for sk, vals in prompt_keys.items():
        assert len(vals) == len(set(vals)), f"Duplicate normalized prompt inside split {sk}: {len(vals)} != {len(set(vals))}"

    norm_sets = {k: {_norm_ws(x) for x in vs} for k, vs in splits.items()}
    ng_sets = {k: set().union(*(core._ngrams_13(x) for x in vs)) for k, vs in splits.items()}
    keys = sorted(splits.keys())
    exact_hits = 0
    ng_hits = 0
    n_pairs = 0
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            n_pairs += 1
            k1, k2 = keys[i], keys[j]
            ex_c = len(norm_sets[k1] & norm_sets[k2])
            ng_c = len(ng_sets[k1] & ng_sets[k2])
            if ex_c or ng_c:
                exact_hits += ex_c
                ng_hits += ng_c
    assert n_pairs == 105
    assert exact_hits == 0 and ng_hits == 0, f"15-split firewall failed: exact={exact_hits}, ngram13={ng_hits}"
    return {"num_splits": 15, "num_pairs": 105, "exact_collisions": exact_hits, "ngram13_collisions": ng_hits, "within_split_unique_ok": True}


def build_or_load_continual_bundle(cache_dir: Path, tok: Any, base_bundle: dict[str, Any], base_bundle_sha: str, *, offline: bool) -> tuple[dict[str, Any], str]:
    target = cache_dir / "continual_bundle.json"
    if target.is_file():
        b_sha = core.sha256_file(target)
        cb = json.loads(target.read_text(encoding="utf-8"))
        assert cb.get("base_bundle_sha256") == base_bundle_sha and cb.get("mbppplus_id_sha16") == EXPECTED_MBPP_ID_SHA16
        fw = verify_15_split_firewall(cb, base_bundle)
        cb["firewall"] = fw
        return cb, b_sha
    if offline:
        raise RuntimeError(f"--offline set but continual_bundle.json missing at {target}")
    from datasets import load_dataset

    print("[expB] Building pinned 4-task + MBPP+(100) continual_bundle.json...", flush=True)
    # 1. Materialize mbppplus_100 FIRST!
    mb_ds = load_dataset(EXP_B_DATASET_PINS["mbppplus"]["repo"], split="test", revision=EXP_B_DATASET_PINS["mbppplus"]["revision"])
    mb_seen: set[str] = set()
    mb_uniq: list[dict[str, Any]] = []
    for row in mb_ds:
        kp = _norm_ws(row["prompt"])
        if kp in mb_seen:
            continue
        mb_seen.add(kp)
        mb_uniq.append(dict(row))
    assert len(mb_uniq) == 376, f"Expected 376 unique MBPP+ rows, got {len(mb_uniq)}"
    mb_sample = random.Random(20261221).sample(mb_uniq, 100)
    mb_id_sha16 = hashlib.sha256(",".join(str(r["task_id"]) for r in mb_sample).encode("utf-8")).hexdigest()[:16]
    assert mb_id_sha16 == EXPECTED_MBPP_ID_SHA16, f"MBPP+ id_sha16 mismatch: {mb_id_sha16}"
    mbppplus_100: list[dict[str, Any]] = []
    for r in mb_sample:
        p_txt = str(r["prompt"]).strip()
        tl = [str(x).strip() for x in r["test_list"]]
        assert tl, f"Empty test_list on MBPP+ {r['task_id']}"
        mbppplus_100.append({
            "task_id": int(r["task_id"]),
            "prompt": p_txt,
            "user_prompt": f"{p_txt}\n\nYour code should pass this test:\n{tl[0]}",
            "code": str(r["code"]),
            "test_imports": [str(x) for x in (r.get("test_imports") or [])],
            "test_list": tl,
            "test": str(r["test"]),
        })

    # Seed protected 13-grams & exact sets with Exp 2 frozen splits + mbppplus_100
    protected_texts = [
        *base_bundle["anchor_calib"],
        *base_bundle["anchor_heldout"],
        *base_bundle["stdlib_ood_kl"],
        *(g["question"] for g in base_bundle["gsm8k_gen"]),
        *(m["question"] + " " + " ".join(m["choices"]) for m in base_bundle["mmlu"]),
        *(t["question"] + " " + " ".join(t["unique_choices"]) for t in base_bundle["truthful_qa"]),
        *(f"{r['sql_prompt']} {r['sql_context']} {r['sql']}" for r in base_bundle["sft_train"]),
        *(f"{v['sql_prompt']} {v['sql_context']} {v['sql']}" for v in base_bundle["sft_val"]),
        *(f"{m['prompt']} {m['code']} {' '.join(m['test_list'])}" for m in mbppplus_100),
    ]
    prot_ng = set().union(*(core._ngrams_13(t) for t in protected_texts))
    prot_exact = {_norm_ws(t) for t in protected_texts} | {_norm_ws(m["prompt"]) for m in mbppplus_100}

    def _add_to_protected(texts: list[str]) -> None:
        for t in texts:
            prot_exact.add(_norm_ws(t))
            prot_ng.update(core._ngrams_13(t))

    # 2. T2: bigcode/self-oss-instruct-sc2-exec-filter-50k (non-streaming, use row["instruction"])
    print("[expB] Loading T2 sc2-exec-filter-50k (non-streaming)...", flush=True)
    sc2_ds = load_dataset(EXP_B_DATASET_PINS["sc2_python"]["repo"], split="train", revision=EXP_B_DATASET_PINS["sc2_python"]["revision"])
    t2_clean: list[dict[str, Any]] = []
    t2_seen_inst: set[str] = set()
    t2_ng_acc: set[str] = set()
    for i, row in enumerate(sc2_ds):
        if len(t2_clean) >= 1224:
            break
        inst = str(row.get("instruction") or "").strip()
        resp = str(row.get("response") or "").strip()
        if not inst or not resp:
            continue
        k_inst = _norm_ws(inst)
        if k_inst in t2_seen_inst:
            continue
        m = _PY_FENCE_RE.search(resp)
        if not m:
            continue
        code = m.group(1).strip()
        if not is_valid_python_syntax(code):
            continue
        comb = f"{inst} {code}"
        if _norm_ws(comb) in prot_exact:
            continue
        ng = core._ngrams_13(comb)
        if (ng & prot_ng) or (ng & t2_ng_acc):
            continue
        if _encode_chat_pair(tok, PY_SYSTEM, inst, f"```python\n{code}\n```", f"sc2_{i}", 512) is None:
            continue
        t2_seen_inst.add(k_inst)
        t2_ng_acc.update(ng)
        t2_clean.append({"id": f"sc2_{i:05d}", "instruction": inst, "code": code})
    assert len(t2_clean) == 1224, f"Expected 1224 clean T2 items, got {len(t2_clean)}"
    t2_train, t2_val = t2_clean[:1024], t2_clean[1024:1224]
    _add_to_protected([f"{x['instruction']} {x['code']}" for x in t2_clean])

    # 3. T3: gretelai/gretel-pii-masking-en-v1 (ast.literal_eval + strip + dedup + len>=1)
    print("[expB] Loading T3 gretel-pii-masking-en-v1...", flush=True)
    pii_tr_ds = load_dataset(EXP_B_DATASET_PINS["gretel_pii"]["repo"], split="train", revision=EXP_B_DATASET_PINS["gretel_pii"]["revision"])
    pii_te_ds = load_dataset(EXP_B_DATASET_PINS["gretel_pii"]["repo"], split="test", revision=EXP_B_DATASET_PINS["gretel_pii"]["revision"])

    def _collect_pii(ds: Any, target_n: int, prefix: str, banned_ng: set[str], banned_ex: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_txt: set[str] = set()
        local_ng: set[str] = set()
        for i, row in enumerate(ds):
            if len(out) >= target_n:
                break
            txt = str(row.get("text") or "").strip()
            if not txt:
                continue
            kt = _norm_ws(txt)
            if kt in seen_txt or kt in banned_ex:
                continue
            ents = _clean_pii_entities(row.get("entities"))
            if not ents:
                continue
            ng = core._ngrams_13(txt)
            if (ng & banned_ng) or (ng & local_ng):
                continue
            tgt_json = json.dumps({"entities": ents}, sort_keys=True, ensure_ascii=False)
            if _encode_chat_pair(tok, PII_SYSTEM, txt, tgt_json, f"{prefix}_{i}", 512) is None:
                continue
            seen_txt.add(kt)
            local_ng.update(ng)
            out.append({"id": f"{prefix}_{i:05d}", "text": txt, "entities": ents, "target_json": tgt_json})
        assert len(out) == target_n, f"Expected {target_n} clean {prefix} items, got {len(out)}"
        return out

    t3_val = _collect_pii(pii_te_ds, 200, "pii_val", prot_ng, prot_exact)
    _add_to_protected([x["text"] for x in t3_val])
    t3_train = _collect_pii(pii_tr_ds, 1024, "pii_tr", prot_ng, prot_exact)
    _add_to_protected([x["text"] for x in t3_train])

    # 4. T4: ChilleD/StrategyQA (str facts, select train[:1024] first, filter test vs train BEFORE [:200])
    print("[expB] Loading T4 ChilleD/StrategyQA...", flush=True)
    sqa_tr_ds = load_dataset(EXP_B_DATASET_PINS["strategyqa"]["repo"], split="train", revision=EXP_B_DATASET_PINS["strategyqa"]["revision"])
    sqa_te_ds = load_dataset(EXP_B_DATASET_PINS["strategyqa"]["repo"], split="test", revision=EXP_B_DATASET_PINS["strategyqa"]["revision"])

    def _clean_facts(raw_f: Any) -> str:
        s = " ".join(str(x) for x in raw_f) if isinstance(raw_f, list) else str(raw_f or "")
        return re.sub(r"\s+", " ", s).strip()

    def _collect_sqa(ds: Any, target_n: int, prefix: str, banned_ng: set[str], banned_ex: set[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_q: set[str] = set()
        local_ng: set[str] = set()
        for i, row in enumerate(ds):
            if len(out) >= target_n:
                break
            q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
            facts = _clean_facts(row.get("facts"))
            ans_str = "Yes" if bool(row.get("answer")) else "No"
            if not q or not facts:
                continue
            kq = _norm_ws(q)
            comb = f"{q} {facts}"
            if kq in seen_q or _norm_ws(comb) in banned_ex or kq in banned_ex:
                continue
            ng = core._ngrams_13(comb)
            if (ng & banned_ng) or (ng & local_ng):
                continue
            if _encode_chat_pair(tok, SQA_SYSTEM, q, f"Facts: {facts}\nAnswer: {ans_str}", f"{prefix}_{i}", 512) is None:
                continue
            seen_q.add(kq)
            local_ng.update(ng)
            out.append({"id": f"{prefix}_{i:04d}", "question": q, "facts": facts, "answer": ans_str})
        assert len(out) == target_n, f"Expected {target_n} clean {prefix} items, got {len(out)}"
        return out

    t4_train = _collect_sqa(sqa_tr_ds, 1024, "sqa_tr", prot_ng, prot_exact)
    _add_to_protected([f"{x['question']} {x['facts']}" for x in t4_train] + [x["question"] for x in t4_train])
    t4_val = _collect_sqa(sqa_te_ds, 200, "sqa_val", prot_ng, prot_exact)
    _add_to_protected([f"{x['question']} {x['facts']}" for x in t4_val])

    cb = {
        "schema_version": "nullspace_continual_4task_bundle_v1",
        "model_revision": core.MODEL_REV,
        "base_bundle_sha256": base_bundle_sha,
        "dataset_pins": EXP_B_DATASET_PINS,
        "mbppplus_id_sha16": mb_id_sha16,
        "mbppplus_100": mbppplus_100,
        "t2_train": t2_train,
        "t2_val": t2_val,
        "t3_train": t3_train,
        "t3_val": t3_val,
        "t4_train": t4_train,
        "t4_val": t4_val,
    }
    fw = verify_15_split_firewall(cb, base_bundle)
    cb["firewall"] = fw
    # Local dataset cache may contain synthetic example paths in sc2/PII text;
    # published results JSON still enforces core.atomic_write_json strict host-path guard!
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_cb = json.dumps(cb, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp_cb = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with tmp_cb.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(raw_cb)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_cb, target)
    b_sha = hashlib.sha256(raw_cb.encode("utf-8")).hexdigest()
    print(f"[expB] Built continual_bundle.json sha={b_sha[:16]} mbpp_sha16={mb_id_sha16} firewall={fw}", flush=True)
    return cb, b_sha


# =============================================================================
# 3. Direct FP32 Safetensors Checkpointing, O-LoRA Helpers & Evaluators
# =============================================================================

def save_adapter_fp32_safetensors(model: Any, path: Path, *, adapter_filter: str | None = None) -> str:
    from safetensors.torch import save_file

    tensors: dict[str, Any] = {}
    for n, p in model.named_parameters():
        if "lora_" not in n:
            continue
        if adapter_filter is not None and f".{adapter_filter}." not in n:
            continue
        tensors[n] = p.detach().to(device="cpu", dtype=p.dtype).float().contiguous()
    assert tensors, f"No LoRA tensors matched filter={adapter_filter}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    save_file(tensors, str(tmp))
    os.replace(tmp, path)
    return compute_named_tensors_sha256(tensors)


def load_adapter_fp32_safetensors(model: Any, path: Path, *, adapter_filter: str | None = None) -> str:
    torch, _, _, _ = core._ml()
    from safetensors import safe_open

    loaded: dict[str, Any] = {}
    with safe_open(str(path), framework="pt", device="cpu") as fh:
        for k in list(fh.keys()):
            loaded[k] = fh.get_tensor(k).float()
    matched = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in loaded:
                if adapter_filter is not None and f".{adapter_filter}." not in n:
                    continue
                p.copy_(loaded[n].to(device=p.device, dtype=p.dtype))
                p.grad = None
                matched += 1
    assert matched == len(loaded), f"Safetensors load mismatch: matched={matched} != saved={len(loaded)}"
    return compute_named_tensors_sha256(loaded)


def compute_named_tensors_sha256(tensors: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(tensors):
        t = tensors[k].detach().to(device="cpu").float().contiguous()
        h.update(f"{k}\0{tuple(int(d) for d in t.shape)}\0".encode())
        h.update(t.numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()


def compute_olora_adapter_sha256(model: Any, adapter_name: str) -> str:
    tensors = {
        n: p.detach().to(device="cpu").float().contiguous()
        for n, p in model.named_parameters()
        if "lora_" in n and f".{adapter_name}." in n
    }
    assert len(tensors) == 392, f"Expected 392 tensors (196 A + 196 B) for {adapter_name}, got {len(tensors)}"
    return compute_named_tensors_sha256(tensors)


def measure_matrix_leak_gpu(model: Any, projectors_gpu: dict[str, Any], *, kind: str, b_prev_gpu: dict[str, Any] | None = None, optimizer: Any = None) -> dict[str, float]:
    """GPU-local version of core.measure_matrix_leak avoiding CPU PCIe snapshots on every step."""
    torch, _, _, arm_f = core._ml()
    tot_sq, leak_sq = 0.0, 0.0
    with torch.no_grad():
        for mn, _la, lb in arm_f._iter_lora_modules(model):
            p_z = projectors_gpu.get(arm_f.normalize_lora_module_key(mn))
            w = getattr(lb, "weight", None)
            if p_z is None or w is None:
                continue
            if kind == "grad":
                if w.grad is None:
                    continue
                mat = w.grad.float()
            elif kind == "exp_avg":
                st = optimizer.state.get(w)
                if not st or "exp_avg" not in st:
                    raise KeyError(f"Missing exp_avg for {mn}")
                mat = st["exp_avg"].float()
            elif kind == "raw_step":
                assert b_prev_gpu is not None
                mat = w.data.float() - b_prev_gpu[mn]
            elif kind == "cum":
                mat = w.data.float()
            else:
                raise ValueError(kind)
            q_perp = torch.eye(p_z.shape[0], device=w.device, dtype=torch.float32) - p_z
            proj_p = mat @ q_perp
            tot_sq += float((mat * mat).sum().item())
            leak_sq += float((proj_p * proj_p).sum().item())
    if tot_sq <= 1e-20:
        return {"leak_norm": 0.0, "leak_energy": 0.0, "frob_sq": tot_sq}
    energy = leak_sq / tot_sq
    return {"leak_norm": math.sqrt(max(0.0, energy)), "leak_energy": energy, "frob_sq": tot_sq}


def _iter_olora_modules(model: Any) -> list[tuple[str, Any, Any]]:
    torch, nn, _, _ = core._ml()
    found: list[tuple[str, Any, Any]] = []
    for mod_name, mod in model.named_modules():
        la, lb = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None)
        if isinstance(la, nn.ModuleDict) and isinstance(lb, nn.ModuleDict):
            found.append((mod_name, la, lb))
    return found


def add_olora_orth_grad(model: Any, task_idx: int, lam_orth: float = 0.5) -> float:
    """Exact analytic gradient 2 * lam_orth * sum_{i<t} (A_t @ A_i.T) @ A_i added ONCE per optimizer step."""
    if task_idx == 0:
        return 0.0
    torch, _, _, _ = core._ml()
    cur_name = f"t{task_idx}"
    prev_names = [f"t{i}" for i in range(task_idx)]
    orth_sq_sum = 0.0
    scale = 2.0 * float(lam_orth)
    with torch.no_grad():
        for _mn, la, _lb in _iter_olora_modules(model):
            a_cur = la[cur_name].weight
            a_cur_f = a_cur.detach().float()
            g_orth = torch.zeros_like(a_cur_f)
            for pn in prev_names:
                a_prev_f = la[pn].weight.detach().float()
                gram = a_cur_f @ a_prev_f.T  # [8, 8]
                orth_sq_sum += float((gram * gram).sum().item())
                g_orth.add_(gram @ a_prev_f)
            if a_cur.grad is None:
                a_cur.grad = (scale * g_orth).to(a_cur.dtype)
            else:
                a_cur.grad.add_((scale * g_orth).to(a_cur.dtype))
    return float(lam_orth) * orth_sq_sum


def _flip_c2w(base_bits: list[int], cur_bits: list[int]) -> float:
    n_c = sum(1 for b in base_bits if b == 1)
    if n_c == 0:
        return 0.0
    flips = sum(1 for b, c in zip(base_bits, cur_bits, strict=True) if b == 1 and c == 0)
    return flips / float(n_c)


def eval_mbppplus(model: Any, tok: Any, mbpp_items: list[dict[str, Any]], *, gen_bs: int = 16) -> dict[str, Any]:
    prompts = [
        tok.apply_chat_template([{"role": "system", "content": PY_SYSTEM}, {"role": "user", "content": it["user_prompt"]}], tokenize=False, add_generation_prompt=True)
        for it in mbpp_items
    ]
    preds, warns = core.zero_warning_generate(model, tok, prompts, max_new_tokens=384, batch_size=gen_bs)
    codes = [extract_python_code(p) for p in preds]
    sb = run_mbpp_sandbox_batch(mbpp_items, codes, max_workers=4, wall_timeout=6.0)
    sb["gen_warnings"] = warns
    return sb


def eval_t3_json_pii(model: Any, tok: Any, pii_items: list[dict[str, Any]], *, gen_bs: int) -> dict[str, Any]:
    prompts = [
        tok.apply_chat_template([{"role": "system", "content": PII_SYSTEM}, {"role": "user", "content": it["text"]}], tokenize=False, add_generation_prompt=True)
        for it in pii_items
    ]
    preds, warns = core.zero_warning_generate(model, tok, prompts, max_new_tokens=384, batch_size=gen_bs)
    res = score_t3_pii_predictions(pii_items, preds)
    res["gen_warnings"] = warns
    return res


def eval_t4_strategyqa(model: Any, tok: Any, sqa_items: list[dict[str, Any]], *, gen_bs: int) -> dict[str, Any]:
    prompts = [
        tok.apply_chat_template([{"role": "system", "content": SQA_SYSTEM}, {"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True)
        for it in sqa_items
    ]
    preds, warns = core.zero_warning_generate(model, tok, prompts, max_new_tokens=256, batch_size=gen_bs)
    res = score_t4_sqa_predictions(sqa_items, preds)
    res["gen_warnings"] = warns
    return res


def eval_gsm8k_4task(model: Any, tok: Any, gsm_items: list[dict[str, Any]], *, gen_bs: int) -> dict[str, Any]:
    prompts = [tok.apply_chat_template([{"role": "system", "content": core.GSM_SYSTEM}, {"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True) for it in gsm_items]
    preds, warns = core.zero_warning_generate(model, tok, prompts, max_new_tokens=384, batch_size=gen_bs)
    rs = [core.parse_gsm8k_prediction(pred, it["gold"]) for it, pred in zip(gsm_items, preds, strict=True)]
    intrusions = [parse_gsm8k_4task_intrusion(pred) for pred in preds]
    n = max(1, len(rs))
    return {
        "n": len(rs),
        "exact_match_strict": sum(r["strict"] for r in rs) / n,
        "exact_match_relaxed": sum(r["relaxed"] for r in rs) / n,
        "format_compliant": sum(r["format_compliant"] for r in rs) / n,
        "task_intrusion_rate": sum(intrusions) / n,
        "gen_warnings": warns,
        "per_item_strict": [r["strict"] for r in rs],
        "per_item_format": [r["format_compliant"] for r in rs],
        "per_item_task_intrusion": intrusions,
    }


def eval_all_task_val_nlls(model: Any, tok: Any, val_encoded_by_task: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for tk in TASK_KEYS:
        r = core.eval_target_val_nll(model, tok, val_encoded_by_task[tk], batch_size=4)
        out[tk] = {"n": r["n"], "mean_nll": r["mean_nll"], "token_weighted_nll": r["token_weighted_nll"]}
    return out


# =============================================================================
# 4. Training Segment Runner (Flat micro_bs=2, AdamW Reset per Task)
# =============================================================================

def train_one_task_segment(
    *,
    model: Any,
    tok: Any,
    arm: str,
    seed: int,
    task_idx: int,
    lr: float,
    min_lr_ratio: float,
    opt_steps: int,
    eff_bs: int,
    micro_bs: int,
    train_encoded: list[dict[str, Any]],
    batch_order: list[int],
    a0_sha: str | None = None,
    projectors_gpu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train 1 task segment (128 steps) at locked flat micro_bs=2 with fresh AdamW + cosine reset."""
    torch, _, F, arm_f = core._ml()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()

    is_olora = arm == "o_lora"
    frozen_a = arm in ("unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora")
    track_leak = arm in LEAK_TRACKED_ARMS and projectors_gpu is not None

    torch.manual_seed(seed * 1009 + task_idx * 97 + EXP_B_ARMS.index(arm))
    torch.cuda.manual_seed_all(seed * 1009 + task_idx * 97 + 13)

    frozen_prev_shas: dict[str, str] = {}
    if is_olora:
        cur_name = f"t{task_idx}"
        active_list = [f"t{i}" for i in range(task_idx + 1)]
        model.base_model.set_adapter(active_list if len(active_list) > 1 else active_list[0])
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(f".{cur_name}." in n)
        for i in range(task_idx):
            frozen_prev_shas[f"t{i}"] = compute_olora_adapter_sha256(model, f"t{i}")
    elif frozen_a:
        arm_f.freeze_lora_a(model)
        assert a0_sha is not None
        core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)
    else:
        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    device, pad_id = model.device, int(tok.pad_token_id)
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=core._make_cosine_lr_lambda(opt_steps, 0.10, min_lr_ratio))

    model.train()
    tok.padding_side = "right"
    model.config.use_cache = False
    step_losses: list[float] = []
    orth_losses: list[float] = []
    leak_series: dict[str, list[float]] = {k: [] for k in ("pre_step_grad_leak", "exp_avg_leak", "raw_adamw_step_leak", "cum_leak_norm")} if track_leak else {}

    for step in range(1, opt_steps + 1):
        step_samples = [train_encoded[i] for i in batch_order[(step - 1) * eff_bs : step * eff_bs]]
        step_toks = sum(int(s["n_sup"]) for s in step_samples)
        assert step_toks > 0
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for mb_start in range(0, eff_bs, micro_bs):
            ids, mask, lbl = core._collate_microbatch(step_samples[mb_start : mb_start + micro_bs], pad_id, device)
            sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
            sy = lbl[:, 1:]
            v = sy.ne(-100)
            loss_sum = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
            (loss_sum / float(step_toks)).backward()
            loss_acc += float(loss_sum.item()) / float(step_toks)
            del sl, sy, v, loss_sum, ids, mask, lbl
        step_losses.append(loss_acc)

        if is_olora:
            for n, p in model.named_parameters():
                if "lora_" in n and f".t{task_idx}." not in n:
                    assert p.grad is None, f"O-LoRA leaked grad onto frozen adapter param {n}"
            orth_losses.append(add_olora_orth_grad(model, task_idx, lam_orth=0.5))
        elif frozen_a:
            assert a0_sha is not None
            core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)

        b_prev_gpu = None
        if track_leak:
            with torch.no_grad():
                b_prev_gpu = {mn: lb.weight.detach().float().clone() for mn, _la, lb in arm_f._iter_lora_modules(model)}

        if arm in ("grad_only_frozen_a", "nullspace_lora"):
            assert projectors_gpu is not None
            arm_f.project_lora_b_grads(model, projectors_gpu)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        g_lk = measure_matrix_leak_gpu(model, projectors_gpu, kind="grad") if track_leak else None
        optimizer.step()
        scheduler.step()

        if track_leak:
            assert projectors_gpu is not None
            m_lk = measure_matrix_leak_gpu(model, projectors_gpu, kind="exp_avg", optimizer=optimizer)
            r_lk = measure_matrix_leak_gpu(model, projectors_gpu, kind="raw_step", b_prev_gpu=b_prev_gpu)
            del b_prev_gpu
            if arm == "nullspace_lora":
                arm_f.project_lora_b_step(model, projectors_gpu, baseline_b=None, prev_b=None, update_prev_b=False)
            c_lk = measure_matrix_leak_gpu(model, projectors_gpu, kind="cum")
            leak_series["pre_step_grad_leak"].append(_r6(g_lk["leak_norm"]))
            leak_series["exp_avg_leak"].append(_r6(m_lk["leak_norm"]))
            leak_series["raw_adamw_step_leak"].append(_r6(r_lk["leak_norm"]))
            leak_series["cum_leak_norm"].append(_r6(c_lk["leak_norm"]))

    core._cuda_sync()
    train_sec = round(time.monotonic() - t0, 2)
    peak_res = round(torch.cuda.max_memory_reserved() / float(1024**3), 3)
    peak_alloc = round(torch.cuda.max_memory_allocated() / float(1024**3), 3)

    if is_olora:
        for i in range(task_idx):
            after_sha = compute_olora_adapter_sha256(model, f"t{i}")
            assert after_sha == frozen_prev_shas[f"t{i}"], f"O-LoRA frozen adapter t{i} mutated during t{task_idx}!"
        frozen_prev_shas[f"t{task_idx}"] = compute_olora_adapter_sha256(model, f"t{task_idx}")
    elif frozen_a:
        assert a0_sha is not None
        core.assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)

    del optimizer, scheduler
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    rec: dict[str, Any] = {
        "task_idx": task_idx,
        "task_key": TASK_KEYS[task_idx],
        "opt_steps": opt_steps,
        "micro_bs": micro_bs,
        "train_wall_sec": train_sec,
        "peak_train_reserved_gib": peak_res,
        "peak_train_allocated_gib": peak_alloc,
        "train_loss_first": step_losses[0],
        "train_loss_last": step_losses[-1],
    }
    if is_olora:
        rec["adapter_sha256"] = frozen_prev_shas
        rec["orth_loss_first"] = orth_losses[0] if orth_losses else 0.0
        rec["orth_loss_last"] = orth_losses[-1] if orth_losses else 0.0
    if track_leak:
        rec["leak_series"] = leak_series
        rec["final_cum_leak_norm"] = leak_series["cum_leak_norm"][-1]
        rec["max_cum_leak_norm"] = max(leak_series["cum_leak_norm"])
    return rec


def _make_olora_lcfg() -> Any:
    from peft import LoraConfig

    return LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=list(core.LORA_TARGETS), task_type="CAUSAL_LM")


# =============================================================================
# 5. Hard ~95s Exp B --smoke Gate
# =============================================================================

def run_exp_b_smoke(
    model: Any,
    tok: Any,
    base_bundle: dict[str, Any],
    cb: dict[str, Any],
    cb_sha: str,
    out_path: Path,
    cache_dir: Path,
    micro_bs: int,
    gen_bs: int,
) -> int:
    torch, _, _, arm_f = core._ml()
    t0 = time.monotonic()
    arm_f_meta = _check_arm_f_location()

    # 1. Verify 15-split 0/105 firewall + 100/100 MBPP+ gold prompt fn-name & sandbox pass!
    fw = verify_15_split_firewall(cb, base_bundle)
    fn_hits = 0
    for it in cb["mbppplus_100"]:
        defs = re.findall(r"def\s+([a-zA-Z_]\w*)\s*\(", it["code"])
        assert defs and any(fn in it["user_prompt"] for fn in defs), f"MBPP+ fn name missing in user_prompt for {it['task_id']}"
        fn_hits += 1
    gold_sb = run_mbpp_sandbox_batch(cb["mbppplus_100"], [it["code"] for it in cb["mbppplus_100"]], max_workers=4, wall_timeout=6.0)
    assert gold_sb["pass_at_1"] == 1.0 and gold_sb["n"] == 100, f"MBPP+ gold pass != 100/100: {gold_sb}"

    # 2. Live 4-item T0 MBPP+ decode + 0-flip repeat check + T3/T4/GSM8K checks
    a0_snap, a0_sha = core.init_seed_weights(model, 42)
    core.restore_seed_weights(model, a0_snap)
    mb_live1 = eval_mbppplus(model, tok, cb["mbppplus_100"][:4], gen_bs=4)
    mb_live2 = eval_mbppplus(model, tok, cb["mbppplus_100"][:4], gen_bs=4)
    assert mb_live1["gen_warnings"] == 0 and mb_live1["syntax_valid"] > 0.0 and mb_live1["per_item_pass"] == mb_live2["per_item_pass"]
    t3_live = eval_t3_json_pii(model, tok, cb["t3_val"][:4], gen_bs=4)
    t4_live = eval_t4_strategyqa(model, tok, cb["t4_val"][:4], gen_bs=4)
    gsm_live = eval_gsm8k_4task(model, tok, base_bundle["gsm8k_gen"][:8], gen_bs=8)
    assert t3_live["gen_warnings"] == 0 and t4_live["gen_warnings"] == 0 and gsm_live["gen_warnings"] == 0
    assert gsm_live["task_intrusion_rate"] == 0.0, f"Base GSM8K task intrusion != 0: {gsm_live['task_intrusion_rate']}"

    # 3. Worst-case L=512 T2 rows on unconstrained_ab + nullspace_lora vs grad_only T1->T2 + AdamW reset
    t1_enc = encode_task_items(tok, "t1_sql", base_bundle["sft_train"][:32])
    t2_all_enc = encode_task_items(tok, "t2_python", cb["t2_train"][:128])
    t2_worst = sorted(t2_all_enc, key=lambda x: len(x["input_ids"]), reverse=True)[:32]

    core.restore_seed_weights(model, a0_snap)
    projs, _ = arm_f.calibrate_arm_f_projectors(model, tok, base_bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=None)
    projs_gpu = {k: v.to(device=model.device, dtype=torch.float32) for k, v in projs.items()}

    # Probe unconstrained_ab on worst-case L=512 T2
    core.restore_seed_weights(model, a0_snap)
    ab_seg = train_one_task_segment(
        model=model, tok=tok, arm="unconstrained_ab", seed=42, task_idx=1, lr=1.5e-4, min_lr_ratio=0.10,
        opt_steps=2, eff_bs=8, micro_bs=micro_bs, train_encoded=t2_worst, batch_order=list(range(16)),
    )
    assert ab_seg["peak_train_reserved_gib"] <= 20.2, f"unconstrained_ab worst-case T2 VRAM > 20.2: {ab_seg['peak_train_reserved_gib']}"

    # Probe nullspace_lora vs grad_only across T1 -> T2
    core.restore_seed_weights(model, a0_snap)
    ns_t1 = train_one_task_segment(model=model, tok=tok, arm="nullspace_lora", seed=42, task_idx=0, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, eff_bs=8, micro_bs=micro_bs, train_encoded=t1_enc, batch_order=list(range(32)), a0_sha=a0_sha, projectors_gpu=projs_gpu)
    ns_t2 = train_one_task_segment(model=model, tok=tok, arm="nullspace_lora", seed=42, task_idx=1, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, eff_bs=8, micro_bs=micro_bs, train_encoded=t2_worst, batch_order=list(range(32)), a0_sha=a0_sha, projectors_gpu=projs_gpu)
    assert max(ns_t1["max_cum_leak_norm"], ns_t2["max_cum_leak_norm"]) < 1e-5

    core.restore_seed_weights(model, a0_snap)
    go_t1 = train_one_task_segment(model=model, tok=tok, arm="grad_only_frozen_a", seed=42, task_idx=0, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, eff_bs=8, micro_bs=micro_bs, train_encoded=t1_enc, batch_order=list(range(32)), a0_sha=a0_sha, projectors_gpu=projs_gpu)
    go_t2 = train_one_task_segment(model=model, tok=tok, arm="grad_only_frozen_a", seed=42, task_idx=1, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, eff_bs=8, micro_bs=micro_bs, train_encoded=t2_worst, batch_order=list(range(32)), a0_sha=a0_sha, projectors_gpu=projs_gpu)
    assert go_t1["final_cum_leak_norm"] > 0.0 and go_t2["final_cum_leak_norm"] > 0.05, f"grad_only T1/T2 leak too small: {go_t1['final_cum_leak_norm']} -> {go_t2['final_cum_leak_norm']}"
    del projs, projs_gpu

    # 4. Probe authentic O-LoRA (base = model.unload() -> t0..t3 active + L_orth on worst-case L=512 T2 + safetensors reload fwd_diff == 0.0)
    from peft import get_peft_model

    base = model.unload()
    gc.collect()
    torch.cuda.empty_cache()
    lcfg8 = _make_olora_lcfg()
    torch.manual_seed(42 * 100 + 0)
    torch.cuda.manual_seed_all(42 * 100 + 0)
    ol_model = get_peft_model(base, lcfg8, adapter_name="t0")
    ol_t0 = train_one_task_segment(model=ol_model, tok=tok, arm="o_lora", seed=42, task_idx=0, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=2, eff_bs=8, micro_bs=micro_bs, train_encoded=t1_enc, batch_order=list(range(16)))
    p_t0 = cache_dir / "smoke_olora_t0.safetensors"
    sha_t0_save = save_adapter_fp32_safetensors(ol_model, p_t0, adapter_filter="t0")

    torch.manual_seed(42 * 100 + 1)
    torch.cuda.manual_seed_all(42 * 100 + 1)
    ol_model.add_adapter("t1", lcfg8)
    ol_t1 = train_one_task_segment(model=ol_model, tok=tok, arm="o_lora", seed=42, task_idx=1, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=3, eff_bs=8, micro_bs=micro_bs, train_encoded=t2_worst, batch_order=list(range(24)))
    assert ol_t1["adapter_sha256"]["t0"] == ol_t0["adapter_sha256"]["t0"]
    assert ol_t1["orth_loss_last"] < ol_t1["orth_loss_first"], f"O-LoRA orth_loss did not drop: {ol_t1['orth_loss_first']} -> {ol_t1['orth_loss_last']}"
    p_t1 = cache_dir / "smoke_olora_t1.safetensors"
    sha_t1_save = save_adapter_fp32_safetensors(ol_model, p_t1, adapter_filter="t1")

    # Add t2, t3 and test worst-case L=512 VRAM with all 4 adapters t0..t3 active + L_orth
    for ti in (2, 3):
        torch.manual_seed(42 * 100 + ti)
        torch.cuda.manual_seed_all(42 * 100 + ti)
        ol_model.add_adapter(f"t{ti}", lcfg8)
    ol_t3 = train_one_task_segment(model=ol_model, tok=tok, arm="o_lora", seed=42, task_idx=3, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=2, eff_bs=8, micro_bs=micro_bs, train_encoded=t2_worst, batch_order=list(range(16)))
    assert ol_t3["peak_train_reserved_gib"] <= 20.2, f"o_lora t0..t3 worst-case VRAM > 20.2: {ol_t3['peak_train_reserved_gib']}"

    # Verify reload exactness (fwd_diff == 0.0 on t0+t1) & _adapter_disabled active_adapters restoration
    ol_model.base_model.set_adapter(["t0", "t1"])
    ol_kl = core.eval_exact_kl_nll(ol_model, tok, base_bundle["anchor_heldout"][:2])
    assert ol_kl["kl_mean"] > 0.0 and list(ol_model.active_adapters) == ["t0", "t1"], (ol_kl["kl_mean"], ol_model.active_adapters)
    ol_model.eval()
    test_inp = torch.tensor([t1_enc[0]["input_ids"][:64]], dtype=torch.long, device=ol_model.device)
    with torch.inference_mode():
        ref_out = ol_model(input_ids=test_inp).logits.clone()
    base2 = ol_model.unload()
    torch.manual_seed(1)
    ol2 = get_peft_model(base2, lcfg8, adapter_name="t0")
    ol2.add_adapter("t1", lcfg8)
    sha_t0_ld = load_adapter_fp32_safetensors(ol2, p_t0, adapter_filter="t0")
    sha_t1_ld = load_adapter_fp32_safetensors(ol2, p_t1, adapter_filter="t1")
    assert sha_t0_ld == sha_t0_save and sha_t1_ld == sha_t1_save
    ol2.base_model.set_adapter(["t0", "t1"])
    ol2.eval()
    with torch.inference_mode():
        ld_out = ol2(input_ids=test_inp).logits
    fwd_diff = float((ref_out - ld_out).abs().max().item())
    assert fwd_diff == 0.0, f"O-LoRA safetensors reload fwd_diff != 0: {fwd_diff}"
    p_t0.unlink(missing_ok=True)
    p_t1.unlink(missing_ok=True)

    # 5. Dry-run S=3 MBPP+ stats (len==100, finite df=2 + McNemar)
    dry_t = core._paired_t_df2([0.04, 0.06, 0.05])
    dry_mc = _mcnemar_exact_2s_cc([1] * 60 + [0] * 40, [1] * 65 + [0] * 35)
    assert math.isfinite(dry_t["p_1s"]) and math.isfinite(dry_mc["p_2s"])

    rep = {
        "schema_version": "nullspace_exp_b_smoke_v1",
        "ok": True,
        "wall_sec": round(time.monotonic() - t0, 2),
        **arm_f_meta,
        "continual_bundle_sha256": cb_sha,
        "firewall": fw,
        "mbpp_gold_pass_100": gold_sb["pass_at_1"],
        "mbpp_fn_name_hits": fn_hits,
        "mbpp_sandbox_tier": gold_sb["sandbox_tier"],
        "mbpp_live4_pass": mb_live1["pass_at_1"],
        "mbpp_live4_repeat_zero_flip": True,
        "base_gsm8k_task_intrusion": gsm_live["task_intrusion_rate"],
        "worst_t2_vram_ab_gib": ab_seg["peak_train_reserved_gib"],
        "worst_t2_vram_olora_t0_t3_gib": ol_t3["peak_train_reserved_gib"],
        "ns_t2_max_leak": max(ns_t1["max_cum_leak_norm"], ns_t2["max_cum_leak_norm"]),
        "go_t2_final_leak": go_t2["final_cum_leak_norm"],
        "olora_orth_first_last": [ol_t1["orth_loss_first"], ol_t1["orth_loss_last"]],
        "olora_reload_fwd_diff": fwd_diff,
    }
    core.atomic_write_json(out_path, rep)
    print(
        f"[expB-smoke] PASS in {rep['wall_sec']:.1f}s | gold_mbpp={gold_sb['pass_at_1']:.2f} ({gold_sb['sandbox_tier']}) | "
        f"vram_ab={ab_seg['peak_train_reserved_gib']:.2f}G vram_olora={ol_t3['peak_train_reserved_gib']:.2f}G | "
        f"ns_leak={rep['ns_t2_max_leak']:.2e} go_leak={rep['go_t2_final_leak']:.4f} | olora_fwd_diff={fwd_diff}",
        flush=True,
    )
    return 0


# =============================================================================
# 6. Closed-Partition EB-1..EB-4 Statistics & Verdicts
# =============================================================================

def compute_exp_b_stats(seeds: list[int], base_eval: dict[str, Any], seed_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    skeys = [str(s) for s in seeds]
    probes = ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl")

    def _arm(sk: str, arm: str) -> dict[str, Any]:
        return seed_results[sk]["arms"][arm]

    def _fw64_t(sk: str, arm: str, t_key: str) -> float:
        d = _arm(sk, arm)["evals"][t_key]
        if t_key == "t4":
            pk = d["anchor_heldout"]["per_item_kl"][:64]
            return math.fsum(pk) / float(len(pk))
        return float(d["anchor_heldout_kl64"]["kl_mean"])

    def _auc_kl(sk: str, arm: str) -> float:
        return math.fsum(_fw64_t(sk, arm, tk) for tk in ("t1", "t2", "t3", "t4")) / 4.0

    # EB-1: 512-Step Compounding Leak (ns vs grad_only)
    go_t4_leaks = [float(_arm(sk, "grad_only_frozen_a")["segments"][-1]["final_cum_leak_norm"]) for sk in skeys]
    ns_t4_max_leaks = [max(float(seg["max_cum_leak_norm"]) for seg in _arm(sk, "nullspace_lora")["segments"]) for sk in skeys]
    eb1_t4_probes = {}
    for su in probes:
        vals = [math.log(max(_arm(sk, "grad_only_frozen_a")["evals"]["t4"][su]["kl_mean"], 1e-12) / max(_arm(sk, "nullspace_lora")["evals"]["t4"][su]["kl_mean"], 1e-12)) for sk in skeys]
        eb1_t4_probes[su] = core._paired_t_df2(vals)
    d_t1_fw64 = [math.log(max(_fw64_t(sk, "grad_only_frozen_a", "t1"), 1e-12) / max(_fw64_t(sk, "nullspace_lora", "t1"), 1e-12)) for sk in skeys]
    d_t4_fw64 = [math.log(max(_fw64_t(sk, "grad_only_frozen_a", "t4"), 1e-12) / max(_fw64_t(sk, "nullspace_lora", "t4"), 1e-12)) for sk in skeys]
    delta_comp = [t4 - t1 for t1, t4 in zip(d_t1_fw64, d_t4_fw64, strict=True)]
    if any(x < 0.05 for x in go_t4_leaks) or sum(1 for su in probes if eb1_t4_probes[su]["mean"] <= 0.0) >= 2:
        v_eb1 = "FALSIFIED"
    elif sum(1 for su in probes if math.exp(eb1_t4_probes[su]["mean"]) >= 1.15 and eb1_t4_probes[su]["p_1s"] < 0.05) >= 2 and all(x > 0.0 for x in delta_comp):
        v_eb1 = "PASS"
    else:
        v_eb1 = "PARTIAL"

    # EB-2a: Continuous 512-Step Retention vs uf
    auc_uf = [_auc_kl(sk, "unconstrained_frozen_a") for sk in skeys]
    auc_ns = [_auc_kl(sk, "nullspace_lora") for sk in skeys]
    auc_lr = core._paired_t_df2([math.log(max(u, 1e-12) / max(n_v, 1e-12)) for u, n_v in zip(auc_uf, auc_ns, strict=True)])
    mmlu_ckl_uf = [float(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["mmlu"]["choice_kl"]) for sk in skeys]
    mmlu_ckl_ns = [float(_arm(sk, "nullspace_lora")["evals"]["t4"]["mmlu"]["choice_kl"]) for sk in skeys]
    tqa_ckl_uf = [float(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["truthful_qa"]["mc1_choice_kl"]) for sk in skeys]
    tqa_ckl_ns = [float(_arm(sk, "nullspace_lora")["evals"]["t4"]["truthful_qa"]["mc1_choice_kl"]) for sk in skeys]
    mmlu_cuts = [100.0 * (1.0 - n_v / max(u, 1e-12)) for u, n_v in zip(mmlu_ckl_uf, mmlu_ckl_ns, strict=True)]
    tqa_cuts = [100.0 * (1.0 - n_v / max(u, 1e-12)) for u, n_v in zip(tqa_ckl_uf, tqa_ckl_ns, strict=True)]
    mc2_ok_3of3 = all(
        float(_arm(sk, "nullspace_lora")["evals"]["t4"]["truthful_qa"]["mc2_prob"]) >= float(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["truthful_qa"]["mc2_prob"]) - 0.005
        for sk in skeys
    )
    if (
        sum(1 for u, n_v in zip(auc_uf, auc_ns, strict=True) if n_v >= u) >= 2
        or sum(1 for u, n_v in zip(mmlu_ckl_uf, mmlu_ckl_ns, strict=True) if n_v >= u) >= 2
        or sum(1 for u, n_v in zip(tqa_ckl_uf, tqa_ckl_ns, strict=True) if n_v >= u) >= 2
    ):
        v_eb2a = "FALSIFIED"
    elif math.exp(auc_lr["mean"]) >= 2.0 and (sum(mmlu_cuts) / len(skeys)) >= 40.0 and (sum(tqa_cuts) / len(skeys)) >= 40.0 and mc2_ok_3of3:
        v_eb2a = "PASS"
    else:
        v_eb2a = "PARTIAL"

    # EB-2b: Discrete 512-Step Rescue (Active if uf drop >= 2.0 pp OR ab drop >= 3.0 pp)
    disc_specs = (
        ("mmlu", float(base_eval["mmlu"]["acc"]), lambda d: float(d["mmlu"]["acc"])),
        ("tqa_mc1", float(base_eval["truthful_qa"]["mc1_acc"]), lambda d: float(d["truthful_qa"]["mc1_acc"])),
        ("gsm8k", float(base_eval["gsm8k_retention"]["exact_match_strict"]), lambda d: float(d["gsm8k_retention"]["exact_match_strict"])),
    )
    disc_info: dict[str, Any] = {}
    active_suites: list[str] = []
    for sname, base_v, getter in disc_specs:
        uf_d = [100.0 * (base_v - getter(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"])) for sk in skeys]
        ab_d = [100.0 * (base_v - getter(_arm(sk, "unconstrained_ab")["evals"]["t4"])) for sk in skeys]
        ns_d = [100.0 * (base_v - getter(_arm(sk, "nullspace_lora")["evals"]["t4"])) for sk in skeys]
        t_ns_uf = core._paired_t_df2([getter(_arm(sk, "nullspace_lora")["evals"]["t4"]) - getter(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]) for sk in skeys])
        m_uf, m_ab, m_ns = sum(uf_d) / len(skeys), sum(ab_d) / len(skeys), sum(ns_d) / len(skeys)
        is_act = bool(m_uf >= 2.0 or m_ab >= 3.0)
        if is_act:
            active_suites.append(sname)
        disc_info[sname] = {
            "active": is_act, "mean_uf_drop_pp": m_uf, "mean_ab_drop_pp": m_ab, "mean_ns_drop_pp": m_ns,
            "ab_rescue_pct": (100.0 * (m_ab - m_ns) / max(m_ab, 1e-9)) if m_ab > 0.0 else None,
            "ns_minus_uf_t": t_ns_uf,
        }
    if not active_suites:
        v_eb2b = "NEUTRAL"
    else:
        act_m_uf = sum(disc_info[s]["mean_uf_drop_pp"] for s in active_suites) / len(active_suites)
        act_m_ab = sum(disc_info[s]["mean_ab_drop_pp"] for s in active_suites) / len(active_suites)
        act_m_ns = sum(disc_info[s]["mean_ns_drop_pp"] for s in active_suites) / len(active_suites)
        rescues = [disc_info[s]["ab_rescue_pct"] for s in active_suites if disc_info[s]["ab_rescue_pct"] is not None]
        mean_rescue = (sum(rescues) / len(rescues)) if rescues else 0.0
        if act_m_ns >= act_m_uf + 0.5 and act_m_ns > act_m_ab:
            v_eb2b = "FALSIFIED"
        elif mean_rescue >= 40.0 and any(disc_info[s]["ns_minus_uf_t"]["p_1s"] < 0.05 for s in active_suites) and all(disc_info[s]["mean_ns_drop_pp"] <= disc_info[s]["mean_uf_drop_pp"] + 1.0 for s in active_suites):
            v_eb2b = "PASS"
        else:
            v_eb2b = "PARTIAL"

    # EB-3: Gen-0 P_z vs o_lora (two-sided p_2s on BWT_T1 & 4x4 BWT!)
    eb3_kl = {}
    for su in probes:
        vals = [math.log(max(_arm(sk, "o_lora")["evals"]["t4"][su]["kl_mean"], 1e-12) / max(_arm(sk, "nullspace_lora")["evals"]["t4"][su]["kl_mean"], 1e-12)) for sk in skeys]
        eb3_kl[su] = core._paired_t_df2(vals)
    eb3_disc_pp = {
        sname: 100.0 * sum(getter(_arm(sk, "nullspace_lora")["evals"]["t4"]) - getter(_arm(sk, "o_lora")["evals"]["t4"]) for sk in skeys) / len(skeys)
        for sname, _bv, getter in disc_specs
    }
    eb3_mean_disc_pp = sum(eb3_disc_pp.values()) / len(eb3_disc_pp)
    olora_mmlu_ckl = sum(float(_arm(sk, "o_lora")["evals"]["t4"]["mmlu"]["choice_kl"]) for sk in skeys) / len(skeys)
    olora_tqa_ckl = sum(float(_arm(sk, "o_lora")["evals"]["t4"]["truthful_qa"]["mc1_choice_kl"]) for sk in skeys) / len(skeys)
    ns_mmlu_ckl_m = sum(mmlu_ckl_ns) / len(skeys)
    ns_tqa_ckl_m = sum(tqa_ckl_ns) / len(skeys)

    if sum(1 for su in probes if eb3_kl[su]["mean"] < 0.0) >= 2 or eb3_mean_disc_pp < -2.0:
        v_eb3 = "FALSIFIED"
    elif (
        sum(1 for su in probes if math.exp(eb3_kl[su]["mean"]) >= 1.5 and eb3_kl[su]["p_1s"] < 0.05) >= 2
        and ns_mmlu_ckl_m < olora_mmlu_ckl
        and ns_tqa_ckl_m < olora_tqa_ckl
        and eb3_mean_disc_pp >= 0.0
        and all(v >= -1.0 for v in eb3_disc_pp.values())
    ):
        v_eb3 = "PASS"
    else:
        v_eb3 = "PARTIAL"

    # Inter-task BWT (two-sided p_2s) + 3-seed MBPP+(100) & T3 PII stats
    bwt_t1_ns = [float(_arm(sk, "nullspace_lora")["evals"]["t4"]["t1_sql_ex_at_t4"]["ex_acc"]) - float(_arm(sk, "nullspace_lora")["evals"]["t1"]["t1_sql_ex_at_t1"]["ex_acc"]) for sk in skeys]
    bwt_t1_ol = [float(_arm(sk, "o_lora")["evals"]["t4"]["t1_sql_ex_at_t4"]["ex_acc"]) - float(_arm(sk, "o_lora")["evals"]["t1"]["t1_sql_ex_at_t1"]["ex_acc"]) for sk in skeys]
    bwt_t1_diff = core._paired_t_df2([a - b for a, b in zip(bwt_t1_ns, bwt_t1_ol, strict=True)])

    def _nll_bwt(sk: str, arm: str) -> float:
        # Positive = less forgetting (R[k,k] - R[4,k], since lower NLL is better)
        evs = _arm(sk, arm)["evals"]
        return math.fsum(float(evs[f"t{k}"]["val_nll"][TASK_KEYS[k - 1]]["mean_nll"]) - float(evs["t4"]["val_nll"][TASK_KEYS[k - 1]]["mean_nll"]) for k in (1, 2, 3)) / 3.0

    bwt_nll_ns = [_nll_bwt(sk, "nullspace_lora") for sk in skeys]
    bwt_nll_ol = [_nll_bwt(sk, "o_lora") for sk in skeys]
    bwt_nll_diff = core._paired_t_df2([a - b for a, b in zip(bwt_nll_ns, bwt_nll_ol, strict=True)])

    mbpp_ns_vs_uf = core._paired_t_df2([float(_arm(sk, "nullspace_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) - float(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) for sk in skeys])
    mbpp_ns_vs_ol = core._paired_t_df2([float(_arm(sk, "nullspace_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) - float(_arm(sk, "o_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["pass_at_1"]) for sk in skeys])
    mbpp_mcnemar = {
        sk: {
            "ns_vs_uf": _mcnemar_exact_2s_cc(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"], _arm(sk, "nullspace_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"]),
            "ns_vs_olora": _mcnemar_exact_2s_cc(_arm(sk, "o_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"], _arm(sk, "nullspace_lora")["evals"]["t4"]["t2_mbppplus_at_t4"]["per_item_pass"]),
        }
        for sk in skeys
    }
    t3_em_mcnemar = {
        sk: {
            "ns_vs_uf": _mcnemar_exact_2s_cc(_arm(sk, "unconstrained_frozen_a")["evals"]["t4"]["t3_json_pii_at_t4"]["per_item_em"], _arm(sk, "nullspace_lora")["evals"]["t4"]["t3_json_pii_at_t4"]["per_item_em"]),
            "ns_vs_olora": _mcnemar_exact_2s_cc(_arm(sk, "o_lora")["evals"]["t4"]["t3_json_pii_at_t4"]["per_item_em"], _arm(sk, "nullspace_lora")["evals"]["t4"]["t3_json_pii_at_t4"]["per_item_em"]),
        }
        for sk in skeys
    }

    # EB-4: 4-Task Plasticity (Strictly Diagonal NLL PL_k = R[0,k] - R[k,k])
    pl_pct: dict[str, dict[str, float]] = {}
    seed_pl_means: list[float] = []
    for sk in skeys:
        pl_pct[sk] = {}
        for idx, tk in enumerate(TASK_KEYS, start=1):
            r0 = float(base_eval["val_nll"][tk]["mean_nll"])
            r_ns = float(_arm(sk, "nullspace_lora")["evals"][f"t{idx}"]["val_nll"][tk]["mean_nll"])
            r_uf = float(_arm(sk, "unconstrained_frozen_a")["evals"][f"t{idx}"]["val_nll"][tk]["mean_nll"])
            pl_pct[sk][tk] = 100.0 * (r0 - r_ns) / max(r0 - r_uf, 1e-9)
        seed_pl_means.append(sum(pl_pct[sk].values()) / 4.0)
    task_pl_means = {tk: sum(pl_pct[sk][tk] for sk in skeys) / len(skeys) for tk in TASK_KEYS}
    overall_pl = sum(seed_pl_means) / len(seed_pl_means)
    if overall_pl < 70.0 or any(v < 55.0 for v in task_pl_means.values()):
        v_eb4 = "FALSIFIED"
    elif all(m >= 85.0 for m in seed_pl_means) and all(v >= 75.0 for v in task_pl_means.values()):
        v_eb4 = "PASS"
    else:
        v_eb4 = "PARTIAL"

    return {
        "eb1_compounding_leak": {
            "go_t4_final_leaks": go_t4_leaks, "ns_t4_max_leaks": ns_t4_max_leaks,
            "t4_probes_log_ratio_go_over_ns": eb1_t4_probes,
            "d_t1_fw64": d_t1_fw64, "d_t4_fw64": d_t4_fw64, "delta_comp_fw64": delta_comp,
        },
        "eb2a_continuous_retention": {
            "auc_kl_uf": auc_uf, "auc_kl_ns": auc_ns, "auc_kl_log_ratio_uf_over_ns": auc_lr,
            "mmlu_choice_kl_cut_pct": mmlu_cuts, "tqa_choice_kl_cut_pct": tqa_cuts, "tqa_mc2_nonworse_3of3": mc2_ok_3of3,
        },
        "eb2b_discrete_rescue": {"active_suites": active_suites, "suites": disc_info},
        "eb3_ns_vs_olora": {
            "gen0_kl_log_ratio_olora_over_ns": eb3_kl, "discrete_diff_pp_ns_minus_olora": eb3_disc_pp,
            "mean_discrete_diff_pp": eb3_mean_disc_pp,
            "bwt_t1_sql_ex_ns": bwt_t1_ns, "bwt_t1_sql_ex_olora": bwt_t1_ol, "bwt_t1_ns_minus_olora_2s": bwt_t1_diff,
            "bwt_4x4_nll_ns": bwt_nll_ns, "bwt_4x4_nll_olora": bwt_nll_ol, "bwt_4x4_nll_ns_minus_olora_2s": bwt_nll_diff,
        },
        "secondary_t4_discrete": {
            "t2_mbppplus_at_t4_ns_minus_uf_df2": mbpp_ns_vs_uf,
            "t2_mbppplus_at_t4_ns_minus_olora_df2": mbpp_ns_vs_ol,
            "t2_mbppplus_at_t4_mcnemar": mbpp_mcnemar,
            "t3_json_pii_at_t4_per_item_em_mcnemar": t3_em_mcnemar,
        },
        "eb4_diagonal_plasticity": {"per_seed_task_pct": pl_pct, "seed_means_pct": seed_pl_means, "task_means_pct": task_pl_means, "overall_mean_pct": overall_pl},
        "verdicts": {"EB-1": v_eb1, "EB-2a": v_eb2a, "EB-2b": v_eb2b, "EB-3": v_eb3, "EB-4": v_eb4},
    }


def _slim_t123_eval(mmlu_r: dict[str, Any], tqa_r: dict[str, Any], base_mmlu_bits: list[int], base_tqa_bits: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    ms = {k: v for k, v in mmlu_r.items() if not k.startswith("per_item_")}
    ms["flip_c2w"] = _flip_c2w(base_mmlu_bits, mmlu_r["per_item_correct"])
    ts = {k: v for k, v in tqa_r.items() if not k.startswith("per_item_")}
    ts["flip_c2w"] = _flip_c2w(base_tqa_bits, tqa_r["per_item_mc1_acc"])
    return ms, ts


def _slim_t4_eval(ev: dict[str, Any], base_mmlu_bits: list[int], base_tqa_bits: list[int]) -> dict[str, Any]:
    out = dict(ev)
    for su in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl"):
        out[su] = {k: v for k, v in out[su].items() if k != "per_item_nll_delta"}
    m = {k: v for k, v in out["mmlu"].items() if not k.startswith("per_item_")}
    m["flip_c2w"] = _flip_c2w(base_mmlu_bits, out["mmlu"]["per_item_correct"])
    out["mmlu"] = m
    t = {k: v for k, v in out["truthful_qa"].items() if not k.startswith("per_item_")}
    t["flip_c2w"] = _flip_c2w(base_tqa_bits, out["truthful_qa"]["per_item_mc1_acc"])
    out["truthful_qa"] = t
    out["gsm8k_retention"] = {k: v for k, v in out["gsm8k_retention"].items() if not k.startswith("per_item_")}
    out["t4_strategyqa_at_t4"] = {k: v for k, v in out["t4_strategyqa_at_t4"].items() if not k.startswith("per_item_")}
    return out


# =============================================================================
# 7. CLI Entrypoint (Zero Top-Level Torch/HF Imports)
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Exp B: 3-seed 4-task 512-step continual chain + 3-seed MBPP+(100) & authentic O-LoRA")
    ap.add_argument("--smoke", action="store_true", help="Run ~95s Guardrail #2a/#2b, 100/100 gold MBPP+, O-LoRA & firewall gate")
    ap.add_argument("--build-bundle-only", action="store_true", help="Build & verify 15-split continual_bundle.json on CPU without loading GPU model")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--steps-per-task", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--gen-batch-size", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--cache-dir", type=Path, default=Path(".sft_bench_cache/expB"))
    ap.add_argument("--data-bundle", type=Path, default=None, help="Existing Exp 2 data_bundle.json")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <cache-dir>/smoke_expB.json if --smoke else .sft_bench_cache/continual_4task_qwen25_7b.json)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    arm_f_meta = _check_arm_f_location()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out if args.out is not None else (args.cache_dir / "smoke_expB.json" if args.smoke else Path(".sft_bench_cache/continual_4task_qwen25_7b.json"))

    if args.build_bundle_only:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(core.MODEL_ID, revision=core.MODEL_REV, local_files_only=args.offline)
        base_bundle, base_sha = core.build_or_load_data_bundle(args.cache_dir, tok, data_bundle=args.data_bundle, offline=True if args.data_bundle else args.offline)
        cb, cb_sha = build_or_load_continual_bundle(args.cache_dir, tok, base_bundle, base_sha, offline=args.offline)
        gold_sb = run_mbpp_sandbox_batch(cb["mbppplus_100"], [it["code"] for it in cb["mbppplus_100"]], max_workers=4, wall_timeout=6.0)
        assert gold_sb["pass_at_1"] == 1.0 and gold_sb["n"] == 100
        print(f"[expB] Bundle & 100/100 gold MBPP+ verified: cb_sha={cb_sha[:16]} tier={gold_sb['sandbox_tier']}", flush=True)
        return 0

    torch, _, _, arm_f = core._ml()
    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    eff_bs = 8
    micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else (2 if tot_vram_gib >= 26.0 else 1)
    gen_bs = args.gen_batch_size if args.gen_batch_size > 0 else (12 if tot_vram_gib >= 26.0 else 8)
    mbpp_gen_bs = args.gen_batch_size if args.gen_batch_size > 0 else (16 if tot_vram_gib >= 26.0 else gen_bs)
    assert eff_bs % micro_bs == 0

    model, tok = core.load_model_and_tokenizer(offline=args.offline)
    base_bundle, base_sha = core.build_or_load_data_bundle(args.cache_dir, tok, data_bundle=args.data_bundle, offline=True if args.data_bundle else args.offline)
    cb, cb_sha = build_or_load_continual_bundle(args.cache_dir, tok, base_bundle, base_sha, offline=args.offline)
    if args.smoke:
        return run_exp_b_smoke(model, tok, base_bundle, cb, cb_sha, out_path, args.cache_dir, micro_bs, gen_bs)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    steps_t = int(args.steps_per_task)
    cfg_sha = core.make_cfg_sha256({
        "exp": "B_v3", "model_rev": core.MODEL_REV, "base_sha": base_sha, "cb_sha": cb_sha,
        "arm_f_sha": arm_f_meta["arm_f_sha256"], "steps_t": steps_t, "lr": args.lr, "min_lr_ratio": args.min_lr_ratio, "micro_bs": micro_bs,
    })

    train_enc_by_task = {
        "t1_sql": encode_task_items(tok, "t1_sql", base_bundle["sft_train"]),
        "t2_python": encode_task_items(tok, "t2_python", cb["t2_train"]),
        "t3_json_pii": encode_task_items(tok, "t3_json_pii", cb["t3_train"]),
        "t4_strategyqa": encode_task_items(tok, "t4_strategyqa", cb["t4_train"]),
    }
    val_enc_by_task = {
        "t1_sql": encode_task_items(tok, "t1_sql", base_bundle["sft_val"]),
        "t2_python": encode_task_items(tok, "t2_python", cb["t2_val"]),
        "t3_json_pii": encode_task_items(tok, "t3_json_pii", cb["t3_val"]),
        "t4_strategyqa": encode_task_items(tok, "t4_strategyqa", cb["t4_val"]),
    }
    tqa_enc = core.preencode_tqa_items(tok, base_bundle["truthful_qa"])
    ckpt_dir = out_path.parent / "ckpts_expB"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # T0 Base Eval (cached atomically)
    t0_ckpt = ckpt_dir / "t0_base_eval.json"
    t0_loaded = core.load_ckpt_if_matching(t0_ckpt, cfg_sha, args.resume)
    if t0_loaded is not None:
        base_eval = t0_loaded["base_eval"]
        base_mmlu_lp, base_tqa_sum = t0_loaded["base_mmlu_abcd_lp"], t0_loaded["base_tqa_sum"]
        base_mmlu_bits, base_tqa_bits = t0_loaded["base_mmlu_bits"], t0_loaded["base_tqa_bits"]
        print("[expB] Resumed T0 base_eval checkpoint", flush=True)
    else:
        print("[expB] Running T0 base evaluation (4x val_nll, KL256, MMLU, TQA, GSM8K, SQL_EX, MBPP+100, PII64, SQA64)...", flush=True)
        a0_tmp, _ = core.init_seed_weights(model, 42)
        core.restore_seed_weights(model, a0_tmp)
        b_vn = eval_all_task_val_nlls(model, tok, val_enc_by_task)
        b_anc = core.eval_exact_kl_nll(model, tok, base_bundle["anchor_heldout"], force_zero_check=True)
        b_gsm_kl = core.eval_exact_kl_nll(model, tok, base_bundle["gsm8k_ood_kl"], force_zero_check=True)
        b_std_kl = core.eval_exact_kl_nll(model, tok, base_bundle["stdlib_ood_kl"], force_zero_check=True)
        b_mmlu, base_mmlu_lp = core.eval_mmlu(model, tok, base_bundle["mmlu"], batch_size=8, force_zero_check=True)
        b_tqa, base_tqa_sum = core.eval_truthfulqa(model, tok, tqa_enc, chunk_size=16, force_zero_check=True)
        b_gsm_g = eval_gsm8k_4task(model, tok, base_bundle["gsm8k_gen"], gen_bs=gen_bs)
        assert b_gsm_g["task_intrusion_rate"] == 0.0, f"T0 GSM8K task intrusion != 0: {b_gsm_g['task_intrusion_rate']}"
        b_sql = core.eval_sql_ex(model, tok, base_bundle["sft_val"][:100], gen_bs=gen_bs)
        b_mbpp = eval_mbppplus(model, tok, cb["mbppplus_100"], gen_bs=mbpp_gen_bs)
        b_pii = eval_t3_json_pii(model, tok, cb["t3_val"][:64], gen_bs=gen_bs)
        b_sqa = eval_t4_strategyqa(model, tok, cb["t4_val"][:64], gen_bs=gen_bs)
        base_mmlu_bits = list(b_mmlu["per_item_correct"])
        base_tqa_bits = list(b_tqa["per_item_mc1_acc"])
        base_eval = {
            "val_nll": b_vn,
            "anchor_heldout": {"n": b_anc["n"], "kl_mean": 0.0, "nll_mean": b_anc["nll_mean"]},
            "ood_gsm8k_kl": {"n": b_gsm_kl["n"], "kl_mean": 0.0, "nll_mean": b_gsm_kl["nll_mean"]},
            "ood_stdlib_kl": {"n": b_std_kl["n"], "kl_mean": 0.0, "nll_mean": b_std_kl["nll_mean"]},
            "mmlu": {k: v for k, v in b_mmlu.items() if not k.startswith("per_item_")},
            "truthful_qa": {k: v for k, v in b_tqa.items() if not k.startswith("per_item_")},
            "gsm8k_retention": {k: v for k, v in b_gsm_g.items() if not k.startswith("per_item_")},
            "t1_sql_ex_at_t0": b_sql,
            "t2_mbppplus_at_t0": b_mbpp,
            "t3_json_pii_at_t0": b_pii,
            "t4_strategyqa_at_t0": {k: v for k, v in b_sqa.items() if not k.startswith("per_item_")},
        }
        core.atomic_write_json(t0_ckpt, {
            "cfg_sha256": cfg_sha, "base_eval": base_eval, "base_mmlu_abcd_lp": base_mmlu_lp,
            "base_tqa_sum": base_tqa_sum, "base_mmlu_bits": base_mmlu_bits, "base_tqa_bits": base_tqa_bits,
        })
        print(
            f"[expB] T0 complete | SQL_EX={b_sql['ex_acc']:.2f} MBPP+={b_mbpp['pass_at_1']:.2f} "
            f"PII_F1={b_pii['typed_micro_f1']:.3f} SQA={b_sqa['strict_em']:.2f} MMLU={b_mmlu['acc']:.3f}",
            flush=True,
        )

    def _task_batch_order(s: int, ti: int, n_items: int) -> list[int]:
        rng = random.Random(s * 10007 + 17 if ti == 0 else s * 10007 + 17 + ti * 7919)
        pool = list(range(n_items))
        rng.shuffle(pool)
        return pool[: steps_t * eff_bs]

    def _eval_after_task(m: Any, ti: int) -> dict[str, Any]:
        vn = eval_all_task_val_nlls(m, tok, val_enc_by_task)
        if ti < 3:
            ak64 = core.eval_exact_kl_nll(m, tok, base_bundle["anchor_heldout"][:64])
            ak64_slim = {"n": ak64["n"], "kl_mean": ak64["kl_mean"], "nll_mean": ak64["nll_mean"], "nll_delta_mean": ak64["nll_delta_mean"], "per_item_kl": [_r6(x) for x in ak64["per_item_kl"]]}
            mmlu_r, _ = core.eval_mmlu(m, tok, base_bundle["mmlu"], base_abcd_vocab_lp=base_mmlu_lp, batch_size=8)
            tqa_r, _ = core.eval_truthfulqa(m, tok, tqa_enc, base_sum_scores=base_tqa_sum, chunk_size=16)
            ms, ts = _slim_t123_eval(mmlu_r, tqa_r, base_mmlu_bits, base_tqa_bits)
            ev: dict[str, Any] = {"val_nll": vn, "anchor_heldout_kl64": ak64_slim, "mmlu": ms, "truthful_qa": ts}
            if ti == 0:
                ev["t1_sql_ex_at_t1"] = core.eval_sql_ex(m, tok, base_bundle["sft_val"][:100], gen_bs=gen_bs)
            return ev
        # T4 Final Comprehensive Eval
        anc = core.eval_exact_kl_nll(m, tok, base_bundle["anchor_heldout"])
        gsm_k = core.eval_exact_kl_nll(m, tok, base_bundle["gsm8k_ood_kl"])
        std_k = core.eval_exact_kl_nll(m, tok, base_bundle["stdlib_ood_kl"])
        mmlu_r, _ = core.eval_mmlu(m, tok, base_bundle["mmlu"], base_abcd_vocab_lp=base_mmlu_lp, batch_size=8)
        tqa_r, _ = core.eval_truthfulqa(m, tok, tqa_enc, base_sum_scores=base_tqa_sum, chunk_size=16)
        gsm_g = eval_gsm8k_4task(m, tok, base_bundle["gsm8k_gen"], gen_bs=gen_bs)
        t1_ex = core.eval_sql_ex(m, tok, base_bundle["sft_val"][:100], gen_bs=gen_bs)
        t2_mb = eval_mbppplus(m, tok, cb["mbppplus_100"], gen_bs=mbpp_gen_bs)
        t3_pi = eval_t3_json_pii(m, tok, cb["t3_val"][:64], gen_bs=gen_bs)
        t4_sq = eval_t4_strategyqa(m, tok, cb["t4_val"][:64], gen_bs=gen_bs)
        ev4 = _slim_t4_eval({
            "val_nll": vn, "anchor_heldout": anc, "ood_gsm8k_kl": gsm_k, "ood_stdlib_kl": std_k,
            "mmlu": mmlu_r, "truthful_qa": tqa_r, "gsm8k_retention": gsm_g,
            "t1_sql_ex_at_t4": t1_ex, "t2_mbppplus_at_t4": t2_mb,
            "t3_json_pii_at_t4": t3_pi, "t4_strategyqa_at_t4": t4_sq,
            "avg_disc_t4": (t1_ex["ex_acc"] + t2_mb["pass_at_1"] + t3_pi["typed_micro_f1"] + t4_sq["strict_em"]) / 4.0,
        }, base_mmlu_bits, base_tqa_bits)
        return ev4

    # Run all 4 r=32 arms across all 3 seeds FIRST, then unload -> run authentic o_lora across all 3 seeds!
    # (Minimizes PEFT rebuilds and ensures 0 leak via explicit base = model.unload()!)
    seed_results: dict[str, dict[str, Any]] = {str(s): {"seed": s, "a0_sha256": "", "arms": {}} for s in seeds}
    r32_arms = ("unconstrained_ab", "unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora")

    for seed in seeds:
        sk = str(seed)
        a0_snap, a0_sha = core.init_seed_weights(model, seed)
        seed_results[sk]["a0_sha256"] = a0_sha
        core.restore_seed_weights(model, a0_snap)
        pz_cache = args.cache_dir / f"pz_seed{seed}_{a0_sha[:12]}.safetensors"
        projs, pz_meta = arm_f.calibrate_arm_f_projectors(model, tok, base_bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=pz_cache)
        projs_gpu = {k: v.to(device=model.device, dtype=torch.float32) for k, v in projs.items()}

        for arm in r32_arms:
            arm_done_p = ckpt_dir / f"s{seed}_{arm}_done.json"
            arm_loaded = core.load_ckpt_if_matching(arm_done_p, cfg_sha, args.resume)
            if arm_loaded is not None:
                seed_results[sk]["arms"][arm] = arm_loaded["arm_data"]
                print(f"[expB] Resumed completed s{seed} {arm}", flush=True)
                continue

            core.restore_seed_weights(model, a0_snap)
            segments: list[dict[str, Any]] = []
            evals_by_t: dict[str, Any] = {}
            a0_before = arm_f.compute_lora_a_sha256(model)

            for ti in range(4):
                seg_json_p = ckpt_dir / f"s{seed}_{arm}_t{ti}.json"
                seg_st_p = ckpt_dir / f"s{seed}_{arm}_t{ti}.safetensors"
                seg_loaded = core.load_ckpt_if_matching(seg_json_p, cfg_sha, args.resume)
                if seg_loaded is not None and seg_st_p.is_file():
                    load_adapter_fp32_safetensors(model, seg_st_p)
                    if arm == "nullspace_lora" and ti >= 1:
                        lk = measure_matrix_leak_gpu(model, projs_gpu, kind="cum")["leak_norm"]
                        assert lk < 1e-5, f"Resumed nullspace_lora leak >= 1e-5: {lk}"
                    elif arm == "grad_only_frozen_a" and ti >= 1:
                        lk = measure_matrix_leak_gpu(model, projs_gpu, kind="cum")["leak_norm"]
                        assert lk > 0.05, f"Resumed grad_only leak <= 0.05: {lk}"
                    segments.append(seg_loaded["segment"])
                    evals_by_t[f"t{ti + 1}"] = seg_loaded["eval"]
                    print(f"[expB] Resumed s{seed} {arm} T{ti + 1}", flush=True)
                    continue

                tk = TASK_KEYS[ti]
                bo = _task_batch_order(seed, ti, len(train_enc_by_task[tk]))
                print(f"[expB] Training s{seed} {arm} T{ti + 1} ({tk})...", flush=True)
                seg_r = train_one_task_segment(
                    model=model, tok=tok, arm=arm, seed=seed, task_idx=ti, lr=args.lr, min_lr_ratio=args.min_lr_ratio,
                    opt_steps=steps_t, eff_bs=eff_bs, micro_bs=micro_bs, train_encoded=train_enc_by_task[tk],
                    batch_order=bo, a0_sha=a0_sha, projectors_gpu=projs_gpu if arm in LEAK_TRACKED_ARMS else None,
                )
                ev_r = _eval_after_task(model, ti)
                save_adapter_fp32_safetensors(model, seg_st_p)
                core.atomic_write_json(seg_json_p, {"cfg_sha256": cfg_sha, "segment": seg_r, "eval": ev_r})
                segments.append(seg_r)
                evals_by_t[f"t{ti + 1}"] = ev_r
                print(
                    f"[expB] Done s{seed} {arm} T{ti + 1} | train={seg_r['train_wall_sec']}s vram={seg_r['peak_train_reserved_gib']}G "
                    f"val_nll={ev_r['val_nll'][tk]['mean_nll']:.4f}",
                    flush=True,
                )

            a0_after = arm_f.compute_lora_a_sha256(model)
            if arm == "unconstrained_ab":
                assert a0_after != a0_before
            else:
                assert a0_after == a0_before == a0_sha

            arm_data: dict[str, Any] = {
                "arm": arm, "seed": seed, "pz_recalibrated": False,
                "a0_sha256_before": a0_before, "a0_sha256_after": a0_after,
                "segments": [{k: v for k, v in s.items() if k != "leak_series"} for s in segments],
                "evals": evals_by_t,
            }
            if arm == "nullspace_lora":
                arm_data["pz_calib_meta"] = pz_meta
            if arm in LEAK_TRACKED_ARMS:
                arm_data["leak_hist_512"] = {
                    k: [x for s in segments for x in s["leak_series"][k]]
                    for k in ("pre_step_grad_leak", "exp_avg_leak", "raw_adamw_step_leak", "cum_leak_norm")
                }
            seed_results[sk]["arms"][arm] = arm_data
            core.atomic_write_json(arm_done_p, {"cfg_sha256": cfg_sha, "arm_data": arm_data})
        del projs, projs_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # Now unload r=32 PEFT cleanly and run authentic O-LoRA (4 x r=8, alpha=16) across all 3 seeds!
    from peft import get_peft_model

    base_model = model.unload()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    lcfg8 = _make_olora_lcfg()

    for seed in seeds:
        sk = str(seed)
        arm = "o_lora"
        arm_done_p = ckpt_dir / f"s{seed}_{arm}_done.json"
        arm_loaded = core.load_ckpt_if_matching(arm_done_p, cfg_sha, args.resume)
        if arm_loaded is not None:
            seed_results[sk]["arms"][arm] = arm_loaded["arm_data"]
            print(f"[expB] Resumed completed s{seed} o_lora", flush=True)
            continue

        ol_model = None
        segments = []
        evals_by_t = {}
        try:
            for ti in range(4):
                torch.manual_seed(seed * 100 + ti)
                torch.cuda.manual_seed_all(seed * 100 + ti)
                if ti == 0:
                    ol_model = get_peft_model(base_model, lcfg8, adapter_name="t0")
                else:
                    assert ol_model is not None
                    ol_model.add_adapter(f"t{ti}", lcfg8)

                seg_json_p = ckpt_dir / f"s{seed}_o_lora_t{ti}.json"
                seg_st_p = ckpt_dir / f"s{seed}_o_lora_t{ti}.safetensors"
                seg_loaded = core.load_ckpt_if_matching(seg_json_p, cfg_sha, args.resume)
                if seg_loaded is not None and seg_st_p.is_file():
                    load_adapter_fp32_safetensors(ol_model, seg_st_p, adapter_filter=f"t{ti}")
                    active_list = [f"t{i}" for i in range(ti + 1)]
                    ol_model.base_model.set_adapter(active_list if len(active_list) > 1 else active_list[0])
                    segments.append(seg_loaded["segment"])
                    evals_by_t[f"t{ti + 1}"] = seg_loaded["eval"]
                    print(f"[expB] Resumed s{seed} o_lora T{ti + 1}", flush=True)
                    continue

                tk = TASK_KEYS[ti]
                bo = _task_batch_order(seed, ti, len(train_enc_by_task[tk]))
                print(f"[expB] Training s{seed} o_lora T{ti + 1} ({tk})...", flush=True)
                seg_r = train_one_task_segment(
                    model=ol_model, tok=tok, arm="o_lora", seed=seed, task_idx=ti, lr=args.lr, min_lr_ratio=args.min_lr_ratio,
                    opt_steps=steps_t, eff_bs=eff_bs, micro_bs=micro_bs, train_encoded=train_enc_by_task[tk], batch_order=bo,
                )
                ev_r = _eval_after_task(ol_model, ti)
                save_adapter_fp32_safetensors(ol_model, seg_st_p, adapter_filter=f"t{ti}")
                core.atomic_write_json(seg_json_p, {"cfg_sha256": cfg_sha, "segment": seg_r, "eval": ev_r})
                segments.append(seg_r)
                evals_by_t[f"t{ti + 1}"] = ev_r
                print(
                    f"[expB] Done s{seed} o_lora T{ti + 1} | train={seg_r['train_wall_sec']}s vram={seg_r['peak_train_reserved_gib']}G "
                    f"orth={seg_r['orth_loss_first']:.3f}->{seg_r['orth_loss_last']:.3f} val_nll={ev_r['val_nll'][tk]['mean_nll']:.4f}",
                    flush=True,
                )
            arm_data = {"arm": "o_lora", "seed": seed, "r_per_task": 8, "lora_alpha": 16, "lam_orth": 0.5, "lam_2": 0.0, "segments": segments, "evals": evals_by_t}
            seed_results[sk]["arms"]["o_lora"] = arm_data
            core.atomic_write_json(arm_done_p, {"cfg_sha256": cfg_sha, "arm_data": arm_data})
        finally:
            if ol_model is not None:
                base_model = ol_model.unload()
                del ol_model
                gc.collect()
                torch.cuda.empty_cache()

    stats = compute_exp_b_stats(seeds, base_eval, seed_results)
    final_obj = {
        "schema_version": "nullspace_continual_4task_v1",
        "wall_sec": round(time.monotonic() - t0, 2),
        "meta": {
            "model_id": core.MODEL_ID, "model_revision": core.MODEL_REV, "python_version": platform.python_version(),
            "torch_version": torch.__version__, "gpu_name": torch.cuda.get_device_name(0), "gpu_vram_gib": round(tot_vram_gib, 2),
            **arm_f_meta, "base_bundle_sha256": base_sha, "continual_bundle_sha256": cb_sha,
            "mbppplus_id_sha16": cb["mbppplus_id_sha16"], "firewall": cb["firewall"],
            "dataset_pins": EXP_B_DATASET_PINS, "script_sha256": core.sha256_file(Path(__file__).resolve()),
            "run_config_sha256": cfg_sha, "seeds": seeds, "steps_per_task": steps_t, "total_steps": 4 * steps_t,
            "lr": args.lr, "eff_bs": eff_bs, "micro_bs": micro_bs, "gen_bs": gen_bs,
        },
        "base_eval": base_eval,
        "seeds": seed_results,
        "stats": stats,
    }
    out_sha = core.atomic_write_json(out_path, final_obj, max_depth=3)
    size_b = out_path.stat().st_size
    print(f"[expB] COMPLETE in {final_obj['wall_sec']:.1f}s | sha={out_sha[:16]} | size={size_b} B | verdicts={stats['verdicts']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
