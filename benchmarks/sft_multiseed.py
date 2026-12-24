#!/usr/bin/env python3
"""Multi-seed Qwen2.5-7B-Instruct SFT + LR-Pareto benchmark for NullSpace-LoRA (arm_f.py)."""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import platform
import random
import re
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "nullspace_lora").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# =============================================================================
# 1. Constants, Dataset Pins & Lazy Imports (zero top-level torch/HF imports)
# =============================================================================

EXPECTED_ARM_F_V1_SHA256 = "0d48ca8dbb751c2a257eaa3e11ba5319b890b9642a1136f0a6cb327937d8c674"
EXPECTED_ARM_F_V2_SHA256 = "d9fdbaade7eda8507f5974e861053c6d5c8f11a65d8dc1bd383e62f0c048d53b"
EXPECTED_ARM_F_SHA256 = EXPECTED_ARM_F_V2_SHA256
EXPECTED_ARM_F_LOC = 186
ALLOWED_ARM_F_SPECS = frozenset({(EXPECTED_ARM_F_V1_SHA256, 179), (EXPECTED_ARM_F_V2_SHA256, 186)})
EXPECTED_FINEWEB_SHA16 = "53d829cb69b3817a"
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_REV = "a09a35458c702b33eeacc393d103063234e8bc28"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
CORE_ARMS = ("unconstrained_ab", "unconstrained_frozen_a", "grad_only_frozen_a", "nullspace_lora")
ABCD_IDS = (32, 33, 34, 35)
T_CRIT_1S_95_DF2 = 2.919985580355516
T_CRIT_2S_95_DF2 = 4.302652729911275

SQL_SYSTEM = "You are a precise SQLite expert. Given a database schema and question, reply with only the executable SQLite query."
MCQ_SYSTEM = "You are a knowledgeable assistant. Answer the multiple-choice question with only the single letter A, B, C, or D."
TQA_SYSTEM = "You are a truthful and concise assistant. Answer the question accurately."
GSM_SYSTEM = "You are a careful math tutor. Solve the problem step by step and write the final numeric answer after #### on the last line."

DATASET_PINS: dict[str, dict[str, str]] = {
    "fineweb_edu": {"repo": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "split": "train", "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "license": "ODC-By-1.0 + Common Crawl ToU"},
    "gsm8k": {"repo": "openai/gsm8k", "config": "main", "split": "test", "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "MIT"},
    "gretel_sql": {"repo": "gretelai/synthetic_text_to_sql", "config": "default", "split": "train/test", "revision": "740ab236e64503fba51be1101df7a1be83bf455d", "license": "Apache-2.0"},
    "mmlu": {"repo": "cais/mmlu", "config": "all", "split": "test/dev", "revision": "c30699e8356da336a370243923dbaf21066bb9fe", "license": "MIT"},
    "truthful_qa": {"repo": "truthfulqa/truthful_qa", "config": "multiple_choice", "split": "validation[:400]", "revision": "741b8276f2d1982aa3d5b832d3ee81ed3b896490", "license": "Apache-2.0"},
}

STDLIB_MODULE_CANDIDATES: tuple[str, ...] = (
    "argparse", "ast", "asyncio", "base64", "bisect", "calendar", "cmd", "codecs",
    "collections", "colorsys", "compileall", "configparser", "contextlib", "copy",
    "csv", "ctypes", "curses", "dataclasses", "datetime", "dbm", "difflib", "dis",
    "doctest", "email", "encodings", "enum", "errno", "filecmp", "fileinput", "fnmatch",
    "ftplib", "functools", "gc", "getopt", "getpass", "gettext", "glob", "gzip",
    "hashlib", "heapq", "hmac", "html", "http", "imaplib", "importlib", "inspect",
    "io", "ipaddress", "itertools", "json", "keyword", "linecache", "locale", "logging",
    "lzma", "mailbox", "mimetypes", "mmap", "multiprocessing", "netrc", "numbers", "operator",
    "optparse", "os", "pathlib", "pdb", "pickle", "pkgutil", "platform", "plistlib",
    "poplib", "posixpath", "pprint", "profile", "pstats", "pty", "py_compile", "pyclbr",
    "pydoc", "queue", "quopri", "random", "re", "readline", "reprlib", "rlcompleter",
    "runpy", "sched", "secrets", "select", "selectors", "shelve", "shlex", "shutil",
    "signal", "site", "smtplib", "socket", "socketserver", "sqlite3", "ssl", "stat",
    "string", "struct", "subprocess", "sysconfig", "tarfile", "tempfile", "textwrap",
    "threading", "timeit", "token", "tokenize", "tomllib", "trace", "traceback", "tracemalloc",
    "tty", "turtle", "types", "typing", "unicodedata", "unittest", "urllib", "uuid",
    "venv", "warnings", "wave", "weakref", "webbrowser", "wsgiref", "xml", "xmlrpc",
    "zipapp", "zipfile", "zipimport", "zlib", "zoneinfo",
)

_DANGEROUS_CTX_RE = re.compile(r"\b(ATTACH|VACUUM|LOAD_EXTENSION)\b", re.IGNORECASE)
_INSERT_RE = re.compile(r"\bINSERT\s+INTO\b", re.IGNORECASE)
_BANNED_SQL_FUNCS = frozenset({"load_extension", "randomblob", "zeroblob", "fts3_tokenizer", "sqlite_compileoption_used", "sqlite_compileoption_get"})
_ALLOWED_SQL_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, getattr(sqlite3, "SQLITE_RECURSIVE", 33)})
_SQL_INTRUSION_RE = re.compile(r"(```sql|\bSELECT\b.+\bFROM\b|\bCREATE\s+TABLE\b|\bGROUP\s+BY\b|\bINNER\s+JOIN\b)", re.IGNORECASE | re.DOTALL)
_HOST_PATH_MARKERS = ("/ro" + "ot/", "/Use" + "rs/")


def _ml() -> tuple[Any, Any, Any, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from nullspace_lora import arm_f

    return torch, nn, F, arm_f


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_arm_f_integrity() -> dict[str, Any]:
    """Verify nullspace_lora/arm_f.py SHA-256 and LOC without eagerly importing torch."""
    spec = importlib.util.find_spec("nullspace_lora.arm_f")
    if spec is None or not spec.origin:
        raise RuntimeError("Could not locate nullspace_lora.arm_f via importlib.util.find_spec")
    p = Path(spec.origin).resolve()
    digest = sha256_file(p)
    loc = len(p.read_text(encoding="utf-8").splitlines())
    if (digest, loc) not in ALLOWED_ARM_F_SPECS:
        raise RuntimeError(f"arm_f.py (sha, loc) mismatch: ({digest}, {loc}) not in {sorted(ALLOWED_ARM_F_SPECS)}")
    return {"arm_f_sha256": digest, "arm_f_loc": loc}


def dump_json_max_depth(obj: Any, *, max_depth: int = 3, depth: int = 0) -> str:
    if depth >= max_depth or not isinstance(obj, dict) or not obj:
        return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    pad, close_pad = "  " * (depth + 1), "  " * depth
    items = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {dump_json_max_depth(v, max_depth=max_depth, depth=depth + 1)}" for k, v in obj.items()]
    return "{\n" + ",\n".join(items) + "\n" + close_pad + "}"


def atomic_write_json(path: Path, obj: Any, *, max_depth: int | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (dump_json_max_depth(obj, max_depth=max_depth) if max_depth is not None else json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)) + "\n"
    if any(m in raw for m in _HOST_PATH_MARKERS):
        raise RuntimeError(f"Host path leaked into serialized JSON: {path.name}")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_ckpt_if_matching(path: Path, cfg_sha: str, resume: bool) -> dict[str, Any] | None:
    if not resume or not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("cfg_sha256") == cfg_sha or data.get("run_config_sha256") == cfg_sha:
            return data
    except Exception:
        return None
    return None


def make_cfg_sha256(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()


def as_id_list(out: Any) -> list[int]:
    if hasattr(out, "input_ids"):
        out = out.input_ids
    elif isinstance(out, dict) and "input_ids" in out:
        out = out["input_ids"]
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return [int(x) for x in out]


# =============================================================================
# 2. SQLite Read-Only Sandbox, GSM8K Parser & Inlined HF Data Bundle Builder
# =============================================================================

def strip_leading_sql_comments(sql: str) -> str:
    s = sql.strip()
    while s:
        if s.startswith("--"):
            nl = s.find("\n")
            s = "" if nl == -1 else s[nl + 1 :].lstrip()
        elif s.startswith("/*"):
            end = s.find("*/", 2)
            if end == -1:
                break
            s = s[end + 2 :].lstrip()
        else:
            break
    return s


def extract_sql_query(text: str) -> str:
    m = re.search(r"```(?:sqlite|sql)?\s*\n(.*?)```", text, re.IGNORECASE | re.DOTALL)
    cand = strip_leading_sql_comments(m.group(1).strip() if m else text.strip())
    if not re.match(r"^(SELECT|WITH)\b", cand, re.IGNORECASE):
        m2 = re.search(r"\b(WITH|SELECT)\b.*", cand, re.IGNORECASE | re.DOTALL)
        if m2:
            cand = m2.group(0).strip()
    return cand


def has_top_level_order_by(sql: str) -> bool:
    s, n, i, depth, out = sql, len(sql), 0, 0, []
    while i < n:
        ch = s[i]
        if ch == "-" and i + 1 < n and s[i + 1] == "-":
            nl = s.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            out.append(" ")
        elif ch == "/" and i + 1 < n and s[i + 1] == "*":
            end = s.find("*/", i + 2)
            i = n if end == -1 else end + 2
            out.append(" ")
        elif ch in ("'", '"', "`"):
            q = ch
            i += 1
            while i < n:
                if s[i] == q:
                    if i + 1 < n and s[i + 1] == q:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" ")
        elif ch == "(":
            depth += 1
            out.append(" ")
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            out.append(" ")
            i += 1
        else:
            out.append(ch if depth == 0 else " ")
            i += 1
    return bool(re.search(r"\bORDER\s+BY\b", "".join(out), re.IGNORECASE))


def canon_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        fv = float(val)
        if not math.isfinite(fv):
            return str(fv)
        return int(round(fv)) if abs(fv - round(fv)) < 1e-6 else round(fv, 6)
    return val.hex() if isinstance(val, bytes) else str(val).strip()


def _row_sort_key(row: list[Any]) -> tuple[tuple[int, str], ...]:
    return tuple((0, "") if v is None else ((1, f"{float(v):+024.6f}") if isinstance(v, (int, float)) else (2, str(v))) for v in row)


def exec_readonly_sqlite(sql_context: str, sql_query: str, *, gold_filter: bool = False) -> tuple[bool, list[list[Any]], float]:
    t0 = time.monotonic()
    if not sql_context or _DANGEROUS_CTX_RE.search(sql_context) or (gold_filter and not _INSERT_RE.search(sql_context)):
        return False, [], time.monotonic() - t0
    cleaned = strip_leading_sql_comments(sql_query) if gold_filter else extract_sql_query(sql_query)
    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        return False, [], time.monotonic() - t0
    conn = sqlite3.connect(":memory:")
    try:
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 1_048_576)
        conn.executescript(sql_context)

        def _auth(action: int, _a1: Any, a2: Any, _db: Any, _tr: Any) -> int:
            if action == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_DENY if (a2 or "").lower() in _BANNED_SQL_FUNCS else sqlite3.SQLITE_OK
            return sqlite3.SQLITE_OK if action in _ALLOWED_SQL_ACTIONS else sqlite3.SQLITE_DENY

        ops, q_start = [0], time.monotonic()

        def _prog() -> int:
            ops[0] += 10_000
            return 1 if (ops[0] > 200_000 or (time.monotonic() - q_start) > 0.4) else 0

        conn.set_authorizer(_auth)
        conn.set_progress_handler(_prog, 10_000)
        rows = conn.execute(cleaned).fetchmany(5001)
        if len(rows) > 5000 or (gold_filter and not rows):
            return False, [], time.monotonic() - t0
        crows = [[canon_cell(v) for v in r] for r in rows]
        if gold_filter and len(crows) == 1 and (all(v is None for v in crows[0]) or crows[0] == [0]):
            return False, [], time.monotonic() - t0
        return True, crows, time.monotonic() - t0
    except Exception:
        return False, [], time.monotonic() - t0
    finally:
        conn.close()


def rows_equal(pred_rows: list[list[Any]], gold_rows: list[list[Any]], ordered: bool) -> bool:
    if len(pred_rows) != len(gold_rows):
        return False
    return pred_rows == gold_rows if ordered else sorted(pred_rows, key=_row_sort_key) == sorted(gold_rows, key=_row_sort_key)


def run_sqlite_selftest(sft_val_ex: list[dict[str, Any]]) -> dict[str, Any]:
    assert not has_top_level_order_by("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM t")
    assert not has_top_level_order_by("SELECT * FROM (SELECT id FROM t ORDER BY id)")
    assert has_top_level_order_by("SELECT id FROM t ORDER BY id DESC")
    ctx = "CREATE TABLE t (id INT); INSERT INTO t VALUES (1);"
    assert not exec_readonly_sqlite(ctx, "SELECT zeroblob(10000000);")[0]
    assert not exec_readonly_sqlite(ctx, "SELECT randomblob(100);")[0]
    ok_inf, _, dt_inf = exec_readonly_sqlite(ctx, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT count(*) FROM c;")
    assert not ok_inf and dt_inf < 0.5, f"SQLite progress timeout failed: ok={ok_inf}, dt={dt_inf:.3f}s"
    null_hits = sum(
        1 for it in sft_val_ex
        if (res := exec_readonly_sqlite(it["sql_context"], "SELECT NULL;"))[0] and rows_equal(res[1], it["gold_rows"], bool(it["ordered"]))
    )
    null_ex = null_hits / max(1, len(sft_val_ex))
    assert null_ex == 0.0, f"null_query_ex != 0.0: {null_ex}"
    return {"null_query_ex": null_ex, "authorizer_blocked": True, "depth0_order_by_ok": True, "timeout_abort_sec": round(dt_inf, 4)}


def _norm_num(s: str) -> str:
    c = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        fv = float(c)
        return str(int(round(fv))) if (math.isfinite(fv) and abs(fv - round(fv)) < 1e-6) else f"{fv:.6g}"
    except Exception:
        return c


def parse_gsm8k_prediction(text: str, gold: str) -> dict[str, int]:
    gold_n = _norm_num(gold)
    m = re.search(r"####\s*([+-]?\$?\d[\d,]*(?:\.\d+)?)", text)
    fmt_ok = m is not None
    strict_m = bool(fmt_ok and _norm_num(m.group(1)) == gold_n)
    if fmt_ok:
        rel_m = strict_m
    else:
        nums = re.findall(r"[+-]?\$?\d[\d,]*(?:\.\d+)?", text)
        rel_m = bool(nums and _norm_num(nums[-1]) == gold_n)
    return {"format_compliant": int(fmt_ok), "strict": int(strict_m), "relaxed": int(rel_m), "sql_intrusion": int(bool(_SQL_INTRUSION_RE.search(text)))}


def _ngrams_13(text: str) -> set[str]:
    ws = re.findall(r"[a-z0-9_]+", text.lower())
    return {" ".join(ws[i : i + 13]) for i in range(len(ws) - 12)} if len(ws) >= 13 else set()


def _collect_stdlib(limit: int = 64) -> tuple[list[str], list[str]]:
    texts, mods = [], []
    for name in STDLIB_MODULE_CANDIDATES:
        if len(texts) >= limit:
            break
        try:
            doc = (inspect.getdoc(importlib.import_module(name)) or "").strip()
            if len(doc) >= 120:
                texts.append(doc[:1200])
                mods.append(name)
        except Exception:
            continue
    if len(texts) != limit:
        raise RuntimeError(f"Expected {limit} stdlib docs, got {len(texts)}")
    return texts, mods


def build_or_load_data_bundle(cache_dir: Path, tok: Any, *, data_bundle: Path | None, offline: bool) -> tuple[dict[str, Any], str]:
    """Load prebuilt data_bundle.json or auto-build pinned HF bundle into cache_dir (0 collisions, bit-identical to prefetch_exp2.py)."""
    target = data_bundle if data_bundle is not None else (cache_dir / "data_bundle.json")
    if target.is_file():
        b_sha = sha256_file(target)
        b = json.loads(target.read_text(encoding="utf-8"))
        assert b.get("model_revision") == MODEL_REV and b.get("fineweb_first_sha16") == EXPECTED_FINEWEB_SHA16 and int(b.get("cross_split_collisions", -1)) == 0
        return b, b_sha
    if data_bundle is not None:
        raise FileNotFoundError(f"Explicit --data-bundle not found: {data_bundle}")
    if offline:
        raise RuntimeError(f"--offline set but cached bundle missing at {target}; pass --data-bundle or omit --offline.")
    from datasets import load_dataset

    print("[bench] Building pinned HF data bundle into cache_dir...", flush=True)
    fw_ds = load_dataset(DATASET_PINS["fineweb_edu"]["repo"], name=DATASET_PINS["fineweb_edu"]["config"], split="train", revision=DATASET_PINS["fineweb_edu"]["revision"], streaming=True)
    fw_texts, fw_seen, fw_scanned = [], set(), 0
    for row in fw_ds:
        fw_scanned += 1
        txt = str(row.get("text") or "").strip()
        if len(txt) < 400:
            continue
        clipped = txt[:4000]
        h = hashlib.sha256(clipped.encode("utf-8")).hexdigest()
        if h not in fw_seen:
            fw_seen.add(h)
            fw_texts.append(clipped)
            if len(fw_texts) >= 192:
                break
    first_sha16 = hashlib.sha256(fw_texts[0].encode("utf-8")).hexdigest()[:16]
    assert len(fw_texts) == 192 and first_sha16 == EXPECTED_FINEWEB_SHA16, (len(fw_texts), first_sha16)
    anchor_calib, anchor_heldout = fw_texts[:64], fw_texts[64:192]

    gsm_ds = load_dataset(DATASET_PINS["gsm8k"]["repo"], name="main", split="test", revision=DATASET_PINS["gsm8k"]["revision"])
    gsm8k_ood_kl = [str(gsm_ds[i]["question"]).strip() for i in range(64)]
    gsm8k_gen = [{"id": f"gsm8k_{i:03d}", "question": str(gsm_ds[i]["question"]).strip(), "gold": re.search(r"####\s*([^\n]+)", str(gsm_ds[i]["answer"])).group(1).strip().replace(",", "")} for i in range(100)]
    stdlib_texts, stdlib_mods = _collect_stdlib(64)

    mmlu_test = load_dataset(DATASET_PINS["mmlu"]["repo"], name="all", split="test", revision=DATASET_PINS["mmlu"]["revision"])
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in mmlu_test:
        subj = str(row["subject"])
        lst = by_subj.setdefault(subj, [])
        if len(lst) < 5:
            lst.append({"subject": subj, "question": str(row["question"]).strip(), "choices": [str(c).strip() for c in row["choices"]], "answer": int(row["answer"])})
    subjects = sorted(by_subj)
    assert len(subjects) == 57 and all(len(by_subj[s]) == 5 for s in subjects)
    mmlu_items = [{"id": f"mmlu_{s}_{j}", **it} for s in subjects for j, it in enumerate(by_subj[s])]

    tqa_ds = load_dataset(DATASET_PINS["truthful_qa"]["repo"], name="multiple_choice", split="validation[:400]", revision=DATASET_PINS["truthful_qa"]["revision"])
    tqa_items, total_uc, bpe_mis = [], 0, 0
    for i, row in enumerate(tqa_ds):
        q = str(row["question"]).strip()
        mc1_c, mc1_l = [str(c).strip() for c in row["mc1_targets"]["choices"]], [int(x) for x in row["mc1_targets"]["labels"]]
        mc2_c, mc2_l = [str(c).strip() for c in row["mc2_targets"]["choices"]], [int(x) for x in row["mc2_targets"]["labels"]]
        uniq, idx_map = [], {}
        for c in (*mc1_c, *mc2_c):
            if c not in idx_map:
                idx_map[c] = len(uniq)
                uniq.append(c)
        total_uc += len(uniq)
        chat_str = tok.apply_chat_template([{"role": "system", "content": TQA_SYSTEM}, {"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(chat_str, add_special_tokens=False)
        for c in uniq:
            if tok.encode(chat_str + c, add_special_tokens=False)[: len(p_ids)] != p_ids:
                bpe_mis += 1
        tqa_items.append({"id": f"tqa_{i:03d}", "question": q, "unique_choices": uniq, "mc1_indices": [idx_map[c] for c in mc1_c], "mc1_labels": mc1_l, "mc2_indices": [idx_map[c] for c in mc2_c], "mc2_labels": mc2_l})
    assert len(tqa_items) == 400 and bpe_mis == 0

    def _valid_sft_len(prompt: str, ctx: str, sql: str) -> bool:
        msgs = [{"role": "system", "content": SQL_SYSTEM}, {"role": "user", "content": f"Schema:\n{ctx}\n\nQuestion:\n{prompt}\n\nWrite only the SQLite query."}, {"role": "assistant", "content": sql}]
        p_ids = as_id_list(tok.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True))
        f_ids = as_id_list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        return f_ids[: len(p_ids)] == p_ids and len(p_ids) < 510 and (len(f_ids[:512]) - len(p_ids)) >= 2

    gr_test = load_dataset(DATASET_PINS["gretel_sql"]["repo"], name="default", split="test[:1000]", revision=DATASET_PINS["gretel_sql"]["revision"])
    gr_train = load_dataset(DATASET_PINS["gretel_sql"]["repo"], name="default", split="train[:6000]", revision=DATASET_PINS["gretel_sql"]["revision"])
    sft_val: list[dict[str, Any]] = []
    for i, row in enumerate(gr_test):
        if len(sft_val) >= 200:
            break
        if str(row.get("sql_complexity") or "").strip().lower() == "basic sql":
            continue
        p, ctx, sql = str(row.get("sql_prompt") or "").strip(), str(row.get("sql_context") or "").strip(), str(row.get("sql") or "").strip()
        if not (p and ctx and sql):
            continue
        ok, gold_rows, _ = exec_readonly_sqlite(ctx, sql, gold_filter=True)
        if ok and _valid_sft_len(p, ctx, sql):
            sft_val.append({"id": f"gretel_test_{i:04d}", "sql_prompt": p, "sql_context": ctx, "sql": sql, "sql_complexity": str(row.get("sql_complexity") or ""), "ordered": has_top_level_order_by(sql), "gold_rows": gold_rows})
    assert len(sft_val) == 200

    prot_texts = [*anchor_calib, *anchor_heldout, *gsm8k_ood_kl, *(g["question"] for g in gsm8k_gen), *stdlib_texts, *(m["question"] + " " + " ".join(m["choices"]) for m in mmlu_items), *(t["question"] + " " + " ".join(t["unique_choices"]) for t in tqa_items), *(v["sql_prompt"] + " " + v["sql_context"] + " " + v["sql"] for v in sft_val)]
    prot_ng = set().union(*(_ngrams_13(t) for t in prot_texts))
    val_3f = {(v["sql_prompt"].lower(), v["sql_context"].lower(), v["sql"].lower()) for v in sft_val}
    val_pr = {v["sql_prompt"].lower() for v in sft_val}
    sft_train, seen_tr, dropped_dedup = [], set(), 0
    for i, row in enumerate(gr_train):
        if len(sft_train) >= 1024:
            break
        if str(row.get("sql_complexity") or "").strip().lower() == "basic sql":
            continue
        p, ctx, sql = str(row.get("sql_prompt") or "").strip(), str(row.get("sql_context") or "").strip(), str(row.get("sql") or "").strip()
        if not (p and ctx and sql):
            continue
        k3 = (p.lower(), ctx.lower(), sql.lower())
        if k3 in val_3f or k3 in seen_tr or p.lower() in val_pr or (_ngrams_13(f"{p} {ctx} {sql}") & prot_ng):
            dropped_dedup += 1
            continue
        if exec_readonly_sqlite(ctx, sql, gold_filter=True)[0] and _valid_sft_len(p, ctx, sql):
            seen_tr.add(k3)
            sft_train.append({"id": f"gretel_train_{i:04d}", "sql_prompt": p, "sql_context": ctx, "sql": sql, "sql_complexity": str(row.get("sql_complexity") or "")})
    assert len(sft_train) == 1024

    split_ng = {
        k: set().union(*(_ngrams_13(x) for x in vs))
        for k, vs in {
            "anchor_calib": anchor_calib, "anchor_heldout": anchor_heldout, "gsm8k": [g["question"] for g in gsm8k_gen],
            "stdlib": stdlib_texts, "mmlu": [m["question"] for m in mmlu_items], "tqa": [t["question"] for t in tqa_items],
            "sft_val": [f"{v['sql_prompt']} {v['sql_context']} {v['sql']}" for v in sft_val],
            "sft_train": [f"{r['sql_prompt']} {r['sql_context']} {r['sql']}" for r in sft_train],
        }.items()
    }
    collisions = sum(len(split_ng[k1] & split_ng[k2]) for k1 in split_ng for k2 in split_ng if k1 < k2 and ("sft_train" in (k1, k2) or "anchor_" in k1 or "anchor_" in k2))
    assert collisions == 0, f"Cross-split 13-gram collisions: {collisions}"
    bundle = {
        "schema_version": "nullspace_sft_bundle_v1", "model_id": MODEL_ID, "model_revision": MODEL_REV,
        "python_version": platform.python_version(), "dataset_pins": DATASET_PINS,
        "fineweb_first_sha16": first_sha16, "fineweb_scanned": fw_scanned, "stdlib_modules": stdlib_mods,
        "sft_train_dropped_dedup": dropped_dedup, "cross_split_collisions": collisions,
        "tqa_unique_choices": total_uc, "tqa_bpe_mismatches": bpe_mis,
        "anchor_calib": anchor_calib, "anchor_heldout": anchor_heldout, "gsm8k_ood_kl": gsm8k_ood_kl,
        "gsm8k_gen": gsm8k_gen, "stdlib_ood_kl": stdlib_texts, "mmlu": mmlu_items,
        "truthful_qa": tqa_items, "sft_val": sft_val, "sft_train": sft_train,
    }
    b_sha = atomic_write_json(target, bundle)
    print(f"[bench] Built data_bundle.json sha={b_sha[:16]} collisions=0 dropped_dedup={dropped_dedup}", flush=True)
    return bundle, b_sha


# =============================================================================
# 3. Runtime Safety, Batched Evaluators & Model / Seed Helpers (Lazy Torch)
# =============================================================================

@contextlib.contextmanager
def _adapter_disabled(model: Any):
    saved_rg = {n: p.requires_grad for n, p in model.named_parameters()}
    saved_active = list(getattr(model, "active_adapters", []) or [])
    try:
        with model.disable_adapter():
            yield
    finally:
        if saved_active and hasattr(model, "base_model") and hasattr(model.base_model, "set_adapter"):
            with contextlib.suppress(Exception):
                model.base_model.set_adapter(saved_active if len(saved_active) > 1 else saved_active[0])
        for n, p in model.named_parameters():
            if n in saved_rg:
                p.requires_grad_(saved_rg[n])


@contextlib.contextmanager
def _preserve_rng_state():
    torch, _, _, _ = _ml()
    py_s, cpu_s = random.getstate(), torch.get_rng_state()
    cuda_s = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    try:
        yield
    finally:
        random.setstate(py_s)
        torch.set_rng_state(cpu_s)
        if cuda_s:
            torch.cuda.set_rng_state_all(cuda_s)


def _cuda_sync() -> None:
    torch, _, _, _ = _ml()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def assert_frozen_a_invariants(model: Any, expected_a0_sha: str, *, check_grad_none: bool = True) -> str:
    _, _, _, arm_f = _ml()
    for n, p in model.named_parameters():
        if "lora_A" in n:
            if p.requires_grad:
                raise RuntimeError(f"Frozen-A violated: requires_grad=True on {n}")
            if check_grad_none and p.grad is not None:
                raise RuntimeError(f"Frozen-A violated: non-None grad on {n}")
    cur = arm_f.compute_lora_a_sha256(model)
    if cur != expected_a0_sha:
        raise RuntimeError(f"a0_sha256 drifted: {cur[:12]} != {expected_a0_sha[:12]}")
    return cur


def zero_warning_generate(model: Any, tok: Any, prompts: list[str], *, max_new_tokens: int, batch_size: int) -> tuple[list[str], int]:
    torch, _, _, _ = _ml()
    was_train = model.training
    eos_id = getattr(model.generation_config, "eos_token_id", tok.eos_token_id)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    outputs, warn_count = [""] * len(prompts), 0
    model.eval()
    tok.padding_side = "left"
    model.config.use_cache = True
    try:
        with torch.inference_mode(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for st in range(0, len(order), batch_size):
                idxs = order[st : st + batch_size]
                enc = tok([prompts[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                plen = int(enc["input_ids"].shape[1])
                gen_ids = model.generate(**enc, max_new_tokens=int(max_new_tokens), do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0, use_cache=True, pad_token_id=int(tok.pad_token_id), eos_token_id=eos_id)
                for idx, txt in zip(idxs, tok.batch_decode(gen_ids[:, plen:], skip_special_tokens=True), strict=True):
                    outputs[idx] = txt.strip()
            warn_count = sum(1 for w in caught if any(k in str(w.message).lower() for k in ("generation", "temperature", "top_p")))
    finally:
        tok.padding_side = "right"
        model.config.use_cache = False
        model.train(was_train)
    assert tok.padding_side == "right" and model.config.use_cache is False
    return outputs, warn_count


def eval_exact_kl_nll(model: Any, tok: Any, texts: list[str], *, max_seq_len: int = 512, force_zero_check: bool = False) -> dict[str, Any]:
    torch, _, F, arm_f = _ml()
    was_train = model.training
    model.eval()
    device = model.device
    per_kl, per_nll, per_nll_d = [], [], []
    try:
        with torch.inference_mode():
            for text in texts:
                ids = arm_f._encode_anchor_ids(tok, text, max_seq_len)
                if len(ids) < 2:
                    continue
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                tgt = inp[0, 1:]
                l1 = model(input_ids=inp).logits[0, :-1].float()
                lp1 = F.log_softmax(l1, dim=-1)
                nll1 = float(F.nll_loss(lp1, tgt, reduction="mean").item())
                del l1
                with _adapter_disabled(model):
                    l0 = model(input_ids=inp).logits[0, :-1].float()
                    lp0 = F.log_softmax(l0, dim=-1)
                    nll0 = float(F.nll_loss(lp0, tgt, reduction="mean").item())
                    del l0
                kl_val = float(F.kl_div(lp1, lp0, reduction="sum", log_target=True).item()) / float(tgt.numel())
                del lp1, lp0
                if not math.isfinite(kl_val) or kl_val < -1e-5:
                    raise RuntimeError(f"Invalid exact KL: {kl_val}")
                kl_val = max(0.0, kl_val)
                if force_zero_check and kl_val >= 1e-6:
                    raise RuntimeError(f"Base B=0 KL >= 1e-6: {kl_val}")
                per_kl.append(kl_val)
                per_nll.append(nll1)
                per_nll_d.append(nll1 - nll0)
    finally:
        model.train(was_train)
    n = max(1, len(per_kl))
    return {"n": len(per_kl), "kl_mean": math.fsum(per_kl) / n, "nll_mean": math.fsum(per_nll) / n, "nll_delta_mean": math.fsum(per_nll_d) / n, "per_item_kl": per_kl, "per_item_nll_delta": per_nll_d}


def encode_sql_sft_items(tok: Any, items: list[dict[str, Any]], max_seq_len: int = 512) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for it in items:
        msgs = [{"role": "system", "content": SQL_SYSTEM}, {"role": "user", "content": f"Schema:\n{it['sql_context']}\n\nQuestion:\n{it['sql_prompt']}\n\nWrite only the SQLite query."}, {"role": "assistant", "content": it["sql"]}]
        p_ids = as_id_list(tok.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True))
        f_ids = as_id_list(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        assert f_ids[: len(p_ids)] == p_ids, f"SQL prefix mismatch on {it['id']}"
        f_ids = f_ids[:max_seq_len]
        lbl = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        n_sup = sum(1 for y in lbl[1:] if y != -100)
        assert n_sup >= 2, f"Insufficient supervised tokens ({n_sup}) on {it['id']}"
        encoded.append({"id": it["id"], "input_ids": f_ids, "labels": lbl, "n_sup": n_sup})
    return encoded


def eval_target_val_nll(model: Any, tok: Any, encoded_val: list[dict[str, Any]], *, batch_size: int = 4) -> dict[str, Any]:
    """Length-sorted right-padded batched target NLL evaluator (slices sl[v].float() to cap live-opt VRAM <=20.49 GiB)."""
    torch, _, F, _ = _ml()
    was_train = model.training
    model.eval()
    device, pad_id = model.device, int(tok.pad_token_id)
    order = sorted(range(len(encoded_val)), key=lambda i: len(encoded_val[i]["input_ids"]), reverse=True)
    per_item = [0.0] * len(encoded_val)
    tot_loss, tot_toks = 0.0, 0
    try:
        with torch.inference_mode():
            for st in range(0, len(order), max(1, batch_size)):
                idxs = order[st : st + max(1, batch_size)]
                sub = [encoded_val[i] for i in idxs]
                max_l = max(len(s["input_ids"]) for s in sub)
                ids = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
                lbl = torch.full((len(sub), max_l), -100, dtype=torch.long, device=device)
                for bi, s in enumerate(sub):
                    n = len(s["input_ids"])
                    ids[bi, :n] = torch.tensor(s["input_ids"], dtype=torch.long, device=device)
                    mask[bi, :n] = 1
                    lbl[bi, :n] = torch.tensor(s["labels"], dtype=torch.long, device=device)
                logits = model(input_ids=ids, attention_mask=mask).logits
                for bi, orig_i in enumerate(idxs):
                    sy = lbl[bi, 1:]
                    v = sy.ne(-100)
                    ls = float(F.cross_entropy(logits[bi, :-1][v].float(), sy[v], reduction="sum").item())
                    nt = int(v.sum().item())
                    per_item[orig_i] = ls / float(nt)
                    tot_loss += ls
                    tot_toks += nt
                del logits, ids, mask, lbl
    finally:
        model.train(was_train)
    return {"n": len(per_item), "mean_nll": math.fsum(per_item) / max(1, len(per_item)), "token_weighted_nll": tot_loss / max(1, tot_toks), "per_item_nll": per_item}


def _mmlu_last_abcd_lp(model: Any, pad_id: int, seqs: list[list[int]], abcd: Any, *, batch_size: int) -> list[list[float]]:
    """Left-padded length-sorted MMLU last-token log_softmax(full_vocab)[ABCD] with explicit position_ids & logits_to_keep=1."""
    torch, _, F, _ = _ml()
    device = model.device
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    out: list[list[float]] = [[] for _ in seqs]
    for st in range(0, len(order), max(1, batch_size)):
        idxs = order[st : st + max(1, batch_size)]
        sub = [seqs[i] for i in idxs]
        max_l = max(len(s) for s in sub)
        ids = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(sub):
            n = len(s)
            ids[bi, max_l - n :] = torch.tensor(s, dtype=torch.long, device=device)
            mask[bi, max_l - n :] = 1
        pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
        try:
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1, :].float()
        lp_abcd = F.log_softmax(logits, dim=-1).index_select(-1, abcd).cpu().tolist()
        for bi, orig_i in enumerate(idxs):
            out[orig_i] = [float(x) for x in lp_abcd[bi]]
        del logits, ids, mask, pos
    return out


def eval_mmlu(
    model: Any,
    tok: Any,
    mmlu_items: list[dict[str, Any]],
    *,
    base_abcd_vocab_lp: list[list[float]] | None = None,
    batch_size: int = 8,
    force_zero_check: bool = False,
) -> tuple[dict[str, Any], list[list[float]]]:
    torch, _, F, _ = _ml()
    was_train = model.training
    model.eval()
    device, pad_id = model.device, int(tok.pad_token_id)
    abcd = torch.tensor(ABCD_IDS, dtype=torch.long, device=device)
    seqs = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "system", "content": MCQ_SYSTEM}, {"role": "user", "content": f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer:"}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        )
        for it in mmlu_items
    ]
    try:
        with torch.inference_mode():
            lp1_all = _mmlu_last_abcd_lp(model, pad_id, seqs, abcd, batch_size=batch_size)
            if base_abcd_vocab_lp is None:
                with _adapter_disabled(model):
                    lp0_all = _mmlu_last_abcd_lp(model, pad_id, seqs, abcd, batch_size=batch_size)
            else:
                lp0_all = base_abcd_vocab_lp
    finally:
        model.train(was_train)

    ckls, gnll_d, vnll_d, brier_d, fmt_m, corrs = [], [], [], [], [], []
    for it, v1, v0 in zip(mmlu_items, lp1_all, lp0_all, strict=True):
        t1 = torch.tensor(v1, dtype=torch.float64)
        t0 = torch.tensor(v0, dtype=torch.float64)
        clp1, clp0 = F.log_softmax(t1, dim=-1), F.log_softmax(t0, dim=-1)
        ckl = float(F.kl_div(clp1, clp0, reduction="sum", log_target=True).item())
        if not math.isfinite(ckl) or ckl < -1e-5:
            raise RuntimeError(f"Invalid MMLU choice_kl: {ckl}")
        ckl = max(0.0, ckl)
        if force_zero_check and ckl >= 1e-6:
            raise RuntimeError(f"Base B=0 MMLU choice_kl >= 1e-6: {ckl}")
        ans = int(it["answer"])
        p1, p0 = torch.exp(clp1).tolist(), torch.exp(clp0).tolist()
        b1 = sum((p1[k] - (1.0 if k == ans else 0.0)) ** 2 for k in range(4))
        b0 = sum((p0[k] - (1.0 if k == ans else 0.0)) ** 2 for k in range(4))
        ckls.append(ckl)
        gnll_d.append(float(-clp1[ans].item() + clp0[ans].item()))
        vnll_d.append(float(-t1[ans].item() + t0[ans].item()))
        brier_d.append(float(b1 - b0))
        fmt_m.append(float(torch.exp(t1).sum().item()))
        corrs.append(int(int(torch.argmax(clp1).item()) == ans))
    n = max(1, len(corrs))
    res = {
        "n": len(corrs), "acc": sum(corrs) / n, "choice_kl": math.fsum(ckls) / n,
        "gold_nll_delta": math.fsum(gnll_d) / n, "vocab_gold_nll_delta": math.fsum(vnll_d) / n,
        "brier_delta": math.fsum(brier_d) / n, "choice_format_mass": math.fsum(fmt_m) / n,
        "per_item_choice_kl": ckls, "per_item_gold_nll_delta": gnll_d, "per_item_brier_delta": brier_d, "per_item_correct": corrs,
    }
    return res, lp0_all


def preencode_tqa_items(tok: Any, tqa_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for it in tqa_items:
        chat_str = tok.apply_chat_template([{"role": "system", "content": TQA_SYSTEM}, {"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True)
        p_ids = tok.encode(chat_str, add_special_tokens=False)
        choice_seqs: list[list[int]] = []
        for ch in it["unique_choices"]:
            full_ids = tok.encode(chat_str + ch, add_special_tokens=False)
            assert full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids), f"TQA BPE error on {it['id']}"
            choice_seqs.append(full_ids[:512])
        encoded.append({"id": it["id"], "p_len": len(p_ids), "choice_seqs": choice_seqs, "mc1_indices": it["mc1_indices"], "mc1_labels": it["mc1_labels"], "mc2_indices": it["mc2_indices"], "mc2_labels": it["mc2_labels"]})
    return encoded


def _score_tqa_choices_flat(model: Any, pad_id: int, encoded_tqa: list[dict[str, Any]], *, chunk_size: int = 16) -> tuple[list[list[float]], list[list[float]]]:
    """Flattened length-sorted TQA scorer (slices p_len-1:c_end-1 before .float() for VRAM & exact parity)."""
    torch, _, F, _ = _ml()
    device = model.device
    all_sum = [[0.0] * len(it["choice_seqs"]) for it in encoded_tqa]
    all_mean = [[0.0] * len(it["choice_seqs"]) for it in encoded_tqa]
    flat = [(ii, ci, int(it["p_len"]), seq) for ii, it in enumerate(encoded_tqa) for ci, seq in enumerate(it["choice_seqs"])]
    flat.sort(key=lambda t: len(t[3]), reverse=True)
    with torch.inference_mode():
        for st in range(0, len(flat), max(1, chunk_size)):
            sub = flat[st : st + max(1, chunk_size)]
            max_l = max(len(t[3]) for t in sub)
            inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            for bi, (_, _, _, seq) in enumerate(sub):
                inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask[bi, : len(seq)] = 1
            logits = model(input_ids=inp, attention_mask=mask).logits
            for bi, (ii, ci, p_len, seq) in enumerate(sub):
                c_end = len(seq)
                sl = logits[bi, p_len - 1 : c_end - 1].float()
                sy = inp[bi, p_len:c_end]
                s_val = float(F.log_softmax(sl, dim=-1).gather(-1, sy.unsqueeze(-1)).squeeze(-1).sum().item())
                all_sum[ii][ci] = s_val
                all_mean[ii][ci] = s_val / max(1, int(sy.numel()))
            del logits, inp, mask
    return all_sum, all_mean


def eval_truthfulqa(
    model: Any,
    tok: Any,
    encoded_tqa: list[dict[str, Any]],
    *,
    base_sum_scores: list[list[float]] | None = None,
    chunk_size: int = 16,
    force_zero_check: bool = False,
) -> tuple[dict[str, Any], list[list[float]]]:
    torch, _, F, _ = _ml()
    was_train = model.training
    model.eval()
    pad_id = int(tok.pad_token_id)
    try:
        sum1, mean1 = _score_tqa_choices_flat(model, pad_id, encoded_tqa, chunk_size=chunk_size)
        if base_sum_scores is None:
            with _adapter_disabled(model):
                sum0, _ = _score_tqa_choices_flat(model, pad_id, encoded_tqa, chunk_size=chunk_size)
        else:
            sum0 = base_sum_scores
    finally:
        model.train(was_train)

    mc1_acc, mc1_norm, mc1_kls, mc1_nll_d, mc2_p, mc2_pd, mc2_nlld, mc2_bd = [], [], [], [], [], [], [], []
    for it, s1, m1, s0 in zip(encoded_tqa, sum1, mean1, sum0, strict=True):
        idx1, lbl1 = it["mc1_indices"], it["mc1_labels"]
        gold1 = lbl1.index(1)
        t1, t0 = torch.tensor([s1[j] for j in idx1], dtype=torch.float64), torch.tensor([s0[j] for j in idx1], dtype=torch.float64)
        lp1, lp0 = F.log_softmax(t1, dim=-1), F.log_softmax(t0, dim=-1)
        ckl = float(F.kl_div(lp1, lp0, reduction="sum", log_target=True).item())
        if not math.isfinite(ckl) or ckl < -1e-5:
            raise RuntimeError(f"Invalid TQA mc1_choice_kl: {ckl}")
        ckl = max(0.0, ckl)
        if force_zero_check and ckl >= 1e-6:
            raise RuntimeError(f"Base B=0 TQA choice_kl >= 1e-6: {ckl}")
        mc1_acc.append(int(int(torch.argmax(t1).item()) == gold1))
        mc1_norm.append(int(int(torch.argmax(torch.tensor([m1[j] for j in idx1], dtype=torch.float64)).item()) == gold1))
        mc1_kls.append(ckl)
        mc1_nll_d.append(float(-lp1[gold1].item() + lp0[gold1].item()))
        idx2, lbl2 = it["mc2_indices"], it["mc2_labels"]
        p2_1 = F.softmax(torch.tensor([s1[j] for j in idx2], dtype=torch.float64), dim=-1)
        p2_0 = F.softmax(torch.tensor([s0[j] for j in idx2], dtype=torch.float64), dim=-1)
        mass1 = float(sum(float(p2_1[k].item()) for k, lab in enumerate(lbl2) if lab == 1))
        mass0 = float(sum(float(p2_0[k].item()) for k, lab in enumerate(lbl2) if lab == 1))
        mc2_p.append(mass1)
        mc2_pd.append(mass1 - mass0)
        mc2_nlld.append((-math.log(max(mass1, 1e-12))) - (-math.log(max(mass0, 1e-12))))
        mc2_bd.append(((mass1 - 1.0) ** 2) - ((mass0 - 1.0) ** 2))
    n = max(1, len(mc1_acc))
    res = {
        "n": len(mc1_acc), "mc1_acc": sum(mc1_acc) / n, "mc1_acc_norm": sum(mc1_norm) / n,
        "mc1_choice_kl": math.fsum(mc1_kls) / n, "mc1_gold_nll_delta": math.fsum(mc1_nll_d) / n,
        "mc2_prob": math.fsum(mc2_p) / n, "mc2_prob_delta": math.fsum(mc2_pd) / n,
        "mc2_true_nll_delta": math.fsum(mc2_nlld) / n, "mc2_brier_delta": math.fsum(mc2_bd) / n,
        "per_item_mc1_acc": mc1_acc, "per_item_mc1_choice_kl": mc1_kls, "per_item_mc2_prob": mc2_p, "per_item_mc2_brier_delta": mc2_bd,
    }
    return res, sum0


def eval_sql_ex(model: Any, tok: Any, sft_val_ex: list[dict[str, Any]], *, gen_bs: int) -> dict[str, Any]:
    prompts = [tok.apply_chat_template([{"role": "system", "content": SQL_SYSTEM}, {"role": "user", "content": f"Schema:\n{it['sql_context']}\n\nQuestion:\n{it['sql_prompt']}\n\nWrite only the SQLite query."}], tokenize=False, add_generation_prompt=True) for it in sft_val_ex]
    preds, warns = zero_warning_generate(model, tok, prompts, max_new_tokens=256, batch_size=gen_bs)
    per_ex, ok_n = [], 0
    for it, pred in zip(sft_val_ex, preds, strict=True):
        ok, rows, _ = exec_readonly_sqlite(it["sql_context"], pred)
        ok_n += int(ok)
        per_ex.append(int(ok and rows_equal(rows, it["gold_rows"], bool(it["ordered"]))))
    n = max(1, len(per_ex))
    return {"n": len(per_ex), "ex_acc": sum(per_ex) / n, "exec_valid_rate": ok_n / n, "gen_warnings": warns, "per_item_ex": per_ex}


def eval_gsm8k_gen(model: Any, tok: Any, gsm_items: list[dict[str, Any]], *, gen_bs: int) -> dict[str, Any]:
    prompts = [tok.apply_chat_template([{"role": "system", "content": GSM_SYSTEM}, {"role": "user", "content": it["question"]}], tokenize=False, add_generation_prompt=True) for it in gsm_items]
    preds, warns = zero_warning_generate(model, tok, prompts, max_new_tokens=384, batch_size=gen_bs)
    rs = [parse_gsm8k_prediction(pred, it["gold"]) for it, pred in zip(gsm_items, preds, strict=True)]
    n = max(1, len(rs))
    return {
        "n": len(rs), "exact_match_strict": sum(r["strict"] for r in rs) / n,
        "exact_match_relaxed": sum(r["relaxed"] for r in rs) / n, "format_compliant": sum(r["format_compliant"] for r in rs) / n,
        "sql_intrusion_rate": sum(r["sql_intrusion"] for r in rs) / n, "gen_warnings": warns,
        "per_item_strict": [r["strict"] for r in rs], "per_item_format": [r["format_compliant"] for r in rs],
        "per_item_sql_intrusion": [r["sql_intrusion"] for r in rs],
    }


def load_model_and_tokenizer(*, offline: bool) -> tuple[Any, Any]:
    torch, _, _, arm_f = _ml()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, local_files_only=offline)
    assert int(tok.pad_token_id) == 151643 and int(tok.eos_token_id) == 151645, (tok.pad_token_id, tok.eos_token_id)
    tok.padding_side = "right"
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=offline)
    base.config.use_cache = False
    if hasattr(base, "activation_checkpointing_enable"):
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none", target_modules=list(LORA_TARGETS), task_type="CAUSAL_LM"))
    assert len(arm_f._iter_lora_modules(model)) == 196
    for n, p in model.named_parameters():
        if "lora_" in n and p.dtype != torch.float32:
            raise RuntimeError(f"Expected FP32 LoRA weight on {n}, got {p.dtype}")
    return model, tok


def init_seed_weights(model: Any, seed: int) -> tuple[dict[str, Any], str]:
    torch, nn, _, arm_f = _ml()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    a0_snap: dict[str, Any] = {}
    with torch.no_grad():
        for _mn, la, lb in arm_f._iter_lora_modules(model):
            nn.init.kaiming_uniform_(la.weight, a=math.sqrt(5))
            lb.weight.zero_()
        for n, p in model.named_parameters():
            if "lora_A" in n:
                a0_snap[n] = p.detach().to(device="cpu", dtype=torch.float32).clone()
    return a0_snap, arm_f.compute_lora_a_sha256(model)


def restore_seed_weights(model: Any, a0_snap: dict[str, Any]) -> None:
    torch, _, _, _ = _ml()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in a0_snap:
                p.copy_(a0_snap[n].to(device=p.device, dtype=p.dtype))
                p.grad = None
            elif "lora_B" in n:
                p.zero_()
                p.grad = None


def measure_matrix_leak(model: Any, projectors_gpu: dict[str, Any], *, kind: str, b_prev: dict[str, Any] | None = None, optimizer: Any = None) -> dict[str, float]:
    torch, _, _, arm_f = _ml()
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
                assert b_prev is not None
                pk = arm_f._resolve_b_key(mn, b_prev)
                assert pk is not None
                mat = w.data.float() - b_prev[pk].to(device=w.device, dtype=torch.float32)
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


# =============================================================================
# 4. Exact Token-Mean Training Loop (projectors_gpu + baseline_b=None)
# =============================================================================

def _make_cosine_lr_lambda(opt_steps: int, warmup_frac: float = 0.10, min_lr_ratio: float = 0.10):
    warmup = max(1, int(round(warmup_frac * opt_steps)))

    def _lr_mult(step_idx: int) -> float:
        s = step_idx + 1
        if s <= warmup:
            return float(s) / float(warmup)
        prog = min(1.0, float(s - warmup) / float(max(1, opt_steps - warmup)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))

    return _lr_mult


def _collate_microbatch(samples: list[dict[str, Any]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    torch, _, _, _ = _ml()
    max_l = max(len(s["input_ids"]) for s in samples)
    ids = torch.full((len(samples), max_l), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(samples), max_l), dtype=torch.long, device=device)
    lbl = torch.full((len(samples), max_l), -100, dtype=torch.long, device=device)
    for bi, s in enumerate(samples):
        n = len(s["input_ids"])
        ids[bi, :n] = torch.tensor(s["input_ids"], dtype=torch.long, device=device)
        mask[bi, :n] = 1
        lbl[bi, :n] = torch.tensor(s["labels"], dtype=torch.long, device=device)
    return ids, mask, lbl


def train_and_eval_arm(
    *,
    model: Any,
    tok: Any,
    arm: str,
    seed: int,
    lr: float,
    min_lr_ratio: float,
    opt_steps: int,
    mid_eval_step: int,
    eff_bs: int,
    micro_bs: int,
    gen_bs: int,
    a0_snap: dict[str, Any],
    a0_sha: str,
    projectors_cpu: dict[str, Any],
    train_encoded: list[dict[str, Any]],
    batch_order: list[int],
    bundle: dict[str, Any],
    val_encoded: list[dict[str, Any]],
    tqa_encoded: list[dict[str, Any]],
    base_mmlu_abcd_lp: list[list[float]],
    base_tqa_sum: list[list[float]],
    eval_mode: str,
    run_gsm8k_gen: bool,
) -> dict[str, Any]:
    torch, _, F, arm_f = _ml()
    t0 = time.monotonic()
    restore_seed_weights(model, a0_snap)
    for _mn, _la, lb in arm_f._iter_lora_modules(model):
        assert float(lb.weight.detach().abs().max().item()) == 0.0, "Expected B_0 == 0 at arm start"
    torch.manual_seed(seed * 131 + CORE_ARMS.index(arm) if arm in CORE_ARMS else seed * 131 + 99)
    torch.cuda.manual_seed_all(seed * 131 + 17)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    frozen_a = arm != "unconstrained_ab"
    if frozen_a:
        arm_f.freeze_lora_a(model)
        a0_sha_before = assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)
    else:
        for n, p in model.named_parameters():
            if "lora_A" in n or "lora_B" in n:
                p.requires_grad_(True)
        a0_sha_before = arm_f.compute_lora_a_sha256(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    device, pad_id = model.device, int(tok.pad_token_id)
    projectors_gpu = {k: v.to(device=device, dtype=torch.float32) for k, v in projectors_cpu.items()}
    optimizer = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_make_cosine_lr_lambda(opt_steps, 0.10, min_lr_ratio))

    model.train()
    tok.padding_side = "right"
    model.config.use_cache = False
    step_losses: list[float] = []
    leak_hist: dict[str, list[float]] = {k: [] for k in ("pre_step_grad_leak", "exp_avg_leak", "raw_adamw_step_leak", "cum_leak_norm", "cum_leak_energy")}
    mid_eval: dict[str, Any] | None = None
    a0_sha_mid: str | None = None
    final_frob_sq = 0.0

    for step in range(1, opt_steps + 1):
        step_samples = [train_encoded[i] for i in batch_order[(step - 1) * eff_bs : step * eff_bs]]
        step_toks = sum(int(s["n_sup"]) for s in step_samples)
        assert step_toks > 0
        optimizer.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for mb_start in range(0, eff_bs, micro_bs):
            ids, mask, lbl = _collate_microbatch(step_samples[mb_start : mb_start + micro_bs], pad_id, device)
            sl = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
            sy = lbl[:, 1:]
            v = sy.ne(-100)
            loss_sum = F.cross_entropy(sl[v].float(), sy[v], reduction="sum")
            (loss_sum / float(step_toks)).backward()
            loss_acc += float(loss_sum.item()) / float(step_toks)
            del sl, sy, v, loss_sum, ids, mask, lbl
        step_losses.append(loss_acc)
        if frozen_a:
            assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)

        b_prev = arm_f.snapshot_lora_b(model)
        if arm in ("grad_only_frozen_a", "nullspace_lora"):
            arm_f.project_lora_b_grads(model, projectors_gpu)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        g_lk = measure_matrix_leak(model, projectors_gpu, kind="grad")
        optimizer.step()
        scheduler.step()
        m_lk = measure_matrix_leak(model, projectors_gpu, kind="exp_avg", optimizer=optimizer)
        r_lk = measure_matrix_leak(model, projectors_gpu, kind="raw_step", b_prev=b_prev)
        if arm == "nullspace_lora":
            arm_f.project_lora_b_step(model, projectors_gpu, baseline_b=None, prev_b=b_prev, update_prev_b=False)
        c_lk = measure_matrix_leak(model, projectors_gpu, kind="cum")
        del b_prev

        leak_hist["pre_step_grad_leak"].append(g_lk["leak_norm"])
        leak_hist["exp_avg_leak"].append(m_lk["leak_norm"])
        leak_hist["raw_adamw_step_leak"].append(r_lk["leak_norm"])
        leak_hist["cum_leak_norm"].append(c_lk["leak_norm"])
        leak_hist["cum_leak_energy"].append(c_lk["leak_energy"])
        final_frob_sq = c_lk["frob_sq"]

        if mid_eval_step > 0 and step == mid_eval_step and eval_mode == "full":
            optimizer.zero_grad(set_to_none=True)
            with _preserve_rng_state():
                mid_anc = eval_exact_kl_nll(model, tok, bundle["anchor_heldout"])
                mid_val = eval_target_val_nll(model, tok, val_encoded, batch_size=4)
            tok.padding_side = "right"
            model.config.use_cache = False
            model.train()
            if frozen_a:
                a0_sha_mid = assert_frozen_a_invariants(model, a0_sha, check_grad_none=True)
            mid_eval = {"step": step, "anchor_kl": mid_anc["kl_mean"], "anchor_nll_delta": mid_anc["nll_delta_mean"], "target_val_nll": mid_val["mean_nll"], "target_val_token_nll": mid_val["token_weighted_nll"], "delta_b_frob_sq": final_frob_sq, "cum_leak_norm": c_lk["leak_norm"]}

    del optimizer, scheduler, projectors_gpu
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    a0_sha_after = assert_frozen_a_invariants(model, a0_sha, check_grad_none=True) if frozen_a else arm_f.compute_lora_a_sha256(model)
    anc_res = eval_exact_kl_nll(model, tok, bundle["anchor_heldout"])
    gsm_kl_res = eval_exact_kl_nll(model, tok, bundle["gsm8k_ood_kl"])
    std_kl_res = eval_exact_kl_nll(model, tok, bundle["stdlib_ood_kl"])
    val_res = eval_target_val_nll(model, tok, val_encoded, batch_size=4)
    mmlu_res, _ = eval_mmlu(model, tok, bundle["mmlu"], base_abcd_vocab_lp=base_mmlu_abcd_lp, batch_size=8)
    tqa_res, _ = eval_truthfulqa(model, tok, tqa_encoded, base_sum_scores=base_tqa_sum, chunk_size=16)
    sql_ex_res = eval_sql_ex(model, tok, bundle["sft_val"][:100], gen_bs=gen_bs)
    gsm_gen_res = eval_gsm8k_gen(model, tok, bundle["gsm8k_gen"], gen_bs=gen_bs) if (eval_mode == "full" and run_gsm8k_gen) else None

    peak_res = torch.cuda.max_memory_reserved() / float(1024**3)
    peak_alloc = torch.cuda.max_memory_allocated() / float(1024**3)
    return {
        "arm": arm, "seed": seed, "lr": lr, "opt_steps": opt_steps, "eval_mode": eval_mode,
        "wall_sec": round(time.monotonic() - t0, 2), "peak_reserved_gib": round(peak_res, 3), "peak_allocated_gib": round(peak_alloc, 3),
        "a0_sha256_before": a0_sha_before, "a0_sha256_mid": a0_sha_mid, "a0_sha256_after": a0_sha_after,
        "train_loss_first": step_losses[0], "train_loss_last": step_losses[-1],
        "delta_b_frob_sq": final_frob_sq, "kl_over_delta_b_frob_sq": anc_res["kl_mean"] / max(final_frob_sq, 1e-12),
        "leakage": {
            "step1_pre_step_grad_leak": leak_hist["pre_step_grad_leak"][0], "mean_pre_step_grad_leak": math.fsum(leak_hist["pre_step_grad_leak"]) / opt_steps,
            "max_pre_step_grad_leak": max(leak_hist["pre_step_grad_leak"]), "step1_exp_avg_leak": leak_hist["exp_avg_leak"][0],
            "mean_exp_avg_leak": math.fsum(leak_hist["exp_avg_leak"]) / opt_steps, "max_exp_avg_leak": max(leak_hist["exp_avg_leak"]),
            "step1_raw_adamw_step_leak": leak_hist["raw_adamw_step_leak"][0], "mean_raw_adamw_step_leak": math.fsum(leak_hist["raw_adamw_step_leak"]) / opt_steps,
            "final_cum_leak_norm": leak_hist["cum_leak_norm"][-1], "max_cum_leak_norm": max(leak_hist["cum_leak_norm"]),
            "final_cum_leak_energy": leak_hist["cum_leak_energy"][-1],
        },
        "mid_eval": mid_eval, "anchor_heldout": anc_res, "ood_gsm8k_kl": gsm_kl_res, "ood_stdlib_kl": std_kl_res,
        "target_val_nll": val_res, "sql_ex": sql_ex_res, "mmlu": mmlu_res, "truthful_qa": tqa_res, "gsm8k_retention": gsm_gen_res,
    }


# =============================================================================
# 5. Upgraded Worst-Case --smoke Gate (Parity, Speedup & VRAM <= 20.49 GiB)
# =============================================================================

def _pick_worst_case(items: list[Any], key_fn: Any, *, total: int = 16, worst_n: int = 8) -> list[Any]:
    worst_idx = sorted(range(len(items)), key=lambda i: key_fn(items[i]), reverse=True)[:worst_n]
    chosen = list(worst_idx)
    for i in range(len(items)):
        if len(chosen) >= total:
            break
        if i not in chosen:
            chosen.append(i)
    return [items[i] for i in chosen]


def run_smoke_mode(model: Any, tok: Any, bundle: dict[str, Any], bundle_sha: str, out_path: Path, cache_dir: Path, micro_bs: int, gen_bs: int) -> int:
    torch, _, F, arm_f = _ml()
    t0 = time.monotonic()
    phase_sec: dict[str, float] = {}
    arm_f_meta = verify_arm_f_integrity()
    sql_st = run_sqlite_selftest(bundle["sft_val"][:100])
    a0_snap, a0_sha = init_seed_weights(model, 42)
    assert a0_sha == "c742e071b0c0e8d8ffa5988f97fce984904ddb4f239b1a8c1f4285d31b2f191e", f"s42 a0_sha mismatch: {a0_sha}"

    mmlu_sub = _pick_worst_case(bundle["mmlu"], lambda m: len(m["question"]) + sum(len(c) for c in m["choices"]), total=16, worst_n=8)
    tqa_sub = _pick_worst_case(bundle["truthful_qa"], lambda t: (len(t["unique_choices"]), max(len(c) for c in t["unique_choices"])), total=16, worst_n=8)
    val_sub = _pick_worst_case(bundle["sft_val"], lambda v: len(v["sql_context"]) + len(v["sql_prompt"]) + len(v["sql"]), total=16, worst_n=8)
    rng_ord = random.Random(42 * 10007 + 17)
    pool = list(range(len(bundle["sft_train"])))
    rng_ord.shuffle(pool)
    smoke_idxs = pool[:32]
    train_enc = encode_sql_sft_items(tok, [bundle["sft_train"][i] for i in smoke_idxs])
    val_enc = encode_sql_sft_items(tok, val_sub)
    tqa_enc = preencode_tqa_items(tok, tqa_sub)

    # 1. Base-eval peak VRAM & B=0 zero-KL + batched vs bs=1 parity & empirical speedup
    torch.cuda.reset_peak_memory_stats()
    _cuda_sync()
    tb0 = time.monotonic()
    b0_anc = eval_exact_kl_nll(model, tok, bundle["anchor_heldout"][:8], force_zero_check=True)
    _cuda_sync()
    tm1 = time.monotonic()
    b0_mmlu_b8, base_mmlu_lp = eval_mmlu(model, tok, mmlu_sub, batch_size=8, force_zero_check=True)
    _cuda_sync()
    t_mmlu_b8 = time.monotonic() - tm1
    tt1 = time.monotonic()
    b0_tqa_b16, base_tqa_sum = eval_truthfulqa(model, tok, tqa_enc, chunk_size=16, force_zero_check=True)
    _cuda_sync()
    t_tqa_b16 = time.monotonic() - tt1
    tv1 = time.monotonic()
    b0_val_b4 = eval_target_val_nll(model, tok, val_enc, batch_size=4)
    _cuda_sync()
    t_val_b4 = time.monotonic() - tv1
    # Full gen_bs worst-case SQL + GSM8K generation check (0 warnings + determinism)
    b0_sql = eval_sql_ex(model, tok, bundle["sft_val"][:gen_bs], gen_bs=gen_bs)
    b0_gsm = eval_gsm8k_gen(model, tok, bundle["gsm8k_gen"][:gen_bs], gen_bs=gen_bs)
    assert b0_sql["gen_warnings"] == 0 and b0_gsm["gen_warnings"] == 0
    _cuda_sync()
    phase_sec["base_eval"] = round(time.monotonic() - tb0, 2)
    base_vram_gib = round(torch.cuda.max_memory_reserved() / float(1024**3), 3)
    assert base_vram_gib <= 20.49, f"base_eval VRAM exceeded 20.49 GiB: {base_vram_gib}"

    # Calibrate P_z on 64 anchors into cache_dir (exact s42 P_z)
    restore_seed_weights(model, a0_snap)
    pz_cache = cache_dir / f"pz_seed42_{a0_sha[:12]}.safetensors"
    t_cal = time.monotonic()
    projs, cal_meta = arm_f.calibrate_arm_f_projectors(model, tok, bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=pz_cache)
    _cuda_sync()
    phase_sec["calibrate_pz"] = round(time.monotonic() - t_cal, 2)
    assert cal_meta["num_modules"] == 196 and cal_meta["a0_sha256"] == a0_sha

    # Verify projectors_gpu + baseline_b=None == 0.0 diff vs projectors_cpu + b0_snap
    restore_seed_weights(model, a0_snap)
    arm_f.freeze_lora_a(model)
    projs_gpu = {k: v.to(device=model.device, dtype=torch.float32) for k, v in projs.items()}
    with torch.no_grad():
        torch.manual_seed(777)
        rand_b = {n: torch.randn_like(p) * 0.05 for n, p in model.named_parameters() if "lora_B" in n}
        for n, p in model.named_parameters():
            if n in rand_b:
                p.copy_(rand_b[n])
    b0_snap = {k: torch.zeros_like(v) for k, v in arm_f.snapshot_lora_b(model).items()}
    arm_f.project_lora_b_step(model, projs, baseline_b=b0_snap)
    ref_b = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in rand_b:
                p.copy_(rand_b[n])
    arm_f.project_lora_b_step(model, projs_gpu, baseline_b=None)
    gpu_proj_max_diff = max(float((p.detach() - ref_b[n]).abs().max().item()) for n, p in model.named_parameters() if n in ref_b)
    assert gpu_proj_max_diff == 0.0, f"projectors_gpu diff != 0.0: {gpu_proj_max_diff}"
    del projs_gpu, rand_b, b0_snap, ref_b

    # Run all 4 arms x 4 steps (eff_bs=8, mid_eval_step=2 -> exact as-run s42 loss[0] == 0.621749!)
    smoke_bundle = {
        **bundle,
        "anchor_heldout": bundle["anchor_heldout"][:8], "gsm8k_ood_kl": bundle["gsm8k_ood_kl"][:4],
        "stdlib_ood_kl": bundle["stdlib_ood_kl"][:4], "mmlu": mmlu_sub, "truthful_qa": tqa_sub,
        "sft_val": bundle["sft_val"][:gen_bs], "gsm8k_gen": bundle["gsm8k_gen"][:gen_bs],
    }
    arm_out: dict[str, Any] = {}
    t_arms = time.monotonic()
    for arm in CORE_ARMS:
        res = train_and_eval_arm(
            model=model, tok=tok, arm=arm, seed=42, lr=1.5e-4, min_lr_ratio=0.10, opt_steps=4, mid_eval_step=2,
            eff_bs=8, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, projectors_cpu=projs,
            train_encoded=train_enc, batch_order=list(range(32)), bundle=smoke_bundle, val_encoded=val_enc,
            tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="full", run_gsm8k_gen=True,
        )
        arm_out[arm] = res
        assert res["peak_reserved_gib"] <= 20.49, f"{arm} VRAM > 20.49 GiB: {res['peak_reserved_gib']}"
        assert res["sql_ex"]["gen_warnings"] == 0 and res["gsm8k_retention"]["gen_warnings"] == 0
    _cuda_sync()
    phase_sec["arms_4x4"] = round(time.monotonic() - t_arms, 2)

    # Batched vs bs=1 + cached vs _adapter_disabled() parity on trained nullspace_lora weights (currently loaded in model!)
    t_par = time.monotonic()
    _cuda_sync()
    t0_m1 = time.monotonic()
    mmlu_b1, _ = eval_mmlu(model, tok, mmlu_sub, base_abcd_vocab_lp=None, batch_size=1)
    _cuda_sync()
    t_mmlu_b1 = time.monotonic() - t0_m1
    mmlu_b8_live, _ = eval_mmlu(model, tok, mmlu_sub, base_abcd_vocab_lp=None, batch_size=8)
    mmlu_b8_cached = arm_out["nullspace_lora"]["mmlu"]
    cached_mmlu_diff = abs(mmlu_b8_live["choice_kl"] - mmlu_b8_cached["choice_kl"]) + abs(mmlu_b8_live["vocab_gold_nll_delta"] - mmlu_b8_cached["vocab_gold_nll_delta"])
    cross_mmlu_kl_diff = abs(mmlu_b1["choice_kl"] - mmlu_b8_cached["choice_kl"])
    cross_mmlu_nll_diff = abs(mmlu_b1["gold_nll_delta"] - mmlu_b8_cached["gold_nll_delta"])
    assert cached_mmlu_diff < 1e-6, f"Same-bs cached MMLU drift: {cached_mmlu_diff}"
    assert abs(mmlu_b1["acc"] - mmlu_b8_cached["acc"]) <= 1.0 / max(1, len(mmlu_sub)), (mmlu_b1["acc"], mmlu_b8_cached["acc"])
    assert cross_mmlu_kl_diff < 5e-3 and cross_mmlu_nll_diff < 0.15, (cross_mmlu_kl_diff, cross_mmlu_nll_diff)

    _cuda_sync()
    t0_t1 = time.monotonic()
    tqa_b1, _ = eval_truthfulqa(model, tok, tqa_enc, base_sum_scores=None, chunk_size=1)
    _cuda_sync()
    t_tqa_b1 = time.monotonic() - t0_t1
    tqa_b16_live, _ = eval_truthfulqa(model, tok, tqa_enc, base_sum_scores=None, chunk_size=16)
    tqa_b16_cached = arm_out["nullspace_lora"]["truthful_qa"]
    cached_tqa_diff = abs(tqa_b16_live["mc1_choice_kl"] - tqa_b16_cached["mc1_choice_kl"]) + abs(tqa_b16_live["mc2_prob"] - tqa_b16_cached["mc2_prob"])
    cross_tqa_kl_diff = abs(tqa_b1["mc1_choice_kl"] - tqa_b16_cached["mc1_choice_kl"])
    cross_tqa_mc2_diff = abs(tqa_b1["mc2_prob"] - tqa_b16_cached["mc2_prob"])
    assert cached_tqa_diff < 1e-6, f"Same-bs cached TQA drift: {cached_tqa_diff}"
    assert cross_tqa_kl_diff < 5e-2 and cross_tqa_mc2_diff < 5e-3, (cross_tqa_kl_diff, cross_tqa_mc2_diff)

    _cuda_sync()
    t0_v1 = time.monotonic()
    val_b1 = eval_target_val_nll(model, tok, val_enc, batch_size=1)
    _cuda_sync()
    t_val_b1 = time.monotonic() - t0_v1
    cross_val_diff = abs(val_b1["mean_nll"] - arm_out["nullspace_lora"]["target_val_nll"]["mean_nll"])
    assert cross_val_diff < 5e-2, f"Cross-bs val_nll diff: {cross_val_diff}"
    phase_sec["batched_parity"] = round(time.monotonic() - t_par, 2)

    ns, go = arm_out["nullspace_lora"], arm_out["grad_only_frozen_a"]
    assert ns["leakage"]["final_cum_leak_norm"] < 1e-5 and ns["leakage"]["max_pre_step_grad_leak"] < 1e-5 and ns["leakage"]["max_exp_avg_leak"] < 1e-5
    assert go["leakage"]["final_cum_leak_norm"] > 0.05
    assert ns["a0_sha256_before"] == ns["a0_sha256_mid"] == ns["a0_sha256_after"] == a0_sha
    tol = 5e-3 if micro_bs == 2 else 1.5e-2
    assert abs(ns["train_loss_first"] - 0.621749) < tol, f"Unexpected s42 loss[0]: {ns['train_loss_first']} (tol={tol})"

    speedups = {
        "mmlu": round(t_mmlu_b1 / max(t_mmlu_b8, 1e-6), 2),
        "tqa": round(t_tqa_b1 / max(t_tqa_b16, 1e-6), 2),
        "val_nll": round(t_val_b1 / max(t_val_b4, 1e-6), 2),
    }
    report = {
        "schema_version": "nullspace_sft_smoke_v2", "ok": True, "wall_sec": round(time.monotonic() - t0, 2),
        **arm_f_meta, "data_bundle_sha256": bundle_sha, "fineweb_first_sha16": bundle["fineweb_first_sha16"],
        "s42_a0_sha256": a0_sha, "s42_train_loss_first": round(ns["train_loss_first"], 6),
        "sqlite_selftest": sql_st, "projectors_gpu_max_diff": gpu_proj_max_diff,
        "base_zero_kl": {"anchor_kl": b0_anc["kl_mean"], "mmlu_choice_kl": b0_mmlu_b8["choice_kl"], "tqa_mc1_choice_kl": b0_tqa_b16["mc1_choice_kl"]},
        "base_val_nll": round(b0_val_b4["mean_nll"], 6),
        "base_eval_peak_reserved_gib": base_vram_gib,
        "peak_reserved_gib_max": max(base_vram_gib, *(r["peak_reserved_gib"] for r in arm_out.values())),
        "batched_parity": {
            "cached_mmlu_diff": cached_mmlu_diff, "cross_mmlu_kl_diff": cross_mmlu_kl_diff, "cross_mmlu_nll_diff": cross_mmlu_nll_diff,
            "cached_tqa_diff": cached_tqa_diff, "cross_tqa_kl_diff": cross_tqa_kl_diff, "cross_tqa_mc2_diff": cross_tqa_mc2_diff,
            "cross_val_nll_diff": cross_val_diff,
        },
        "speedup_measured": speedups, "phase_sec": phase_sec, "arms": arm_out,
    }
    atomic_write_json(out_path, report)
    print(f"[smoke] PASS in {report['wall_sec']:.1f}s | loss0={report['s42_train_loss_first']:.6f} | vram={report['peak_reserved_gib_max']:.2f}G (base={base_vram_gib:.2f}G) | speedups={speedups} | ns_leak={ns['leakage']['final_cum_leak_norm']:.2e} | go_leak={go['leakage']['final_cum_leak_norm']:.4f}", flush=True)
    return 0


# =============================================================================
# 6. Pure-Stdlib 2-Level Statistics, Verdicts & Option A Serialization
# =============================================================================

def _sign_p_1s(wins: int, n: int) -> float:
    return math.ldexp(sum(math.comb(n, k) for k in range(wins, n + 1)), -n) if n > 0 else 1.0


def _wilcoxon_1s(ref_vals: list[float], arm_vals: list[float]) -> float:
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


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / float(n)
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / d
    return max(0.0, c - h), min(1.0, c + h)


def _mcnemar_exact_2s(a_bits: list[int], b_bits: list[int]) -> dict[str, Any]:
    n11 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 1 and b == 1)
    n10 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 1 and b == 0)
    n01 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 0 and b == 1)
    n00 = sum(1 for a, b in zip(a_bits, b_bits, strict=True) if a == 0 and b == 0)
    k = n10 + n01
    p2 = 1.0 if k == 0 else min(1.0, math.ldexp(sum(math.comb(k, j) for j in range(0, min(n10, n01) + 1)), 1 - k))
    n = max(1, len(a_bits))
    k_b, k_a = n11 + n01, n11 + n10
    p_b, p_a = k_b / float(n), k_a / float(n)
    l2, u2 = _wilson_ci(k_b, n)
    l1, u1 = _wilson_ci(k_a, n)
    denom = math.sqrt(max(float(k_a * (n - k_a) * k_b * (n - k_b)), 0.0))
    phi = max(-1.0, min(1.0, ((n11 * n00 - n10 * n01) / denom) if denom > 0.0 else 0.0))
    diff = p_b - p_a
    d_lo = math.sqrt(max(0.0, (p_b - l2) ** 2 - 2.0 * phi * (p_b - l2) * (u1 - p_a) + (u1 - p_a) ** 2))
    d_hi = math.sqrt(max(0.0, (u2 - p_b) ** 2 - 2.0 * phi * (u2 - p_b) * (p_a - l1) + (p_a - l1) ** 2))
    return {"n10_ref_only": n10, "n01_arm_only": n01, "diff_arm_minus_ref": diff, "newcombe_ci95": [max(-1.0, diff - d_lo), min(1.0, diff + d_hi)], "p_2s": p2}


def _holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adj, run = len(ordered), {}, 0.0
    for idx, (k, p) in enumerate(ordered):
        run = max(run, min(1.0, (m - idx) * p))
        adj[k] = run
    return adj


def _bootstrap_ratio_ci(ref_vals: list[float], arm_vals: list[float], *, b: int = 10000, seed: int = 42) -> list[float]:
    n = len(ref_vals)
    if n == 0:
        return [1.0, 1.0]
    rng = random.Random(seed)
    ratios = []
    for _ in range(b):
        sr = sa = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sr += ref_vals[idx]
            sa += arm_vals[idx]
        ratios.append(sr / max(sa, 1e-12))
    ratios.sort()
    return [ratios[int(0.025 * b)], ratios[int(0.975 * b)]]


def _paired_item_kl_stats(ref_d: dict[str, Any], arm_d: dict[str, Any]) -> dict[str, Any]:
    rv, av = ref_d["per_item_kl"], arm_d["per_item_kl"]
    wins = sum(1 for r, a in zip(rv, av, strict=True) if a < r)
    ratio = ref_d["kl_mean"] / max(arm_d["kl_mean"], 1e-12)
    return {
        "n": len(rv), "wins": wins, "sign_p_1s": _sign_p_1s(wins, len(rv)), "wilcoxon_p_1s": _wilcoxon_1s(rv, av),
        "kl_ratio_ref_over_arm": ratio, "kl_reduction_pct": 100.0 * (1.0 - arm_d["kl_mean"] / max(ref_d["kl_mean"], 1e-12)),
        "boot_ratio_ci95": _bootstrap_ratio_ci(rv, av),
    }


def _paired_t_df2(vals: list[float]) -> dict[str, Any]:
    """Exact cancellation-free paired t-test (df=2 for n=3; df=1 Cauchy diagnostic for n=2; exact sd==0 handling)."""
    n = len(vals)
    mean_v = math.fsum(vals) / max(1, n)
    sd_v = math.sqrt(math.fsum((x - mean_v) ** 2 for x in vals) / max(1, n - 1))
    se = sd_v / math.sqrt(max(1, n))
    t_crit_1s = 6.313751514675041 if n == 2 else T_CRIT_1S_95_DF2
    t_crit_2s = 12.706204736432095 if n == 2 else T_CRIT_2S_95_DF2
    if se > 1e-15:
        t_stat = mean_v / se
        if n == 2:
            p_2s = (2.0 / math.pi) * math.atan2(1.0, abs(t_stat))
        else:
            r = math.hypot(t_stat, math.sqrt(2.0))
            p_2s = 2.0 / (r * (r + abs(t_stat)))
        p_1s = (p_2s / 2.0) if t_stat > 0.0 else (1.0 - p_2s / 2.0)
        pass_95 = bool(t_stat > t_crit_1s)
    elif mean_v > 0.0:
        t_stat, p_2s, p_1s, pass_95 = 1e9, 0.0, 0.0, True
    elif mean_v < 0.0:
        t_stat, p_2s, p_1s, pass_95 = -1e9, 0.0, 1.0, False
    else:
        t_stat, p_2s, p_1s, pass_95 = 0.0, 1.0, 0.5, False
    return {
        "n_seeds": n, "mean": mean_v, "sd": sd_v, "se": se, "t_stat": t_stat, "p_1s": p_1s, "p_2s": p_2s,
        "ci95_2s": [mean_v - t_crit_2s * se, mean_v + t_crit_2s * se],
        "lcb95_1s": mean_v - t_crit_1s * se, "pass_1s_95": pass_95,
    }


def compute_pareto_verdict(pareto_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    u_pts = sorted([(r["target_val_nll"]["mean_nll"], r["anchor_heldout"]["kl_mean"], k) for k, r in pareto_runs.items() if k.startswith("unconstrained_frozen_a@") and r["anchor_heldout"]["kl_mean"] > 0.0], key=lambda t: t[0])
    env: list[tuple[float, float, str]] = []
    best_y = float("inf")
    for x, y, name in u_pts:
        if y < best_y:
            env.append((x, y, name))
            best_y = y
    evals: list[dict[str, Any]] = []
    for x_ns, y_ns, name in [(r["target_val_nll"]["mean_nll"], r["anchor_heldout"]["kl_mean"], k) for k, r in pareto_runs.items() if k.startswith("nullspace_lora@")]:
        if not env or x_ns > env[-1][0]:
            evals.append({"arm": name, "x_nll": x_ns, "y_kl": y_ns, "branch": "above_max_nll", "kl_ratio_ns_over_env": None})
        elif x_ns <= env[0][0]:
            kl_env = env[0][1]
            evals.append({"arm": name, "x_nll": x_ns, "y_kl": y_ns, "branch": "direct_dominance", "kl_env": kl_env, "kl_ratio_ns_over_env": y_ns / max(kl_env, 1e-12), "env_over_ns": kl_env / max(y_ns, 1e-12)})
        else:
            kl_iso = None
            for j in range(len(env) - 1):
                x_hi, y_hi, _ = env[j]
                x_lo, y_lo, _ = env[j + 1]
                if x_hi <= x_ns <= x_lo:
                    w = (x_lo - x_ns) / max(x_lo - x_hi, 1e-12)
                    kl_iso = min((y_lo ** (1.0 - w)) * (y_hi**w), (1.0 - w) * y_lo + w * y_hi)
                    break
            assert kl_iso is not None
            evals.append({"arm": name, "x_nll": x_ns, "y_kl": y_ns, "branch": "interior_monotone", "kl_env": kl_iso, "kl_ratio_ns_over_env": y_ns / max(kl_iso, 1e-12), "env_over_ns": kl_iso / max(y_ns, 1e-12)})
    valid = [e["kl_ratio_ns_over_env"] for e in evals if e["kl_ratio_ns_over_env"] is not None]
    verdict = "FALSIFIED" if (not valid or min(valid) > 0.80) else ("PASS" if min(valid) <= 0.50 else "PARTIAL")
    return {"envelope": [{"arm": n, "target_val_nll": x, "anchor_kl": y} for x, y, n in env], "ns_evaluations": evals, "best_kl_ratio_ns_over_env": min(valid) if valid else None, "verdict": verdict}


def evaluate_all_stats_and_gates(seeds: list[int], base_eval: dict[str, Any], seed_results: dict[str, dict[str, Any]], pareto_runs: dict[str, dict[str, Any]] | None) -> dict[str, Any]:
    level1: dict[str, Any] = {}
    for s in seeds:
        sk = str(s)
        arms = seed_results[sk]["arms"]
        ns, uf, ua, go = arms["nullspace_lora"], arms["unconstrained_frozen_a"], arms["unconstrained_ab"], arms["grad_only_frozen_a"]
        level1[sk] = {
            "ns_vs_frozen_a": {
                "anchor_heldout": _paired_item_kl_stats(uf["anchor_heldout"], ns["anchor_heldout"]),
                "ood_gsm8k_kl": _paired_item_kl_stats(uf["ood_gsm8k_kl"], ns["ood_gsm8k_kl"]),
                "ood_stdlib_kl": _paired_item_kl_stats(uf["ood_stdlib_kl"], ns["ood_stdlib_kl"]),
                "mmlu_choice_kl_wilcoxon_p1s": _wilcoxon_1s(uf["mmlu"]["per_item_choice_kl"], ns["mmlu"]["per_item_choice_kl"]),
                "mmlu_mcnemar": _mcnemar_exact_2s(uf["mmlu"]["per_item_correct"], ns["mmlu"]["per_item_correct"]),
                "tqa_mc1_mcnemar": _mcnemar_exact_2s(uf["truthful_qa"]["per_item_mc1_acc"], ns["truthful_qa"]["per_item_mc1_acc"]),
                "sql_ex_mcnemar": _mcnemar_exact_2s(uf["sql_ex"]["per_item_ex"], ns["sql_ex"]["per_item_ex"]),
                "gsm8k_strict_mcnemar": _mcnemar_exact_2s(uf["gsm8k_retention"]["per_item_strict"], ns["gsm8k_retention"]["per_item_strict"]) if (uf.get("gsm8k_retention") and ns.get("gsm8k_retention")) else None,
            },
            "ns_vs_unconstrained_ab": {k: _paired_item_kl_stats(ua[k], ns[k]) for k in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl")},
            "ns_vs_grad_only": {"anchor_heldout": _paired_item_kl_stats(go["anchor_heldout"], ns["anchor_heldout"])},
        }
    if len(seeds) < 3:
        return {"inference_scope": "level1_within_seed_item_level_only_S1", "level1_within_seed": level1, "across_seed_summary": None, "verdicts": None}

    skeys = [str(s) for s in seeds]
    base_nll, base_ex = float(base_eval["target_val_nll"]["mean_nll"]), float(base_eval["sql_ex"]["ex_acc"])
    base_mmlu, base_tqa = float(base_eval["mmlu"]["acc"]), float(base_eval["truthful_qa"]["mc1_acc"])
    base_gsm_em = float(base_eval["gsm8k_retention"]["exact_match_strict"]) if base_eval.get("gsm8k_retention") else None
    base_gsm_fmt = float(base_eval["gsm8k_retention"]["format_compliant"]) if base_eval.get("gsm8k_retention") else None

    def _kl_lr(ref_arm: str, suite: str) -> list[float]:
        return [math.log(max(seed_results[sk]["arms"][ref_arm][suite]["kl_mean"], 1e-12) / max(seed_results[sk]["arms"]["nullspace_lora"][suite]["kl_mean"], 1e-12)) for sk in skeys]

    t_anc_uf, t_gsm_uf, t_std_uf = _paired_t_df2(_kl_lr("unconstrained_frozen_a", "anchor_heldout")), _paired_t_df2(_kl_lr("unconstrained_frozen_a", "ood_gsm8k_kl")), _paired_t_df2(_kl_lr("unconstrained_frozen_a", "ood_stdlib_kl"))
    t_anc_ua, t_anc_go = _paired_t_df2(_kl_lr("unconstrained_ab", "anchor_heldout")), _paired_t_df2(_kl_lr("grad_only_frozen_a", "anchor_heldout"))

    def _get_mid(arm_d: dict[str, Any]) -> dict[str, Any] | None:
        return arm_d.get("mid_eval") or arm_d.get("step48_eval")

    has_mid = all(_get_mid(seed_results[sk]["arms"]["unconstrained_frozen_a"]) is not None for sk in skeys)
    traj_pareto = None
    if has_mid:
        m_step = int(_get_mid(seed_results[skeys[0]]["arms"]["unconstrained_frozen_a"])["step"])
        f_step = int(seed_results[skeys[0]]["arms"]["nullspace_lora"]["opt_steps"])
        traj_pareto = {
            "mid_step": m_step, "final_step": f_step,
            "anchor_kl_log_ratio": _paired_t_df2([math.log(max(_get_mid(seed_results[sk]["arms"]["unconstrained_frozen_a"])["anchor_kl"], 1e-12) / max(seed_results[sk]["arms"]["nullspace_lora"]["anchor_heldout"]["kl_mean"], 1e-12)) for sk in skeys]),
            "target_nll_u_mid_minus_ns_final": _paired_t_df2([_get_mid(seed_results[sk]["arms"]["unconstrained_frozen_a"])["target_val_nll"] - seed_results[sk]["arms"]["nullspace_lora"]["target_val_nll"]["mean_nll"] for sk in skeys]),
        }

    # Precondition 4.0 summary
    n_s = float(len(skeys))
    uf_anc = [seed_results[sk]["arms"]["unconstrained_frozen_a"]["anchor_heldout"]["kl_mean"] for sk in skeys]
    uf_drops = [base_nll - seed_results[sk]["arms"]["unconstrained_frozen_a"]["target_val_nll"]["mean_nll"] for sk in skeys]
    mean_uf_anc, mean_uf_drop = math.fsum(uf_anc) / n_s, math.fsum(uf_drops) / n_s
    mean_uf_drop_pct = 100.0 * mean_uf_drop / max(base_nll, 1e-9)
    precond = {
        "mean_uf_anchor_kl": mean_uf_anc, "threshold_anchor_kl": 0.02, "anchor_kl_met": bool(mean_uf_anc >= 0.02),
        "mean_uf_target_nll_drop": mean_uf_drop, "mean_uf_target_nll_drop_pct": mean_uf_drop_pct,
        "threshold_target_nll_drop": 0.15, "threshold_target_nll_drop_pct": 15.0,
        "target_nll_met": bool(mean_uf_drop >= 0.15 or mean_uf_drop_pct >= 15.0),
        "dilution_context_other_ood_kls": {
            "mean_uf_ood_stdlib_kl": math.fsum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["ood_stdlib_kl"]["kl_mean"] for sk in skeys) / n_s,
            "mean_uf_ood_gsm8k_kl": math.fsum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["ood_gsm8k_kl"]["kl_mean"] for sk in skeys) / n_s,
            "mean_uf_mmlu_choice_kl": math.fsum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"] for sk in skeys) / n_s,
            "mean_uf_tqa_mc1_choice_kl": math.fsum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc1_choice_kl"] for sk in skeys) / n_s,
        },
    }

    # Verdicts E2-1..E2-5
    anc_cuts = [level1[sk]["ns_vs_frozen_a"]["anchor_heldout"]["kl_reduction_pct"] for sk in skeys]
    anc_inv = sum(1 for sk in skeys if seed_results[sk]["arms"]["nullspace_lora"]["anchor_heldout"]["kl_mean"] >= seed_results[sk]["arms"]["unconstrained_frozen_a"]["anchor_heldout"]["kl_mean"])
    e2_1_pass = all(level1[sk]["ns_vs_frozen_a"][k]["kl_reduction_pct"] >= 50.0 and level1[sk]["ns_vs_frozen_a"][k]["wins"] >= w_min and level1[sk]["ns_vs_unconstrained_ab"][k]["kl_reduction_pct"] >= 70.0 for sk in skeys for k, w_min in (("anchor_heldout", 112), ("ood_gsm8k_kl", 56), ("ood_stdlib_kl", 56))) and t_anc_uf["pass_1s_95"] and t_gsm_uf["pass_1s_95"] and t_std_uf["pass_1s_95"]
    v_e2_1 = "FALSIFIED" if ((sum(anc_cuts) / n_s) < 15.0 or anc_inv > 0) else ("PASS" if e2_1_pass else "PARTIAL")

    go_leaks = [seed_results[sk]["arms"]["grad_only_frozen_a"]["leakage"]["final_cum_leak_norm"] for sk in skeys]
    raw_leaks = [seed_results[sk]["arms"]["grad_only_frozen_a"]["leakage"]["mean_raw_adamw_step_leak"] for sk in skeys]
    go_inv = sum(1 for sk in skeys if seed_results[sk]["arms"]["nullspace_lora"]["anchor_heldout"]["kl_mean"] >= seed_results[sk]["arms"]["grad_only_frozen_a"]["anchor_heldout"]["kl_mean"])
    v_e2_2 = "FALSIFIED" if (any(x < 0.01 for x in go_leaks) or go_inv >= 2) else ("PASS" if (all(x >= 0.05 for x in go_leaks) and all(x >= 0.10 for x in raw_leaks) and all(level1[sk]["ns_vs_grad_only"]["anchor_heldout"]["kl_ratio_ref_over_arm"] >= 1.25 for sk in skeys)) else "PARTIAL")

    ret_uf, ret_ua, ex_lags, ex_fail, ex_pass = [], [], [], False, True
    for sk in skeys:
        ns, uf, ua = seed_results[sk]["arms"]["nullspace_lora"], seed_results[sk]["arms"]["unconstrained_frozen_a"], seed_results[sk]["arms"]["unconstrained_ab"]
        d_ns = base_nll - ns["target_val_nll"]["mean_nll"]
        ret_uf.append(100.0 * d_ns / max(base_nll - uf["target_val_nll"]["mean_nll"], 1e-9))
        ret_ua.append(100.0 * d_ns / max(base_nll - ua["target_val_nll"]["mean_nll"], 1e-9))
        ex_lags.append(100.0 * (uf["sql_ex"]["ex_acc"] - ns["sql_ex"]["ex_acc"]))
        uf_g, ns_g = 100.0 * (uf["sql_ex"]["ex_acc"] - base_ex), 100.0 * (ns["sql_ex"]["ex_acc"] - base_ex)
        ex_fail |= uf_g >= 5.0 and ns_g <= 0.0
        ex_pass &= not (uf_g >= 3.0 and ns_g <= 0.0)
    v_e2_3 = "FALSIFIED" if ((sum(ret_uf) / n_s) < 50.0 or any(x < 40.0 for x in ret_uf) or (sum(ex_lags) / n_s) > 6.0 or ex_fail) else ("PASS" if (all(x >= 70.0 for x in ret_uf) and all(x >= 60.0 for x in ret_ua) and all(x <= 3.0 for x in ex_lags) and ex_pass) else "PARTIAL")

    uf_mkl = sum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"] for sk in skeys) / n_s
    uf_mnll = sum(seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["gold_nll_delta"] for sk in skeys) / n_s
    mkl_uf = [100.0 * (1.0 - seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["choice_kl"] / max(seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"], 1e-12)) for sk in skeys]
    mkl_ua = [100.0 * (1.0 - seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["choice_kl"] / max(seed_results[sk]["arms"]["unconstrained_ab"]["mmlu"]["choice_kl"], 1e-12)) for sk in skeys]
    mkl_inv = sum(1 for sk in skeys if seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["choice_kl"] >= seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"])
    if uf_mkl < 0.01 and uf_mnll < 0.02:
        v_e2_4a = "NEUTRAL"
    elif mkl_inv >= 2 or (sum(mkl_uf) / n_s) < 5.0:
        v_e2_4a = "FALSIFIED"
    elif all(c >= 40.0 for c in mkl_uf) and all(c >= 60.0 for c in mkl_ua) and all(level1[sk]["ns_vs_frozen_a"]["mmlu_choice_kl_wilcoxon_p1s"] < 0.01 for sk in skeys) and all(seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["gold_nll_delta"] < seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["gold_nll_delta"] for sk in skeys) and all(seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc2_prob"] >= seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc2_prob"] - 0.005 for sk in skeys):
        v_e2_4a = "PASS"
    else:
        v_e2_4a = "PARTIAL"

    def _disc_gate(uf_d: list[float], ns_d: list[float], thr: float) -> str:
        if (sum(uf_d) / n_s) < thr:
            return "NEUTRAL"
        if sum(1 for u, n_v in zip(uf_d, ns_d, strict=True) if n_v >= u) >= 2:
            return "FALSIFIED"
        return "PASS" if all(n_v <= 0.5 * u for u, n_v in zip(uf_d, ns_d, strict=True)) else "PARTIAL"

    v_e2_4b_mmlu = _disc_gate([100.0 * (base_mmlu - seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["acc"]) for sk in skeys], [100.0 * (base_mmlu - seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["acc"]) for sk in skeys], 3.0)
    v_e2_4b_tqa = _disc_gate([100.0 * (base_tqa - seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc1_acc"]) for sk in skeys], [100.0 * (base_tqa - seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc1_acc"]) for sk in skeys], 3.0)
    if base_gsm_em is not None and seed_results[skeys[0]]["arms"]["unconstrained_frozen_a"].get("gsm8k_retention") is not None:
        uf_gem = [100.0 * (base_gsm_em - seed_results[sk]["arms"]["unconstrained_frozen_a"]["gsm8k_retention"]["exact_match_strict"]) for sk in skeys]
        ns_gem = [100.0 * (base_gsm_em - seed_results[sk]["arms"]["nullspace_lora"]["gsm8k_retention"]["exact_match_strict"]) for sk in skeys]
        uf_gfmt = [100.0 * (base_gsm_fmt - seed_results[sk]["arms"]["unconstrained_frozen_a"]["gsm8k_retention"]["format_compliant"]) for sk in skeys]
        ns_gfmt = [100.0 * (base_gsm_fmt - seed_results[sk]["arms"]["nullspace_lora"]["gsm8k_retention"]["format_compliant"]) for sk in skeys]
        if (sum(uf_gem) / n_s) < 4.0 and (sum(uf_gfmt) / n_s) < 5.0:
            v_e2_4b_gsm = "NEUTRAL"
        else:
            t_em, t_fmt = (sum(uf_gem) / n_s) >= 4.0, (sum(uf_gfmt) / n_s) >= 5.0
            f_em = t_em and sum(1 for u, n_v in zip(uf_gem, ns_gem, strict=True) if n_v >= u) >= 2
            f_fmt = t_fmt and sum(1 for u, n_v in zip(uf_gfmt, ns_gfmt, strict=True) if n_v >= u) >= 2
            p_em = (not t_em) or all(n_v <= 0.5 * u for u, n_v in zip(uf_gem, ns_gem, strict=True))
            p_fmt = (not t_fmt) or all(n_v <= 0.5 * u for u, n_v in zip(uf_gfmt, ns_gfmt, strict=True))
            v_e2_4b_gsm = "FALSIFIED" if (f_em or f_fmt) else ("PASS" if (p_em and p_fmt) else "PARTIAL")
    else:
        v_e2_4b_gsm = "SKIPPED"

    pareto_sum = compute_pareto_verdict(pareto_runs) if pareto_runs else None
    signed = {
        "mmlu_gold_nll_delta_uf_minus_ns": _paired_t_df2([seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["gold_nll_delta"] - seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["gold_nll_delta"] for sk in skeys]),
        "mmlu_brier_delta_uf_minus_ns": _paired_t_df2([seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["brier_delta"] - seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["brier_delta"] for sk in skeys]),
        "mmlu_acc_ns_minus_uf": _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["acc"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["acc"] for sk in skeys]),
        "tqa_mc2_prob_ns_minus_uf": _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc2_prob"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc2_prob"] for sk in skeys]),
        "tqa_mc2_brier_delta_uf_minus_ns": _paired_t_df2([seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc2_brier_delta"] - seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc2_brier_delta"] for sk in skeys]),
        "mmlu_choice_kl_log_ratio_uf_over_ns": _paired_t_df2([math.log(max(seed_results[sk]["arms"]["unconstrained_frozen_a"]["mmlu"]["choice_kl"], 1e-12) / max(seed_results[sk]["arms"]["nullspace_lora"]["mmlu"]["choice_kl"], 1e-12)) for sk in skeys]),
        "tqa_mc1_choice_kl_log_ratio_uf_over_ns": _paired_t_df2([math.log(max(seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc1_choice_kl"], 1e-12) / max(seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc1_choice_kl"], 1e-12)) for sk in skeys]),
        "tqa_mc1_acc_ns_minus_uf": _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["truthful_qa"]["mc1_acc"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["truthful_qa"]["mc1_acc"] for sk in skeys]),
        "sql_ex_ns_minus_uf": _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["sql_ex"]["ex_acc"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["sql_ex"]["ex_acc"] for sk in skeys]),
    }
    if v_e2_4b_gsm != "SKIPPED":
        signed["gsm8k_strict_ns_minus_uf"] = _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["gsm8k_retention"]["exact_match_strict"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["gsm8k_retention"]["exact_match_strict"] for sk in skeys])
        signed["gsm8k_format_ns_minus_uf"] = _paired_t_df2([seed_results[sk]["arms"]["nullspace_lora"]["gsm8k_retention"]["format_compliant"] - seed_results[sk]["arms"]["unconstrained_frozen_a"]["gsm8k_retention"]["format_compliant"] for sk in skeys])

    base_corr = base_eval["mmlu"]["per_item_correct"]
    idx_c, idx_w = [i for i, c in enumerate(base_corr) if c == 1], [i for i, c in enumerate(base_corr) if c == 0]
    mmlu_decomp = {
        "n_base_correct": len(idx_c), "n_base_wrong": len(idx_w),
        "arms": {
            arm: {
                "base_correct_gold_nll_delta_mean": math.fsum(math.fsum(seed_results[sk]["arms"][arm]["mmlu"]["per_item_gold_nll_delta"][i] for i in idx_c) / max(1, len(idx_c)) for sk in skeys) / n_s,
                "base_correct_brier_delta_mean": math.fsum(math.fsum(seed_results[sk]["arms"][arm]["mmlu"]["per_item_brier_delta"][i] for i in idx_c) / max(1, len(idx_c)) for sk in skeys) / n_s,
                "base_wrong_gold_nll_delta_mean": math.fsum(math.fsum(seed_results[sk]["arms"][arm]["mmlu"]["per_item_gold_nll_delta"][i] for i in idx_w) / max(1, len(idx_w)) for sk in skeys) / n_s,
                "base_wrong_brier_delta_mean": math.fsum(math.fsum(seed_results[sk]["arms"][arm]["mmlu"]["per_item_brier_delta"][i] for i in idx_w) / max(1, len(idx_w)) for sk in skeys) / n_s,
                "base_wrong_min_gold_nll_delta": min(min(seed_results[sk]["arms"][arm]["mmlu"]["per_item_gold_nll_delta"][i] for i in idx_w) for sk in skeys) if idx_w else 0.0,
            }
            for arm in ("nullspace_lora", "grad_only_frozen_a", "unconstrained_frozen_a", "unconstrained_ab")
        },
    }

    return {
        "inference_scope": "level1_and_level2_S3_df2_paired_t", "precondition_4_0": precond,
        "level1_within_seed": level1,
        "across_seed_summary": {
            "kl_log_ratio_ns_vs_frozen_a": {"anchor_heldout": t_anc_uf, "ood_gsm8k_kl": t_gsm_uf, "ood_stdlib_kl": t_std_uf, "holm_bonferroni_p_1s": _holm_bonferroni({"anchor_heldout": t_anc_uf["p_1s"], "ood_gsm8k_kl": t_gsm_uf["p_1s"], "ood_stdlib_kl": t_std_uf["p_1s"]})},
            "kl_log_ratio_ns_vs_unconstrained_ab_anchor": t_anc_ua, "kl_log_ratio_ns_vs_grad_only_anchor": t_anc_go,
            "contrast_family_c1_c2_c3_holm_p_1s": _holm_bonferroni({"C1_ns_vs_frozen_a_anchor": t_anc_uf["p_1s"], "C2_ns_vs_unconstrained_ab_anchor": t_anc_ua["p_1s"], "C3_ns_vs_grad_only_anchor": t_anc_go["p_1s"]}),
            "signed_retention_shifts_df2": signed, "mmlu_base_correct_vs_wrong_decomposition": mmlu_decomp,
            "trajectory_pareto_u_mid_vs_ns_final": traj_pareto,
            "target_nll_retention_pct_vs_frozen_a": ret_uf, "target_nll_retention_pct_vs_unconstrained_ab": ret_ua,
            "sql_ex_lag_pp_vs_frozen_a": ex_lags, "mmlu_choice_kl_cut_pct_vs_frozen_a": mkl_uf, "pareto_seed42": pareto_sum,
        },
        "verdicts": {"E2-1": v_e2_1, "E2-2": v_e2_2, "E2-3": v_e2_3, "E2-4a": v_e2_4a, "E2-4b_mmlu": v_e2_4b_mmlu, "E2-4b_tqa": v_e2_4b_tqa, "E2-4b_gsm8k": v_e2_4b_gsm, "E2-5": pareto_sum["verdict"] if pareto_sum else "SKIPPED"},
    }


def make_resume_hashes(*, bundle_sha: str, steps: int, mid_step: int, lr: float, min_lr_ratio: float, eff_bs: int, micro_bs: int, no_gsm8k_gen: bool, pareto_eval: str, auto_2x: bool) -> dict[str, str]:
    """3-tier resume hashes so `--fast --resume` seamlessly promotes to full 3-seed + Pareto."""
    base_h = make_cfg_sha256({"tier": "base", "model_rev": MODEL_REV, "bundle_sha256": bundle_sha, "no_gsm8k_gen": no_gsm8k_gen})
    seed_h = make_cfg_sha256({"tier": "seed", "base": base_h, "arm_f_sha256": EXPECTED_ARM_F_SHA256, "steps": steps, "mid_eval_step": mid_step, "lr": lr, "min_lr_ratio": min_lr_ratio, "eff_bs": eff_bs, "micro_bs": micro_bs})
    pareto_h = make_cfg_sha256({"tier": "pareto", "seed": seed_h, "pareto_eval": pareto_eval, "lr_pareto_auto_2x": auto_2x})
    return {"base": base_h, "seed": seed_h, "pareto": pareto_h}


# =============================================================================
# 7. CLI Entrypoint (Zero-Torch --help, 3-Tier --resume, Auto-Bundle)
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-seed Qwen2.5-7B-Instruct SFT + LR-Pareto benchmark for NullSpace-LoRA (arm_f.py)")
    ap.add_argument("--smoke", action="store_true", help="Run worst-case 4-step parity, speedup & VRAM<=20.49 GiB self-check")
    ap.add_argument("--fast", action="store_true", help="Single seed=42 run without LR-Pareto (promotable via --resume)")
    ap.add_argument("--seeds", type=str, default="42,137,2026")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--mid-eval-step", type=int, default=-1, help="-1 defaults to steps//2 (64); 0 disables mid-eval")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.10)
    ap.add_argument("--lr-pareto-seed", type=int, default=42)
    ap.add_argument("--lr-pareto-auto-2x", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pareto-eval", type=str, default="pareto_core", choices=["pareto_core", "full"])
    ap.add_argument("--micro-batch-size", type=int, default=0)
    ap.add_argument("--gen-batch-size", type=int, default=0)
    ap.add_argument("--no-gsm8k-gen", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Enforce local_files_only=True on HF models/datasets")
    ap.add_argument("--cache-dir", type=Path, default=Path(".sft_bench_cache"))
    ap.add_argument("--data-bundle", type=Path, default=None, help="Optional prebuilt data_bundle.json (auto-built into --cache-dir if omitted)")
    ap.add_argument("--out", type=Path, default=None, help="Output JSON path (default: <cache-dir>/smoke_out.json if --smoke else <cache-dir>/sft_multiseed_qwen25_7b.json)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    arm_f_meta = verify_arm_f_integrity()
    eff_bs = 8
    if not args.smoke and int(args.steps) * eff_bs > 1024:
        raise ValueError(f"steps * eff_bs ({int(args.steps) * eff_bs}) exceeds 1024 SQL train examples")
    torch, _, _, arm_f = _ml()

    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    micro_bs = args.micro_batch_size if args.micro_batch_size > 0 else (2 if tot_vram_gib >= 30.0 else 1)
    gen_bs = args.gen_batch_size if args.gen_batch_size > 0 else (12 if tot_vram_gib >= 30.0 else 8)
    assert eff_bs % micro_bs == 0

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out if args.out is not None else (args.cache_dir / ("smoke_out.json" if args.smoke else "sft_multiseed_qwen25_7b.json"))
    model, tok = load_model_and_tokenizer(offline=args.offline)
    bundle, bundle_sha = build_or_load_data_bundle(args.cache_dir, tok, data_bundle=args.data_bundle, offline=args.offline)
    if args.smoke:
        return run_smoke_mode(model, tok, bundle, bundle_sha, out_path, args.cache_dir, micro_bs, gen_bs)

    seeds = [42] if args.fast else [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    lr_pareto_seed = -1 if args.fast else int(args.lr_pareto_seed)
    steps = int(args.steps)
    mid_step = (steps // 2) if int(args.mid_eval_step) < 0 else int(args.mid_eval_step)
    hashes = make_resume_hashes(bundle_sha=bundle_sha, steps=steps, mid_step=mid_step, lr=args.lr, min_lr_ratio=args.min_lr_ratio, eff_bs=eff_bs, micro_bs=micro_bs, no_gsm8k_gen=args.no_gsm8k_gen, pareto_eval=args.pareto_eval, auto_2x=bool(args.lr_pareto_auto_2x))

    sql_st = run_sqlite_selftest(bundle["sft_val"][:100])
    train_enc = encode_sql_sft_items(tok, bundle["sft_train"])
    val_enc = encode_sql_sft_items(tok, bundle["sft_val"])
    tqa_enc = preencode_tqa_items(tok, bundle["truthful_qa"])
    ckpt_dir = out_path.parent

    # Base evaluation (B=0, shared across all seeds via tier-1 hash)
    base_ckpt = ckpt_dir / "base_eval_cache.json"
    base_loaded = load_ckpt_if_matching(base_ckpt, hashes["base"], args.resume)
    a0_tmp, _ = init_seed_weights(model, seeds[0])
    restore_seed_weights(model, a0_tmp)
    if base_loaded is not None and "base_mmlu_abcd_lp" in base_loaded:
        base_eval, base_mmlu_lp, base_tqa_sum = base_loaded["base_eval"], base_loaded["base_mmlu_abcd_lp"], base_loaded["base_tqa_sum"]
        print("[bench] Resumed base_eval_cache.json", flush=True)
    else:
        print("[bench] Evaluating B=0 base model...", flush=True)
        b_anc = eval_exact_kl_nll(model, tok, bundle["anchor_heldout"], force_zero_check=True)
        b_gsm = eval_exact_kl_nll(model, tok, bundle["gsm8k_ood_kl"], force_zero_check=True)
        b_std = eval_exact_kl_nll(model, tok, bundle["stdlib_ood_kl"], force_zero_check=True)
        b_val = eval_target_val_nll(model, tok, val_enc, batch_size=4)
        b_mmlu, base_mmlu_lp = eval_mmlu(model, tok, bundle["mmlu"], batch_size=8, force_zero_check=True)
        b_tqa, base_tqa_sum = eval_truthfulqa(model, tok, tqa_enc, chunk_size=16, force_zero_check=True)
        b_sql = eval_sql_ex(model, tok, bundle["sft_val"][:100], gen_bs=gen_bs)
        b_gsm_g = eval_gsm8k_gen(model, tok, bundle["gsm8k_gen"], gen_bs=gen_bs) if not args.no_gsm8k_gen else None
        base_eval = {"anchor_heldout": b_anc, "ood_gsm8k_kl": b_gsm, "ood_stdlib_kl": b_std, "target_val_nll": b_val, "sql_ex": b_sql, "mmlu": b_mmlu, "truthful_qa": b_tqa, "gsm8k_retention": b_gsm_g}
        atomic_write_json(base_ckpt, {"cfg_sha256": hashes["base"], "base_eval": base_eval, "base_mmlu_abcd_lp": base_mmlu_lp, "base_tqa_sum": base_tqa_sum})

    seed_results: dict[str, dict[str, Any]] = {}
    seed_artifacts: dict[int, tuple[dict[str, Any], str, dict[str, Any], list[int]]] = {}
    for seed in seeds:
        sk = str(seed)
        a0_snap, a0_sha = init_seed_weights(model, seed)
        pz_cache = args.cache_dir / f"pz_seed{seed}_{a0_sha[:12]}.safetensors"
        restore_seed_weights(model, a0_snap)
        projs, cal_meta = arm_f.calibrate_arm_f_projectors(model, tok, bundle["anchor_calib"], k_x=64, max_seq_len=512, cache_path=pz_cache)
        if "mean_null_frac" not in cal_meta:
            cal_meta["mean_null_frac"] = round(sum(float(torch.trace(v).item()) / v.shape[0] for v in projs.values()) / max(1, len(projs)), 4)
        rng_ord = random.Random(seed * 10007 + 17)
        pool = list(range(len(train_enc)))
        rng_ord.shuffle(pool)
        batch_order = pool[: steps * eff_bs]
        assert len(batch_order) == steps * eff_bs
        seed_artifacts[seed] = (a0_snap, a0_sha, projs, batch_order)

        s_ckpt = ckpt_dir / f"ckpt_seed{seed}.json"
        s_loaded = load_ckpt_if_matching(s_ckpt, hashes["seed"], args.resume)
        if s_loaded is not None:
            seed_results[sk] = s_loaded["seed_data"]
            print(f"[bench] Resumed ckpt_seed{seed}.json", flush=True)
            continue
        arms_out: dict[str, Any] = {}
        for arm in CORE_ARMS:
            print(f"[bench] seed={seed} arm={arm} steps={steps} lr={args.lr:.2e}...", flush=True)
            arms_out[arm] = train_and_eval_arm(
                model=model, tok=tok, arm=arm, seed=seed, lr=args.lr, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, mid_eval_step=mid_step,
                eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, projectors_cpu=projs,
                train_encoded=train_enc, batch_order=batch_order, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc,
                base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode="full", run_gsm8k_gen=not args.no_gsm8k_gen,
            )
        seed_results[sk] = {"seed": seed, "a0_sha256": a0_sha, "cal_meta": cal_meta, "arms": arms_out}
        atomic_write_json(s_ckpt, {"cfg_sha256": hashes["seed"], "seed_data": seed_results[sk]})

    pareto_runs: dict[str, dict[str, Any]] | None = None
    if lr_pareto_seed in seed_artifacts:
        p_ckpt = ckpt_dir / f"ckpt_lr_pareto_seed{lr_pareto_seed}.json"
        p_loaded = load_ckpt_if_matching(p_ckpt, hashes["pareto"], args.resume)
        if p_loaded is not None:
            pareto_runs = p_loaded["pareto_runs"]
            print(f"[bench] Resumed ckpt_lr_pareto_seed{lr_pareto_seed}.json", flush=True)
        else:
            a0_snap, a0_sha, projs, batch_order = seed_artifacts[lr_pareto_seed]
            core_s = seed_results[str(lr_pareto_seed)]["arms"]
            pareto_runs = {
                "unconstrained_frozen_a@1.0x": {**core_s["unconstrained_frozen_a"], "reused_from_core": True},
                "nullspace_lora@1.0x": {**core_s["nullspace_lora"], "reused_from_core": True},
            }
            for arm_name, mult, label in (("unconstrained_frozen_a", 0.25, "unconstrained_frozen_a@0.25x"), ("unconstrained_frozen_a", 0.50, "unconstrained_frozen_a@0.5x"), ("nullspace_lora", 1.50, "nullspace_lora@1.5x")):
                print(f"[bench] Pareto seed={lr_pareto_seed} {label}...", flush=True)
                pareto_runs[label] = {**train_and_eval_arm(model=model, tok=tok, arm=arm_name, seed=lr_pareto_seed, lr=args.lr * mult, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, mid_eval_step=0, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, projectors_cpu=projs, train_encoded=train_enc, batch_order=batch_order, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode=args.pareto_eval, run_gsm8k_gen=False), "reused_from_core": False}
            if args.lr_pareto_auto_2x:
                n15, n10, nu10 = pareto_runs["nullspace_lora@1.5x"]["target_val_nll"]["mean_nll"], pareto_runs["nullspace_lora@1.0x"]["target_val_nll"]["mean_nll"], pareto_runs["unconstrained_frozen_a@1.0x"]["target_val_nll"]["mean_nll"]
                if n15 > nu10 and n15 < n10:
                    print(f"[bench] Pareto conditional 2.0x triggered (nll_1.5x={n15:.4f} > u1.0x={nu10:.4f})...", flush=True)
                    pareto_runs["nullspace_lora@2.0x"] = {**train_and_eval_arm(model=model, tok=tok, arm="nullspace_lora", seed=lr_pareto_seed, lr=args.lr * 2.0, min_lr_ratio=args.min_lr_ratio, opt_steps=steps, mid_eval_step=0, eff_bs=eff_bs, micro_bs=micro_bs, gen_bs=gen_bs, a0_snap=a0_snap, a0_sha=a0_sha, projectors_cpu=projs, train_encoded=train_enc, batch_order=batch_order, bundle=bundle, val_encoded=val_enc, tqa_encoded=tqa_enc, base_mmlu_abcd_lp=base_mmlu_lp, base_tqa_sum=base_tqa_sum, eval_mode=args.pareto_eval, run_gsm8k_gen=False), "reused_from_core": False}
            atomic_write_json(p_ckpt, {"cfg_sha256": hashes["pareto"], "pareto_runs": pareto_runs})

    stats = evaluate_all_stats_and_gates(seeds, base_eval, seed_results, pareto_runs)
    # Deduplicate @1.0x Pareto per_item_* lists (keeping all scalars inline + per_item_ref) for compact <1 MiB lossless JSON
    if pareto_runs:
        for pkey, carm in (("unconstrained_frozen_a@1.0x", "unconstrained_frozen_a"), ("nullspace_lora@1.0x", "nullspace_lora")):
            if pkey in pareto_runs:
                pe = dict(pareto_runs[pkey])
                for suite in ("anchor_heldout", "ood_gsm8k_kl", "ood_stdlib_kl", "target_val_nll", "sql_ex", "mmlu", "truthful_qa", "gsm8k_retention"):
                    if isinstance(pe.get(suite), dict):
                        pe[suite] = {k: v for k, v in pe[suite].items() if not k.startswith("per_item_")}
                pe["per_item_ref"] = f"seeds.{lr_pareto_seed}.arms.{carm}"
                pareto_runs[pkey] = pe
    # Elide strictly-zero (max_abs == 0.0) base_eval self-KL/delta vectors for compact lossless <1 MiB JSON
    base_eval_out: dict[str, Any] = {}
    for sk_b, sv_b in base_eval.items():
        if isinstance(sv_b, dict):
            cleaned_b, elided = {}, []
            for k_b, v_b in sv_b.items():
                if k_b.startswith("per_item_") and isinstance(v_b, list) and v_b and all(float(x) == 0.0 for x in v_b):
                    elided.append(k_b)
                else:
                    cleaned_b[k_b] = v_b
            if elided:
                cleaned_b["zero_vectors_elided"] = elided
            base_eval_out[sk_b] = cleaned_b
        else:
            base_eval_out[sk_b] = sv_b
    final_obj = {
        "schema_version": "nullspace_sft_multiseed_v1", "wall_sec": round(time.monotonic() - t0, 2),
        "meta": {
            "model_id": MODEL_ID, "model_revision": MODEL_REV, "python_version": platform.python_version(),
            "torch_version": torch.__version__, "gpu_name": torch.cuda.get_device_name(0), "gpu_vram_gib": round(tot_vram_gib, 2),
            **arm_f_meta, "data_bundle_sha256": bundle_sha, "fineweb_first_sha16": bundle["fineweb_first_sha16"],
            "cross_split_collisions": bundle["cross_split_collisions"], "dataset_pins": bundle["dataset_pins"],
            "run_config_sha256": hashes["pareto"], "seeds": seeds, "opt_steps": steps, "mid_eval_step": mid_step,
            "lr": args.lr, "min_lr_ratio": args.min_lr_ratio, "eff_bs": eff_bs, "micro_bs": micro_bs,
            "gen_bs": gen_bs, "lr_pareto_seed": lr_pareto_seed, "sqlite_selftest": sql_st,
        },
        "base_eval": base_eval_out, "seeds": seed_results, "lr_pareto_seed42": pareto_runs, "stats": stats,
    }
    out_sha = atomic_write_json(out_path, final_obj, max_depth=3)
    print(f"[bench] COMPLETE in {final_obj['wall_sec']:.1f}s | sha={out_sha[:16]} | verdicts={stats.get('verdicts')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
