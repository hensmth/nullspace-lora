"""Reproducible read-only M4 cross-distribution KL drift probe (HF-MATH500[:64] & 64 Python stdlib docs)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import inspect
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

if str(_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nullspace_lora.backend_mlx import is_apple_silicon  # noqa: E402
from nullspace_lora.config import ArenaCoreConfig, sha256_file  # noqa: E402
from nullspace_lora.train import eval_heldout_anchor_kl  # noqa: E402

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


def collect_nonmath_stdlib_prose_with_modules(limit: int = 64) -> tuple[list[str], list[str]]:
    """Collect the first `limit` qualifying Python stdlib module docstrings (>= 120 chars, <= 1200 chars)."""
    texts: list[str] = []
    modules: list[str] = []
    for name in STDLIB_MODULE_CANDIDATES:
        if len(texts) >= limit:
            break
        try:
            mod = importlib.import_module(name)
            doc = (inspect.getdoc(mod) or "").strip()
            if len(doc) >= 120:
                texts.append(doc[:1200])
                modules.append(name)
        except Exception:
            continue
    if len(texts) != limit:
        raise RuntimeError(f"Expected {limit} stdlib docstrings, collected {len(texts)}")
    return texts, modules


def collect_nonmath_stdlib_prose(limit: int = 64) -> list[str]:
    """Return just the `limit` Python stdlib module docstrings."""
    texts, _ = collect_nonmath_stdlib_prose_with_modules(limit=limit)
    return texts


def summarize_paired_kl(res_full: dict[str, Any], res_noaf: dict[str, Any]) -> dict[str, Any]:
    pf = [float(x) for x in res_full["per_anchor_kl"]]
    pn = [float(x) for x in res_noaf["per_anchor_kl"]]
    assert len(pf) == len(pn) and len(pf) > 0
    n = len(pf)
    wins = sum(1 for a, b in zip(pf, pn, strict=True) if a < b)
    diffs = [b - a for a, b in zip(pf, pn, strict=True)]
    mean_d = math.fsum(diffs) / n
    sd_d = math.sqrt(math.fsum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1))
    sd_eps = 1e-15 * max(1.0, abs(mean_d))
    t_stat: float | None = round(mean_d / (sd_d / math.sqrt(n)), 4) if sd_d > sd_eps else (None if abs(mean_d) > 1e-15 else 0.0)
    ratios = [b / max(a, 1e-12) for a, b in zip(pf, pn, strict=True)]
    p_sign = sum(math.comb(n, k) for k in range(wins, n + 1)) / (2**n)
    f_kl = float(res_full["anchor_kl_vs_gen0"])
    n_kl = float(res_noaf["anchor_kl_vs_gen0"])
    f_nll = float(res_full["anchor_nll_delta"])
    n_nll = float(res_noaf["anchor_nll_delta"])
    return {
        "n": n,
        "full": {k: v for k, v in res_full.items() if k != "per_anchor_kl"},
        "no_arm_f": {k: v for k, v in res_noaf.items() if k != "per_anchor_kl"},
        "kl_ratio_noaf_over_full": round(n_kl / max(f_kl, 1e-12), 4),
        "kl_reduction_pct": round(100.0 * (1.0 - f_kl / max(n_kl, 1e-12)), 2),
        "nll_delta_ratio": round(n_nll / max(f_nll, 1e-12), 4) if f_nll > 0.0 else None,
        "paired_wins_full_lt_noaf": wins,
        "within_run_sign_p_1s": p_sign,
        "paired_t": t_stat,
        "min_ratio": round(min(ratios), 4),
        "median_ratio": round(float(statistics.median(ratios)), 4),
        "max_ratio": round(max(ratios), 4),
        "full_per_item_kl": pf,
        "no_arm_f_per_item_kl": pn,
    }


def _eval_kl(cfg: ArenaCoreConfig, adapter_dir: Path, texts: list[str]) -> dict[str, Any]:
    """Evaluate all 64 probe texts via unified auto-dispatched `eval_heldout_anchor_kl` (`arm_f_k_x=0`)."""
    return eval_heldout_anchor_kl(
        base_model_path=cfg.base_model,
        adapter_dir=adapter_dir,
        anchor_texts=texts,
        cfg=dataclasses.replace(cfg, arm_f_k_x=0),
    )


def _hash_texts(texts: list[str]) -> list[str]:
    return [hashlib.sha256(t.encode("utf-8")).hexdigest()[:16] for t in texts]


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Run read-only M4 cross-distribution KL drift probe")
    ap.add_argument("--config", type=Path, default=repo_root / "nullspace_lora" / ("config_mac_m5max.yaml" if is_apple_silicon() else "config_v1.yaml"))
    ap.add_argument("--holdout-manifest", type=Path, default=repo_root / ".arena_cache" / "arena_core" / "holdout_manifest_v1.json")
    ap.add_argument("--full-adapter", type=Path, required=True, help="Path to M4 full adapter dir (e.g. mlx_full_seed42/milestone_005_adapter)")
    ap.add_argument("--no-arm-f-adapter", type=Path, required=True, help="Path to M4 no_arm_f adapter dir (e.g. mlx_no_arm_f_seed42/milestone_005_adapter)")
    ap.add_argument("--out", type=Path, default=Path("cross_dist_probe_out.json"))
    args = ap.parse_args(argv)

    cfg = ArenaCoreConfig.from_yaml(args.config)
    manifest = json.loads(args.holdout_manifest.read_text(encoding="utf-8"))
    math500_64 = [str(r["problem"]).strip() for r in manifest["hf_math500"][:64]]
    nonmath_64, stdlib_modules = collect_nonmath_stdlib_prose_with_modules(64)

    result: dict[str, Any] = {
        "meta": {
            "git_sha": "95e5d2627f17933694f0e47caad2b9067065804d",
            "backend": "mlx" if is_apple_silicon() else "cuda",
            "seed": int(cfg.seed),
            "base_model": cfg.base_model,
            "full_m4_adapter_sha256": sha256_file(args.full_adapter / "adapter_model.safetensors"),
            "no_arm_f_m4_adapter_sha256": sha256_file(args.no_arm_f_adapter / "adapter_model.safetensors"),
            "max_tokens": 512,
            "reproduce_script": "scripts/run_cross_dist_probe.py",
            "python_version": platform.python_version(),
            "probe_sets": {
                "hf_math500_64": {
                    "source": "HuggingFaceH4/MATH-500 (via holdout_manifest_v1.json)",
                    "selection_rule": "First 64 problem statements [:64], disjoint from Numina calibration anchors",
                    "license": "MIT",
                    "text_sha256_prefix16": _hash_texts(math500_64),
                },
                "nonmath_stdlib_prose_64": {
                    "source": f"Python {platform.python_version()} standard library module docstrings",
                    "selection_rule": f"First 64 qualifying modules from the fixed {len(STDLIB_MODULE_CANDIDATES)}-name STDLIB_MODULE_CANDIDATES list with docstring >= 120 chars, truncated to <= 1200 chars",
                    "license": "PSF-2.0",
                    "modules_used": stdlib_modules,
                    "text_sha256_prefix16": _hash_texts(nonmath_64),
                },
            },
        }
    }
    for label, texts in (("hf_math500_64", math500_64), ("nonmath_stdlib_prose_64", nonmath_64)):
        res_f = _eval_kl(cfg, args.full_adapter, texts)
        res_n = _eval_kl(cfg, args.no_arm_f_adapter, texts)
        result[label] = summarize_paired_kl(res_f, res_n)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if "per_item" not in kk} if isinstance(v, dict) else v) for k, v in result.items()}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
