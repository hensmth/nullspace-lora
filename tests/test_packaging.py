"""Packaging, standalone NullSpace-LoRA, 95e5d26 byte-bijection, zero-PII, tarball-safety, SVG-geometry, and audited-results CI guards."""

from __future__ import annotations

import ast
import builtins
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import statistics
import struct
import subprocess
import symtable
import sys
import tarfile
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _extract_markdown_section(text: str, heading_prefix: str) -> str:
    m = re.search(rf"^{re.escape(heading_prefix)}.*$", text, re.M)
    assert m is not None, f"Missing heading {heading_prefix!r}"
    rest = text[m.end() :]
    nxt = re.search(r"^##\s+", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def _github_heading_slugs(md_text: str) -> set[str]:
    """Reproduce github-slugger heading anchors + explicit HTML <a id|name> anchors (stripping fenced code)."""
    no_code = re.sub(r"```.*?```", "", md_text, flags=re.S)
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    for m in re.finditer(r"^#{1,6}\s+(.+?)\s*$", no_code, re.M):
        raw = re.sub(r"<[^>]+>", "", m.group(1))
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
        raw = raw.replace("`", "").replace("*", "").strip().lower()
        slug = re.sub(r"[^\w\s-]", "", raw)
        slug = slug.replace(" ", "-")
        n = counts.get(slug, 0)
        counts[slug] = n + 1
        slugs.add(slug if n == 0 else f"{slug}-{n}")
    for anchor in re.findall(r'<a\b[^>]*\b(?:id|name)=["\']([^"\']+)["\']', no_code, re.I):
        slugs.add(anchor)
    return slugs


def test_zero_torch_lazy_import_and_public_api() -> None:
    """Verify `import nullspace_lora` and NumPy/config exports never eagerly import torch."""
    probe = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import nullspace_lora\n"
        "from nullspace_lora import ArenaCoreConfig, GenState, compute_col_norm_projector_np\n"
        "assert callable(compute_col_norm_projector_np)\n"
        "assert ArenaCoreConfig is not None and GenState is not None\n"
        "for sym in ('calibrate_projectors', 'load_projectors', 'freeze_lora_a', 'project_lora_b_grads', 'project_lora_b_step'):\n"
        "    assert sym in nullspace_lora.__all__ and sym in dir(nullspace_lora)\n"
    )
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)


def test_arm_f_minimal_imports_numpy_parity_and_mlx_smoke(tmp_path: Path) -> None:
    """Verify arm_f.py import minimalism, NumPy projector parity, and MLX/NumPy smoke demo (zero torch required)."""
    arm_f_path = REPO_ROOT / "nullspace_lora" / "arm_f.py"
    tree = ast.parse(arm_f_path.read_text(encoding="utf-8"), filename=str(arm_f_path))
    allowed_roots = {"__future__", "collections", "hashlib", "math", "pathlib", "typing", "torch", "safetensors"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in allowed_roots, f"Unexpected import in arm_f.py: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] in allowed_roots, f"Unexpected import in arm_f.py: {node.module}"

    from nullspace_lora import compute_col_norm_projector_np

    rng = np.random.default_rng(7)
    z = rng.normal(size=(64, 32)).astype(np.float64)
    p_z = compute_col_norm_projector_np(z.T @ z)
    assert p_z.shape == (32, 32) and p_z.dtype == np.float32
    assert float(np.max(np.abs(p_z @ p_z - p_z))) < 1e-5
    assert float(np.trace(p_z)) >= 20.0 - 1e-3

    r_mlx = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "mlx_quickstart.py"), "--smoke"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    mlx_out = json.loads(r_mlx.stdout, parse_constant=_reject_nonfinite)
    assert mlx_out["ok"] is True and mlx_out["anchor_drift_suppression_pct"] > 99.0


def test_arm_f_pytorch_dropin_and_smoke(tmp_path: Path) -> None:
    """Verify isolated single-file arm_f.py drop-in and standalone PyTorch smoke demo."""
    arm_f_path = REPO_ROOT / "nullspace_lora" / "arm_f.py"
    torch = pytest.importorskip("torch")
    _ = torch
    dropin = tmp_path / "dropin"
    dropin.mkdir()
    shutil.copy2(arm_f_path, dropin / "arm_f.py")
    probe = (
        "import sys\n"
        "from pathlib import Path\n"
        "for bad in ('vllm', 'transformers', 'peft', 'sympy', 'mlx', 'arena', 'src'):\n"
        "    sys.modules[bad] = None\n"
        "import torch, torch.nn as nn, arm_f\n"
        "from safetensors.torch import save_file\n"
        "class Tiny(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.lora_A = nn.Linear(16, 16, bias=False)\n"
        "        self.lora_B = nn.Linear(16, 16, bias=False)\n"
        "        nn.init.zeros_(self.lora_B.weight)\n"
        "    def forward(self, x):\n"
        "        return self.lora_B(self.lora_A(x))\n"
        "torch.manual_seed(0)\n"
        "m = Tiny()\n"
        "assert arm_f.freeze_lora_a(m) == {'frozen_lora_a': 1, 'trainable_lora_b': 1}\n"
        "sha = arm_f.compute_lora_a_sha256(m)\n"
        "p, meta = arm_f.compute_col_norm_nullspace_projector(torch.eye(16))\n"
        "assert p.shape == (16, 16) and meta['null_dims'] >= 10\n"
        "cp = Path(sys.argv[1]) / 'pz.safetensors'\n"
        "save_file({'': p.contiguous()}, str(cp), metadata={'a0_sha256': sha})\n"
        "loaded = arm_f.load_arm_f_projectors(cp, expected_a0_sha256=sha)\n"
        "(m(torch.randn(4, 16)) - 1.0).pow(2).mean().backward()\n"
        "gr = arm_f.project_lora_b_grads(m, loaded)\n"
        "assert 0.0 < gr < 1.0\n"
        "with torch.no_grad(): m.lora_B.weight.add_(0.01)\n"
        "assert 0.0 <= arm_f.project_lora_b_step(m, loaded) <= 1.0001\n"
    )
    env = dict(os.environ, PYTHONPATH=str(dropin))
    subprocess.run([sys.executable, "-c", probe, str(dropin)], env=env, check=True)

    r_pt = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "pytorch_quickstart.py"), "--smoke"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    pt_out = json.loads(r_pt.stdout, parse_constant=_reject_nonfinite)
    assert pt_out["ok"] is True and pt_out["max_nullspace_leak_l2"] < 1e-5 and pt_out["kl_ratio"] > 4.0


def test_results_strict_rfc8259_json_and_audit_consistency(tmp_path: Path) -> None:
    """Verify strict RFC-8259 JSON across results/, CWD-independent verify_results.py, and Tier-1 forgery rejection."""
    results_dir = REPO_ROOT / "results"
    assert results_dir.is_dir()
    checked_files = 0
    for fp in sorted(results_dir.rglob("*")):
        if not fp.is_file():
            continue
        if fp.suffix == ".json":
            json.loads(fp.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
            checked_files += 1
        elif fp.suffix == ".jsonl":
            for ln in fp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    json.loads(ln, parse_constant=_reject_nonfinite)
            checked_files += 1
    assert checked_files >= 25

    # Run from tmp_path without --results-dir to prove CWD independence
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "verify_results.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(r.stdout, parse_constant=_reject_nonfinite)
    assert out["ok"] is True and out["runs_verified"] == 5 and out["total_provenance_verified"] == 2277
    assert out["cross_dist_probes_verified"] == 2 and out["sft_multiseed_verified"] is True
    assert out["exp_a_baselines_verified"] is True and out["exp_b_continual_verified"] is True
    assert out["code_sha256_checked"] == 13 and out["bijection_95e5d26_verified"] == 11
    assert out["runs"]["mlx_full_seed42"]["new_holdout_wins_checked"] == 14
    assert out["runs"]["cuda_no_arm_f_seed137"]["provenance_checked"] == 485
    assert not list(results_dir.glob("*/audit_report.json")), "verify_results.py must remain strictly read-only"

    # Tier-1 red-team forgery rejection guards (fast targeted in-process checks + 1 full verify_all)
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_results as vr

    def _w_utf8(p: Path, text: str) -> None:
        p.write_bytes(text.encode("utf-8"))

    def _expect_reject(mutator: Any, label: str, *, mode: str = "full", slug: str = "") -> None:
        forged = tmp_path / f"forged_{label}"
        if mode == "v2":
            forged.mkdir(parents=True, exist_ok=True)
            for fn in ("v2_step0_shootout_qwen25_7b.json",):
                shutil.copy2(results_dir / fn, forged / fn)
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_v2_artifacts(forged, require_v2=False)
            return
        if mode == "probe":
            forged.mkdir(parents=True, exist_ok=True)
            for fn in ("cross_dist_probe_v134.json", "cross_dist_probe_cuda_seed137.json"):
                shutil.copy2(results_dir / fn, forged / fn)
            for s in ("mlx_full_seed42", "mlx_no_arm_f_seed42", "cuda_full_seed137", "cuda_no_arm_f_seed137"):
                (forged / s).mkdir(parents=True, exist_ok=True)
                shutil.copy2(results_dir / s / "gen_state.json", forged / s / "gen_state.json")
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_cross_dist_probes(forged)
            return
        if mode == "sft":
            forged.mkdir(parents=True, exist_ok=True)
            shutil.copy2(results_dir / "sft_multiseed_qwen25_7b.json", forged / "sft_multiseed_qwen25_7b.json")
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_sft_multiseed(forged)
            return
        if mode == "exp_a":
            forged.mkdir(parents=True, exist_ok=True)
            for fn in ("sft_baselines_qwen25_7b.json", "sft_multiseed_qwen25_7b.json"):
                shutil.copy2(results_dir / fn, forged / fn)
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_exp_a_baselines(forged)
            return
        if mode == "exp_b":
            forged.mkdir(parents=True, exist_ok=True)
            shutil.copy2(results_dir / "continual_4task_qwen25_7b.json", forged / "continual_4task_qwen25_7b.json")
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_exp_b_continual(forged)
            return
        if mode == "slug":
            shutil.copytree(results_dir / slug, forged / slug)
            mutator(forged)
            with pytest.raises((AssertionError, ValueError, KeyError)):
                vr._verify_run_slug(
                    slug,
                    results_dir=forged,
                    repo_root=REPO_ROOT,
                    holdout_idx=vr.HoldoutIndex(set(), set(), 0, 0),
                    cache_shas={},
                    adapter_roots=[],
                    require_all_adapters=False,
                )
            return
        shutil.copytree(results_dir, forged)
        mutator(forged)
        with pytest.raises((AssertionError, ValueError, KeyError)):
            vr.verify_all(forged, repo_root=REPO_ROOT)

    def _forge_win_sha(d: Path) -> None:
        p = d / "mlx_full_seed42" / "new_holdout_wins.jsonl"
        rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
        rows[0]["git_sha"] = "0" * 40
        _w_utf8(p, "\n".join(json.dumps(r) for r in rows) + "\n")

    def _forge_probe(d: Path) -> None:
        p = d / "cross_dist_probe_v134.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["hf_math500_64"]["kl_ratio_noaf_over_full"] = 999.0
        _w_utf8(p, json.dumps(obj, indent=2) + "\n")

    def _drop_gen0(d: Path) -> None:
        p = d / "mlx_full_seed42" / "ledger.jsonl"
        rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
        rows = [r for r in rows if r.get("event") != "gen0_baseline"]
        _w_utf8(p, "\n".join(json.dumps(r) for r in rows) + "\n")

    def _drift_lean_ver(d: Path) -> None:
        p = d / "mlx_full_seed42" / "ledger.jsonl"
        rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
        rows[-1]["lean_version"] = "leanprover/lean4:v4.0.0"
        _w_utf8(p, "\n".join(json.dumps(r) for r in rows) + "\n")

    def _blank_seed_sha(d: Path) -> None:
        p = d / "mlx_no_arm_f_seed42" / "gen_state.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["seed_sha256"] = ""
        _w_utf8(p, json.dumps(obj, indent=2) + "\n")

    def _dup_win_row(d: Path) -> None:
        p = d / "mlx_full_seed42" / "new_holdout_wins.jsonl"
        rows = [json.loads(ln) for ln in p.read_text("utf-8").splitlines() if ln.strip()]
        rows[-1] = dict(rows[0])
        _w_utf8(p, "\n".join(json.dumps(r) for r in rows) + "\n")

    def _gen0_discordant(d: Path) -> None:
        p = d / "mlx_no_arm_f_seed42" / "gen_state.json"
        obj = json.loads(p.read_text("utf-8"))
        outs = obj["baseline_eval"]["minif2f"]["outcomes"]
        k_true = next(k for k, v in outs.items() if v)
        k_false = next(k for k, v in outs.items() if not v)
        outs[k_true] = False
        outs[k_false] = True
        _w_utf8(p, json.dumps(obj, indent=2) + "\n")

    def _forge_cuda_probe(d: Path) -> None:
        p = d / "cross_dist_probe_cuda_seed137.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["nonmath_stdlib_prose_64"]["kl_ratio_noaf_over_full"] = 123.0
        _w_utf8(p, json.dumps(obj, indent=2) + "\n")

    def _forge_sft_verdict(d: Path) -> None:
        p = d / "sft_multiseed_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["stats"]["verdicts"]["E2-2"] = "PASS"
        _w_utf8(p, json.dumps(obj) + "\n")

    def _forge_exp_a(d: Path) -> None:
        p = d / "sft_baselines_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["stats"]["s3_df2"]["ns_vs_kl_penalty"]["kl_log_ratio"]["ood_gsm8k_kl"]["mean"] += 0.25
        _w_utf8(p, json.dumps(obj) + "\n")

    def _forge_exp_b(d: Path) -> None:
        p = d / "continual_4task_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["stats"]["eb2a_continuous_retention"]["auc_kl_ns"][0] = 0.0001
        _w_utf8(p, json.dumps(obj) + "\n")

    def _forge_v2_mmlu(d: Path) -> None:
        p = d / "v2_step0_shootout_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["arms"]["nullspace_lora_fast"]["mmlu_570"]["acc"] += 0.05
        _w_utf8(p, json.dumps(obj) + "\n")

    def _forge_v2_kl(d: Path) -> None:
        p = d / "v2_step0_shootout_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["arms"]["nullspace_lora_fast"]["kl_256"]["kl_256_mean"] += 0.01
        _w_utf8(p, json.dumps(obj) + "\n")

    def _forge_v2_host_path(d: Path) -> None:
        p = d / "v2_step0_shootout_qwen25_7b.json"
        obj = json.loads(p.read_text("utf-8"))
        obj["meta"]["leak_test"] = "/ro" + "ot/secret"
        _w_utf8(p, json.dumps(obj) + "\n")

    _expect_reject(_forge_win_sha, "win_sha", mode="full")
    _expect_reject(_forge_probe, "probe_ratio", mode="probe")
    _expect_reject(_forge_cuda_probe, "cuda_probe_ratio", mode="probe")
    _expect_reject(_forge_sft_verdict, "sft_verdict", mode="sft")
    _expect_reject(_forge_exp_a, "exp_a_ood", mode="exp_a")
    _expect_reject(_forge_exp_b, "exp_b_auc_kl", mode="exp_b")
    _expect_reject(_forge_v2_mmlu, "v2_mmlu", mode="v2")
    _expect_reject(_forge_v2_kl, "v2_kl", mode="v2")
    _expect_reject(_forge_v2_host_path, "v2_host_path", mode="v2")
    _expect_reject(_drop_gen0, "missing_gen0", mode="slug", slug="mlx_full_seed42")
    _expect_reject(_drift_lean_ver, "lean_version", mode="slug", slug="mlx_full_seed42")
    _expect_reject(_blank_seed_sha, "blank_seed_sha", mode="slug", slug="mlx_no_arm_f_seed42")
    _expect_reject(_dup_win_row, "dup_win", mode="slug", slug="mlx_full_seed42")
    _expect_reject(_gen0_discordant, "gen0_discordant", mode="slug", slug="mlx_no_arm_f_seed42")


def test_zero_pii_zero_private_leaks_and_zero_placeholders() -> None:
    """Enforce zero personal paths, LAN IPs, tokens, retired repo URLs, stale install cmds, or superseded SHAs."""
    structural_patterns = [
        r"[/]Use" + r"rs/",
        r"[/]ho" + r"me/",
        r"[A-Za-z]:[/\\]Use" + r"rs[/\\]",
        r"[/]mnt/[a-z][/]Use" + r"rs/",
        r"[/]ro" + r"ot/(?:arena_core_runs|nullspace_v2_bench|hf_cache|arena_core_venv)",
        r"ssh[:]//",
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b",
        r"gh[po]_[A-Za-z0-9_]{10,}",
        r"github[_]pat_[A-Za-z0-9_]{10,}",
        r"hf[_][A-Za-z0-9]{10,}",
        r"AI[z]a[0-9A-Za-z_-]{20,}",
        r"(?<![A-Za-z0-9])sk[-][A-Za-z0-9_-]{20,}",
        r"AK[I]A[0-9A-Z]{16}",
        r"ey[J][A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}",
        r"PRIVATE [K]EY",
        r"arena[-]kit",
        r"ops[/]macos[/]run_unattended",
        r"src[/]arena",
        r"Arena[-]Core/Arena",
        r"\.\.[/\\]Arena/",
        r"hensmth[/]arena(?:[-_]co" + r"re)?\b",
        r"uv sync --extra arm[-]f\b",
        r"uv sync --extra app" + r"le\b",
        r"bash arena_" + r"core/",
        r"assets/arm_f_" + r"hero\.svg",
        r"arena-core-v1\.3\.4-adap" + r"ters-",
        r"\b(?:48f9" + r"7d8|2a65" + r"819|b938" + r"442|0cf5" + r"0f2|e85d" + r"d8a)\b",
        r"\bT[B]D\b",
        r"gen[-]1\.\.gen-3\+",
    ]
    rx = re.compile("|".join(structural_patterns), re.IGNORECASE)
    rx_old_data_tar = re.compile(r"arena-core-data-v" + r"1\.3\.tar\.gz", re.IGNORECASE)
    extra_pat = os.environ.get("NULLSPACE_LORA_EXTRA_BANNED_REGEX", "").strip()
    rx_extra = re.compile(extra_pat, re.IGNORECASE) if extra_pat else None
    email_rx = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    allowed_noreply = "nullspace-lora-contributors@users.noreply.github.com"

    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".arena_cache", ".arena_core_runs", ".nullspace_lora_runs", ".sft_bench_cache", ".v2_bench_cache", "launch_assets"}
    text_exts = {".py", ".sh", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".jsonl", ".svg", ".tex", ".bib", ".bbl", ".sty", ""}
    scanned_text = 0
    scanned_safetensors = 0
    paper_dir = REPO_ROOT / "paper"
    walk_files: list[Path] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        root_p = Path(root)
        dirs[:] = sorted(
            d for d in dirs if d not in skip_dirs and not (root_p == paper_dir and d == "build")
        )
        for fn in sorted(files):
            walk_files.append(root_p / fn)
    for fp in sorted(walk_files):
        rel = fp.relative_to(REPO_ROOT).as_posix()
        if fp.suffix == ".safetensors":
            raw = fp.read_bytes()
            assert len(raw) >= 8, f"Truncated safetensors file: {rel}"
            hlen = struct.unpack("<Q", raw[:8])[0]
            header_txt = raw[8 : 8 + hlen].decode("utf-8")
            m = rx.search(header_txt) or (rx_extra.search(header_txt) if rx_extra else None)
            assert m is None, f"Forbidden pattern {m.group(0)!r} found in safetensors header {rel}"
            scanned_safetensors += 1
            continue
        if fp.suffix in {".gz", ".pyc", ".png"} or fp.suffix not in text_exts:
            continue
        content = fp.read_text(encoding="utf-8")
        m = rx.search(content)
        assert m is None, f"Forbidden structural pattern {m.group(0)!r} found in {rel}"
        if rel != "NOTICE":
            m_tar = rx_old_data_tar.search(content)
            assert m_tar is None, f"Stale data tarball name {m_tar.group(0)!r} found in {rel}"
        if rx_extra is not None:
            m2 = rx_extra.search(content)
            assert m2 is None, f"Forbidden extra pattern {m2.group(0)!r} found in {rel}"
        if not rel.startswith("LICENSES/"):
            for em in email_rx.finditer(content):
                addr = em.group(0)
                if addr != allowed_noreply:
                    assert rel == "NOTICE", f"Unexpected email {addr!r} in {rel}"
        scanned_text += 1

    assert scanned_text >= 39
    assert scanned_safetensors >= 3


def test_default_data_url_parity_sha256sums_and_tarball_safety(tmp_path: Path) -> None:
    """Verify DEFAULT_DATA_URL/SHA256 parity, SHA256SUMS format, script --help, setup_lean symbols, and tarball checks."""
    rep_txt = (REPO_ROOT / "scripts" / "reproduce.sh").read_text(encoding="utf-8")
    col_txt = (REPO_ROOT / "scripts" / "colab_quickstart.sh").read_text(encoding="utf-8")
    lean_txt = (REPO_ROOT / "scripts" / "setup_lean.sh").read_text(encoding="utf-8")
    url_r = re.search(r'^DEFAULT_DATA_URL="([^"]+)"', rep_txt, re.M)
    url_c = re.search(r'^DEFAULT_DATA_URL="([^"]+)"', col_txt, re.M)
    sha_r = re.search(r'^DEFAULT_DATA_SHA256="([0-9a-f]{64})"', rep_txt, re.M)
    sha_c = re.search(r'^DEFAULT_DATA_SHA256="([0-9a-f]{64})"', col_txt, re.M)
    expected_url = "https://github.com/hensmth/nullspace-lora/releases/download/v1.0.0/nullspace-lora-data-v1.0.tar.gz"
    expected_sha = "d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5"
    assert url_r and url_c and url_r.group(1) == url_c.group(1) == expected_url
    assert sha_r and sha_c and sha_r.group(1) == sha_c.group(1) == expected_sha
    for sym in ("NullSpaceMathlib", "nullspaceLoraReady", "nsl_smoke", "MATHLIB_OLEAN"):
        assert sym in lean_txt, f"Missing {sym!r} in scripts/setup_lean.sh"

    lines = [ln.strip() for ln in (REPO_ROOT / "nullspace_lora" / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 4
    for ln in lines:
        assert re.match(r"^[0-9a-f]{64}  \.arena_cache/arena_core/[A-Za-z0-9_.-]+$", ln), f"Bad SHA256SUMS line: {ln}"

    bash_bin = shutil.which("bash")
    if bash_bin and sys.platform != "win32":
        for sh in ("reproduce.sh", "setup_lean.sh", "colab_quickstart.sh"):
            subprocess.run([bash_bin, "-n", str(REPO_ROOT / "scripts" / sh)], check=True)

        # Verify --help exits 0 and invalid mode exits 2 without side effects
        h_res = subprocess.run([bash_bin, "scripts/reproduce.sh", "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
        assert h_res.returncode == 0 and "Usage:" in h_res.stdout
        h_col = subprocess.run([bash_bin, "scripts/colab_quickstart.sh", "--help"], cwd=REPO_ROOT, capture_output=True, text=True)
        assert h_col.returncode == 0 and "Usage:" in h_col.stdout
        bad_mode = subprocess.run([bash_bin, "scripts/reproduce.sh", "not_a_mode"], cwd=REPO_ROOT, capture_output=True, text=True)
        assert bad_mode.returncode == 2

        allowlist = (
            "arena_seed_v1.jsonl",
            "arena_seed_v1_manifest.json",
            "holdout_manifest_v1.json",
            "pure_nl_anchors_v1.jsonl",
        )

        def _make_tar(name: str, builder: Any) -> Path:
            p = tmp_path / name
            with tarfile.open(p, "w:gz") as tf:
                builder(tf)
            return p

        def _add_file(tf: tarfile.TarFile, arc: str, data: bytes = b"{}\n") -> None:
            ti = tarfile.TarInfo(arc)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

        def _add_dir(tf: tarfile.TarFile, arc: str) -> None:
            ti = tarfile.TarInfo(arc)
            ti.type = tarfile.DIRTYPE
            ti.mode = 0o755
            tf.addfile(ti)

        def _valid_prefixed(tf: tarfile.TarFile) -> None:
            _add_dir(tf, ".arena_cache/")
            _add_dir(tf, ".arena_cache/arena_core/")
            for fn in allowlist:
                _add_file(tf, f".arena_cache/arena_core/{fn}")

        def _valid_bare(tf: tarfile.TarFile) -> None:
            for fn in allowlist:
                _add_file(tf, fn)

        def _add_sym(tf: tarfile.TarFile) -> None:
            ti = tarfile.TarInfo(".arena_cache/arena_core/arena_seed_v1.jsonl")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)

        def _add_hardlink(tf: tarfile.TarFile) -> None:
            _add_file(tf, ".arena_cache/arena_core/arena_seed_v1.jsonl")
            ti = tarfile.TarInfo(".arena_cache/arena_core/pure_nl_anchors_v1.jsonl")
            ti.type = tarfile.LNKTYPE
            ti.linkname = ".arena_cache/arena_core/arena_seed_v1.jsonl"
            tf.addfile(ti)

        def _add_evil_dir(tf: tarfile.TarFile) -> None:
            _add_dir(tf, "evil_dir/")
            _valid_prefixed(tf)

        def _add_mixed(tf: tarfile.TarFile) -> None:
            _add_file(tf, f".arena_cache/arena_core/{allowlist[0]}")
            _add_file(tf, f".arena_cache/arena_core/{allowlist[1]}")
            _add_file(tf, allowlist[2])
            _add_file(tf, allowlist[3])

        def _add_dir_plus_bare(tf: tarfile.TarFile) -> None:
            _add_dir(tf, ".arena_cache/")
            _valid_bare(tf)

        def _add_dup(tf: tarfile.TarFile) -> None:
            _valid_prefixed(tf)
            _add_file(tf, f".arena_cache/arena_core/{allowlist[0]}")

        good_tars = [
            _make_tar("good_prefixed.tar.gz", _valid_prefixed),
            _make_tar("good_bare.tar.gz", _valid_bare),
        ]
        bad_tars = [
            _make_tar("escape.tar.gz", lambda tf: _add_file(tf, "../evil.txt")),
            _make_tar("abs.tar.gz", lambda tf: _add_file(tf, "/tmp/evil.txt")),
            _make_tar("sym.tar.gz", _add_sym),
            _make_tar("hardlink.tar.gz", _add_hardlink),
            _make_tar("extra.tar.gz", lambda tf: _add_file(tf, ".arena_cache/arena_core/unexpected.txt")),
            _make_tar("empty.tar.gz", lambda _tf: None),
            _make_tar("evil_dir.tar.gz", _add_evil_dir),
            _make_tar("mixed.tar.gz", _add_mixed),
            _make_tar("dir_plus_bare.tar.gz", _add_dir_plus_bare),
            _make_tar("dup.tar.gz", _add_dup),
        ]
        for script_name, txt in (("reproduce.sh", rep_txt), ("colab_quickstart.sh", col_txt)):
            m_fn = re.search(r"validate_tarball_safety\(\) \{.*?\n\}", txt, re.S)
            assert m_fn is not None, f"Missing validate_tarball_safety in {script_name}"
            for gt in good_tars:
                res = subprocess.run(
                    [bash_bin, "-c", f'set -euo pipefail\n{m_fn.group(0)}\nvalidate_tarball_safety "$1"', "_", str(gt)],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, f"{script_name} rejected valid tarball {gt.name}: {res.stderr}"
            for bt in bad_tars:
                res = subprocess.run(
                    [bash_bin, "-c", f'set -euo pipefail\n{m_fn.group(0)}\nvalidate_tarball_safety "$1"', "_", str(bt)],
                    capture_output=True,
                    text=True,
                )
                assert res.returncode != 0, f"{script_name} accepted adversarial tarball {bt.name}"

        for gt in good_tars:
            ext_dir = tmp_path / f"extract_{gt.stem}"
            ext_dir.mkdir()
            subprocess.run(["tar", "-xzf", str(gt), "--no-same-owner", "--no-same-permissions", "-C", str(ext_dir)], check=True)
            extracted = sorted(p.name for p in ext_dir.rglob("*") if p.is_file())
            assert extracted == sorted(allowlist)


def test_zero_monolith_imports_4k_loc_cap_and_95e5d26_bijection() -> None:
    """Enforce exact 10 nullspace_lora/*.py files, <4K LOC, <=18 knobs, 0 monolith imports, raw arm_f SHA, and 11/12 95e5d26 bijection."""
    from nullspace_lora.config import ArenaCoreConfig

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_results as vr

    for sub in ("nullspace_lora", "tests", "examples", "scripts", "benchmarks"):
        for fp in sorted((REPO_ROOT / sub).rglob("*.py")):
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_mod = alias.name.split(".")[0]
                        assert root_mod not in {"arena", "src"}, f"Monolith import in {fp}: {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_mod = node.module.split(".")[0]
                    assert root_mod not in {"arena", "src"}, f"Monolith import in {fp}: {node.module}"

    pys = sorted((REPO_ROOT / "nullspace_lora").glob("*.py"))
    assert len(pys) == 10
    total_loc = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in pys)
    assert total_loc == 3998 and total_loc < 4000
    assert len((REPO_ROOT / "nullspace_lora" / "arm_f.py").read_text(encoding="utf-8").splitlines()) == 186
    assert len((REPO_ROOT / "nullspace_lora" / "loop.py").read_text(encoding="utf-8").splitlines()) <= 500
    assert len(dataclasses.fields(ArenaCoreConfig)) <= 18

    code_checked, bij_checked = vr._verify_code_shas(REPO_ROOT)
    assert code_checked == 13 and bij_checked == 11
    assert hashlib.sha256((REPO_ROOT / "nullspace_lora" / "arm_f.py").read_bytes()).hexdigest() == vr.EXPECTED_ARM_F_V2_SHA256

    # Verify 5/5 config_sha256() algorithmic parity against committed results/
    for slug in vr.RUN_SLUGS:
        rdir = REPO_ROOT / "results" / slug
        cfg = ArenaCoreConfig.from_yaml(rdir / "frozen_config.yaml")
        st = json.loads((rdir / "gen_state.json").read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        assert cfg.config_sha256() == st["config_sha256"], f"config_sha256 drift on {slug}"


def test_standalone_pyproject_metadata_and_no_private_deps() -> None:
    """Verify standalone pyproject.toml metadata (nullspace-lora v2.0.0, PEP 639 licenses, lean core deps, extras) and BibTeX."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = data["project"]
    assert proj["name"] == "nullspace-lora" and proj["version"] == "2.0.0"
    assert proj["license"] == "MIT"
    assert proj["license-files"] == ["LICENSE", "NOTICE", "LICENSES/*.txt"]
    assert proj["urls"]["Repository"] == "https://github.com/hensmth/nullspace-lora"
    assert "Programming Language :: Python :: 3.13" in proj["classifiers"]
    core_deps = {re.split(r"[<>=!~;\s]", d)[0].lower() for d in proj["dependencies"]}
    assert core_deps == {"numpy", "pyyaml", "safetensors"}
    opt = proj["optional-dependencies"]
    assert {"torch", "peft", "mlx", "cuda", "bench", "dev"}.issubset(set(opt))
    assert "transformers>=4.56.0" in opt["peft"] and "transformers>=4.56.0" in opt["cuda"]
    assert "datasets>=3.0.0" in opt["bench"]
    for extra in ("mlx", "cuda", "dev"):
        assert "sympy" in {re.split(r"[<>=!~;\s\[]", d)[0].lower() for d in opt[extra]}
    assert proj["scripts"] == {"nullspace-lora": "nullspace_lora.loop:main"}
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["nullspace_lora"]

    all_dep_strs = list(proj["dependencies"]) + [d for xs in opt.values() for d in xs]
    all_dep_names = {re.split(r"[<>=!~;\s\[]", d)[0].lower() for d in all_dep_strs}
    non_bench_dep_strs = list(proj["dependencies"]) + [d for k, xs in opt.items() if k != "bench" for d in xs]
    non_bench_dep_names = {re.split(r"[<>=!~;\s\[]", d)[0].lower() for d in non_bench_dep_strs}
    banned_deps = {
        "httpx",
        "ijson",
        "pydantic",
        "rich",
        "typer",
        "duckdb",
        "usearch",
        "bitsandbytes",
        "trl",
        "mlx-tune",
        "mlx-embeddings",
        "mflux",
        "trackio",
        "google-genai",
    }
    assert not (all_dep_names & banned_deps), f"Monolith deps leaked into pyproject.toml: {all_dep_names & banned_deps}"
    assert "datasets" not in non_bench_dep_names, "datasets must be scoped strictly to optional [bench] extra"
    assert "accelerate" in {re.split(r"[<>=!~;\s\[]", d)[0].lower() for d in opt["cuda"]}
    readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "@software{nullspace_lora_2026" in readme_txt and "version = {2.0.0}" in readme_txt


def test_readme_section6_per_file_loc_table_matches_actual() -> None:
    """Guard against stale per-file LOC counts in README.md Section 6."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sec6 = _extract_markdown_section(readme, "## 6. Architecture")
    rows = re.findall(r"^\|\s*`(nullspace_lora/[a-zA-Z0-9_]+\.py)`\s*\|\s*(\d+)\s*\|", sec6, re.M)
    assert len(rows) == 10, f"Expected 10 module LOC rows in README Section 6, got {len(rows)}"
    actual = {f"nullspace_lora/{p.name}": len(p.read_text(encoding="utf-8").splitlines()) for p in sorted((REPO_ROOT / "nullspace_lora").glob("*.py"))}
    documented = {rel: int(loc) for rel, loc in rows}
    assert documented == actual, f"README Section 6 LOC mismatch: {documented} != {actual}"
    assert f"{sum(actual.values()):,} / 4,000" in readme


def test_markdown_relative_links_and_images_resolve_on_disk() -> None:
    """Verify every relative link, image, HTML href/src, and #anchor resolves cleanly in Markdown docs."""
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
    html_re = re.compile(r"<(?:img|a)\b[^>]*\b(?:src|href)=[\"']([^\"']+)[\"']", re.I)
    md_files = [REPO_ROOT / "README.md", REPO_ROOT / "PAPER.md", REPO_ROOT / "MODEL_CARD.md", REPO_ROOT / "results" / "README.md"]
    slugs_by_file = {md.resolve(): _github_heading_slugs(md.read_text(encoding="utf-8")) for md in md_files}
    total_links = 0
    total_anchors = 0
    for md in md_files:
        txt = md.read_text(encoding="utf-8")
        no_code = re.sub(r"```.*?```", "", txt, flags=re.S)
        targets = link_re.findall(no_code) + html_re.findall(no_code)
        for target in targets:
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            if "<" in target or ">" in target:
                continue
            if target.startswith("#"):
                anchor = target[1:]
                assert anchor in slugs_by_file[md.resolve()], f"Broken same-file anchor {target!r} in {md.name}"
                total_anchors += 1
                continue
            rel, _, frag = target.partition("#")
            resolved = (md.parent / rel).resolve()
            assert resolved.exists(), f"Broken relative link {target!r} in {md.relative_to(REPO_ROOT).as_posix()}"
            if frag and resolved.suffix == ".md":
                target_slugs = slugs_by_file.get(resolved) or _github_heading_slugs(resolved.read_text(encoding="utf-8"))
                assert frag in target_slugs, f"Broken cross-file anchor {target!r} in {md.name}"
                total_anchors += 1
            total_links += 1
    assert total_links >= 20
    assert total_anchors >= 2
    readme_md = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert len(readme_md.splitlines()) <= 335, f"README.md exceeds 335-line cap: {len(readme_md.splitlines())} lines"
    for svg_name in (
        "nullspace_lora_hero.svg",
        "nullspace_lora_sft_pareto.svg",
        "nullspace_lora_baselines.svg",
        "nullspace_lora_continual_4task.svg",
        "fig1_mechanism_arcsin.svg",
        "fig2_systems_frontier.svg",
        "fig3_sft_continual.svg",
        "fig4_online_rlvr_grpo.svg",
        "fig5_ablations_3a_3c.svg",
        "fig6_ablations_3d_3e.svg",
    ):
        assert f"](assets/{svg_name})" in readme_md, f"Missing SVG link assets/{svg_name} in README.md"
    assert all(p.suffix == ".svg" for p in (REPO_ROOT / "assets").iterdir() if p.is_file()), "assets/ must contain pure .svg files only"
    gi_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "launch_assets/" in gi_txt and ".sft_bench_cache/" in gi_txt


def test_readme_pytorch_quickstart_ast_and_zero_undefined_vars() -> None:
    """Ensure the Section 1 PyTorch quickstart parses cleanly with 0 undefined free variables and real public nullspace_lora symbols."""
    import nullspace_lora

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sec1 = _extract_markdown_section(readme, "## 1. Drop-In Quickstart")
    m = re.search(r"```python\n(.*?)\n```", sec1, re.S)
    assert m is not None, "Missing python quickstart block in README Section 1"
    code = m.group(1)
    tree = ast.parse(code, filename="README.md")

    imported_nsl: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "nullspace_lora":
            for alias in node.names:
                imported_nsl.append(alias.name)
                assert alias.name in nullspace_lora.__all__, f"README imports nonexistent symbol: {alias.name}"
    assert len(imported_nsl) >= 4

    tbl = symtable.symtable(code, "README.md", "exec")
    builtin_names = set(dir(builtins))
    undefined = [
        sym.get_name()
        for sym in tbl.get_symbols()
        if sym.is_referenced() and not sym.is_assigned() and not sym.is_imported() and sym.get_name() not in builtin_names
    ]
    assert undefined == [], f"Undefined variables in README Section 1 quickstart: {undefined}"


def test_readme_shootout_and_cross_dist_tables_match_results_json() -> None:
    """Guard against factual numeric drift across ALL 5 shootout models, M3/M4 max_kl, and unified 3.80x/4.03x/5.51x medians."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    mcard = (REPO_ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    shoot = json.loads((REPO_ROOT / "results" / "shootout_4model_v134.json").read_text("utf-8"), parse_constant=_reject_nonfinite)
    probe = json.loads((REPO_ROOT / "results" / "cross_dist_probe_v134.json").read_text("utf-8"), parse_constant=_reject_nonfinite)
    led_full = [json.loads(ln, parse_constant=_reject_nonfinite) for ln in (REPO_ROOT / "results" / "mlx_full_seed42" / "ledger.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    led_noaf = [json.loads(ln, parse_constant=_reject_nonfinite) for ln in (REPO_ROOT / "results" / "mlx_no_arm_f_seed42" / "ledger.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    rd_full = {int(r["round_index"]): r for r in led_full if r.get("event") == "round_complete"}
    rd_noaf = {int(r["round_index"]): r for r in led_noaf if r.get("event") == "round_complete"}

    sec5 = _extract_markdown_section(readme, "## 5. Supporting Diagnostics")
    for _name, entry in shoot["models"].items():
        for suite in ("minif2f", "pooled_ood", "hf_math500"):
            assert f"{100.0 * float(entry[suite]['rate']):.2f}%" in sec5
    assert "55.47%" not in sec5

    sec2 = _extract_markdown_section(readme, "## 2. Causal `NullSpace-LoRA` Results")
    m3_max = max(float(m["max_kl"]) for m in rd_noaf[3]["micro_iters"])
    m4_max = max(float(m["max_kl"]) for m in rd_noaf[4]["micro_iters"])
    m3_line = next(ln for ln in sec2.splitlines() if ln.startswith("| `M3` |"))
    m4_line = next(ln for ln in sec2.splitlines() if ln.startswith("| **`M4`** |"))
    assert f"max_kl={m3_max:.2f}" in m3_line, f"M3 row missing max_kl={m3_max:.2f}: {m3_line}"
    assert f"max_kl={m4_max:.2f}" in m4_line, f"M4 row missing max_kl={m4_max:.2f}: {m4_line}"

    pf4 = [float(x) for x in rd_full[4]["anchor_retention"]["per_anchor_kl"]]
    pn4 = [float(x) for x in rd_noaf[4]["anchor_retention"]["per_anchor_kl"]]
    numina_med = float(statistics.median(b / a for a, b in zip(pf4, pn4, strict=True)))
    assert f"{numina_med:.2f}×" in sec2 and f"{numina_med:.2f}×" in mcard
    assert "4.05×" not in readme and "4.05×" not in mcard

    probe_cu = json.loads((REPO_ROOT / "results" / "cross_dist_probe_cuda_seed137.json").read_text("utf-8"), parse_constant=_reject_nonfinite)
    for pr in (probe, probe_cu):
        for key in ("hf_math500_64", "nonmath_stdlib_prose_64"):
            b = pr[key]
            assert f"{b['kl_ratio_noaf_over_full']:.2f}×" in sec2
            assert f"-{b['kl_reduction_pct']:.1f}%" in sec2
            assert f"{b['median_ratio']:.2f}×" in sec2
    for exp_sft in ("4.87×", "3.68×", "4.83×", "3.15×", "2.97×", "78.3%", "62.7%", "71.6%"):
        assert exp_sft in sec2 and exp_sft in mcard, f"Missing {exp_sft!r} in README sec2 or MODEL_CARD"
    assert "71.8%" not in sec2 and "71.8%" not in mcard


def test_readme_showcase_proofs_match_new_holdout_wins_verbatim() -> None:
    """Verify every Lean 4 showcase proof in README.md matches results/mlx_full_seed42/new_holdout_wins.jsonl character-for-character."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    wins = {
        str(obj["id"]): obj
        for ln in (REPO_ROOT / "results" / "mlx_full_seed42" / "new_holdout_wins.jsonl").read_text("utf-8").splitlines()
        if ln.strip()
        for obj in [json.loads(ln, parse_constant=_reject_nonfinite)]
    }
    blocks = re.findall(r"```lean4\n(.*?)\n```", readme, re.S)
    assert len(blocks) == 3, f"Expected 3 verbatim Lean 4 showcase blocks in README.md, got {len(blocks)}"
    for blk in blocks:
        lines = blk.splitlines()
        m_id = re.match(r"^--\s*showcase_id:\s*([^\s(]+)", lines[0])
        assert m_id is not None, f"Showcase Lean block missing `-- showcase_id: <id>` header: {lines[0]!r}"
        pid = m_id.group(1)
        assert pid in wins, f"Showcase id {pid!r} not found in new_holdout_wins.jsonl"
        w = wins[pid]
        indented_body = "\n".join(f"  {ln}" if ln.strip() else "" for ln in str(w["proof_body"]).strip().splitlines())
        expected = f"{str(w['theorem_header']).rstrip()}\n{indented_body}"
        actual = "\n".join(lines[1:]).rstrip()
        assert actual == expected, f"README showcase proof {pid!r} diverged from new_holdout_wins.jsonl!"


def test_hero_svg_valid_xml_safe_and_deterministic() -> None:
    """Verify all 4 SVGs are LF-only, <256 KB, valid XML, XSS/CSP-safe, byte-exact, and PNG stripper works."""
    import zlib

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import generate_hero_chart as ghc

    assert not (REPO_ROOT / "assets" / ("arm_f_" + "hero.svg")).exists()
    svg_names = (
        "nullspace_lora_hero.svg",
        "nullspace_lora_sft_pareto.svg",
        "nullspace_lora_baselines.svg",
        "nullspace_lora_continual_4task.svg",
        "fig1_mechanism_arcsin.svg",
        "fig2_systems_frontier.svg",
        "fig3_sft_continual.svg",
        "fig4_online_rlvr_grpo.svg",
        "fig5_ablations_3a_3c.svg",
        "fig6_ablations_3d_3e.svg",
    )
    for name in svg_names:
        svg_path = REPO_ROOT / "assets" / name
        assert svg_path.is_file(), f"Missing {svg_path}"
        raw = svg_path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in assets/{name}"
        assert 2048 < len(raw) < 256 * 1024
        root = ET.fromstring(raw)
        assert root.tag.endswith("svg")
        for elem in root.iter():
            tag = elem.tag.split("}")[-1].lower()
            assert tag not in {"script", "foreignobject", "iframe", "object", "embed"}, f"Unsafe SVG tag: {tag}"
            for k, v in elem.attrib.items():
                kl = k.split("}")[-1].lower()
                assert not kl.startswith("on"), f"Unsafe SVG event handler attribute: {k}"
                assert "javascript:" not in v.lower(), f"Unsafe javascript: URI in {k}"
                if "http://" in v.lower() or "https://" in v.lower():
                    assert v == "http://www.w3.org/2000/svg", f"Unexpected external URL in SVG attribute {k}={v!r}"
            if elem.text:
                assert "http://" not in elem.text.lower() and "https://" not in elem.text.lower()

    subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_hero_chart.py"), "--check", "--v2"],
        cwd=REPO_ROOT,
        check=True,
    )
    # Mutual exclusivity of --check and --export-png
    bad = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_hero_chart.py"), "--check", "--export-png", "launch_assets"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0

    # Pure-stdlib PNG chunk allowlist stripper test
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    fake_png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", b"\x00" * 13) + _chunk(b"tEXt", b"Software\x00SecretHost") + _chunk(b"IDAT", b"\x00") + _chunk(b"IEND", b"")
    stripped = ghc.strip_png_chunks_allowlist(fake_png)
    assert b"tEXt" not in stripped and b"SecretHost" not in stripped and b"IHDR" in stripped and b"IEND" in stripped


def test_hero_svg_geometry_no_clip_or_collision() -> None:
    """Conservative cross-OS bounding-box audit across ALL 4 SVGs ensuring zero viewBox clipping, zero text-text collisions, and clean box padding."""
    for name, min_boxes in (
        ("nullspace_lora_hero.svg", 6),
        ("nullspace_lora_sft_pareto.svg", 2),
        ("nullspace_lora_baselines.svg", 1),
        ("nullspace_lora_continual_4task.svg", 5),
        ("fig1_mechanism_arcsin.svg", 2),
        ("fig2_systems_frontier.svg", 3),
        ("fig3_sft_continual.svg", 2),
        ("fig4_online_rlvr_grpo.svg", 2),
        ("fig5_ablations_3a_3c.svg", 3),
        ("fig6_ablations_3d_3e.svg", 2),
    ):
        svg_path = REPO_ROOT / "assets" / name
        root = ET.fromstring(svg_path.read_bytes())
        vb = [float(v) for v in root.attrib["viewBox"].split()]
        vb_w, vb_h = vb[2], vb[3]

        texts: list[tuple[str, float, float, float, float]] = []
        rects: list[tuple[str, float, float, float, float]] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1].lower()
            if tag == "rect":
                rx, ry = float(elem.attrib["x"]), float(elem.attrib["y"])
                rw, rh = float(elem.attrib["width"]), float(elem.attrib["height"])
                rects.append((elem.attrib.get("fill", ""), rx, ry, rx + rw, ry + rh))
            elif tag == "text" and elem.text:
                tx, ty = float(elem.attrib["x"]), float(elem.attrib["y"])
                fs = float(elem.attrib.get("font-size", "11"))
                fam = elem.attrib.get("font-family", "").lower()
                bold = elem.attrib.get("font-weight", "400") in {"600", "700", "bold"}
                cw = 0.62 if "mono" in fam else (0.60 if bold else 0.56)
                w = len(elem.text) * fs * cw
                anchor = elem.attrib.get("text-anchor", "start")
                if anchor == "middle":
                    x0, x1 = tx - w / 2.0, tx + w / 2.0
                elif anchor == "end":
                    x0, x1 = tx - w, tx
                else:
                    x0, x1 = tx, tx + w
                y0, y1 = ty - fs * 0.82, ty + fs * 0.22
                assert x0 >= 10.0 and x1 <= vb_w - 10.0, f"{name} horizontal clip/margin violation ({x0:.1f}..{x1:.1f} vs {vb_w}): {elem.text!r}"
                assert y0 >= 10.0 and y1 <= vb_h - 8.0, f"{name} vertical clip/margin violation ({y0:.1f}..{y1:.1f} vs {vb_h}): {elem.text!r}"
                texts.append((elem.text, x0, y0, x1, y1))

        for i in range(len(texts)):
            t1, ax0, ay0, ax1, ay1 = texts[i]
            for j in range(i + 1, len(texts)):
                t2, bx0, by0, bx1, by1 = texts[j]
                if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                    raise AssertionError(f"{name} text collision: {t1!r} ({ax0:.1f},{ay0:.1f},{ax1:.1f},{ay1:.1f}) vs {t2!r} ({bx0:.1f},{by0:.1f},{bx1:.1f},{by1:.1f})")

        containers = [r for r in rects if (r[3] - r[1]) < vb_w - 50.0 and (r[4] - r[2]) >= 20.0 and r[0] in {"#FFFFFF", "#EFF6FF", "#FFF4ED", "#ECFDF5"}]
        assert len(containers) >= min_boxes, f"{name}: expected >={min_boxes} containers, got {len(containers)}"
        for t, tx0, ty0, tx1, ty1 in texts:
            tcx, tcy = (tx0 + tx1) / 2.0, (ty0 + ty1) / 2.0
            for fill, rx0, ry0, rx1, ry1 in containers:
                if rx0 <= tcx <= rx1 and ry0 <= tcy <= ry1:
                    if fill == "#FFF4ED" and not t.startswith("M3-M4"):
                        continue
                    assert tx0 >= rx0 + 4.0 and tx1 <= rx1 - 4.0, f"{name} horizontal box overflow for {t!r}: [{tx0:.1f},{tx1:.1f}] in [{rx0:.1f},{rx1:.1f}]"
                    assert ty0 >= ry0 + 2.0 and ty1 <= ry1 - 2.0, f"{name} vertical box overflow for {t!r}: [{ty0:.1f},{ty1:.1f}] in [{ry0:.1f},{ry1:.1f}]"


def test_hero_chart_generator_zero_hardcoding(tmp_path: Path) -> None:
    """Perturb results/ metrics in a temp copy and verify BOTH SVG builders emit updated values with zero stale literals."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import generate_hero_chart as ghc

    pert = tmp_path / "results_perturbed"
    shutil.copytree(REPO_ROOT / "results", pert)

    for full_slug, noaf_slug, seed_v, probe_fn in (
        ("mlx_full_seed42", "mlx_no_arm_f_seed42", 77, "cross_dist_probe_v134.json"),
        ("cuda_full_seed137", "cuda_no_arm_f_seed137", 88, "cross_dist_probe_cuda_seed137.json"),
    ):
        f_led_p = pert / full_slug / "ledger.jsonl"
        f_rows = [json.loads(ln) for ln in f_led_p.read_text("utf-8").splitlines() if ln.strip()]
        for r in f_rows:
            r["seed"] = seed_v
            if r.get("event") == "round_complete":
                r["wall_sec"] = float(r["wall_sec"]) * 1.05
                r["train"]["micro_accepted"] = 3
                r["anchor_retention"]["anchor_kl_vs_gen0"] = 0.0111
                vals = [0.0111 + 0.0001 * i for i in range(64)]
                vals[0] = 0.0999
                r["anchor_retention"]["per_anchor_kl"] = vals
        f_led_p.write_text("\n".join(json.dumps(r) for r in f_rows) + "\n", encoding="utf-8")

        n_led_p = pert / noaf_slug / "ledger.jsonl"
        n_rows = [json.loads(ln) for ln in n_led_p.read_text("utf-8").splitlines() if ln.strip()]
        for r in n_rows:
            r["seed"] = seed_v
            if r.get("event") == "round_complete":
                r["train"]["micro_accepted"] = 2
                r["anchor_retention"]["anchor_kl_vs_gen0"] = 0.0555
                r["anchor_retention"]["per_anchor_kl"] = [0.0555 + 0.0005 * i for i in range(64)]
        n_led_p.write_text("\n".join(json.dumps(r) for r in n_rows) + "\n", encoding="utf-8")

        probe_p = pert / probe_fn
        probe = json.loads(probe_p.read_text("utf-8"))
        probe["hf_math500_64"]["kl_ratio_noaf_over_full"] = 2.5
        probe["hf_math500_64"]["kl_reduction_pct"] = 60.0
        probe["hf_math500_64"]["paired_wins_full_lt_noaf"] = 61
        probe["nonmath_stdlib_prose_64"]["kl_ratio_noaf_over_full"] = 3.5
        probe["nonmath_stdlib_prose_64"]["kl_reduction_pct"] = 71.4
        probe["nonmath_stdlib_prose_64"]["paired_wins_full_lt_noaf"] = 62
        probe_p.write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")

    (pert / "mlx_full_seed42" / "arm_f_pz_gen0.safetensors").write_bytes(b"0" * 500_000)

    svg_txt = ghc.build_hero_svg(pert)
    for expected in ("seed-77", "seed-88", "500 KB", "2.5x-5.0x", "15/25", "10/25", "1.5x fewer", "63/64", "61/64"):
        assert expected in svg_txt, f"Perturbed hero SVG missing dynamic value {expected!r}"
    for stale in ("+0.74%", "880 KB", "9x fewer", "6.03x", "4.42x", "7.62x", "4.24x", "3.14x", "5.83x", "5.42e-20"):
        assert stale not in svg_txt, f"Hardcoded stale literal {stale!r} survived perturbation!"

    # Also perturb SFT multiseed JSON for build_sft_pareto_svg
    sft_p = pert / "sft_multiseed_qwen25_7b.json"
    sft = json.loads(sft_p.read_text("utf-8"))
    sft["stats"]["across_seed_summary"]["pareto_seed42"]["best_kl_ratio_ns_over_env"] = 0.25
    sft["stats"]["across_seed_summary"]["kl_log_ratio_ns_vs_frozen_a"]["anchor_heldout"]["mean"] = 1.90
    sft["stats"]["across_seed_summary"]["kl_log_ratio_ns_vs_grad_only_anchor"]["t_stat"] = 9.87
    sft_p.write_text(json.dumps(sft) + "\n", encoding="utf-8")
    sft_svg = ghc.build_sft_pareto_svg(pert)
    assert "4.00x" in sft_svg and "6.69x" in sft_svg and "t=9.87" in sft_svg
    assert "3.15x" not in sft_svg and "4.87x" not in sft_svg and "t=4.22" not in sft_svg

    # Also perturb Exp A & Exp B JSONs for Figures 3 & 4
    ea_p = pert / "sft_baselines_qwen25_7b.json"
    ea = json.loads(ea_p.read_text("utf-8"))
    ea["meta"]["beta_star"] = 2.5
    ea["stats"]["s3_df2"]["ns_vs_kl_penalty"]["speed_ratio_base_over_ns"]["mean"] = 1.88
    ea_p.write_text(json.dumps(ea) + "\n", encoding="utf-8")
    ea_svg = ghc.build_baselines_svg(pert)
    assert "beta*=2.5" in ea_svg and "1.88x faster" in ea_svg
    assert "1.17x faster" not in ea_svg

    import math

    # Lock static Exp B Fig 4 labels & 5-bar clusters before perturbing
    eb_orig_svg = (REPO_ROOT / "assets" / "nullspace_lora_continual_4task.svg").read_text("utf-8")
    assert "285 q (57 subj)" in eb_orig_svg and "relaxed EM" in eb_orig_svg and "285 subj" not in eb_orig_svg
    assert eb_orig_svg.count('width="14.0"') == 20, "Expected 5 bars x 4 clusters (20 bars) in Fig 4 Panel B"

    eb_p = pert / "continual_4task_qwen25_7b.json"
    eb = json.loads(eb_p.read_text("utf-8"))
    eb["stats"]["eb2a_continuous_retention"]["auc_kl_log_ratio_uf_over_ns"]["mean"] = math.log(7.77)
    eb["stats"]["eb4_diagonal_plasticity"]["overall_mean_pct"] = 91.4
    for sk in ("42", "137", "2026"):
        eb["seeds"][sk]["arms"]["nullspace_lora"]["evals"]["t4"]["gsm8k_retention"]["exact_match_relaxed"] = 0.812
    eb_p.write_text(json.dumps(eb) + "\n", encoding="utf-8")
    eb_svg = ghc.build_continual_4task_svg(pert)
    assert "7.77x" in eb_svg and "91.4%" in eb_svg and "NS 81.2%" in eb_svg
    assert "5.10x" not in eb_svg and "99.3%" not in eb_svg and "NS 78.3%" not in eb_svg


def test_run_cross_dist_probe_eval_kl_sets_k_x_zero_and_handles_zero_sd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify run_cross_dist_probe._eval_kl forces arm_f_k_x=0 (all 64 items on CUDA) and summarize_paired_kl emits strict JSON on sd==0."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_cross_dist_probe as probe_mod
    from nullspace_lora.config import ArenaCoreConfig

    captured: dict[str, Any] = {}

    def _fake_eval(*, base_model_path: str, adapter_dir: Any, anchor_texts: Any, cfg: ArenaCoreConfig) -> dict[str, Any]:
        captured["arm_f_k_x"] = cfg.arm_f_k_x
        captured["n_texts"] = len(anchor_texts)
        return {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.02, "anchors_evaluated": len(anchor_texts), "per_anchor_kl": [0.01] * len(anchor_texts)}

    monkeypatch.setattr(probe_mod, "eval_heldout_anchor_kl", _fake_eval)
    cfg = ArenaCoreConfig.from_yaml(REPO_ROOT / "nullspace_lora" / "config_v1.yaml")
    assert cfg.arm_f_k_x == 64
    out = probe_mod._eval_kl(cfg, Path("dummy_adapter"), [f"prompt {i}" for i in range(64)])
    assert captured["arm_f_k_x"] == 0 and captured["n_texts"] == 64 and out["anchors_evaluated"] == 64

    s1 = probe_mod.summarize_paired_kl(
        {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.02, "per_anchor_kl": [0.01] * 8},
        {"anchor_kl_vs_gen0": 0.03, "anchor_nll_delta": 0.04, "per_anchor_kl": [0.03] * 8},
    )
    assert s1["paired_t"] is None
    json.dumps(s1, allow_nan=False)
    s2 = probe_mod.summarize_paired_kl(
        {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.02, "per_anchor_kl": [0.01] * 8},
        {"anchor_kl_vs_gen0": 0.01, "anchor_nll_delta": 0.02, "per_anchor_kl": [0.01] * 8},
    )
    assert s2["paired_t"] == 0.0
    json.dumps(s2, allow_nan=False)


def _w_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def test_v2_docs_svg_and_notice_parity() -> None:
    """Verify v2.0.0 cross-doc/SVG/LaTeX numeric parity, paired-row MODEL_CARD SHAs, Llama SHA, and scoped host-path scan."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    mcard = (REPO_ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    res_md = (REPO_ROOT / "results" / "README.md").read_text(encoding="utf-8")
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    body_tex = (REPO_ROOT / "paper" / "body.tex").read_text(encoding="utf-8")
    gen_tex = (REPO_ROOT / "paper" / "generated_numbers.tex").read_text(encoding="utf-8")
    fig2_svg = (REPO_ROOT / "assets" / "fig2_systems_frontier.svg").read_text(encoding="utf-8")

    assert "1.25 GiB" in fig2_svg
    assert r"\newcommand{\SysLlamaOploraFileGiB}{1.25}" in gen_tex
    assert r"\SysLlamaOploraFileGiB" in body_tex
    for name, txt in (
        ("README.md", readme),
        ("PAPER.md", (REPO_ROOT / "PAPER.md").read_text(encoding="utf-8")),
        ("MODEL_CARD.md", mcard),
        ("results/README.md", res_md),
        ("paper/body.tex", body_tex),
        ("paper/generated_numbers.tex", gen_tex),
        *[(p.name, p.read_text(encoding="utf-8")) for p in sorted((REPO_ROOT / "assets").glob("*.svg"))],
    ):
        assert "1.28 GiB" not in txt, f"Stale '1.28 GiB' found in {name}"
        assert "38.8×" not in txt and "38.8x" not in txt, f"Stale '38.8x' found in {name}"

    assert "38.7×" in readme and "38.7×" in mcard and "38.7x" in fig2_svg
    assert "6.17e-5" in readme and "6.17e-5" in mcard
    assert "6.15e-5" not in readme and "6.15e-5" not in mcard
    assert "0.0657 -> 0.0084" in mcard
    assert "11/12" in readme and "11/12" in mcard and "11/12" in res_md
    assert "12/12 95e5d26" not in res_md
    assert "PII -> GSM8K" not in res_md
    assert "`release_tag` | `v2.0.0`" in mcard

    exact_llama_sha = "a2856192dd7c25b842431f39c179a6c2c2f627d1"
    stale_llama_sha = "a28561923482b90c6bc3d841" + "c004917226d27d60"
    assert exact_llama_sha in notice and exact_llama_sha in mcard
    assert stale_llama_sha not in notice and stale_llama_sha not in mcard

    # Paired-row MODEL_CARD SHA check across all 9 canonical results/v2_*.json
    paired_shas: dict[str, str] = {}
    for ln in mcard.splitlines():
        if "v2_" in ln and ".json" in ln and ln.strip().startswith("|"):
            cols = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cols) >= 2:
                fns = re.findall(r"`(v2_[^`]+\.json)`", cols[0])
                shas = re.findall(r"`([0-9a-f]{64})`", cols[1])
                if fns:
                    assert len(fns) == len(shas), f"Unpaired MODEL_CARD v2 SHA row: {ln!r}"
                    for fn, sha in zip(fns, shas, strict=True):
                        paired_shas[fn] = sha
    assert len(paired_shas) == 9, f"Expected 9 v2 SHA stamps in MODEL_CARD.md, got {len(paired_shas)}"
    for fn, exp_sha in paired_shas.items():
        got_sha = hashlib.sha256((REPO_ROOT / "results" / fn).read_bytes()).hexdigest()
        assert got_sha == exp_sha, f"MODEL_CARD.md SHA drift on {fn}: {exp_sha} != {got_sha}"

    # Scoped host /root/ scan filtered by text_exts (skipping binaries, paper/build/, nullspace_lora/, tests/)
    text_exts = {".py", ".sh", ".md", ".yaml", ".yml", ".toml", ".txt", ".json", ".jsonl", ".svg", ".tex", ".bib", ".bbl", ".sty", ""}
    root_rx = re.compile(r"[/]ro" + r"ot/")
    paper_dir = REPO_ROOT / "paper"
    scan_targets = [
        *(REPO_ROOT / d for d in ("benchmarks", "scripts", "paper", "results", "assets")),
        REPO_ROOT / "README.md",
        REPO_ROOT / "PAPER.md",
        REPO_ROOT / "MODEL_CARD.md",
        REPO_ROOT / "NOTICE",
    ]
    for tgt in scan_targets:
        if tgt.is_file():
            files = [tgt]
        else:
            files = []
            for root, dirs, fns in os.walk(tgt):
                root_p = Path(root)
                dirs[:] = sorted(
                    d for d in dirs if d != "__pycache__" and not (root_p == paper_dir and d == "build")
                )
                for fn in sorted(fns):
                    files.append(root_p / fn)
            files.sort()
        for fp in files:
            if not fp.is_file():
                continue
            rel = fp.relative_to(REPO_ROOT).as_posix()
            if fp.suffix not in text_exts:
                continue
            txt = fp.read_text(encoding="utf-8")
            assert root_rx.search(txt) is None, f"Hardcoded host path found in {rel}"


def test_v2_results_forgery_and_require_v2(tmp_path: Path) -> None:
    """Verify --require-v2 fails closed on missing files and _verify_v2_artifacts catches GRPO/ablation/cold-calib forgery."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import verify_results as vr

    # 1. --require-v2 fails closed when canonical v2 JSONs are missing
    empty_dir = tmp_path / "empty_res"
    empty_dir.mkdir()
    with pytest.raises(AssertionError, match="--require-v2 set but missing canonical v2 JSONs"):
        vr._verify_v2_artifacts(empty_dir, require_v2=True)

    # 2. Forgery attacks on GRPO JSON (math_500 acc & kl_ood_nonmath_doc)
    g_src = json.loads((REPO_ROOT / "results" / "v2_rlvr_grpo_qwen25_7b.json").read_text(encoding="utf-8"))
    g_dir1 = tmp_path / "forged_grpo_acc"
    g_bad1 = json.loads(json.dumps(g_src))
    g_bad1["seeds"]["s42"]["nullspace_lora_fast"]["vllm"]["math_500"]["acc"] = 0.999
    _w_utf8(g_dir1 / "v2_rlvr_grpo_qwen25_7b.json", json.dumps(g_bad1) + "\n")
    with pytest.raises(AssertionError, match="math_500 acc forgery"):
        vr._verify_v2_artifacts(g_dir1, require_v2=False)

    g_dir2 = tmp_path / "forged_grpo_kl"
    g_bad2 = json.loads(json.dumps(g_src))
    g_bad2["seeds"]["s42"]["nullspace_lora_fast"]["kl_ood_nonmath_doc"] = 0.123456
    _w_utf8(g_dir2 / "v2_rlvr_grpo_qwen25_7b.json", json.dumps(g_bad2) + "\n")
    with pytest.raises(AssertionError, match="kl_ood_nonmath_doc forgery"):
        vr._verify_v2_artifacts(g_dir2, require_v2=False)

    # 3. Forgery attacks on Ablations JSON (trained_arms kl_256_mean & reused_anchors cross-file parity)
    a_src = json.loads((REPO_ROOT / "results" / "v2_ablations_3a_3e_qwen25_7b.json").read_text(encoding="utf-8"))
    a_dir1 = tmp_path / "forged_abl_kl"
    a_bad1 = json.loads(json.dumps(a_src))
    a_bad1["ablation_3a"]["trained_arms"]["mbf_0125"]["kl_256"]["kl_256_mean"] = 0.9999
    _w_utf8(a_dir1 / "v2_ablations_3a_3e_qwen25_7b.json", json.dumps(a_bad1) + "\n")
    with pytest.raises(AssertionError, match="kl_256_mean algebraic mismatch"):
        vr._verify_v2_artifacts(a_dir1, require_v2=False)

    a_dir2 = tmp_path / "forged_abl_reused"
    a_dir2.mkdir()
    shutil.copy2(REPO_ROOT / "results" / "v2_sft_qwen25_7b.json", a_dir2 / "v2_sft_qwen25_7b.json")
    shutil.copy2(REPO_ROOT / "results" / "v2_step0_shootout_qwen25_7b.json", a_dir2 / "v2_step0_shootout_qwen25_7b.json")
    a_bad2 = json.loads(json.dumps(a_src))
    a_bad2["ablation_3a"]["reused_anchors"]["ns_mbf0375_ek080"]["delta_w_frob_sq"] = 123.45
    _w_utf8(a_dir2 / "v2_ablations_3a_3e_qwen25_7b.json", json.dumps(a_bad2) + "\n")
    with pytest.raises(AssertionError, match="reused_anchors.ns_mbf0375_ek080 delta_w_frob_sq drift vs v2_sft"):
        vr._verify_v2_artifacts(a_dir2, require_v2=False)

    # 4. Forgery attacks on v2_cold_calib_bench.json (speedup ratio & energy_accounting sum)
    c_src = json.loads((REPO_ROOT / "results" / "v2_cold_calib_bench.json").read_text(encoding="utf-8"))
    c_dir1 = tmp_path / "forged_cold_ratio"
    c_bad1 = json.loads(json.dumps(c_src))
    c_bad1["cold_calib_bench"]["qwen25_7b"]["speedup_vs_lora_null_c128_s42"] = 99.99
    _w_utf8(c_dir1 / "v2_cold_calib_bench.json", json.dumps(c_bad1) + "\n")
    with pytest.raises(AssertionError, match="speedup_vs_lora_null_c128_s42 mismatch"):
        vr._verify_v2_artifacts(c_dir1, require_v2=False)

    c_dir2 = tmp_path / "forged_cold_energy"
    c_bad2 = json.loads(json.dumps(c_src))
    c_bad2["energy_accounting"]["v2_total_gpu_hours"] = 999.0
    _w_utf8(c_dir2 / "v2_cold_calib_bench.json", json.dumps(c_bad2) + "\n")
    with pytest.raises(AssertionError, match="v2_total_gpu_hours sum mismatch"):
        vr._verify_v2_artifacts(c_dir2, require_v2=False)
