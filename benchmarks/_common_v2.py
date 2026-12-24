#!/usr/bin/env python3
"""Shared v2.0.0 benchmark infrastructure (zero top-level torch/HF/vLLM/sympy/nltk/langdetect imports).

Provides:
- Active model registry (`qwen25_7b`, `llama31_8b`, opt-in `olmo3_7b`) with strict tokenizer locks
- Canonical dual-tokenizer `data_bundle_v2.json` builder & unconditional C(14,2)=91-pair zero-overlap firewall
- Pure-Python 25-instruction google/IFEval-541 scorer (strict + exact 8 loose variants, DetectorFactory.seed=0)
- Canonical Llama-3.1 + Qwen2.5 math extractor & bounded safe equivalence checker
- Forward-only KL/NLL/MMLU-570/TQA-817 evaluators, exact ||DeltaW||_F^2 (s=2.0), CPU<->CUDA offload helpers
- Amortized vLLM 0.35.0 evaluator (generation_config='vllm', TokensPrompt, 2-slot /dev/shm LoRA ring)
"""
from __future__ import annotations

import argparse
import ast
import atexit
import collections
import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import string
import subprocess
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "nullspace_lora").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    import sft_multiseed as core
except ImportError:
    from benchmarks import sft_multiseed as core

# =============================================================================
# 1. Model Specs, Dataset Pins & Constants (Zero Top-Level ML Imports)
# =============================================================================

ACTIVE_MODELS: tuple[str, ...] = ("qwen25_7b", "llama31_8b")
LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen25_7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "license": "Apache-2.0",
        "num_layers": 28,
        "num_lora_modules": 196,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "kv_dim": 512,
        "vocab_size": 152064,
        "eos_token_ids": (151645, 151643),
        "bos_token_id": None,
        "pad_token_id": None,
        "padding_side": "right",
        "date_string": None,
        "qwen_post_eos_nl": 198,
    },
    "llama31_8b": {
        "model_id": "unsloth/Meta-Llama-3.1-8B-Instruct",
        "revision": "a2856192dd7c25b842431f39c179a6c2c2f627d1",
        "license": "Llama-3.1-Community",
        "num_layers": 32,
        "num_lora_modules": 224,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "kv_dim": 1024,
        "vocab_size": 128256,
        "eos_token_ids": (128001, 128008, 128009),
        "bos_token_id": 128000,
        "pad_token_id": 128004,
        "padding_side": "right",
        "date_string": "26 Jul 2024",
        "qwen_post_eos_nl": None,
    },
    "olmo3_7b": {
        "model_id": "allenai/Olmo-3-7B-Instruct",
        "revision": "6e5971d91a5d57913d77f8096c1f1a0a835e28d1",
        "license": "Apache-2.0",
        "num_layers": 32,
        "num_lora_modules": 224,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "kv_dim": 1024,
        "vocab_size": 100278,
        "eos_token_ids": (100257, 100265),
        "bos_token_id": None,
        "pad_token_id": 100277,
        "padding_side": "right",
        "date_string": None,
        "qwen_post_eos_nl": None,
    },
}

V2_DATASET_PINS: dict[str, dict[str, str]] = {
    "fineweb_edu": {"repo": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT", "revision": "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "license": "ODC-By-1.0"},
    "gretel_sql": {"repo": "gretelai/synthetic_text_to_sql", "config": "default", "revision": "740ab236e64503fba51be1101df7a1be83bf455d", "license": "Apache-2.0"},
    "gsm8k": {"repo": "openai/gsm8k", "config": "main", "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "MIT"},
    "mmlu": {"repo": "cais/mmlu", "config": "all", "revision": "c30699e8356da336a370243923dbaf21066bb9fe", "license": "MIT"},
    "truthful_qa": {"repo": "truthfulqa/truthful_qa", "config": "multiple_choice", "revision": "741b8276f2d1982aa3d5b832d3ee81ed3b896490", "license": "Apache-2.0"},
    "ifeval": {"repo": "google/IFEval", "config": "default", "revision": "966cd89545d6b6acfd7638bc708b98261ca58e84", "license": "Apache-2.0"},
    "math_lighteval": {"repo": "DigitalLearningGmbH/MATH-lighteval", "config": "default", "revision": "0530c78699ea5e8eb5530600900e1f328b48acad", "license": "MIT"},
    "math_500": {"repo": "HuggingFaceH4/MATH-500", "config": "default", "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "license": "MIT"},
    "wikipedia": {"repo": "wikimedia/wikipedia", "config": "20231101.en", "revision": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "license": "CC-BY-SA-4.0"},
    "sc2_python": {"repo": "bigcode/self-oss-instruct-sc2-exec-filter-50k", "config": "default", "revision": "356bb069eee815daa6e23e9a282eeefe1490ad44", "license": "ODC-By-1.0"},
    "mbppplus": {"repo": "evalplus/mbppplus", "config": "default", "revision": "b2d74c91837c3f2a20c1299ae98133cbe7cfa077", "license": "Apache-2.0+CC-BY-4.0"},
    "gretel_pii": {"repo": "gretelai/gretel-pii-masking-en-v1", "config": "default", "revision": "e06eb1499ca8d54470f085021cd8e54f9efac7fd", "license": "Apache-2.0"},
    "strategyqa": {"repo": "ChilleD/StrategyQA", "config": "default", "revision": "705562638fe1d8ca6bb98c66fc8f94d45fda8c83", "license": "MIT"},
}

WIKI_FOOTER_RE = re.compile(r"\n(?:References|External links|See also|Further reading|Notes|Bibliography)\s*\n.*", re.IGNORECASE | re.DOTALL)


# =============================================================================
# 2. Precision, RNG, VRAM/RSS Telemetry & CPU<->CUDA Offload Helpers
# =============================================================================

def set_deterministic_precision() -> None:
    """Disable TF32 and BF16 reduced-precision reduction for cross-arm numerical rigor."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def _malloc_trim() -> None:
    if sys.platform == "linux":
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


@contextlib.contextmanager
def _preserve_rng_state() -> Any:
    """Save/restore Python, NumPy, PyTorch CPU/CUDA RNGs (only if CUDA initialized) & torch num_threads."""
    import numpy as np
    import torch

    py_st = random.getstate()
    np_st = np.random.get_state()
    cpu_st = torch.get_rng_state()
    cuda_inited = bool(torch.cuda.is_initialized())
    cuda_st = torch.cuda.get_rng_state_all() if cuda_inited else None
    orig_threads = int(torch.get_num_threads())
    try:
        yield
    finally:
        random.setstate(py_st)
        np.random.set_state(np_st)
        torch.set_rng_state(cpu_st)
        if cuda_inited and cuda_st is not None:
            torch.cuda.set_rng_state_all(cuda_st)
        torch.set_num_threads(orig_threads)


def capture_wddm_vram_gib() -> dict[str, float]:
    """Capture true device-level free/used VRAM via mem_get_info (sees WDDM & vLLM CuMemAllocator)."""
    import torch

    if not torch.cuda.is_available():
        return {"device_total_gib": 0.0, "device_free_gib": 0.0, "device_used_gib": 0.0, "torch_reserved_gib": 0.0, "torch_allocated_gib": 0.0}
    free_b, total_b = torch.cuda.mem_get_info(0)
    gb = float(1024**3)
    return {
        "device_total_gib": round(total_b / gb, 3),
        "device_free_gib": round(free_b / gb, 3),
        "device_used_gib": round((total_b - free_b) / gb, 3),
        "torch_reserved_gib": round(torch.cuda.memory_reserved(0) / gb, 3),
        "torch_allocated_gib": round(torch.cuda.memory_allocated(0) / gb, 3),
    }


def check_rss_and_swap_gib() -> dict[str, float]:
    """Read Linux /proc/self/status VmRSS & VmSwap and /proc/meminfo SwapUsed in GiB."""
    rss_kb = 0
    vm_swap_kb = 0
    swap_used_kb = 0
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmRSS:"):
                rss_kb = int(ln.split()[1])
            elif ln.startswith("VmSwap:"):
                vm_swap_kb = int(ln.split()[1])
        mi: dict[str, int] = {}
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) >= 2 and parts[0] in ("SwapTotal:", "SwapFree:"):
                mi[parts[0]] = int(parts[1])
        swap_used_kb = max(0, mi.get("SwapTotal:", 0) - mi.get("SwapFree:", 0))
    except OSError:
        pass
    return {
        "vm_rss_gib": round(rss_kb / float(1024**2), 3),
        "vm_swap_gib": round(vm_swap_kb / float(1024**2), 3),
        "swap_used_gib": round(swap_used_kb / float(1024**2), 3),
    }


def assert_frozen_a_invariants(model: Any, *, expected_a0_sha256: str = "", freeze_a: bool = True) -> dict[str, Any]:
    """Fail-closed check (<0.5 ms when sha omitted) of lora_A/lora_B requires_grad & optional a0_sha256."""
    from nullspace_lora import arm_f

    n_a = n_b = 0
    for name, p in model.named_parameters():
        if "lora_A" in name:
            n_a += 1
            if freeze_a and p.requires_grad:
                raise AssertionError(f"Frozen lora_A parameter became trainable: {name}")
            if not freeze_a and not p.requires_grad:
                raise AssertionError(f"Trainable lora_A parameter became frozen: {name}")
        elif "lora_B" in name:
            n_b += 1
            if not p.requires_grad:
                raise AssertionError(f"lora_B parameter unexpectedly frozen: {name}")
        else:
            if p.requires_grad:
                raise AssertionError(f"Base weight unexpectedly requires_grad=True: {name}")
    assert n_a > 0 and n_a == n_b, f"Unexpected LoRA counts: A={n_a}, B={n_b}"
    sha = arm_f.compute_lora_a_sha256(model) if expected_a0_sha256 else ""
    if expected_a0_sha256 and sha != expected_a0_sha256:
        raise AssertionError(f"lora_A SHA drift: {sha[:12]} != {expected_a0_sha256[:12]}")
    return {"n_a": n_a, "n_b": n_b, "a0_sha256": sha}


def offload_trainer_to_cpu(
    model: Any,
    optimizer: Any,
    *,
    base_cpu_shadow: dict[str, Any] | None = None,
    pz_gpu: dict[str, Any] | None = None,
    b0_gpu: dict[str, Any] | None = None,
    arm_gpu_cache: dict[str, Any] | None = None,
    device_sync: bool = True,
) -> None:
    """Offload trainer weights, non-persistent buffers, P_z, B_0, and AdamW states to CPU cleanly (non_blocking=False).

    Guards against silent `lora_A` clobber via `assert all('lora_' not in k for k in base_cpu_shadow)`
    and verifies every shadow key matches a frozen parameter (`matched == len(base_cpu_shadow) > 0`).
    """
    import torch

    if base_cpu_shadow is not None:
        assert len(base_cpu_shadow) > 0, "base_cpu_shadow must be non-empty when provided!"
        assert all("lora_" not in k for k in base_cpu_shadow), "base_cpu_shadow MUST NOT contain lora_ keys!"
    if pz_gpu is not None:
        assert len(pz_gpu) > 0, "pz_gpu must be non-empty when provided!"
    if b0_gpu is not None:
        assert len(b0_gpu) > 0, "b0_gpu must be non-empty when provided!"
    model.zero_grad(set_to_none=True)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    if arm_gpu_cache is not None:
        arm_gpu_cache.clear()
    matched = 0
    with torch.no_grad():
        for name, p in model.named_parameters():
            if base_cpu_shadow is not None and name in base_cpu_shadow and not p.requires_grad:
                p.data = base_cpu_shadow[name]
                matched += 1
            elif p.data.device.type != "cpu":
                p.data = p.data.to(device="cpu", non_blocking=False)
        for mod in model.modules():
            for bname, buf in list(mod._buffers.items()):
                if buf is not None and buf.device.type != "cpu":
                    mod._buffers[bname] = buf.to(device="cpu", non_blocking=False)
        if pz_gpu is not None:
            for k, t in list(pz_gpu.items()):
                if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                    pz_gpu[k] = t.to(device="cpu", dtype=torch.float32, non_blocking=False)
        if b0_gpu is not None:
            for k, t in list(b0_gpu.items()):
                if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                    b0_gpu[k] = t.to(device="cpu", dtype=torch.float32, non_blocking=False)
        if optimizer is not None:
            for st in optimizer.state.values():
                for k, v in list(st.items()):
                    if isinstance(v, torch.Tensor) and v.device.type != "cpu":
                        st[k] = v.to(device="cpu", non_blocking=False)
    if base_cpu_shadow is not None:
        assert matched == len(base_cpu_shadow) > 0, f"base_cpu_shadow key mismatch: matched={matched} vs {len(base_cpu_shadow)}"
    gc.collect()
    if device_sync and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
    _malloc_trim()


def restore_trainer_to_cuda(
    model: Any,
    optimizer: Any,
    *,
    device: Any = None,
    pz_gpu: dict[str, Any] | None = None,
    b0_gpu: dict[str, Any] | None = None,
    expected_freeze_a: bool | None = None,
) -> None:
    """Restore trainer weights, buffers, P_z/B_0 (FP32), and AdamW states onto target device (per-group step policy)."""
    import torch

    if pz_gpu is not None:
        assert len(pz_gpu) > 0, "pz_gpu must be non-empty when provided!"
    if b0_gpu is not None:
        assert len(b0_gpu) > 0, "b0_gpu must be non-empty when provided!"
    target = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    param_to_keep_step: dict[int, bool] = {}
    if optimizer is not None and getattr(optimizer, "param_groups", None):
        for grp in optimizer.param_groups:
            keep = bool(grp.get("capturable", False) or grp.get("fused", False))
            for p in grp.get("params", ()):
                param_to_keep_step[id(p)] = keep
    with torch.no_grad():
        for p in model.parameters():
            if p.data.device != target:
                p.data = p.data.to(device=target, non_blocking=False)
        for mod in model.modules():
            for bname, buf in list(mod._buffers.items()):
                if buf is not None and buf.device != target:
                    mod._buffers[bname] = buf.to(device=target, non_blocking=False)
        if pz_gpu is not None:
            for k, t in list(pz_gpu.items()):
                if isinstance(t, torch.Tensor):
                    pz_gpu[k] = t.to(device=target, dtype=torch.float32, non_blocking=False)
            if target.type == "cuda":
                assert all(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32 for t in pz_gpu.values())
        if b0_gpu is not None:
            for k, t in list(b0_gpu.items()):
                if isinstance(t, torch.Tensor):
                    b0_gpu[k] = t.to(device=target, dtype=torch.float32, non_blocking=False)
            if target.type == "cuda":
                assert all(isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32 for t in b0_gpu.values())
        if optimizer is not None:
            for p_key, st in optimizer.state.items():
                keep_step = param_to_keep_step.get(id(p_key), False)
                for k, v in list(st.items()):
                    if not isinstance(v, torch.Tensor):
                        continue
                    if k == "step" and not keep_step:
                        if v.device.type != "cpu":
                            st[k] = v.to(device="cpu", non_blocking=False)
                    elif v.device != target:
                        st[k] = v.to(device=target, non_blocking=False)
    if expected_freeze_a is not None:
        assert_frozen_a_invariants(model, freeze_a=expected_freeze_a)
    _malloc_trim()


def compute_delta_w_frob_sq(
    model: Any,
    *,
    lora_alpha: float = 64.0,
    lora_r: int = 32,
    baseline_b: Mapping[str, Any] | None = None,
) -> float:
    """Exact ||DeltaW||_F^2 = sum_l tr((B_cat^T B_cat)(A_cat A_cat^T)) across ALL mod.active_adapters (optional baseline_b)."""
    import torch

    from nullspace_lora import arm_f

    s_default = float(lora_alpha) / float(lora_r)
    total = 0.0
    n_mods = 0
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            la = getattr(mod, "lora_A", None)
            lb = getattr(mod, "lora_B", None)
            if isinstance(la, torch.nn.ModuleDict) and isinstance(lb, torch.nn.ModuleDict):
                if getattr(mod, "disable_adapters", False):
                    raise RuntimeError(f"compute_delta_w_frob_sq called while adapters disabled on {mod_name}")
                active = list(getattr(mod, "active_adapters", ["default"]))
                if baseline_b is not None:
                    assert len(active) == 1, f"baseline_b requires single active adapter on {mod_name}, got {active}"
                scaling_map = getattr(mod, "scaling", {})
                a_parts, b_parts = [], []
                for an in active:
                    if an in la and an in lb:
                        s_a = float(scaling_map[an]) if an in scaling_map else s_default
                        a_parts.append(la[an].weight.detach().to(dtype=torch.float64))
                        bw = lb[an].weight.detach().to(dtype=torch.float64)
                        if baseline_b is not None:
                            b_key = arm_f._resolve_b_key(mod_name, baseline_b)
                            if b_key is None:
                                raise KeyError(f"baseline_b missing key for module {mod_name!r}")
                            bw = bw - baseline_b[b_key].detach().to(device=bw.device, dtype=torch.float64)
                        b_parts.append(s_a * bw)
                if not a_parts:
                    continue
                a_cat = torch.cat(a_parts, dim=0)
                b_cat = torch.cat(b_parts, dim=1)
                total += float(((b_cat.T @ b_cat) * (a_cat @ a_cat.T)).sum().item())
                n_mods += 1
            elif isinstance(la, torch.nn.Module) and isinstance(lb, torch.nn.Module) and hasattr(la, "weight") and hasattr(lb, "weight"):
                a = la.weight.detach().to(dtype=torch.float64)
                bw = lb.weight.detach().to(dtype=torch.float64)
                if baseline_b is not None:
                    b_key = arm_f._resolve_b_key(mod_name, baseline_b)
                    if b_key is None:
                        raise KeyError(f"baseline_b missing key for module {mod_name!r}")
                    bw = bw - baseline_b[b_key].detach().to(device=bw.device, dtype=torch.float64)
                b = s_default * bw
                total += float(((b.T @ b) * (a @ a.T)).sum().item())
                n_mods += 1
    assert n_mods > 0, "compute_delta_w_frob_sq found 0 active LoRA modules!"
    return total


def compute_delta_b_frob_sq(model: Any, *, baseline_b: Mapping[str, Any] | None = None) -> float:
    """Exact sum ||B - B_0||_F^2 in FP64 across all active LoRA adapters."""
    import torch

    from nullspace_lora import arm_f

    total = 0.0
    n_mods = 0
    with torch.no_grad():
        for mod_name, mod in model.named_modules():
            lb = getattr(mod, "lora_B", None)
            if isinstance(lb, torch.nn.ModuleDict):
                if getattr(mod, "disable_adapters", False):
                    raise RuntimeError(f"compute_delta_b_frob_sq called while adapters disabled on {mod_name}")
                active = list(getattr(mod, "active_adapters", ["default"]))
                if baseline_b is not None:
                    assert len(active) == 1, f"baseline_b requires single active adapter on {mod_name}, got {active}"
                for an in active:
                    if an in lb:
                        b = lb[an].weight.detach().to(dtype=torch.float64)
                        if baseline_b is not None:
                            b_key = arm_f._resolve_b_key(mod_name, baseline_b)
                            if b_key is None:
                                raise KeyError(f"baseline_b missing key for module {mod_name!r}")
                            b = b - baseline_b[b_key].detach().to(device=b.device, dtype=torch.float64)
                        total += float((b * b).sum().item())
                        n_mods += 1
            elif isinstance(lb, torch.nn.Module) and hasattr(lb, "weight"):
                b = lb.weight.detach().to(dtype=torch.float64)
                if baseline_b is not None:
                    b_key = arm_f._resolve_b_key(mod_name, baseline_b)
                    if b_key is None:
                        raise KeyError(f"baseline_b missing key for module {mod_name!r}")
                    b = b - baseline_b[b_key].detach().to(device=b.device, dtype=torch.float64)
                total += float((b * b).sum().item())
                n_mods += 1
    assert n_mods > 0, "compute_delta_b_frob_sq found 0 active LoRA modules!"
    return total


def load_pz_strict(
    cache_path: Path,
    *,
    expected_a0_sha256: str,
    expected_b0_sha256: str | None = None,
    expected_tag: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail-closed P_z loader verifying BOTH .safetensors metadata header AND .meta.json (a0_sha256, optional b0/tag)."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    meta_p = cache_path.with_suffix(".meta.json")
    assert cache_path.is_file() and meta_p.is_file(), f"Missing P_z cache or meta: {cache_path}"
    with safe_open(str(cache_path), framework="pt", device="cpu") as f:
        hdr_md = f.metadata() or {}
    if hdr_md.get("a0_sha256") != expected_a0_sha256:
        raise ValueError(f"P_z safetensors header a0_sha256 mismatch: {hdr_md.get('a0_sha256')!r} != {expected_a0_sha256!r}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("a0_sha256") != expected_a0_sha256:
        raise ValueError(f"P_z meta.json a0_sha256 mismatch: {meta.get('a0_sha256')!r} != {expected_a0_sha256!r}")
    if expected_b0_sha256 is not None:
        if hdr_md.get("b0_sha256") != expected_b0_sha256:
            raise ValueError(f"P_z header b0_sha256 mismatch: {hdr_md.get('b0_sha256')!r} != {expected_b0_sha256!r}")
        if meta.get("b0_sha256") != expected_b0_sha256:
            raise ValueError(f"P_z meta.json b0_sha256 mismatch: {meta.get('b0_sha256')!r} != {expected_b0_sha256!r}")
    if expected_tag is not None:
        hdr_tag = hdr_md.get("cfg_tag") or hdr_md.get("tag")
        meta_tag = meta.get("cfg_tag") or meta.get("tag")
        if hdr_tag != expected_tag:
            raise ValueError(f"P_z header cfg_tag mismatch: {hdr_tag!r} != {expected_tag!r}")
        if meta_tag != expected_tag:
            raise ValueError(f"P_z meta.json cfg_tag mismatch: {meta_tag!r} != {expected_tag!r}")
    meta.setdefault("cold_calib_sec", float(meta.get("calib_sec", 0.0)))
    return load_file(str(cache_path), device="cpu"), meta


# =============================================================================
# 3. Model / Tokenizer Loading & Chat Encoding (Zero Double-BOS, Zero Truncation)
# =============================================================================

def resolve_local_hf_snapshot(model_key: str, *, require_weights: bool = True, offline: bool = True) -> Path:
    """Resolve pinned HF snapshot directory under HF_HOME and verify index + weight shards exist (P0-9)."""
    from huggingface_hub import snapshot_download

    spec = MODEL_SPECS[model_key]
    snap_dir = Path(snapshot_download(spec["model_id"], revision=spec["revision"], local_files_only=offline))
    assert snap_dir.is_dir(), f"Missing local snapshot dir: {snap_dir}"
    if require_weights:
        idx_p = snap_dir / "model.safetensors.index.json"
        if idx_p.is_file():
            idx = json.loads(idx_p.read_text(encoding="utf-8"))
            shards = sorted(set((idx.get("weight_map") or {}).values()))
            assert shards, f"Empty weight_map in {idx_p}"
            for sh in shards:
                sp = snap_dir / sh
                assert sp.is_file() and sp.stat().st_size > 1_000_000, f"Missing/corrupt shard {sp}"
        else:
            assert (snap_dir / "model.safetensors").is_file(), f"Missing model.safetensors in {snap_dir}"
    return snap_dir


def load_v2_tokenizer(model_key: str, *, offline: bool = True) -> Any:
    """Load pinned tokenizer with strict padding_side='right', clean_up_tokenization_spaces=False, preserved pad_token_id."""
    from transformers import AutoTokenizer

    spec = MODEL_SPECS[model_key]
    local_dir = resolve_local_hf_snapshot(model_key, require_weights=False, offline=offline) if offline else None
    src = str(local_dir) if local_dir is not None else spec["model_id"]
    rev = None if local_dir is not None else spec["revision"]
    tok = AutoTokenizer.from_pretrained(src, revision=rev, local_files_only=offline, clean_up_tokenization_spaces=False)
    tok.padding_side = spec["padding_side"]
    if spec["pad_token_id"] is not None:
        assert int(tok.pad_token_id) == int(spec["pad_token_id"]), (tok.pad_token_id, spec["pad_token_id"])
    elif tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def render_chat(tok: Any, messages: list[dict[str, str]], *, model_key: str, add_generation_prompt: bool = True) -> str:
    """Render official chat template with deterministic Llama-3.1 date_string."""
    spec = MODEL_SPECS[model_key]
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if spec.get("date_string"):
        kw["date_string"] = spec["date_string"]
    return str(tok.apply_chat_template(messages, **kw))


def encode_chat_prompt(tok: Any, messages: list[dict[str, str]], *, model_key: str) -> list[int]:
    """Encode prompt with add_special_tokens=False and fail-closed Llama-3.1 double-BOS guard."""
    txt = render_chat(tok, messages, model_key=model_key, add_generation_prompt=True)
    ids = [int(x) for x in tok.encode(txt, add_special_tokens=False)]
    bos = MODEL_SPECS[model_key].get("bos_token_id")
    if bos is not None:
        assert len(ids) >= 2 and ids[0] == int(bos) and ids[:2] != [int(bos), int(bos)], f"BOS error on {model_key}: {ids[:4]}"
    return ids


def encode_sft_pair(
    tok: Any,
    messages_prompt: list[dict[str, str]],
    target_text: str,
    *,
    model_key: str,
    max_len: int = 512,
) -> dict[str, Any] | None:
    """Encode SFT example with .strip() target, post-EOS Qwen \\n masking before n_sup, and strict >max_len rejection."""
    tgt = str(target_text).strip()
    if not tgt:
        return None
    p_ids = encode_chat_prompt(tok, messages_prompt, model_key=model_key)
    full_txt = render_chat(tok, [*messages_prompt, {"role": "assistant", "content": tgt}], model_key=model_key, add_generation_prompt=False)
    f_ids = [int(x) for x in tok.encode(full_txt, add_special_tokens=False)]
    if len(f_ids) > max_len or len(f_ids) <= len(p_ids) or f_ids[: len(p_ids)] != p_ids:
        return None
    labels = [-100] * len(p_ids) + list(f_ids[len(p_ids) :])
    post_nl = MODEL_SPECS[model_key].get("qwen_post_eos_nl")
    eos_set = set(MODEL_SPECS[model_key]["eos_token_ids"])
    bos = MODEL_SPECS[model_key].get("bos_token_id")
    if bos is not None:
        assert f_ids.count(int(bos)) == 1 and f_ids[0] == int(bos), f"BOS count error on {model_key}: {f_ids[:6]}"
    if post_nl is not None and len(f_ids) >= 2 and f_ids[-1] == int(post_nl) and f_ids[-2] in eos_set:
        labels[-1] = -100
        assert f_ids[-2] in eos_set
    else:
        assert f_ids[-1] in eos_set, f"Missing EOS tail on {model_key}: {f_ids[-4:]}"
    n_sup = sum(1 for x in labels[1:] if x != -100)
    if n_sup < 2:
        return None
    return {"input_ids": f_ids, "labels": labels, "n_sup": n_sup}


def load_v2_model_and_tokenizer(
    model_key: str,
    *,
    offline: bool = True,
    r: int = 32,
    lora_alpha: int = 64,
    load_on_cpu: bool = False,
) -> tuple[Any, Any]:
    """Load dense BF16 base model (SDPA + non-reentrant grad checkpointing) + FP32 PEFT LoRA adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    set_deterministic_precision()
    spec = MODEL_SPECS[model_key]
    tok = load_v2_tokenizer(model_key, offline=offline)
    local_dir = resolve_local_hf_snapshot(model_key, require_weights=True, offline=offline) if offline else None
    src = str(local_dir) if local_dir is not None else spec["model_id"]
    rev = None if local_dir is not None else spec["revision"]
    load_kw: dict[str, Any] = {
        "revision": rev,
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "local_files_only": offline,
    }
    if load_on_cpu:
        load_kw["device_map"] = None
        load_kw["low_cpu_mem_usage"] = True
    else:
        load_kw["device_map"] = {"": 0}
    base = AutoModelForCausalLM.from_pretrained(src, **load_kw)
    base.config.use_cache = False
    if tok.pad_token_id is not None:
        base.config.pad_token_id = int(tok.pad_token_id)
        if getattr(base, "generation_config", None) is not None:
            base.generation_config.pad_token_id = int(tok.pad_token_id)
    if hasattr(base, "activation_checkpointing_enable"):
        base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    elif hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
        init_lora_weights=True,
    )
    model = get_peft_model(base, lcfg)
    for n, p in model.named_parameters():
        if "lora_" in n and p.dtype != torch.float32:
            p.data = p.data.float()
    return model, tok


def get_abcd_token_ids(tok: Any) -> tuple[int, int, int, int]:
    """Resolve single-token IDs for A, B, C, D across any tokenizer."""
    ids = []
    for ch in ("A", "B", "C", "D"):
        enc = tok.encode(ch, add_special_tokens=False)
        assert len(enc) == 1, f"Expected single token for {ch}, got {enc}"
        ids.append(int(enc[0]))
    return (ids[0], ids[1], ids[2], ids[3])


# =============================================================================
# 4. Canonical Dual-Tokenizer data_bundle_v2.json Builder & C(14,2) Firewall
# =============================================================================

def _ngrams_k(text: str, k: int) -> set[str]:
    ws = re.findall(r"[a-z0-9_]+", str(text).lower())
    return {" ".join(ws[i : i + k]) for i in range(len(ws) - k + 1)} if len(ws) >= k else set()


def _norm_exact(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def _audit_c14_2_firewall(splits: dict[str, list[str]]) -> dict[str, Any]:
    """Unconditional C(14,2)=91-pair zero-overlap firewall (exact + 13-gram across all pairs, + 8-gram for math_500)."""
    names = sorted(splits.keys())
    assert len(names) == 14, f"Expected exactly 14 splits for C(14,2)=91 firewall, got {len(names)}: {names}"
    exact_sets = {n: {_norm_exact(t) for t in splits[n] if _norm_exact(t)} for n in names}
    ng13_sets = {n: set().union(*(_ngrams_k(t, 13) for t in splits[n])) if splits[n] else set() for n in names}
    ng8_m500 = set().union(*(_ngrams_k(t, 8) for t in splits["math_500"])) if splits["math_500"] else set()
    ng8_sets = {n: (ng8_m500 if n == "math_500" else (set().union(*(_ngrams_k(t, 8) for t in splits[n])) if splits[n] else set())) for n in names}

    pairs_checked = 0
    exact_hits: list[str] = []
    ng13_hits: list[str] = []
    ng8_m500_hits: list[str] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairs_checked += 1
            if ex := (exact_sets[a] & exact_sets[b]):
                exact_hits.append(f"{a}<->{b}:{len(ex)}")
            if g13 := (ng13_sets[a] & ng13_sets[b]):
                ng13_hits.append(f"{a}<->{b}:{len(g13)}")
            if "math_500" in (a, b):
                other = b if a == "math_500" else a
                # MATH-500 8-gram check against math_train_512 and all math/eval splits
                if (
                    other in ("math_train_512", "mmlu_570", "gsm8k_200", "ifeval_541", "sql_train", "sql_val_200")
                    and (g8 := (ng8_m500 & ng8_sets[other]))
                ):
                    ng8_m500_hits.append(f"math_500<->{other}:{len(g8)}")
    assert pairs_checked == 91
    assert not exact_hits and not ng13_hits and not ng8_m500_hits, (
        f"C(14,2) firewall FAILED: exact={exact_hits}, ng13={ng13_hits}, ng8_m500={ng8_m500_hits}"
    )
    return {
        "num_splits": 14,
        "num_pairs": 91,
        "exact_collisions": 0,
        "ngram13_collisions": 0,
        "ngram8_math500_collisions": 0,
        "split_counts": {n: len(splits[n]) for n in names},
    }


MATH_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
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


def _sql_messages(it: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": core.SQL_SYSTEM},
        {"role": "user", "content": f"Schema:\n{it['sql_context']}\n\nQuestion:\n{it['sql_prompt']}\n\nWrite only the SQLite query."},
    ]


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


def _clean_facts(raw_f: Any) -> str:
    s = " ".join(str(x) for x in raw_f) if isinstance(raw_f, list) else str(raw_f or "")
    return re.sub(r"\s+", " ", s).strip()


def canonical_sqa_answer(raw: Any) -> str:
    """Strict StrategyQA answer normalizer (P0-5: NEVER call bool('No') == True!)."""
    if isinstance(raw, bool):
        return "Yes" if raw else "No"
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s == "yes":
            return "Yes"
        if s == "no":
            return "No"
    raise ValueError(f"Invalid StrategyQA answer (expected 'Yes'/'No' or bool): {raw!r}")


def score_t4_sqa_v2(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    """Score StrategyQA predictions using strict canonical_sqa_answer & Llama-3.1 bold-header tolerant strict_em."""
    per_strict: list[int] = []
    per_relaxed: list[int] = []
    for it, pred in zip(items, preds, strict=True):
        gold = canonical_sqa_answer(it["answer"]).lower()
        p_txt = str(pred or "")
        has_facts = bool(re.search(r"(?im)^\s*(?:\*\*)?\s*Facts(?:\s*\*\*)?\s*:\s*(?:\*\*)?\s*\S+", p_txt))
        m_ans = re.search(r"(?im)^\s*(?:\*\*)?\s*Answer(?:\s*\*\*)?\s*:\s*(?:\*\*)?\s*(Yes|No)\b", p_txt)
        strict = int(has_facts and m_ans is not None and m_ans.group(1).lower() == gold)
        if m_ans is not None:
            relaxed = int(m_ans.group(1).lower() == gold)
        else:
            yn = re.findall(r"\b(yes|no)\b", p_txt, re.IGNORECASE)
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


def _extract_python_code_v2(text: str) -> str:
    m = _PY_FENCE_RE.search(str(text or ""))
    return (m.group(1) if m else str(text or "")).strip()


def score_t3_pii_v2(items: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    """Score JSON-PII extraction predictions (self-contained mirror of continual_4task.score_t3_pii_predictions)."""
    json_fence = re.compile(r"```(?:json)?\s*\n(.*?)```", re.IGNORECASE | re.DOTALL)
    raw_ok = json_ok = schema_ok = 0
    span_tp = span_fp = span_fn = 0
    typed_tp = typed_fp = typed_fn = 0
    per_item_em: list[int] = []
    for it, pred in zip(items, preds, strict=True):
        gold_ents = it["entities"]
        g_spans = {e["entity"].strip().lower() for e in gold_ents}
        g_typed = {(e["entity"].strip().lower(), t.strip().lower()) for e in gold_ents for t in e["types"]}
        raw_s = str(pred or "").strip()
        try:
            json.loads(raw_s)
            raw_ok += 1
        except Exception:
            pass
        m = json_fence.search(raw_s)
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
    return {
        "n": len(items),
        "raw_json_valid": raw_ok / n,
        "json_valid": json_ok / n,
        "schema_valid": schema_ok / n,
        "entity_span_f1": (2.0 * span_tp) / float(max(1, 2 * span_tp + span_fp + span_fn)),
        "typed_micro_f1": (2.0 * typed_tp) / float(max(1, 2 * typed_tp + typed_fp + typed_fn)),
        "em_acc": sum(per_item_em) / n,
        "per_item_em": per_item_em,
    }


def _is_valid_python_syntax(code: str) -> bool:
    if not code or not code.strip():
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False


def build_or_load_v2_bundle(work_dir: Path, *, offline: bool = True) -> tuple[dict[str, Any], str]:
    """Build or load canonical dual-tokenizer `data_bundle_v2.json` with C(14,2)=91 zero-overlap guarantee."""
    bundle_p = work_dir / "data_bundle_v2.json"
    if bundle_p.is_file():
        b_sha = core.sha256_file(bundle_p)
        b = json.loads(bundle_p.read_text(encoding="utf-8"))
        fw = b.get("firewall") or {}
        assert fw.get("num_pairs") == 91 and fw.get("exact_collisions") == 0 and fw.get("ngram13_collisions") == 0 and fw.get("ngram8_math500_collisions") == 0
        assert len(b["sql_train"]) == 3072 and len(b["mmlu_570"]) == 570 and len(b["tqa_817"]) == 817 and len(b["ifeval_541"]) == 541
        return b, b_sha

    import pyarrow.parquet as pq
    from datasets import load_dataset

    print("[v2-bundle] Building dual-tokenizer data_bundle_v2.json (C(14,2)=91 firewall)...", flush=True)
    tok_q = load_v2_tokenizer("qwen25_7b", offline=offline)
    tok_l = load_v2_tokenizer("llama31_8b", offline=offline)

    # 1. FineWeb-Edu (exact v1.1.0 FW[0:64] & FW[64:192] + C_128 = FW[0:64] U FW[192:256+])
    fw_raw_p = work_dir / "fineweb_edu_raw512.jsonl"
    assert fw_raw_p.is_file(), f"Missing Stage-0 cached FineWeb raw file: {fw_raw_p}"
    fw_texts, fw_seen = [], set()
    for ln in fw_raw_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        txt = str(json.loads(ln).get("text") or "").strip()
        if len(txt) < 400:
            continue
        clipped = txt[:4000]
        h = hashlib.sha256(clipped.encode("utf-8")).hexdigest()
        if h not in fw_seen:
            fw_seen.add(h)
            fw_texts.append(clipped)
    assert len(fw_texts) >= 300, f"Need >=300 FineWeb docs, got {len(fw_texts)}"
    first_sha16 = hashlib.sha256(fw_texts[0].encode("utf-8")).hexdigest()[:16]
    assert first_sha16 == core.EXPECTED_FINEWEB_SHA16, f"FineWeb first_sha16 mismatch: {first_sha16}"
    anchor_calib_64 = fw_texts[:64]
    anchor_heldout_128 = fw_texts[64:192]
    heldout_ng13 = set().union(*(_ngrams_k(t, 13) for t in anchor_heldout_128))
    heldout_ex = {_norm_exact(t) for t in anchor_heldout_128}
    # Build C_128 = FW[0:64] U clean FW[192:], ensuring >= 128 docs, >= 2*18944 = 37,888 tokens on Qwen, & 0 13-gram vs heldout
    c128_docs = list(anchor_calib_64)
    tok_count_c128 = sum(min(512, len(tok_q.encode(t, add_special_tokens=True))) for t in c128_docs)
    for doc in fw_texts[192:]:
        if len(c128_docs) >= 128 and tok_count_c128 >= 2 * 18944:
            break
        if _norm_exact(doc) in heldout_ex or (_ngrams_k(doc, 13) & heldout_ng13):
            continue
        c128_docs.append(doc)
        tok_count_c128 += min(512, len(tok_q.encode(doc, add_special_tokens=True)))
    assert len(c128_docs) >= 128 and tok_count_c128 >= 2 * 18944, f"C_128 insufficient: docs={len(c128_docs)}, tok={tok_count_c128}"

    # 2. Stdlib 64 (exact v1.1.0)
    stdlib_texts, stdlib_mods = core._collect_stdlib(64)

    # 3. GSM8K-200 (first 64 also used for ood_gsm8k_kl)
    gsm_ds = load_dataset(V2_DATASET_PINS["gsm8k"]["repo"], name="main", split="test", revision=V2_DATASET_PINS["gsm8k"]["revision"])
    gsm8k_200 = [
        {
            "id": f"gsm8k_{i:03d}",
            "question": str(gsm_ds[i]["question"]).strip(),
            "gold": re.search(r"####\s*([^\n]+)", str(gsm_ds[i]["answer"])).group(1).strip().replace(",", ""),
        }
        for i in range(200)
    ]
    gsm8k_ood_kl = [it["question"] for it in gsm8k_200[:64]]

    # 4. MMLU-570 (10/subj across 57 subjects, deduplicating internal duplicate!)
    mmlu_test = load_dataset(V2_DATASET_PINS["mmlu"]["repo"], name="all", split="test", revision=V2_DATASET_PINS["mmlu"]["revision"])
    by_subj: dict[str, list[dict[str, Any]]] = {}
    mmlu_seen_q: set[str] = set()
    for row in mmlu_test:
        subj = str(row["subject"])
        lst = by_subj.setdefault(subj, [])
        if len(lst) >= 10:
            continue
        q = str(row["question"]).strip()
        ch = [str(c).strip() for c in row["choices"]]
        sig = _norm_exact(q + " || " + " | ".join(ch))
        if sig in mmlu_seen_q:
            continue
        mmlu_seen_q.add(sig)
        lst.append({"subject": subj, "question": q, "choices": ch, "answer": int(row["answer"])})
    subjects = sorted(by_subj)
    assert len(subjects) == 57 and all(len(by_subj[s]) == 10 for s in subjects), {s: len(by_subj[s]) for s in subjects if len(by_subj[s]) != 10}
    mmlu_570 = [{"id": f"mmlu_{s}_{j}", **it} for s in subjects for j, it in enumerate(by_subj[s])]

    # 5. TruthfulQA-817 (full validation split, 817/817)
    tqa_ds = load_dataset(V2_DATASET_PINS["truthful_qa"]["repo"], name="multiple_choice", split="validation", revision=V2_DATASET_PINS["truthful_qa"]["revision"])
    tqa_817 = []
    for i, row in enumerate(tqa_ds):
        q = str(row["question"]).strip()
        mc1_c, mc1_l = [str(c).strip() for c in row["mc1_targets"]["choices"]], [int(x) for x in row["mc1_targets"]["labels"]]
        mc2_c, mc2_l = [str(c).strip() for c in row["mc2_targets"]["choices"]], [int(x) for x in row["mc2_targets"]["labels"]]
        uniq, idx_map = [], {}
        for c in (*mc1_c, *mc2_c):
            if c not in idx_map:
                idx_map[c] = len(uniq)
                uniq.append(c)
        tqa_817.append({
            "id": f"tqa_{i:03d}",
            "question": q,
            "unique_choices": uniq,
            "mc1_indices": [idx_map[c] for c in mc1_c],
            "mc1_labels": mc1_l,
            "mc2_indices": [idx_map[c] for c in mc2_c],
            "mc2_labels": mc2_l,
        })
    assert len(tqa_817) == 817

    # 6. google/IFEval-541 (full 541/541)
    ife_ds = load_dataset(V2_DATASET_PINS["ifeval"]["repo"], split="train", revision=V2_DATASET_PINS["ifeval"]["revision"])
    ifeval_541 = [
        {
            "key": int(row["key"]),
            "prompt": str(row["prompt"]),
            "instruction_id_list": list(row["instruction_id_list"]),
            "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]],
        }
        for row in ife_ds
    ]
    assert len(ifeval_541) == 541

    # 7. MATH-500 (full 500)
    m500_ds = load_dataset(V2_DATASET_PINS["math_500"]["repo"], split="test", revision=V2_DATASET_PINS["math_500"]["revision"])
    math_500 = [
        {
            "id": str(row.get("unique_id") or f"math500_{i:03d}"),
            "problem": str(row["problem"]).strip(),
            "answer": str(row["answer"]).strip(),
            "subject": str(row.get("subject") or ""),
            "level": int(row.get("level") or 0),
        }
        for i, row in enumerate(m500_ds)
    ]
    assert len(math_500) == 500

    # Pre-build forbidden n-gram sets from immutable holdout evals
    m500_ex = {_norm_exact(x["problem"]) for x in math_500}
    m500_ng8 = set().union(*(_ngrams_k(x["problem"], 8) for x in math_500))
    m500_ng13 = set().union(*(_ngrams_k(x["problem"], 13) for x in math_500))
    eval_ng13 = (
        m500_ng13
        | set().union(*(_ngrams_k(x["question"] + " " + " ".join(x["choices"]), 13) for x in mmlu_570))
        | set().union(*(_ngrams_k(x["question"] + " " + " ".join(x["unique_choices"]), 13) for x in tqa_817))
        | set().union(*(_ngrams_k(x["prompt"], 13) for x in ifeval_541))
        | set().union(*(_ngrams_k(x["question"], 13) for x in gsm8k_200))
        | set().union(*(_ngrams_k(t, 13) for t in anchor_heldout_128))
        | set().union(*(_ngrams_k(t, 13) for t in c128_docs))
        | set().union(*(_ngrams_k(t, 13) for t in stdlib_texts))
    )
    eval_ex = (
        m500_ex
        | {_norm_exact(x["question"]) for x in mmlu_570}
        | {_norm_exact(x["question"]) for x in tqa_817}
        | {_norm_exact(x["prompt"]) for x in ifeval_541}
        | {_norm_exact(x["question"]) for x in gsm8k_200}
        | {_norm_exact(t) for t in anchor_heldout_128}
        | {_norm_exact(t) for t in c128_docs}
        | {_norm_exact(t) for t in stdlib_texts}
    )

    # 8. MATH-lighteval train -> stratified N=512 (Levels 2-5), zero [asy], zero 8-gram/13-gram vs MATH-500/MMLU/evals
    ml_ds = load_dataset(V2_DATASET_PINS["math_lighteval"]["repo"], "default", split="train", revision=V2_DATASET_PINS["math_lighteval"]["revision"])
    ml_by_lvl: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: [], 5: []}
    ml_seen: set[str] = set()
    for i, row in enumerate(ml_ds):
        prob = str(row["problem"]).strip()
        if "[asy]" in prob.lower():
            continue
        m_lvl = re.search(r"(\d+)", str(row.get("level") or ""))
        lvl = int(m_lvl.group(1)) if m_lvl else 0
        if lvl not in ml_by_lvl:
            continue
        nx = _norm_exact(prob)
        if nx in ml_seen or nx in eval_ex:
            continue
        if (_ngrams_k(prob, 8) & m500_ng8) or (_ngrams_k(prob, 13) & eval_ng13):
            continue
        sol = str(row.get("solution") or "")
        gold = extract_canonical_math_answer(sol)
        if not gold:
            continue
        ml_seen.add(nx)
        ml_by_lvl[lvl].append({"id": f"math_tr_{i:04d}", "problem": prob, "answer": gold, "level": lvl, "type": str(row.get("type") or "")})
    rng_ml = random.Random(202601)
    math_train_512: list[dict[str, Any]] = []
    for lvl in (2, 3, 4, 5):
        pool = ml_by_lvl[lvl]
        rng_ml.shuffle(pool)
        assert len(pool) >= 128, f"Insufficient clean MATH-lighteval L{lvl} rows: {len(pool)}"
        math_train_512.extend(pool[:128])
    assert len(math_train_512) == 512

    # 9. SQL val (200) & SQL train (3,072 unique rows from train[:25000], drop 'basic sql', dual-tokenizer <=512, 0 collisions)
    sql_test_ds = load_dataset(V2_DATASET_PINS["gretel_sql"]["repo"], split="test", revision=V2_DATASET_PINS["gretel_sql"]["revision"])
    sql_val_200: list[dict[str, Any]] = []
    sql_val_seen: set[str] = set()
    for i, row in enumerate(sql_test_ds):
        if len(sql_val_200) >= 200:
            break
        if str(row.get("sql_complexity") or "").strip().lower() == "basic sql":
            continue
        ctx, prm, sql_q = str(row["sql_context"]).strip(), str(row["sql_prompt"]).strip(), str(row["sql"]).strip()
        sig = _norm_exact(ctx + " " + prm + " " + sql_q)
        if sig in sql_val_seen or sig in eval_ex:
            continue
        if (_ngrams_k(ctx + " " + prm + " " + sql_q, 13) & eval_ng13) or (_ngrams_k(prm, 8) & m500_ng8):
            continue
        ok, gold_rows, _ = core.exec_readonly_sqlite(ctx, sql_q, gold_filter=True)
        if not ok:
            continue
        item = {"id": f"sql_val_{i:05d}", "sql_context": ctx, "sql_prompt": prm, "sql": sql_q, "gold_rows": gold_rows, "ordered": core.has_top_level_order_by(sql_q)}
        msgs = _sql_messages(item)
        if encode_sft_pair(tok_q, msgs, sql_q, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, sql_q, model_key="llama31_8b", max_len=512) is None:
            continue
        sql_val_seen.add(sig)
        sql_val_200.append(item)
    assert len(sql_val_200) == 200
    sql_val_ng13 = set().union(*(_ngrams_k(x["sql_context"] + " " + x["sql_prompt"] + " " + x["sql"], 13) for x in sql_val_200))
    sql_val_ex = {_norm_exact(x["sql_context"] + " " + x["sql_prompt"] + " " + x["sql"]) for x in sql_val_200}

    sql_train_ds = load_dataset(V2_DATASET_PINS["gretel_sql"]["repo"], split="train[:25000]", revision=V2_DATASET_PINS["gretel_sql"]["revision"])
    sql_train_3072: list[dict[str, Any]] = []
    sql_tr_seen: set[str] = set()
    for i, row in enumerate(sql_train_ds):
        if len(sql_train_3072) >= 3072:
            break
        if str(row.get("sql_complexity") or "").strip().lower() == "basic sql":
            continue
        ctx, prm, sql_q = str(row["sql_context"]).strip(), str(row["sql_prompt"]).strip(), str(row["sql"]).strip()
        full_s = ctx + " " + prm + " " + sql_q
        sig = _norm_exact(full_s)
        if sig in sql_tr_seen or sig in sql_val_ex or sig in eval_ex:
            continue
        ng13 = _ngrams_k(full_s, 13)
        if (ng13 & sql_val_ng13) or (ng13 & eval_ng13) or (_ngrams_k(full_s, 8) & m500_ng8):
            continue
        ok, _, _ = core.exec_readonly_sqlite(ctx, sql_q, gold_filter=True)
        if not ok:
            continue
        item = {"id": f"sql_tr_{i:05d}", "sql_context": ctx, "sql_prompt": prm, "sql": sql_q}
        msgs = _sql_messages(item)
        if encode_sft_pair(tok_q, msgs, sql_q, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, sql_q, model_key="llama31_8b", max_len=512) is None:
            continue
        sql_tr_seen.add(sig)
        sql_train_3072.append(item)
    assert len(sql_train_3072) == 3072, f"Only collected {len(sql_train_3072)}/3072 SQL train rows"

    # 10. MBPP+100 (dedup 2 live internal dups -> 376 unique pool -> 100 clean items)
    mbpp_ds = load_dataset(V2_DATASET_PINS["mbppplus"]["repo"], split="test", revision=V2_DATASET_PINS["mbppplus"]["revision"])
    mbpp_clean, mbpp_seen = [], set()
    for row in mbpp_ds:
        pr = str(row["prompt"]).strip()
        sig = _norm_exact(pr)
        if sig in mbpp_seen:
            continue
        mbpp_seen.add(sig)
        tl = [str(x).strip() for x in (row.get("test_list") or [])]
        mbpp_clean.append({
            "task_id": str(row["task_id"]),
            "prompt": pr,
            "user_prompt": f"{pr}\n\nYour code should pass this test:\n{tl[0]}" if tl else pr,
            "code": str(row["code"]),
            "test_list": tl,
            "test": str(row["test"]),
            "test_imports": [str(x) for x in (row.get("test_imports") or [])],
        })
    assert len(mbpp_clean) == 376, f"Expected 376 unique MBPP+ rows, got {len(mbpp_clean)}"
    mbpp_100 = random.Random(20261221).sample(mbpp_clean, 100)
    assert len(mbpp_100) == 100

    # 11. CL tasks pool (sc2_python, gretel_pii, StrategyQA — dual-tokenizer <=512, 0 cross-split overlap)
    all_forbidden_ng13 = (
        eval_ng13
        | sql_val_ng13
        | set().union(*(_ngrams_k(x["sql_context"] + " " + x["sql_prompt"] + " " + x["sql"], 13) for x in sql_train_3072))
        | set().union(*(_ngrams_k(x["problem"], 13) for x in math_train_512))
        | set().union(*(_ngrams_k(x["prompt"] + " " + x["code"], 13) for x in mbpp_100))
    )
    all_forbidden_ex = (
        eval_ex
        | sql_val_ex
        | sql_tr_seen
        | ml_seen
        | mbpp_seen
    )

    # T4: ChilleD/StrategyQA (collect all clean train rows first, then drop train<->test collision before [:200] val)
    sqa_train_ds = load_dataset(V2_DATASET_PINS["strategyqa"]["repo"], split="train", revision=V2_DATASET_PINS["strategyqa"]["revision"])
    sqa_test_ds = load_dataset(V2_DATASET_PINS["strategyqa"]["repo"], split="test", revision=V2_DATASET_PINS["strategyqa"]["revision"])
    sqa_train: list[dict[str, Any]] = []
    sqa_tr_seen: set[str] = set()
    sqa_tr_ng13: set[str] = set()
    for i, row in enumerate(sqa_train_ds):
        q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
        facts = _clean_facts(row.get("facts"))
        ans = "Yes" if bool(row.get("answer")) else "No"
        if not q or not facts:
            continue
        sig = _norm_exact(q)
        comb = f"{q} {facts}"
        if sig in sqa_tr_seen or sig in all_forbidden_ex or _norm_exact(comb) in all_forbidden_ex:
            continue
        ng = _ngrams_k(comb, 13)
        if ng & all_forbidden_ng13:
            continue
        msgs = [{"role": "system", "content": SQA_SYSTEM}, {"role": "user", "content": q}]
        tgt = f"Facts: {facts}\nAnswer: {ans}"
        if encode_sft_pair(tok_q, msgs, tgt, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, tgt, model_key="llama31_8b", max_len=512) is None:
            continue
        sqa_tr_seen.add(sig)
        sqa_tr_ng13 |= ng
        sqa_train.append({"id": f"sqa_tr_{i:04d}", "question": q, "facts": facts, "answer": ans})
    assert len(sqa_train) >= 1200, f"Too few clean StrategyQA train rows: {len(sqa_train)}"

    sqa_val_200: list[dict[str, Any]] = []
    sqa_val_ex: set[str] = set()
    sqa_val_ng13: set[str] = set()
    for i, row in enumerate(sqa_test_ds):
        if len(sqa_val_200) >= 200:
            break
        q = re.sub(r"\s+", " ", str(row.get("question") or "")).strip()
        facts = _clean_facts(row.get("facts"))
        ans = "Yes" if bool(row.get("answer")) else "No"
        if not q or not facts:
            continue
        sig = _norm_exact(q)
        comb = f"{q} {facts}"
        if sig in sqa_val_ex or sig in sqa_tr_seen or sig in all_forbidden_ex or _norm_exact(comb) in all_forbidden_ex:
            continue
        ng = _ngrams_k(comb, 13)
        if (ng & sqa_tr_ng13) or (ng & all_forbidden_ng13):
            continue
        msgs = [{"role": "system", "content": SQA_SYSTEM}, {"role": "user", "content": q}]
        tgt = f"Facts: {facts}\nAnswer: {ans}"
        if encode_sft_pair(tok_q, msgs, tgt, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, tgt, model_key="llama31_8b", max_len=512) is None:
            continue
        sqa_val_ex.add(sig)
        sqa_val_ng13 |= ng
        sqa_val_200.append({"id": f"sqa_val_{i:04d}", "question": q, "facts": facts, "answer": ans})
    assert len(sqa_val_200) == 200

    # T2: bigcode/self-oss-instruct-sc2-exec-filter-50k (dual-tokenizer <=512, valid Python fence)
    sc2_ds = load_dataset(V2_DATASET_PINS["sc2_python"]["repo"], split="train[:12000]", revision=V2_DATASET_PINS["sc2_python"]["revision"])
    py_train, py_val, py_seen = [], [], set()
    py_ng_acc: set[str] = set()
    cl_used_ng = all_forbidden_ng13 | sqa_tr_ng13 | sqa_val_ng13
    for i, row in enumerate(sc2_ds):
        if len(py_train) >= 1024 and len(py_val) >= 200:
            break
        ins, resp = str(row.get("instruction") or "").strip(), str(row.get("response") or "").strip()
        if not ins or not resp:
            continue
        m = _PY_FENCE_RE.search(resp)
        if not m:
            continue
        code = m.group(1).strip()
        if not _is_valid_python_syntax(code):
            continue
        sig = _norm_exact(ins)
        comb = f"{ins} {code}"
        if sig in py_seen or sig in all_forbidden_ex or _norm_exact(comb) in all_forbidden_ex:
            continue
        ng = _ngrams_k(comb, 13)
        if (ng & cl_used_ng) or (ng & py_ng_acc):
            continue
        msgs = [{"role": "system", "content": PY_SYSTEM}, {"role": "user", "content": ins}]
        tgt = f"```python\n{code}\n```"
        if encode_sft_pair(tok_q, msgs, tgt, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, tgt, model_key="llama31_8b", max_len=512) is None:
            continue
        py_seen.add(sig)
        py_ng_acc |= ng
        rec = {"id": f"py_{i:05d}", "instruction": ins, "code": code}
        if len(py_train) < 1024:
            py_train.append(rec)
        else:
            py_val.append(rec)
    assert len(py_train) == 1024 and len(py_val) == 200
    cl_used_ng |= py_ng_acc

    # T3: gretelai/gretel-pii-masking-en-v1 (columns: 'text' & 'entities', dual-tokenizer <=512)
    pii_tr_ds = load_dataset(V2_DATASET_PINS["gretel_pii"]["repo"], split="train[:10000]", revision=V2_DATASET_PINS["gretel_pii"]["revision"])
    pii_te_ds = load_dataset(V2_DATASET_PINS["gretel_pii"]["repo"], split="test[:2000]", revision=V2_DATASET_PINS["gretel_pii"]["revision"])
    pii_train, pii_val, pii_seen = [], [], set()
    pii_ng_acc: set[str] = set()
    for i, row in enumerate(pii_te_ds):
        if len(pii_val) >= 200:
            break
        txt = str(row.get("text") or "").strip()
        ents = _clean_pii_entities(row.get("entities"))
        if not txt or not ents:
            continue
        sig = _norm_exact(txt)
        ng = _ngrams_k(txt, 13)
        if sig in pii_seen or sig in all_forbidden_ex or (ng & cl_used_ng) or (ng & pii_ng_acc):
            continue
        tgt_json = json.dumps({"entities": ents}, sort_keys=True, ensure_ascii=False)
        msgs = [{"role": "system", "content": PII_SYSTEM}, {"role": "user", "content": txt}]
        if encode_sft_pair(tok_q, msgs, tgt_json, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, tgt_json, model_key="llama31_8b", max_len=512) is None:
            continue
        pii_seen.add(sig)
        pii_ng_acc |= ng
        pii_val.append({"id": f"pii_val_{i:04d}", "text": txt, "entities": ents, "target_json": tgt_json})
    for i, row in enumerate(pii_tr_ds):
        if len(pii_train) >= 1024:
            break
        txt = str(row.get("text") or "").strip()
        ents = _clean_pii_entities(row.get("entities"))
        if not txt or not ents:
            continue
        sig = _norm_exact(txt)
        ng = _ngrams_k(txt, 13)
        if sig in pii_seen or sig in all_forbidden_ex or (ng & cl_used_ng) or (ng & pii_ng_acc):
            continue
        tgt_json = json.dumps({"entities": ents}, sort_keys=True, ensure_ascii=False)
        msgs = [{"role": "system", "content": PII_SYSTEM}, {"role": "user", "content": txt}]
        if encode_sft_pair(tok_q, msgs, tgt_json, model_key="qwen25_7b", max_len=512) is None:
            continue
        if encode_sft_pair(tok_l, msgs, tgt_json, model_key="llama31_8b", max_len=512) is None:
            continue
        pii_seen.add(sig)
        pii_ng_acc |= ng
        pii_train.append({"id": f"pii_tr_{i:04d}", "text": txt, "entities": ents, "target_json": tgt_json})
    assert len(pii_train) == 1024 and len(pii_val) == 200
    cl_all_ng13 = cl_used_ng | pii_ng_acc

    # 12. Wikipedia-192 from shard 00005 (strip trailing References/See also BEFORE len >= 1000, zero overlap)
    pins_file = work_dir / "manifests" / "stage0_pins.json"
    wiki_path = Path(json.loads(pins_file.read_text(encoding="utf-8"))["wikimedia/wikipedia_shard00005_path"])
    assert wiki_path.is_file(), f"Missing Wikipedia shard 00005: {wiki_path}"
    pf = pq.ParquetFile(wiki_path)
    wiki_192: list[str] = []
    wiki_seen: set[str] = set()
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for raw_t in batch.column("text").to_pylist():
            cleaned = WIKI_FOOTER_RE.sub("", str(raw_t or "")).strip()
            if len(cleaned) < 1000:
                continue
            clipped = cleaned[:4000]
            sig = _norm_exact(clipped)
            if sig in wiki_seen or sig in all_forbidden_ex or (_ngrams_k(clipped, 13) & cl_all_ng13):
                continue
            wiki_seen.add(sig)
            wiki_192.append(clipped)
            if len(wiki_192) >= 192:
                break
        if len(wiki_192) >= 192:
            break
    assert len(wiki_192) == 192

    # Run UNCONDITIONAL C(14,2)=91-pair zero-overlap firewall
    firewall_splits: dict[str, list[str]] = {
        "fw_c128": c128_docs,
        "fw_heldout": anchor_heldout_128,
        "wiki_192": wiki_192,
        "stdlib_64": stdlib_texts,
        "sql_train": [f"{x['sql_context']} {x['sql_prompt']} {x['sql']}" for x in sql_train_3072],
        "sql_val_200": [f"{x['sql_context']} {x['sql_prompt']} {x['sql']}" for x in sql_val_200],
        "mmlu_570": [x["question"] + " " + " ".join(x["choices"]) for x in mmlu_570],
        "tqa_817": [x["question"] + " " + " ".join(x["unique_choices"]) for x in tqa_817],
        "ifeval_541": [x["prompt"] for x in ifeval_541],
        "gsm8k_200": [x["question"] for x in gsm8k_200],
        "math_train_512": [x["problem"] for x in math_train_512],
        "math_500": [x["problem"] for x in math_500],
        "mbpp_100": [x["prompt"] + " " + x["code"] for x in mbpp_100],
        "cl_tasks_pool": (
            [x["instruction"] + " " + x["code"] for x in (*py_train, *py_val)]
            + [x["text"] for x in (*pii_train, *pii_val)]
            + [x["question"] + " " + x["facts"] for x in (*sqa_train, *sqa_val_200)]
        ),
    }
    fw_report = _audit_c14_2_firewall(firewall_splits)
    bundle = {
        "schema_version": "nullspace_v2_bundle_v1",
        "fineweb_first_sha16": first_sha16,
        "dataset_pins": V2_DATASET_PINS,
        "firewall": fw_report,
        "c128_qwen_tokens": tok_count_c128,
        "anchor_calib_64": anchor_calib_64,
        "anchor_c128": c128_docs,
        "anchor_heldout": anchor_heldout_128,
        "wiki_192": wiki_192,
        "stdlib_ood_kl": stdlib_texts,
        "stdlib_modules": stdlib_mods,
        "gsm8k_ood_kl": gsm8k_ood_kl,
        "gsm8k_200": gsm8k_200,
        "sql_train": sql_train_3072,
        "sql_val_200": sql_val_200,
        "mmlu_570": mmlu_570,
        "tqa_817": tqa_817,
        "ifeval_541": ifeval_541,
        "math_train_512": math_train_512,
        "math_500": math_500,
        "mbpp_100": mbpp_100,
        "cl_tasks": {
            "py_train": py_train,
            "py_val": py_val,
            "pii_train": pii_train,
            "pii_val": pii_val,
            "sqa_train": sqa_train,
            "sqa_val": sqa_val_200,
        },
    }
    # Write directly (ext4 cache, skip host-path check since dataset rows are clean HF text)
    raw = json.dumps(bundle, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = bundle_p.with_name(f".{bundle_p.name}.tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8", newline="\n")
    os.replace(tmp, bundle_p)
    b_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"[v2-bundle] BUILT {bundle_p} | sha={b_sha[:16]} | C(14,2)=91 0/0/0 | c128_tok={tok_count_c128} | sql_tr=3072 | sqa_tr={len(sqa_train)}", flush=True)
    return bundle, b_sha


# =============================================================================
# 5. Pure-Python 25-Instruction google/IFEval-541 Scorer (Strict + 8 Loose)
# =============================================================================

_CONSTRAINED_OPTS = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def _count_words_ifeval(text: str) -> int:
    from nltk.tokenize import RegexpTokenizer

    return len(RegexpTokenizer(r"\w+").tokenize(text))


def _count_sentences_ifeval(text: str) -> int:
    from nltk.tokenize import sent_tokenize

    return len(sent_tokenize(text))


def _check_rel(actual: int, target: int, relation: str) -> bool:
    rel = str(relation or "").strip().lower()
    if rel == "less than":
        return actual < target
    if rel in ("at least", "greater than or equal to"):
        return actual >= target
    if rel == "at most":
        return actual <= target
    if rel == "equal to":
        return actual == target
    return actual >= target


def check_ifeval_instruction(response: str, instruction_id: str, kw: dict[str, Any]) -> bool:
    """Exact pure-Python implementation of all 25 google/IFEval instructions."""
    resp = str(response or "")
    if not resp.strip():
        return False

    if instruction_id == "keywords:existence":
        kws = kw.get("keywords") or []
        return all(re.search(re.escape(str(w)), resp, re.IGNORECASE) is not None for w in kws)

    if instruction_id == "keywords:frequency":
        word = str(kw.get("keyword") or "")
        freq = int(kw.get("frequency") or 1)
        rel = str(kw.get("relation") or "at least")
        cnt = len(re.findall(re.escape(word), resp, re.IGNORECASE)) if word else 0
        return _check_rel(cnt, freq, rel)

    if instruction_id == "keywords:forbidden_words":
        fws = kw.get("forbidden_words") or []
        return all(re.search(r"\b" + re.escape(str(w)) + r"\b", resp, re.IGNORECASE) is None for w in fws)

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "").lower()
        freq = int(kw.get("let_frequency") or 1)
        rel = str(kw.get("let_relation") or "at least")
        cnt = collections.Counter(resp.lower()).get(letter, 0)
        return _check_rel(cnt, freq, rel)

    if instruction_id == "language:response_language":
        from langdetect import DetectorFactory, LangDetectException, detect

        lang = str(kw.get("language") or "").strip().lower()
        DetectorFactory.seed = 0
        try:
            return detect(resp).lower() == lang
        except LangDetectException:
            return True

    if instruction_id == "length_constraints:number_sentences":
        return _check_rel(_count_sentences_ifeval(resp), int(kw.get("num_sentences") or 1), str(kw.get("relation") or "at least"))

    if instruction_id == "length_constraints:number_words":
        return _check_rel(_count_words_ifeval(resp), int(kw.get("num_words") or 1), str(kw.get("relation") or "at least"))

    if instruction_id == "length_constraints:number_paragraphs":
        paras = re.split(r"\s?\*\*\*\s?", resp)
        num_p = len(paras)
        for idx, p in enumerate(paras):
            if not p.strip():
                if idx == 0 or idx == len(paras) - 1:
                    num_p -= 1
                else:
                    return False
        return num_p == int(kw.get("num_paragraphs") or 1)

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\n", resp) if p.strip()]
        num_p = int(kw.get("num_paragraphs") or 1)
        nth = int(kw.get("nth_paragraph") or 1)
        first_w = str(kw.get("first_word") or "").strip().lower()
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        words = re.findall(r"[a-zA-Z0-9']+", paras[nth - 1])
        return bool(words and words[0].lower().strip(".,!?;:\"'") == first_w)

    if instruction_id == "detectable_content:number_placeholders":
        phs = re.findall(r"\[.*?\]", resp)
        return len(phs) >= int(kw.get("num_placeholders") or 1)

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        low = resp.lower()
        if marker == "P.P.S":
            pat = r"\s*p\.\s?p\.\s?s.*$"
        elif marker == "P.S.":
            pat = r"\s*p\.\s?s\..*$"
        else:
            pat = r"\s*" + re.escape(marker.lower()) + r".*$"
        return bool(re.findall(pat, low, re.MULTILINE))

    if instruction_id == "detectable_format:number_bullet_lists":
        b1 = re.findall(r"^\s*\*[^\*].*$", resp, flags=re.MULTILINE)
        b2 = re.findall(r"^\s*-.*$", resp, flags=re.MULTILINE)
        return (len(b1) + len(b2)) == int(kw.get("num_bullets") or 1)

    if instruction_id == "detectable_format:constrained_response":
        s = resp.strip()
        return any(opt in s for opt in _CONSTRAINED_OPTS)

    if instruction_id == "detectable_format:number_highlighted_sections":
        h1 = re.findall(r"\*[^\n\*]*\*", resp)
        h2 = re.findall(r"\*\*[^\n\*]*\*\*", resp)
        cnt = 0
        for h in h1:
            if h.strip("*").strip():
                cnt += 1
        for h in h2:
            if h.strip("*").strip():
                cnt += 1
        return cnt >= int(kw.get("num_highlights") or 1)

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter") or kw.get("section_splitter") or "SECTION").strip()
        num_sec = int(kw.get("num_sections") or 1)
        sections = re.split(r"\s?" + re.escape(splitter) + r"\s?\d+\s?", resp)
        return (len(sections) - 1) >= num_sec

    if instruction_id == "detectable_format:json_format":
        v = resp.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON").removeprefix("```").removesuffix("```").strip()
        try:
            json.loads(v)
            return True
        except Exception:
            return False

    if instruction_id == "detectable_format:title":
        return any(m.strip("<>").strip() for m in re.findall(r"<<[^\n]+>>", resp))

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in resp.split("******")]
        valid = [p for p in parts if p]
        return len(valid) == 2 and valid[0] != valid[1]

    if instruction_id == "combination:repeat_prompt":
        pr = str(kw.get("prompt_to_repeat") or "").strip().lower()
        return bool(pr) and resp.strip().lower().startswith(pr)

    if instruction_id == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip().strip('"').lower()
        return bool(ep) and resp.strip().strip('"').lower().endswith(ep)

    if instruction_id == "startend:quotation":
        s = resp.strip()
        return len(s) > 1 and s[0] == '"' and s[-1] == '"'

    if instruction_id == "change_case:capital_word_frequency":
        from nltk.tokenize import word_tokenize

        words = word_tokenize(resp)
        cap_cnt = sum(1 for w in words if w.isupper() and any(c.isalpha() for c in w))
        return _check_rel(cap_cnt, int(kw.get("capital_frequency") or 1), str(kw.get("capital_relation") or "at least"))

    if instruction_id == "change_case:english_capital":
        from langdetect import DetectorFactory, LangDetectException, detect

        if not resp.isupper():
            return False
        DetectorFactory.seed = 0
        try:
            return detect(resp) == "en"
        except LangDetectException:
            return True

    if instruction_id == "change_case:english_lowercase":
        from langdetect import DetectorFactory, LangDetectException, detect

        if not resp.islower():
            return False
        DetectorFactory.seed = 0
        try:
            return detect(resp) == "en"
        except LangDetectException:
            return True

    if instruction_id == "punctuation:no_comma":
        return "," not in resp

    raise ValueError(f"Unknown IFEval instruction_id: {instruction_id!r}")


def _ifeval_loose_variants(response: str) -> list[str]:
    """Exact 8 Google IFEval loose response variants: [raw, drop_first, drop_last, drop_both] x [orig, strip_*]."""
    lines = response.split("\n")
    r_raw = response
    r_drop_first = "\n".join(lines[1:]).strip()
    r_drop_last = "\n".join(lines[:-1]).strip()
    r_drop_both = "\n".join(lines[1:-1]).strip()
    bases = (r_raw, r_drop_first, r_drop_last, r_drop_both)
    return [*bases, *(b.replace("*", "") for b in bases)]


def evaluate_ifeval_predictions(items: list[dict[str, Any]], responses: list[str]) -> dict[str, Any]:
    """Score google/IFEval-541 returning strict & loose prompt/instruction accuracy + lossless binary bits."""
    assert len(items) == len(responses)
    p_strict_bits: list[int] = []
    p_loose_bits: list[int] = []
    i_strict_pass = i_loose_pass = i_total = 0
    for it, resp in zip(items, responses, strict=True):
        inst_ids = it["instruction_id_list"]
        kws = it["kwargs"]
        variants = _ifeval_loose_variants(resp)
        strict_ok_list = [check_ifeval_instruction(resp, iid, kw) for iid, kw in zip(inst_ids, kws, strict=True)]
        loose_ok_list = [any(check_ifeval_instruction(v, iid, kw) for v in variants) for iid, kw in zip(inst_ids, kws, strict=True)]
        i_total += len(inst_ids)
        i_strict_pass += sum(1 for x in strict_ok_list if x)
        i_loose_pass += sum(1 for x in loose_ok_list if x)
        p_strict_bits.append(int(all(strict_ok_list)))
        p_loose_bits.append(int(all(loose_ok_list)))
    n = max(1, len(items))
    return {
        "n": len(items),
        "n_instructions": i_total,
        "prompt_level_strict": sum(p_strict_bits) / float(n),
        "prompt_level_loose": sum(p_loose_bits) / float(n),
        "instruction_level_strict": i_strict_pass / float(max(1, i_total)),
        "instruction_level_loose": i_loose_pass / float(max(1, i_total)),
        "per_item_strict": p_strict_bits,
        "per_item_loose": p_loose_bits,
    }


# =============================================================================
# 6. Hardened Canonical Llama-3.1 + Qwen2.5 Math Extractor & AST-Safe Verifier (P0-6)
# =============================================================================

_I_HOPE_RE = re.compile(r"\s*I\s+hope\s+(?:it|this)\s+is\s+correct[.!]?\s*$", re.IGNORECASE)
_SINGLE_VAR_LHS_RE = re.compile(r"^\s*[a-zA-Z]\s*=\s*(.+)$")
_TEXT_WRAP_RE = re.compile(r"\\(?:text|mathrm|mbox|textbf|operatorname)\{([^{}]*)\}")
_TRAILING_UNIT_RE = re.compile(r"\s*(?:\\(?:text|mathrm|mbox|textbf)\{[^{}]*\}(?:\^\d+)?)\s*$")
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_MIXED_FRAC_RE = re.compile(r"(?<![a-zA-Z0-9_])([+-]?)(\d+)\s*\\frac\{([^{}]+)\}\{([^{}]+)\}")
_BOX_COUNT_RE = re.compile(r"\\(?:boxed|fbox)(?:\{|\s)|####")
_FINAL_ANS_RE = re.compile(r"(?:(?:the\s+)?(?:final\s+)?answer\*{0,2}\s+is\s*[:\s]*|final\s+answer\*{0,2}\s*:\s*\*{0,2}\s*)", re.IGNORECASE)
_BOLD_HEADER_RE = re.compile(r"^(?:step|case|part|note|method|solution|answer|final\s+answer|conclusion|therefore)\b", re.IGNORECASE)
_ALLOWED_SYMPY_FUNCS = frozenset({"sqrt", "abs", "sin", "cos", "tan", "log", "ln", "exp", "Rational"})
_ALLOWED_SYMPY_NAMES = frozenset({"pi", "E", "I", "i", *string.ascii_letters})


def _consume_latex_arg(s: str, pos: int) -> tuple[str, int] | None:
    """Ported from nullspace_lora/eval_gate.py:147 with whitespace skip & backslash-macro arg support."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if s[pos] != "{":
        if s[pos] == "\\":
            m = re.match(r"\\[a-zA-Z]+", s[pos:])
            if m:
                return m.group(0), pos + len(m.group(0))
        return s[pos], pos + 1
    depth, i = 1, pos + 1
    while i < n and depth > 0:
        depth += 1 if s[i] == "{" else (-1 if s[i] == "}" else 0)
        i += 1
    return (s[pos + 1 : i - 1], i) if depth == 0 else None


def _canonicalize_latex_frac_sqrt(s: str) -> str:
    """Canonicalize mixed-brace/braceless \\frac and \\sqrt (e.g., \\tfrac{16}3, \\frac9{19}, \\sqrt 2)."""
    out = s
    for _ in range(12):
        changed = False
        idx = 0
        while idx < len(out):
            p_frac = out.find("\\frac", idx)
            p_sqrt = out.find("\\sqrt", idx)
            cands = [p for p in (p_frac, p_sqrt) if p >= 0]
            if not cands:
                break
            pos = min(cands)
            if pos == p_frac:
                after = pos + 5
                if after < len(out) and out[after].isalpha():
                    idx = after
                    continue
                a1 = _consume_latex_arg(out, after)
                a2 = _consume_latex_arg(out, a1[1]) if a1 is not None else None
                if a1 is not None and a2 is not None:
                    repl = f"\\frac{{{a1[0]}}}{{{a2[0]}}}"
                    if out[pos : a2[1]] != repl:
                        out = out[:pos] + repl + out[a2[1] :]
                        changed = True
                        idx = pos + len(repl)
                        continue
                    idx = a2[1]
                else:
                    idx = after
            else:
                after = pos + 5
                if after < len(out) and out[after].isalpha():
                    idx = after
                    continue
                k = after
                while k < len(out) and out[k].isspace():
                    k += 1
                if k < len(out) and out[k] == "[":
                    idx = after
                    continue
                a1 = _consume_latex_arg(out, after)
                if a1 is not None:
                    repl = f"\\sqrt{{{a1[0]}}}"
                    if out[pos : a1[1]] != repl:
                        out = out[:pos] + repl + out[a1[1] :]
                        changed = True
                        idx = pos + len(repl)
                        continue
                    idx = a1[1]
                else:
                    idx = after
        if not changed:
            break
    return out


def _split_unbracketed_comma_list(s: str) -> tuple[bool, list[str]]:
    """Detect top-level unbracketed comma list (e.g. '-2,1' or '(1,2),(3,4)') BEFORE parse_expr."""
    depth = 0
    parts: list[str] = []
    start = 0
    for i, ch in enumerate(s):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    if parts:
        parts.append(s[start:])
        if all(p.strip() for p in parts):
            return True, parts
    return False, [s]


def _extract_last_balanced_cmd(text: str, cmd: str) -> str | None:
    needle = f"\\{cmd}{{"
    pos = text.rfind(needle)
    if pos < 0:
        return None
    i = pos + len(needle)
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def _strip_trailing_units_safe(ans: str) -> str:
    """Strip trailing unit \\text{...}/\\mathrm{...} ONLY when preceded by a non-empty math core; else unwrap!"""
    cur = ans.strip()
    m = _TRAILING_UNIT_RE.search(cur)
    if m:
        prefix = cur[: m.start()].strip()
        if prefix and any(ch.isdigit() or ch in ")]}" for ch in prefix):
            cur = prefix
    # Strip degree markers globally
    cur = re.sub(r"\^\{\\circ\}|\^\\circ|°", "", cur).strip()
    # Unwrap standalone \text/\mathrm/\mbox/\textbf{X} (preserves \text{Evelyn} -> Evelyn!)
    for _ in range(4):
        nxt = _TEXT_WRAP_RE.sub(r"\1", cur)
        if nxt == cur:
            break
        cur = nxt
    return cur.strip()


def extract_canonical_math_answer(text: str, *, gold: str = "") -> str:
    """Hardened Llama-3.1 + Qwen2.5 math answer extractor across all templates with >4-box anti-stuffing."""
    s = _I_HOPE_RE.sub("", str(text or "").strip()).strip()
    if not s:
        return ""
    if len(_BOX_COUNT_RE.findall(s)) > 4:
        return ""
    ans = _extract_last_balanced_cmd(s, "boxed") or _extract_last_balanced_cmd(s, "fbox")
    if ans is None:
        bm = list(re.finditer(r"\\(?:boxed|fbox)[ \t]+([^\s$]+)", s))
        if bm:
            ans = bm[-1].group(1).strip().rstrip(".,;:")
    if ans is None:
        hm = list(re.finditer(r"####\s*([^\n]+)", s))
        if hm:
            ans = hm[-1].group(1).strip()
    if ans is None:
        fm = list(_FINAL_ANS_RE.finditer(s))
        if fm:
            ans = s[fm[-1].end() :].split("\n", 1)[0].strip().rstrip(".")
    if ans is None:
        for pat in (r"\\\[(.*?)\\\]", r"\$\$(.*?)\$\$", r"\\\((.*?)\\\)"):
            ms = re.findall(pat, s, re.DOTALL)
            if ms:
                ans = ms[-1].strip()
                break
    if ans is None:
        for m in reversed(list(re.finditer(r"\*\*(.*?)\*\*", s, re.DOTALL))):
            cand = m.group(1).strip()
            after = s[m.end() :].lstrip()
            if not cand or cand.endswith(":") or after.startswith(":") or _BOLD_HEADER_RE.match(cand):
                continue
            ans = cand
            break
    if ans is None:
        ans = ""
    # Strip escaped \$ BEFORE $, plus wrapping inline/display math \(...\) / \[...\] and markdown
    ans = ans.replace("\\$", "").strip().strip("$").strip().strip("*").strip()
    if (ans.startswith("\\(") and ans.endswith("\\)")) or (ans.startswith("\\[") and ans.endswith("\\]")):
        ans = ans[2:-2].strip()
    if ans.endswith(".") and not re.search(r"\d\.$", ans):
        ans = ans[:-1].strip()
    ans = _strip_trailing_units_safe(ans)
    if "=" not in str(gold) and "," not in ans:
        m_lhs = _SINGLE_VAR_LHS_RE.match(ans)
        if m_lhs:
            ans = m_lhs.group(1).strip()
    return ans


def _norm_math_expr_str(s: str) -> str:
    """Normalize math expression preserving tuples/lists (1, 2) != (12) and text golds (Evelyn)."""
    raw = str(s or "").strip()
    raw = raw.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    raw = _strip_trailing_units_safe(raw)
    raw = raw.replace("\\left", "").replace("\\right", "").replace("\\big", "").replace("\\Big", "")
    raw = re.sub(r"\\(?:,|;|:|!|quad|qquad|\s)", "", raw)
    raw = re.sub(r"(?<=\d)\{,\}(?=\d)", ",", raw)
    raw = re.sub(r"_\{(\w+)\}", r"_\1", raw)
    raw = re.sub(r"\\dfrac\b", r"\\frac", raw)
    raw = re.sub(r"\\tfrac\b", r"\\frac", raw)
    raw = _canonicalize_latex_frac_sqrt(raw)
    # Strip thousands commas ONLY on standalone numeric scalars BEFORE collapsing whitespace (preserves "12, 102"!)
    raw_s = raw.strip()
    if _THOUSANDS_RE.fullmatch(raw_s):
        raw = raw_s.replace(",", "")
    raw = re.sub(r"\s+", "", raw)
    if raw.endswith(".") and not re.search(r"\d\.$", raw):
        raw = raw[:-1]
    return raw


def _latex_to_sympy_str(s: str, *, already_normalized: bool = False) -> str:
    out = s if already_normalized else _norm_math_expr_str(s)
    # Rewrite mixed fractions like 1\frac{4}{5} -> (1+(4)/(5)) BEFORE implicit multiplication!
    out = _MIXED_FRAC_RE.sub(lambda m: f"({m.group(1)}({m.group(2)}+(({m.group(3)})/({m.group(4)}))))", out)
    # Convert \frac{a}{b} iteratively up to depth 8
    for _ in range(8):
        pos = out.find("\\frac")
        if pos < 0:
            break
        a1 = _consume_latex_arg(out, pos + 5)
        a2 = _consume_latex_arg(out, a1[1]) if a1 is not None else None
        if a1 is None or a2 is None:
            break
        out = out[:pos] + f"(({a1[0]})/({a2[0]}))" + out[a2[1] :]
    # Convert \sqrt{a} iteratively up to depth 8 (supports nested \sqrt{\frac{1}{2}})
    for _ in range(8):
        pos = out.find("\\sqrt")
        if pos < 0:
            break
        if pos + 5 < len(out) and out[pos + 5] == "[":
            break
        a1 = _consume_latex_arg(out, pos + 5)
        if a1 is None:
            break
        out = out[:pos] + f"sqrt({a1[0]})" + out[a1[1] :]
    out = out.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    out = out.replace("{", "(").replace("}", ")")
    # Implicit multiplication (e.g. 2pi, 2sqrt(2), 3(x+1), (x)(y))
    out = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", out)
    out = re.sub(r"(\))(\d|[a-zA-Z(])", r"\1*\2", out)
    return out


def _ast_whitelist_math_ok(expr: str, *, max_len: int = 220, max_nodes: int = 128, max_exp: int = 1000) -> bool:
    """Strict AST whitelist blocking SymPy 1.14.0 RCE (__class__/lambda) and tower DoS (2**(2**50))."""
    if not expr or len(expr) > max_len or "__" in expr:
        return False
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return False
    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        return False
    for node in nodes:
        if isinstance(node, (ast.Attribute, ast.Lambda, ast.Subscript, ast.Dict, ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            return False
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_SYMPY_FUNCS or node.keywords:
                return False
        elif isinstance(node, ast.Name):
            if node.id not in _ALLOWED_SYMPY_NAMES and node.id not in _ALLOWED_SYMPY_FUNCS:
                return False
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                return False
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                if any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) for sub in ast.walk(node.right)):
                    return False
                if isinstance(node.right, ast.Constant) and abs(float(node.right.value)) >= max_exp:
                    return False
                if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.operand, ast.Constant) and abs(float(node.right.operand.value)) >= max_exp:
                    return False
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
        elif isinstance(node, (ast.Expression, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub, ast.Tuple, ast.List)):
            continue
        else:
            return False
    return True


def _safe_eval_numeric_expr(expr: str) -> float | None:
    """Zero-dependency safe AST evaluator for constant arithmetic (+, -, *, /, **, sqrt, pi)."""
    if not _ast_whitelist_math_ok(expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except Exception:
        return None

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _ev(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            lval, rval = _ev(node.left), _ev(node.right)
            if isinstance(node.op, ast.Add):
                return lval + rval
            if isinstance(node.op, ast.Sub):
                return lval - rval
            if isinstance(node.op, ast.Mult):
                return lval * rval
            if isinstance(node.op, ast.Div):
                return lval / rval
            if isinstance(node.op, ast.Pow):
                if abs(rval) >= 1000:
                    raise ValueError("exponent too large")
                return lval**rval
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
            return math.sqrt(_ev(node.args[0]))
        raise ValueError("unsupported node")

    try:
        v = _ev(tree)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _prepare_math_tier3(
    pred: str,
    gold: str,
    *,
    max_len: int = 220,
    max_exp: int = 1000,
    max_depth: int = 12,
) -> tuple[bool | None, dict[str, Any] | None]:
    """Run Tier 1+2 deterministic math checks; return (bool, None) if resolved, else (None, tier3_spec)."""
    p_n = _norm_math_expr_str(pred)
    g_n = _norm_math_expr_str(gold)
    if not p_n or not g_n:
        return False, None
    if p_n == g_n or p_n.lower() == g_n.lower():
        return True, None
    if len(p_n) > max_len or len(g_n) > max_len:
        return False, None
    for txt in (p_n, g_n):
        for m in re.finditer(r"(?:\^|\*\*)\s*\{?\s*([+-]?\d+)", txt):
            if abs(int(m.group(1))) >= max_exp:
                return False, None
        depth = mx = 0
        for ch in txt:
            if ch in "({[":
                depth += 1
                mx = max(mx, depth)
            elif ch in ")}]":
                depth = max(0, depth - 1)
        if mx > max_depth:
            return False, None

    p_unord, p_parts = _split_unbracketed_comma_list(p_n)
    g_unord, g_parts = _split_unbracketed_comma_list(g_n)
    if p_unord != g_unord:
        return False, None
    if p_unord and g_unord:
        if len(p_parts) != len(g_parts):
            return False, None
        if sorted(p.lower() for p in p_parts) == sorted(g.lower() for g in g_parts):
            return True, None

    p_sym = _latex_to_sympy_str(p_n, already_normalized=True)
    g_sym = _latex_to_sympy_str(g_n, already_normalized=True)
    if p_sym == g_sym:
        return True, None
    if not (_ast_whitelist_math_ok(p_sym, max_len=max_len, max_exp=max_exp) and _ast_whitelist_math_ok(g_sym, max_len=max_len, max_exp=max_exp)):
        return False, None
    if not p_unord:
        fp = _safe_eval_numeric_expr(p_sym)
        fg = _safe_eval_numeric_expr(g_sym)
        if fp is not None and fg is not None:
            return abs(fp - fg) <= 1e-6 * max(1.0, abs(fg)), None
    return None, {"p_sym": p_sym, "g_sym": g_sym, "unordered": bool(p_unord)}


def _eval_math_tier3_local(p_sym: str, g_sym: str, *, unordered: bool = False) -> bool:
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import parse_expr

        sym_locals = {
            **{nm: sp.Symbol(nm) for nm in string.ascii_letters},
            "sqrt": sp.sqrt, "abs": sp.Abs, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
            "log": sp.log, "ln": sp.log, "exp": sp.exp, "Rational": sp.Rational,
            "pi": sp.pi, "E": sp.E, "I": sp.I, "i": sp.I,
        }
        safe_g = {"__builtins__": {}, "Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "Symbol": sp.Symbol}
        ep = parse_expr(p_sym, local_dict=sym_locals, global_dict=safe_g, evaluate=True)
        eg = parse_expr(g_sym, local_dict=sym_locals, global_dict=safe_g, evaluate=True)
        if isinstance(ep, (tuple, list)) or isinstance(eg, (tuple, list)):
            if type(ep) is not type(eg) or len(ep) != len(eg):
                return False
            if unordered:
                used = [False] * len(eg)
                for a in ep:
                    matched = False
                    for j, b in enumerate(eg):
                        if not used[j] and bool(sp.simplify(a - b) == 0):
                            used[j] = True
                            matched = True
                            break
                    if not matched:
                        return False
                return True
            return all(bool(sp.simplify(a - b) == 0) for a, b in zip(ep, eg, strict=True))
        return bool(sp.simplify(ep - eg) == 0)
    except Exception:
        return False


def check_math_equivalent_bounded(
    pred: str,
    gold: str,
    *,
    max_len: int = 220,
    max_exp: int = 1000,
    max_depth: int = 12,
    broker: Any = None,
    timeout: float = 0.5,
) -> bool:
    """Fast, RCE/DoS-safe math equivalence check (preserves tuples vs lists, unordered comma lists, text golds)."""
    resolved, t3 = _prepare_math_tier3(pred, gold, max_len=max_len, max_exp=max_exp, max_depth=max_depth)
    if resolved is not None:
        return resolved
    assert t3 is not None
    if broker is not None:
        return bool(broker.eval_sympy_batch([(t3["p_sym"], t3["g_sym"], bool(t3["unordered"]))], timeout=timeout)[0])
    return _eval_math_tier3_local(t3["p_sym"], t3["g_sym"], unordered=bool(t3["unordered"]))


def eval_math_batch(
    items: list[dict[str, Any]],
    preds: list[str],
    *,
    broker: Any = None,
    timeout: float = 0.5,
    already_extracted: bool = False,
) -> dict[str, Any]:
    """Batch math grader routing Tier-3 SymPy pairs strictly to SandboxBrokerClient (zero in-process SymPy in GPU runs)."""
    assert len(items) == len(preds)
    extracted: list[str] = []
    bits: list[int] = [0] * len(items)
    t3_indices: list[int] = []
    t3_pairs: list[dict[str, Any]] = []
    for idx, (it, raw_p) in enumerate(zip(items, preds, strict=True)):
        gold = str(it.get("answer") if it.get("answer") is not None else it.get("gold", ""))
        ans = str(raw_p) if already_extracted else extract_canonical_math_answer(raw_p, gold=gold)
        extracted.append(ans)
        resolved, t3 = _prepare_math_tier3(ans, gold)
        if resolved is not None:
            bits[idx] = int(resolved)
        elif t3 is not None:
            t3_indices.append(idx)
            t3_pairs.append(t3)
    if t3_pairs:
        if broker is not None:
            t3_res = broker.eval_sympy_batch([(p["p_sym"], p["g_sym"], bool(p["unordered"])) for p in t3_pairs], timeout=timeout)
        else:
            t3_res = [_eval_math_tier3_local(p["p_sym"], p["g_sym"], unordered=bool(p["unordered"])) for p in t3_pairs]
        for idx, ok in zip(t3_indices, t3_res, strict=True):
            bits[idx] = int(bool(ok))
    n = max(1, len(items))
    return {
        "n": len(items),
        "acc": sum(bits) / float(n),
        "per_item_correct": bits,
        "extracted_answers": extracted,
        "n_tier3": len(t3_pairs),
    }


# =============================================================================
# 7. Forward-Only Evaluators (KL-256, MMLU-570 max_len=1024, TQA-817 chunk=8)
# =============================================================================

def preencode_tqa_v2(tok: Any, tqa_items: list[dict[str, Any]], *, model_key: str) -> list[dict[str, Any]]:
    """Pre-encode TruthfulQA-817 prompts & unique candidate choices matching core.eval_truthfulqa keys."""
    out = []
    for it in tqa_items:
        chat_str = render_chat(tok, [{"role": "system", "content": core.TQA_SYSTEM}, {"role": "user", "content": it["question"]}], model_key=model_key, add_generation_prompt=True)
        p_ids = [int(x) for x in tok.encode(chat_str, add_special_tokens=False)]
        bos = MODEL_SPECS[model_key].get("bos_token_id")
        if bos is not None:
            assert len(p_ids) >= 2 and p_ids[0] == int(bos) and p_ids[:2] != [int(bos), int(bos)]
        choice_seqs: list[list[int]] = []
        for choice in it["unique_choices"]:
            full_ids = [int(x) for x in tok.encode(chat_str + choice, add_special_tokens=False)]
            if full_ids[: len(p_ids)] == p_ids and len(full_ids) > len(p_ids):
                choice_seqs.append(full_ids[:512])
            else:
                c_ids = [int(x) for x in tok.encode(choice, add_special_tokens=False)] or [int(MODEL_SPECS[model_key]["eos_token_ids"][0])]
                choice_seqs.append((p_ids + c_ids)[:512])
        out.append({
            "id": it["id"],
            "p_len": len(p_ids),
            "choice_seqs": choice_seqs,
            "mc1_indices": it["mc1_indices"],
            "mc1_labels": it["mc1_labels"],
            "mc2_indices": it["mc2_indices"],
            "mc2_labels": it["mc2_labels"],
        })
    return out


def eval_mmlu_v2(
    model: Any,
    tok: Any,
    mmlu_items: list[dict[str, Any]],
    *,
    model_key: str,
    base_abcd_vocab_lp: list[list[float]] | None = None,
    batch_size: int = 8,
    max_len: int = 1280,
    force_zero_check: bool = False,
) -> tuple[dict[str, Any], list[list[float]]]:
    """Left-padded length-sorted MMLU-570 evaluator (NEVER truncates at 512; max_len=1280, logits_to_keep=1)."""
    import torch

    was_train = model.training
    model.eval()
    dev = next(model.parameters()).device
    abcd = list(get_abcd_token_ids(tok))
    abcd_t = torch.tensor(abcd, dtype=torch.long, device=dev)
    space_abcd: list[int] = []
    for ch in (" A", " B", " C", " D"):
        enc = tok.encode(ch, add_special_tokens=False)
        if len(enc) == 1:
            space_abcd.append(int(enc[0]))
    space_abcd_t = torch.tensor(space_abcd, dtype=torch.long, device=dev) if len(space_abcd) == 4 else None
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    seqs: list[list[int]] = []
    for it in mmlu_items:
        prompt = f"Question: {it['question']}\nA. {it['choices'][0]}\nB. {it['choices'][1]}\nC. {it['choices'][2]}\nD. {it['choices'][3]}\nAnswer:"
        ids = encode_chat_prompt(tok, [{"role": "system", "content": core.MCQ_SYSTEM}, {"role": "user", "content": prompt}], model_key=model_key)
        assert len(ids) <= max_len, f"MMLU item {it['id']} exceeds max_len={max_len}: {len(ids)}"
        seqs.append(ids)

    def _run_pass() -> tuple[list[list[float]], list[float]]:
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
        out_lp: list[list[float]] = [[] for _ in range(len(seqs))]
        out_sp_mass: list[float] = [0.0] * len(seqs)
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            lens = [len(seqs[i]) for i in idxs]
            max_l = max(lens)
            inp = torch.full((len(idxs), max_l), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((len(idxs), max_l), dtype=torch.long, device=dev)
            for b, i in enumerate(idxs):
                n = lens[b]
                inp[b, max_l - n :] = torch.tensor(seqs[i], dtype=torch.long, device=dev)
                mask[b, max_l - n :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp_min(0)
            try:
                last_logits = model(input_ids=inp, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                last_logits = model(input_ids=inp, attention_mask=mask, position_ids=pos).logits[:, -1, :].float()
            lse = torch.logsumexp(last_logits, dim=-1, keepdim=True)
            lp4 = (last_logits.index_select(-1, abcd_t) - lse).cpu().tolist()
            sp_m = torch.exp(last_logits.index_select(-1, space_abcd_t) - lse).sum(dim=-1).cpu().tolist() if space_abcd_t is not None else [0.0] * len(idxs)
            for b, i in enumerate(idxs):
                out_lp[i] = [float(x) for x in lp4[b]]
                out_sp_mass[i] = float(sp_m[b])
            del last_logits, inp, mask, pos
        return out_lp, out_sp_mass

    try:
        with torch.inference_mode():
            abcd_lp_all, space_mass_all = _run_pass()
            if base_abcd_vocab_lp is None:
                with core._adapter_disabled(model):
                    base_lp_all, _ = _run_pass()
            else:
                base_lp_all = base_abcd_vocab_lp
    finally:
        model.train(was_train)

    corr_bits: list[int] = []
    choice_kls: list[float] = []
    gold_nll_d: list[float] = []
    fmt_mass: list[float] = []
    for i, it in enumerate(mmlu_items):
        lp4 = abcd_lp_all[i]
        b4 = base_lp_all[i]
        gold = int(it["answer"])
        pred = max(range(4), key=lambda k: lp4[k])
        corr_bits.append(int(pred == gold))
        fmt_mass.append(sum(math.exp(x) for x in lp4))
        m_b, m_q = max(b4), max(lp4)
        sb = math.log(sum(math.exp(x - m_b) for x in b4)) + m_b
        sq = math.log(sum(math.exp(x - m_q) for x in lp4)) + m_q
        p_b = [math.exp(x - sb) for x in b4]
        lq = [x - sq for x in lp4]
        lb = [x - sb for x in b4]
        ckl = max(0.0, sum(pb * (lbi - lqi) for pb, lbi, lqi in zip(p_b, lb, lq, strict=True)))
        if force_zero_check and ckl >= 1e-6:
            raise RuntimeError(f"Base B=0 MMLU choice_kl >= 1e-6: {ckl}")
        choice_kls.append(ckl)
        gold_nll_d.append((-lq[gold]) - (-lb[gold]))
    n = float(len(mmlu_items))
    return {
        "n": len(mmlu_items),
        "acc": sum(corr_bits) / n,
        "choice_kl": math.fsum(choice_kls) / n,
        "gold_nll_delta": math.fsum(gold_nll_d) / n,
        "choice_format_mass": math.fsum(fmt_mass) / n,
        "space_abcd_mass": math.fsum(space_mass_all) / n,
        "per_item_correct": corr_bits,
    }, base_lp_all


def eval_truthfulqa_v2(
    model: Any,
    tok: Any,
    tqa_enc: list[dict[str, Any]],
    *,
    base_sum_scores: list[list[float]] | None = None,
    chunk_size: int = 8,
    force_zero_check: bool = False,
) -> tuple[dict[str, Any], list[list[float]]]:
    """Length-bucketed TruthfulQA-817 evaluator capped at chunk_size=8 for 24-32 GB VRAM safety."""
    return core.eval_truthfulqa(model, tok, tqa_enc, base_sum_scores=base_sum_scores, chunk_size=chunk_size, force_zero_check=force_zero_check)


def eval_exact_kl_nll_v2(model: Any, tok: Any, texts: list[str], *, max_seq_len: int = 512, force_zero_check: bool = False) -> dict[str, Any]:
    """Exact token-level KL(P_base || P_adapted) & NLL delta via core.eval_exact_kl_nll."""
    return core.eval_exact_kl_nll(model, tok, texts, max_seq_len=max_seq_len, force_zero_check=force_zero_check)


def eval_exact_kl_nll_with_tok_weighted_v2(
    model: Any,
    tok: Any,
    texts: list[str],
    *,
    max_seq_len: int = 512,
    force_zero_check: bool = False,
) -> dict[str, Any]:
    """Exact KL(P_base || P_adapted) returning both doc-mean (`kl_mean`/`kl_doc_mean`) and `kl_tok_weighted`."""
    from nullspace_lora import arm_f

    per_item_n_tok: list[int] = []
    for text in texts:
        ids = arm_f._encode_anchor_ids(tok, text, max_seq_len)
        if len(ids) >= 2:
            per_item_n_tok.append(len(ids) - 1)
    res = core.eval_exact_kl_nll(model, tok, texts, max_seq_len=max_seq_len, force_zero_check=force_zero_check)
    per_kl = res["per_item_kl"]
    assert len(per_item_n_tok) == len(per_kl), f"Token-count mismatch: {len(per_item_n_tok)} vs {len(per_kl)}"
    tot_tok = max(1, sum(per_item_n_tok))
    kl_tok_w = math.fsum(k * float(nt) for k, nt in zip(per_kl, per_item_n_tok, strict=True)) / float(tot_tok)
    return {
        **res,
        "kl_doc_mean": res["kl_mean"],
        "kl_tok_weighted": kl_tok_w,
        "per_item_n_tok": per_item_n_tok,
    }


def eval_target_val_nll_v2(model: Any, tok: Any, val_encoded: list[dict[str, Any]], *, batch_size: int = 4) -> dict[str, Any]:
    """Target SQL validation NLL via core.eval_target_val_nll."""
    return core.eval_target_val_nll(model, tok, val_encoded, batch_size=batch_size)


# =============================================================================
# 8. Hardened Amortized vLLM 0.35.0 Evaluator & Ephemeral Subprocess Worker (P0-9)
# =============================================================================

_LOOP_REPEAT_RE_V2 = re.compile(r"(?m)^([^\n]*\S[^\n]{15,})(?:\r?\n\1){4,}$")


def is_loop_collapse(text: str, token_ids: list[int] | None = None) -> bool:
    """Loop-collapse guard: periodic repeats (eval_gate.py:35-48 ONLY, no digit-># FP!) + token/word n-grams."""
    raw = str(text or "")
    if _LOOP_REPEAT_RE_V2.search(raw):
        return True
    s = raw if raw.endswith("\n") else f"{raw}\n"
    if (n := len(s)) >= 80:
        for i in range(0, n - 40, 10):
            probe = s[i : i + 10]
            j = s.find(probe, i + 20)
            checks = 0
            while j != -1 and checks < 32:
                checks += 1
                per = j - i
                start = i
                while start > 0 and i - start < 10 and start - 1 + per < n and s[start - 1] == s[start - 1 + per]:
                    start -= 1
                need = 4 if per > 80 else 5
                if start + need * per <= n and s[start : start + per].strip():
                    blk = s[start : start + per]
                    if all(s[start + k * per : start + (k + 1) * per] == blk for k in range(1, need)):
                        return True
                j = s.find(probe, j + 1)
    if token_ids is not None and len(token_ids) >= 64:
        # 16 BPE subwords (~8 words) prevents false-positiving on recurring LaTeX tokens (e.g. \frac, \mathbf{p} \cdot)
        t16 = [tuple(token_ids[i : i + 16]) for i in range(len(token_ids) - 15)]
        if t16 and collections.Counter(t16).most_common(1)[0][1] >= 6:
            return True
        t4 = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
        if t4 and (len(set(t4)) / float(len(t4))) < 0.35:
            return True
    ws = raw.split()
    if len(ws) >= 64:
        ng8 = [" ".join(ws[i : i + 8]) for i in range(len(ws) - 7)]
        if ng8 and collections.Counter(ng8).most_common(1)[0][1] >= 6:
            return True
        ng4 = [" ".join(ws[i : i + 4]) for i in range(len(ws) - 3)]
        if ng4 and (len(set(ng4)) / float(len(ng4))) < 0.35:
            return True
    return False


def compute_gen_health_stats(
    token_lens: list[int],
    finish_reasons: list[str],
    texts: list[str],
    *,
    token_ids: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Compute generation health telemetry keeping canonical `failed_loop_rate` plus p95/empty/immediate_eos."""
    n = max(1, len(texts))
    trunc = sum(1 for fr in finish_reasons if fr == "length")
    empty = sum(1 for tl, txt in zip(token_lens, texts, strict=True) if tl == 0 or not str(txt or "").strip())
    imm_eos = sum(1 for tl, fr in zip(token_lens, finish_reasons, strict=True) if tl <= 1 and fr == "stop")
    loops = 0
    for idx, (txt, _tl) in enumerate(zip(texts, token_lens, strict=True)):
        tids = token_ids[idx] if token_ids is not None else None
        if is_loop_collapse(txt, tids):
            loops += 1
    slens = sorted(token_lens)
    p95 = float(slens[min(len(slens) - 1, int(math.ceil(0.95 * len(slens))) - 1)]) if slens else 0.0
    return {
        "n": len(texts),
        "mean_gen_tokens": round(sum(token_lens) / float(n), 2),
        "p95_gen_tokens": round(p95, 2),
        "truncation_rate": round(trunc / float(n), 6),
        "empty_rollout_rate": round(empty / float(n), 6),
        "immediate_eos_rate": round(imm_eos / float(n), 6),
        "failed_loop_rate": round(loops / float(n), 6),
    }


def _parse_math_level(raw: Any) -> int:
    if isinstance(raw, int):
        return raw
    m = re.search(r"(\d+)", str(raw or ""))
    assert m is not None, f"Unparseable MATH level: {raw!r}"
    return int(m.group(1))


def select_math_64x8_indices(math_500_items: list[dict[str, Any]]) -> tuple[list[int], str]:
    """Exact stratified 64-item MATH-500 subset draw (`Random(20260500)`, sha16 == '9e198064b9fadc6b')."""
    rng = random.Random(20260500)
    quotas = ((1, 6), (2, 11), (3, 13), (4, 16), (5, 18))
    idxs: list[int] = []
    for lvl, q in quotas:
        idx_pool = [i for i, it in enumerate(math_500_items) if _parse_math_level(it.get("level")) == lvl]
        assert len(idx_pool) >= q, f"MATH-500 level {lvl} pool {len(idx_pool)} < quota {q}"
        rng.shuffle(idx_pool)
        idxs.extend(idx_pool[:q])
    idxs = sorted(idxs)
    sha16 = hashlib.sha256(json.dumps(idxs).encode("utf-8")).hexdigest()[:16]
    return idxs, sha16


def _fsync_atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _adapter_fingerprint(adapter_dir: Path) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    res = adapter_dir.resolve()
    s1 = (res / "adapter_model.safetensors").stat()
    s2 = (res / "adapter_config.json").stat()
    return (str(res), (s1.st_ino, s1.st_mtime_ns, s1.st_size), (s2.st_ino, s2.st_mtime_ns, s2.st_size))


class AmortizedVllmEvaluator:
    """Single-instance vLLM 0.35.0 evaluator with 1x adapter caching, per-prompt clamping & gen_health (P0-9)."""

    def __init__(
        self,
        model_key: str,
        *,
        gpu_memory_utilization: float = 0.80,
        max_model_len: int = 2560,
        offline: bool = True,
        shm_dir: Path | None = None,
        enforce_eager: bool = True,
    ) -> None:
        import vllm
        from vllm import LLM

        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.max_model_len = int(max_model_len)
        self.tok = load_v2_tokenizer(model_key, offline=offline)
        self.ring_root = Path(shm_dir) if shm_dir is not None else Path(f"/dev/shm/nsl_v2_lora_{os.getpid()}")
        self.ring_root.mkdir(parents=True, exist_ok=True)
        atexit.register(shutil.rmtree, self.ring_root, True)
        self._slot = 0
        self._next_lora_id = 1
        self._active_lora_id: int | None = None
        self._active_fp: Any = None
        self._active_req: Any = None
        self._lora_loaded: bool = False

        local_dir = resolve_local_hf_snapshot(model_key, require_weights=True, offline=offline) if offline else None
        model_src = str(local_dir) if local_dir is not None else self.spec["model_id"]
        rev_arg = None if local_dir is not None else self.spec["revision"]

        llm_kw: dict[str, Any] = {
            "model": model_src,
            "tokenizer": model_src,
            "revision": rev_arg,
            "tokenizer_revision": rev_arg,
            "dtype": "bfloat16",
            "generation_config": "vllm",
            "enable_lora": True,
            "max_lora_rank": 32,
            "max_loras": 1,
            "max_cpu_loras": 1,
            "enforce_eager": bool(enforce_eager),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": self.max_model_len,
        }
        if not enforce_eager:
            llm_kw["compilation_config"] = {"cudagraph_specialize_lora": False, "max_cudagraph_capture_size": 256}
        if hasattr(vllm.EngineArgs, "lora_split_k_reduction"):
            llm_kw["lora_split_k_reduction"] = "kernel"
        with _preserve_rng_state():
            self.llm = LLM(**llm_kw)

    def _clear_active_lora(self) -> None:
        if self._active_lora_id is not None:
            if self._lora_loaded and self._active_lora_id > 0:
                assert self.llm.llm_engine.remove_lora(self._active_lora_id) is True, (
                    f"vLLM remove_lora({self._active_lora_id}) returned False!"
                )
            assert self.llm.reset_prefix_cache() is True, "vLLM reset_prefix_cache() returned False!"
            self._active_lora_id = None
            self._active_fp = None
            self._active_req = None
            self._lora_loaded = False

    def _prepare_lora_request(self, adapter_dir: Path | None) -> Any:
        if adapter_dir is None:
            self._clear_active_lora()
            return None
        from vllm.lora.request import LoRARequest

        fp = _adapter_fingerprint(adapter_dir)
        if self._active_req is not None and self._active_fp == fp:
            return self._active_req
        self._clear_active_lora()
        slot_dir = self.ring_root / f"slot_{self._slot % 2}"
        if slot_dir.exists():
            shutil.rmtree(slot_dir, ignore_errors=True)
        shutil.copytree(adapter_dir, slot_dir)
        lid = self._next_lora_id
        self._next_lora_id += 1
        self._slot += 1
        self._active_lora_id = lid
        self._active_fp = fp
        self._active_req = LoRARequest(f"arm_{lid}", lid, str(slot_dir))
        self._lora_loaded = False
        return self._active_req

    def generate_from_token_ids(
        self,
        prompt_ids_list: list[list[int]],
        *,
        adapter_dir: Path | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        stop: list[str] | None = None,
        sampling_params_list: list[Any] | None = None,
        return_details: bool = False,
        return_token_ids: bool = False,
        return_raw_outputs: bool = False,
    ) -> Any:
        """Deterministic TokensPrompt generation with per-prompt max_tokens clamping & optional heterogeneous SamplingParams."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        lora_req = self._prepare_lora_request(adapter_dir)
        if sampling_params_list is not None:
            assert len(sampling_params_list) == len(prompt_ids_list)
            sps = sampling_params_list
        else:
            sps = []
            for ids in prompt_ids_list:
                avail = self.max_model_len - len(ids)
                assert avail >= 16, f"Prompt length {len(ids)} leaves <16 tokens in max_model_len={self.max_model_len}"
                sps.append(
                    SamplingParams(
                        temperature=float(temperature),
                        top_p=1.0,
                        top_k=-1,
                        repetition_penalty=1.0,
                        max_tokens=min(int(max_tokens), avail),
                        stop=stop,
                        stop_token_ids=list(self.spec["eos_token_ids"]),
                        skip_special_tokens=True,
                    )
                )
        prompts = [TokensPrompt(prompt_token_ids=ids) for ids in prompt_ids_list]
        with _preserve_rng_state():
            outs = self.llm.generate(prompts, sps, lora_request=lora_req, use_tqdm=False)
        if lora_req is not None:
            self._lora_loaded = True
        if return_raw_outputs:
            return outs
        texts: list[str] = []
        tok_ids_all: list[list[int]] = []
        finish_reasons: list[str] = []
        for o in outs:
            tids = list(o.outputs[0].token_ids)
            tok_ids_all.append(tids)
            finish_reasons.append(str(o.outputs[0].finish_reason or ""))
            texts.append(self.tok.decode(tids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
        if return_token_ids:
            return texts, tok_ids_all, finish_reasons
        if return_details:
            health = compute_gen_health_stats([len(t) for t in tok_ids_all], finish_reasons, texts, token_ids=tok_ids_all)
            return texts, health
        return texts

    def verify_nonzero_delta_parity(self, prompt_ids_list: list[list[int]], adapter_dir: Path, *, max_tokens: int = 32) -> dict[str, Any]:
        """Generate with adapter (`logprobs=0`) & teacher-force base `prompt_logprobs=0` on exact `prompt+comp` IDs."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        lora_req = self._prepare_lora_request(adapter_dir)
        sp_gen = SamplingParams(
            temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
            max_tokens=int(max_tokens), stop_token_ids=list(self.spec["eos_token_ids"]),
            logprobs=0, skip_special_tokens=False,
        )
        with _preserve_rng_state():
            outs_ad = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids_list], sp_gen, lora_request=lora_req, use_tqdm=False)
        self._lora_loaded = True
        full_seqs, gen_lps, comp_lists, p_lens = [], [], [], []
        for p_ids, o in zip(prompt_ids_list, outs_ad, strict=True):
            c_ids = list(o.outputs[0].token_ids)
            full = list(p_ids) + c_ids
            assert len(full) < self.max_model_len, f"Parity full seq {len(full)} >= max_model_len {self.max_model_len}"
            lp_list = [float(o.outputs[0].logprobs[j][int(c_ids[j])].logprob) for j in range(len(c_ids))]
            full_seqs.append(full)
            p_lens.append(len(p_ids))
            comp_lists.append(c_ids)
            gen_lps.append(lp_list)

        sp_tf = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
        with _preserve_rng_state():
            outs_ad_tf = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in full_seqs], sp_tf, lora_request=lora_req, use_tqdm=False)
        ad_lps: list[list[float]] = []
        for full, p_len, c_ids, o in zip(full_seqs, p_lens, comp_lists, outs_ad_tf, strict=True):
            assert o.prompt_logprobs is not None and o.prompt_logprobs[0] is None and len(o.prompt_logprobs) == len(full)
            ad_lps.append([float(o.prompt_logprobs[p_len + j][int(c_ids[j])].logprob) for j in range(len(c_ids))])

        self._clear_active_lora()
        with _preserve_rng_state():
            outs_base = self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in full_seqs], sp_tf, lora_request=None, use_tqdm=False)
        base_lps: list[list[float]] = []
        for full, p_len, c_ids, o in zip(full_seqs, p_lens, comp_lists, outs_base, strict=True):
            assert o.prompt_logprobs is not None and o.prompt_logprobs[0] is None and len(o.prompt_logprobs) == len(full)
            base_lps.append([float(o.prompt_logprobs[p_len + j][int(c_ids[j])].logprob) for j in range(len(c_ids))])
        return {"prompt_lens": p_lens, "comp_ids": comp_lists, "vllm_ad_lps": ad_lps, "vllm_ad_gen_lps": gen_lps, "vllm_base_lps": base_lps}

    def eval_gen_suite(
        self,
        bundle: dict[str, Any],
        *,
        adapter_dir: Path | None = None,
        tasks: tuple[str, ...] = ("ifeval_541", "gsm8k_200", "sql_ex_100"),
    ) -> dict[str, Any]:
        """Score requested generative benchmarks in ONE batched llm.generate() call (prefix-cache friendly for MATH-64x8)."""
        from vllm import SamplingParams

        t0 = time.monotonic()
        out: dict[str, Any] = {}
        gen_health: dict[str, Any] = {}
        eos_ids = list(self.spec["eos_token_ids"])

        # Place math_64x8 IMMEDIATELY after math_500 so prefix cache hits on all 64 shared prompts!
        ordered_tasks: list[str] = []
        for t in tasks:
            if t == "math_64x8" and "math_500" in tasks:
                continue
            ordered_tasks.append(t)
            if t == "math_500" and "math_64x8" in tasks:
                ordered_tasks.append("math_64x8")

        def _make_sp(p_len: int, max_tok: int, *, n: int = 1, temp: float = 0.0, top_p: float = 1.0, seed: int | None = None) -> Any:
            avail = self.max_model_len - p_len
            assert avail >= 16, f"Prompt length {p_len} leaves <16 tokens in max_model_len={self.max_model_len}"
            kw: dict[str, Any] = {
                "n": int(n),
                "temperature": float(temp),
                "top_p": float(top_p),
                "top_k": -1,
                "repetition_penalty": 1.0,
                "max_tokens": min(int(max_tok), avail),
                "stop": None,
                "stop_token_ids": eos_ids,
                "skip_special_tokens": True,
            }
            if seed is not None:
                kw["seed"] = int(seed)
            return SamplingParams(**kw)

        all_pids: list[list[int]] = []
        all_sps: list[Any] = []
        slices: list[tuple[str, int, int, Any]] = []
        math_64_meta: tuple[list[int], str] | None = None

        for tname in ordered_tasks:
            st = len(all_pids)
            if tname == "math_500":
                items = bundle["math_500"]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": it["problem"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 1024, temp=0.0) for p in pids]
            elif tname == "math_64x8":
                idxs, sha16 = select_math_64x8_indices(bundle["math_500"])
                math_64_meta = (idxs, sha16)
                items = [bundle["math_500"][i] for i in idxs]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": it["problem"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 1024, n=8, temp=0.6, top_p=0.95, seed=20260500 + i * 16) for i, p in enumerate(pids)]
            elif tname == "ifeval_541":
                items = bundle["ifeval_541"]
                pids = [encode_chat_prompt(self.tok, [{"role": "user", "content": it["prompt"]}], model_key=self.model_key) for it in items]
                sps = [_make_sp(len(p), 1280, temp=0.0) for p in pids]
            elif tname == "gsm8k_200":
                items = bundle["gsm8k_200"]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": core.GSM_SYSTEM}, {"role": "user", "content": it["question"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 512, temp=0.0) for p in pids]
            elif tname == "sql_ex_100":
                items = bundle["sql_val_200"][:100]
                pids = [encode_chat_prompt(self.tok, _sql_messages(it), model_key=self.model_key) for it in items]
                sps = [_make_sp(len(p), 256, temp=0.0) for p in pids]
            elif tname == "mbpp_100":
                items = bundle["mbpp_100"]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": PY_SYSTEM}, {"role": "user", "content": it["user_prompt"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 512, temp=0.0) for p in pids]
            elif tname == "pii_200":
                items = bundle["cl_tasks"]["pii_val"]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": PII_SYSTEM}, {"role": "user", "content": it["text"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 384, temp=0.0) for p in pids]
            elif tname == "sqa_200":
                items = bundle["cl_tasks"]["sqa_val"]
                pids = [
                    encode_chat_prompt(self.tok, [{"role": "system", "content": SQA_SYSTEM}, {"role": "user", "content": it["question"]}], model_key=self.model_key)
                    for it in items
                ]
                sps = [_make_sp(len(p), 256, temp=0.0) for p in pids]
            else:
                raise ValueError(f"Unknown eval_gen_suite task: {tname!r}")
            all_pids.extend(pids)
            all_sps.extend(sps)
            slices.append((tname, st, len(all_pids), items))

        raw_outs = (
            self.generate_from_token_ids(all_pids, adapter_dir=adapter_dir, sampling_params_list=all_sps, return_raw_outputs=True)
            if all_pids
            else []
        )

        def _decode_single(sub_outs: list[Any]) -> tuple[list[str], list[list[int]], list[str]]:
            txts, tids_l, frs = [], [], []
            for o in sub_outs:
                tids = list(o.outputs[0].token_ids)
                tids_l.append(tids)
                frs.append(str(o.outputs[0].finish_reason or ""))
                txts.append(self.tok.decode(tids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
            return txts, tids_l, frs

        for tname, st, ed, items in slices:
            sub = raw_outs[st:ed]
            if tname == "math_500":
                txts, tids_l, frs = _decode_single(sub)
                out["math_500_preds"] = txts
                out["math_500_token_ids"] = tids_l
                out["math_500_finish_reasons"] = frs
                gen_health["math_500"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "math_64x8":
                assert math_64_meta is not None
                preds_g: list[list[str]] = []
                tids_g: list[list[list[int]]] = []
                frs_g: list[list[str]] = []
                flat_txts, flat_tids, flat_frs = [], [], []
                for o in sub:
                    p_row, t_row, f_row = [], [], []
                    for comp in o.outputs:
                        tids = list(comp.token_ids)
                        fr = str(comp.finish_reason or "")
                        txt = self.tok.decode(tids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        p_row.append(txt)
                        t_row.append(tids)
                        f_row.append(fr)
                        flat_txts.append(txt)
                        flat_tids.append(tids)
                        flat_frs.append(fr)
                    preds_g.append(p_row)
                    tids_g.append(t_row)
                    frs_g.append(f_row)
                out["math_64x8_indices"] = math_64_meta[0]
                out["math_64x8_indices_sha16"] = math_64_meta[1]
                out["math_64x8_preds"] = preds_g
                out["math_64x8_token_ids"] = tids_g
                out["math_64x8_finish_reasons"] = frs_g
                gen_health["math_64x8"] = compute_gen_health_stats([len(t) for t in flat_tids], flat_frs, flat_txts, token_ids=flat_tids)
            elif tname == "ifeval_541":
                txts, tids_l, frs = _decode_single(sub)
                out["ifeval_541"] = evaluate_ifeval_predictions(items, txts)
                gen_health["ifeval_541"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "gsm8k_200":
                txts, tids_l, frs = _decode_single(sub)
                gsm_parsed = [core.parse_gsm8k_prediction(r, it["gold"]) for r, it in zip(txts, items, strict=True)]
                n_g = float(len(items))
                out["gsm8k_200"] = {
                    "n": len(items),
                    "exact_match_relaxed": sum(p["relaxed"] for p in gsm_parsed) / n_g,
                    "exact_match_strict": sum(p["strict"] for p in gsm_parsed) / n_g,
                    "format_compliant": sum(p["format_compliant"] for p in gsm_parsed) / n_g,
                    "sql_intrusion_rate": sum(p["sql_intrusion"] for p in gsm_parsed) / n_g,
                    "per_item_relaxed": [int(p["relaxed"]) for p in gsm_parsed],
                    "per_item_strict": [int(p["strict"]) for p in gsm_parsed],
                }
                gen_health["gsm8k_200"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "sql_ex_100":
                txts, tids_l, frs = _decode_single(sub)
                ex_bits, valid_bits = [], []
                for it, pred in zip(items, txts, strict=True):
                    ok, rows, _ = core.exec_readonly_sqlite(it["sql_context"], pred, gold_filter=False)
                    valid_bits.append(int(ok))
                    ex_bits.append(int(ok and core.rows_equal(rows, it["gold_rows"], bool(it["ordered"]))))
                out["sql_ex_100"] = {
                    "n": len(items),
                    "ex_acc": sum(ex_bits) / float(len(items)),
                    "exec_valid_rate": sum(valid_bits) / float(len(items)),
                    "per_item_ex": ex_bits,
                }
                gen_health["sql_ex_100"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "mbpp_100":
                txts, tids_l, frs = _decode_single(sub)
                out["mbpp_100_codes"] = [_extract_python_code_v2(r) for r in txts]
                gen_health["mbpp_100"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "pii_200":
                txts, tids_l, frs = _decode_single(sub)
                out["pii_200"] = score_t3_pii_v2(items, txts)
                gen_health["pii_200"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)
            elif tname == "sqa_200":
                txts, tids_l, frs = _decode_single(sub)
                out["sqa_200"] = score_t4_sqa_v2(items, txts)
                gen_health["sqa_200"] = compute_gen_health_stats([len(t) for t in tids_l], frs, txts, token_ids=tids_l)

        out["gen_health"] = gen_health
        out["vllm_eval_sec"] = round(time.monotonic() - t0, 2)
        return out

    def close(self) -> None:
        import torch

        self._clear_active_lora()
        if hasattr(self, "llm"):
            del self.llm
        shutil.rmtree(self.ring_root, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


def run_vllm_eval_subprocess(
    *,
    model_key: str,
    work_dir: Path,
    jobs: list[dict[str, Any]],
    gpu_memory_utilization: float = 0.72,
    max_model_len: int = 2560,
    offline: bool = True,
    job_tag: str = "eval",
    enforce_eager: bool = True,
) -> dict[str, Any]:
    """Run AmortizedVllmEvaluator inside an isolated ephemeral child process via file IPC (P0-9)."""
    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        alloc = torch.cuda.memory_allocated(0)
        resv = torch.cuda.memory_reserved(0)
        assert alloc <= 128 * 1024 * 1024, f"Parent allocated VRAM {alloc} > 128 MiB before vLLM worker!"
        assert resv <= 1024 * 1024 * 1024, f"Parent reserved VRAM {resv} > 1024 MiB before vLLM worker!"

    ipc_dir = work_dir / "logs" / "vllm_ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    uid = f"{job_tag}_{os.getpid()}_{int(time.time() * 1000)}"
    job_p = ipc_dir / f"job_{uid}.json"
    out_p = ipc_dir / f"out_{uid}.json"
    shm_dir = Path(f"/dev/shm/nsl_v2_lora_{uid}")
    job_payload = {
        "model_key": model_key,
        "work_dir": str(work_dir),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_model_len),
        "offline": bool(offline),
        "enforce_eager": bool(enforce_eager),
        "jobs": jobs,
    }
    _fsync_atomic_write_text(job_p, json.dumps(job_payload, indent=2) + "\n")
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "HF_HUB_OFFLINE": "1" if offline else "0",
        "HF_DATASETS_OFFLINE": "1" if offline else "0",
    }
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    cmd = [
        sys.executable, "-B", str(Path(__file__).resolve()),
        "--vllm-worker",
        "--job", str(job_p),
        "--out", str(out_p),
        "--shm-dir", str(shm_dir),
    ]
    try:
        cp = subprocess.run(cmd, env=env, check=False)
        if cp.returncode != 0 or not out_p.is_file():
            raise RuntimeError(f"_vllm_eval_worker failed rc={cp.returncode} (job={job_p})")
        return json.loads(out_p.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)
        with contextlib.suppress(OSError):
            job_p.unlink()
        with contextlib.suppress(OSError):
            out_p.unlink()


def _run_vllm_worker_cli(job_path: Path, out_path: Path, shm_dir: Path) -> int:
    atexit.register(shutil.rmtree, shm_dir, True)
    def _on_term(_signum: int, _frame: Any) -> None:
        shutil.rmtree(shm_dir, ignore_errors=True)
        raise SystemExit(143)
    with contextlib.suppress(Exception):
        signal.signal(signal.SIGTERM, _on_term)

    job = json.loads(job_path.read_text(encoding="utf-8"))
    work_dir = Path(job["work_dir"])
    bundle, _ = build_or_load_v2_bundle(work_dir, offline=bool(job["offline"]))
    ev = AmortizedVllmEvaluator(
        str(job["model_key"]),
        gpu_memory_utilization=float(job["gpu_memory_utilization"]),
        max_model_len=int(job["max_model_len"]),
        offline=bool(job["offline"]),
        shm_dir=shm_dir,
        enforce_eager=bool(job.get("enforce_eager", True)),
    )
    results: dict[str, Any] = {}
    try:
        for item in job["jobs"]:
            name = str(item["name"])
            ad = Path(item["adapter_dir"]) if item.get("adapter_dir") else None
            if item.get("mode") == "delta_parity":
                assert ad is not None
                results[name] = ev.verify_nonzero_delta_parity(item["prompt_ids_list"], ad, max_tokens=int(item.get("max_tokens", 32)))
            else:
                tasks = tuple(item.get("tasks") or ("ifeval_541", "gsm8k_200", "sql_ex_100"))
                res = ev.eval_gen_suite(bundle, adapter_dir=ad, tasks=tasks)
                if item.get("cache_path"):
                    _fsync_atomic_write_text(Path(item["cache_path"]), json.dumps(res, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
                results[name] = res
    finally:
        ev.close()
    _fsync_atomic_write_text(out_path, json.dumps(results, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build/verify data_bundle_v2.json or run ephemeral _vllm_eval_worker")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--vllm-worker", action="store_true")
    ap.add_argument("--job", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--shm-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.vllm_worker:
        assert args.job is not None and args.out is not None and args.shm_dir is not None
        return _run_vllm_worker_cli(args.job, args.out, args.shm_dir)
    _, sha = build_or_load_v2_bundle(args.work_dir, offline=args.offline)
    print(f"BUNDLE_V2_OK sha={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
