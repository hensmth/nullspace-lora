#!/usr/bin/env python3
"""Paper-faithful steelman null-space & sparsity LoRA baselines (v2.0.0, zero top-level ML imports).

Implements:
- LoRA-Null-v2 (Tang et al., arXiv:2503.02659, AAAI 2026): Chunked GPU-FP64 Tier-1 + Exact FP64-xq Tier-2 + App. L717 Step-2
- OPLoRA (Xiong & Xie, arXiv:2510.13003, AAAI 2026): Adaptive Hybrid Small-Side Gram-eigh (FP64 QR re-orth + kappa>20 fallback) + Zero-Hook Form C
- LoRI-S (Zhang et al., arXiv:2504.07448, COLM 2025): Global 90.00% top-k torch.bool mask & fail-closed prev_b Stage-2 retrain
- NullSpace-LoRA (Ours) exact Proposition 2 Part B d_out-weighted step-1 arcsin leak law (extended 5-field diagnostics)
- Stripped-`.default.` atomic FP32 PEFT adapter & O-LoRA / zero-padded concat serialization for vLLM 0.35.0
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _malloc_trim() -> None:
    if sys.platform == "linux":
        with contextlib.suppress(Exception):
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def _atomic_write_json_file(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(raw, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_save_safetensors(tensors: dict[str, Any], path: Path, *, metadata: dict[str, str] | None = None) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


# =============================================================================
# 1. Exact Theoretical Proposition 2 Part B d_out-Weighted Step-1 Arcsin Law
# =============================================================================

def compute_d_out_weighted_arcsin_leak(
    projectors: Mapping[str, Any],
    d_outs: Mapping[str, int],
) -> dict[str, float]:
    """Compute exact Prop. 2 Part B d_out-weighted E_wt(P_z) + 5 extended non-uniform diagnostics."""
    import torch

    from nullspace_lora import arm_f

    norm_d_outs = {arm_f.normalize_lora_module_key(k): int(v) for k, v in d_outs.items()}
    num_weighted = 0.0
    den_weighted = 0.0
    alpha_num = 0.0
    alpha_den = 0.0
    per_mod: list[float] = []
    n_saturated_k12 = 0
    max_diag_sd = 0.0
    max_pq_op_norm = 0.0

    for k, p_t in projectors.items():
        nk = arm_f.normalize_lora_module_key(k)
        d_out = norm_d_outs.get(nk, 0)
        if d_out <= 0:
            raise KeyError(f"Missing or non-positive d_out for projector key {k!r} (normalized {nk!r})")
        p = p_t.detach().to(device="cpu", dtype=torch.float64)
        r = int(p.shape[0])
        diag = torch.diag(p)
        active = diag > 1e-12
        r_act = int(active.sum().item())
        if r_act == 0:
            continue
        p_a = p[active][:, active]
        d_a = torch.sqrt(torch.diag(p_a).clamp(min=1e-15))
        corr = (p_a / (d_a[:, None] * d_a[None, :])).clamp(-1.0, 1.0)
        p_perp_a = torch.eye(r_act, dtype=torch.float64) - p_a
        e_mod = max(0.0, (2.0 / (math.pi * float(r_act))) * float((p_perp_a * torch.arcsin(corr)).sum().item()))
        per_mod.append(e_mod)

        k_eff = float(r) - float(torch.trace(p).item())
        if k_eff >= 11.5:
            n_saturated_k12 += 1
        diag_sd = float(diag.std(unbiased=False).item())
        max_diag_sd = max(max_diag_sd, diag_sd)
        pq_norm = float(torch.linalg.norm(p @ (torch.eye(r, dtype=torch.float64) - p), ord=2).item())
        max_pq_op_norm = max(max_pq_op_norm, pq_norm)

        w = float(d_out * r_act)
        num_weighted += w * e_mod
        den_weighted += w
        alpha_num += float(d_out) * max(0.0, k_eff)
        alpha_den += float(d_out * r)

    assert len(per_mod) == len(projectors), f"Incomplete projector d_out coverage: {len(per_mod)} != {len(projectors)}"
    e_wt = num_weighted / max(den_weighted, 1e-12)
    alpha_wt = alpha_num / max(alpha_den, 1e-12)
    return {
        "energy_leak_wt": e_wt,
        "frob_leak_wt": math.sqrt(max(0.0, e_wt)),
        "mean_module_frob_leak": sum(math.sqrt(x) for x in per_mod) / max(1, len(per_mod)),
        "universal_haar_k12_r32": math.sqrt((1.0 - 2.0 / math.pi) * (12.0 / 32.0)),
        "alpha_wt": alpha_wt,
        "haar_at_alpha_wt": math.sqrt(max(0.0, (1.0 - 2.0 / math.pi) * alpha_wt)),
        "n_saturated_k12": float(n_saturated_k12),
        "max_diag_sd": max_diag_sd,
        "max_pq_op_norm": max_pq_op_norm,
    }


# =============================================================================
# 2. Stripped-`.default.` Atomic FP32 PEFT & Concat/Padded Adapter I/O
# =============================================================================

def save_stripped_peft_adapter(
    model: Any,
    out_dir: Path,
    *,
    base_model_id: str,
    r: int = 32,
    lora_alpha: int = 64,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    adapter_name: str = "default",
) -> str:
    """Atomically save FP32 PEFT LoRA adapter (file-by-file os.replace) with `.default.` stripped for vLLM 0.35.0."""
    import torch
    from peft import get_peft_model_state_dict

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_sd = get_peft_model_state_dict(model, adapter_name=adapter_name)
    clean_sd: dict[str, torch.Tensor] = {}
    tag = f".{adapter_name}."
    for k, v in raw_sd.items():
        k_clean = k.replace(tag, ".").replace(".default.", ".")
        assert ".default." not in k_clean, f"Unexpected residual .default. key: {k_clean}"
        clean_sd[k_clean] = v.detach().to(device="cpu", dtype=torch.float32).contiguous()
    st_path = out_dir / "adapter_model.safetensors"
    _atomic_save_safetensors(clean_sd, st_path)
    cfg = {
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "init_lora_weights": True,
        "lora_alpha": int(lora_alpha),
        "lora_bias": False,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(r),
        "target_modules": list(target_modules),
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    _atomic_write_json_file(out_dir / "adapter_config.json", cfg)
    return hashlib.sha256(st_path.read_bytes()).hexdigest()


def save_padded_or_concat_peft_adapter(
    model: Any,
    out_dir: Path,
    *,
    base_model_id: str,
    adapter_names: Sequence[str] | None = None,
    target_r: int = 32,
    target_alpha: int = 64,
    target_modules: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
) -> str:
    """Export multi-adapter O-LoRA (or lower-rank r<target_r) as exact single r=target_r, alpha=target_alpha vLLM adapter.

    Reads live `mod.active_adapters` & `mod.scaling[a]`, scales each B block by `s_a / s_target`,
    concatenates along rank, zero-pads if sum(r_a) < target_r, and writes atomically file-by-file.
    """
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    s_target = float(target_alpha) / float(target_r)
    clean_sd: dict[str, torch.Tensor] = {}
    n_mods = 0
    for mod_name, mod in model.named_modules():
        la = getattr(mod, "lora_A", None)
        lb = getattr(mod, "lora_B", None)
        if not (isinstance(la, torch.nn.ModuleDict) and isinstance(lb, torch.nn.ModuleDict)):
            continue
        if getattr(mod, "disable_adapters", False):
            raise RuntimeError(f"Refusing concat export while adapters are disabled on {mod_name}")
        names = list(adapter_names) if adapter_names is not None else list(getattr(mod, "active_adapters", ["default"]))
        a_blocks: list[torch.Tensor] = []
        b_blocks: list[torch.Tensor] = []
        r_sum = 0
        scaling_map = getattr(mod, "scaling", {})
        for an in names:
            if an not in la or an not in lb:
                continue
            wa = la[an].weight.detach().to(device="cpu", dtype=torch.float32)
            wb = lb[an].weight.detach().to(device="cpu", dtype=torch.float32)
            s_a = float(scaling_map[an]) if an in scaling_map else s_target
            a_blocks.append(wa)
            b_blocks.append(wb * (s_a / s_target))
            r_sum += int(wa.shape[0])
        if not a_blocks:
            continue
        assert r_sum <= int(target_r), f"Sum of adapter ranks {r_sum} > target_r={target_r} on {mod_name}"
        a_cat = torch.cat(a_blocks, dim=0)
        b_cat = torch.cat(b_blocks, dim=1)
        if r_sum < int(target_r):
            pad_r = int(target_r) - r_sum
            a_cat = torch.cat([a_cat, torch.zeros((pad_r, a_cat.shape[1]), dtype=torch.float32)], dim=0)
            b_cat = torch.cat([b_cat, torch.zeros((b_cat.shape[0], pad_r), dtype=torch.float32)], dim=1)
        prefix = mod_name if mod_name.startswith("base_model.model.") else f"base_model.model.{mod_name}"
        clean_sd[f"{prefix}.lora_A.weight"] = a_cat.contiguous()
        clean_sd[f"{prefix}.lora_B.weight"] = b_cat.contiguous()
        n_mods += 1
    assert n_mods > 0, "No LoRA modules found for padded/concat adapter export"
    st_path = out_dir / "adapter_model.safetensors"
    _atomic_save_safetensors(clean_sd, st_path)
    cfg = {
        "base_model_name_or_path": base_model_id,
        "bias": "none",
        "fan_in_fan_out": False,
        "init_lora_weights": True,
        "lora_alpha": int(target_alpha),
        "lora_bias": False,
        "lora_dropout": 0.0,
        "peft_type": "LORA",
        "r": int(target_r),
        "target_modules": list(target_modules),
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    _atomic_write_json_file(out_dir / "adapter_config.json", cfg)
    return hashlib.sha256(st_path.read_bytes()).hexdigest()


def load_stripped_peft_adapter(model: Any, adapter_dir: Path, *, adapter_name: str = "default") -> None:
    """Restore stripped FP32 PEFT LoRA weights back into a live PEFT model."""
    import torch
    from safetensors.torch import load_file

    sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    p_map = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        for k, v in sd.items():
            cand = k.replace(".lora_A.weight", f".lora_A.{adapter_name}.weight").replace(".lora_B.weight", f".lora_B.{adapter_name}.weight")
            cand_nopref = cand.removeprefix("base_model.model.")
            target_k = cand if cand in p_map else (cand_nopref if cand_nopref in p_map else (k if k in p_map else None))
            if target_k is None:
                raise KeyError(f"Adapter weight {k!r} not found in live PEFT model (adapter={adapter_name})")
            p = p_map[target_k]
            p.data.copy_(v.to(device=p.device, dtype=p.dtype))
            loaded += 1
    assert loaded == len(sd)


# =============================================================================
# 3. LoRA-Null-v2 (arXiv:2503.02659, AAAI 2026) — Fixed Steelman 2-Tier Solver
# =============================================================================

def _sign_canonicalize_cols(mat: Any) -> Any:
    import torch

    idx = mat.abs().argmax(dim=0)
    vals = mat[idx, torch.arange(mat.shape[1], device=mat.device)]
    signs = torch.where(vals < 0, -1.0, 1.0).to(dtype=mat.dtype)
    return mat * signs[None, :]


def compute_lora_null_gamma_eff(
    a0_map: Mapping[str, Any],
    kaiming_a0_norms: Mapping[str, float],
    d_outs: Mapping[str, int],
) -> float:
    """Canonical d_out-weighted rms ratio gamma_eff = sqrt(sum d_out * ||A_LN||^2 / sum d_out * ||A_K||^2)."""
    import torch

    from nullspace_lora import arm_f

    norm_k = {arm_f.normalize_lora_module_key(k): float(v) for k, v in kaiming_a0_norms.items()}
    norm_d = {arm_f.normalize_lora_module_key(k): int(v) for k, v in d_outs.items()}
    num = den = 0.0
    matched = 0
    for k, a in a0_map.items():
        nk = arm_f.normalize_lora_module_key(k)
        if nk not in norm_k or nk not in norm_d:
            continue
        matched += 1
        w = float(norm_d[nk])
        n_ln = float(torch.linalg.norm(a.detach().to(dtype=torch.float64)).item())
        num += w * (n_ln * n_ln)
        den += w * (norm_k[nk] * norm_k[nk])
    assert matched == len(a0_map) > 0, f"LoRA-Null gamma_eff key mismatch: matched={matched} vs a0_map={len(a0_map)}"
    return math.sqrt(num / max(den, 1e-30))


def solve_lora_null_tier2_wide(
    x_rows_list: Sequence[Any],
    *,
    r: int = 32,
    m_init: int = 256,
    rho_widen_tol: float = 0.03,
    stream_chunk_toks: int = 4096,
) -> tuple[Any, dict[str, float]]:
    """Tier-2 exact Eq. 4-5 solver for wide SwiGLU `down_proj` (d_in=18944/14336).

    Fixed steelman (P0-2):
    - Streams 4,096-token sub-chunks (zero full torch.cat)
    - ColNorm GPU FP32 Gram -> eigh -> keep only v_512 on CPU and free evecs_s (-1.34 GiB!)
    - GPU FP64 QR(V_m / col_rms[:, None]) -> EXACT FP64 xq = x_chunk_64 @ q_m_dev (no FP32 swamping!)
    - Widens m=256 -> m=512 ONLY when rho_null > rho_widen_tol (0.03) — never triggers on full-rank exact nullity!
    """
    import torch

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d_in = int(x_rows_list[0].shape[-1])
    n_tok = sum(int(x.shape[0]) for x in x_rows_list)

    def _iter_chunks() -> Any:
        buf: list[torch.Tensor] = []
        acc = 0
        for xc in x_rows_list:
            buf.append(xc)
            acc += int(xc.shape[0])
            if acc >= stream_chunk_toks:
                yield torch.cat(buf, dim=0) if len(buf) > 1 else buf[0]
                buf, acc = [], 0
        if buf:
            yield torch.cat(buf, dim=0) if len(buf) > 1 else buf[0]

    # Pass 1: column sum of squares in FP64 -> col_rms
    col_ss = torch.zeros(d_in, dtype=torch.float64, device=dev)
    for x_chunk in _iter_chunks():
        x64 = x_chunk.to(device=dev, dtype=torch.float64)
        col_ss += (x64 * x64).sum(dim=0)
        del x64
    col_rms = torch.sqrt((col_ss / float(max(1, n_tok))).clamp(min=1e-12))
    inv_rms_32 = (1.0 / col_rms).to(dtype=torch.float32)
    tot_sq = float(col_ss.sum().item())

    # Pass 2: ColNorm GPU FP32 Gram G_s = X_s^T X_s
    g_s = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
    for x_chunk in _iter_chunks():
        xs = x_chunk.to(device=dev, dtype=torch.float32) * inv_rms_32[None, :]
        g_s.addmm_(xs.T, xs)
        del xs
    g_s = 0.5 * (g_s + g_s.T)
    _, evecs_s = torch.linalg.eigh(g_s)
    del g_s
    m_max = min(max(m_init * 2, 512), d_in)
    v_pool_cpu64 = evecs_s[:, :m_max].to(device="cpu", dtype=torch.float64).contiguous()
    del evecs_s
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_u = None
    best_meta: dict[str, float] = {}
    m_candidates = (min(m_init, d_in),) if min(m_init, d_in) >= m_max else (min(m_init, d_in), m_max)
    for m_try in m_candidates:
        m_cur = max(r, m_try)
        # GPU FP64 QR(V_m / col_rms[:, None]) — CRITICAL: DIVISION, never multiply!
        v_m_dev = v_pool_cpu64[:, :m_cur].to(device=dev, dtype=torch.float64)
        q_m_dev, _ = torch.linalg.qr(v_m_dev / col_rms[:, None], mode="reduced")
        del v_m_dev
        # EXACT FP64 unweighted projected Gram: (X_64 @ Q_m)^T (X_64 @ Q_m)
        g_sub = torch.zeros((m_cur, m_cur), dtype=torch.float64, device=dev)
        for x_chunk in _iter_chunks():
            xq = x_chunk.to(device=dev, dtype=torch.float64).matmul(q_m_dev)
            g_sub.addmm_(xq.T, xq)
            del xq
        g_sub = 0.5 * (g_sub + g_sub.T)
        evals_sub, evecs_sub = torch.linalg.eigh(g_sub)
        u_null = _sign_canonicalize_cols((q_m_dev @ evecs_sub[:, :r]).cpu())
        leak_sq = float(evals_sub[:r].clamp(min=0.0).sum().item())
        rho_null = math.sqrt(max(0.0, leak_sq) / max(tot_sq, 1e-30))
        best_u = u_null.to(dtype=torch.float32).contiguous()
        best_meta = {"d_in": float(d_in), "n_tok": float(n_tok), "m_used": float(m_cur), "rho_null": rho_null, "leak_sq": leak_sq}
        del q_m_dev, g_sub, evals_sub, evecs_sub
        if rho_null <= float(rho_widen_tol) or m_cur >= d_in:
            break
    del v_pool_cpu64, col_ss, col_rms, inv_rms_32
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    assert best_u is not None
    return best_u, best_meta


def lora_null_step2_module_init(
    w0_weight: Any,
    u_null: Any,
    *,
    r: int = 32,
    lora_alpha: float = 64.0,
    delta_ba: Any = None,
) -> tuple[Any, dict[str, float]]:
    """Appendix L717 fast Step-2 per-module init: U', S', Qh = svd(W_eff @ U_null); (V')^T = Qh @ U_null.T.

    When `delta_ba` is passed (Ablation 3E `use_adapted_w1=True`), computes exact `(W_0 + delta_ba) @ U_null`
    in FP64 without mutating `W_0`.
    """
    import torch

    s = float(lora_alpha) / float(r)
    w0 = w0_weight.detach().to(dtype=torch.float64)
    u = u_null.detach().to(device=w0.device, dtype=torch.float64)
    m_mat = w0 @ u
    if delta_ba is not None:
        if isinstance(delta_ba, tuple):
            b_w, a_w, s_eff = delta_ba
            b64 = b_w.detach().to(device=w0.device, dtype=torch.float64)
            a64 = a_w.detach().to(device=w0.device, dtype=torch.float64)
            m_mat = m_mat + float(s_eff) * (b64 @ (a64 @ u))
            del b64, a64
        else:
            m_mat = m_mat + (delta_ba.detach().to(device=w0.device, dtype=torch.float64) @ u)
    u_p, s_p, qh = torch.linalg.svd(m_mat, full_matrices=False)
    s_clamped = s_p.clamp(min=1e-12)
    vp_t = qh @ u.T
    scale_vec = torch.sqrt(s_clamped / s)
    a0 = (scale_vec[:, None] * vp_t).to(dtype=torch.float32)
    b0_ref = (u_p * scale_vec[None, :]).to(dtype=torch.float64)
    recon_u = s * (b0_ref @ (a0.to(dtype=torch.float64) @ u))
    id_err = float(torch.linalg.norm(recon_u - m_mat).item() / max(torch.linalg.norm(m_mat).item(), 1e-12))
    assert id_err < 1e-5, f"LoRA-Null Step-2 identity error {id_err:.2e} >= 1e-5"
    return a0.contiguous(), {"step2_id_err": id_err, "a0_frob": float(torch.linalg.norm(a0).item())}


def _batch_forward_anchors(model: Any, tok: Any, encoded_anchors: list[list[int]], *, batch_size: int = 4) -> None:
    """Pad-masked batched forward pass over anchors (sets current mask on model for hooks)."""
    import torch

    dev = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    order = sorted(range(len(encoded_anchors)), key=lambda i: len(encoded_anchors[i]), reverse=True)
    with torch.inference_mode():
        for st in range(0, len(order), max(1, int(batch_size))):
            sub = [encoded_anchors[i] for i in order[st : st + max(1, int(batch_size))]]
            max_l = max(len(s) for s in sub)
            inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((len(sub), max_l), dtype=torch.long, device=dev)
            for bi, s in enumerate(sub):
                inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                mask[bi, : len(s)] = 1
            model._nsl_active_mask = mask.bool()
            try:
                model(input_ids=inp, attention_mask=mask)
            finally:
                model._nsl_active_mask = None
            del inp, mask


def calibrate_lora_null_v2(
    model: Any,
    tok: Any,
    anchor_texts: Sequence[str],
    *,
    cache_path: Path | None = None,
    r: int = 32,
    lora_alpha: float = 64.0,
    max_seq_len: int = 512,
    kaiming_a0_norms: Mapping[str, float] | None = None,
    force_recompute: bool = False,
    save_cache: bool = True,
    use_adapted_w1: bool = False,
    check_nullity_bounds: bool = True,
    fwd_batch_size: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fixed steelman Unified 2-Tier Exact Eq. 4-5 calibration + App. L717 Step-2 A_0 init (P0-2)."""
    import torch
    from safetensors.torch import load_file

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    lora_mods = arm_f._iter_lora_modules(model)
    mod_dict = dict(model.named_modules())
    space_reps: dict[str, tuple[str, Any]] = {}
    mod_to_space: dict[str, str] = {}
    mod_to_base_w: dict[str, Any] = {}
    mod_to_delta_ba: dict[str, Any] = {}
    s_scale = float(lora_alpha) / float(r)

    for mod_name, la, lb in lora_mods:
        nk = arm_f.normalize_lora_module_key(mod_name)
        parts = nk.split(".")
        leaf = parts[-1]
        layer_prefix = ".".join(parts[:-2])
        if leaf in ("q_proj", "k_proj", "v_proj"):
            sp_key = f"{layer_prefix}.attn_in"
        elif leaf == "o_proj":
            sp_key = f"{layer_prefix}.o_in"
        elif leaf in ("gate_proj", "up_proj"):
            sp_key = f"{layer_prefix}.mlp_in"
        elif leaf == "down_proj":
            sp_key = f"{layer_prefix}.down_in"
        else:
            sp_key = nk
        mod_to_space[nk] = sp_key
        if sp_key not in space_reps:
            space_reps[sp_key] = (nk, la)
        parent_mod = mod_dict[mod_name]
        base_layer = getattr(parent_mod, "base_layer", parent_mod)
        mod_to_base_w[nk] = base_layer.weight
        if use_adapted_w1:
            sc_map = getattr(parent_mod, "scaling", None)
            s_eff = float(sc_map.get("default", s_scale)) if isinstance(sc_map, Mapping) else s_scale
            mod_to_delta_ba[nk] = (lb.weight.detach(), la.weight.detach(), s_eff)

    cur_b0_sha256 = (
        arm_f._hash_lora_a_tensors({arm_f.normalize_lora_module_key(m): lb.weight for m, _, lb in lora_mods if getattr(lb, "weight", None) is not None})
        if use_adapted_w1
        else ""
    )
    u_null_by_space: dict[str, torch.Tensor] = {}
    rho_by_space: dict[str, float] = {}
    n_tok_total = 0
    cold_u_null_sec = 0.0
    cold_calib_sec = 0.0
    peak_vram_gib = 0.0
    peak_rss_gib = 0.0

    meta_path = cache_path.with_suffix(".meta.json") if cache_path is not None else None
    if not force_recompute and cache_path is not None and meta_path is not None and cache_path.is_file() and meta_path.is_file():
        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached_w1 = bool(cached_meta.get("use_adapted_w1", False))
        if cached_w1 != bool(use_adapted_w1):
            raise ValueError(f"LoRA-Null cache use_adapted_w1 mismatch: cached={cached_w1} != requested={use_adapted_w1}")
        if use_adapted_w1 and cached_meta.get("b0_sha256") != cur_b0_sha256:
            raise ValueError(f"LoRA-Null cache b0_sha256 mismatch: {cached_meta.get('b0_sha256')!r} != {cur_b0_sha256!r}")
        u_null_by_space = load_file(str(cache_path), device="cpu")
        rho_by_space = {k: float(v) for k, v in cached_meta["rho_by_space"].items()}
        n_tok_total = int(cached_meta["n_tok_total"])
        cold_u_null_sec = float(cached_meta.get("cold_u_null_sec", cached_meta.get("cold_calib_sec", cached_meta.get("calib_sec", 0.0))))
        cold_calib_sec = float(cached_meta.get("cold_calib_sec", cached_meta.get("calib_sec", 0.0)))
        peak_vram_gib = float(cached_meta.get("calib_peak_vram_gib", 0.0))
        peak_rss_gib = float(cached_meta.get("calib_peak_rss_gib", 0.0))
        calib_loaded = True
    else:
        calib_loaded = False
        t_unull = time.monotonic()
        tier2_spaces = [sp for sp, (_, la) in space_reps.items() if int(la.weight.shape[1]) > 6144]
        tier1_spaces = [sp for sp, (_, la) in space_reps.items() if int(la.weight.shape[1]) <= 6144]

        was_train = model.training
        model.eval()
        encoded_anchors = [arm_f._encode_anchor_ids(tok, t, max_seq_len) for t in anchor_texts if t and t.strip()]
        encoded_anchors = [ids for ids in encoded_anchors if len(ids) >= 2]

        # Pass A: Chunked GPU FP64 Tier-1 Grams (<=24 spaces/chunk -> <=3.0 GiB GPU -> zero Llama 28 GiB OOM!)
        t1_chunk_sz = 24
        tok_counter = [0]
        for c_start in range(0, len(tier1_spaces), t1_chunk_sz):
            sub_sps = tier1_spaces[c_start : c_start + t1_chunk_sz]
            t1_grams: dict[str, torch.Tensor] = {}
            hooks = []

            def _make_t1_hook(sp_k: str, count_tok: bool, target_grams: dict[str, torch.Tensor]) -> Any:
                def _hk(_mod: Any, inp: Any, _out: Any) -> None:
                    x = inp[0].detach()
                    m = getattr(model, "_nsl_active_mask", None)
                    x2 = x[m] if (m is not None and x.ndim == 3) else x.reshape(-1, x.shape[-1])
                    x64 = x2.to(dtype=torch.float64)
                    if count_tok:
                        tok_counter[0] += int(x64.shape[0])
                    if sp_k not in target_grams:
                        target_grams[sp_k] = x64.T @ x64
                    else:
                        target_grams[sp_k].addmm_(x64.T, x64)
                    del x64
                return _hk

            for i_sp, sp_k in enumerate(sub_sps):
                hooks.append(space_reps[sp_k][1].register_forward_hook(_make_t1_hook(sp_k, (c_start == 0 and i_sp == 0), t1_grams)))
            try:
                _batch_forward_anchors(model, tok, encoded_anchors, batch_size=fwd_batch_size)
            finally:
                for h in hooks:
                    h.remove()

            for sp_k in sub_sps:
                g64 = 0.5 * (t1_grams[sp_k] + t1_grams[sp_k].T)
                tot_sq = float(torch.trace(g64).item())
                evals, evecs = torch.linalg.eigh(g64)
                u_null = _sign_canonicalize_cols(evecs[:, :r].cpu())
                leak_sq = float(evals[:r].clamp(min=0.0).sum().item())
                rho_by_space[sp_k] = math.sqrt(max(0.0, leak_sq) / max(tot_sq, 1e-30))
                u_null_by_space[sp_k] = u_null.to(dtype=torch.float32).contiguous()
                del t1_grams[sp_k], g64, evals, evecs
            del t1_grams
            if torch.cuda.is_available():
                free_b, tot_b = torch.cuda.mem_get_info(0)
                peak_vram_gib = max(peak_vram_gib, (tot_b - free_b) / float(1024**3))
                torch.cuda.empty_cache()
        n_tok_total = tok_counter[0]

        # Pass B: Tier-2 wide down_proj (chunk_size=2 for d_in>16384 [Qwen ~7.5 GiB], 4 for Llama [~9.4 GiB])
        max_t2_dim = max((int(space_reps[sp][1].weight.shape[1]) for sp in tier2_spaces), default=0)
        t2_chunk_sz = 2 if max_t2_dim > 16384 else 4
        for start in range(0, len(tier2_spaces), t2_chunk_sz):
            chunk_sps = tier2_spaces[start : start + t2_chunk_sz]
            bufs: dict[str, list[torch.Tensor]] = {sp: [] for sp in chunk_sps}
            t2_hooks = []

            def _make_t2_hook(sp_k: str, target_bufs: dict[str, list[torch.Tensor]]) -> Any:
                def _hk(_mod: Any, inp: Any, _out: Any) -> None:
                    x = inp[0].detach()
                    m = getattr(model, "_nsl_active_mask", None)
                    x2 = x[m] if (m is not None and x.ndim == 3) else x.reshape(-1, x.shape[-1])
                    target_bufs[sp_k].append(x2.to(device="cpu", dtype=torch.bfloat16))
                return _hk

            for sp_k in chunk_sps:
                t2_hooks.append(space_reps[sp_k][1].register_forward_hook(_make_t2_hook(sp_k, bufs)))
            try:
                _batch_forward_anchors(model, tok, encoded_anchors, batch_size=fwd_batch_size)
            finally:
                for h in t2_hooks:
                    h.remove()
            for sp_k in chunk_sps:
                u_null, m_t2 = solve_lora_null_tier2_wide(bufs[sp_k], r=r)
                u_null_by_space[sp_k] = u_null
                rho_by_space[sp_k] = float(m_t2["rho_null"])
                del bufs[sp_k]
            del bufs
            gc.collect()
            _malloc_trim()
            if torch.cuda.is_available():
                free_b, tot_b = torch.cuda.mem_get_info(0)
                peak_vram_gib = max(peak_vram_gib, (tot_b - free_b) / float(1024**3))
            try:
                for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                    if ln.startswith("VmRSS:"):
                        peak_rss_gib = max(peak_rss_gib, int(ln.split()[1]) / float(1024**2))
                        break
            except OSError:
                pass
        if was_train:
            model.train()
        cold_u_null_sec = round(time.monotonic() - t_unull, 2)

    # Step-2 per-module A_0 init (App. L717 fast solver) across all adapted modules
    a0_map: dict[str, torch.Tensor] = {}
    max_id_err = 0.0
    a0_norms: list[float] = []
    bucket_ratios: dict[str, list[float]] = {}
    for mod_name, _, _ in lora_mods:
        nk = arm_f.normalize_lora_module_key(mod_name)
        sp_k = mod_to_space[nk]
        a0, s2m = lora_null_step2_module_init(
            mod_to_base_w[nk],
            u_null_by_space[sp_k],
            r=r,
            lora_alpha=lora_alpha,
            delta_ba=mod_to_delta_ba.get(nk),
        )
        assert torch.isfinite(a0).all(), f"Non-finite LoRA-Null A_0 on {nk}"
        a0_map[nk] = a0.cpu()
        max_id_err = max(max_id_err, s2m["step2_id_err"])
        a0_norms.append(s2m["a0_frob"])
        if kaiming_a0_norms and nk in kaiming_a0_norms:
            leaf = nk.split(".")[-1]
            bucket_ratios.setdefault(leaf, []).append(s2m["a0_frob"] / max(float(kaiming_a0_norms[nk]), 1e-12))

    # Validate BEFORE atomic cache write
    min_a0, max_a0 = min(a0_norms), max(a0_norms)
    assert min_a0 > 1e-4 and max_a0 < 1e3, f"LoRA-Null A_0 norm out of safe bounds: [{min_a0}, {max_a0}]"
    mean_rho = sum(rho_by_space.values()) / max(1, len(rho_by_space))
    max_rho = max(rho_by_space.values())
    if check_nullity_bounds:
        assert mean_rho <= 0.05 and max_rho <= 0.10, f"LoRA-Null nullity check failed: mean={mean_rho:.4f}, max={max_rho:.4f}"

    elapsed_sec = round(time.monotonic() - t0, 2)
    if not calib_loaded:
        cold_calib_sec = elapsed_sec
        if save_cache and cache_path is not None and meta_path is not None:
            _atomic_save_safetensors(u_null_by_space, cache_path)
            _atomic_write_json_file(
                meta_path,
                {
                    "n_tok_total": n_tok_total,
                    "rho_by_space": rho_by_space,
                    "cold_u_null_sec": cold_u_null_sec,
                    "cold_calib_sec": cold_calib_sec,
                    "calib_peak_vram_gib": round(peak_vram_gib, 3),
                    "calib_peak_rss_gib": round(peak_rss_gib, 3),
                    "use_adapted_w1": bool(use_adapted_w1),
                    "b0_sha256": cur_b0_sha256,
                },
            )

    bucket_summary = {k: round(sum(v) / len(v), 4) for k, v in sorted(bucket_ratios.items())}
    all_ratios = [x for xs in bucket_ratios.values() for x in xs]
    gamma_median = float(sorted(all_ratios)[len(all_ratios) // 2]) if all_ratios else 1.0
    meta = {
        "loaded_from_cache": calib_loaded,
        "calib_sec": elapsed_sec,
        "cold_u_null_sec": cold_u_null_sec,
        "cold_calib_sec": cold_calib_sec,
        "calib_peak_vram_gib": round(peak_vram_gib, 3),
        "calib_peak_rss_gib": round(peak_rss_gib, 3),
        "n_tok_total": n_tok_total,
        "num_spaces": len(u_null_by_space),
        "num_modules": len(a0_map),
        "mean_rho_null": round(mean_rho, 6),
        "max_rho_null": round(max_rho, 6),
        "max_step2_id_err": max_id_err,
        "a0_frob_min": round(min_a0, 4),
        "a0_frob_max": round(max_a0, 4),
        "gamma_median_vs_kaiming": round(gamma_median, 4),
        "a0_frob_ratio_by_bucket": bucket_summary,
    }
    return a0_map, meta


def apply_lora_null_v2_weights(model: Any, a0_map: Mapping[str, Any]) -> str:
    """Install frozen LoRA-Null-v2 A_0 and B_0 = 0 (leaving W_0 100% immutable) and return a0_sha256."""
    import torch

    from nullspace_lora import arm_f

    with torch.no_grad():
        for mod_name, la, lb in arm_f._iter_lora_modules(model):
            nk = arm_f.normalize_lora_module_key(mod_name)
            la.weight.data.copy_(a0_map[nk].to(device=la.weight.device, dtype=la.weight.dtype))
            lb.weight.data.zero_()
    arm_f.freeze_lora_a(model)
    max_b = max(float(lb.weight.abs().max().item()) for _, _, lb in arm_f._iter_lora_modules(model))
    assert max_b == 0.0
    return arm_f.compute_lora_a_sha256(model)


# =============================================================================
# 4. OPLoRA (arXiv:2510.13003, AAAI 2026) — Fixed Steelman Gram-eigh + Form C
# =============================================================================

def compute_oplora_layer_svd(
    w0_weight: Any,
    *,
    k: int = 128,
    r: int = 32,
    kappa_fp64_threshold: float = 20.0,
) -> tuple[Any, Any, dict[str, float]]:
    """Adaptive Hybrid Small-Side Gram-eigh + FP64 QR Re-Orthogonalization + Sign-Aligned Partner QR (P0-3)."""
    import torch

    d_out, d_in = int(w0_weight.shape[0]), int(w0_weight.shape[1])
    d_min = min(d_out, d_in)
    k_eff = min(int(k), max(1, d_min // 4), max(1, d_min - int(r)))
    dev = w0_weight.device
    wide = d_out <= d_in

    def _solve(dtype: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        w = w0_weight.detach().to(device=dev, dtype=dtype)
        gram = (w @ w.T) if wide else (w.T @ w)
        gram = 0.5 * (gram + gram.T)
        evals, evecs = torch.linalg.eigh(gram)
        top_e = evals[-k_eff:].flip(0).clamp(min=1e-30)
        lam_max = float(top_e[0].item())
        lam_k = float(top_e[-1].item())
        kappa_k = math.sqrt(lam_max / max(lam_k, 1e-30))
        # P0-3: 1-line FP64 QR re-orthogonalization cures FP32 eigh ~1e-5 drift (ou0: 1e-5 -> 2e-14!)
        top_v, _ = torch.linalg.qr(evecs[:, -k_eff:].flip(1).to(dtype=torch.float64), mode="reduced")
        w64_local = w0_weight.detach().to(device=dev, dtype=torch.float64)
        if wide:
            u_k = top_v
            q_p, r_p = torch.linalg.qr(w64_local.T @ u_k, mode="reduced")
            signs = torch.where(torch.diag(r_p) < 0, -1.0, 1.0)
            v_k = q_p * signs[None, :]
            s_k = torch.diag(r_p).abs()
        else:
            v_k = top_v
            q_p, r_p = torch.linalg.qr(w64_local @ v_k, mode="reduced")
            signs = torch.where(torch.diag(r_p) < 0, -1.0, 1.0)
            u_k = q_p * signs[None, :]
            s_k = torch.diag(r_p).abs()
        return u_k, s_k, v_k, kappa_k

    u_k, s_k, v_k, kappa_k = _solve(torch.float32)
    used_fp64 = False
    w64 = w0_weight.detach().to(device=dev, dtype=torch.float64)
    eye_k = torch.eye(k_eff, device=dev, dtype=torch.float64)
    if kappa_k > float(kappa_fp64_threshold):
        u_k, s_k, v_k, kappa_k = _solve(torch.float64)
        used_fp64 = True
    else:
        ou0 = float(torch.linalg.norm(u_k.T @ u_k - eye_k).item())
        ov0 = float(torch.linalg.norm(v_k.T @ v_k - eye_k).item())
        wv0 = w64 @ v_k
        res0 = float(torch.linalg.norm(wv0 - u_k * s_k[None, :]).item() / max(torch.linalg.norm(wv0).item(), 1e-12))
        if res0 >= 1e-5 or ou0 >= 1e-6 or ov0 >= 1e-6:
            u_k, s_k, v_k, kappa_k = _solve(torch.float64)
            used_fp64 = True

    orth_u = float(torch.linalg.norm(u_k.T @ u_k - eye_k).item())
    orth_v = float(torch.linalg.norm(v_k.T @ v_k - eye_k).item())
    wv = w64 @ v_k
    svd_rel = float(torch.linalg.norm(wv - u_k * s_k[None, :]).item() / max(torch.linalg.norm(wv).item(), 1e-12))
    assert orth_u < 1e-5 and orth_v < 1e-5 and svd_rel < 1e-5, (orth_u, orth_v, svd_rel)
    del w64, wv
    return (
        u_k.to(device="cpu", dtype=torch.float32).contiguous(),
        v_k.to(device="cpu", dtype=torch.float32).contiguous(),
        {"k_eff": float(k_eff), "kappa_k": kappa_k, "used_fp64": float(used_fp64), "orth_u": orth_u, "orth_v": orth_v, "svd_rel": svd_rel},
    )


def calibrate_oplora_factors(
    model: Any,
    *,
    cache_path: Path | None = None,
    k_max: int = 128,
    r: int = 32,
    save_cache: bool = True,
    force_recompute: bool = False,
    w0_sentinel_sha256: str = "",
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    """Compute & cache OPLoRA top-k_max (U_k, V_k) factors ONCE in FP32 (NEVER BF16!) with immutable cold_calib_sec."""
    import torch
    from safetensors.torch import load_file

    from nullspace_lora import arm_f

    t0 = time.monotonic()
    lora_mods = arm_f._iter_lora_modules(model)
    mod_dict = dict(model.named_modules())
    meta_p = cache_path.with_suffix(".meta.json") if cache_path is not None else None
    if not force_recompute and cache_path is not None and meta_p is not None and cache_path.is_file() and meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if w0_sentinel_sha256 and meta.get("w0_sentinel_sha256") != w0_sentinel_sha256:
            raise ValueError(f"OPLoRA cache w0_sentinel_sha256 mismatch: {meta.get('w0_sentinel_sha256')!r} != {w0_sentinel_sha256!r}")
        if int(meta.get("k_max", -1)) != int(k_max):
            raise ValueError(f"OPLoRA cache k_max mismatch: cached={meta.get('k_max')!r} != requested={k_max}")
        flat = load_file(str(cache_path), device="cpu")
        factors = {nk: (flat[f"{nk}::U"], flat[f"{nk}::V"]) for mod_name, _, _ in lora_mods for nk in (arm_f.normalize_lora_module_key(mod_name),)}
        meta["loaded_from_cache"] = True
        meta.setdefault("cold_calib_sec", float(meta.get("calib_sec", 0.0)))
        return factors, meta

    flat_out: dict[str, torch.Tensor] = {}
    factors_out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    fp64_count = 0
    max_orth = max_svd_rel = 0.0
    k_eff_vals: list[int] = []
    peak_vram_gib = 0.0
    for mod_name, _, _ in lora_mods:
        nk = arm_f.normalize_lora_module_key(mod_name)
        parent = mod_dict[mod_name]
        base_w = getattr(parent, "base_layer", parent).weight
        u_k, v_k, m = compute_oplora_layer_svd(base_w, k=k_max, r=r)
        flat_out[f"{nk}::U"] = u_k
        flat_out[f"{nk}::V"] = v_k
        factors_out[nk] = (u_k, v_k)
        fp64_count += int(m["used_fp64"] > 0.5)
        max_orth = max(max_orth, m["orth_u"], m["orth_v"])
        max_svd_rel = max(max_svd_rel, m["svd_rel"])
        k_eff_vals.append(int(m["k_eff"]))
    if torch.cuda.is_available():
        free_b, tot_b = torch.cuda.mem_get_info(0)
        peak_vram_gib = (tot_b - free_b) / float(1024**3)
    cold_sec = round(time.monotonic() - t0, 2)
    meta = {
        "loaded_from_cache": False,
        "calib_sec": cold_sec,
        "cold_calib_sec": cold_sec,
        "calib_peak_vram_gib": round(peak_vram_gib, 3),
        "w0_sentinel_sha256": w0_sentinel_sha256,
        "k_max": int(k_max),
        "num_modules": len(factors_out),
        "fp64_fallback_layers": fp64_count,
        "min_k_eff": min(k_eff_vals),
        "max_k_eff": max(k_eff_vals),
        "max_orth_err": max_orth,
        "max_svd_rel_err": max_svd_rel,
    }
    if save_cache and cache_path is not None and meta_p is not None:
        _atomic_save_safetensors(flat_out, cache_path)
        _atomic_write_json_file(meta_p, meta)
    return factors_out, meta


def slice_oplora_factors(factors: Mapping[str, tuple[Any, Any]], k: int, *, device: Any = None) -> dict[str, tuple[Any, Any]]:
    """Slice cached FP32 k=128 factors cleanly (zero-copy when device is None and ku == u.shape[1])."""
    out: dict[str, tuple[Any, Any]] = {}
    for nk, (u, v) in factors.items():
        ku = min(int(k), int(u.shape[1]))
        if device is None and ku == int(u.shape[1]):
            out[nk] = (u, v)
        else:
            u_s, v_s = u[:, :ku].contiguous(), v[:, :ku].contiguous()
            if device is not None:
                u_s = u_s.to(device=device, non_blocking=False)
                v_s = v_s.to(device=device, non_blocking=False)
            out[nk] = (u_s, v_s)
    return out


def retract_oplora_form_c(model: Any, factors: Mapping[str, tuple[Any, Any]], *, project_grads: bool = False) -> None:
    """Zero-Hook OPLoRA Form C: in-place FP32 retraction (supports pageable CPU FP32 per-layer streaming, non_blocking=False)."""
    import torch

    from nullspace_lora import arm_f

    matched = 0
    with torch.no_grad():
        for mod_name, la, lb in arm_f._iter_lora_modules(model):
            nk = arm_f.normalize_lora_module_key(mod_name)
            if nk not in factors:
                continue
            matched += 1
            u_k, v_k = factors[nk]
            dev = la.weight.device
            u_dev = u_k if u_k.device == dev else u_k.to(device=dev, dtype=torch.float32, non_blocking=False)
            v_dev = v_k if v_k.device == dev else v_k.to(device=dev, dtype=torch.float32, non_blocking=False)
            if project_grads:
                if (ga := la.weight.grad) is not None:
                    g32 = ga if ga.dtype == torch.float32 else ga.float()
                    g32.sub_((g32 @ v_dev) @ v_dev.T)
                    if ga.dtype != torch.float32:
                        ga.copy_(g32.to(dtype=ga.dtype))
                if (gb := lb.weight.grad) is not None:
                    g32 = gb if gb.dtype == torch.float32 else gb.float()
                    g32.sub_(u_dev @ (u_dev.T @ g32))
                    if gb.dtype != torch.float32:
                        gb.copy_(g32.to(dtype=gb.dtype))
            else:
                wa = la.weight.data if la.weight.dtype == torch.float32 else la.weight.data.float()
                wa.sub_((wa @ v_dev) @ v_dev.T)
                if la.weight.dtype != torch.float32:
                    la.weight.data.copy_(wa.to(dtype=la.weight.dtype))
                wb = lb.weight.data if lb.weight.dtype == torch.float32 else lb.weight.data.float()
                wb.sub_(u_dev @ (u_dev.T @ wb))
                if lb.weight.dtype != torch.float32:
                    lb.weight.data.copy_(wb.to(dtype=lb.weight.dtype))
            if u_dev is not u_k:
                del u_dev
            if v_dev is not v_k:
                del v_dev
    assert matched == len(factors) > 0, f"OPLoRA retract factor key mismatch: matched={matched} vs factors={len(factors)}"


def measure_oplora_residuals(model: Any, factors: Mapping[str, tuple[Any, Any]]) -> dict[str, float]:
    """Measure exact OPLoRA double-sided leakage rho_L = ||U_k^T B||_F / ||B||_F and rho_R = ||A V_k||_F / ||A||_F."""
    import torch

    from nullspace_lora import arm_f

    num_l = den_l = num_r = den_r = 0.0
    matched = 0
    with torch.no_grad():
        for mod_name, la, lb in arm_f._iter_lora_modules(model):
            nk = arm_f.normalize_lora_module_key(mod_name)
            if nk not in factors:
                continue
            matched += 1
            u_k, v_k = factors[nk]
            dev = la.weight.device
            u_d = u_k.to(device=dev, dtype=torch.float64, non_blocking=False)
            v_d = v_k.to(device=dev, dtype=torch.float64, non_blocking=False)
            a = la.weight.detach().to(dtype=torch.float64)
            b = lb.weight.detach().to(dtype=torch.float64)
            num_r += float(((a @ v_d) ** 2).sum().item())
            den_r += float((a**2).sum().item())
            num_l += float(((u_d.T @ b) ** 2).sum().item())
            den_l += float((b**2).sum().item())
            del u_d, v_d
    assert matched == len(factors) > 0, f"OPLoRA residual factor key mismatch: matched={matched} vs factors={len(factors)}"
    return {
        "rho_l": math.sqrt(num_l / max(den_l, 1e-30)) if den_l > 1e-24 else 0.0,
        "rho_r": math.sqrt(num_r / max(den_r, 1e-30)) if den_r > 1e-24 else 0.0,
    }


# =============================================================================
# 5. LoRI-S (arXiv:2504.07448, COLM 2025) — Global 90.00% Bool Mask (Fail-Closed)
# =============================================================================

def extract_lori_s_mask(model: Any, *, sparsity: float = 0.90) -> tuple[dict[str, Any], dict[str, float]]:
    """Extract global top-(1-sparsity) magnitude torch.bool mask across all trainable lora_B tensors."""
    import torch

    from nullspace_lora import arm_f

    mods = arm_f._iter_lora_modules(model)
    flats = [lb.weight.detach().abs().to(device="cpu", dtype=torch.float32).reshape(-1) for _, _, lb in mods]
    shapes = [tuple(int(d) for d in lb.weight.shape) for _, _, lb in mods]
    keys = [arm_f.normalize_lora_module_key(m) for m, _, _ in mods]
    all_abs = torch.cat(flats, dim=0)
    total = int(all_abs.numel())
    k_keep = max(1, int(round((1.0 - float(sparsity)) * total)))
    topk_idx = torch.topk(all_abs, k=k_keep, largest=True, sorted=False).indices
    flat_mask = torch.zeros(total, dtype=torch.bool)
    flat_mask[topk_idx] = True

    masks: dict[str, torch.Tensor] = {}
    offset = 0
    for k, sh in zip(keys, shapes, strict=True):
        n = sh[0] * sh[1]
        masks[k] = flat_mask[offset : offset + n].view(sh).contiguous()
        offset += n
    zero_frac = 1.0 - float(flat_mask.sum().item()) / float(total)
    tol = max(1e-5, 0.6 / float(max(1, total)))
    assert abs(zero_frac - float(sparsity)) <= tol, f"Bad LoRI-S sparsity: {zero_frac} vs {sparsity}"
    return masks, {"total_params": float(total), "kept_params": float(k_keep), "exact_mask_zero_frac": zero_frac}


def apply_lori_s_mask_(
    model: Any,
    masks: Mapping[str, Any],
    *,
    grad_only: bool = False,
    prev_b: Mapping[str, Any] | None = None,
) -> None:
    """Enforce exact LoRI-S mask on grads or post-step weights (FAIL-CLOSED if prev_b is passed and missing a key!)."""
    import torch

    from nullspace_lora import arm_f

    with torch.no_grad():
        for mod_name, _, lb in arm_f._iter_lora_modules(model):
            nk = arm_f.normalize_lora_module_key(mod_name)
            m = masks[nk]
            dev = lb.weight.device
            m_dev = m if m.device == dev else m.to(device=dev)
            if grad_only:
                if lb.weight.grad is not None:
                    lb.weight.grad.mul_(m_dev)
            elif prev_b is not None:
                if nk not in prev_b:
                    raise KeyError(f"LoRI-S prev_b missing normalized key {nk!r} (refusing silent B_{{t-1}} wipe!)")
                pb = prev_b[nk]
                pb_dev = pb if (pb.device == dev and pb.dtype == lb.weight.dtype) else pb.to(device=dev, dtype=lb.weight.dtype, non_blocking=False)
                lb.weight.data.copy_(torch.where(m_dev, lb.weight.data, pb_dev))
            else:
                lb.weight.data.mul_(m_dev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Steelman v2.0.0 null-space & sparsity LoRA baselines library (LoRA-Null-v2, OPLoRA, LoRI-S).")
    ap.parse_args(argv)
    print("baselines_nullspace ready (LoRA-Null-v2, OPLoRA, LoRI-S)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
