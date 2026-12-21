"""Standalone V_x-Free Arm-F Null-Space Projector (LoRI-D frozen lora_A + r x r bottleneck P_z)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file


def normalize_lora_module_key(key: str) -> str:
    """Strip PEFT's leading `base_model.model.` wrapper prefix for CUDA/MLX key parity."""
    k = str(key)
    while k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    return k
def _hash_lora_a_tensors(tensors: Mapping[str, torch.Tensor]) -> str:
    if not tensors:
        return ""
    h = hashlib.sha256()
    for key in sorted(tensors):
        t = tensors[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(f"{key}\0{tuple(int(d) for d in t.shape)}\0".encode())
        h.update(t.numpy().astype("<f4", copy=False).tobytes())
    return h.hexdigest()
def compute_lora_a_sha256(model: nn.Module) -> str:
    """Hash sorted normalized `lora_A` FP32 tensors so CUDA & MLX compute identical `a0_sha256`."""
    return _hash_lora_a_tensors({normalize_lora_module_key(m): la.weight for m, la, _ in _iter_lora_modules(model) if getattr(la, "weight", None) is not None})
def _encode_anchor_ids(tokenizer: Any, text: str, max_seq_len: int) -> list[int]:
    """BOS-consistent anchor tokenization (prepends `bos_token_id` when missing under transformers v5)."""
    if hasattr(tokenizer, "encode"):
        try:
            raw = tokenizer.encode(text, add_special_tokens=True)
        except TypeError:
            raw = tokenizer.encode(text)
    else:
        raw = tokenizer(text, truncation=True, max_length=int(max_seq_len))["input_ids"]
        raw = raw[0] if (getattr(raw, "ndim", 1) > 1 or (isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)))) else raw
    ids = [int(t) for t in (raw.tolist() if hasattr(raw, "tolist") else raw)]
    if (bos_id := getattr(tokenizer, "bos_token_id", None)) is not None:
        ids = [int(bos_id), *ids] if (not ids or ids[0] != int(bos_id)) else ids
        ids = ids[1:] if (len(ids) >= 2 and ids[0] == ids[1] == int(bos_id)) else ids
    return ids[: max(1, int(max_seq_len))]
def load_arm_f_projectors(cache_path: Path, expected_a0_sha256: str = "") -> dict[str, torch.Tensor]:
    """Load cached `P_z` projectors with normalized keys and optional `a0_sha256` validation."""
    with safe_open(str(cache_path), framework="pt", device="cpu") as fh:
        saved_sha = str((fh.metadata() or {}).get("a0_sha256") or "")
        if expected_a0_sha256 and saved_sha and saved_sha != expected_a0_sha256:
            raise ValueError(f"Arm-F P_z a0_sha256 mismatch: cached={saved_sha[:12]} != expected={expected_a0_sha256[:12]}")
        return {normalize_lora_module_key(k): fh.get_tensor(k).to(dtype=torch.float32) for k in list(fh.keys())}
def _lookup_projector(projectors: Mapping[str, torch.Tensor], mod_name: str) -> torch.Tensor | None:
    return p_z if (p_z := projectors.get(mod_name)) is not None else projectors.get(normalize_lora_module_key(mod_name))
def freeze_lora_a(model: nn.Module) -> dict[str, int]:
    """Freeze all `lora_A` parameters (`LoRI-D`) so `DeltaW x = B(A_0 x)` stays strictly in `R^r`."""
    frozen_a = trainable_b = 0
    for name, param in model.named_parameters():
        if "lora_A" in name:
            param.requires_grad_(False)
            frozen_a += 1
        elif "lora_B" in name:
            param.requires_grad_(True)
            trainable_b += 1
    return {"frozen_lora_a": frozen_a, "trainable_lora_b": trainable_b}
def snapshot_lora_b(model: nn.Module) -> dict[str, torch.Tensor]:
    """Clone trainable `lora_B` tensors on CPU FP32 for exact `B <- B_0 + (B - B_0) @ P_z`."""
    return {n: p.detach().to(device="cpu", dtype=torch.float32).clone() for n, p in model.named_parameters() if "lora_B" in n and p.requires_grad}
def _iter_lora_modules(model: nn.Module) -> list[tuple[str, nn.Module, nn.Module]]:
    """Yield `(module_key, lora_a_module, lora_b_module)` for all PEFT or simple LoRA layers."""
    found: list[tuple[str, nn.Module, nn.Module]] = []
    for mod_name, mod in model.named_modules():
        la, lb = getattr(mod, "lora_A", None), getattr(mod, "lora_B", None)
        if isinstance(la, nn.ModuleDict) and isinstance(lb, nn.ModuleDict) and "default" in la and "default" in lb:
            found.append((mod_name, la["default"], lb["default"]))
        elif isinstance(la, nn.Module) and isinstance(lb, nn.Module) and hasattr(la, "weight") and hasattr(lb, "weight"):
            found.append((mod_name, la, lb))
    return found
def _resolve_b_key(mod_name: str, snap: Mapping[str, torch.Tensor] | None) -> str | None:
    p = f"{mod_name}." if mod_name else ""
    return None if snap is None else next((c for c in (f"{p}lora_B.default.weight", f"{p}lora_B.weight") if c in snap), None)
def compute_col_norm_nullspace_projector(gram_z: torch.Tensor, *, energy_keep: float = 0.80, ridge: float = 1e-4, min_null_dims: int = 8, max_block_frac: float = 0.375) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact `col_norm_v1` `[r, r]` projector `P_z` with `max_block_frac=0.375` and `D^{1/2}` QR pullback."""
    g = 0.5 * ((g0 := gram_z.to(dtype=torch.float64)) + g0.T)
    r, diag = int(g.shape[0]), torch.diag(g).clamp(min=ridge)
    inv_sqrt = torch.rsqrt(diag)
    eigvals, eigvecs = torch.linalg.eigh(0.5 * ((c0 := (inv_sqrt[:, None] * g) * inv_sqrt[None, :]) + c0.T))
    eigvals, eigvecs = eigvals.flip(0).clamp(min=0.0), eigvecs.flip(1)
    if (total := float(eigvals.sum().item())) <= 1e-12 or r <= 1:
        return torch.eye(r, dtype=torch.float32), {"rank": float(r), "blocked_dims": 0.0, "null_dims": float(r), "retained_frac": 1.0, "max_block_frac": float(max_block_frac)}
    k_raw = int((torch.cumsum(eigvals, dim=0) / total < float(energy_keep)).sum().item()) + 1
    k_cap = min(r - 1, max(1, int(math.floor(float(max_block_frac) * r))), max(1, r - max(1, int(min_null_dims))))
    k_block = max(1, min(k_cap, k_raw))
    q_k, _ = torch.linalg.qr(torch.sqrt(diag)[:, None] * eigvecs[:, :k_block], mode="reduced")
    p_z = 0.5 * ((p0 := torch.eye(r, dtype=torch.float64) - (q_k @ q_k.T)) + p0.T)
    return p_z.to(dtype=torch.float32), {"rank": float(r), "blocked_dims": float(k_block), "null_dims": float(r - k_block), "retained_frac": float((r - k_block) / float(r)), "max_block_frac": float(max_block_frac)}

@torch.no_grad()
def calibrate_arm_f_projectors(model: nn.Module, tokenizer: Any, anchor_texts: Sequence[str], *, k_x: int = 64, max_seq_len: int = 512, energy_keep: float = 0.80, ridge: float = 1e-4, min_null_dims: int = 8, max_block_frac: float = 0.375, cache_path: Path | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Collect `Z^T Z` over pure-NL non-Lean anchors (`k_x`) and build `< 1 MB` `P_z` projectors."""
    a0_sha256 = compute_lora_a_sha256(model)
    if cache_path is not None and cache_path.is_file():
        loaded = load_arm_f_projectors(cache_path, expected_a0_sha256=a0_sha256)
        return loaded, {"loaded_from_cache": True, "num_modules": len(loaded), "a0_sha256": a0_sha256}
    if not (lora_mods := _iter_lora_modules(model)):
        raise RuntimeError("No PEFT LoRA modules found for V_x-free Arm-F calibration.")
    grams: dict[str, torch.Tensor] = {}
    def _make_hook(key: str) -> Any:
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            z = out.detach()
            z64 = (z.reshape(-1, z.shape[-1]) if z.ndim == 3 else z).to(dtype=torch.float64)
            gram = (z64.T @ z64).cpu()
            grams[key] = gram if key not in grams else grams[key] + gram
        return _hook
    hooks = [la.register_forward_hook(_make_hook(normalize_lora_module_key(m))) for m, la, _ in lora_mods]
    was_training, device, samples = model.training, next(model.parameters()).device, [s for s in anchor_texts if s and s.strip()][: max(1, int(k_x))]
    model.eval()
    try:
        for text in samples:
            if ids := _encode_anchor_ids(tokenizer, text, max_seq_len):
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=device))
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()
    projectors, retained_vals = {}, []
    for mod_name, _, _ in lora_mods:
        if (nk := normalize_lora_module_key(mod_name)) in grams:
            p_z, m = compute_col_norm_nullspace_projector(grams[nk], energy_keep=energy_keep, ridge=ridge, min_null_dims=min_null_dims, max_block_frac=max_block_frac)
            projectors[nk] = p_z.contiguous()
            retained_vals.append(m["retained_frac"])
    if cache_path is not None and projectors:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_file(projectors, str(cache_path), metadata={"a0_sha256": a0_sha256})
    return projectors, {"loaded_from_cache": False, "num_modules": len(projectors), "anchors_used": len(samples), "mean_null_frac": round(sum(retained_vals) / max(1, len(retained_vals)), 4), "a0_sha256": a0_sha256}

@torch.no_grad()
def project_lora_b_grads(model: nn.Module, projectors: Mapping[str, torch.Tensor]) -> float:
    """Project `lora_B.weight.grad` onto `P_z` BEFORE `clip_grad_norm_` & `optimizer.step()`."""
    ratios: list[float] = []
    for mod_name, _, lora_b in _iter_lora_modules(model):
        p_z, weight = _lookup_projector(projectors, mod_name), getattr(lora_b, "weight", None)
        if p_z is None or weight is None or not weight.requires_grad or weight.grad is None:
            continue
        proj_g = (g32 := weight.grad.float()) @ p_z.to(device=weight.grad.device, dtype=torch.float32)
        if (g_norm := float(torch.linalg.norm(g32).item())) > 1e-12:
            ratios.append(float(torch.linalg.norm(proj_g).item()) / g_norm)
        weight.grad.copy_(proj_g.to(dtype=weight.grad.dtype))
    return round(sum(ratios) / len(ratios), 4) if ratios else 1.0

@torch.no_grad()
def project_lora_b_step(model: nn.Module, projectors: Mapping[str, torch.Tensor], *, baseline_b: Mapping[str, torch.Tensor] | None = None, prev_b: MutableMapping[str, torch.Tensor] | None = None, update_prev_b: bool = True) -> float:
    """Apply exact post-AdamW `B <- B_0 + (B - B_0) @ P_z` and return true per-step retention."""
    ratios: list[float] = []
    for mod_name, _, lora_b in _iter_lora_modules(model):
        p_z, weight = _lookup_projector(projectors, mod_name), getattr(lora_b, "weight", None)
        if p_z is None or weight is None or not weight.requires_grad:
            continue
        p_dev, w32 = p_z.to(device=weight.device, dtype=torch.float32), weight.data.to(dtype=torch.float32)
        p_key, b_key, used_prev = _resolve_b_key(mod_name, prev_b), _resolve_b_key(mod_name, baseline_b), False
        if prev_b is not None and p_key is not None:
            sd = w32 - prev_b[p_key].to(device=weight.device, dtype=torch.float32)
            if (sd_norm := float(torch.linalg.norm(sd).item())) > 1e-12:
                ratios.append(float(torch.linalg.norm(sd @ p_dev).item()) / sd_norm)
            used_prev = True
        b0 = baseline_b[b_key].to(device=weight.device, dtype=torch.float32) if (baseline_b is not None and b_key is not None) else None
        proj_d = (delta := (w32 - b0 if b0 is not None else w32)) @ p_dev
        if not used_prev and (d_norm := float(torch.linalg.norm(delta).item())) > 1e-12:
            ratios.append(float(torch.linalg.norm(proj_d).item()) / d_norm)
        weight.data.copy_(((b0 + proj_d) if b0 is not None else proj_d).to(dtype=weight.dtype))
        if update_prev_b and prev_b is not None and prev_b is not baseline_b and isinstance(prev_b, MutableMapping):
            prefix = f"{mod_name}." if mod_name else ""
            prev_b[p_key or b_key or f"{prefix}lora_B.default.weight"] = weight.detach().to(device="cpu", dtype=torch.float32).clone()
    return round(sum(ratios) / len(ratios), 4) if ratios else 1.0
