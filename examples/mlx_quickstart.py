"""Standalone Apple Silicon MLX / pure-NumPy NullSpace-LoRA quickstart (zero PyTorch; LEFT-mul P_z @ lora_b for mlx_lm)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if str(_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from nullspace_lora import compute_col_norm_projector_np  # noqa: E402


def _adamw_step_np(
    w: np.ndarray,
    g: np.ndarray,
    state: dict[str, Any],
    *,
    lr: float = 2e-2,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> np.ndarray:
    state["t"] = int(state.get("t", 0)) + 1
    m = b1 * state.get("m", np.zeros_like(w)) + (1.0 - b1) * g
    v = b2 * state.get("v", np.zeros_like(w)) + (1.0 - b2) * (g * g)
    state["m"], state["v"] = m, v
    mh, vh = m / (1.0 - b1 ** state["t"]), v / (1.0 - b2 ** state["t"])
    return (w - lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)


def _run_native_mlx_loop(
    lora_a_np: np.ndarray,
    p_z_np: np.ndarray,
    x_anc_np: np.ndarray,
    x_tgt_np: np.ndarray,
    y_tgt_np: np.ndarray,
) -> dict[str, Any]:
    import mlx.core as mx  # type: ignore[import-not-found]
    import mlx.nn as nn  # type: ignore[import-not-found]
    import mlx.optimizers as optim  # type: ignore[import-not-found]
    import mlx.utils as mxu  # type: ignore[import-not-found]

    rank, d_out = p_z_np.shape[0], y_tgt_np.shape[1]

    class _MLXLoRAHead(nn.Module):
        """Matches upstream `mlx_lm.tuner.lora.LoRALinear` layout: lora_a [in, r], lora_b [r, out]."""

        def __init__(self, a_init: Any) -> None:
            super().__init__()
            self.lora_a = a_init
            self.lora_b = mx.zeros((rank, d_out), dtype=mx.float32)

        def __call__(self, x: Any) -> Any:
            return (x @ self.lora_a) @ self.lora_b

    a_mx = mx.array(lora_a_np, dtype=mx.float32)
    p_mx = mx.array(p_z_np, dtype=mx.float32)
    x_anc = mx.array(x_anc_np, dtype=mx.float32)
    x_tgt = mx.array(x_tgt_np, dtype=mx.float32)
    y_tgt = mx.array(y_tgt_np, dtype=mx.float32)
    b0_mx = mx.zeros((rank, d_out), dtype=mx.float32)

    m_nsl, m_fr = _MLXLoRAHead(a_mx), _MLXLoRAHead(a_mx)
    for m in (m_nsl, m_fr):
        m.freeze()
        m.unfreeze(keys=["lora_b"], recurse=False)

    opt_nsl = optim.AdamW(learning_rate=2e-2, weight_decay=0.0, bias_correction=True)
    opt_fr = optim.AdamW(learning_rate=2e-2, weight_decay=0.0, bias_correction=True)
    vag_nsl = nn.value_and_grad(m_nsl, lambda mod, x, y: mx.mean((mod(x) - y) ** 2))
    vag_fr = nn.value_and_grad(m_fr, lambda mod, x, y: mx.mean((mod(x) - y) ** 2))

    for _ in range(30):
        # Unconstrained native MLX AdamW step
        _, g_fr = vag_fr(m_fr, x_tgt, y_tgt)
        opt_fr.update(m_fr, g_fr)
        mx.eval(m_fr.parameters(), opt_fr.state)

        # NullSpace-LoRA native MLX step: LEFT-multiply P_z @ g before AdamW and B <- B_0 + P_z @ (B - B_0) after AdamW
        _, g_nsl = vag_nsl(m_nsl, x_tgt, y_tgt)
        g_proj = mxu.tree_unflatten([(k, (p_mx @ v) if k.endswith("lora_b") else v) for k, v in mxu.tree_flatten(g_nsl)])
        opt_nsl.update(m_nsl, g_proj)
        m_nsl.lora_b = b0_mx + (p_mx @ (m_nsl.lora_b - b0_mx))
        mx.eval(m_nsl.parameters(), opt_nsl.state)

    b_nsl_np = np.asarray(m_nsl.lora_b, dtype=np.float32)
    leak_np = float(np.linalg.norm((np.eye(rank, dtype=np.float32) - p_z_np) @ b_nsl_np))
    leak_mx = float(mx.sqrt(mx.sum(((mx.eye(rank) - p_mx) @ m_nsl.lora_b) ** 2)).item())
    drift_nsl = float(mx.sqrt(mx.mean(m_nsl(x_anc) ** 2)).item())
    drift_fr = float(mx.sqrt(mx.mean(m_fr(x_anc) ** 2)).item())
    suppression_pct = 100.0 * (1.0 - drift_nsl / max(drift_fr, 1e-12))
    assert leak_mx < 5e-3, f"MLX Metal left-mul null-space leak too high: {leak_mx}"
    assert suppression_pct > 99.0, f"Expected >99% anchor drift suppression, got {suppression_pct:.2f}%"
    return {
        "ok": True,
        "backend": "mlx",
        "layout": "mlx_lm [r, out] LEFT-mul (P_z @ lora_b)",
        "anchor_drift_rms_nullspace_lora": round(drift_nsl, 8),
        "anchor_drift_rms_unconstrained": round(drift_fr, 6),
        "anchor_drift_suppression_pct": round(suppression_pct, 4),
        "max_nullspace_leak_fp32_l2": round(leak_np, 8),
        "max_nullspace_leak_l2": round(leak_mx, 8),
        "null_frac": round(float(np.trace(p_z_np)) / rank, 4),
    }


def run_smoke() -> dict[str, Any]:
    """Demonstrate mlx_lm's `[r, out]` lora_b LEFT-multiplication (`P_z @ g`, `B_0 + P_z @ (B - B_0)`)."""
    rng = np.random.default_rng(42)
    d_in, d_out, rank = 48, 32, 16

    lora_a = rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, rank)).astype(np.float32)
    u_anc = rng.normal(0.0, 1.0, size=(4, d_in)).astype(np.float32)
    x_anc = (rng.normal(0.0, 1.0, size=(64, 4)).astype(np.float32) @ u_anc).astype(np.float32)
    z_anc = x_anc @ lora_a
    p_z = compute_col_norm_projector_np(z_anc.astype(np.float64).T @ z_anc.astype(np.float64), energy_keep=0.99, max_block_frac=0.375, min_null_dims=8)
    assert p_z.shape == (rank, rank)

    x_tgt = rng.normal(0.0, 1.0, size=(64, d_in)).astype(np.float32)
    y_tgt = rng.normal(0.0, 1.0, size=(64, d_out)).astype(np.float32)

    try:
        import mlx.core  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        pass
    else:
        return _run_native_mlx_loop(lora_a, p_z, x_anc, x_tgt, y_tgt)

    # Pure-NumPy fallback on non-Apple-Silicon hosts (exact same LEFT-mul math)
    z_tgt = x_tgt @ lora_a
    b_init = np.zeros((rank, d_out), dtype=np.float32)
    b_nsl, b_fr = b_init.copy(), b_init.copy()
    st_nsl: dict[str, Any] = {}
    st_fr: dict[str, Any] = {}

    for _ in range(30):
        g_fr = (2.0 / len(z_tgt)) * (z_tgt.T @ (z_tgt @ b_fr - y_tgt))
        b_fr = _adamw_step_np(b_fr, g_fr, st_fr)

        g_nsl = p_z @ ((2.0 / len(z_tgt)) * (z_tgt.T @ (z_tgt @ b_nsl - y_tgt)))
        b_nsl = _adamw_step_np(b_nsl, g_nsl, st_nsl)
        b_nsl = b_init + p_z @ (b_nsl - b_init)

    leak_np = float(np.linalg.norm((np.eye(rank, dtype=np.float32) - p_z) @ b_nsl))
    drift_nsl = float(np.sqrt(np.mean((z_anc @ b_nsl) ** 2)))
    drift_fr = float(np.sqrt(np.mean((z_anc @ b_fr) ** 2)))
    suppression_pct = 100.0 * (1.0 - drift_nsl / max(drift_fr, 1e-12))
    assert leak_np < 1e-5, f"FP32 left-mul null-space leak too high: {leak_np}"
    assert suppression_pct > 99.0, f"Expected >99% anchor drift suppression, got {suppression_pct:.2f}%"
    return {
        "ok": True,
        "backend": "numpy",
        "layout": "mlx_lm [r, out] LEFT-mul (P_z @ lora_b)",
        "anchor_drift_rms_nullspace_lora": round(drift_nsl, 8),
        "anchor_drift_rms_unconstrained": round(drift_fr, 6),
        "anchor_drift_suppression_pct": round(suppression_pct, 4),
        "max_nullspace_leak_fp32_l2": round(leak_np, 8),
        "max_nullspace_leak_l2": round(leak_np, 8),
        "null_frac": round(float(np.trace(p_z)) / rank, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Apple Silicon MLX / NumPy NullSpace-LoRA quickstart")
    ap.add_argument("--smoke", action="store_true", help="Run fast offline LEFT-mul NullSpace-LoRA smoke verification (<2s)")
    _ = ap.parse_args()
    print(json.dumps(run_smoke(), indent=2))


if __name__ == "__main__":
    main()
