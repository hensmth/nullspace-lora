"""CPU unit tests for Stage 5 Ablations (3A-3E): pure-WD delta pullback, factored 3E LoRA-Null, d_sin clamp, and Haar P_rand."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
from benchmarks import baselines_nullspace as bl
from benchmarks import v2_ablations as abl

from nullspace_lora import arm_f


class _MiniLoraLayer(nn.Module):
    def __init__(self, d_in: int = 32, d_out: int = 24, r: int = 8) -> None:
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        self.scaling = {"default": 2.0}


def test_ablation_3d_pure_wd_delta_pullback_vs_naive() -> None:
    torch.manual_seed(7)
    r, d_out = 16, 24
    g = torch.randn(64, r, dtype=torch.float64)
    pz, _ = arm_f.compute_col_norm_nullspace_projector(g.T @ g, max_block_frac=0.375)
    q_mat = torch.eye(r, dtype=torch.float32) - pz
    b0 = torch.randn(d_out, r, dtype=torch.float32) * 0.2

    # Simulate pure decoupled weight decay (g=0, wd=0.05, lr=1e-2)
    b_naive = b0.clone()
    b_delta = b0.clone()
    for _ in range(10):
        b_naive = (b_naive * (1.0 - 0.01 * 0.05)) @ pz
        b_delta = b0 + ((b_delta * (1.0 - 0.01 * 0.05)) - b0) @ pz

    denom = float(torch.linalg.norm(b0 @ q_mat).item())
    naive_drift = float(torch.linalg.norm((b_naive - b0) @ q_mat).item()) / denom
    delta_drift = float(torch.linalg.norm((b_delta - b0) @ q_mat).item()) / denom
    assert naive_drift > 0.99
    assert delta_drift < 1e-6


def test_ablation_3b_d_sin_clamped_no_nan() -> None:
    torch.manual_seed(11)
    q, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    # Slightly perturb scale > 1.0 to ensure sv clamping avoids NaN in sqrt(1 - sv^2)
    res_same = abl.compute_subspace_d_sin_rms({"l0": q}, {"l0": q * (1.0 + 1e-7)})
    assert math.isfinite(res_same["mean_d_sin_rms"]) and res_same["mean_d_sin_rms"] < 1e-6

    q2, _ = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64), mode="reduced")
    res_diff = abl.compute_subspace_d_sin_rms({"l0": q}, {"l0": q2})
    assert 0.0 < res_diff["mean_d_sin_rms"] <= 1.0


def test_ablation_3c_mezzadri_haar_projectors_idempotent_and_rank() -> None:
    projs = abl.make_mezzadri_haar_projectors(["l0", "l1"], r=32, k_block=12, seed=1234)
    for k in ("l0", "l1"):
        p = projs[k]
        assert p.shape == (32, 32)
        assert float(torch.linalg.norm(p - p.T).item()) < 1e-5
        assert float(torch.linalg.norm(p @ p - p).item()) < 1e-5
        assert abs(float(torch.trace(p).item()) - 20.0) < 1e-4


def test_ablation_3e_factored_delta_ba_matches_dense() -> None:
    torch.manual_seed(19)
    d_in, d_out, r = 48, 32, 8
    w0 = torch.randn(d_out, d_in, dtype=torch.float32) * 0.02
    u_null, _ = torch.linalg.qr(torch.randn(d_in, r, dtype=torch.float64), mode="reduced")
    u_null = u_null.to(torch.float32)
    la = torch.randn(r, d_in, dtype=torch.float32) * 0.05
    lb = torch.randn(d_out, r, dtype=torch.float32) * 0.05
    s = 2.0

    a_dense, m_dense = bl.lora_null_step2_module_init(w0, u_null, r=r, lora_alpha=2 * r, delta_ba=s * (lb @ la))
    a_fact, m_fact = bl.lora_null_step2_module_init(w0, u_null, r=r, lora_alpha=2 * r, delta_ba=(lb, la, s))
    assert float(torch.max(torch.abs(a_dense - a_fact)).item()) < 1e-5
    assert m_fact["step2_id_err"] < 1e-5
    assert m_dense["step2_id_err"] < 1e-5


def test_ablation_3a_conditional_gate_and_path_formatting(tmp_path: pytest.TempPathFactory) -> None:
    assert abl.should_run_3a_conditional_0625({"kl_256": {"kl_256_mean": 0.012}, "val_nll_256": 0.21, "vllm": {"sql_ex_100": {"ex_acc": 0.68}}}) is True
    assert abl.should_run_3a_conditional_0625({"kl_256": {"kl_256_mean": 0.008}, "val_nll_256": 0.21, "vllm": {"sql_ex_100": {"ex_acc": 0.65}}}) is False
    p = abl.build_ablation_pz_path(tmp_path, tag="fw", kx=64, mbf=0.375, ek=0.80, b0_sha256="abcdef0123456789")
    assert "mbf0375_ek080_b0abcdef012345.safetensors" in p.name
