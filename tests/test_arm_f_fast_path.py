"""CPU-CI unit tests for nullspace_lora.arm_f v2 fast path, sync traps, k_cap<=0, and B_0!=0 fail-closed guards."""
from __future__ import annotations

import inspect
import math
from typing import Any

import pytest
import torch
import torch.nn as nn

from nullspace_lora import arm_f


class _MiniLoraLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=False, dtype=dtype)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False, dtype=dtype)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False, dtype=dtype)})


class _MiniModel(nn.Module):
    def __init__(self, n_layers: int = 8, d_in: int = 24, d_out: int = 32, r: int = 16, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MiniLoraLayer(d_in, d_out, r, dtype=dtype) for _ in range(n_layers)])


def _random_projectors(model: nn.Module, r: int, k: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    projs: dict[str, torch.Tensor] = {}
    for name, _, _ in arm_f._iter_lora_modules(model):
        nk = arm_f.normalize_lora_module_key(name)
        q, _ = torch.linalg.qr(torch.randn(r, k, generator=g, dtype=torch.float64), mode="reduced")
        p_z = (torch.eye(r, dtype=torch.float64) - q @ q.T).to(dtype=torch.float32).contiguous()
        projs[nk] = p_z
    return projs


def test_default_return_ratio_is_true() -> None:
    assert inspect.signature(arm_f.project_lora_b_grads).parameters["return_ratio"].default is True
    assert inspect.signature(arm_f.project_lora_b_step).parameters["return_ratio"].default is True


def test_zero_syncs_fast_path_and_o1_syncs_ref_path(monkeypatch: pytest.MonkeyPatch) -> None:
    r = 16
    model = _MiniModel(n_layers=10, d_in=24, d_out=32, r=r)
    projs = _random_projectors(model, r=r, k=6, seed=11)
    g = torch.Generator().manual_seed(22)
    b0: dict[str, torch.Tensor] = {}
    for name, _, lb in arm_f._iter_lora_modules(model):
        nk = arm_f.normalize_lora_module_key(name)
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g))
        lb.weight.grad = torch.randn(lb.weight.shape, generator=g)
        b0[nk] = torch.randn(lb.weight.shape, generator=g)

    counts = {"item": 0, "tolist": 0, "numpy": 0, "to": 0}
    orig_item, orig_tolist, orig_numpy, orig_to = torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.numpy, torch.Tensor.to

    def _wrap_item(self: torch.Tensor, *a: Any, **kw: Any) -> Any:
        counts["item"] += 1
        return orig_item(self, *a, **kw)

    def _wrap_tolist(self: torch.Tensor, *a: Any, **kw: Any) -> Any:
        counts["tolist"] += 1
        return orig_tolist(self, *a, **kw)

    def _wrap_numpy(self: torch.Tensor, *a: Any, **kw: Any) -> Any:
        counts["numpy"] += 1
        return orig_numpy(self, *a, **kw)

    def _wrap_to(self: torch.Tensor, *a: Any, **kw: Any) -> Any:
        counts["to"] += 1
        return orig_to(self, *a, **kw)

    monkeypatch.setattr(torch.Tensor, "item", _wrap_item)
    monkeypatch.setattr(torch.Tensor, "tolist", _wrap_tolist)
    monkeypatch.setattr(torch.Tensor, "numpy", _wrap_numpy)
    monkeypatch.setattr(torch.Tensor, "to", _wrap_to)

    # return_ratio=False: strictly ZERO .item()/.tolist()/.numpy()/.to() calls across all 10 layers!
    res_g_fast = arm_f.project_lora_b_grads(model, projs, return_ratio=False)
    res_s_fast = arm_f.project_lora_b_step(model, projs, baseline_b=b0, return_ratio=False)
    assert res_g_fast == 1.0 and res_s_fast == 1.0
    assert counts == {"item": 0, "tolist": 0, "numpy": 0, "to": 0}, counts

    # return_ratio=True: O(1) <= 2 .tolist() calls total across all 10 layers (1 per function), 0 .item()/.numpy()/.to()!
    for _, _, lb in arm_f._iter_lora_modules(model):
        lb.weight.grad = torch.randn(lb.weight.shape, generator=g)
    res_g_ref = arm_f.project_lora_b_grads(model, projs, return_ratio=True)
    res_s_ref = arm_f.project_lora_b_step(model, projs, baseline_b=b0, return_ratio=True)
    assert 0.0 < res_g_ref <= 1.0001 and 0.0 < res_s_ref <= 1.0001
    assert counts["item"] == 0 and counts["numpy"] == 0 and counts["to"] == 0
    assert counts["tolist"] == 2, counts


def test_bitwise_exact_parity_fast_vs_ref_and_prev_b_update() -> None:
    r = 16
    m_fast = _MiniModel(n_layers=6, d_in=20, d_out=28, r=r)
    m_ref = _MiniModel(n_layers=6, d_in=20, d_out=28, r=r)
    projs = _random_projectors(m_fast, r=r, k=6, seed=33)
    g = torch.Generator().manual_seed(44)

    b0: dict[str, torch.Tensor] = {}
    prev_fast: dict[str, torch.Tensor] = {}
    prev_ref: dict[str, torch.Tensor] = {}
    for (mn, _, lb_f), (_, _, lb_r) in zip(arm_f._iter_lora_modules(m_fast), arm_f._iter_lora_modules(m_ref), strict=True):
        nk = arm_f.normalize_lora_module_key(mn)
        w = torch.randn(lb_f.weight.shape, generator=g)
        gr = torch.randn(lb_f.weight.shape, generator=g)
        base = torch.randn(lb_f.weight.shape, generator=g)
        lb_f.weight.data.copy_(w)
        lb_r.weight.data.copy_(w)
        lb_f.weight.grad = gr.clone()
        lb_r.weight.grad = gr.clone()
        b0[nk] = base
        prev_fast[nk] = base.clone()
        prev_ref[nk] = base.clone()

    arm_f.project_lora_b_grads(m_fast, projs, return_ratio=False)
    arm_f.project_lora_b_grads(m_ref, projs, return_ratio=True)
    arm_f.project_lora_b_step(m_fast, projs, baseline_b=b0, prev_b=prev_fast, update_prev_b=True, return_ratio=False)
    arm_f.project_lora_b_step(m_ref, projs, baseline_b=b0, prev_b=prev_ref, update_prev_b=True, return_ratio=True)

    for (mn, _, lb_f), (_, _, lb_r) in zip(arm_f._iter_lora_modules(m_fast), arm_f._iter_lora_modules(m_ref), strict=True):
        nk = arm_f.normalize_lora_module_key(mn)
        assert torch.equal(lb_f.weight.grad, lb_r.weight.grad)
        assert torch.equal(lb_f.weight.data, lb_r.weight.data)
        assert torch.equal(prev_fast[nk], lb_f.weight.data)
        assert torch.equal(prev_fast[nk], prev_ref[nk])


def test_resolve_b_key_prefix_normalization_and_fail_closed() -> None:
    model = _MiniModel(n_layers=2, d_in=16, d_out=16, r=8)
    projs = _random_projectors(model, r=8, k=3, seed=55)
    norm_b0 = {arm_f.normalize_lora_module_key(mn): torch.ones_like(lb.weight) for mn, _, lb in arm_f._iter_lora_modules(model)}
    norm_b0_w = {f"{arm_f.normalize_lora_module_key(mn)}.lora_B.weight": torch.ones_like(lb.weight) for mn, _, lb in arm_f._iter_lora_modules(model)}

    # Normalized lookup succeeds when live PEFT mod_name carries base_model.model. prefix while reloaded b0 is normalized
    for mn, _, _ in arm_f._iter_lora_modules(model):
        peft_mod = f"base_model.model.{mn}"
        assert arm_f._resolve_b_key(peft_mod, norm_b0) == arm_f.normalize_lora_module_key(mn)
        assert arm_f._resolve_b_key(peft_mod, norm_b0_w) == f"{arm_f.normalize_lora_module_key(mn)}.lora_B.weight"

    arm_f.project_lora_b_step(model, projs, baseline_b=norm_b0, return_ratio=False)

    # Missing key in non-None baseline_b MUST fail closed with KeyError (never silently zero B_0 P_z^perp!)
    incomplete_b0 = {"unrelated.module.key": torch.zeros(16, 8)}
    with pytest.raises(KeyError):
        arm_f.project_lora_b_step(model, projs, baseline_b=incomplete_b0, return_ratio=False)


def test_k_cap_le_zero_exact_identity_short_circuit() -> None:
    r = 16
    g = torch.Generator().manual_seed(66)
    z = torch.randn(128, r, generator=g, dtype=torch.float64)
    gram = z.T @ z

    for mbf, min_null in ((0.0, 4), (-0.2, 4), (0.01, 4), (0.5, r), (0.5, r + 4)):
        p_z, meta = arm_f.compute_col_norm_nullspace_projector(gram, energy_keep=0.80, max_block_frac=mbf, min_null_dims=min_null)
        assert torch.equal(p_z, torch.eye(r, dtype=torch.float32))
        assert meta["blocked_dims"] == 0.0
        assert meta["null_dims"] == float(r)
        assert meta["retained_frac"] == 1.0


def test_b0_nonzero_with_weight_decay_preserves_b0_perp_and_bf16_safe() -> None:
    r = 16
    model = _MiniModel(n_layers=2, d_in=16, d_out=24, r=r, dtype=torch.float32)
    projs = _random_projectors(model, r=r, k=6, seed=77)
    g = torch.Generator().manual_seed(88)
    b0: dict[str, torch.Tensor] = {}
    for mn, _, lb in arm_f._iter_lora_modules(model):
        nk = arm_f.normalize_lora_module_key(mn)
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g))
        b0[nk] = lb.weight.detach().clone()

    opt = torch.optim.AdamW([lb.weight for _, _, lb in arm_f._iter_lora_modules(model)], lr=1e-2, weight_decay=0.05)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        for _, _, lb in arm_f._iter_lora_modules(model):
            lb.weight.grad = torch.randn(lb.weight.shape, generator=g)
        arm_f.project_lora_b_grads(model, projs, return_ratio=False)
        opt.step()
        arm_f.project_lora_b_step(model, projs, baseline_b=b0, return_ratio=False)

    for mn, _, lb in arm_f._iter_lora_modules(model):
        nk = arm_f.normalize_lora_module_key(mn)
        q_perp = torch.eye(r, dtype=torch.float32) - projs[nk]
        err = float(torch.linalg.norm((lb.weight.detach() - b0[nk]) @ q_perp).item())
        assert err < 1e-5, f"B_0!=0 off-subspace preservation failed under wd=0.05: {err}"

    # BF16 weight/grad must execute cleanly with zero UnboundLocalError
    m_bf16 = _MiniModel(n_layers=2, d_in=16, d_out=24, r=r, dtype=torch.bfloat16)
    for _, _, lb in arm_f._iter_lora_modules(m_bf16):
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g).to(torch.bfloat16))
        lb.weight.grad = torch.randn(lb.weight.shape, generator=g).to(torch.bfloat16)
    arm_f.project_lora_b_grads(m_bf16, projs, return_ratio=False)
    ratio = arm_f.project_lora_b_step(m_bf16, projs, baseline_b=None, return_ratio=True)
    assert math.isfinite(ratio) and 0.0 <= ratio <= 1.001


def test_explicit_fast_kwargs_load_pz_strict_and_extended_arcsin(tmp_path: Any) -> None:
    """Verify explicit fast kwargs, load_pz_strict header validation, and 5 extended arcsin fields + key normalization."""
    from benchmarks import _common_v2 as v2
    from benchmarks import baselines_nullspace as bl
    from safetensors.torch import save_file

    r = 16
    model = _MiniModel(n_layers=2, d_in=16, d_out=24, r=r)
    projs = _random_projectors(model, r=r, k=6, seed=91)
    g = torch.Generator().manual_seed(92)
    for _, _, lb in arm_f._iter_lora_modules(model):
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g))
    assert arm_f.project_lora_b_step(model, projs, baseline_b=None, prev_b=None, update_prev_b=False, return_ratio=False) == 1.0
    for mn, _, lb in arm_f._iter_lora_modules(model):
        nk = arm_f.normalize_lora_module_key(mn)
        q_perp = torch.eye(r) - projs[nk]
        assert float(torch.linalg.norm(lb.weight.detach() @ q_perp).item()) < 1e-5

    sha = arm_f.compute_lora_a_sha256(model)
    pz_p = tmp_path / "pz.safetensors"
    save_file({k: v.contiguous() for k, v in projs.items()}, str(pz_p), metadata={"a0_sha256": sha})
    pz_p.with_suffix(".meta.json").write_text(f'{{"a0_sha256": "{sha}"}}\n', encoding="utf-8")
    loaded, meta = v2.load_pz_strict(pz_p, expected_a0_sha256=sha)
    assert set(loaded) == set(projs) and meta["a0_sha256"] == sha
    with pytest.raises((AssertionError, ValueError)):
        v2.load_pz_strict(pz_p, expected_a0_sha256="0" * 64)
    pz_no_hdr = tmp_path / "pz_no_hdr.safetensors"
    save_file({k: v.contiguous() for k, v in projs.items()}, str(pz_no_hdr))
    pz_no_hdr.with_suffix(".meta.json").write_text(f'{{"a0_sha256": "{sha}"}}\n', encoding="utf-8")
    with pytest.raises((AssertionError, ValueError)):
        v2.load_pz_strict(pz_no_hdr, expected_a0_sha256=sha)

    d_outs_prefixed = {f"base_model.model.{k}": 24 for k in projs}
    th = bl.compute_d_out_weighted_arcsin_leak(projs, d_outs_prefixed)
    for fk in ("alpha_wt", "haar_at_alpha_wt", "n_saturated_k12", "max_diag_sd", "max_pq_op_norm", "frob_leak_wt"):
        assert fk in th and math.isfinite(float(th[fk]))
    assert abs(th["alpha_wt"] - (6.0 / 16.0)) < 1e-6
    with pytest.raises((AssertionError, KeyError)):
        bl.compute_d_out_weighted_arcsin_leak(projs, {"only_one": 24})
