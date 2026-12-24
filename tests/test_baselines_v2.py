"""CPU-CI unit tests for v2.0.0 baselines (LoRA-Null-v2, OPLoRA, LoRI-S), MODEL_SPECS, zero-torch --help, and offload/restore."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from benchmarks import _common_v2 as v2
from benchmarks import baselines_nullspace as bl
from benchmarks import v2_shootout

REPO_ROOT = Path(__file__).resolve().parent.parent


class _MiniLora(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int) -> None:
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class _MiniNet(nn.Module):
    def __init__(self, n_layers: int = 4, d_in: int = 32, d_out: int = 48, r: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MiniLora(d_in, d_out, r) for _ in range(n_layers)])
        self.register_buffer("inv_freq", torch.arange(8, dtype=torch.float32), persistent=False)


@pytest.mark.parametrize(
    "script_rel",
    [
        "benchmarks/_common_v2.py",
        "benchmarks/baselines_nullspace.py",
        "benchmarks/v2_shootout.py",
        "benchmarks/_stats_v2.py",
        "benchmarks/_sandbox_broker.py",
        "benchmarks/v2_watchdog.py",
        "benchmarks/v2_sft_continual.py",
        "benchmarks/v2_rlvr_grpo.py",
        "benchmarks/v2_ablations.py",
        "scripts/generate_paper_figures.py",
        "scripts/export_paper_numbers.py",
        "scripts/_figure_data.py",
        "scripts/verify_anon_pdf.py",
    ],
)
def test_zero_torch_cli_help(script_rel: str) -> None:
    """Every v2 benchmark & paper script must serve --help with pre-poisoned optional deps absent."""
    script_p = REPO_ROOT / script_rel
    banned_mods = (
        "torch",
        "peft",
        "transformers",
        "datasets",
        "vllm",
        "sympy",
        "nltk",
        "langdetect",
        "scipy",
        "matplotlib",
        "PIL",
        "huggingface_hub",
        "safetensors",
        "pynvml",
        "mlx",
    )
    probe = (
        "import runpy, sys\n"
        f"for _m in {banned_mods!r}:\n"
        "    sys.modules[_m] = None\n"
        f"sys.argv = [{str(script_p)!r}, '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(script_p)!r}, run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    assert e.code == 0\n"
    )
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    cp = subprocess.run([sys.executable, "-B", "-c", probe], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0, f"{script_rel} failed: stdout={cp.stdout}\nstderr={cp.stderr}"


def test_model_specs_locks() -> None:
    assert v2.ACTIVE_MODELS == ("qwen25_7b", "llama31_8b")
    assert "NousResearch/Meta-Llama-3.1-8B-Instruct" not in str(v2.MODEL_SPECS)
    assert "Mistral-7B-Instruct-v0.3" not in str(v2.MODEL_SPECS)
    l_spec = v2.MODEL_SPECS["llama31_8b"]
    assert l_spec["model_id"] == "unsloth/Meta-Llama-3.1-8B-Instruct"
    assert l_spec["padding_side"] == "right"
    assert l_spec["pad_token_id"] == 128004
    assert l_spec["eos_token_ids"] == (128001, 128008, 128009)
    assert l_spec["date_string"] == "26 Jul 2024"
    q_spec = v2.MODEL_SPECS["qwen25_7b"]
    assert q_spec["qwen_post_eos_nl"] == 198
    assert q_spec["num_lora_modules"] == 196
    o_spec = v2.MODEL_SPECS["olmo3_7b"]
    assert o_spec["eos_token_ids"] == (100257, 100265)
    assert o_spec["kv_dim"] == 1024 and o_spec["pad_token_id"] == 100277


def test_lora_null_tier2_unscaling_and_step2_identity() -> None:
    """Verify QR(V_m / col_rms) unscaling on 1e4 column-skewed rank-deficient X and Step-2 Qh @ U_null.T identity."""
    g = torch.Generator().manual_seed(101)
    d_in, d_out, r = 64, 48, 8
    # Construct X with exact (d_in - r) rank + 1e4 column scale skew
    basis, _ = torch.linalg.qr(torch.randn(d_in, d_in - r, generator=g, dtype=torch.float64), mode="reduced")
    coeffs = torch.randn(200, d_in - r, generator=g, dtype=torch.float64)
    col_scales = torch.logspace(0.0, 4.0, steps=d_in, dtype=torch.float64)
    x_raw = (coeffs @ basis.T) * col_scales[None, :]
    x_chunks = [x_raw[:100].to(torch.float32), x_raw[100:].to(torch.float32)]

    for m_init in (r, 4 * r):
        u_null, meta = bl.solve_lora_null_tier2_wide(x_chunks, r=r, m_init=m_init)
        assert u_null.shape == (d_in, r) and u_null.dtype == torch.float32
        # Check exact nullity on original UNSCALED X!
        w0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float32) * 0.02
        a0, s2m = bl.lora_null_step2_module_init(w0, u_null, r=r, lora_alpha=2 * r)
        assert a0.shape == (r, d_in)
        assert s2m["step2_id_err"] < 1e-5
        leak = float(torch.linalg.norm(a0.double() @ x_raw.T).item())
        denom = float(torch.linalg.norm(a0.double()).item() * torch.linalg.norm(x_raw).item())
        assert leak / max(denom, 1e-12) < 1e-6, f"Tier-2 unscaling failed for m_init={m_init}: rel_leak={leak/denom:.2e}"
        assert meta["rho_null"] < 1e-5


def test_oplora_hybrid_fp64_svd_and_form_c_vs_b() -> None:
    """Verify OPLoRA FP64 fallback on s_1/s_k = 3333, k_eff clamping, and 5-step Form C vs Form B < 1e-6."""
    g = torch.Generator().manual_seed(202)
    d_out, d_in, r = 64, 96, 8
    u0, _ = torch.linalg.qr(torch.randn(d_out, d_out, generator=g, dtype=torch.float64))
    v0, _ = torch.linalg.qr(torch.randn(d_in, d_out, generator=g, dtype=torch.float64), mode="reduced")
    # Build singular values with kappa_k = 3333 (> 20.0 -> forces FP64 Gram-eigh!)
    sv = torch.linspace(3333.0, 1.0, steps=16, dtype=torch.float64)
    sv = torch.cat([sv, torch.linspace(0.5, 0.05, steps=d_out - 16, dtype=torch.float64)])
    w0 = (u0 * sv[None, :]) @ v0.T

    u_k, v_k, meta = bl.compute_oplora_layer_svd(w0.to(torch.float32), k=128, r=r, kappa_fp64_threshold=20.0)
    assert int(meta["k_eff"]) == min(128, d_out // 4, d_out - r) == 16
    assert meta["used_fp64"] == 1.0
    assert meta["orth_u"] < 1e-5 and meta["orth_v"] < 1e-5 and meta["svd_rel"] < 1e-5

    rel_cb = v2_shootout._verify_oplora_form_c_vs_b_5step(w0.to(torch.float32), u_k, v_k, r=r, lora_alpha=2 * r)
    assert rel_cb < 1e-6

    # Verify Form C retraction residuals on a multi-layer model
    net = _MiniNet(n_layers=2, d_in=d_in, d_out=d_out, r=r)
    facs = {}
    for name, _, _ in __import__("nullspace_lora.arm_f", fromlist=["_iter_lora_modules"])._iter_lora_modules(net):
        nk = __import__("nullspace_lora.arm_f", fromlist=["normalize_lora_module_key"]).normalize_lora_module_key(name)
        facs[nk] = (u_k, v_k)
    bl.retract_oplora_form_c(net, facs, project_grads=False)
    res = bl.measure_oplora_residuals(net, facs)
    assert res["rho_l"] < 1e-6 and res["rho_r"] < 1e-6


def test_lori_s_exact_90pct_mask_and_untouched_masked_entries() -> None:
    g = torch.Generator().manual_seed(303)
    net = _MiniNet(n_layers=5, d_in=64, d_out=125, r=16)  # 10,000 exact trainable B entries -> exact 0.90000
    for _, _, lb in __import__("nullspace_lora.arm_f", fromlist=["_iter_lora_modules"])._iter_lora_modules(net):
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g))
    masks, meta = bl.extract_lori_s_mask(net, sparsity=0.90)
    assert 0.89999 <= meta["exact_mask_zero_frac"] <= 0.90001

    # Verify prev_b preservation on ~M_t and exact zeroing when prev_b=None
    prev_b = {k: torch.full_like(m, 7.25, dtype=torch.float32) for k, m in masks.items()}
    bl.apply_lori_s_mask_(net, masks, grad_only=False, prev_b=prev_b)
    from nullspace_lora import arm_f

    for mn, _, lb in arm_f._iter_lora_modules(net):
        nk = arm_f.normalize_lora_module_key(mn)
        m = masks[nk]
        assert torch.equal(lb.weight.data[~m], prev_b[nk][~m])
    bl.apply_lori_s_mask_(net, masks, grad_only=False, prev_b=None)
    for mn, _, lb in arm_f._iter_lora_modules(net):
        nk = arm_f.normalize_lora_module_key(mn)
        m = masks[nk]
        assert torch.equal(lb.weight.data[~m], torch.zeros_like(lb.weight.data[~m]))


def test_offload_and_restore_dispatch_spy_and_5step_adamw_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify non_blocking=False, CPU step vs capturable/fused, base_cpu_shadow 0-copy, and 0.0 5-step AdamW parity."""
    g = torch.Generator().manual_seed(404)
    net_ref = _MiniNet(n_layers=2, d_in=16, d_out=16, r=4)
    net_off = _MiniNet(n_layers=2, d_in=16, d_out=16, r=4)
    net_off.load_state_dict(net_ref.state_dict())

    for n, p in net_ref.named_parameters():
        p.requires_grad_("lora_B" in n)
    for n, p in net_off.named_parameters():
        p.requires_grad_("lora_B" in n)

    base_shadow = {n: p.detach().clone() for n, p in net_off.named_parameters() if not p.requires_grad and "lora_" not in n}
    # Verify lora_A in base_cpu_shadow fails closed (P0-9 guard)
    bad_shadow = {n: p.detach().clone() for n, p in net_off.named_parameters() if not p.requires_grad}
    with pytest.raises(AssertionError):
        v2.offload_trainer_to_cpu(net_off, torch.optim.AdamW([p for p in net_off.parameters() if p.requires_grad]), base_cpu_shadow=bad_shadow, device_sync=False)
    opt_ref = torch.optim.AdamW([p for p in net_ref.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)
    opt_off = torch.optim.AdamW([p for p in net_off.parameters() if p.requires_grad], lr=1e-3, weight_decay=0.0)

    # Intercept Tensor.to calls to verify non_blocking=False and step placement policy
    to_calls: list[tuple[Any, Any]] = []
    orig_to = torch.Tensor.to

    def _spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if "non_blocking" in kwargs:
            assert kwargs["non_blocking"] is False, f"Expected non_blocking=False, got {kwargs}"
        dev_arg = kwargs.get("device")
        to_calls.append((dev_arg, kwargs.get("non_blocking")))
        # Simulate synthetic cuda:0 target safely on CPU-only host
        if dev_arg is not None and str(dev_arg).startswith("cuda"):
            kwargs = {**kwargs, "device": torch.device("cpu")}
        return orig_to(self, *args, **kwargs)

    # Run 5 identical AdamW steps with offload/restore round-trip after step 2
    for step in range(5):
        grads = [torch.randn(p.shape, generator=g) for p in net_ref.parameters() if p.requires_grad]
        opt_ref.zero_grad(set_to_none=True)
        opt_off.zero_grad(set_to_none=True)
        for p, gr in zip([p for p in net_ref.parameters() if p.requires_grad], grads, strict=True):
            p.grad = gr.clone()
        for p, gr in zip([p for p in net_off.parameters() if p.requires_grad], grads, strict=True):
            p.grad = gr.clone()
        opt_ref.step()
        opt_off.step()

        if step == 2:
            with monkeypatch.context() as mp:
                mp.setattr(torch.Tensor, "to", _spy_to)
                v2.offload_trainer_to_cpu(net_off, opt_off, base_cpu_shadow=base_shadow, device_sync=False)
                # Confirm base_cpu_shadow zero-copy swap worked
                for n, p in net_off.named_parameters():
                    if n in base_shadow:
                        assert p.data.data_ptr() == base_shadow[n].data_ptr()
                # Restore targeting synthetic cuda:0; default AdamW must keep state['step'] on CPU!
                v2.restore_trainer_to_cuda(net_off, opt_off, device="cuda:0")
                for st in opt_off.state.values():
                    assert st["step"].device.type == "cpu"
                # Verify capturable=True requests target device for state['step']
                opt_off.param_groups[0]["capturable"] = True
                to_calls.clear()
                v2.restore_trainer_to_cuda(net_off, opt_off, device="cuda:0")
                assert any(str(d) == "cuda:0" for d, _ in to_calls)
                opt_off.param_groups[0]["capturable"] = False

    # Exact 0.0 5-step AdamW parity!
    for (_, p1), (_, p2) in zip(net_ref.named_parameters(), net_off.named_parameters(), strict=True):
        assert torch.equal(p1.data, p2.data)


def test_lori_s_fail_closed_prev_b_and_lora_null_delta_ba() -> None:
    """Verify P0-10 fail-closed KeyError on missing prev_b key and P0-2 Ablation 3E delta_ba W_1 @ U_null."""
    g = torch.Generator().manual_seed(505)
    net = _MiniNet(n_layers=2, d_in=32, d_out=48, r=8)
    for _, _, lb in __import__("nullspace_lora.arm_f", fromlist=["_iter_lora_modules"])._iter_lora_modules(net):
        lb.weight.data.copy_(torch.randn(lb.weight.shape, generator=g))
    masks, _ = bl.extract_lori_s_mask(net, sparsity=0.90)
    partial_prev = {next(iter(masks)): torch.zeros(48, 8)}
    with pytest.raises(KeyError):
        bl.apply_lori_s_mask_(net, masks, grad_only=False, prev_b=partial_prev)

    # Ablation 3E: (W_0 + delta_ba) @ U_null exact step2 identity & nullity on X_raw
    d_in, d_out, r = 48, 32, 8
    basis, _ = torch.linalg.qr(torch.randn(d_in, d_in - r, generator=g, dtype=torch.float64), mode="reduced")
    x_raw = torch.randn(120, d_in - r, generator=g, dtype=torch.float64) @ basis.T
    u_null, _ = bl.solve_lora_null_tier2_wide([x_raw.float()], r=r, m_init=2 * r)
    w0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float32) * 0.02
    delta_ba = torch.randn(d_out, d_in, generator=g, dtype=torch.float32) * 0.01
    a0, s2m = bl.lora_null_step2_module_init(w0, u_null, r=r, lora_alpha=2 * r, delta_ba=delta_ba)
    assert s2m["step2_id_err"] < 1e-5
    leak = float(torch.linalg.norm(a0.double() @ x_raw.T).item())
    denom = float(torch.linalg.norm(a0.double()).item() * torch.linalg.norm(x_raw).item())
    assert leak / max(denom, 1e-12) < 1e-6


def test_olora_multi_adapter_delta_w_and_concat_parity(tmp_path: Path) -> None:
    """Verify P0-4 multi-adapter compute_delta_w_frob_sq cross-term & save_padded_or_concat_peft_adapter parity < 1e-6."""
    g = torch.Generator().manual_seed(606)

    class _MultiLoraMod(nn.Module):
        def __init__(self, d_in: int = 24, d_out: int = 32) -> None:
            super().__init__()
            self.base_layer = nn.Linear(d_in, d_out, bias=False)
            self.lora_A = nn.ModuleDict({"t0": nn.Linear(d_in, 8, bias=False), "t1": nn.Linear(d_in, 8, bias=False), "default": nn.Linear(d_in, 32, bias=False)})
            self.lora_B = nn.ModuleDict({"t0": nn.Linear(8, d_out, bias=False), "t1": nn.Linear(8, d_out, bias=False), "default": nn.Linear(32, d_out, bias=False)})
            self.scaling = {"t0": 2.0, "t1": 2.0, "default": 2.0}
            self.active_adapters = ["t0", "t1"]

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base_layer(x)
            for an in self.active_adapters:
                y = y + self.scaling[an] * self.lora_B[an](self.lora_A[an](x))
            return y

    class _MultiWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MultiLoraMod(), _MultiLoraMod()])

    m = _MultiWrap()
    with torch.no_grad():
        for mod in m.layers:
            for an in ("t0", "t1"):
                mod.lora_A[an].weight.copy_(torch.randn(mod.lora_A[an].weight.shape, generator=g) * 0.1)
                mod.lora_B[an].weight.copy_(torch.randn(mod.lora_B[an].weight.shape, generator=g) * 0.1)

    # Exact FP64 ground truth including cross-term 2 * <s0 B0 A0, s1 B1 A1>
    expected_dw = 0.0
    for mod in m.layers:
        eff = 2.0 * (mod.lora_B["t0"].weight.double() @ mod.lora_A["t0"].weight.double()) + 2.0 * (mod.lora_B["t1"].weight.double() @ mod.lora_A["t1"].weight.double())
        expected_dw += float((eff * eff).sum().item())
    got_dw = v2.compute_delta_w_frob_sq(m)
    assert abs(got_dw - expected_dw) <= 1e-5 * expected_dw

    ad_dir = tmp_path / "olora_concat"
    bl.save_padded_or_concat_peft_adapter(m, ad_dir, base_model_id="dummy/model", adapter_names=("t0", "t1"), target_r=32, target_alpha=64)
    x = torch.randn(4, 24, generator=g)
    y_multi = m.layers[0](x)
    bl.load_stripped_peft_adapter(m, ad_dir, adapter_name="default")
    m.layers[0].active_adapters = ["default"]
    y_concat = m.layers[0](x)
    assert float((y_multi - y_concat).abs().max().item()) < 1e-6


def test_sqa_canonical_stats_v2_watchdog_and_sandbox_ast(tmp_path: Path) -> None:
    """Verify P0-5 StrategyQA canonicalizer/scorer, _stats_v2, v2_watchdog, and _sandbox_broker AST whitelist + pre-torch guard."""
    from benchmarks import _sandbox_broker as sb
    from benchmarks import _stats_v2 as st2
    from benchmarks import v2_watchdog as wd

    # P0-5 StrategyQA
    assert v2.canonical_sqa_answer("No") == "No"
    assert v2.canonical_sqa_answer("yes") == "Yes"
    assert v2.canonical_sqa_answer(False) == "No"
    assert v2.canonical_sqa_answer(True) == "Yes"
    with pytest.raises(ValueError):
        v2.canonical_sqa_answer("maybe")
    sq = v2.score_t4_sqa_v2([{"answer": "No"}, {"answer": True}], ["**Facts:** A fact.\n**Answer:** No", "Facts: Another.\nAnswer: Yes"])
    assert sq["strict_em"] == 1.0 and sq["relaxed_em"] == 1.0

    # _stats_v2
    t2 = st2.paired_t_test([1.0, 2.0, 3.0], [0.0, 0.5, 1.0])
    assert t2["df"] == 2 and t2["t_stat"] > 0 and 0.0 < t2["p_2s"] < 1.0
    t1 = st2.paired_t_test([2.0, 3.0], [1.0, 1.5])
    assert t1["df"] == 1 and 0.0 < t1["p_2s"] < 1.0
    t5 = st2.paired_t_test([2.0, 2.2, 2.5, 2.1, 2.4, 2.3], [1.0, 1.1, 1.0, 1.2, 1.1, 1.0])
    assert t5["df"] == 5 and t5["p_2s"] < 0.01
    assert 0.0 < st2.wilcoxon_signed_rank([1.0, 2.0, 3.0, 4.0, 5.0], [0.1, 0.2, 0.3, 0.4, 0.5])["p_1s_greater"] < 0.05
    mc = st2.mcnemar_newcombe_cc([0, 0, 0, 1, 1], [1, 1, 1, 1, 0])
    assert mc["n01_arm_only"] == 3 and mc["n10_ref_only"] == 1 and mc["newcombe_ci95"][0] < mc["diff_arm_minus_ref"] < mc["newcombe_ci95"][1]
    hb = st2.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
    assert abs(hb["a"]["p_holm"] - 0.03) < 1e-12 and abs(hb["b"]["p_holm"] - 0.08) < 1e-12 and abs(hb["c"]["p_holm"] - 0.20) < 1e-12
    uns = st2.summarize_unseen_seeds({"s42": {"v": 1.0}, "s137": {"v": 2.0}, "s2026": {"v": 4.0}}, unseen_seeds=(137, 2026), metric_extractor=lambda d: d["v"])
    assert uns["mean"] == 3.0 and len(uns["per_seed"]) == 2

    # v2_watchdog
    assert wd.check_pause_requested(tmp_path) is None
    wd.write_pause_requested(tmp_path, {"reason": "test"})
    assert wd.check_pause_requested(tmp_path)["reason"] == "test"

    # _sandbox_broker AST whitelist & pre-torch guard (torch is imported in this test module!)
    assert sb.ast_whitelist_check("sqrt(8) + (1+(4/5))") is True
    for bad_expr in ("(1).__class__", "(lambda x: x)(1)", "__import__('os')", "2**(2**50)", "2**2000"):
        assert sb.ast_whitelist_check(bad_expr) is False, bad_expr
    with pytest.raises(RuntimeError):
        sb.SandboxBrokerClient(require_pre_torch=True)
