"""CPU-CI numerical verification of Propositions 1-4, Llama-3.1/Qwen2.5 math extractor, bounded SymPy, and IFEval scorer."""
from __future__ import annotations

import math
import time

import torch
from benchmarks import _common_v2 as v2
from benchmarks import baselines_nullspace as bl

from nullspace_lora import arm_f


def test_proposition1_ostrowski_spectral_and_trace_bounds() -> None:
    """Verify Prop. 1 Ostrowski spectral & trace bounds across 12 skewed matrices + exact vanishing when rank(Z)<=k."""
    g = torch.Generator().manual_seed(1001)
    r, d_out, s = 16, 24, 2.0
    for trial in range(12):
        # Skewed column variances mimicking SwiGLU/BOS heterogeneity
        scales = torch.logspace(0.0, 2.0, steps=r, dtype=torch.float64)
        z = (torch.randn(r, 128, generator=g, dtype=torch.float64) * scales[:, None])
        g_z = z @ z.T
        p_z_32, meta = arm_f.compute_col_norm_nullspace_projector(g_z, energy_keep=0.80, max_block_frac=0.375, min_null_dims=4)
        p_z = p_z_32.to(dtype=torch.float64)
        k = int(meta["blocked_dims"])

        diag = torch.diag(g_z).clamp(min=1e-4)
        d_max = float(diag.max().item())
        kappa_d = d_max / float(diag.min().item())
        inv_sqrt = torch.rsqrt(diag)
        c_z = (g_z * inv_sqrt[:, None]) * inv_sqrt[None, :]
        c_z = 0.5 * (c_z + c_z.T)
        lam_c = torch.linalg.eigvalsh(c_z).flip(0).clamp(min=0.0)
        lam_g = torch.linalg.eigvalsh(0.5 * (g_z + g_z.T)).flip(0).clamp(min=0.0)

        db_tilde = torch.randn(d_out, r, generator=g, dtype=torch.float64) @ p_z
        lhs = (s**2) * float(((db_tilde @ z) ** 2).sum().item())
        frob_sq = float((db_tilde**2).sum().item())
        op_sq = float(torch.linalg.norm(db_tilde, ord=2).item() ** 2)

        rhs_spec_c = (s**2) * d_max * float(lam_c[k].item()) * frob_sq
        rhs_spec_g = (s**2) * kappa_d * float(lam_g[k].item()) * frob_sq
        rhs_tr_c = (s**2) * op_sq * d_max * float(lam_c[k:].sum().item())
        rhs_tr_g = (s**2) * op_sq * kappa_d * float(lam_g[k:].sum().item())

        assert lhs <= rhs_spec_c * (1.0 + 1e-6), f"Trial {trial}: spectral C bound violated"
        assert rhs_spec_c <= rhs_spec_g * (1.0 + 1e-6), f"Trial {trial}: Ostrowski C<=kappa*G violated"
        assert lhs <= rhs_tr_c * (1.0 + 1e-6), f"Trial {trial}: trace C bound violated"
        assert rhs_tr_c <= rhs_tr_g * (1.0 + 1e-6), f"Trial {trial}: trace C<=kappa*G violated"

    # Exact vanishing when rank(Z) <= k_cap and energy_keep >= 1.0
    u_low = torch.randn(r, 4, generator=g, dtype=torch.float64)
    z_low = u_low @ torch.randn(4, 64, generator=g, dtype=torch.float64)
    p_low, _ = arm_f.compute_col_norm_nullspace_projector(z_low @ z_low.T, energy_keep=1.0, max_block_frac=0.375, min_null_dims=4)
    db_low = torch.randn(d_out, r, generator=g, dtype=torch.float64) @ p_low.double()
    assert float(torch.linalg.norm(db_low @ z_low).item()) < 1e-5


def test_proposition2_arcsin_law_and_2d_step_only_strict_ascent() -> None:
    """Verify Prop. 2 universal arcsin 0.369144 + exact d_out-weighted formula + explicit 2D Adam-NSCL strict-ascent trap."""
    # Part B: exact universal finite-(r,k) Haar arcsin law
    l_iso = math.sqrt((1.0 - 2.0 / math.pi) * (12.0 / 32.0))
    assert abs(l_iso - 0.3691443963575) < 1e-11

    g = torch.Generator().manual_seed(2002)
    r, k = 32, 12
    q, _ = torch.linalg.qr(torch.randn(r, k, generator=g, dtype=torch.float64), mode="reduced")
    p_z = torch.eye(r, dtype=torch.float64) - q @ q.T
    th = bl.compute_d_out_weighted_arcsin_leak({"m0": p_z.float()}, {"m0": 4096})
    # Monte Carlo over 20,000 isotropic Gaussian rows matches exact Sheppard/Grothendieck arcsin formula within < 0.004
    g1 = torch.randn(20000, r, generator=g, dtype=torch.float64)
    step1 = torch.sign(g1 @ p_z)
    p_perp = torch.eye(r, dtype=torch.float64) - p_z
    emp_frob = math.sqrt(float(((step1 @ p_perp) ** 2).sum().item() / (step1**2).sum().item()))
    assert abs(emp_frob - th["frob_leak_wt"]) < 0.004, (emp_frob, th["frob_leak_wt"])

    # Part D: explicit 2D quadratic strict-ascent trap for step_only (Adam-NSCL) vs dual-projected (NullSpace-LoRA)
    # Feasible subspace is span(v) with P_z = v v^T, v = (0.6, 0.8)^T, b* = (-1.0, 0.5)^T
    b_star = torch.tensor([-1.0, 0.5], dtype=torch.float64)
    v = torch.tensor([0.6, 0.8], dtype=torch.float64)
    p2 = torch.outer(v, v)

    def _quad_loss(b: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((b - b_star) ** 2).sum()

    # Step 1 inner products at b=0: g_1 = -b_star = (1.0, -0.5), gbar_1 = P_z g_1 = 0.2 v
    g1_vec = -b_star
    gbar_1 = p2 @ g1_vec
    # step_only takes -Delta_1 = P_z sign(g_1) = -0.2 v -> <gbar_1, -Delta_1> = -0.04 < 0 (STRICT ASCENT)
    # dual takes -Delta_1 = P_z sign(gbar_1) = +1.4 v -> <gbar_1, -Delta_1> = +0.28 > 0
    ip_step_only = float(torch.dot(gbar_1, p2 @ torch.sign(g1_vec)).item())
    ip_dual = float(torch.dot(gbar_1, p2 @ torch.sign(gbar_1)).item())
    assert abs(ip_step_only - (-0.04)) < 1e-12
    assert abs(ip_dual - 0.28) < 1e-12

    # Run T=200 Adam(wd=0, lr=0.05) on both
    b_so = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt_so = torch.optim.Adam([b_so], lr=0.05)
    b_du = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    opt_du = torch.optim.Adam([b_du], lr=0.05)
    for _ in range(200):
        opt_so.zero_grad()
        _quad_loss(b_so).backward()
        opt_so.step()
        with torch.no_grad():
            b_so.copy_(p2 @ b_so)

        opt_du.zero_grad()
        _quad_loss(b_du).backward()
        with torch.no_grad():
            b_du.grad.copy_(p2 @ b_du.grad)
        opt_du.step()
        with torch.no_grad():
            b_du.copy_(p2 @ b_du)

    f0 = float(_quad_loss(torch.zeros(2, dtype=torch.float64)).item())
    f_so = float(_quad_loss(b_so.detach()).item())
    f_du = float(_quad_loss(b_du.detach()).item())
    f_spurious = float(_quad_loss(torch.tensor([0.375, 0.500], dtype=torch.float64)).item())
    assert abs(f0 - 0.625) < 1e-12
    assert abs(f_spurious - 0.9453125) < 1e-12
    assert f_so > f0 + 0.10, f"Expected strict ascent for step_only: f0={f0}, f_so={f_so}"
    assert abs(f_du - 0.605) < 1e-3, f"Expected dual-projected optimum 0.605, got {f_du}"


def test_proposition3_oversampling_and_spurious_kernel_lower_bound() -> None:
    """Verify Prop. 3 Matrix Bernstein oversampling ratios & Chebyshev/Jensen spurious-kernel HM(lambda) bound."""
    r = 32
    eta = 0.05
    ratio_qwen = (18944 * math.log(2 * 18944 / eta)) / (r * math.log(2 * r / eta))
    ratio_llama = (14336 * math.log(2 * 14336 / eta)) / (r * math.log(2 * r / eta))
    assert 1119.0 < ratio_qwen < 1121.0
    assert 829.0 < ratio_llama < 831.0

    # Spurious-kernel population leakage >= harmonic mean HM(lambda) > lambda_min when N < d_in
    g = torch.Generator().manual_seed(3003)
    d_in, n_samp = 64, 48
    m_ker = d_in - n_samp
    eig_pop = torch.tensor([(i + 1) ** (-1.0) for i in range(d_in)], dtype=torch.float64)
    hm_lam = float(d_in / (1.0 / eig_pop).sum().item())
    lam_min = float(eig_pop.min().item())
    assert hm_lam > 1.9 * lam_min  # 2*64/65 = 1.969x over lambda_min

    pop_leaks = []
    for _ in range(40):
        x = torch.randn(n_samp, d_in, generator=g, dtype=torch.float64) * torch.sqrt(eig_pop)[None, :]
        _, _, vh = torch.linalg.svd(x, full_matrices=True)
        u_ker = vh[n_samp:, :].T  # [d_in, m_ker] exact left kernel ker(X^T)
        emp_res = float(torch.linalg.norm(x @ u_ker).item())
        assert emp_res < 1e-10
        # Average population leakage (1/m_ker) * tr(U_ker^T Sigma_x U_ker)
        pop_leak = float(((u_ker**2) * eig_pop[:, None]).sum().item() / float(m_ker))
        pop_leaks.append(pop_leak)
    mean_pop = sum(pop_leaks) / len(pop_leaks)
    assert mean_pop >= hm_lam * 0.95, f"Spurious kernel mean_pop={mean_pop} < HM={hm_lam}"


def test_proposition4_posthoc_b0_impossibility_and_math_ifeval_scorers() -> None:
    """Verify Prop. 4a algebraic contradiction, Llama-3.1 canonical math extractor >=98%, DoS guard <1s, and IFEval."""
    # Prop 4a: If row(A_0) in ker(X_T1^T), then A_0 X_T1 == 0 => s B_0 A_0 X_T1 == 0 (cannot preserve non-zero Task-1 delta!)
    g = torch.Generator().manual_seed(4004)
    x_t1 = torch.randn(16, 10, generator=g, dtype=torch.float64)
    u, _, _ = torch.linalg.svd(x_t1, full_matrices=True)
    a0_null = u[:, 10:14].T  # row(A_0) subset ker(X_T1^T)
    b0_nz = torch.randn(12, 4, generator=g, dtype=torch.float64)
    assert float(torch.linalg.norm(2.0 * b0_nz @ a0_null @ x_t1).item()) < 1e-12

    # Canonical Llama-3.1 + Qwen2.5 math extractor across all 5 templates
    cases = [
        ("Therefore the result is \\boxed{\\frac{3}{4}}. I hope it is correct.", "0.75"),
        ("Solving gives \\fbox{x = 42} I hope this is correct.", "42"),
        ("Step 1... Step 2...\n#### 1,250", "1250"),
        ("By algebra, the final answer is 90^\\circ.", "90"),
        ("We compute:\n\\[ 2\\sqrt{2} \\]", "sqrt(8)"),
        ("So we obtain:\n$$ -\\dfrac{5}{2} $$", "-2.5"),
        ("Thus the answer is **17\\text{ meters}**.", "17"),
        ("Final check: \\boxed{a = 12}", "12"),
        ("We get \\boxed{1\\frac{4}{5}}.", "9/5"),
        ("Ratio is \\boxed{\\frac43}.", "4/3"),
        ("Value: \\boxed{\\sqrt2}.", "sqrt(2)"),
        ("Winner is \\boxed{\\text{Evelyn}}.", "Evelyn"),
        ("The answer is \\(42\\).", "42"),
        ("Therefore the final answer is **42**.", "42"),
    ]
    hits = 0
    for pred_txt, gold in cases:
        ext = v2.extract_canonical_math_answer(pred_txt, gold=gold)
        if v2.check_math_equivalent_bounded(ext, gold):
            hits += 1
    assert hits / len(cases) >= 0.98, f"Math extractor accuracy {hits}/{len(cases)} < 0.98"

    # P0-6 comma/tuple preservation & anti-boxing-stuffing + RCE/DoS AST hardening (<0.2s)
    assert v2.check_math_equivalent_bounded("(1, 2)", "(12)") is False
    assert v2.check_math_equivalent_bounded("12, 102", "12102") is False
    assert v2.extract_canonical_math_answer("\\boxed{1} \\boxed{2} \\boxed{3} \\boxed{4} \\boxed{5}") == ""
    for adv in ("2^{999999999}", "2**(2**50)", "(1).__class__", "(lambda x:x)(1)"):
        t0 = time.monotonic()
        assert v2.check_math_equivalent_bounded(adv, "4") is False
        assert (time.monotonic() - t0) < 0.25, f"Slow rejection on {adv}"

    # IFEval scorer unit checks (including HF typo section_spliter & exact 8 loose variants)
    assert v2.check_ifeval_instruction("Intro\nSECTION 1\nBody A\nSECTION 2\nBody B", "detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2})
    assert v2.check_ifeval_instruction("Clean text without forbidden punctuation", "punctuation:no_comma", {})
    assert not v2.check_ifeval_instruction("Text, with comma", "punctuation:no_comma", {})
    assert v2.check_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {})
    assert v2.check_ifeval_instruction("First answer\n******\nSecond answer", "combination:two_responses", {})
    ev = v2.evaluate_ifeval_predictions(
        [{"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}],
        ["Here is your answer,\nClean second line with no bad marks\nHope that helps,"],
    )
    assert ev["prompt_level_strict"] == 0.0 and ev["prompt_level_loose"] == 1.0
