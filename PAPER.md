# NullSpace-LoRA: Rank-r Right-Null-Space Projection and Post-Step Pullback for Drift-Limited Adaptation

**NullSpace-LoRA Contributors** · Preprint (`v2.0.0`) · **Built with Llama**

License: [MIT](LICENSE) (code) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (paper) · Upstream notices in [NOTICE](NOTICE)

[Preprint PDF (v2.0.0)](https://github.com/hensmth/nullspace-lora/releases/download/v2.0.0/main_preprint.pdf) · [LaTeX Source](paper/body.tex) · [README](README.md) · [MODEL_CARD](MODEL_CARD.md) · [Audited Results](results/README.md)

> *Auto-generated deterministically from `paper/body.tex`, `paper/generated_numbers.tex`, and `paper/main.bbl` via `scripts/render_paper_md.py`. Do not edit by hand.*

<details open>
<summary><strong>Contents</strong></summary>

- [Abstract](#abstract)
- [1. Introduction](#1-introduction)
- [2. Method and Theoretical Analysis](#2-method-and-theoretical-analysis)
- [3. Systems Architecture and Efficiency](#3-systems-architecture-and-efficiency)
- [4. Empirical Evaluation](#4-empirical-evaluation)
  - [4.1 Single-Task SFT (S=3) and 4-Task Continual Learning (S=2)](#41-single-task-sft-s3-and-4-task-continual-learning-s2)
  - [4.2 Online RLVR: Formal Lean 4.36.0 Proving and Math GRPO (S=3)](#42-online-rlvr-formal-lean-4360-proving-and-math-grpo-s3)
- [5. Mechanistic and Structural Separation Ablations](#5-mechanistic-and-structural-separation-ablations)
- [6. Related Work and Conclusion](#6-related-work-and-conclusion)
- [References](#references)
- [Appendix A. Proofs of Theorem 1 and Propositions 1–4](#appendix-a-proofs-of-theorem-1-and-propositions-14)
- [Appendix B. Extended SFT, Continual Learning, and Llama OPLoRA Forensics](#appendix-b-extended-sft-continual-learning-and-llama-oplora-forensics)
- [Appendix C. Calibration Conditioning and Sample-Complexity Scaling](#appendix-c-calibration-conditioning-and-sample-complexity-scaling)
- [Appendix D. Online Math GRPO Implementation, Pilots, and Extended Benchmarks](#appendix-d-online-math-grpo-implementation-pilots-and-extended-benchmarks)
- [Appendix E. Complete Mechanistic Ablation Tables (3A–3E)](#appendix-e-complete-mechanistic-ablation-tables-3a3e)
- [Appendix F. Compute, Energy, Carbon Footprint, and Licensing](#appendix-f-compute-energy-carbon-footprint-and-licensing)
- [Appendix G. LLM Usage Disclosure and Reproducibility Checklist](#appendix-g-llm-usage-disclosure-and-reproducibility-checklist)

</details>

---

## Abstract

Low-rank adaptation (LoRA) is widely used for supervised fine-tuning (SFT), continual learning (CL), and online reinforcement learning with verifiable rewards (RLVR), yet unconstrained updates still induce severe off-domain distributional drift. Existing null-space adapters either factorize high-dimensional $`d_{\mathrm{in}}\times d_{\mathrm{in}}`$ activation covariances (LoRA-Null) or project against $`d_{\mathrm{out}}\times d_{\mathrm{in}}`$ weight singular subspaces (OPLoRA), incurring minutes of calibration, 100 MiB–1.25 GiB projector caches, plasticity starvation, or inability to switch protection domains on an existing adapter ($`B_0 \neq 0`$). We introduce **NullSpace-LoRA**, a 186-LOC drop-in right-null-space constraint operating entirely inside the tiny $`r\times r`$ frozen-$`A`$ latent space ($`Z = X A_0^\top`$). First, we prove that gradient-only projection under AdamW suffers an unavoidable off-subspace leakage governed by a *Grothendieck arcsin law* (squared-energy Haar limit 13.63%, large-$`d_{\mathrm{out}}`$ matrix RMS Frobenius norm limit 36.91%; matching empirical step-1 leakage within 0.13% on Qwen2.5-7B and 0.29% on Llama-3.1-8B on s42, and $`\le 0.32\%`$ across all 6 seeds) and resolve it to machine precision ($`\lt 10^{-7}`$) via exact post-step delta pullback $`B \leftarrow B_0 + (B - B_0) P_z`$. Second, on an RTX 5090 across Qwen2.5-7B and Llama-3.1-8B, calibrating $`P_z`$ takes 7.06 s–11.43 s (38.7×–72.7× faster than LoRA-Null at $`C{=}128`$), stores 802.44–917.08 KiB (116.1×–129.5× smaller than LoRA-Null, 1429.3×–1572.2× smaller than OPLoRA), and adds $`\le 1.08\%`$ step overhead in a palindromic `[A,B,C,C,B,A]`×6 microbenchmark. Third, across single-task SFT ($`S{=}3`$), 4-task continual learning ($`S{=}2`$), online Lean 4.36.0 RLVR (Apple MLX and CUDA BF16), and 30-run online Math GRPO ($`S{=}3`$, $`\beta_{\mathrm{KL}}{=}0`$), NullSpace-LoRA achieves $`\#1`$ continual AvgTask on both models (75.68%, 72.78%), $`\#1`$ online GRPO MATH-500 (72.73%, 50.00%) and $`\#1`$ displacement-normalized OOD selectivity ($`\mathrm{KL}_{\text{non-math}}/\lVert\Delta W\rVert_F^2`$) on both models, and 7.94×/7.66× normalized KL reduction in formal theorem proving while enabling post-hoc $`B_0 \neq 0`$ anchor switching where single-adapter LoRA-Null drops by 28.88 pp.

## 1. Introduction

Parameter-efficient fine-tuning via LoRA [[17](#ref-17)] reduces optimizer memory and mitigates forgetting relative to full fine-tuning [[3](#ref-3)], yet multi-task SFT, continual adaptation, and online RLVR [[10](#ref-10), [38](#ref-38), [42](#ref-42)] still trigger substantial KL divergence on general capabilities outside the target domain. In online RLVR, standard remedies add a live reference-model KL penalty ($`\beta_{\mathrm{KL}} \gt 0`$) [[32](#ref-32), [37](#ref-37)], doubling forward compute and memory pressure, or mix replay buffers that scale poorly across shifting domains.

Subspace-constrained adapters offer a geometric alternative without reference models at training time. LoRI [[45](#ref-45)] freezes a random projection $`A_0`$ (LoRI-D) and optionally masks $`B`$ (LoRI-S); O-LoRA [[41](#ref-41)] orthogonalizes sequential task subspaces; OPLoRA [[43](#ref-43)] projects updates away from the top-$`k`$ singular subspaces of pretrained weights $`W_0`$; and LoRA-Null [[39](#ref-39)] constructs $`A_0`$ directly in the input null space of $`d_{\mathrm{in}} \times d_{\mathrm{in}}`$ activation covariances $`\Sigma_X`$. While effective on isolated benchmarks, these designs leave three fundamental gaps:

1. **Adaptive-optimizer leakage.** Prior orthogonal-gradient methods [[8](#ref-8), [35](#ref-35), [40](#ref-40)] project gradients $`g \mapsto P g`$, overlooking that coordinate-wise AdamW normalization [[18](#ref-18), [28](#ref-28)] rotates $`P g`$ back into the forbidden subspace on the very first step.
2. **Calibration and memory walls.** Input-space null-space methods require $`O(d_{\mathrm{in}}^3)`$ eigendecompositions over hundreds of layers (442.87–513.20 s and $`\gt 100\text{ MiB}`$ caches for LoRA-Null; $`\gt 1.2\text{ GiB}`$ weight SVDs for OPLoRA) and frequently over-constrain plasticity during continual learning.
3. **Structural impossibility on adapted checkpoints ($`B_0 \neq 0`$).** Re-initializing $`A_0`$ to a new domain's null space overwrites the row space of an existing learned adapter $`B_0 A_0`$, destroying prior task knowledge when switching anchor domains mid-lifecycle.

We resolve all three issues in **NullSpace-LoRA**. Instead of factoring $`d_{\mathrm{in}}\times d_{\mathrm{in}}`$ covariances or modifying $`A_0`$, we freeze $`A_0`$ (as in LoRI-D [[45](#ref-45)] and asymmetric LoRA [[20](#ref-20), [48](#ref-48)]) and form the $`r \times r`$ latent Gram matrix $`G_Z = Z^\top Z`$ of projected anchor activations $`Z = X A_0^\top`$ in FP64. Blocking only the top-$`k`$ whitened modes of $`G_Z`$ (via $`C_Z`$, $`k \le \lfloor \text{max\_block\_frac}\cdot r \rfloor`$) yields a symmetric $`r\times r`$ idempotent projector $`P_z`$ whose exact right-multiplication preserves $`A_0`$, takes 7–11 s to calibrate, occupies $`\lt 1\text{ MiB}`$, and enforces invariance through *both* pre-step gradient projection and post-step delta pullback $`B \leftarrow B_0 + (B - B_0)P_z`$. [Figure 1](#fig-1) illustrates our central theoretical diagnosis and its elimination across 4 sequential tasks.

<a id="fig-1"></a>

![Figure 1: Mechanism and Theorem 1 verification. (a)](assets/fig1_mechanism_arcsin.svg)

**Figure 1.** **Mechanism and [Theorem 1](#thm-1) verification. (a)** On step 1 of AdamW (s42), coordinate-wise $`\operatorname{sign}(\cdot)`$ normalization leaks 36.73% (Qwen2.5-7B) and 36.65% (Llama-3.1-8B) of update Frobenius norm into the blocked subspace, matching [Theorem 1](#thm-1) within 0.13%–0.29% (universal Haar limit 36.91%). **(b)** Across 4 continual tasks (Ablation 3D), gradient-only projection retains $`18.26\%\to15.26\%`$ leak (persistent AdamW) and 18.11% (reset), whereas post-step pullback holds cumulative leak to $`6.77{\times}10^{-8}`$ ($`\lt 10^{-7}`$).

## 2. Method and Theoretical Analysis

Consider a frozen linear layer $`W_0 \in \mathbb{R}^{d_{\mathrm{out}}\times d_{\mathrm{in}}}`$ augmented by a LoRA adapter $`s B A_0`$ with fixed $`A_0 \in \mathbb{R}^{r \times d_{\mathrm{in}}}`$, trainable $`B \in \mathbb{R}^{d_{\mathrm{out}}\times r}`$ initialized at $`B_0`$ (either 0 or a previously trained adapter), scaling $`s = \alpha/r`$, and incremental update $`\Delta W = s \Delta B A_0`$ where $`\Delta B = B - B_0`$. Given a small unlabeled anchor corpus $`\mathcal{D}_{\mathrm{anc}}`$ of $`k_x`$ documents (default $`k_x{=}64`$ FineWeb-Edu [[33](#ref-33)] passages), a single no-grad forward pass collects latent projections $`z_t = A_0 x_t \in \mathbb{R}^r`$ at every adapted module and accumulates the uncentered FP64 Gram matrix $`G_Z = \sum_{t=1}^{N} z_t z_t^\top \in \mathbb{R}^{r \times r}`$. Because $`z_t = A_0 x_t`$, $`G_Z = N A_0 \Sigma_X A_0^\top`$ requires only $`O(N r^2 + r^3)`$ FLOPs and $`O(r^2)`$ memory per module—completely avoiding $`d_{\mathrm{in}} \times d_{\mathrm{in}}`$ matrices.

**Rank-$`r`$ Null-Space Projector (`col_norm_v1`).** To prevent scale-skewed channels from dominating the eigenspectrum, we form the clamped diagonal $`D = \operatorname{diag}(\max((G_Z)_{ii}, \delta_0))`$ ($`\delta_0{=}10^{-4}`$), correlation matrix $`C_Z = D^{-1/2} G_Z D^{-1/2} = U \Lambda U^\top`$ with $`\lambda_1 \ge \dots \ge \lambda_r \ge 0`$ in FP64 [[14](#ref-14), [16](#ref-16)], and choose the blocked rank $`k`$ as the smallest integer capturing at least energy threshold $`\tau_E`$ (default $`\tau_E{=}0.80`$) of $`\operatorname{tr}(C_Z)`$, capped at $`k \le k_{\mathrm{cap}} = \min(r-1, \lfloor \rho_{\max} r \rfloor, r - \max(1, q_{\min}))`$ with $`\rho_{\max} = \text{max\_block\_frac} = 0.375`$ and $`q_{\min} = 8`$ (default $`k \le 12`$ for $`r{=}32`$, leaving $`\ge 20`$ trainable directions; falling back to $`P_z{=}I_r`$ if $`\operatorname{tr}(C_Z) \le 10^{-12}`$ or $`k_{\mathrm{cap}} \le 0`$). Pulling back the top-$`k`$ whitened eigenvectors via thin QR $`\Phi_k = \operatorname{qr}(D^{1/2} U_k) \in \mathbb{R}^{r \times k}`$ gives the symmetric idempotent projector and complement<a id="eq-1"></a>

$$ P_z = I_r - \Phi_k \Phi_k^\top \in \mathbb{R}^{r \times r}, \qquad Q = I_r - P_z, \qquad P_z^\top = P_z, \quad P_z^2 = P_z. \tag{1} $$

At every optimizer step $`t`$, NullSpace-LoRA applies two $`r\times r`$ right-multiplications on $`B`$:<a id="eq-2"></a>

$$ \nabla_B \mathcal{L} \leftarrow (\nabla_B \mathcal{L}) P_z \quad\text{(pre-clip / pre-step)}, \qquad B_{t} \leftarrow B_0 + (B_t^{\mathrm{opt}} - B_0) P_z \quad\text{(post-step pullback)}. \tag{2} $$

> <a id="prop-1"></a>**Proposition 1 (Exact Anchor Output Perturbation Bound).** Let $`d_{\max} = \max_i D_{ii}`$, $`d_{\min} = \min_i D_{ii}`$, and $`\kappa_D = d_{\max}/d_{\min}`$. For any adapter $`B = B_0 + \Delta B`$ satisfying $`\Delta B = \Delta B P_z`$ under [Eq. (1)](#eq-1), the mean squared output drift on empirical calibration tokens $`\{x_t\}_{t=1}^{N}`$ satisfies<a id="eq-3"></a>
>
> $$ \frac{1}{N}\sum_{t=1}^{N} \lVert s\Delta B A_0 x_t\rVert_2^2 = \frac{s^2}{N} \operatorname{tr}(\Delta B\thinspace  P_z G_Z P_z\thinspace  \Delta B^\top) \le \frac{s^2}{N} d_{\max} \lambda_{k+1}(C_Z) \lVert\Delta B\rVert_F^2 \le \frac{s^2}{N} \kappa_D \lambda_{k+1}(G_Z) \lVert\Delta B\rVert_F^2. \tag{3} $$

In contrast to LoRA-Null (which places $`A_0`$ in the bottom-$`r`$ eigenspace of $`\Sigma_X`$), [Proposition 1](#prop-1) bounds the exact latent energy inside the $`r`$-dimensional subspace that $`B`$ can actually excite: blocking $`k{=}12/32`$ latent modes eliminates 69.3% of $`G_Z`$ energy on Qwen2.5-7B (leaving tail fraction 30.7%), with 49.8% at $`\rho_{\max}{=}0.125`$ and 10.7% at $`\rho_{\max}{=}0.750`$ (Ablation 3A).

> <a id="thm-1"></a>**Theorem 1 (Grothendieck Arcsin Law for Step-1 AdamW Leakage).** Let $`P \in \mathbb{R}^{r \times r}`$ ($`r \ge 2`$) be an orthogonal projector of rank $`q = r - k \ge 1`$ with $`P_{ii} \gt 0\;\forall i`$ and $`Q = I_r - P`$. Let $`g \sim \mathcal{N}(0, \sigma^2 I_r) \in \mathbb{R}^{r}`$ be a column vector ($`g^\top`$ a row of $`\nabla_B \mathcal{L}`$) projected to $`\tilde{g} = P g \sim \mathcal{N}(0, \sigma^2 P)`$. On step 1 of Adam/AdamW ($`\lambda_{\mathrm{wd}}{=}0`$, $`\epsilon \to 0`$, zero initial moments), the update vector is $`u = \operatorname{sign}(\tilde{g})`$, whose expected squared off-subspace energy leakage $`\mathcal{E}_{\mathrm{leak}}(P)`$ and large-$`d_{\mathrm{out}}`$ matrix RMS Frobenius norm leakage ratio $`\mathcal{L}_{\mathrm{leak}}(P)`$ satisfy the exact Grothendieck identity:<a id="eq-4"></a>
>
> $$ \mathcal{E}_{\mathrm{leak}}(P) \thickspace \triangleq\thickspace  \frac{\mathbb{E}\bigl[\lVert Q u\rVert_2^2\bigr]}{\mathbb{E}\bigl[\lVert u\rVert_2^2\bigr]} \thickspace =\thickspace  \frac{2}{\pi r} \sum_{i,j=1}^{r} Q_{ij} \arcsin\left(\frac{P_{ij}}{\sqrt{P_{ii} P_{jj}}}\right), \qquad \mathcal{L}_{\mathrm{leak}}(P) \thickspace \triangleq\thickspace  \sqrt{\mathcal{E}_{\mathrm{leak}}(P)}. \tag{4} $$
>
> Moreover, when $`P`$ is drawn uniformly from the Haar measure on rank-$`q`$ orthogonal projectors, the exact finite-$`(r,k)`$ expectation is $`\mathbb{E}_P[\mathcal{E}_{\mathrm{leak}}(P)] = (1 - \frac{2}{\pi})\frac{k}{r}`$ (13.63% for $`r{=}32, k{=}12`$), giving the universal RMS Frobenius limit $`\mathcal{L}_{\mathrm{Haar}}(32,12) \triangleq \sqrt{\mathbb{E}_P[\mathcal{E}_{\mathrm{leak}}(P)]} = 36.91\%`$.

*Proof sketch (full proof in [Appendix A](#appendix-a-proofs-of-theorem-1-and-propositions-14)).* Because $`u_i = \operatorname{sign}(\tilde{g}_i)`$ with $`\operatorname{Corr}(\tilde{g}_i, \tilde{g}_j) = P_{ij}/\sqrt{P_{ii}P_{jj}}`$, Grothendieck's identity gives $`\mathbb{E}[u_i u_j] = \frac{2}{\pi}\arcsin(P_{ij}/\sqrt{P_{ii}P_{jj}})`$, so $`\mathbb{E}[\lVert Q u\rVert_2^2] = \operatorname{tr}(Q\,\mathbb{E}[u u^\top])`$ yields [Eq. (4)](#eq-4); exact $`S^{r-1}`$ conditioning gives the finite-$`(r,k)`$ Haar mean without asymptotic expansion. Across all 6 seeds and both 7B–8B architectures, evaluating $`\mathcal{L}_{\mathrm{leak}}(P_z)`$ in [Eq. (4)](#eq-4) matches step-1 AdamW leakage with max rel. error 0.13% on Qwen2.5-7B (36.71% vs. 36.74%) and 0.31% on Llama-3.1-8B (36.67% vs. 36.77%; $`\le 0.32\%`$ over 6 seeds), sharpening $`\mathcal{L}_{\mathrm{Haar}}(32,12)`$ by 3.27× in pooled MAE ([Figure 1a](#fig-1)).

> <a id="prop-2"></a>**Proposition 2 (Exact Post-Step Pullback and Decoupled Weight-Decay Invariance).** Under decoupled AdamW weight decay $`B_t^{\mathrm{opt}} = (1 - \eta\lambda_{\mathrm{wd}}) B_{t-1} - \eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)`$: (i) naive projection $`B_t = B_t^{\mathrm{opt}} P_z`$ annihilates the forbidden component $`B_0 Q`$ of a non-zero initial adapter $`B_0`$ at rate 100% on step 1 (even at $`\lambda_{\mathrm{wd}}{=}0`$, erasing 59.9% of $`\lVert B_0\rVert_F`$ in Ablation 3D); (ii) delta pullback $`B_t = B_0 + (B_t^{\mathrm{opt}} - B_0) P_z`$ preserves $`B_t Q = B_0 Q`$ identically up to binary32 rounding $`O(\sqrt{r}\varepsilon_{\mathrm{mach}})`$ ($`\le 2.0{\times}10^{-8}`$ across $`\lambda_{\mathrm{wd}} \in \{0, 0.01, 0.05\}`$; cumulative leak $`5.8\text{--}7.1{\times}10^{-8}`$ on default $`\rho_{\max}{=}0.375`$ runs and $`\le 8.7{\times}10^{-8} \lt 10^{-7}`$ across all 3A sweeps) while maintaining $`(B_t - B_0) Q = 0`$ across arbitrary persistent AdamW momentum states.

> <a id="prop-3"></a>**Proposition 3 (Zero-Sync Fast-Path Parity).** Setting `return_ratio=False` with `prev_b=None` (non-default fast path) eliminates every host-device synchronization per step while yielding bit-identical BF16-base/FP32-LoRA trajectories (0.0 max diff over 5-step CUDA verification).

> <a id="prop-4"></a>**Proposition 4 ($`B_0 \neq 0`$ Structural Separation from $`A`$-Reparameterization).** Given $`W_1 = W_0 + s B_0 A_0`$ ($`B_0 \neq 0`$) on $`T_1`$ with column-stacked inputs $`X_{T_1} \in \mathbb{R}^{d_{\mathrm{in}}\times N_1}`$ overlapping a post-hoc anchor domain $`\mathcal{D}_{\mathrm{new}}`$, (H1) preserving $`s B_0 A_0 X_{T_1}`$, (H2) $`A_2 X_{T_1} = 0`$, and (H3) a single rank-$`r`$ adapter $`W_2 = W_0 + s B_2 A_2`$ are incompatible whenever $`B_0 A_0 X_{T_1} \neq 0`$, since $`\lVert(W_2 - W_1) X_{T_1}\rVert_F = \lVert s B_0 A_0 X_{T_1}\rVert_F \gt 0\;\forall B_2`$. NullSpace-LoRA keeps $`A_0`$ fixed, recalibrates $`P_z`$ on $`\mathcal{D}_{\mathrm{new}}`$ in 8.01 s, and preserves $`B_0 A_0`$ via [Eq. (2)](#eq-2).

## 3. Systems Architecture and Efficiency

Because $`P_z \in \mathbb{R}^{r \times r}`$ acts exclusively on the $`r`$-dimensional inner dimension, NullSpace-LoRA achieves an order-of-magnitude systems advantage over input-space (LoRA-Null) and weight-space (OPLoRA) null-space baselines while leaving forward passes and inference serving unchanged. [Table 1](#tab-1) and [Figure 2](#fig-2) compare cold calibration latency, disk/RAM artifact footprint, training step overhead, and post-hoc $`B_0 \neq 0`$ support on a single RTX 5090 (32 GiB VRAM, 402.5 W TDP cap).

<a id="tab-1"></a>**Table 1.** **Systems and calibration frontier on RTX 5090 (Qwen2.5-7B / Llama-3.1-8B, $`r{=}32`$).** Cold calibration uses fixed solvers (LoRA-Null at $`k_x{=}64`$ and canonical $`C{=}128`$ anchor docs; OPLoRA at $`k{=}128`$ SVD factors). Bold denotes best calibration/cache among subspace-constrained methods. Step overhead uses palindromic `[A,B,C,C,B,A]`×6 CUDA-event timing against LoRI-D. All sizes are exact IEC units from `results/v2_cold_calib_bench.json`.

| Method | Calib Qwen (s) | Calib Llama (s) | Cache Qwen | Cache Llama | Step OH (Q / L) | $`B_0 \neq 0`$? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRI-D [[45](#ref-45)] | 0.0 | 0.0 | 0 | 0 | 0.00% / 0.00% | — |
| LoRA-Null ($`k_x{=}64`$) | 335.14 | — | 101.51 MiB | — | ≈ 0% / — | No<sup>†</sup> |
| LoRA-Null ($`C{=}128`$) [[39](#ref-39)] | 513.20 | 442.87 | 101.51 MiB | 104.01 MiB | ≈ 0% / ≈ 0% | No<sup>†</sup> |
| OPLoRA ($`k{=}128`$) [[43](#ref-43)] | 15.28 | 21.31 | 1232.04 MiB | 1280.05 MiB | +4.0%<sup>‡</sup> / +47.0%<sup>‡</sup> | No<sup>§</sup> |
| **NullSpace-LoRA (Fast)** | **7.06** | **11.43** | **802.44 KiB** | **917.08 KiB** | +0.85% / +1.08% | **Yes** |

<sup>†</sup>Single-adapter LoRA-Null re-initializes $`A_0`$, wiping $`B_0 A_0`$ (−28.88 pp in Ablation 3E); keeping $`B_0`$ requires stacking a second adapter. <sup>‡</sup>OPLoRA Step OH is ratio-of-means Step 1A SFT `step_sec_median` vs. LoRI-D (GPU-resident Qwen s137/s2026; CPU-streamed Llama $`S{=}3`$). <sup>§</sup>OPLoRA is data-free on $`W_0`$ and retracts $`B`$ toward 0 without anchor-specific $`B_0`$ pullback.

<a id="fig-2"></a>

![Figure 2: Systems efficiency across Qwen2.5-7B and Llama-3.1-8B. (a)](assets/fig2_systems_frontier.svg)

**Figure 2.** **Systems efficiency across Qwen2.5-7B and Llama-3.1-8B. (a)** Cold calibration is 72.7× (Qwen) and 38.7× (Llama) faster than LoRA-Null ($`C{=}128`$). **(b)** Projector cache footprint is 116.1×–129.5× smaller than LoRA-Null and 1429.3×–1572.2× smaller than OPLoRA. **(c)** Palindromic `[A,B,C,C,B,A]`×6 microbenchmark confirms zero-sync fast path adds +0.85% (Qwen) and +1.08% (Llama), well below the 1.5% budget.

**Calibration Complexity and Palindromic Step-Overhead Resolution.** On Qwen2.5-7B (28 layers, 196 LoRA modules) and Llama-3.1-8B (32 layers, 224 modules), NullSpace-LoRA accumulates $`r\times r`$ ($`32\times 32`$) FP64 Gram matrices in 7.06 s (7.85 s 3-seed mean) and 11.43 s (10.25 s mean), versus 513.20 s / 442.87 s for LoRA-Null ($`C{=}128`$)—a 72.7× / 38.7× single-run (65.3× / 43.2× mean) wall-clock speedup. Raw tensor storage is 784.0 KiB / 896.0 KiB (802.44 / 917.08 KiB safetensors on disk), compared with 101.51–104.01 MiB for LoRA-Null and 1232.04–1280.05 MiB (1.20–1.25 GiB) for OPLoRA (which must stream factors from CPU RAM on 32 GiB GPUs during Llama-3.1 SFT, Continual Learning, and GRPO). Because raw multi-hour SFT step medians on a TDP-capped GPU exhibit WDDM clock-state bimodality (even between identical-compute controls LoRI-D and LoRA-Null), we isolate true causal projection overhead with a palindromic `[A,B,C,C,B,A]`×6 CUDA-event microbenchmark (A=LoRI-D, B=NullSpace-Fast, C=NullSpace-Ref) restoring identical weights and optimizer state before every block: NullSpace-Fast adds just +0.85% (8.47 ms causal; 14.65 ms / +1.47% isolated) on Qwen2.5-7B and +1.08% (12.02 ms causal; 16.66 ms / +1.49% isolated) on Llama-3.1-8B, whereas the synchronizing reference path adds +2.89% (28.88 ms) and +4.26% (47.56 ms).

## 4. Empirical Evaluation

We evaluate NullSpace-LoRA across three distinct regimes and three open 7B–8B model families: (1) **Single-task SFT ($`S{=}3`$)** and **4-task Continual Learning ($`S{=}2`$)** on Qwen2.5-7B-Instruct [[34](#ref-34)] and Llama-3.1-8B-Instruct [[9](#ref-9)]; (2) **Online Formal Theorem-Proving RLVR** on DeepSeek-Prover-V1.5-SFT [[42](#ref-42)] in Lean 4.36.0 across both Apple Silicon MLX BF16 and NVIDIA CUDA BF16; and (3) **Online Math GRPO ($`S{=}3`$, 30 runs)** on Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct with vLLM [[21](#ref-21)] rollout generation. All baselines are rigorously tuned on locked pilots without peeking at held-out test metrics; we report exact paired statistics [[15](#ref-15), [29](#ref-29), [31](#ref-31)] and both raw KL divergence and displacement-normalized far-OOD selectivity $`\mathrm{KL}_{\mathrm{stdlib}} / \lVert\Delta W\rVert_F^2`$ to guard against trivial small-step cheating.

### 4.1 Single-Task SFT (S=3) and 4-Task Continual Learning (S=2)

**Setup.** In **Step 1A (SFT, $`S{=}3`$, seeds $`\{42, 137, 2026\}`$)**, models fine-tune on 2,048 Text-to-SQL examples and are evaluated on SQL execution accuracy (SQL EX, $`n{=}100`$), held-out 256-document doc-mean KL (KL-256: 128 FineWeb-Edu + 64 GSM8K + 64 Python stdlib English prose), far-OOD Stdlib KL, and general capabilities (IFEval [[47](#ref-47)] prompt-strict $`n{=}541`$, MMLU [[12](#ref-12)] $`n{=}570`$, TruthfulQA [[23](#ref-23)] unnormalized MC1 $`n{=}817`$). In **Step 1B (Continual Learning, $`S{=}2`$, seeds $`\{42, 137\}`$)**, models sequentially learn four heterogeneous tasks—T1 Text-to-SQL, T2 Python code (trained on StarCoder2 `sc2-exec-filter-50k`, evaluated on MBPP+ [[1](#ref-1), [24](#ref-24)] pass@1, $`n{=}100`$), T3 PII JSON extraction ($`n{=}200`$ `typed_micro_f1`), and T4 StrategyQA (`t4_strategyqa`, $`n{=}200`$ relaxed EM; GSM8K-200 [[5](#ref-5)] is strictly held out in AvgGen)—tracking $`\mathrm{AUC\text{-}KL} = \frac{1}{4}\sum_{k=1}^{4}\text{KL-256}_k`$, T4 4-task mean AvgTask, $`\mathrm{SQL~BWT} = T_4 - T_1`$ (pp), and AvgGen (mean of MMLU-570, TQA-817, GSM8K-200 relaxed EM, IFEval-541; full breakdown in [Appendix B](#appendix-b-extended-sft-continual-learning-and-llama-oplora-forensics)).

<a id="tab-2"></a>**Table 2.** **Cross-architecture SFT ($`S{=}3`$) and 4-Task Continual Learning ($`S{=}2`$).** Left block: single-task SQL SFT reporting SQL execution accuracy (%), doc-mean KL-256, and IFEval (%). Right block: 4-task continual sequence reporting AUC-KL, final T4 AvgTask (%), SQL BWT (pp), and AvgGen (%). Bold denotes best value per column ($`\lVert\Delta W\rVert_F^2`$ unbolded).

**Table 2 — *Qwen2.5-7B-Instruct* (Base: SQL 65.0%, IFEval 72.8%, MMLU 72.8%)** (Left: Step 1A SFT, $`S=3`$ · Right: Step 1B 4-Task CL, $`S=2`$)

| Method | SQL EX | KL-256 ↓ | IFEval | $`\lVert\Delta W\rVert_F^2`$ | AUC-KL ↓ | AvgTask ↑ | SQL BWT | AvgGen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconst. LoRA ($`A{+}B`$) | 69.7 | 0.0817 | 58.2 | 569.8 | — | — | — | — |
| LoRI-D [[45](#ref-45)] | 69.3 | 0.0663 | 68.9 | 299.7 | 0.0846 | 75.44 | +2.5 | 60.79 |
| LoRI-S [[45](#ref-45)] | 67.3 | 0.0495 | 70.6 | 775.4 | 0.0917 | 75.11 | **+4.0** | 59.13 |
| OPLoRA [[43](#ref-43)] | 68.7 | 0.0785 | 57.9 | 602.1 | 0.0830 | 74.72 | +0.0 | 58.42 |
| O-LoRA [[41](#ref-41)] | — | — | — | — | 0.0508 | 75.07 | +2.0 | 54.61 |
| LoRA-Null [[39](#ref-39)] | 69.3 | **0.0065** | **71.3** | 197.0 | **0.0108** | 74.09 | −1.0 | **63.34** |
| **NullSpace-LoRA** | **70.0** | 0.0150 | 71.2 | 268.1 | 0.0271 | **75.68** | +3.5 | 61.55 |

**Table 2 — *Llama-3.1-8B-Instruct* (Base: SQL 55.0%, IFEval 74.5%, MMLU 67.7%)** (Left: Step 1A SFT, $`S=3`$ · Right: Step 1B 4-Task CL, $`S=2`$)

| Method | SQL EX | KL-256 ↓ | IFEval | $`\lVert\Delta W\rVert_F^2`$ | AUC-KL ↓ | AvgTask ↑ | SQL BWT | AvgGen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unconst. LoRA ($`A{+}B`$) | 65.3 | 0.0371 | 68.3 | 499.8 | — | — | — | — |
| LoRI-D [[45](#ref-45)] | 63.3 | 0.0596 | 72.5 | 325.9 | 0.0895 | 71.82 | **+1.5** | 53.49 |
| LoRI-S [[45](#ref-45)] | 68.7 | 0.0109 | 74.8 | 178.8 | 0.0324 | 72.46 | −2.0 | 57.65 |
| OPLoRA [[43](#ref-43)] | 65.3 | 0.0336 | 68.3 | 473.9 | 0.0553 | 64.16 | −28.0 | 43.16 |
| O-LoRA [[41](#ref-41)] | — | — | — | — | 0.0309 | 71.63 | −4.5 | 51.89 |
| LoRA-Null [[39](#ref-39)] | **69.7** | **0.0033** | 74.7 | 39.6 | **0.0081** | 68.90 | −1.0 | **59.08** |
| **NullSpace-LoRA** | 64.7 | 0.0134 | **75.2** | 287.7 | 0.0291 | **72.78** | +0.0 | 56.52 |

**Findings.** In **SFT ([Table 2](#tab-2), left)**, NullSpace-LoRA slashes KL-256 by 4.41× on Qwen2.5-7B ($`0.0663 \to 0.0150`$; 4.36× unseen $`\{137, 2026\}`$; Holm $`p{=}0.0008\text{--}0.0022`$ vs. LoRI-D, AB, OPLoRA, LoRI-S) and 4.46× on Llama-3.1-8B ($`0.0596 \to 0.0134`$; 4.63× unseen; Holm $`p{=}0.0049\text{--}0.0057`$ vs. LoRI-D, OPLoRA, AB; LoRI-S $`p{=}0.0889`$ n.s.), while outperforming OPLoRA by 5.22× (Qwen) and 2.52× (Llama) and achieving top SQL EX on Qwen (70.0%) and top IFEval on Llama (75.2%). Honest transparency note: on Llama single-task SFT, LoRA-Null leads by +5.0 pp in raw SQL EX (69.7% vs. 64.7%) under its pilot-locked lower LR with 7.3× smaller weight displacement ($`\lVert\Delta W\rVert_F^2 = 39.6`$ vs. 287.7), yielding 3.13× worse displacement-normalized far-OOD selectivity ($`\mathrm{Stdlib~KL}/\lVert\Delta W\rVert_F^2 = 26.55\times 10^{-5}`$ vs. NullSpace-LoRA's $`8.48\times 10^{-5}`$).

In **4-Task Continual Learning ([Table 2](#tab-2), right; [Figure 3](#fig-3))**, that plasticity gap flips decisively: NullSpace-LoRA ranks **#1 in T4 AvgTask on both models**—75.68% on Qwen (+1.59 pp over LoRA-Null) and 72.78% on Llama (**+3.89 pp** over plasticity-starved LoRA-Null, which suffers −6.0 pp MBPP+ BWT at 8.3× smaller $`\lVert\Delta W\rVert_F^2 = 112.3`$, and **+8.62 pp** over collapsing OPLoRA at 64.16%). Simultaneously, NullSpace-LoRA cuts AUC-KL by 3.13× (Qwen; T4 FW-KL diff 95% bootstrap CI $`[0.0306, 0.0330]`$; IFEval McNemar $`p{=}0.0032`$/0.0334) and 3.08× (Llama; CI $`[0.0599, 0.0654]`$; IFEval $`p{=}0.0001`$/0.0747) vs. LoRI-D, and beats O-LoRA by 1.88× / 1.06× while preserving higher AvgGen (+6.94 pp / +4.63 pp vs. O-LoRA). Offline spectral forensics on OPLoRA's Llama collapse ([Appendix B](#appendix-b-extended-sft-continual-learning-and-llama-oplora-forensics)) confirm zero implementation error ($`\rho_{L/R} = 2.6\times 10^{-8}`$) and trace the failure to a trainable-$`A{+}B`$ rank-1 spectral spike on `layers.0.mlp.down_proj` ($`\lVert\Delta W\rVert_2 = 2.91\text{--}3.49`$, stable rank 1.24–1.39), illustrating why freezing $`A_0`$ and projecting in latent space is markedly stabler across tasks. This cross-architecture continual advantage complements our prior Qwen2.5-7B SFT anchor-replay baseline (8.27× lower FineWeb KL than 10% replay, 4.87× vs. frozen-$`A`$, and 5.10× continual AUC-KL reduction).

<a id="fig-3"></a>

![Figure 3: 4-Task continual learning Pareto frontier (S=2)](assets/fig3_sft_continual.svg)

**Figure 3.** **4-Task continual learning Pareto frontier ($`S{=}2`$).** NullSpace-LoRA dominates the upper-left frontier on both **(a)** Qwen2.5-7B (75.68% AvgTask) and **(b)** Llama-3.1-8B (72.78% AvgTask), avoiding both LoRA-Null's plasticity ceiling and OPLoRA's catastrophic Llama collapse (64.16%, −28.0 pp SQL BWT).

### 4.2 Online RLVR: Formal Lean 4.36.0 Proving and Math GRPO (S=3)

**Panel A: Lean 4.36.0 Formal Proving.** We evaluate online self-play RLVR (Dr.GRPO [[26](#ref-26)], $`\beta_{\mathrm{KL}}{=}0.01`$ $`k_2`$ KL, $`n{=}1`$/backend) on DeepSeek-Prover-V1.5-SFT verified by a live Lean 4.36.0 kernel against MiniF2F [[46](#ref-46)] and ProofNet [[2](#ref-2)], comparing NullSpace-LoRA against unconstrained LoRI-D (`no_arm_f`) on Apple Silicon M5 Max MLX BF16 (seed 42) and NVIDIA RTX 5090 CUDA BF16 (seed 137; [Table 3](#tab-3), Panel A). NullSpace-LoRA triggers 4×–9× fewer KL-breaker skips ($`1/25`$ vs. $`9/25`$ MLX; $`3/25`$ vs. $`12/25`$ CUDA) and yields exact displacement-normalized anchor KL reductions of **7.94×** (MLX BF16; raw 6.03×, $`0.0485 \to 0.0081`$) and **7.66×** (CUDA BF16; raw 4.24×, $`0.0338 \to 0.0080`$), confirming hardware-agnostic preservation.

**Panel B: Online Math GRPO ($`S{=}3`$, 30 Runs, $`\beta_{\mathrm{KL}}{=}0`$).** Next, we run a full $`5\text{-arm} \times 3\text{-seed} \times 2\text{-model} = 30`$-run online Math GRPO campaign (MATH [[13](#ref-13)] level-stratified $`16\times 32 = 512`$ prompts, $`G{=}8`$ rollouts/prompt via vLLM with verified bit-clean logprob parity $`\mathrm{med}\lvert\Delta\ell\rvert \le 0.0016`$, SymPy-verified binary rewards, and stationary KL-breaker), evaluating MATH-500 [[22](#ref-22)] greedy pass@1 ($`n{=}500`$), MATH-64×8 pass@8 ($`T{=}0.6`$), IFEval prompt-strict ($`n{=}541`$), GSM8K, MBPP+, MMLU, TruthfulQA, and doc-mean geometric non-math OOD KL $`\mathrm{KL}_{\text{nm}} = \sqrt{\mathrm{KL}_{\mathrm{FW128}} \cdot \mathrm{KL}_{\mathrm{Std64}}}`$. All non-penalty arms run with $`\beta_{\mathrm{KL}} = 0`$ (zero live reference forward pass); KL Penalty uses pilot-tuned $`\beta^{\ast}`$.

<a id="tab-3"></a>**Table 3.** **Online RLVR evaluation. Panel A**: Lean 4.36.0 online proving (DeepSeek-Prover-V1.5-SFT, $`n{=}1`$/backend, $`\beta_{\mathrm{KL}}{=}0.01`$). **Panel B**: 30-run online Math GRPO ($`S{=}3`$ means across $`\{42, 137, 2026\}`$). Bold denotes best value per column ($`\lVert\Delta W\rVert_F^2`$ unbolded). NullSpace-LoRA ranks $`\#1`$ in MATH-500 and $`\#1`$ in $`\mathrm{KL}_{\text{nm}}/\lVert\Delta W\rVert_F^2`$ on both models with $`\beta_{\mathrm{KL}}{=}0`$.

**Panel A: Formal Lean 4.36.0 Continual RLVR (DeepSeek-Prover-V1.5-SFT, $`n{=}1`$/backend, $`\beta_{\mathrm{KL}}{=}0.01`$)**

| Backend (Seed) | No-NullSpace KL | NullSpace KL | Raw Ratio | Norm. KL/$`\lVert\Delta B\rVert_F^2`$ Ratio<sup>†</sup> |
| --- | ---: | ---: | ---: | ---: |
| Apple M5 Max MLX BF16 (s42) | 0.0485 | **0.0081** | 6.03× | **7.94×** |
| NVIDIA RTX 5090 CUDA BF16 (s137) | 0.0338 | **0.0080** | 4.24× | **7.66×** |

**Panel B: Online Math GRPO ($`S{=}3`$, 512 Prompts × 8 Rollouts, $`\beta_{\mathrm{KL}}{=}0`$ except KL Penalty)<sup>‡</sup>** — *Llama-3.1-8B-Instruct* (Base: MATH-500 48.40%, pass@8 64.06%, IFEval 75.23%)

| Method | MATH-500 ↑ | pass@8 ↑ | IFEval ↑ | $`\mathrm{KL}_{\text{nm}}`$ ↓ | $`\mathrm{KL}_{\text{std}}`$ ↓ | $`\lVert\Delta W\rVert_F^2`$ | $`\frac{\mathrm{KL}_{\text{nm}}}{\lVert\Delta W\rVert_F^2}{\times}10^4\downarrow`$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRI-D ($`\beta{=}0`$) | 49.53 | **69.79** | 73.81 | 0.01193 | 0.01630 | 25.82 | 4.61 |
| OPLoRA ($`k{=}128`$) | 49.13 | 66.15 | 71.78 | 0.00995 | 0.01272 | 26.01 | 3.83 |
| KL Penalty ($`\beta^{\ast}`$) | 47.33 | 64.58 | 73.81 | 0.00455 | 0.00640 | 25.32 | 1.79 |
| LoRA-Null ($`C{=}128`$) | 49.67 | 65.10 | **74.12** | **0.00227** | 0.00514 | 13.51 | 1.66 |
| **NullSpace-LoRA** | **50.00** | 69.27 | 73.94 | 0.00315 | **0.00468** | 25.57 | **1.23** |

**Panel B (cont.)** — *Qwen2.5-7B-Instruct* (Base: MATH-500 70.40%, pass@8 79.69%, IFEval 71.53%)

| Method | MATH-500 ↑ | pass@8 ↑ | IFEval ↑ | $`\mathrm{KL}_{\text{nm}}`$ ↓ | $`\mathrm{KL}_{\text{std}}`$ ↓ | $`\lVert\Delta W\rVert_F^2`$ | $`\frac{\mathrm{KL}_{\text{nm}}}{\lVert\Delta W\rVert_F^2}{\times}10^4\downarrow`$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRI-D ($`\beta{=}0`$) | 72.40 | 81.25 | 71.41 | 0.01285 | 0.02285 | 106.22 | 1.21 |
| OPLoRA ($`k{=}128`$) | 71.53 | 81.25 | 71.41 | 0.01012 | 0.01447 | 105.21 | 0.96 |
| KL Penalty ($`\beta^{\ast}`$) | 72.20 | 80.21 | 72.27 | 0.00562 | 0.00886 | 92.04 | 0.61 |
| LoRA-Null ($`C{=}128`$) | 72.13 | **82.29** | **72.77** | **0.00104** | **0.00136** | 24.82 | 0.42 |
| **NullSpace-LoRA** | **72.73** | 81.77 | 71.72 | 0.00229 | 0.00351 | 96.96 | **0.24** |

<sup>†</sup>Panel A normalizes by $`\lVert\Delta B\rVert_F^2`$ (shared $`A_0`$); Panel B normalizes by exact $`\lVert\Delta W\rVert_F^2`$ (mean-of-ratios across seeds). Panel B reports MATH-500 greedy pass@1, MATH-64×8 ($`T{=}0.6`$) pass@8, IFEval prompt-strict, and doc-mean $`\mathrm{KL}_{\text{nm}}`$. <sup>‡</sup>Two-stage LoRI-S is omitted from single-pass on-policy GRPO: resetting after mask extraction doubles rollout budget/introduces off-policy staleness, short warmup locks onto reward noise, and in-place masking breaks the PPO/GRPO importance ratio $`\rho_t`$.

<a id="fig-4"></a>

![Figure 4: Online Math GRPO Pareto frontier (S=3, mean ± SD)](assets/fig4_online_rlvr_grpo.svg)

**Figure 4.** **Online Math GRPO Pareto frontier ($`S{=}3`$, mean $`\pm`$ SD).** With $`\beta_{\mathrm{KL}}{=}0`$, NullSpace-LoRA achieves the highest MATH-500 accuracy on both **(a)** Llama-3.1-8B (50.00%) and **(b)** Qwen2.5-7B (72.73%) while cutting non-math OOD KL by 3.79×–5.61× vs. LoRI-D and 1.45×–2.45× vs. live reference KL Penalty. *(SVG plots 3-seed means; ± SD error bars appear in the [v2.0.0 PDF](https://github.com/hensmth/nullspace-lora/releases/download/v2.0.0/main_preprint.pdf).)*

**Results ([Table 3](#tab-3), Panel B; [Figure 4](#fig-4)).** Without any live reference forward pass during policy updates, NullSpace-LoRA ranks **#1 in MATH-500 on both models** (50.00% on Llama-3.1-8B, +1.60 pp over base; 72.73% on Qwen2.5-7B, +2.33 pp over base) while slashing non-math OOD KL by **3.79×** (Llama, Holm $`p{=}0.0552`$) and **5.61×** (Qwen, Holm $`p{=}0.0063`$) versus LoRI-D, **3.16×** (Llama, Holm $`p{=}0.0265`$) / **4.42×** (Qwen) versus OPLoRA, and **1.45×** / **2.45×** versus live KL Penalty (which also underperforms in Llama math at 47.33%; full secondary metrics and Holm tests in [Table 5](#tab-5)). Crucially, LoRA-Null achieves lower raw $`\mathrm{KL}_{\text{nm}}`$ only by shrinking total weight movement 1.9×–3.9× ($`\lVert\Delta W\rVert_F^2 = 13.51`$ vs. 25.57 on Llama; 24.82 vs. 96.96 on Qwen), costing −4.17 pp Llama pass@8 (65.10% vs. 69.27%) and −0.60 pp Qwen MATH-500. Normalizing by $`\lVert\Delta W\rVert_F^2`$ confirms NullSpace-LoRA is **#1 in OOD drift selectivity on both models** (1.35× better than LoRA-Null on Llama and 1.78× on Qwen; 3.75× and 5.12× vs. LoRI-D), and achieves the **lowest raw Stdlib KL of any method on Llama** (0.00468, beating LoRA-Null's 0.00514).

## 5. Mechanistic and Structural Separation Ablations

To isolate *why* NullSpace-LoRA works and verify every theoretical claim, we run five targeted ablations (3A–3E) on Qwen2.5-7B (s42; LR $`3.0{\times}10^{-4}`$ for non-LoRA-Null arms in 3A/3B/3C/3E-T1&T2, pilot-locked $`1.27{\times}10^{-4}`$ for LoRA-Null in 3B/3E-T2 and $`2.5{\times}10^{-4}`$ in 3E-T1, $`1.5{\times}10^{-4}`$ in 3D with $`10^{-3}`$ pure-WD probe; Figures [5](#fig-5)–[6](#fig-6), full Tables [6](#tab-6)–[7](#tab-7)).

<a id="fig-5"></a>

![Figure 5: Mechanistic ablations 3A–3C (Qwen2.5-7B, s42). (a)](assets/fig5_ablations_3a_3c.svg)

**Figure 5.** **Mechanistic ablations 3A–3C (Qwen2.5-7B, s42). (a)** `max_block_frac` provides a smooth, strictly monotonic drift knob while holding SQL EX at 68–69%. **(b)** NullSpace-LoRA is flat down to $`k_x{=}8`$ anchor docs and 1.92× stabler across disjoint $`C_{64a}/C_{64b}`$ splits than LoRA-Null. **(c)** Column-wise FineWeb vs. Wikipedia double dissociation; NullSpace beats equal-DoF LoRI-D ($`r{=}20`$) by 3.82× and Haar $`P_{\mathrm{rand}}`$ by 4.46×.

**3A (`max_block_frac` Frontier).** Sweeping $`\rho_{\max} \in \{0, 0.125, 0.25, 0.375, 0.50, 0.75\}`$ decreases KL-256 strictly monotonically ($`0.0657 \to 0.0200 \to 0.0169 \to 0.0146 \to 0.0126 \to 0.0084`$) alongside [Proposition 1](#prop-1)'s tail energy ($`49.8\% \to 30.7\% \to 10.7\%`$) while holding SQL EX flat at 68.0%–69.0% ([Figure 5a](#fig-5)).

**3B (Anchor Sample Size $`k_x`$ and Subspace Stability).** Because $`G_Z \in \mathbb{R}^{32 \times 32}`$ estimates only 528 free parameters versus $`6.4{\times}10^6`$–$`1.8{\times}10^8`$ in $`\Sigma_X \in \mathbb{R}^{d_{\mathrm{in}}\times d_{\mathrm{in}}}`$ ([Appendix C](#appendix-c-calibration-conditioning-and-sample-complexity-scaling)), NullSpace-LoRA is already saturated at $`k_x{=}8`$ documents ($`\mathrm{KL} = 0.0158`$ vs. 0.0149 at $`k_x{=}128`$), whereas LoRA-Null exhibits a non-monotonic $`k_x`$ hump (Stdlib peak 0.0230 at $`k_x{=}64`$ with smaller $`\lVert\Delta W\rVert_F^2`$). Across two disjoint 64-doc draws ($`C_{64a}`$ vs. $`C_{64b}`$), NullSpace-LoRA's principal-angle RMS distance is **1.92× stabler** than LoRA-Null ($`d_{\sin} = 0.378`$ vs. 0.727; [Figure 5b](#fig-5)).

**3C (Domain Selectivity vs. Equal-DoF $`r{=}20`$ and Haar $`P_{\mathrm{rand}}`$).** Does NullSpace-LoRA merely reduce effective rank from 32 to 20? [Figure 5c](#fig-5) refutes this decisively via column-wise crossover: on FineWeb KL, $`P_z^{\mathrm{FW}}`$ beats $`P_z^{\mathrm{Wiki}}`$ ($`0.0036 \lt 0.0041`$), while on Wikipedia KL, $`P_z^{\mathrm{Wiki}}`$ beats $`P_z^{\mathrm{FW}}`$ ($`0.0044 \lt 0.0049`$). On FineWeb KL, $`P_z^{\mathrm{FW}}`$ beats equal-DoF LoRI-D ($`r{=}20`$, 0.0139) by **3.82×**, random Haar orthogonal projection $`P_{\mathrm{rand}}`$ (0.0162) by **4.46×**, and random-token calibration (0.0086) by 2.36×.

<a id="fig-6"></a>

![Figure 6: Structural separation (Ablations 3D–3E). (a)](assets/fig6_ablations_3d_3e.svg)

**Figure 6.** **Structural separation (Ablations 3D–3E). (a)** Naive $`B P_z`$ wipes 100% of $`B_0 Q`$ (59.9% of $`\lVert B_0\rVert_F`$) under pure weight decay, whereas delta pullback $`B_0+(B-B_0)P_z`$ holds relative drift ratio to $`2.0{\times}10^{-8}`$ (0.0%). **(b)** When switching anchor domains on a trained $`T_1`$ PII checkpoint ($`B_0 \neq 0`$, dashed 84.32%), NullSpace-LoRA preserves PII F1 (83.51%–85.26%) and halves FineWeb KL (2.15×), whereas single-adapter LoRA-Null re-initialization collapses PII F1 to 55.44% (−28.88 pp; LN T0<sup>*</sup> own $`T_1`$: 82.46%, −0.14 pp).

**3D (Persistent AdamW Leakage and Pure Weight Decay).** Across four sequential tasks, gradient-only projection leaks $`18.26\% \to 15.26\%`$ with persistent AdamW states and 18.11% when resetting optimizer states between tasks ([Figure 1b](#fig-1)), whereas delta pullback holds the relative leak ratio to $`6.77{\times}10^{-8}`$. Under pure decoupled weight decay ($`g{=}0, \lambda_{\mathrm{wd}}\in\{0, 0.01, 0.05\}`$), naive $`B P_z`$ wipes 100% of $`B_0 Q`$ (59.9% of $`\lVert B_0\rVert_F`$) while $`B_0 + (B - B_0)P_z`$ holds relative drift ratio to $`2.0{\times}10^{-8}`$ ([Figure 6a](#fig-6)).

**3E (Post-Hoc $`B_0 \neq 0`$ Anchor Switch — [Proposition 4](#prop-4)).** Starting from a shared $`T_1`$ PII adapter ($`B_0 \neq 0`$, `typed_micro_f1` 84.32% on $`n{=}64`$), we continue onto $`T_2`$ SQL while protecting FineWeb + $`T_1`$ PII. NullSpace-LoRA recalibrates $`P_z`$ post-hoc on joint FineWeb+PII anchors in 8.01 s (37.1× faster than LoRA-Null's 297.0 s), retaining 83.51% PII F1 (85.26% FineWeb-only) and 66.0% SQL EX while cutting FineWeb KL by 2.15× vs. unconstrained continuation ($`0.0310 \to 0.0144`$, $`B_0`$ err $`7.0{\times}10^{-8}`$ on $`T_2`$, $`4.0{\times}10^{-8}`$ at $`\lambda_{\mathrm{wd}}{=}0.05`$). In contrast, re-initializing single-adapter LoRA-Null on the adapted checkpoint collapses $`T_1`$ PII F1 to 55.44% (**−28.88 pp wipe**), proving [Proposition 4](#prop-4) empirically ([Figure 6b](#fig-6)).

## 6. Related Work and Conclusion

**Related Work.** Continual learning mitigates forgetting through parameter regularization (EWC [[19](#ref-19)], SI [[44](#ref-44)]), episodic replay (GEM [[27](#ref-27)], A-GEM [[4](#ref-4)]), and gradient projection (OGD [[8](#ref-8)], GPM [[35](#ref-35)], Adam-NSCL [[40](#ref-40)]). Within LLM adaptation and editing, AlphaEdit [[7](#ref-7)] and MEMIT [[30](#ref-30)] constrain rank-1 edits via input-space null spaces; LoRA variants exploit $`A/B`$ asymmetry [[11](#ref-11), [20](#ref-20), [25](#ref-25), [48](#ref-48)], freeze random $`A_0`$ (LoRI [[45](#ref-45)]), orthogonalize task subspaces (O-LoRA [[41](#ref-41)]), project weight SVDs (OPLoRA [[43](#ref-43)]), or initialize $`A_0`$ in input null spaces (LoRA-Null [[39](#ref-39)]). NullSpace-LoRA differs by projecting solely in the $`r\times r`$ frozen-$`A`$ latent space, characterizing and fixing AdamW's step-1 arcsin leakage via exact delta pullback, and supporting zero-reference online RLVR [[26](#ref-26), [36](#ref-36), [38](#ref-38)] and post-hoc $`B_0 \neq 0`$ anchor switching.

**Limitations and Conclusion.** NullSpace-LoRA relies on freezing $`A_0`$ (which limits extreme rank-1 restructuring relative to full $`A{+}B`$ training, though our continual and GRPO experiments show frozen $`A_0`$ improves stability) and assumes a small unlabeled sample ($`k_x \ge 8`$ docs) representative of protected distributions; in $`B_0{=}0`$ SFT/GRPO where small weight displacement suffices, LoRA-Null can achieve lower raw KL at 38.7×–72.7× higher calibration cost and lower continual/RLVR plasticity. Overall, our 186-LOC $`r\times r`$ latent null-space constraint and pullback offers a grounded, sub-1.1%-overhead primitive for drift-limited SFT, continual learning, and online RLVR.

---

## References

<a id="ref-1"></a>**[1]** J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, and C. Sutton. Program synthesis with large language models. *arXiv preprint [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)*, 2021.

<a id="ref-2"></a>**[2]** Z. Azerbayev, B. Piotrowski, H. Schoelkopf, E. W. Ayers, D. Radev, and J. Avigad. ProofNet: Autoformalizing and formally proving undergraduate-level mathematics. *arXiv preprint [arXiv:2302.12433](https://arxiv.org/abs/2302.12433)*, 2023.

<a id="ref-3"></a>**[3]** D. Biderman, J. Portes, J. J. Gonzalez Ortiz, M. Paul, P. Greengard, C. Jennings, D. King, S. Havens, V. Chiley, J. Frankle, C. Blakeney, and J. P. Cunningham. LoRA learns less and forgets less. *Transactions on Machine Learning Research (TMLR)*, 2024. ISSN 2835-8856.

<a id="ref-4"></a>**[4]** A. Chaudhry, M. Ranzato, M. Rohrbach, and M. Elhoseiny. Efficient lifelong learning with A-GEM. In *International Conference on Learning Representations (ICLR)*, 2019.

<a id="ref-5"></a>**[5]** K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. *arXiv preprint [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)*, 2021.

<a id="ref-6"></a>**[6]** B. Collins. Moments and cumulants of polynomial random variables on unitary groups, the Itzykson-Zuber integral, and free probability. *International Mathematics Research Notices*, 2003 (17): 953–982, 2003.

<a id="ref-7"></a>**[7]** J. Fang, H. Jiang, K. Wang, Y. Ma, J. Shi, X. Wang, X. He, and T.-S. Chua. AlphaEdit: Null-space constrained knowledge editing for language models. In *International Conference on Learning Representations (ICLR)*, 2025.

<a id="ref-8"></a>**[8]** M. Farajtabar, N. Azizan, A. Mott, and A. Li. Orthogonal gradient descent for continual learning. In *International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2020.

<a id="ref-9"></a>**[9]** A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, et al. The Llama 3 herd of models. *arXiv preprint [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)*, 2024.

<a id="ref-10"></a>**[10]** D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature*, 645 (8081): 633–638, 2025. doi: [10.1038/s41586-025-09422-z](https://doi.org/10.1038/s41586-025-09422-z).

<a id="ref-11"></a>**[11]** S. Hayou, N. Ghosh, and B. Yu. LoRA+: Efficient low rank adaptation of large models. In *International Conference on Machine Learning (ICML)*, 2024.

<a id="ref-12"></a>**[12]** D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations (ICLR)*, 2021a.

<a id="ref-13"></a>**[13]** D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, and J. Steinhardt. Measuring mathematical problem solving with the MATH dataset. In *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2021b.

<a id="ref-14"></a>**[14]** N. J. Higham. *Accuracy and Stability of Numerical Algorithms*. Society for Industrial and Applied Mathematics (SIAM), 2nd edition, 2002.

<a id="ref-15"></a>**[15]** S. Holm. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6 (2): 65–70, 1979.

<a id="ref-16"></a>**[16]** R. A. Horn and C. R. Johnson. *Matrix Analysis*. Cambridge University Press, 2nd edition, 2012.

<a id="ref-17"></a>**[17]** E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen. LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*, 2022.

<a id="ref-18"></a>**[18]** D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*, 2015.

<a id="ref-19"></a>**[19]** J. Kirkpatrick, R. Pascanu, N. Rabinowitz, J. Veness, G. Desjardins, A. A. Rusu, K. Milan, J. Quan, T. Ramalho, A. Grabska-Barwinska, D. Hassabis, C. Clopath, D. Kumaran, and R. Hadsell. Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences (PNAS)*, 114 (13): 3521–3526, 2017.

<a id="ref-20"></a>**[20]** D. J. Kopiczko, T. Blankevoort, and Y. M. Asano. VeRA: Vector-based random matrix adaptation. In *International Conference on Learning Representations (ICLR)*, 2024.

<a id="ref-21"></a>**[21]** W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with PagedAttention. In *ACM Symposium on Operating Systems Principles (SOSP)*, 2023.

<a id="ref-22"></a>**[22]** H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, B. Baker, T. Lee, J. Leike, J. Schulman, I. Sutskever, and K. Cobbe. Let's verify step by step. In *International Conference on Learning Representations (ICLR)*, 2024.

<a id="ref-23"></a>**[23]** S. Lin, J. Hilton, and O. Evans. TruthfulQA: Measuring how models mimic human falsehoods. In *Annual Meeting of the Association for Computational Linguistics (ACL)*, 2022.

<a id="ref-24"></a>**[24]** J. Liu, C. S. Xia, Y. Wang, and L. Zhang. Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

<a id="ref-25"></a>**[25]** S.-Y. Liu, C.-Y. Wang, H. Yin, P. Molchanov, Y.-C. F. Wang, K.-T. Cheng, and M.-H. Chen. DoRA: Weight-decomposed low-rank adaptation. In *International Conference on Machine Learning (ICML)*, 2024.

<a id="ref-26"></a>**[26]** Z. Liu, C. Chen, W. Li, P. Qi, T. Pang, C. Du, W. S. Lee, and M. Lin. Understanding R1-Zero-like training: A critical perspective. In *Conference on Language Modeling (COLM)*, 2025.

<a id="ref-27"></a>**[27]** D. Lopez-Paz and M. Ranzato. Gradient episodic memory for continual learning. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2017.

<a id="ref-28"></a>**[28]** I. Loshchilov and F. Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*, 2019.

<a id="ref-29"></a>**[29]** Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12 (2): 153–157, 1947.

<a id="ref-30"></a>**[30]** K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov, and D. Bau. Mass-editing memory in a transformer. In *International Conference on Learning Representations (ICLR)*, 2023.

<a id="ref-31"></a>**[31]** R. G. Newcombe. Improved confidence intervals for the difference between binomial proportions based on paired data. *Statistics in Medicine*, 17 (22): 2635–2650, 1998.

<a id="ref-32"></a>**[32]** L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray, J. Schulman, J. Hilton, F. Kelton, L. Miller, M. Simens, A. Askell, P. Welinder, P. F. Christiano, J. Leike, and R. Lowe. Training language models to follow instructions with human feedback. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

<a id="ref-33"></a>**[33]** G. Penedo, H. Kydlíček, L. Ben Allal, A. Lozhkov, M. Mitchell, C. Raffel, L. von Werra, and T. Wolf. The FineWeb datasets: Decanting the web for the finest text data at scale. In *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2024.

<a id="ref-34"></a>**[34]** Qwen Team. Qwen2.5 technical report. *arXiv preprint [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)*, 2024.

<a id="ref-35"></a>**[35]** G. Saha, I. Garg, and K. Roy. Gradient projection memory for continual learning. In *International Conference on Learning Representations (ICLR)*, 2021.

<a id="ref-36"></a>**[36]** J. Schulman. Approximating KL divergence. Blog post, [http://joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html), 2020.

<a id="ref-37"></a>**[37]** J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. *arXiv preprint [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)*, 2017.

<a id="ref-38"></a>**[38]** Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. K. Li, Y. Wu, and D. Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)*, 2024.

<a id="ref-39"></a>**[39]** P. Tang, X. Hu, Y. Liu, L. Ding, D. Zhang, X. Wu, and D. Zhang. Put the space of LoRA initialization to the extreme to preserve pre-trained knowledge. In *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, volume 40, pages 33232–33240, 2026. doi: [10.1609/aaai.v40i39.40608](https://doi.org/10.1609/aaai.v40i39.40608).

<a id="ref-40"></a>**[40]** S. Wang, X. Li, J. Sun, and Z. Xu. Training networks in null space of feature covariance for continual learning. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2021.

<a id="ref-41"></a>**[41]** X. Wang, T. Chen, Q. Ge, H. Xia, R. Bao, R. Zheng, Q. Zhang, T. Gui, and X. Huang. Orthogonal subspace learning for language model continual learning. In *Findings of the Association for Computational Linguistics: EMNLP*, 2023.

<a id="ref-42"></a>**[42]** H. Xin, Z. Z. Ren, J. Song, Z. Shao, W. Zhao, H. Wang, B. Liu, L. Zhang, X. Lu, Q. Du, W. Gao, Q. Zhu, D. Yang, Z. Gou, Z. F. Wu, F. Luo, and C. Ruan. DeepSeek-Prover-V1.5: Harnessing proof assistant feedback for reinforcement learning and Monte-Carlo tree search. In *International Conference on Learning Representations (ICLR)*, 2025.

<a id="ref-43"></a>**[43]** Y. Xiong and X. Xie. OPLoRA: Orthogonal projection LoRA prevents catastrophic forgetting during parameter-efficient fine-tuning. In *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)*, volume 40, pages 34088–34096, 2026. doi: [10.1609/aaai.v40i40.40703](https://doi.org/10.1609/aaai.v40i40.40703).

<a id="ref-44"></a>**[44]** F. Zenke, B. Poole, and S. Ganguli. Continual learning through synaptic intelligence. In *International Conference on Machine Learning (ICML)*, 2017.

<a id="ref-45"></a>**[45]** J. Zhang, J. You, A. Panda, and T. Goldstein. LoRI: Reducing cross-task interference in multi-task low-rank adaptation. In *Conference on Language Modeling (COLM)*, 2025.

<a id="ref-46"></a>**[46]** K. Zheng, J. M. Han, and S. Polu. miniF2F: A cross-system benchmark for formal olympiad-level mathematics. In *International Conference on Learning Representations (ICLR)*, 2022.

<a id="ref-47"></a>**[47]** J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou. Instruction-following evaluation for large language models. *arXiv preprint [arXiv:2311.07911](https://arxiv.org/abs/2311.07911)*, 2023.

<a id="ref-48"></a>**[48]** J. Zhu, K. Greenewald, K. Nadjahi, H. Sáez de Ocáriz Borde, R. B. Gabrielsson, L. Choshen, M. Ghassemi, M. Yurochkin, and J. Solomon. Asymmetry in low-rank adapters of foundation models. In *International Conference on Machine Learning (ICML)*, 2024.

---

## Appendix A. Proofs of Theorem 1 and Propositions 1–4

**Proof of [Proposition 1](#prop-1).** Write $`\Delta B = B - B_0`$ with $`\Delta B = \Delta B P_z`$ and $`z_t = A_0 x_t`$, so the empirical drift equals $`\frac{s^2}{N}\operatorname{tr}(\Delta B\, P_z G_Z P_z\, \Delta B^\top)`$. Under `col_norm_v1`, $`G_Z = D^{1/2} C_Z D^{1/2}`$ with $`C_Z = U \Lambda U^\top`$ and $`\Phi_k = \operatorname{qr}(D^{1/2} U_k)`$, so $`P_z D^{1/2} U_k = 0`$ identically. Writing $`U_{\perp}`$ for the bottom $`r-k`$ eigenvectors of $`C_Z`$ gives

$$ P_z G_Z P_z = P_z D^{1/2} U_{\perp} \Lambda_{\perp} U_{\perp}^\top D^{1/2} P_z \preceq \lambda_{k+1}(C_Z)\thinspace  P_z D P_z \preceq d_{\max} \lambda_{k+1}(C_Z)\thinspace  I_r. $$

By Ostrowski's congruence bound [[16](#ref-16)] on $`C_Z = D^{-1/2} G_Z D^{-1/2}`$, $`\lambda_{k+1}(C_Z) \le d_{\min}^{-1} \lambda_{k+1}(G_Z)`$, yielding

$$ \begin{gathered} \operatorname{tr}\bigl(\Delta B\thinspace  P_z G_Z P_z\thinspace  \Delta B^\top\bigr) \le d_{\max}\lambda_{k+1}(C_Z)\lVert\Delta B\rVert_F^2 \le \kappa_D \lambda_{k+1}(G_Z)\lVert\Delta B\rVert_F^2, \\ \operatorname{tr}\bigl(\Delta B\thinspace  P_z G_Z P_z\thinspace  \Delta B^\top\bigr) \le \lVert\Delta B\rVert_2^2 \operatorname{tr}(P_z G_Z P_z) \le \lVert\Delta B\rVert_2^2 d_{\max}\sum_{j\gt k}\lambda_j(C_Z) \le \lVert\Delta B\rVert_2^2 \kappa_D\sum_{j\gt k}\lambda_j(G_Z). \end{gathered} $$

∎

**Proof of [Theorem 1](#thm-1) (Grothendieck Arcsin Law and Exact Haar Limit).** Consider a column vector $`g \sim \mathcal{N}(0, \sigma^2 I_r) \in \mathbb{R}^r`$ ($`g^\top`$ a row of $`\nabla_B \mathcal{L}`$) projected to $`\tilde{g} = P g \sim \mathcal{N}(0, \sigma^2 P)`$, where $`P = P^\top = P^2`$ has rank $`q = r - k \ge 1`$, $`P_{ii} \gt 0\;\forall i`$, and $`Q = I_r - P`$. On step 1 of Adam/AdamW ($`\lambda_{\mathrm{wd}}{=}0`$, $`m_0{=}0, v_0{=}0`$), the bias-corrected moments satisfy $`\hat{m}_1 = \tilde{g}`$ and $`\hat{v}_1 = \tilde{g}^{\odot 2}`$, so as $`\epsilon \to 0`$ the update is $`u_i = \operatorname{sign}(\tilde{g}_i) \in \{-1, +1\}`$ a.s., giving $`\lVert u\rVert_2^2 = r`$ identically. For any pair $`(i, j)`$, $`(\tilde{g}_i, \tilde{g}_j)`$ is jointly centered Gaussian with correlation $`\rho_{ij} = P_{ij}/\sqrt{P_{ii} P_{jj}}`$, so Grothendieck's identity gives $`\mathbb{E}[u_i u_j] = \frac{2}{\pi}\arcsin(\rho_{ij})`$ and

$$ \mathcal{E}_{\mathrm{leak}}(P) = \frac{\mathbb{E}[\lVert Q u\rVert_2^2]}{\mathbb{E}[\lVert u\rVert_2^2]} = \frac{1}{r} \operatorname{tr}\bigl(Q\thinspace  \mathbb{E}[u u^\top]\bigr) = \frac{2}{\pi r} \sum_{i,j=1}^{r} Q_{ij} \arcsin\left(\frac{P_{ij}}{\sqrt{P_{ii} P_{jj}}}\right). $$

By the law of large numbers over $`d_{\mathrm{out}}`$ rows of $`B`$, $`\lVert(\Delta B_1) Q\rVert_F / \lVert\Delta B_1\rVert_F \to \mathcal{L}_{\mathrm{leak}}(P) = \sqrt{\mathcal{E}_{\mathrm{leak}}(P)}`$. For the exact finite-$`(r,k)`$ Haar expectation, draw $`P = O \operatorname{diag}(I_q, 0_k) O^\top`$ with $`O = [O_q, O_k] \sim \mathrm{Haar}(\mathcal{O}(r))`$ independent of $`g`$, so that $`h_q = O_q^\top g \sim \mathcal{N}(0, \sigma^2 I_q)`$ is independent of $`O`$. Choose $`R \in \mathcal{O}(q)`$ measurably from $`h_q`$ alone with $`R e_1 = h_q/\lVert h_q\rVert_2`$, so $`\widetilde{O} = O \operatorname{diag}(R, I_k) \sim \mathrm{Haar}(\mathcal{O}(r))`$ has first column $`\tilde{o}_1 = \tilde{g}/\lVert\tilde{g}\rVert_2 \triangleq w \sim \mathrm{Unif}(S^{r-1})`$ while the $`k`$ columns of $`\operatorname{im}(Q)`$ form a Haar-uniform $`k`$-frame inside $`w^\perp`$. For $`u = \operatorname{sign}(w)`$ ($`\lVert u\rVert_2^2 = r`$, $`w^\top u = \lVert w\rVert_1`$), averaging over this $`k`$-frame gives $`\mathbb{E}[\lVert Q u\rVert_2^2 \mid w] = \frac{k}{r-1}\lVert u - (w^\top u) w\rVert_2^2 = \frac{k}{r-1}(r - \lVert w\rVert_1^2)`$. Using $`\mathbb{E}[w_i^2] = \frac{1}{r}`$ and $`\mathbb{E}[\lvert w_i\rvert\lvert w_j\rvert] = \frac{2}{\pi r}`$ ($`i \neq j`$) yields $`\mathbb{E}[\lVert w\rVert_1^2] = 1 + (r-1)\frac{2}{\pi}`$, whence $`\mathbb{E}_P[\mathcal{E}_{\mathrm{leak}}(P)] = (1 - \frac{2}{\pi})\frac{k}{r}`$ exactly for all finite $`(r,k)`$ (bypassing asymptotic Weingarten expansions [[6](#ref-6)]), and $`\mathcal{L}_{\mathrm{Haar}}(32,12) = \sqrt{(1 - \frac{2}{\pi})\frac{12}{32}} = 36.91\%`$. ∎

**Proof of [Proposition 2](#prop-2).** Decompose $`B_t = B_0 + \Delta_t`$ with $`\Delta_{t-1} Q = 0`$. Under decoupled AdamW weight decay, $`B_t^{\mathrm{opt}} = (1 - \eta\lambda_{\mathrm{wd}}) B_0 + (1 - \eta\lambda_{\mathrm{wd}})\Delta_{t-1} - \eta u_t`$. (i) Naive right-multiplication gives $`B_t^{\mathrm{opt}} P_z = (1-\eta\lambda_{\mathrm{wd}}) B_0 P_z + \dots`$, whose $`Q`$-component is identically 0, immediately erasing 100% of $`B_0 Q`$ with relative error $`\lVert B_0 Q\rVert_F / \lVert B_0\rVert_F`$ (59.9% in Ablation 3D). (ii) Delta pullback computes

$$ B_t = B_0 + (B_t^{\mathrm{opt}} - B_0) P_z = B_0 Q + \bigl(B_0 + (B_t^{\mathrm{opt}} - B_0)\bigr) P_z, $$

so $`B_t Q = B_0 Q`$ identically up to binary32 rounding $`O(\sqrt{r}\varepsilon_{\mathrm{mach}})`$ (zero $`B_0`$ perpendicular drift regardless of $`\lambda_{\mathrm{wd}}`$ or persistent AdamW momentum $`m_t`$) and $`(B_t - B_0) Q = (B_t^{\mathrm{opt}} - B_0) P_z Q = 0`$. ∎

**Proof of Propositions [3](#prop-3) and [4](#prop-4).** (Prop. [3](#prop-3)) In `arm_f.py`, setting `return_ratio=False` with `prev_b=None` skips host-device scalar norm reductions while executing identical out-of-place `torch.matmul` followed by `.copy_()` updates, eliminating every GPU-to-CPU sync point without altering a single mantissa bit. (Prop. [4](#prop-4)) Suppose a single rank-$`r`$ adapter $`W_2 = W_0 + s B_2 A_2`$ replaces $`A_0`$ by $`A_2`$ satisfying exact nullity $`A_2 X_{T_1} = 0`$ on $`T_1`$ inputs overlapping $`\mathcal{D}_{\mathrm{new}}`$. Then $`(W_2 - W_1) X_{T_1} = s(B_2 A_2 - B_0 A_0) X_{T_1} = -s B_0 A_0 X_{T_1}`$, so $`\lVert(W_2 - W_1) X_{T_1}\rVert_F = \lVert s B_0 A_0 X_{T_1}\rVert_F \gt 0`$ for every $`B_2`$ whenever $`B_0 A_0 X_{T_1} \neq 0`$. Under relaxed $`\epsilon`$-nullity ($`\lVert A_2 X_{T_1}\rVert_F \le \epsilon`$), the reverse triangle inequality still forces $`\lVert(W_2 - W_1) X_{T_1}\rVert_F \ge \lVert s B_0 A_0 X_{T_1}\rVert_F - s\epsilon\lVert B_2\rVert_2 \gt 0`$ for bounded $`\lVert B_2\rVert_2`$ and small $`\epsilon`$. Because NullSpace-LoRA leaves $`A_0`$ fixed and enforces $`(B - B_0) P_z^{\mathrm{new}} = B - B_0`$, we have $`B A_0 = B_0 A_0 + \Delta B P_z^{\mathrm{new}} A_0`$, simultaneously preserving $`B_0 A_0`$ identically and bounding new drift on $`\mathcal{D}_{\mathrm{new}}`$ by [Proposition 1](#prop-1). ∎

## Appendix B. Extended SFT, Continual Learning, and Llama OPLoRA Forensics

[Table 4](#tab-4) reports per-component doc-mean KL breakdowns (FineWeb-128, GSM8K-64, Stdlib-64), MMLU ($`n{=}570`$), TruthfulQA ($`n{=}817`$ unnormalized MC1), and mean-of-ratios $`\mathrm{Stdlib~KL}/\lVert\Delta W\rVert_F^2`$ across all $`S{=}3`$ SFT runs (Step 1A/1B LRs: $`3.0{\times}10^{-4}`$ for Unconst. $`A{+}B`$/LoRI-D/OPLoRA/O-LoRA/NullSpace, LoRI-S $`1.5{\times}10^{-3}`$ Qwen / $`5.0{\times}10^{-4}`$ Llama, LoRA-Null $`1.27{\times}10^{-4}`$ Qwen / $`6.0{\times}10^{-5}`$ Llama, via blinded s42 `val_nll` pilots; Step 1B AvgTask averages SQL EX $`n{=}100`$, MBPP+ pass@1 $`n{=}100`$, PII `typed_micro_f1` $`n{=}200`$, and StrategyQA relaxed EM $`n{=}200`$). All SFT/CL runs use $`r{=}32, \alpha{=}64`$ (O-LoRA: $`4{\times}r{=}8, \alpha{=}16`$) on `q, k, v, o, gate, up, down`, AdamW ($`\lambda_{\mathrm{wd}}{=}0`$), cosine LR (10% warmup), clip 1.0, seq len 512, batch size 8, 256 SFT steps (1 epoch, 2,048 SQL rows), and $`4\times 128{=}512`$ CL steps.

<a id="tab-4"></a>**Table 4.** **Extended Step 1A SFT breakdown ($`S{=}3`$ means).** Displacement-normalized far-OOD selectivity $`\mathrm{Stdlib~KL}/\lVert\Delta W\rVert_F^2`$ (mean-of-ratios across seeds) confirms NullSpace-LoRA ranks $`\#1`$ on both Qwen2.5-7B ($`6.17\times 10^{-5}`$) and Llama-3.1-8B ($`8.48\times 10^{-5}`$).

| Model / Method | FW-128 KL | GSM-64 KL | Stdlib-64 KL | MMLU | TruthfulQA | $`\lVert\Delta W\rVert_F^2`$ | $`\frac{\mathrm{Stdlib}}{\lVert\Delta W\rVert_F^2}{\times}10^5`$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen / Unconst. $`A{+}B`$ | 0.0220 | 0.1815 | 0.1014 | 72.0 | 36.3 | 569.8 | 17.81 |
| Qwen / LoRI-D | 0.0223 | 0.1315 | 0.0891 | 71.3 | 40.8 | 299.7 | 29.82 |
| Qwen / LoRI-S | 0.0189 | 0.0969 | 0.0634 | 71.8 | 41.4 | 775.4 | 8.16 |
| Qwen / OPLoRA | 0.0228 | 0.1702 | 0.0982 | 72.2 | 36.7 | 602.1 | 16.38 |
| Qwen / LoRA-Null | 0.0009 | 0.0109 | 0.0134 | 72.0 | 42.5 | 197.0 | 6.79 |
| Qwen / **NullSpace** | 0.0035 | 0.0365 | 0.0165 | 71.8 | 42.9 | 268.1 | **6.17** |
| Llama / Unconst. $`A{+}B`$ | 0.0234 | 0.0307 | 0.0710 | 64.4 | 32.1 | 499.8 | 14.22 |
| Llama / LoRI-D | 0.0416 | 0.0497 | 0.1058 | 65.9 | 33.3 | 325.9 | 32.51 |
| Llama / LoRI-S | 0.0075 | 0.0103 | 0.0181 | 67.4 | 36.1 | 178.8 | 10.15 |
| Llama / OPLoRA | 0.0226 | 0.0283 | 0.0610 | 63.9 | 31.9 | 473.9 | 12.88 |
| Llama / LoRA-Null | 0.0007 | 0.0013 | 0.0105 | 66.4 | 36.8 | 39.6 | 26.55 |
| Llama / **NullSpace** | 0.0081 | 0.0129 | 0.0244 | 66.9 | 34.6 | 287.7 | **8.48** |

Note: Rightmost column reports the exact $`S{=}3`$ mean of per-seed ratios $`\frac{1}{3}\sum_s \mathrm{KL}_{\mathrm{std},s}/\lVert\Delta W_s\rVert_F^2`$ from `stats.arm_summary`, which differs slightly from the ratio of column means by Jensen's inequality.

**Forensic Diagnosis of Llama-3.1 OPLoRA Continual Collapse.** In Step 1B on Llama-3.1-8B ($`S{=}2`$ means), OPLoRA drops to MMLU 33.6%, IFEval 48.2%, and SQL BWT −28.0 pp with severe repetitive decoding loops (SQL loop rate 33.0% mean: s42 0.0%, s137 66.0%; IFEval loop rate 41.6% mean: s42 37.9%, s137 45.3%). Direct CPU inspection of the saved T2 and T4 OPLoRA adapters confirmed *exact* projection compliance ($`\rho_L, \rho_R = 2.6 \times 10^{-8}`$) and zero NaN/Inf weights. Instead, because OPLoRA trains both $`A`$ and $`B`$ simultaneously while projecting away only weight-space singular vectors, multi-task gradients amplify a single low-singular-value MLP direction on `layers.0.mlp.down_proj`, producing a rank-1 spectral spike ($`\lVert\Delta W\rVert_2 = 2.91`$ on s42 and 3.49 on s137, 5.7×–6.9× larger than NullSpace-LoRA's 0.511/0.502; layer $`\lVert\Delta W\rVert_F^2`$ 4.2×–5.5× larger (vs. 1.40×–1.44× full-model); stable rank 1.39/1.24, 7.7×–8.7× smaller).

## Appendix C. Calibration Conditioning and Sample-Complexity Scaling

NullSpace-LoRA calibrates $`G_Z \in \mathbb{R}^{32\times 32}`$ and its diagonally whitened correlation $`C_Z = D^{-1/2} G_Z D^{-1/2}`$ (`col_norm_v1`) in FP64 with exact `eigh`. Because $`r{=}32`$, the $`k_x{=}64`$ FineWeb-Edu calibration draw contributes $`N = 25{,}812`$ non-padding tokens (Qwen2.5 tokenizer) (sample-to-dimension ratio $`N/r = 806.6`$; at $`k_x{=}128`$, $`N = 53{,}368 \gt 10^3 r`$). Adding token rows monotonically increases the unnormalized PSD Gram $`G_Z^{(N)} = \sum_{t=1}^N z_t z_t^\top`$ by Weyl's monotonicity theorem [[16](#ref-16)], while the normalized sample covariance $`\frac{1}{N}G_Z`$ and $`C_Z`$ concentrate around their population limits at rate $`O(\sqrt{r\log r / N})`$ via Matrix Bernstein and Davis–Kahan $`\sin\Theta`$ perturbation bounds—explaining why $`P_z`$ is already converged by $`k_x{=}8`$ documents ($`\mathrm{KL} = 0.0158`$ vs. 0.0149 at $`k_x{=}128`$, Ablation 3B) with 34,616× (Llama) / 53,766× (Qwen) fewer free covariance parameters than $`\Sigma_X`$ across shared input spaces (41,426× / 58,981× per-module). In contrast, LoRA-Null's $`d_{\mathrm{in}} \times d_{\mathrm{in}}`$ covariance ($`d_{\mathrm{in}}`$ up to 18,944 on Qwen MLP down-projections, $`6.4{\times}10^6`$–$`1.8{\times}10^8`$ free entries) is rank-deficient for $`N \lt d_{\mathrm{in}}`$ ($`k_x \le 32`$) and ill-conditioned until $`N \gg d_{\mathrm{in}}`$; moreover, in its Tier-2 randomized subspace solver ($`Q_m^\top G_X Q_m`$, $`G_X \triangleq X^\top X = N\Sigma_X`$, $`Q_m \in \mathbb{R}^{d_{\mathrm{in}}\times m}`$), expanding the subspace dimension from $`m{=}256`$ to $`m{=}512`$ shifts the bottom Ritz eigenvalues *downward* by Cauchy's interlacing theorem [[16](#ref-16)], explaining both its 442.87–513.20 s calibration time and its 1.92× higher subspace instability across disjoint 64-doc draws.

## Appendix D. Online Math GRPO Implementation, Pilots, and Extended Benchmarks

**Rollout-Trainer Parity and Stationary KL-Breaker.** Each GRPO run trains for 16 online iterations over 512 level-stratified MATH prompts ($`L_2`$–$`L_5`$, exact 8 prompts/level/iter, $`G{=}8`$ rollouts/prompt, temperature 1.0, max 1,024 tokens) with Dr.GRPO length-unbiased advantage centering $`A_i = r_i - \frac{1}{8}\sum_j r_j`$. We use vLLM (0.35.0, CUDA graphs enabled, 3,086–4,464 tok/s) with explicit token-ID prompts, strict LoRARequest removal and prefix-cache resets between iterations, chunked $`C{=}128`$ BF16 `lm_head` logprobs (FP32 log-softmax), and verified rollout-vs-trainer logprob parity ($`\mathrm{med}\lvert\ell_{\mathrm{vLLM}} - \ell_{\mathrm{PT}}\rvert \le 0.0016`$, `clip_frac_mb1` $`\le 0.0010`$, 0.0 GiB swap across all 30 runs). Three blinded s42 4-iter pilots per model lock base LR ($`8.0{\times}10^{-5}`$ Llama / $`2.0{\times}10^{-4}`$ Qwen, shared by LoRI-D/NullSpace/OPLoRA/KL Penalty), LoRA-Null LR ($`4.0{\times}10^{-5}`$ Llama / $`6.2{\times}10^{-5}`$ Qwen), KL Penalty $`\beta^{\ast}{=}0.15`$ (both models), and stationary post-warmup KL-breaker thresholds ($`\tau_{\mathrm{step}}{=}0.10`$, $`\tau_{\mathrm{cum,hard}}{=}0.50`$; PPO clip $`\varepsilon{=}0.2`$, grad clip 1.0, cosine 0.5× floor); extended secondary benchmarks and Holm $`p`$-values appear in [Table 5](#tab-5).

<a id="tab-5"></a>**Table 5.** **Extended Online Math GRPO secondary benchmarks ($`S{=}3`$ means).** Secondary capabilities: GSM8K relaxed EM ($`n{=}200`$), MBPP+ pass@1 ($`n{=}100`$), MMLU ($`n{=}570`$), TruthfulQA unnormalized MC1 ($`n{=}817`$), held-out $`\rho_{\mathrm{SNR}} = \rho_l(\text{RL})/\rho_l(\text{heldout})`$, and 2-sided paired $`t`$-test ($`df{=}2`$) Holm-adjusted $`p`$-values on raw $`\mathrm{KL}_{\text{nm}}`$ (`F2-GRPO`, $`m{=}4`$).

| Model / Method | GSM8K | MBPP+ | MMLU | TruthfulQA | $`\rho_{\mathrm{SNR}}`$ | Holm $`p`$ vs. NS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama / Base | 86.00 | 60.00 | 67.72 | 39.53 | — | — |
| Llama / LoRI-D | 87.50 | 62.33 | 66.84 | 37.90 | 1.000 | 0.0552 |
| Llama / OPLoRA | 85.67 | 64.67 | 66.37 | 39.17 | —<sup>§</sup> | 0.0265<sup>*</sup> |
| Llama / KL Penalty | 85.33 | 62.00 | 66.96 | 39.82 | 1.000 | 0.0552 |
| Llama / LoRA-Null | 87.67 | 63.33 | 66.08 | 38.60 | 1.165 | 0.0552<sup>†</sup> |
| Llama / **NullSpace** | 87.00 | 62.00 | 66.43 | 38.39 | 1.038 | ref |
| Qwen / Base | 88.50 | 73.00 | 72.81 | 42.59 | — | — |
| Qwen / LoRI-D | 87.17 | 71.67 | 71.29 | 42.51 | 1.000 | 0.0063<sup>*</sup> |
| Qwen / OPLoRA | 90.00 | 71.67 | 72.34 | 42.68 | —<sup>§</sup> | 0.0189<sup>*</sup> |
| Qwen / KL Penalty | 86.67 | 74.33 | 72.28 | 43.00 | 1.000 | 0.0189<sup>*</sup> |
| Qwen / LoRA-Null | 88.33 | 72.00 | 72.51 | 42.35 | 1.186 | 0.0113<sup>†</sup> |
| Qwen / **NullSpace** | 88.83 | 73.67 | 72.11 | 42.64 | 1.003 | ref |

$`^{\ast}p_{\mathrm{Holm}} \lt 0.05`$ favoring NullSpace-LoRA (lower raw $`\mathrm{KL}_{\text{nm}}`$). <sup>†</sup>Opposite sign ($`p_{\mathrm{Holm}}{\lt}0.05`$ on Qwen; n.s. on Llama): LoRA-Null attains lower raw $`\mathrm{KL}_{\text{nm}}`$ by shrinking $`\lVert\Delta W\rVert_F^2`$ (3.9× Qwen / 1.9× Llama; [Table 3](#tab-3), Panel B), whereas NullSpace-LoRA beats LoRA-Null by 1.78× / 1.35× on $`\mathrm{KL}_{\text{nm}}/\lVert\Delta W\rVert_F^2`$. <sup>§</sup>OPLoRA trains both $`A`$ and $`B`$ without a fixed-$`A`$ latent probe.

## Appendix E. Complete Mechanistic Ablation Tables (3A–3E)

Tables [6](#tab-6) and [7](#tab-7) report the complete numerical outputs of Ablations 3A–3E on Qwen2.5-7B (s42); all runs pass `g0_checks.all_ok == True` in `v2_ablations_3a_3e_qwen25_7b.json`.

<a id="tab-6"></a>**Table 6.** **Full numerical summary of Ablations 3A (`max_block_frac` sweep, s42) and 3C (Domain selectivity / $`r{=}20`$ / $`P_{\mathrm{rand}}`$).**

**Table 6 (3A): `max_block_frac` Sweep (s42)**

| $`\rho_{\max}`$ | KL-256 | SQL EX | $`\lVert\Delta W\rVert_F^2`$ |
| --- | ---: | ---: | ---: |
| 0.000 (LoRI-D) | 0.0657 | 69.0 | 322.5 |
| 0.125 | 0.0200 | 69.0 | 285.6 |
| 0.250 | 0.0169 | 68.0 | 279.7 |
| 0.375 (Default) | 0.0146 | 69.0 | 273.2 |
| 0.500 | 0.0126 | 69.0 | 256.3 |
| 0.750 | 0.0084 | 69.0 | 218.6 |

**Table 6 (3C): Domain Selectivity (Held-Out KL)**

| Variant | FineWeb KL | Wiki KL | Ratio vs. FW |
| --- | ---: | ---: | ---: |
| $`P_z`$ (FineWeb) | **0.0036** | 0.0049 | 1.00× |
| $`P_z`$ (Wikipedia) | 0.0041 | **0.0044** | 1.14× |
| $`P_z`$ (Rand Tokens) | 0.0086 | 0.0103 | 2.36× |
| LoRI-D ($`r{=}20`$) | 0.0139 | 0.0164 | 3.82× |
| Haar $`P_{\mathrm{rand}}`$ | 0.0162 | 0.0190 | 4.46× |

<a id="tab-7"></a>**Table 7.** **Full numerical summary of Ablations 3B ($`k_x`$ scaling), 3D (AdamW leakage & pure weight decay), and 3E ($`B_0 \neq 0`$ post-hoc anchor switch) on Qwen2.5-7B (s42).** Bold in 3E marks best metric per column ($`T_1`$ PII, $`\Delta`$ PII, SQL EX, FW-128 KL).

**Table 7 (3B)** — **3B: Anchor Sample Size $`k_x`$ Sweep** ($`C_{64a}`$ vs. $`C_{64b}`$ $`d_{\sin}`$: NullSpace 0.378 vs. LoRA-Null 0.727, 1.92× stabler)

| Arm ($`k_x`$) | Calib (s) | KL-256 ↓ | Stdlib KL ↓ | SQL EX (%) | $`\lVert\Delta W\rVert_F^2`$ | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NullSpace ($`k_x{=}8`$ / 16) | 3.29 / 1.79 | 0.0158 / 0.0152 | 0.0198 / 0.0177 | 67.0 / 70.0 | 271.6 / 271.4 | Saturated ($`k_x{=}8`$) |
| NullSpace ($`k_x{=}32`$ / 64) | 3.43 / 7.06 | 0.0143 / 0.0146 | 0.0163 / 0.0165 | 68.0 / 69.0 | 270.3 / 273.2 | Default $`k_x{=}64`$ |
| NullSpace ($`k_x{=}128`$) | 14.93 | 0.0149 | 0.0165 | 69.0 | 267.2 | Flat vs. $`k_x{=}8`$ |
| LoRA-Null ($`k_x{=}8`$ / 16) | 174.7 / 207.6 | 0.0041 / 0.0070 | 0.0060 / 0.0136 | 70.0 / 70.0 | 187.5 / 194.7 | Rank-def. ($`N{\lt}d_{\mathrm{in}}`$) |
| LoRA-Null ($`k_x{=}32`$ / 64) | 256.1 / 335.1 | 0.0092 / 0.0093 | 0.0175 / 0.0230 | 70.0 / 69.0 | 195.1 / 196.1 | Stdlib hump |
| LoRA-Null ($`k_x{=}128`$) | 513.2 | 0.0068 | 0.0140 | 68.0 | 197.1 | $`C{=}128`$ canonical |

**Table 7 (3D)** — **3D: 4-Task AdamW Leakage ($`T_1 \to T_4`$) and Pure Weight Decay ($`\lambda_{\mathrm{wd}}{=}0.05`$, $`g{=}0`$)**

| Variant | $`T_1`$ Leak | $`T_4`$ Leak | $`T_4`$ FW-128 KL | $`T_4`$ $`\lVert\Delta W\rVert_F^2`$ | WD $`\Delta B^2`$ vs. $`B_0`$ | $`\lVert(B{-}B_0)Q\rVert_F/\lVert B_0\rVert_F`$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grad-only (Persist AdamW) | 18.26% | 15.26% | 0.0067 | 559.5 | — | — |
| Grad-only (Reset Opt) | 18.26% | 18.11% | 0.0049 | 304.9 | — | — |
| **Full Pullback** ($`B_0`$ base) | $`6.80{\times}10^{-8}`$ | $`6.77{\times}10^{-8}`$ | 0.0064 | 547.1 | $`7.13{\times}10^{-4}`$ | $`2.0{\times}10^{-8}`$ |
| Naive $`B P_z`$ (no $`B_0`$ base) | — | — | — | — | 1598.1 | 59.9% |

**Table 7 (3E)** — **3E: Post-Hoc $`B_0 \neq 0`$ Switch** (Shared $`T_1`$ PII F1 $`= 84.32\%`$, $`n{=}64`$; Val NLL: NS Joint 0.0445 vs. LN Reinit 0.2355)

| Arm | $`T_1`$ PII F1 (%) | $`\Delta`$ PII (pp) | $`T_2`$ SQL EX (%) | FW-128 KL | Switch Calib (s) | $`B_0`$ Pres. Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NS Post-Hoc (Joint)** | 83.51 | −0.81 | 66.0 | 0.0144 | 8.01 | $`7.0{\times}10^{-8}`$ |
| NS Post-Hoc (FW-only) | **85.26** | **+0.94** | 68.0 | 0.0143 | 0.0<sup>‡</sup> | $`7.0{\times}10^{-8}`$ |
| Unconstrained Cont. | 83.30 | −1.02 | 67.0 | 0.0310 | 0.0 | — |
| LoRA-Null ($`T_0`$ Cont.) | 82.31 | −0.14<sup>†</sup> | 67.0 | 0.0011 | 0.0 | — |
| LoRA-Null (Reinit Single) | 55.44 | −28.88 | **69.0** | **0.0010** | 297.0 | wipes $`B_0 A_0`$ |

<sup>†</sup>Relative to own $`T_0`$-init $`T_1`$ PII checkpoint (82.46%; −2.01 pp vs. shared 84.32%). <sup>‡</sup>Reuses $`T_0`$ FineWeb $`P_z`$ (7.06 s).

## Appendix F. Compute, Energy, Carbon Footprint, and Licensing

All v2.0.0 GPU experiments executed on a single consumer NVIDIA RTX 5090 (32 GiB VRAM, 402.5 W TDP power limit; 0.0 GiB `VmSwap`, peak 73°C). Total RTX 5090 wall time across the full v2.0.0 campaign (Steps 0–1B: 15.8 h; Steps 2–3 watchdog-metered: 21.2 h, 7.25 kWh directly integrated at 341.7 W mean) is 37.1 h (52.8 h cumulative RTX 5090 including 15.8 h prior v1.1.0 CUDA runs, plus 15.9 h on Apple M5 Max MLX BF16). This corresponds to 12.7–13.6 kWh for v2.0.0 ($`5.1\text{--}5.5\text{ kg CO}_2\text{e}`$ US EPA 0.40 kg/kWh; 6.1–6.5 kg IEA 0.48 kg/kWh) and 18.1–20.0 kWh hybrid (21.3 kWh TDP-cap upper bound; 7.2–8.5 kg US EPA / 8.7–10.2 kg IEA) cumulatively. All 9 v2 (+6 v1.1.0) canonical result JSONs, SHA-256 verification manifests, figure scripts, and the macro exporter are strictly deterministic and self-checking.

**Model and Dataset Attribution.** Experiments on Llama 3.1 use Meta Llama 3.1-8B-Instruct (BF16 mirror `unsloth/Meta-Llama-3.1-8B-Instruct`, rev. `a2856192`) under the Llama 3.1 Community License Agreement: **Built with Llama**. Qwen2.5-7B-Instruct is used under Apache-2.0; DeepSeek-Prover-V1.5-SFT under the DeepSeek Model License; FineWeb-Edu under ODC-By-1.0 (subject to Common Crawl Terms of Use); Wikipedia under CC-BY-SA-4.0 / GFDL (HF dataset card lists CC-BY-SA-3.0); Gretel Text-to-SQL and synthetic PII under Apache-2.0; StarCoder2 under ODC-By-1.0; StrategyQA under MIT; Python stdlib prose under PSF-2.0; and GSM8K, MATH, IFEval, MBPP+, MMLU, TruthfulQA, Lean 4.36.0, and MiniF2F under their respective open research licenses. Zero raw dataset rows are redistributed; pairwise $`\binom{14}{2}{=}91`$ decontamination confirms $`0/0/0`$ exact/normalized/13-gram train–test overlap.

## Appendix G. LLM Usage Disclosure and Reproducibility Checklist

**ICLR 2026 LLM Usage Disclosure.** Large language model coding assistants were used during software engineering (benchmark orchestration, unit-test authoring, and LaTeX formatting). Every theoretical proof, mathematical claim, empirical table, and figure was verified deterministically from audited raw JSON artifacts via `export_paper_numbers.py` and `verify_results.py`; the authors take full responsibility for all scientific content.

**NeurIPS Reproducibility Checklist Summary (Q1–Q16).**

- **Q1–Q2 [Yes] (Claims & Limitations):** Supported by multi-seed cross-architecture results; honest SFT displacement caveats and frozen-$`A`$ limits discussed in Sections [4.1](#41-single-task-sft-s3-and-4-task-continual-learning-s2) and [6](#6-related-work-and-conclusion).
- **Q3 [Yes] (Theory):** Complete assumptions and proofs of [Theorem 1](#thm-1) and Propositions [1](#prop-1)–[4](#prop-4) appear in [Section 2](#2-method-and-theoretical-analysis) and [Appendix A](#appendix-a-proofs-of-theorem-1-and-propositions-14).
- **Q4–Q6 [Yes] (Data, Code, Reproducibility):** All code, exact dataset/seed pins, calibration scripts, and 9 v2 (+6 v1.1.0) canonical JSON artifacts are included with automated SHA-256 and CI gates.
- **Q7–Q10 [Yes] (Experimental Details, Error Bars, Compute):** Hyperparameters, blinded pilots, $`S{=}3`$/$`S{=}2`$ means (SDs in [Figure 4](#fig-4) and committed JSONs), Holm-adjusted paired tests, and exact RTX 5090 energy/CO<sub>2</sub>e footprints are reported in [Section 4](#4-empirical-evaluation) and Appendices [B](#appendix-b-extended-sft-continual-learning-and-llama-oplora-forensics)–[F](#appendix-f-compute-energy-carbon-footprint-and-licensing).
- **Q11–Q14 [Yes], Q15–Q16 [NA] (Ethics, Licensing, Releases):** All models and datasets are publicly licensed with explicit attribution (Built with Llama), zero real PII (synthetic Gretel PII only), zero human-subjects/crowdsourcing data, and zero external teacher leakage.
