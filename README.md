# NullSpace-LoRA (`v1.0.0`)

**179-LOC drop-in LoRA null-space KL-drift limiter (PyTorch/PEFT & Apple MLX), validated in a `< 4K`-LOC Lean 4.36 RLVR harness.**

Fine-tuning or RL-training a LoRA adapter shifts its output distribution on held-out prompts and triggers KL instability. [`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) (`179` LOC, `< 1 MB` cache) is a drop-in PyTorch/PEFT and Apple Silicon MLX null-space projector that cut held-out KL drift **`4.4×–7.6×`** across held-out math (in/near-domain) and one out-of-domain English technical prose set (`64/64` prompts each on one paired MLX seed-42 run) and reduced online RL KL-breaker skips **`9×`** (`1/25` vs `9/25`) at **`+0.74%` (`< 0.8%`)** milestone overhead — validated end-to-end inside a `< 4K`-LOC single-machine Lean `4.36.0` continual RLVR and fail-closed cryptographic audit harness.

| What are you looking for? | Start here |
|---|---|
| **Drop-in LoRA drift limiting for your own Qwen / Llama SFT or RL loop** | Jump to **[Section 1 (`nullspace_lora`)](#1-drop-in-quickstart-standalone-nullspace-lora)** (~20 lines, 0 harness dependencies) |
| **Minimal single-GPU / MacBook Lean `4.36.0` RLVR + fail-closed audit harness** | Jump to **[Sections 3–7](#3-complete-audited-4-run-scorecard-git_sha--95e5d26-all-44-audit-ok)** (`3,991` LOC, `18` YAML knobs, `1,792` audited proofs) |

![NullSpace-LoRA Held-Out KL Drift and Online RLVR Stability](assets/nullspace_lora_hero.svg)

### How `NullSpace-LoRA` Works (3 Steps)

1. **Tiny `[r × r]` projectors (`880 KB` total for 7B):** Standard null-space methods require gigabytes of `[4096 × 4096]` input covariance matrices per layer; freezing `lora_A` (`LoRI-D`) maps every layer's update `ΔW x = B(A_0 x)` into the `r`-dimensional bottleneck, shrinking each projector `P_z` to `[32 × 32]`.
2. **One-time `5–8s` calibration on `64` plain-text prompts:** Forward `64` anchor prompts once (`5s` MLX, `7–8s` CUDA) to form each layer's correlation-whitened bottleneck projector `P_z`, cached to an `880 KB` safetensors file SHA-256-bound to frozen `lora_A`.
3. **Pre-clip + post-AdamW pullback:** Project both `lora_B` gradients (`g_B <- g_B @ P_z`) **and** post-AdamW weights (`B <- B_0 + (B - B_0) @ P_z`, `weight_decay=0.0`), preventing AdamW's second-moment preconditioner `v_t^{-1/2}` from rotating updates back into protected directions.

*Historical provenance: `NullSpace-LoRA` was originally evaluated as ablation arm `Arm-F` inside the pre-rename `arena_core` `v1.3.4` (`95e5d26`) RLVR harness. [`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) is 100% byte-identical (`0d48ca8d…`), the remaining 11 computational/config/checksum files are byte-reversible to `95e5d26` ([`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)), and all 26 machine-readable files in [`results/`](results/README.md) retain their original `no_arm_f` / `arm_f_pz_gen0.safetensors` / `.arena_cache/arena_core/` identifiers verbatim for cryptographic integrity.*

Documentation & Legal: [`MODEL_CARD.md`](MODEL_CARD.md) · [`results/README.md`](results/README.md) · [`LICENSE`](LICENSE) (MIT) · [`NOTICE`](NOTICE) · [`CODE_SHA256SUMS.txt`](CODE_SHA256SUMS.txt) · [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)

---

## 1. Drop-In Quickstart: Standalone `NullSpace-LoRA`

Install via `uv sync --extra peft` (or `uv sync --extra torch`, or copy [`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) directly into any project — it requires only `torch`, `safetensors`, and `numpy`):

```python
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from nullspace_lora import calibrate_projectors, freeze_lora_a, project_lora_b_grads, project_lora_b_step

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda")  # use torch_dtype= on transformers<4.56
torch.manual_seed(42)  # deterministic lora_A so cached nullspace_pz.safetensors a0_sha256 matches on resume
model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
freeze_lora_a(model)  # LoRI-D: freeze A_0 so DeltaW x = B(A_0 x) stays strictly in R^r (FP32 LoRA)
anchor_texts = ["Explain the Fundamental Theorem of Calculus in plain English."] * 64  # replace with ~64 diverse prompts to protect
projectors, _ = calibrate_projectors(model, tok, anchor_texts, k_x=64, cache_path=Path("nullspace_pz.safetensors"))
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=6e-5, weight_decay=0.0)
train_loader = []  # iterable of {"input_ids": ..., "labels": ...} dicts on cuda
model.train()
for batch in train_loader:
    opt.zero_grad(set_to_none=True)
    model(**batch).loss.backward()
    project_lora_b_grads(model, projectors)        # 1) project grads before clipping
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    project_lora_b_step(model, projectors)         # 2) post-AdamW exact null-space pullback
```

- **Run offline CPU PyTorch smoke demo (`< 2s`):** `uv run --extra torch python examples/pytorch_quickstart.py --smoke`
- **Run Apple Silicon MLX / pure-NumPy demo (`< 2s`, zero PyTorch):** `uv run python examples/mlx_quickstart.py --smoke` (on Apple Silicon, add `--extra mlx` to exercise native Metal MLX; see [`examples/mlx_quickstart.py`](examples/mlx_quickstart.py)). **Layout warning:** upstream `mlx_lm.tuner.lora.LoRALinear` stores `lora_b` as `[r, out]` (`(x @ lora_a) @ lora_b`), so MLX **must left-multiply** (`P_z @ g`, `B_0 + P_z @ (B - B_0)`), whereas PEFT stores `[out, r]` and right-multiplies (`g @ P_z`).
- **Integration gotchas:** Never call `model.disable_adapter()` during calibration (forward hooks read `lora_A` outputs); pass `Path(...)` (not `str`) for `cache_path` (`nullspace_pz.safetensors` is SHA-256-bound to frozen `lora_A`); keep `lora_A`/`lora_B` in FP32 with `weight_decay=0.0`; pass `baseline_b=snapshot_lora_b(model)` when continuing from non-zero `B_0`.

---

## 2. Causal `NullSpace-LoRA` Results (Online RLVR & Cross-Distribution Drift)

### 2.1 Continual Online RLVR Trajectory (`NullSpace-LoRA (full)` vs `Unconstrained (no_arm_f)`, Identical Seed `42` & Frozen `A_0`)

Measured on `pure_nl_anchors_v1[64:128]` (strictly disjoint from `[0:64]` calibration), frozen engine `95e5d26`, `DeepSeek-Prover-V1.5-SFT` dense BF16 on MacBook Pro M5 Max (**`+0.74%` (`< 0.8%`)** milestone RLVR overhead: `7.14h` vs `7.09h` across `M0..M4` in `ledger.jsonl`; `8.01h` vs `7.91h` end-to-end incl. unmodified `gen-0` eval, single paired run):

| Milestone | `NullSpace-LoRA (full)` Anchor KL (nats) | `Unconstrained (no_arm_f)` Anchor KL (nats) | Causal KL Reduction | Paired Anchor Wins | 1-Sided Sign `p` | Paired `t` | `full` / `no_arm_f` Anchor NLL Δ | `full` / `no_arm_f` KL Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` | `0.003406` | `0.005864` | `-41.9%` (`1.72×`) | **`64 / 64`** | `5.42e-20` | `10.02` | `+0.0013` / `+0.0137` (`10.7×`) | `0/5` vs `0/5` |
| `M1` | `0.004119` | `0.017705` | `-76.7%` (`4.30×`) | **`64 / 64`** | `5.42e-20` | `7.26` | `+0.0069` / `+0.0472` (`6.8×`) | `0/5` vs `1/5` |
| `M2` | `0.005765` | `0.031733` | `-81.8%` (`5.50×`) | **`64 / 64`** | `5.42e-20` | `7.06` | `+0.0199` / `+0.0643` (`3.2×`) | `0/5` vs `0/5` |
| `M3` | `0.006299` | `0.048124` | **`-86.9%` (`7.64×`)** | **`64 / 64`** | `5.42e-20` | `7.99` | `+0.0208` / `+0.0894` (`4.3×`) | `1/5` vs **`4/5`** (`max_kl=4.02`) |
| **`M4`** | **`0.008052`** | **`0.048539`** | **`-83.4%` (`6.03×`)** | **`64 / 64`** | **`5.42e-20`** | **`7.58`** | **`+0.0262` / `+0.0840` (`3.20×`)** | `0/5` vs **`4/5`** (`max_kl=3.27`) |

### 2.2 Zero-Training Cross-Distribution Drift Probe at `M4` ([`results/cross_dist_probe_v134.json`](results/cross_dist_probe_v134.json))

Evaluated read-only on the frozen `M4` adapters from the single paired MLX seed-42 run (`NullSpace-LoRA (full)` vs `Unconstrained (no_arm_f)`) via [`scripts/run_cross_dist_probe.py`](scripts/run_cross_dist_probe.py) across disjoint math anchors, near-domain competition math (`HF-MATH500`), and strictly non-math English/technical documentation (`64` Python stdlib module docstrings):

| Held-Out Probe Set (`n = 64` each) | `NullSpace-LoRA (full)` Anchor KL (nats) | `Unconstrained (no_arm_f)` Anchor KL (nats) | Reduction (`Ratio`) | `full` / `no_arm_f` Anchor NLL Δ | Paired Wins (`1-Sided p`)\* | Paired `t` (Min / Med Ratio) |
|---|---:|---:|---:|---:|---:|---|
| Disjoint Numina Anchors (`[64:128]`) | `0.008052` | `0.048539` | `-83.4%` (**`6.03×`**) | `+0.0262` / `+0.0840` (`3.20×`) | **`64 / 64`** (`5.42e-20`) | `7.58` (`1.92×` / `3.80×`) |
| Independent `HF-MATH500` (`[:64]`, near-domain) | `0.007191` | `0.031817` | `-77.4%` (**`4.42×`**) | `+0.0264` / `+0.0679` (`2.57×`) | **`64 / 64`** (`5.42e-20`) | `8.93` (`2.53×` / `4.03×`) |
| Non-Math English / Tech Prose (64 Python stdlib docs) | `0.010157` | `0.077411` | **`-86.9%` (`7.62×`)** | `+0.0414` / `+0.1419` (`3.43×`) | **`64 / 64`** (`5.42e-20`) | `7.76` (`1.98×` / `5.51×`) |

*\*All three rows evaluate the same paired MLX seed-42 `M4` adapter pair (`n = 1` seed); `5.42e-20 = 2^-64` is the exact per-64-prompt within-run sign-test floor. Consistent with a prior NVIDIA L4 SFT ablation on `Qwen/Qwen2.5-7B-Instruct` (`r = 32`, 24 steps), where post-AdamW `NullSpace-LoRA` cut anchor KL vs unconstrained AdamW by `-91.9%` (joint `A+B` projection, `82.2%` target NLL drop retained) and `-95.8%` (frozen-`A_0` `LoRI-D`, `0.0%` subspace leakage, `63.7%` target drop retained).*

---

## 3. Complete Audited 4-Run Scorecard (`git_sha = 95e5d26`, ALL `4/4` `audit ok`)

All 4 runs used frozen engine `95e5d26`, `DeepSeek-Prover-V1.5-SFT` (`rev e9a6e6fb`), Lean `4.36.0`, and `seed_proof_bytes == 0`. Complete telemetry, `1,792` hash-chained Lean `4.36.0` proofs, and signed audit snapshots live under [`results/`](results/README.md):

| Run (`results/<slug>/`) | Hardware / End-to-End (`M0..M4`) | `gen-0` (MiniF2F + OOD = Comb) | Certified (`audit_report.snapshot.json`) | Uncertified `M4` (`ledger.jsonl`: MiniF2F + OOD = Comb) | `M4` vs `gen-0` (`McNemar e`, `1-Sided p`) | ProofNet# (`/332`) | OOD `pass@8` (`n=101`) | `HF-MATH500` (`/500`) | Anchor KL (`M4`, nats) | KL Skips |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **`mlx_full_seed42`** (`NullSpace-LoRA`) | M5 Max / `8.01h` (`7.14h`) | `217 + 33 = 250` | **`Gen-1` (`M0`: `+14/-4`, `e=11.64`, `p=0.0154`)** | `219 + 41 = 260` | **`+10`** (`+15/-5`, `e=9.41`, `p=0.0207`) | `24 -> 31 (+7)` | `11.9% -> 12.9%` | `281 -> 283 (+2)` | **`0.008052`** | **`1 / 25`** |
| **`mlx_no_arm_f_seed42`** (`Unconstrained`) | M5 Max / `7.91h` (`7.09h`) | `217 + 33 = 250` | `Gen-0` (`0/5`) | `218 + 40 = 258` | `+8` (`+20/-12`, `e=1.81`, `p=0.1077`) | `24 -> 30 (+6)` | `11.9% -> 10.9%` | `281 -> 293 (+12)`\* | **`0.048539` (`6.03×`)** | **`9 / 25`** |
| **`cuda_full_seed137`** (`NullSpace-LoRA`) | RTX 5090 / `2.45h` (`2.33h`) | `218 + 38 = 256` | `Gen-0` (`0/5`) | `219 + 39 = 258` | `+2` (`+15/-13`, `e=0.43`, `p=0.4253`) | `26 -> 28 (+2)` | `10.9% -> 12.9%` | `277 -> 279 (+2)` | **`0.007957`** | `3 / 25` |
| **`cuda_dft_sft_seed42`** (`DFT-SFT + NullSpace`) | RTX 5090 / `1.93h` (`1.81h`) | `218 + 38 = 256` | `Gen-0` (`0/5`) | `218 + 38 = 256` | `0` (`+18/-18`, `e=0.22`, `p=0.5660`) | `26 -> 29 (+3)` | `9.9% -> 13.9%` | `277 -> 288 (+11)`\* | **`0.006442`** | `0 / 25` |

*\*`HF-MATH500` paired McNemar vs `gen-0`: `no_arm_f` `+12` is `+28/-16` (`p_2s = 0.0961`, Bonferroni `p_adj = 0.48`, non-significant greedy churn; mean `43.0` flips vs `35.4`/`35.6` with `NullSpace-LoRA`); `dft_sft` `+11` is `+28/-17` (`p_2s = 0.1352`). `FIMO-Easy` = `0/123` across all 4 runs. `OOD loop_count` fell `62%–72%` in all 4 runs (`21->7`, `21->8`, `18->5`, `18->5`).*

> **Reading `audit_report.snapshot.json` vs `ledger.jsonl`:** `audit_report.snapshot.json` reports cumulative McNemar statistics between `gen-0` and the **last certified promotion** (`M0` `Gen-1` on `mlx_full_seed42`: `+14/-4`, `e=11.64`; `0/0` on runs that stayed `Gen-0`), while `ledger.jsonl` records every blind milestone `M0..M4` continuously (so `mlx_full_seed42` `M4` vs `gen-0` is `+15/-5`, `e=9.41`, unpromoted because `M4` vs `Gen-1` incumbent was `+9/-9`, `e=0.37`).

<details>
<summary><strong>3 Verbatim Cross-Backend Gen-1 Holdout Wins (Unsolved by BOTH MLX &amp; CUDA <code>gen-0</code> Greedy)</strong></summary>

*Transparency footnote: `7 / 14` of `mlx_full_seed42`'s certified `M0` (`Gen-1`) wins in [`results/mlx_full_seed42/new_holdout_wins.jsonl`](results/mlx_full_seed42/new_holdout_wins.jsonl) (`3/4` MiniF2F + `1/5` ProofNet# + `3/5` FATE-M) overlapped CUDA `gen-0` greedy (`256` vs `250` BF16 kernel offset). Of the remaining `7`, `2` (`Dummit-Foote|exercise_7_1_11`, `fatem_67`) were already solved in `gen-0 pass@8` on both backends and `5` fell outside the `pass@8` subset. Below are 3 of those 5 wins reproduced **character-for-character verbatim** from `new_holdout_wins.jsonl` (all compile as-is in Lean `4.36.0` with standard axioms only):*

```lean4
-- showcase_id: Ireland-Rosen|exercise_3_5 (ProofNet#, axioms: Classical.choice, Quot.sound, propext)
import Mathlib

open Real
open scoped BigOperators

theorem exercise_3_5 : ¬ ∃ x y : ℤ, 7*x^3 + 2 = y^3 := by
  intro h
  rcases h with ⟨x, y, hxy⟩
  have h₁ : y^3 ≡ 2 [ZMOD 7] := by
    rw [← hxy]
    simp [Int.ModEq]
  have h₂ : y^3 % 7 = 2 % 7 := by
    exact Int.ModEq.rfl.symm.trans h₁
  have h₃ : y % 7 = 0 ∨ y % 7 = 1 ∨ y % 7 = 2 ∨ y % 7 = 3 ∨ y % 7 = 4 ∨ y % 7 = 5 ∨ y % 7 = 6 := by
    omega
  rcases h₃ with (h₃ | h₃ | h₃ | h₃ | h₃ | h₃ | h₃) <;>
  simp [h₃, pow_three, Int.mul_emod, Int.add_emod] at h₂ <;>
  omega
```

```lean4
-- showcase_id: Dummit-Foote|exercise_3_1_22a (ProofNet#, axioms: propext)
import Mathlib

open Fintype Subgroup Set Polynomial Ideal
open scoped BigOperators

theorem exercise_3_1_22a (G : Type*) [Group G] (H K : Subgroup G)
  [Normal H] [Normal K] :
  Normal (H ⊓ K) := by
  constructor
  intro n hn g
  rw [Subgroup.mem_inf] at hn ⊢
  exact ⟨Normal.conj_mem _ hn.1 _, Normal.conj_mem _ hn.2 _⟩
```

```lean4
-- showcase_id: fatem_14 (FATE-M, axioms: Classical.choice, Quot.sound, propext)
import Mathlib

/--
In an integral domain $R$, if $a\in R$ and natural number $n\in\mathbb N$ satisfy $a^n=0$,
then $a=0$.
-/
theorem zero_of_pow_eq_zero {R : Type*} [Ring R] [IsDomain R] (a : R) (n : ℕ)
    (eq : a ^ n = 0) : a = 0 := by
  by_contra h
  have h' : a ≠ 0 := h
  have h'' : a ^ n ≠ 0 := pow_ne_zero n h'
  exact h'' eq
```

</details>

---

## 4. What We Claim / What We Do NOT Claim & Cross-Backend Numerics

| Claim | Status | Exact Evidence & Scope Boundary |
|---|---|---|
| `NullSpace-LoRA` limits continuous held-out KL drift (math + non-math prose) on one paired MLX seed-42 run | **Claimed** | `6.03×` (disjoint Numina `[64:128]`, in-domain math), `4.42×` (`HF-MATH500[:64]`, near-domain math), `7.62×` (non-math Python stdlib docs, out-of-domain prose); `64/64` paired wins on each probe (`p = 2^-64 = 5.42e-20` within-run sign floor). Note `no_arm_f` accepted only `16/25` micro-updates vs `24/25` for `full`, making the `6.03×` drift gap conservative while confounding accuracy comparisons. Consistent with a prior `Qwen2.5-7B` L4 SFT ablation (`-91.9% / -95.8%`). |
| `NullSpace-LoRA` stabilizes online RLVR KL drift | **Claimed** | Cuts KL circuit-breaker skips `9×` (`1/25` vs `9/25`, including `1/10` vs `8/10` in `M3–M4`; one paired seed, micro-iterations are sequentially dependent) at `+0.74%` (`< 0.8%`) milestone overhead (`7.14h` vs `7.09h`; `8.01h` vs `7.91h` end-to-end). |
| Multi-seed or cross-backend `NullSpace-LoRA` drift replication | **NOT claimed** | Only `n = 1` paired `full` vs `no_arm_f` seed-42 ablation was run (on MLX); CUDA runs (`cuda_full_seed137`, `cuda_dft_sft_seed42`) have no paired CUDA `no_arm_f` arm. |
| Causal `dft_sft` vs `full` comparison | **NOT claimed** | `cuda_dft_sft_seed42` differs in backend from `mlx_full_seed42` (both used seed `42`; no paired CUDA `full` seed-42 arm exists, as `cuda_full_seed137` used seed `137`) and skipped SFT on `M0` when `ProofBank` was empty. |
| Multi-generation recursive self-improvement (`Gen-2+`) | **NOT claimed** | Only `1/20` pre-registered milestone checks certified (`mlx_full_seed42` `M0` -> `Gen-1`, `e=11.64`, `p=0.0154`); `3/4` runs remained `Gen-0`. Direct non-CoT MiniF2F greedy stayed flat (`217–219/488`, vs `57%` `gen-0 pass@8`), while unseen ProofNet# rose across all 4 runs (`+2` to `+7`). |
| Discrete `HF-MATH500` catastrophic-forgetting gap between arms | **NOT claimed** | Neither arm degraded on `HF-MATH500` (`283` vs `293`, paired `p_2s = 0.0961`, `p_adj = 0.48`); additionally, `no_arm_f` accepted only `16/25` updates (`8/10` skipped in `M3–M4`). |
| MLX (`250`) vs CUDA (`256`) `gen-0` bitwise equivalence | **NOT claimed** | Dense BF16 greedy decoding differs across Apple Metal vs CUDA FlashAttention/vLLM kernels (`250` vs `256`, `p = 0.1460`), explaining why `7/14` MLX `Gen-1` wins overlapped CUDA `gen-0`. All causal comparisons are paired on the **same backend and seed**. |

*Note on retiring holdout-triggered consolidation:* Earlier internal prototypes triggered consolidation/rollback off holdout feedback, which breaks Ville's optional-stopping validity under `H_0`; `NullSpace-LoRA` enforces **0% holdout peeking** across all blind milestones `M0..M4`.

---

## 5. Supporting Diagnostics

### 5.1 Apples-to-Apples `[:128]` 4-Model Cold-Start Shootout ([`results/shootout_4model_v134.json`](results/shootout_4model_v134.json))

Because `minif2f[:128]` contains fewer `mathd_*` items (`17.2%`) than full `488` (`53.3%`), all models below are evaluated on the **exact same `[:128]` slice** (never mixing full-488 scores into a `[:128]` column):

| Model (Dense BF16, Non-CoT Direct Tactic Prompt) | Backend | MiniF2F `[:128]` | ProofNet# `[:128]` | `HF-MATH500` `[:128]` | `sorry` Rate (`MF` / `PN#`) |
|---|---|---:|---:|---:|---:|
| **`DeepSeek-Prover-V1.5-SFT`** *(chosen base)* | MLX / CUDA | **`24.22%` / `23.44%`** (`31` / `30`) | **`11.72%` / `13.28%`** (`15` / `17`) | `57.81%` / `60.16%` (`74` / `77`) | `<= 0.21%–0.82%` / `<= 1.06%–1.91%`\* |
| `DeepSeek-Prover-V1` | CUDA | `7.03%` (`9/128`) | `1.56%` (`2/128`) | `32.81%` (`42/128`) | `39.8%` / `86.7%` |
| `DeepSeek-Prover-V1.5-Base` | MLX | `0.00%` (`0/128`) | `0.00%` (`0/128`) | `14.84%` (`19/128`) | `100%` / `100%` |
| `Qwen/Qwen3-4B` | MLX | `0.00%` (`0/128`) | `0.00%` (`0/128`) | **`74.22%`** (`95/128`) | `91.4%` / `96.9%` |

*\*Upper bound `1 - syntax_clean_rate` from full `gen-0` evaluation (`0.9980/0.9918` MiniF2F, `0.9809/0.9894` Pooled OOD).*

### 5.2 Why Native Dense BF16 Only (Prior 4-Bit NF4 OOD-Tax Diagnostic)

In a prior pre-release Google Colab diagnostic on a `DeepSeek-Prover-V2-7B` `gen-002` LoRA checkpoint (not bundled in `results/` and not reproducible from this repository), **MiniF2F was blind to quantization loss (`51.23% == 51.23%`, with `30` vs `30` silent flips, Jaccard `0.7857`)**, whereas a 721-item unseen Tier-2 OOD slice (`371` ProofNet# + `150` FATE-M + `200` PutnamBench) dropped **`58/721 -> 44/721`** (`17` BF16-only wins vs `3` NF4-only wins, paired McNemar `p = 0.0026`), sign-flipping `gen-000 -> gen-002` from `+4` (`54->58` BF16) to `-7` (`51->44` NF4). `NullSpace-LoRA` therefore enforces **native dense BF16 + unmerged FP32 LoRA** everywhere and intentionally fails closed on non-BF16 GPUs such as Google Colab T4 (`14.56 GB`, SM75).

---

## 6. Architecture (`10` Modules, `3,991 / 4,000` LOC, `18` Knobs)

`nullspace_lora/arm_f.py` (`0d48ca8d…`) and `nullspace_lora/SHA256SUMS.txt` (`3618d5ab…`) are **0 bytes changed** from frozen `95e5d26`, and all remaining 10 computational/config files pass an exact 5-pair injective byte-bijection proof against [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt) (verified by [`CODE_SHA256SUMS.txt`](CODE_SHA256SUMS.txt) and [`scripts/verify_results.py`](scripts/verify_results.py)):

| Module | LOC | Role |
|---|---:|---|
| `nullspace_lora/__init__.py` | 44 | PEP 562 lazy public API exports (zero eager `torch` import) |
| `nullspace_lora/__main__.py` | 6 | `python -m nullspace_lora` entrypoint |
| `nullspace_lora/arm_f.py` | 179 | Standalone `V_x`-free `LoRI-D` `col_norm_v1` null-space projector (`P_z`), grad & post-AdamW step projection (**0 bytes changed from `95e5d26`**) |
| `nullspace_lora/config.py` | 247 | `18` typed YAML knobs (`ArenaCoreConfig`), cross-host algorithmic `config_sha256()`, `GenState`, prompt formatting |
| `nullspace_lora/verifier.py` | 786 | Fail-closed Lean `4.36.0` REPL pool (dedup, 2 GiB RSS recycle, `maxHeartbeats 200000`), char lexer, `#print axioms`, `HoldoutIndex`, provenance chain |
| `nullspace_lora/miner.py` | 762 | Statement-only corpus builder (`seed_proof_bytes == 0`), BOS-exact `vLLM`/MLX rollouts, Stage-A minimizer, `ProofBank` |
| `nullspace_lora/train.py` | 480 | Isolated CUDA BF16 / MLX-dispatched subprocess workers for `gen-0` basis + `P_z`, online 1-epoch `Dr.GRPO` (DAPO `[0.8, 1.28]`, `k2` KL `beta=0.01`), `dft_sft` |
| `nullspace_lora/backend_mlx.py` | 430 | Apple Silicon dense-BF16 MLX backend (unmerged FP32 `LoRALinear`, adaptive `15 GiB` 1× KV cap `bs <= 20`, `0.85` wired clamp) |
| `nullspace_lora/eval_gate.py` | 563 | Deterministic read-only evaluation (MiniF2F `488`, Pooled OOD `472`, FIMO-Easy `123`, `HF-MATH500` `500`), Ville McNemar `Uniform[0.55, 0.80]` e-value, RFC-8259 ledger |
| `nullspace_lora/loop.py` | 494 | Frozen-SHA atomic milestone orchestrator (`M0..M4`), `new_holdout_wins.jsonl`, fail-closed `audit_run_dir` & `nullspace-lora` CLI |

---

## 7. Clone-and-Run Quickstart & Hardware Sizing

| Hardware | Precision / Backend | 5-Milestone Wall Time | Total Disk (`Lean + HF Weights`) |
|---|---|---:|---:|
| NVIDIA RTX 5090 (32 GB) | Dense BF16 + `vLLM` unmerged FP32 LoRA | `1.93–2.45h` **(measured)** | `~25–28 GiB` (`~11 GiB` Lean + `~14 GiB` HF) |
| NVIDIA A100 (40–80 GB) | Dense BF16 + `vLLM` unmerged FP32 LoRA | `~2.5–3.5h` **(est.)** | `~25–28 GiB` |
| NVIDIA L4 (24 GB, Google Colab) | Dense BF16 + `vLLM` (`--lean-workers 3..4`) | `~5–7h` **(est.)** | `~25–28 GiB` |
| Apple MacBook Pro M5 Max (128 GB)\* | Dense BF16 MLX (`bs <= 20`, `17–29 GiB` live peak) | `7.91–8.01h` **(measured)** | `~25–28 GiB` |

*\*On 64 GB Apple Silicon Macs, pass `--lean-workers 2` to keep Lean REPL host RAM headroom comfortable.*

```bash
# 1. Verify frozen code SHAs, 95e5d26 byte bijection, audited results (1,792 proofs), and CPU unit tests
sha256sum -c CODE_SHA256SUMS.txt          # macOS: shasum -a 256 -c CODE_SHA256SUMS.txt
uv sync --extra dev
uv run --no-sync python scripts/verify_results.py --results-dir results
uv run --no-sync pytest -v tests/ -m "not live_lean"

# 2. Install full backend deps BEFORE bootstrapping Lean 4.36.0 + statement-only data bundle
uv sync --extra cuda --extra dev          # Apple Silicon macOS: uv sync --extra mlx --extra dev
bash scripts/reproduce.sh setup           # runs setup_lean.sh, fetches & verifies data tarball, runs pytest

# 3. Reproduce full 5-milestone run + cryptographic audit
bash scripts/reproduce.sh full            # auto-selects config_mac_m5max.yaml on Darwin arm64 (prefix `caffeinate -d -i -m -s` on macOS)

# 4. Hardened standalone rootless macOS unattended run (Apple Silicon 128 GB; abort cleanly with Ctrl-C inside tmux, NOT tmux kill-session)
mkdir -p .nullspace_lora_runs
tmux new-session -d -s nullspace-lora \
  "bash -c 'set -euo pipefail; export PATH=\"/opt/homebrew/bin:/opt/homebrew/sbin:\$HOME/.elan/bin:\$HOME/.local/bin:\$PATH\"; ulimit -n 16384 2>/dev/null || ulimit -n 8192 2>/dev/null || ulimit -n 4096 2>/dev/null || true; caffeinate -d -i -m -s env NULLSPACE_LORA_MLX_WIRED_LIMIT_GB=72 PYTHONUNBUFFERED=1 .venv/bin/python -m nullspace_lora run --config nullspace_lora/config_mac_m5max.yaml --work-dir .nullspace_lora_runs/mac_m5max_full_seed42 2>&1 | tee -i -a .nullspace_lora_runs/mac_m5max_full_seed42.log'"

# 5. Google Colab A100 / L4 turnkey run (refuses T4 fail-closed)
NULLSPACE_LORA_BACKUP_DIR=/content/drive/MyDrive/nullspace_lora_backups \
  bash scripts/colab_quickstart.sh --ablation full --seed 42
```

---

## 8. Citation

```bibtex
@software{nullspace_lora_2026,
  title   = {NullSpace-LoRA: Drop-In LoRA Null-Space KL-Drift Limiting and Verifiable Lean 4.36 Continual Online RLVR},
  author  = {NullSpace-LoRA Contributors},
  year    = {2026},
  version = {1.0.0},
  note    = {Frozen engine commit 95e5d26},
  url     = {https://github.com/hensmth/nullspace-lora}
}
```
