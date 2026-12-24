# NullSpace-LoRA (`v2.0.0`)

**186-LOC drop-in LoRA null-space KL-drift limiter (PyTorch/PEFT & Apple MLX) — `< 1 MiB` cache, `<= 1.08%` step overhead, `0` extra forward passes — validated across cross-architecture SFT, 4-task continual learning, 30-run online Math GRPO (`beta_KL=0`), Lean 4.36 RLVR, and ablations `3A–3E` ([Read on GitHub (PAPER.md)](PAPER.md) · [8.00-page preprint PDF](https://github.com/hensmth/nullspace-lora/releases/download/v2.0.0/main_preprint.pdf) · [LaTeX](paper/body.tex) · [Hugging Face](https://huggingface.co/collections/hensmth/nullspace-lora-v200-6b2d71e934182e51fadb858a)).**

[`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) (`186` LOC, `784.0 KiB` Qwen / `896.0 KiB` Llama raw cache) projects frozen-`A` (`LoRI-D`) LoRA updates into the null space of `64` plain-text anchors, cutting held-out KL drift **`3.1×–7.6×`** across Apple MLX & NVIDIA CUDA RLVR (`64/64` wins on all `6` probes; **`4×–9×`** fewer KL skips at `+0.74%` MLX overhead) and **`4.87×` / `3.68×` / `4.83×`** on 3-seed `Qwen2.5-7B` SQL SFT (`2.97×–3.15×` LR-Pareto dominance). Against external baselines and across a 512-step 4-task continual chain, it cuts drift **`4.26×–8.27×`** vs Replay, **`1.41×–2.42×`** vs KL Penalty, **`5.10×`** on 4-task `AUC_KL`, and **`3.17×`** vs `O-LoRA` while retaining `99.3%` diagonal plasticity.

| Evidence Pillar | Start Here |
|---|---|
| **Drop-in PyTorch/PEFT & MLX limiter (`186` LOC, `0` harness deps)** | **[Section 1 (Quickstart)](#1-drop-in-quickstart-standalone-nullspace-lora)** |
| **Dual-backend online RLVR (`MLX s42` + `CUDA s137`, `384/384` wins)** | **[Section 2.1 (Online RLVR & Probes)](#21-continual-online-rlvr-and-cross-distribution-probes-mlx-s42--cuda-s137)** |
| **3-seed `Qwen2.5-7B` SFT + LR-Pareto & External Baselines (`Exp 2` / `Exp A`)** | **[Sections 2.2–2.3](#22-3-seed-sft--lr-pareto-benchmark-qwenqwen25-7b-instruct)** ([`sft_multiseed.py`](benchmarks/sft_multiseed.py), [`baselines_sft.py`](benchmarks/baselines_sft.py)) |
| **512-step continual 4-task chain + 3-seed `MBPP+(100)` vs `O-LoRA` (`Exp B`)** | **[Section 2.4 (4-Task Chain)](#24-512-step-continual-4-task-chain-exp-b)** ([`continual_4task.py`](benchmarks/continual_4task.py)) |
| **`v2.0.0` Cross-Arch Suite (`Qwen2.5-7B` & `Llama-3.1-8B` SFT/CL/GRPO/3A–3E)** | **[Section 2.5 (`v2.0.0` Paper Suite)](#25-v200-cross-architecture-suite-qwen25-7b--llama-31-8b)** ([PAPER.md](PAPER.md) · [PDF](https://github.com/hensmth/nullspace-lora/releases/download/v2.0.0/main_preprint.pdf) · [LaTeX](paper/body.tex)) |

![NullSpace-LoRA Dual-Backend Held-Out KL Drift and Online RLVR Stability](assets/nullspace_lora_hero.svg)

### How `NullSpace-LoRA` Works (3 Steps)

1. **Tiny `[r × r]` projectors (`784–896 KiB` raw / `802–917 KiB` file for 7B–8B):** Freezing `lora_A` (`LoRI-D`) maps every update `ΔW x = B(A_0 x)` into the `r`-dim bottleneck, shrinking each projector `P_z` from `[4096 × 4096]` to `[32 × 32]`.
2. **One-time `7–11s` calibration on `64` plain-text anchors:** Forward `64` prompts once to build each layer's correlation-whitened bottleneck projector `P_z`, cached to an `802–917 KiB` safetensors file SHA-256-bound to frozen `A_0`.
3. **Pre-clip + post-AdamW pullback:** Project both gradients (`g_B <- g_B @ P_z`) **and** post-AdamW weights (`B <- B_0 + (B - B_0) @ P_z`). Use `weight_decay=0.0` (on `B_0 != 0`, pass `baseline_b=B_0` to preserve `B_0 Q` even under `wd > 0`), preventing AdamW's `v_t^{-1/2}` from rotating updates off-subspace (`36.7%` raw step-1 leak -> `6.8e-8` cumulative through step `512`).

*Provenance & Docs:* [`PAPER.md`](PAPER.md) · [`MODEL_CARD.md`](MODEL_CARD.md) (full sweeps, `5×4` `R[i,j]` matrix, Holm tables) · [`results/README.md`](results/README.md) · [`LICENSE`](LICENSE) (MIT) · [`NOTICE`](NOTICE) · [`CODE_SHA256SUMS.txt`](CODE_SHA256SUMS.txt) (`11/12` core engine files byte-reversible to `95e5d26` via [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt); `v1.1.0` frozen manifest archived in [`CODE_SHA256SUMS.v1.1.0.txt`](CODE_SHA256SUMS.v1.1.0.txt)).

---

## 1. Drop-In Quickstart: Standalone `NullSpace-LoRA`

Install via `uv sync --extra peft` (or copy [`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) directly — needs only `torch`, `safetensors`, `numpy`):

```python
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from nullspace_lora import calibrate_projectors, freeze_lora_a, project_lora_b_grads, project_lora_b_step

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16, device_map="cuda")
torch.manual_seed(42)  # deterministic lora_A so cached nullspace_pz.safetensors a0_sha256 matches on resume
model = get_peft_model(base, LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"))
freeze_lora_a(model)  # LoRI-D: freeze A_0 so DeltaW x = B(A_0 x) stays strictly in R^r (FP32 LoRA)
anchor_texts = ["Explain the Fundamental Theorem of Calculus in plain English."] * 64  # replace with 64 diverse prompts
projectors, _ = calibrate_projectors(model, tok, anchor_texts, k_x=64, cache_path=Path("nullspace_pz.safetensors"))
trainable = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(trainable, lr=6e-5, weight_decay=0.0)
train_loader = []  # iterable of {"input_ids": ..., "labels": ...} dicts on cuda
model.train()
for batch in train_loader:
    opt.zero_grad(set_to_none=True)
    model(**batch).loss.backward()
    project_lora_b_grads(model, projectors, return_ratio=False)  # 1) zero-sync grad projection
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step()
    project_lora_b_step(model, projectors, return_ratio=False)   # 2) zero-sync post-AdamW pullback
```

- **Offline CPU demos (`< 2s`):** `uv run --extra torch python examples/pytorch_quickstart.py --smoke` · `uv run python examples/mlx_quickstart.py --smoke` (**MLX layout:** `mlx_lm` stores `lora_b` as `[r, out]`, so left-multiply `P_z @ g` / `B_0 + P_z @ (B - B_0)`; PEFT right-multiplies `g @ P_z`). Never call `disable_adapter()` during calibration; pass `Path(...)` for `cache_path`; keep FP32 LoRA; use `weight_decay=0.0` (on `B_0 != 0`, pass `baseline_b=B_0` to preserve `B_0 Q` even under `wd > 0`).

---

## 2. Causal `NullSpace-LoRA` Results

### 2.1 Continual Online RLVR and Cross-Distribution Probes ([MLX s42](results/cross_dist_probe_v134.json) & [CUDA s137](results/cross_dist_probe_cuda_seed137.json))

Frozen engine `95e5d26`, `DeepSeek-Prover-V1.5-SFT` BF16, paired same-backend/same-seed `NullSpace-LoRA (full)` vs `Unconstrained (no_arm_f)` on disjoint `pure_nl_anchors_v1[64:128]` (Apple M5 Max MLX `s42`, `+0.74%` `M0..M4` overhead; full CUDA `s137` trajectory in [`MODEL_CARD.md`](MODEL_CARD.md#43-resultscuda_full_seed137-nvidia-rtx-5090-32-gb-dense-bf16-cuda--vllm-245h-end-to-end--233h-m0m4-gen-0)):

| Milestone (MLX `s42`) | `NullSpace` KL | `Unconstrained` KL | Reduction | Paired Wins (`p`) | `full` / `no_arm_f` KL Skips |
|---|---:|---:|---:|---:|---:|
| `M0` / `M1` / `M2` | `0.0034` / `0.0041` / `0.0058` | `0.0059` / `0.0177` / `0.0317` | `1.72×` / `4.30×` / `5.50×` | `64/64` (`5.42e-20`) | `0/15` vs `1/15` |
| `M3` | `0.006299` | `0.048124` | **`-86.9%` (`7.64×`)** | `64/64` (`5.42e-20`) | `1/5` vs **`4/5`** (`max_kl=4.02`) |
| **`M4`** | **`0.008052`** | **`0.048539`** | **`-83.4%` (`6.03×`)** | **`64/64`** (`5.42e-20`) | `0/5` vs **`4/5`** (`max_kl=3.27`) |

**Frozen `M4` Cross-Distribution Probes (`64/64` wins on all `6` probes, within-run sign floor `p = 5.42e-20`; CUDA `no_arm_f` deadlocked `5/5` in `M4` = `12/25` skips vs `3/25` for `full`):**

| Backend / Seed | Disjoint Numina `[64:128]` (Med) | `HF-MATH500 [:64]` (Med) | Non-Math Stdlib Prose `64` (Med) |
|---|---|---|---|
| **Apple MLX (`s42`)** | `-83.4%` (**`6.03×`**, `3.80×`) | `-77.4%` (**`4.42×`**, `4.03×`) | **`-86.9%` (`7.62×`**, `5.51×`) |
| **NVIDIA CUDA (`s137`)** | `-76.4%` (**`4.24×`**, `2.87×`; `7.66×/‖ΔB‖²`) | `-68.1%` (**`3.14×`**, `2.39×`) | **`-82.8%` (`5.83×`**, `4.07×`) |

### 2.2 3-Seed SFT & LR-Pareto Benchmark (`Qwen/Qwen2.5-7B-Instruct`)

`128`-step Gretel SQL SFT (`seeds 42/137/2026`, `P_z` on `64` `fineweb-edu` docs; [`results/sft_multiseed_qwen25_7b.json`](results/sft_multiseed_qwen25_7b.json), `1.00 MiB`):

![NullSpace-LoRA 3-Seed Qwen2.5-7B SQL SFT LR-Pareto & AdamW Leakage](assets/nullspace_lora_sft_pareto.svg)

| Arm (`3`-seed mean, `128` steps) | FineWeb KL | GSM8K KL | Stdlib KL | SQL NLL (`EX`) | MMLU `cKL` | TQA `MC2` | Cum. Leak |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Base (B = 0)` / `unconstrained_ab` (`AB`) | `0.0000` / `0.01045` | `0.0000` / `0.1108` | `0.0000` / `0.0499` | `0.7439` (`66.0%`) / `0.1945` (`69.3%`) | `0.000` / `0.170` | `60.18%` / `53.86%` | `0` / `71.4%` |
| `unconstrained_frozen_a` (`UF`, `LoRI-D`) | `0.008944` | `0.06371` | `0.03148` | `0.19492` (`68.3%`) | `0.09508` | `57.02%` (`-3.16pp`) | `70.8%` |
| `grad_only_frozen_a` (pre-clip only) | `0.001908` | `0.01767` | `0.00661` | `0.19927` (`67.3%`) | `0.04196` | `59.88%` (`-0.30pp`) | `18.3%` |
| **`nullspace_lora` (pre-clip + pullback)** | **`0.001837`** | **`0.01738`** | **`0.00651`** | **`0.19932` (`68.7%`)** | **`0.04023`** | **`59.97%` (`-0.21pp`)** | **`6.80e-8`** |

- **Verdicts (`E2-1/E2-3/E2-5 PASS`, `E2-2/E2-4a PARTIAL`, `E2-4b NEUTRAL`):** 3-seed geom. mean KL cuts **`4.87×`** FineWeb / **`3.68×`** GSM8K / **`4.83×`** stdlib (`p_1s <= 3.0e-4`), `99.0%–99.4%` target NLL drop retained, **`3.15×`** (`@1.5x`) and **`2.97×`** (`@2.0x`, exact `0.19267` NLL tie) Seed-42 LR-Pareto dominance, and `15×` less TQA MC2 drop (`p_1s = 0.0048`). Full decomposition in [`MODEL_CARD.md`](MODEL_CARD.md).

### 2.3 3-Seed External Retention Baselines (Exp A)

Pure 5-arm Latin square (`4` comparator rows below vs `UF` reference; `seeds 42/137/2026`, locked `micro_bs=2`, blinded `s42` sweeps `β*=1.0`, `λ*=0.05`, exact `0.0` `s42` Exp 2 parity bridge; [`benchmarks/baselines_sft.py`](benchmarks/baselines_sft.py), [`results/sft_baselines_qwen25_7b.json`](results/sft_baselines_qwen25_7b.json)):

![NullSpace-LoRA vs External Retention Baselines](assets/nullspace_lora_baselines.svg)

| Arm (`3`-seed mean, `128` steps) | FineWeb KL | GSM8K KL | Stdlib KL | SQL Val NLL | SQL EX (`T0=66.0%`) | Step (med) | Peak VRAM (max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nullspace_lora`** | **`0.00184`** | **`0.01738`** | **`0.00651`** | `0.1993` | **`68.7%`** | `1.209s` (`+7.8%` vs `UF`) | `19.66G` |
| `anchor_replay_10pct` (`64` docs) | `0.01517` (`8.27×`) | `0.07384` (`4.26×`) | `0.04320` (`6.63×`) | `0.1950` | `69.0%` | `1.350s` (`1.12×` slower) | `18.41G` |
| `kl_penalty` (`β*=1.0`, chunked) | `0.00440` (`2.40×`) | `0.02438` (`1.41×`) | `0.01573` (`2.42×`) | `0.2005` | `66.3%` (`-2.33pp`) | `1.414s` (`1.17×` slower) | `19.92G` |
| `ewc_diag_lora` (`λ*=0.05`, MC-1) | `0.00098` (`0.53×`) | `0.00386` (`0.22×`) | `0.00237` (`0.36×`) | `0.2112` | `66.0%` (`-2.67pp`) | `1.162s` (`0.96×`) | `19.82G` |

- **Verdicts (`EA-3 PASS`, `EA-4 PASS`, `EA-2 PARTIAL`, `EA-1 FALSIFIED`):** Beats Replay **`4.26×–8.27×`** KL (`Holm p_1s <= 0.00041`) & `1.12×` faster — raw `fineweb-edu` CE pulled Instruct toward web prose (`169.6%` of `UF` KL, `anchor nll_delta = -0.0194`; on-policy/chat replay differs) vs `NullSpace-LoRA`'s zero-CE `Z^T Z` geometry; strictly beats KL Penalty on **all 3 KL probes (`1.41×–2.42×`, `Holm p_1s <= 0.011`) + SQL EX (`+2.33pp`) + speed (`1.17×`, below `1.35×` bar)**; EWC (`λ*=0.05`) cut KL via `6.66×` smaller `‖ΔB‖²` (`7.52` vs `50.07`) while forfeiting all SQL EX lift (`66.0% == base`). `s42` `A+B` controls & sweeps in [`MODEL_CARD.md`](MODEL_CARD.md).

### 2.4 512-Step Continual 4-Task Chain (Exp B)

4 consecutive tasks (`SQL -> Python -> JSON-PII -> StrategyQA`, `4 × 128 = 512` steps, `15`-split `0/105` firewall, `micro_bs=2`, zero `P_z` recalibration, 3-seed `MBPP+(100)` & authentic `O-LoRA` `4×r=8, λ_orth=0.5` with `orth -> 0.000`; [`benchmarks/continual_4task.py`](benchmarks/continual_4task.py), [`results/continual_4task_qwen25_7b.json`](results/continual_4task_qwen25_7b.json)):

![NullSpace-LoRA 512-Step 4-Task Continual Chain](assets/nullspace_lora_continual_4task.svg)

| Arm (`3`-seed mean at `T4`, `512` steps) | `AUC_KL` (Held-out FW `[64:128]`) | `T4` Anchor / GSM / Std KL | MMLU (`T0=74.7%`) | TQA MC1 (`40.0%`) | GSM8K rel (`82.0%`; strict `52%`) | SQL `T1→T4` | `MBPP+100` (`T0=74.0%`, `T2→T4`) | PII / SQA (`n=64`, `T3→T4`) | `AVG_DISC` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `unconstrained_ab` (`AB`) | `0.0157` | `0.0177` / `0.1137` / `0.0420` | `71.6%` (`-3.2pp`) | `30.1%` | `62.7%` (`49.7%`) | `69.0→68.7%` | `68.7%` | `84.0%` / `75.0%` | `74.1%` |
| `unconstrained_frozen_a` (`UF`) | `0.0168` | `0.0225` / `0.1179` / `0.0567` | `73.9%` (`-0.8pp`) | `30.8%` | `79.0%` (`60.3%`) | `68.7→71.7%` | `70.7%` | `83.2%` / `74.5%` | `75.0%` |
| `grad_only_frozen_a` | `0.0034` | `0.0050` / `0.0551` / `0.0216` | `73.3%` (`-1.4pp`) | `32.9%` | `76.0%` (`74.7%`) | `68.3→70.3%` | `70.0%` | `82.2%` / `78.1%` | `75.2%` |
| **`nullspace_lora`** | **`0.0033`** | **`0.0048`** / **`0.0552`** / **`0.0214`** | **`73.8%` (`-0.9pp`)** | **`32.2%`** | **`78.3%`** (`76.3%`) | `67.7→69.7%` | `69.3%` | `82.6%` / **`82.8%`** | **`76.1%`** |
| `o_lora` (`4×r=8`) | `0.0093` | `0.0153` / `0.0911` / `0.0393` | `73.5%` (`-1.3pp`) | `31.8%` | `76.3%` (`45.7%`) | `68.3→71.3%` | `68.3%` | `81.3%` / `79.2%` | `75.0%` |

- **Verdicts (`0` `FALSIFIED`: `EB-2b PASS`, `EB-4 PASS`, `EB-1/EB-2a/EB-3 PARTIAL`):** `LoRI-D` (frozen-`A`) + `P_z` jointly drive both `AB` rescues — **`70.4%`** on MMLU (`NS 73.8%` / `UF 73.9%` vs `AB 71.6%`) and **`81.0%`** on relaxed GSM8K (`T0 82.0% -> NS 78.3% [-3.7pp]` / `UF 79.0% [-3.0pp]` vs `AB 62.7% [-19.3pp]`, `+2.0pp` vs `OL 76.3%`, `+2.3pp` vs `GO 76.0%`; strict `52.0% -> 76.3%` reflected `format_compliant 55% -> 97%`, `0%` intrusion). Isolating `P_z` over `UF` specifically delivers **`5.10×`** lower `AUC_KL` (`p=8.3e-5`), **`TQA MC1 +1.33pp`** (`p_1s=0.0019`), `30.9%` MMLU `cKL` cut, `format_compliant` (`97%` vs `77%`), and `+1.1pp` `AVG_DISC_T4` (`76.1%` vs `75.0%`), plus **`99.26%`** diagonal NLL plasticity (`EB-4 PASS`) and **`1.65×–3.17×`** lower gen-0 KL / **`+0.89pp`** 3-suite relaxed mean vs `O-LoRA` (immutable JSON logs strict `+10.45pp` from `format_compliant 97%` vs `62.7%`).

> **Honest Trade-Off Summary (Where Baselines Tie/Win vs Where `NullSpace-LoRA` Wins):**
> - **EWC-LoRA (`EA-1 FALSIFIED`):** At `λ*=0.05`, EWC achieved `1.87×–4.49×` lower raw KL via Fisher-weighted L2 shrinkage toward `B=0` (`6.66×` smaller `‖ΔB‖²`: `7.52` vs `50.07` — per `‖ΔB‖²`, EWC drifts `3.56×` / `1.48×` / `2.43×` MORE on FineWeb / GSM8K / Stdlib) while forfeiting all SQL EX lift (`66.0% == base`, `-2.67pp` & `+0.0119` worse NLL vs `NullSpace`), requiring backward Fisher calibration and a `44.5M`-param `F_B` buffer (`178 MB` SI / `170 MiB`) vs `< 1 MB` `P_z`.
> - **KL Penalty (`EA-2 PARTIAL`):** `NullSpace-LoRA` strictly dominated `kl_penalty` on all 3 KL probes (`1.41×–2.42×`), SQL EX (`+2.33pp`), and speed (`1.17×`), missing only the `1.35×` speed bar because chunked exact-KL was fast while `NullSpace-LoRA`'s `+7.79%` (`+87.3 ms`) on `1.122s` SFT steps includes `4×/layer = 784` diagnostic `.item()` CUDA syncs/step in `v1.1.0 arm_f.py (0d48ca8d)` (`0` extra forwards, `+0.000 GiB` VRAM vs `UF`; fixed via `return_ratio=False` in `v2.0.0`).
> - **Grad-Only (`EB-1 PARTIAL`):** Under per-task AdamW resets across 4 tasks, `grad_only` captured most of the KL cut (`0.0050` vs `0.0048`) despite `18.0%` weight leakage; post-AdamW pullback guarantees exact `6.86e-8` algebraic orthogonality through step `512` and mattered most in unreset online RLVR.
> - **O-LoRA (`EB-3 PARTIAL`):** `O-LoRA` matched inter-task `BWT` (`p_2s >= 0.58`) and slightly edged `TQA choice_kl` (`1.181` vs `1.212`), while `NullSpace-LoRA` beat `O-LoRA` `1.65×–3.17×` on all 3 gen-0 KL probes (`p <= 0.002`), `+0.89pp` on 3-suite relaxed accuracy (`MMLU +0.35pp`, `TQA +0.33pp`, `GSM8K-rel +2.00pp`; strict `+10.45pp` was `format_compliant 97%` vs `62.7%`), and `+1.1pp` `AVG_DISC` without growing adapter count.
> - **Bottom Line:** Use `NullSpace-LoRA` when you want `< 1 MiB` single-shot calibration (`7–11s`, `38.7×–72.7×` faster than `LoRA-Null`), `<= 1.08%` step overhead, strong OOD/gen-0 protection, online RLVR stability, `99%+` continual plasticity, and post-hoc `B_0 != 0` anchor switching.

### 2.5 `v2.0.0` Cross-Architecture Suite (`Qwen2.5-7B` & `Llama-3.1-8B`)

Full conference-paper campaign across `9` canonical JSONs (`results/v2_*.json`, Built with Llama; expanded evals vs `v1.1.0`: `MMLU 570`, `TQA 817 unnorm. MC1`, `GSM8K 200 relaxed EM`, `PII/SQA 200`): **Step 1A SFT (`S=3`)**, **Step 1B 4-Task Continual (`S=2`)**, **Step 2 Online Math GRPO (`S=3`, 30 runs, `beta_KL=0`)**, and **Step 3 Ablations (`3A–3E`)**:

| Suite (`v2.0.0` Headline) | `Qwen2.5-7B-Instruct` | `Llama-3.1-8B-Instruct` | Key Structural / Systems Finding |
|---|---|---|---|
| **Systems Frontier** ([Fig 2](assets/fig2_systems_frontier.svg)) | `7.06s` calib (`72.7×` vs `LoRA-Null`), `802.44 KiB`, `+0.85%` OH | `11.43s` calib (`38.7×` vs `LoRA-Null`), `917.08 KiB`, `+1.08%` OH | `116.1×–129.5×` smaller cache than `LoRA-Null`; `1429×–1572×` smaller than `OPLoRA` |
| **Step 1A SFT (`S=3`)** | `KL-256` `0.0150` (`4.41×` vs `LoRI-D`), `#1` SQL EX `70.0%` | `KL-256` `0.0134` (`4.46×` vs `LoRI-D`), `#1` IFEval prompt-strict `75.2%` | `#1` `Stdlib KL / ‖ΔW‖²` on both (`6.17e-5` Q / `8.48e-5` L; `3.13×` vs Llama `LN`) |
| **Step 1B Continual (`S=2`)** ([Fig 3](assets/fig3_sft_continual.svg)) | **`#1` AvgTask `75.68%`** (`+1.59pp` vs `LN`), `3.13×` `AUC_KL` | **`#1` AvgTask `72.78%`** (`+3.89pp` vs `LN`, `+8.62pp` vs `OPLoRA`) | `AvgTask` = T4 4-task mean; `AvgGen` = 4 general suites; avoids `OPLoRA` Llama collapse (`64.16%`) |
| **Step 2 Math GRPO (`S=3`)** ([Fig 4](assets/fig4_online_rlvr_grpo.svg)) | **`#1` MATH-500 `72.73%`** (greedy pass@1), `5.61×` `kl_doc_mean` vs `LoRI-D` (`p=0.0063`) | **`#1` MATH-500 `50.00%`** (greedy pass@1), `3.79×` `kl_doc_mean` vs `LoRI-D`, `#1` Stdlib | **`#1` `KL_nm / ‖ΔW‖²` on both** (`1.78×` Q / `1.35×` L vs `LN`) at `beta_KL=0` |
| **Theory & Ablations `3A–3C`** ([Fig 1](assets/fig1_mechanism_arcsin.svg), [Fig 5](assets/fig5_ablations_3a_3c.svg)) | Arcsin `0.13%` (`s42`); `1.92×` stabler `P_z` (`C_64a/C_64b`), `3.82×` vs `r=20` | Arcsin `0.29%` (`s42`; 6-seed `<=0.32%`) | Exact Grothendieck arcsin law (`36.91%` Haar) + column-wise FW/Wiki dissociation |
| **Structural Separation `3D–3E`** ([Fig 6](assets/fig6_ablations_3d_3e.svg)) | Pure-WD: `100% B_0 Q` (`59.9% ‖B_0‖_F`) wipe vs `2.0e-8`; **`3E` (`n=64 typed_micro_f1`):** `T1 84.32%` -> NS `83.51%` (`-0.81pp`) vs `LN` reinit `55.44%` (`-28.88pp`) | — *(Qwen2.5-7B `s42` mechanistic suite)* | Empirically proves Prop. 4 `(H1,H2,H3)` trilemma on `B_0 != 0` post-hoc anchor switch |

**Hugging Face Artifacts ([Collection](https://huggingface.co/collections/hensmth/nullspace-lora-v200-6b2d71e934182e51fadb858a)):** [`Qwen2.5-7B-Instruct-NullSpace-LoRA-GRPO`](https://huggingface.co/hensmth/Qwen2.5-7B-Instruct-NullSpace-LoRA-GRPO) · [`Llama-3.1-8B-Instruct-NullSpace-LoRA-GRPO`](https://huggingface.co/hensmth/Llama-3.1-8B-Instruct-NullSpace-LoRA-GRPO) *(Built with Llama)* · [`nullspace-lora-v2-results` (Dataset)](https://huggingface.co/datasets/hensmth/nullspace-lora-v2-results)

---

## 3. Complete Audited 5-Run Scorecard (`git_sha = 95e5d26`, ALL `5/5` `audit ok`)

All 5 Lean `4.36.0` RLVR runs (`DeepSeek-Prover-V1.5-SFT`, `seed_proof_bytes == 0`, `2,277` hash-chained proofs in [`results/`](results/README.md)):

| Run (`results/<slug>/`) | Hardware / Time (`M0..M4`) | `gen-0` (`MF+OOD`) | Certified (`snapshot`) | `M4` (`ledger`) | `M4` vs `gen-0` (`e`, `p_1s`) | ProofNet# (`/332`) | `HF-MATH500` | `M4` Anchor KL | KL Skips |
|---|---|---:|---|---:|---|---:|---:|---:|---:|
| **`mlx_full_seed42`** (`NullSpace`) | M5 Max / `8.01h` (`7.14h`) | `217+33=250` | **`Gen-1` (`M0`, `e=11.64`)** | `219+41=260` | **`+10`** (`e=9.41`, `p=0.0207`) | `24→31 (+7)` | `281→283` | **`0.008052`** | **`1/25`** |
| **`mlx_no_arm_f_seed42`** (`Unconst`) | M5 Max / `7.91h` (`7.09h`) | `217+33=250` | `Gen-0` (`0/5`) | `218+40=258` | `+8` (`e=1.81`, `p=0.1077`) | `24→30 (+6)` | `281→293`\* | `0.048539` (`6.03×`) | **`9/25`** |
| **`cuda_full_seed137`** (`NullSpace`) | RTX 5090 / `2.45h` (`2.33h`) | `218+38=256` | `Gen-0` (`0/5`) | `219+39=258` | `+2` (`e=0.43`, `p=0.4253`) | `26→28 (+2)` | `277→279` | **`0.007957`** | `3/25` |
| **`cuda_no_arm_f_seed137`** (`Unconst`) | RTX 5090 / `1.87h` (`1.75h`) | `218+38=256` | `Gen-0` (`0/5`) | `213+40=253` | `-3` (`e=0.13`, `p=0.7502`) | `26→31 (+5)` | `277→280` | `0.033761` (`4.24×`) | **`12/25`** |
| **`cuda_dft_sft_seed42`** (`DFT-SFT`) | RTX 5090 / `1.93h` (`1.81h`) | `218+38=256` | `Gen-0` (`0/5`) | `218+38=256` | `0` (`e=0.22`, `p=0.5660`) | `26→29 (+3)` | `277→288`\* | **`0.006442`** | `0/25` |

*\*`HF-MATH500` churn non-significant (`p_2s >= 0.096`). `FIMO-Easy = 0/123` across all 5 runs. `OOD loop_count` fell `67%–72%` on `3/3` `NullSpace-LoRA` runs vs `-27.8%` on `cuda_no_arm_f_seed137`.*

<details>
<summary><strong>3 Verbatim Cross-Backend Gen-1 Holdout Wins (Unsolved by BOTH MLX &amp; CUDA <code>gen-0</code> Greedy)</strong></summary>

*Reproduced character-for-character from [`results/mlx_full_seed42/new_holdout_wins.jsonl`](results/mlx_full_seed42/new_holdout_wins.jsonl) (`7/14` overlapped CUDA `gen-0`; these 3 were unsolved by both backends):*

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

## 4. What We Claim / What We Do NOT Claim

| Claim | Status | Exact Evidence & Scope Boundary |
|---|---|---|
| Cuts KL drift across MLX & CUDA RLVR + 3-seed SFT / LR-Pareto / Replay / KL Pen / 4-task `O-LoRA` | **Claimed** | RLVR `3.1×–7.6×` (`384/384` wins); SFT `4.87×/3.68×/4.83×` (`p<=3e-4`), `2.97×–3.15×` Pareto; Replay `4.26×–8.27×`; KL Pen `1.41×–2.42×` + `+2.33pp` EX; 4-task `5.10×` `AUC_KL`, `3.17×` vs `O-LoRA`, `99.3%` plasticity. |
| Rescues discrete forgetting over 512 continual steps & stabilizes online RLVR | **Claimed** | `LoRI-D` (frozen-`A`) + `P_z` jointly rescue `AB` forgetting (`MMLU 70.4%`, `AB 71.6%`; `GSM8K-rel 81.0%`, `NS 78.3%` vs `AB 62.7%`, `UF 79.0%`, `OL 76.3%`); `P_z` over `UF` delivers `5.10× AUC_KL`, `TQA MC1 +1.33pp (p=0.0019)`, `30.9%` MMLU `cKL` cut, `format_compliant` (`97%` vs `77%`), `+1.1pp` `AVG_DISC_T4`, and `4×–9×` fewer RLVR KL skips (`1/25` vs `9/25` MLX; `3/25` vs `12/25` CUDA). |
| Universal dominance over EWC, `s42 kl_penalty_ab`, on-policy replay, or `O-LoRA` `BWT` | **NOT claimed** | `EA-1 FALSIFIED` (EWC cut KL via `6.66×` `‖ΔB‖²` Fisher L2 shrinkage toward `B=0` while losing all SQL EX gain); `s42 kl_penalty_ab` edged `NS` on `s42` GSM8K (`0.0115` vs `0.0157` at `1.372s/step`, `20.50 GiB`, `+0.85 GiB` vs `s42 NS 19.65 GiB`); on-policy/chat replay differs from raw `fineweb-edu` CE; `EB-3 PARTIAL` (`O-LoRA` matched `BWT` & edged `TQA cKL`); `EB-1 PARTIAL` (`grad_only` close under resets). |
| Single-task SFT discrete accuracy gap (`E2-4b`), `Gen-2+` RSI, or MLX==CUDA bitwise parity | **NOT claimed** | Exp 2 `E2-4b` is `NEUTRAL`; RLVR certified `1/25` (`mlx_full_seed42 M0 -> Gen-1`); MLX (`250`) vs CUDA (`256`) differs by BF16 kernel offset (`p=0.1460`). All causal comparisons are same-backend, same-seed. |
| Lower raw single-task/GRPO KL than `LoRA-Null` or `p<0.05` on `S=3` Llama GRPO vs `LoRI-D` | **NOT claimed** | `LoRA-Null` attains lower raw SFT/CL/GRPO KL & Llama SFT `+5.0pp` SQL EX by shrinking `‖ΔW‖²` `1.4×–8.3×` (`7.3×` Llama SFT) at `38.7×–72.7×` slower calib; Llama GRPO Holm `p=0.0552` vs `LoRI-D` at `S=3` (OPLoRA `p=0.0265*`), while `NullSpace-LoRA` ranks #1 in `KL/‖ΔW‖²` & `MATH-500`. |

---

## 5. Supporting Diagnostics

**Apples-to-Apples `[:128]` 4-Model Cold-Start Shootout ([`results/shootout_4model_v134.json`](results/shootout_4model_v134.json)):**

| Model (Dense BF16, Non-CoT Direct Tactic Prompt) | Backend | MiniF2F `[:128]` | ProofNet# `[:128]` | `HF-MATH500` `[:128]` | `sorry` Rate (`MF` / `PN#`) |
|---|---|---:|---:|---:|---:|
| **`DeepSeek-Prover-V1.5-SFT`** *(chosen base)* | MLX / CUDA | **`24.22%` / `23.44%`** (`31` / `30`) | **`11.72%` / `13.28%`** (`15` / `17`) | `57.81%` / `60.16%` (`74` / `77`) | `<= 0.21%–0.82%` / `<= 1.06%–1.91%` |
| `DeepSeek-Prover-V1` | CUDA | `7.03%` (`9/128`) | `1.56%` (`2/128`) | `32.81%` (`42/128`) | `39.8%` / `86.7%` |
| `DeepSeek-Prover-V1.5-Base` | MLX | `0.00%` (`0/128`) | `0.00%` (`0/128`) | `14.84%` (`19/128`) | `100%` / `100%` |
| `Qwen/Qwen3-4B` | MLX | `0.00%` (`0/128`) | `0.00%` (`0/128`) | **`74.22%`** (`95/128`) | `91.4%` / `96.9%` |

*Why Dense BF16 Only:* A prior `DeepSeek-Prover-V2-7B` 4-bit NF4 diagnostic showed MiniF2F blind to quantization (`51.23% == 51.23%`, `30/30` flips) while unseen OOD (`n=721`) dropped `58 -> 44` (`p=0.0026`), so `NullSpace-LoRA` enforces dense BF16 + unmerged FP32 LoRA and fails closed on non-BF16 GPUs (e.g., Colab T4).

---

## 6. Architecture (`10` Modules, `3,998 / 4,000` LOC, `18` Knobs)

`nullspace_lora/arm_f.py` (`d9fdbaad…`, `186` LOC) upgrades the `v1.1.0` projector (`0d48ca8d…`, archived in [`CODE_SHA256SUMS.v1.1.0.txt`](CODE_SHA256SUMS.v1.1.0.txt)) with a bitwise-identical zero-sync `return_ratio=False` fast path, `nullspace_lora/SHA256SUMS.txt` (`3618d5ab…`) is **0 bytes changed** from frozen `95e5d26`, and all remaining 11 computational/config files pass an exact 5-pair byte-bijection against [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt):

| Module | LOC | Role |
|---|---:|---|
| `nullspace_lora/__init__.py` | 44 | PEP 562 lazy public API exports (zero eager `torch` import) |
| `nullspace_lora/__main__.py` | 6 | `python -m nullspace_lora` entrypoint |
| `nullspace_lora/arm_f.py` | 186 | Standalone `V_x`-free `LoRI-D` `col_norm_v1` null-space projector (`P_z`), grad & post-AdamW step projection (zero-sync fast path, bitwise-identical to `95e5d26`) |
| `nullspace_lora/config.py` | 247 | `18` typed YAML knobs (`ArenaCoreConfig`), cross-host algorithmic `config_sha256()`, `GenState`, prompt formatting |
| `nullspace_lora/verifier.py` | 786 | Fail-closed Lean `4.36.0` REPL pool (dedup, 2 GiB RSS recycle, `maxHeartbeats 200000`), char lexer, `#print axioms`, `HoldoutIndex`, provenance chain |
| `nullspace_lora/miner.py` | 762 | Statement-only corpus builder (`seed_proof_bytes == 0`), BOS-exact `vLLM`/MLX rollouts, Stage-A minimizer, `ProofBank` |
| `nullspace_lora/train.py` | 480 | Isolated CUDA BF16 / MLX-dispatched subprocess workers for `gen-0` basis + `P_z`, online 1-epoch `Dr.GRPO`, `dft_sft` |
| `nullspace_lora/backend_mlx.py` | 430 | Apple Silicon dense-BF16 MLX backend (unmerged FP32 `LoRALinear`, adaptive `15 GiB` 1× KV cap `bs <= 20`, `0.85` wired clamp) |
| `nullspace_lora/eval_gate.py` | 563 | Deterministic read-only evaluation (MiniF2F `488`, Pooled OOD `472`, FIMO-Easy `123`, `HF-MATH500` `500`), Ville McNemar e-value, RFC-8259 ledger |
| `nullspace_lora/loop.py` | 494 | Frozen-SHA atomic milestone orchestrator (`M0..M4`), `new_holdout_wins.jsonl`, fail-closed `audit_run_dir` & `nullspace-lora` CLI |

---

## 7. Clone-and-Run Quickstart & Hardware Sizing

| Workload & Hardware | Precision / Backend | Wall Time | Peak Memory |
|---|---|---:|---:|
| **Exp 2 SFT (`sft_multiseed.py`) — RTX 5090 (32 GB)** | Dense BF16 + FP32 LoRA (`Qwen2.5-7B`) | `--smoke`: `2.7–2.8m` · 3-seed+Pareto: `2.14h` **(measured)** / `~1.3h` **(est.)** | `17.88 GiB` run / `18.65 GiB` smoke |
| **Exp A Baselines (`baselines_sft.py`) — RTX 5090** | Dense BF16 + FP32 LoRA (`Qwen2.5-7B`) | `--smoke`: `1.1m` · 3-seed Latin square + sweeps: `1.99h` **(measured)** | `19.92 GiB` (`20.50 GiB` w/ `kl_penalty_ab`) |
| **Exp B 4-Task Chain (`continual_4task.py`) — RTX 5090** | Dense BF16 + FP32 LoRA (`Qwen2.5-7B`) | `--smoke`: `1.8m` · 60 segs + 15×`MBPP+100` + `O-LoRA`: `5.38h` **(measured)** | `22.86 GiB` (24 GB L4: `--micro-batch-size 1`) |
| **Exp 1 Lean RLVR — RTX 5090 / A100 / L4 / M5 Max** | Dense BF16 + `vLLM` or MLX | `1.87–2.45h` (5090, **measured**) · `7.91–8.01h` (M5 Max, **measured**) · `~2.5–3.5h` A100 / `~5–7h` L4 **(est.)** | `17–22 GiB` CUDA / `17–29 GiB` MLX (`~25–28 GiB` disk) |

```bash
# 1. Verify frozen code SHAs, 95e5d26 bijection, ALL audited results (v1.1.0 + v2.0.0), 10 SVGs, macros & CPU tests
sha256sum -c CODE_SHA256SUMS.txt && uv sync --extra dev
uv run --no-sync python scripts/verify_results.py --results-dir results --require-v2
uv run --no-sync python scripts/export_paper_numbers.py --check
uv run --no-sync python scripts/render_paper_md.py --check
uv run --no-sync python scripts/generate_hero_chart.py --check --v2
uv run --no-sync pytest -v tests/ -m "not live_lean"

# 2. Reproduce Qwen2.5-7B SFT, External Baselines & 4-Task Continual Chain (24+ GB BF16 CUDA GPU; pass --micro-batch-size 1 for Exp B on 24 GB L4)
uv sync --extra bench --extra dev
uv run --no-sync python benchmarks/sft_multiseed.py --smoke && uv run --no-sync python benchmarks/sft_multiseed.py --resume
uv run --no-sync python benchmarks/baselines_sft.py --smoke && uv run --no-sync python benchmarks/baselines_sft.py --resume
uv run --no-sync python benchmarks/continual_4task.py --smoke && uv run --no-sync python benchmarks/continual_4task.py --resume

# 2b. Reproduce v2.0.0 Cross-Architecture SFT, Continual, Online Math GRPO & Ablations 3A-3E (32 GB BF16 CUDA GPU; requires: uv sync --extra bench --extra cuda --extra dev)
uv run --no-sync python benchmarks/v2_shootout.py --resume
uv run --no-sync python benchmarks/v2_sft_continual.py --mode sft --model qwen25_7b --resume && uv run --no-sync python benchmarks/v2_sft_continual.py --mode continual --model qwen25_7b --resume
uv run --no-sync python benchmarks/v2_rlvr_grpo.py --mode run --model llama31_8b --resume
uv run --no-sync python benchmarks/v2_ablations.py --only 3a,3b,3c,3e --resume  # add 3d with --expb-bundle/--expb-t0/--sft-bundle

# 3. Reproduce full 5-milestone Lean 4.36 RLVR run (CUDA or Apple Silicon macOS)
uv sync --extra cuda --extra dev          # macOS Apple Silicon: uv sync --extra mlx --extra dev
bash scripts/reproduce.sh setup && bash scripts/reproduce.sh full
NULLSPACE_LORA_BACKUP_DIR=/content/drive/MyDrive/nullspace_lora_backups bash scripts/colab_quickstart.sh --ablation full --seed 42
```

---

## 8. Citation

```bibtex
@software{nullspace_lora_2026,
  title   = {NullSpace-LoRA: Rank-r Right-Null-Space Projection and Post-Step Pullback for Drift-Limited Adaptation},
  author  = {NullSpace-LoRA Contributors},
  year    = {2026},
  version = {2.0.0},
  note    = {Frozen engine commit 95e5d26 + zero-sync fast path d9fdbaad},
  url     = {https://github.com/hensmth/nullspace-lora}
}
```
