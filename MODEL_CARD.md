# NullSpace-LoRA v1.1.0 Model Card

**179-LOC Drop-In LoRA Null-Space KL-Drift Limiter (PyTorch/PEFT & Apple MLX), Validated Across 3-Seed SFT + LR-Pareto, External Retention Baselines, a 512-Step 4-Task Continual Chain (`Qwen2.5-7B-Instruct`), and a `< 4K`-LOC Dual-Backend Continual Online RLVR Harness in Lean 4.36.0 (Release `v1.1.0`, Frozen Engine `v1.3.4 / 95e5d26`)**

*Historical provenance: `NullSpace-LoRA` was originally evaluated as ablation arm `Arm-F` inside the pre-rename `arena_core` `v1.3.4` (`95e5d26`) RLVR harness. All 13 core files under `nullspace_lora/` remain **0 bytes changed** from `v1.0.0` (`arm_f.py` is 100% byte-identical `0d48ca8d…` to `95e5d26`; the remaining 11 computational/config/checksum files are byte-reversible to `95e5d26` via [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)), and all RLVR artifacts in [`results/`](results/README.md) retain their original `no_arm_f` / `arm_f_pz_gen0.safetensors` / `.arena_cache/arena_core/` identifiers verbatim for cryptographic integrity.*

---

## 1. Model Details & Lineage

| Field | Value |
|---|---|
| **Release & Frozen Engine** | `NullSpace-LoRA v1.1.0` (frozen computational engine `v1.3.4` / commit `95e5d2627f17933694f0e47caad2b9067065804d`, `3,991 / 4,000` LOC across `10` modules locked in [`CODE_SHA256SUMS.txt`](CODE_SHA256SUMS.txt) and byte-bijection-verified against [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)) |
| **Primary RLVR Base Checkpoint** | `deepseek-ai/DeepSeek-Prover-V1.5-SFT` (7B dense transformer, dense BF16, pinned HF revision `e9a6e6fbb67620d4e9c4944bc51ff7c435af12da`; `210` LoRA modules) |
| **Primary SFT Benchmark Checkpoint** | `Qwen/Qwen2.5-7B-Instruct` (7B dense transformer, dense BF16, pinned HF revision `a09a35458c702b33eeacc393d103063234e8bc28`; `196` LoRA modules; Apache-2.0) |
| **Adapter Architecture** | Unmerged FP32 LoRA (`r = 32`, `LoRI-D` frozen `A_0`, trainable `B`) across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Retention Mechanism** | `V_x`-free `NullSpace-LoRA` (`arm_f.py`) `col_norm_v1` bottleneck null-space projector `P_z` (`32 × 32`, `max_block_frac = 0.375`, `energy_keep = 0.80`, `min_null_dims = 8`), calibrated once at `gen-0` (`5–8s`) over `64` plain-text anchors (`arm_f_k_x = 64`), SHA-256-bound to frozen `A_0` (`~880 KB`) |
| **Precision Contract** | Native Dense BF16 base + Unmerged FP32 LoRA throughout rollout, training, and evaluation (**zero 4-bit quantization**; **zero per-milestone `merge_and_unload()`** to prevent BF16 ULP erasure) |
| **Formal Kernel** | Lean 4 `v4.36.0` + Mathlib 4 `v4.36.0` + `leanprover-community/repl` `v4.36.0` (`maxHeartbeats 200000`, `autoImplicit false`, declaration-anchored `#print axioms`) |
| **Code License** | MIT ([`LICENSE`](LICENSE)) |
| **Weights & Upstream Terms** | Derived DeepSeek LoRA adapters are additionally governed by the **DeepSeek Model License** (including Attachment A Use Restrictions, [`LICENSES/DEEPSEEK-MODEL-LICENSE.txt`](LICENSES/DEEPSEEK-MODEL-LICENSE.txt)); Qwen2.5 and upstream datasets remain governed by their respective licenses ([`LICENSES/APACHE-2.0.txt`](LICENSES/APACHE-2.0.txt), [`NOTICE`](NOTICE)) |

### Cumulative Null-Space Invariant

At `gen-0`, `NullSpace-LoRA` materializes one immutable basis adapter (`gen_000_basis_adapter`, with frozen `A_0` and `B_0 = 0`) and one `< 1 MB` `col_norm_v1` projector `P_z` per adapted linear layer (`arm_f_pz_gen0.safetensors`). Because `A_0` never changes and every optimizer step projects `g_B <- g_B @ P_z` before clipping and `B <- B_0 + (B - B_0) @ P_z` after AdamW (`weight_decay = 0.0`, `0` recalibrations), cumulative orthogonality `B_g Q_k^(0) == 0` holds across the entire continual trajectory (`M0..M4` RLVR, 128-step SFT: `6.80e-8`, and 512-step 4-task continual chain: `6.86e-8` max measured residual).

---

## 2. Training Methods

### 2.1 Blind Continual Online RLVR (Lean `4.36.0`)

- **Pre-Registered Milestone Schedule (`max_rounds: 5`):** Runs **`5` pre-registered blind observer milestones (`M0..M4`)**, each executing **`5` consecutive online 1-epoch `Dr.GRPO` micro-iterations** (`mine_prompts_per_round: 320` = `5 × 64` prompts, with `128` cold-start prompts on `M0.u0`; `mine_k_samples: 8`, `lr: 6.0e-5`, cosine floor `min_lr_ratio = 0.50`, `max_new_tokens: 1536`, adaptive `15 GiB` 1× KV-capped `bs <= 20` on Mac M5 Max MLX). Certified promotions require `comb_e >= 6.0` AND `gen0_comb_e >= 6.0` (plus retention and anti-collapse checks) without ever rolling back continual weights.
- **Online `Dr.GRPO` Objective:** Group-centered advantages `A_i = r_i - mean(r)` over `K = 8` Lean-4.36-verified binary rewards `r_i ∈ {0, 1}`, DAPO asymmetric clipping `[0.8, 1.28]`, symmetric `k2` KL penalty `0.5 * (log_ratio)^2` (`beta = 0.01`, log-ratio clamped to `[-4, 4]`), per-micro-iter KL circuit breaker (`mean_kl > 0.50` or `end_kl > 0.65` skips advancing `cur_ad`), and symmetric upper-tail denominators (`pass: max(64, n)`, `fail: max(128, n)`).
- **Zero External Teachers (`seed_proof_bytes == 0`):** `arena_seed_v1.jsonl` (`4,728` Lean-4.36-verified theorem statements from 6 Apache-2.0 datasets, pinned in [`nullspace_lora/SHA256SUMS.txt`](nullspace_lora/SHA256SUMS.txt)) contains zero target theorem proof bytes (`6 / 4,728 = 0.13%` NuminaMath-LEAN headers retain short auxiliary preamble helper declarations required for statement elaboration). Every harvested proof is verified by Lean `4.36.0`, statically audited, checked for safe axioms, and appended to a SHA-256 hash-chained `provenance.jsonl` log.
- **Ablation Arms:** `full` (online `Dr.GRPO` + `NullSpace-LoRA P_z`, frozen `A_0`), `no_arm_f` (identical seed, prompt order, and frozen `A_0` without `P_z`), and `dft_sft` (adds floored tempered DFT-SFT from `ProofBank` before the 5 `Dr.GRPO` micro-iters, skipped on `M0` when `ProofBank` is empty).

### 2.2 Multi-Seed Supervised Fine-Tuning, External Baselines & 4-Task Continual Chain (`Qwen/Qwen2.5-7B-Instruct`)

- **Exp 2 SFT & LR-Pareto ([`benchmarks/sft_multiseed.py`](benchmarks/sft_multiseed.py)):** Trains `4` paired LoRA arms (`unconstrained_ab`, `unconstrained_frozen_a`, `grad_only_frozen_a`, `nullspace_lora`) across `3` seeds (`42, 137, 2026`) for `128` optimizer steps (`eff_bs = 8`, `lr = 1.5e-4`, 10% linear warmup + cosine decay to `0.10×`, `weight_decay = 0.0`) on `1,024` unique SQLite-verified `gretelai/synthetic_text_to_sql` examples (`0` exact or 13-gram collisions across all 28 split pairs; `null_query_ex == 0.0`). `P_z` is calibrated once per seed on `64` raw `HuggingFaceFW/fineweb-edu` documents (`[0:64]`), evaluated on disjoint `fineweb-edu[64:192]` (`n = 128`), `openai/gsm8k[:64]` OOD KL, `64` Python stdlib docs OOD KL, `200` SQLite-verified SQL val NLL, `100` SQL execution accuracy (`sql_ex`), `285` `cais/mmlu` (5 × 57 subjects), `400` `truthfulqa/truthful_qa` (`MC1` + `MC2`), and `100` `GSM8K` generative retention, plus a Seed-42 LR-Pareto sweep (`UF @ 0.25×/0.5×/1.0×` vs `NS @ 1.0×/1.5×/2.0×`).
- **Exp A External Retention Baselines ([`benchmarks/baselines_sft.py`](benchmarks/baselines_sft.py)):** Pure 5-arm Latin square (`seeds 42/137/2026`, locked `micro_bs = 2`, exact `s42` Exp 2 parity bridge) comparing `NullSpace-LoRA` against `anchor_replay_10pct`, chunked exact `kl_penalty(β*=1.0)`, and diagonal Fisher `ewc_diag_lora(λ*=0.05)` after blinded `s42` `val_nll`-only hyperparameter sweeps, plus `2` `s42` trainable-`A+B` controls.
- **Exp B 512-Step 4-Task Continual Chain ([`benchmarks/continual_4task.py`](benchmarks/continual_4task.py)):** Trains `5` arms (`unconstrained_ab`, `unconstrained_frozen_a`, `grad_only_frozen_a`, `nullspace_lora`, and authentic `o_lora` `4×r=8, λ_orth=0.5`) across `3` seeds on `4` sequential tasks (`SQL -> Python -> JSON-PII -> StrategyQA`, `4 × 128 = 512` steps, `15`-split `0/105` firewall, zero `P_z` recalibration) with `15/15` + `T0` 3-seed `MBPP+(100)` execution in a portable `unshare_root` stdin sandbox.

---

## 3. Evaluation Protocol & Cryptographic Audit

All formal and non-formal RLVR benchmarks in `holdout_manifest_v1.json` are excluded from `arena_seed_v1.jsonl` via structural hash + 13-gram shingle decontamination across `55` indexed holdout suites (`85,352` rows).

| Suite | Size | Role | Metrics |
|---|---:|---|---|
| **MiniF2F** | 488 | In-distribution formal olympiad/high-school benchmark | Greedy `pass@1`, subset `pass@8` (`n = 128`), paired McNemar `n10/n01` |
| **Pooled OOD ex-FIMO** | 472 | Unseen undergraduate & abstract algebra transfer (**ProofNet# `332` + FATE-M `140`**) | Greedy `pass@1`, stratified `pass@8` (`n = 101`), paired McNemar `n10/n01` |
| **FIMO-Easy** | 123 | Ultra-hard answer-discovery diagnostic (start vs. final report only) | Greedy `pass@1` at `gen-0` and `M4` |
| **HF-MATH500** | 500 | General natural-language math retention | Greedy boxed exact/symbolic accuracy + 95% Wilson LCB |
| **Held-Out Pure-NL Anchors** | 64 | Continuous non-formal distribution drift (`pure_nl_anchors_v1[64:128]`, disjoint from `[0:64]` calibration) | Continuous `anchor_kl_vs_gen0`, `anchor_nll_delta`, and `per_anchor_kl` |

- **Independent Verification:** [`scripts/verify_results.py`](scripts/verify_results.py) verifies [`results/`](results/README.md) read-only (`zero-torch/zero-scipy, ~1s`): `13/13` `CODE_SHA256SUMS.txt`, raw `95e5d26` bit-identity on `arm_f.py` and `SHA256SUMS.txt`, `12/12` 5-pair byte-bijection against `CODE_SHA256SUMS.95e5d26.txt`, all **`5/5`** RLVR runs and **`2,277`** provenance hash chains, `arm_f_pz_gen0.safetensors` SHAs, [`results/shootout_4model_v134.json`](results/shootout_4model_v134.json), **both** cross-distribution probes ([MLX s42](results/cross_dist_probe_v134.json) & [CUDA s137](results/cross_dist_probe_cuda_seed137.json)), lossless [`results/sft_multiseed_qwen25_7b.json`](results/sft_multiseed_qwen25_7b.json) (`df=2` paired `t`, Holm, bit-exact bootstrap replay, Pareto envelope, MMLU decomposition, verdicts), Exp A [`results/sft_baselines_qwen25_7b.json`](results/sft_baselines_qwen25_7b.json), Exp B [`results/continual_4task_qwen25_7b.json`](results/continual_4task_qwen25_7b.json) (`60/60` segments, `15/15` `MBPP+100`, `AUC_KL`, plasticity & verdicts), and Tier-2 native `audit_run_dir` (`--with-adapters`).

---

## 4. Complete Audited 5-Run RLVR Trajectories, 3-Seed SFT, Baselines & 4-Task Results

*Timing note: RLVR section headings report **end-to-end wall clock** (from `gen-0` start to `M4` completion) alongside the exact **sum of `M0..M4` milestone `wall_sec`** recorded in `ledger.jsonl` (`7.14h` vs `7.09h` on M5 Max = `+0.74%` milestone overhead; `8.01h` vs `7.91h` end-to-end = `+1.23%`).*

### 4.1 [`results/mlx_full_seed42/`](results/mlx_full_seed42/audit_report.snapshot.json) (Apple M5 Max 128 GB, Dense BF16 MLX, `8.01h` end-to-end / `7.14h` `M0..M4`, Certified **`Gen-1` at `M0`**)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent (`n10/n01`, `e`, `1-Sided p`) | vs `gen-0` (`McNemar e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---|---:|---:|---:|
| `gen-0` | `0` | `217` (`57.03%`) | `33` (`24` / `9`, `11.88%`) | `0` | — | — | `281` (`0.5182`) | `0.000000` (`+0.0000`) | — | `9` / `21` |
| **`M0`** | **`1` (CERT)** | `217` (`56.25%`) | `43` (`29` / `14`, `11.88%`) | — | **`+14/-4`, `e=11.64`, `p=0.0154`** | **`e=11.64`, `p=0.0154`** | `273` (`0.5022`) | `0.003406` (`+0.0013`) | `0/5` (`1.33`) | `7` / `10` |
| `M1` | `1` | `219` (`53.91%`) | `36` (`26` / `10`, `12.87%`) | — | `+5/-10`, `e=0.13`, `p=0.9408` | `e=2.30`, `p=0.1334` | `277` (`0.5102`) | `0.004119` (`+0.0069`) | `0/5` (`1.61`) | `6` / `10` |
| `M2` | `1` | `219` (`56.25%`) | `40` (`29` / `11`, `12.87%`) | — | `+7/-8`, `e=0.32`, `p=0.6964` | `e=5.60`, `p=0.0392` | `275` (`0.5062`) | `0.005765` (`+0.0199`) | `0/5` (`1.60`) | `6` / `6` |
| `M3` | `1` | `219` (`54.69%`) | `38` (`29` / `9`, `10.89%`) | — | `+8/-11`, `e=0.18`, `p=0.8204` | `e=2.60`, `p=0.0946` | `282` (`0.5202`) | `0.006299` (`+0.0208`) | `1/5` (`1.63`) | `6` / `7` |
| `M4` | `1` | `219` (`54.69%`) | `41` (`31` / `10`, `12.87%`) | `0` | `+9/-9`, `e=0.37`, `p=0.5927` | `e=9.41`, `p=0.0207` (`+15/-5`) | `283` (`0.5222`) | **`0.008052`** (`+0.0262`) | `0/5` (`1.92`) | `7` / `7` |

### 4.2 [`results/mlx_no_arm_f_seed42/`](results/mlx_no_arm_f_seed42/audit_report.snapshot.json) (Apple M5 Max 128 GB, Dense BF16 MLX, `7.91h` end-to-end / `7.09h` `M0..M4`, `Gen-0`)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent / `gen-0` (`n10/n01`, `e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---:|---:|---:|
| `gen-0` | `0` | `217` (`57.03%`) | `33` (`24` / `9`, `11.88%`) | `0` | — | `281` (`0.5182`) | `0.000000` (`+0.0000`) | — | `9` / `21` |
| `M0` | `0` | `221` (`54.69%`) | `35` (`25` / `10`, `16.83%`) | — | `+11/-5`, `e=2.64`, `p=0.1051` | `282` (`0.5202`) | `0.005864` (`+0.0137`) | `0/5` (`1.58`) | `8` / `10` |
| `M1` | `0` | `217` (`55.47%`) | `37` (`25` / `12`, `12.87%`) | — | `+15/-11`, `e=0.76`, `p=0.2786` | `273` (`0.5022`) | `0.017705` (`+0.0472`) | `1/5` (`2.07`) | `9` / `8` |
| `M2` | `0` | `218` (`53.12%`) | `39` (`29` / `10`, `11.88%`) | — | `+20/-13`, `e=1.28`, `p=0.1481` | `286` (`0.5282`) | `0.031733` (`+0.0643`) | `0/5` (`3.85`) | `8` / `7` |
| `M3` | `0` | `217` (`57.03%`) | `40` (`29` / `11`, `14.85%`) | — | `+18/-11`, `e=1.57`, `p=0.1325` | `280` (`0.5162`) | `0.048124` (`+0.0894`) | **`4/5`** (`4.02`) | `6` / `10` |
| `M4` | `0` | `218` (`55.47%`) | `40` (`30` / `10`, `10.89%`) | `0` | `+20/-12`, `e=1.81`, `p=0.1077` | `293` (`0.5423`) | **`0.048539`** (`+0.0840`) | **`4/5`** (`3.27`) | `6` / `8` |

### 4.3 [`results/cuda_full_seed137/`](results/cuda_full_seed137/audit_report.snapshot.json) (NVIDIA RTX 5090 32 GB, Dense BF16 CUDA + vLLM, `2.45h` end-to-end / `2.33h` `M0..M4`, `Gen-0`)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent / `gen-0` (`n10/n01`, `e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---:|---:|---:|
| `gen-0` | `0` | `218` (`53.12%`) | `38` (`26` / `12`, `10.89%`) | `0` | — | `277` (`0.5102`) | `0.000000` (`+0.0000`) | — | `10` / `18` |
| `M0` | `0` | `215` (`54.69%`) | `39` (`28` / `11`, `13.86%`) | — | `+6/-8`, `e=0.26`, `p=0.7880` | `284` (`0.5242`) | `0.003743` (`+0.0033`) | `0/5` (`1.60`) | `6` / `9` |
| `M1` | `0` | `217` (`54.69%`) | `38` (`27` / `11`, `12.87%`) | — | `+6/-7`, `e=0.35`, `p=0.7095` | `281` (`0.5182`) | `0.004236` (`+0.0048`) | `1/5` (`1.60`) | `7` / `10` |
| `M2` | `0` | `219` (`54.69%`) | `37` (`26` / `11`, `10.89%`) | — | `+9/-9`, `e=0.37`, `p=0.5927` | `276` (`0.5082`) | `0.005247` (`+0.0113`) | `0/5` (`1.62`) | `8` / `1` |
| `M3` | `0` | `219` (`55.47%`) | `36` (`26` / `10`, `12.87%`) | — | `+8/-9`, `e=0.30`, `p=0.6855` | `277` (`0.5102`) | `0.006076` (`+0.0187`) | `1/5` (`2.04`) | `9` / `7` |
| `M4` | `0` | `219` (`54.69%`) | `39` (`28` / `11`, `12.87%`) | `0` | `+15/-13`, `e=0.43`, `p=0.4253` | `279` (`0.5142`) | **`0.007957`** (`+0.0262`) | `1/5` (`2.46`) | `7` / `5` |

### 4.4 [`results/cuda_no_arm_f_seed137/`](results/cuda_no_arm_f_seed137/audit_report.snapshot.json) (NVIDIA RTX 5090 32 GB, Dense BF16 CUDA + vLLM, `1.87h` end-to-end / `1.75h` `M0..M4`, `Gen-0`, Paired to `cuda_full_seed137`)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent / `gen-0` (`n10/n01`, `e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---:|---:|---:|
| `gen-0` | `0` | `218` (`53.12%`) | `38` (`26` / `12`, `10.89%`) | `0` | — | `277` (`0.5102`) | `0.000000` (`+0.0000`) | — | `6` / `18` |
| `M0` | `0` | `215` (`53.12%`) | `40` (`28` / `12`, `11.88%`) | — | `+12/-13`, `e=0.24`, `p=0.6550` | `287` (`0.5303`) | `0.008090` (`+0.0131`) | `0/5` (`1.63`) | `8` / `8` |
| `M1` | `0` | `215` (`57.03%`) | `36` (`25` / `11`, `12.87%`) | — | `+11/-16`, `e=0.10`, `p=0.8761` | `279` (`0.5142`) | `0.019069` (`+0.0370`) | `0/5` (`1.91`) | `6` / `5` |
| `M2` | `0` | `214` (`55.47%`) | `42` (`29` / `13`, `12.87%`) | — | `+19/-19`, `e=0.21`, `p=0.5643` | `279` (`0.5142`) | `0.028977` (`+0.0561`) | **`3/5`** (`3.73`) | `6` / `6` |
| `M3` | `0` | `212` (`55.47%`) | `41` (`30` / `11`, `13.86%`) | — | `+16/-19`, `e=0.13`, `p=0.7502` | `273` (`0.5022`) | `0.033761` (`+0.0619`) | **`4/5`** (`4.52`) | `6` / `11` |
| `M4` | `0` | `213` (`55.47%`) | `40` (`31` / `9`, `14.85%`) | `0` | `+16/-19`, `e=0.13`, `p=0.7502` | `280` (`0.5162`) | **`0.033761`** (`+0.0619`) | **`5/5`** (`4.50`, deadlocked) | `8` / `13` |

### 4.5 [`results/cuda_dft_sft_seed42/`](results/cuda_dft_sft_seed42/audit_report.snapshot.json) (NVIDIA RTX 5090 32 GB, Dense BF16 CUDA + vLLM, `1.93h` end-to-end / `1.81h` `M0..M4`, `Gen-0`)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent / `gen-0` (`n10/n01`, `e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---:|---:|---:|
| `gen-0` | `0` | `218` (`55.47%`) | `38` (`26` / `12`, `9.90%`) | `0` | — | `277` (`0.5102`) | `0.000000` (`+0.0000`) | — | `10` / `18` |
| `M0` | `0` | `218` (`55.47%`) | `39` (`25` / `14`, `12.87%`) | — | `+6/-5`, `e=0.67`, `p=0.5000` | `280` (`0.5162`) | `0.003528` (`+0.0010`) | `0/5` (`1.60`) | `9` / `10` |
| `M1` | `0` | `216` (`53.12%`) | `35` (`26` / `9`, `11.88%`) | — | `+8/-13`, `e=0.12`, `p=0.9054` | `278` (`0.5122`) | `0.004504` (`+0.0033`) | `0/5` (`1.68`) | `10` / `7` |
| `M2` | `0` | `214` (`54.69%`) | `35` (`27` / `8`, `11.88%`) | — | `+8/-15`, `e=0.08`, `p=0.9534` | `277` (`0.5102`) | `0.004722` (`+0.0103`) | `0/5` (`1.33`) | `11` / `9` |
| `M3` | `0` | `217` (`53.91%`) | `37` (`28` / `9`, `13.86%`) | — | `+16/-18`, `e=0.16`, `p=0.6962` | `289` (`0.5343`) | `0.005546` (`+0.0158`) | `0/5` (`1.01`) | `5` / `5` |
| `M4` | `0` | `218` (`53.91%`) | `38` (`29` / `9`, `13.86%`) | `0` | `+18/-18`, `e=0.22`, `p=0.5660` | `288` (`0.5323`) | **`0.006442`** (`+0.0207`) | `0/5` (`1.33`) | `8` / `5` |

### 4.6 Dual-Backend RLVR Retention, 3-Seed SFT, External Baselines (Exp A) & 4-Task Chain (Exp B)

- **OOD Loop-Collapse Elimination:** All **`3 / 3`** `NullSpace-LoRA` runs cut Pooled OOD greedy loop collapses by **`67%–72%`** (`21->7`, `18->5`, `18->5`), whereas unconstrained `mlx_no_arm_f_seed42` fell `-61.9%` (`21->8`) and `cuda_no_arm_f_seed137` fell only **`-27.8%`** (`18->13`).
- **KL Circuit-Breaker Stability:** Without `NullSpace-LoRA`, `mlx_no_arm_f_seed42` skipped **`9 / 25`** micro-iters (`8 / 10` in `M3–M4`, `max_kl = 4.02`) and `cuda_no_arm_f_seed137` skipped **`12 / 25`** (`9 / 10` in `M3–M4`, `max_kl = 4.52`, complete `5/5` deadlock in `M4`), versus `1 / 25` (`mlx_full_seed42`), `3 / 25` (`cuda_full_seed137`), and `0 / 25` (`cuda_dft_sft_seed42`).
- **Dual-Backend Cross-Distribution Probes (`M4`):**
  - MLX seed-42 ([`results/cross_dist_probe_v134.json`](results/cross_dist_probe_v134.json)): **`6.03×`** Numina (`t=7.58`, med `3.80×`), **`4.42×`** `HF-MATH500` (`t=8.93`, med `4.03×`), **`7.62×`** stdlib prose (`t=7.76`, med `5.51×`); `64/64` wins each (`p = 5.42e-20`).
  - CUDA seed-137 ([`results/cross_dist_probe_cuda_seed137.json`](results/cross_dist_probe_cuda_seed137.json)): **`4.24×`** Numina (`t=7.35`, med `2.87×`; `7.66×` per `‖ΔB‖²`; `6.43×` update-matched (`no_arm_f` `M3/13u` vs `full` `M2/14u`)), **`3.14×`** `HF-MATH500` (`t=7.28`, med `2.39×`), **`5.83×`** stdlib prose (`t=7.26`, med `4.07×`); `64/64` wins each (`p = 5.42e-20`).
- **3-Seed `Qwen/Qwen2.5-7B-Instruct` SQL SFT Canonical Verdicts ([`results/sft_multiseed_qwen25_7b.json`](results/sft_multiseed_qwen25_7b.json)):**

| Gate | Verdict | Exact Quantitative Evidence (`seeds 42, 137, 2026`, `df = 2`) |
|---|:---:|---|
| **`E2-1`** (3-Seed Anchor & OOD KL) | **`PASS`** | Geom. mean KL cuts vs `UF`: **`4.87×`** FineWeb (`t=53.82`, `C1` Holm `5.18e-4`; **`5.69×`** vs `UAB`), **`3.68×`** GSM8K (`t=40.90`), **`4.83×`** stdlib (`t=58.22`); `100%` item wins `3/3` seeds. *Precondition note:* `mean_uf_anchor_kl = 0.008944 < 0.02` on untemplated prose vs `0.0315–0.4858` on chat/OOD probes. |
| **`E2-2`** (AdamW Pullback vs Grad-Only) | **`PARTIAL`** | `step1_raw_adamw_step_leak = 0.367` (theory `0.365`); `grad_only` `cum_leak = 0.183` vs `nullspace_lora = 6.80e-8`; pullback adds `+2.0%–4.9%` extra KL cut (`3/3` seeds, `t=4.22`, `C3` Holm `p_1s = 0.0259`). |
| **`E2-3`** (Target SQL Utility) | **`PASS`** | `98.99%–99.44%` target NLL drop retained vs `UF` (`98.86%–99.58%` vs `UAB`); `sql_ex` `68.7%` vs `68.3%` `UF` (`-2.0 / +3.0 / 0.0 pp`). |
| **`E2-4a`** (Continuous Retention) | **`PARTIAL`** | `MMLU choice_kl` cut `54.5%–62.1%` (`2.36× UF` / `4.22× UAB`); `TruthfulQA MC2` `-0.21 pp` vs `-3.16 pp UF` (`t=10.10, p_1s=0.0048`). Full-set MMLU `gold_nll_delta` skewed by `73` base-wrong items (`min Δ = -15.87` nats); on `212` base-correct items `nullspace_lora` wins (`+0.0376` vs `+0.0650 UF` / `+0.1251 UAB`). |
| **`E2-4b`** (Discrete Acc: MMLU/TQA/GSM8K) | **`NEUTRAL`** | `UF` did not drop `>= 3–4 pp` below base on any suite. *Exploratory:* `TQA MC1 +2.83 pp` (`t=12.85, p_1s=0.0030`), `GSM8K strict 71.7% vs 58.3% UF / 38.3% UAB` (relaxed: `85.7%` NS vs `85.0%` UF / `88.0%` UAB, `T0 82.0%`; strict drop was format compliance). |
| **`E2-5`** (Seed-42 LR-Pareto & Trajectory) | **`PASS`** | `NS@1.5x` **`3.15×`** below `UF` envelope (`ratio = 0.3176`); `NS@2.0x` ties `UF@1.0x` NLL (`0.19267`) at **`2.97×`** lower KL (`EX 66%` vs `71%`; `1.0–1.5×` hold `69%`); 3-seed `NS@128` beats `UF@64` on KL (`4.80×`) & NLL (`-0.0050`, `p_1s = 0.0238`). |

- **External Retention Baselines (Exp A, [`results/sft_baselines_qwen25_7b.json`](results/sft_baselines_qwen25_7b.json)):**
  - *Blinded `s42` `β`/`λ` Sweeps (`val_nll`-only, thermal soak; target threshold `<= ns_s42_val_nll + 0.010 = 0.20823`):*
    - `kl_penalty` (`β = 0.05 / 0.25 / 1.00 / 4.00`): `val_nll = 0.1930 / 0.1941 / 0.1991 / 0.2233` -> selected **`β* = 1.0`**.
    - `ewc_diag_lora` (`λ = 0.01 / 0.05 / 0.25 / 1.00`): `val_nll = 0.1959 / 0.2075 / 0.2294 / 0.2597` -> selected **`λ* = 0.05`**.
  - *3-Seed Latin Square (`seeds 42/137/2026`, locked `micro_bs=2`; `s42` parity bridge vs Exp 2: `Δloss0 = 0.0`, `Δanchor_kl = 0.0`, `Δsql_ex = 0.0`, `Δval_nll = 1.67e-4`):*
    - `ns` vs `anchor_replay_10pct` (`EA-3 PASS`): `8.27×` FineWeb (`Holm p_1s = 0.00024`), `4.26×` GSM8K (`Holm p_1s = 0.00041`), `6.63×` stdlib (`Holm p_1s = 0.00041`), `1.117×` faster (`1.209s` vs `1.350s`), `sql_ex` `68.7%` vs `69.0%`. Replay's `169.6%` (`~170%`) FineWeb KL vs `UF` reflects raw `fineweb-edu` CE pulling Qwen-Instruct toward web prose (`anchor nll_delta = -0.0194` 3-seed / `-0.0201` `s42`; on-policy/chat replay would differ), whereas `NullSpace-LoRA` uses zero-CE `Z^T Z` geometry.
    - `ns` vs `kl_penalty` (`EA-2 PARTIAL`): `2.40×` FineWeb (`Holm p_1s = 0.0020`), `1.41×` GSM8K (`Holm p_1s = 0.0108`), `2.42×` stdlib (`Holm p_1s = 0.0013`), better SQL NLL (`-0.0012`) & SQL EX (`+2.33pp`: `68.7%` vs `66.3%`), `1.169×` faster (`1.209s` vs `1.414s`; below `1.35×` speed threshold; `ns` step tax vs `uf_timing` = `+7.79%` [`+87.3 ms` on `1.122s` SFT steps], which includes `4×/layer = 784` diagnostic `.item()` CUDA syncs/step in frozen `arm_f.py:151-152,173-174`, `0` extra forwards, `+0.000 GiB` VRAM vs `UF`).
    - `ns` vs `ewc_diag_lora` (`EA-1 FALSIFIED`): EWC achieved lower raw KL (`0.53× / 0.22× / 0.36×` of `ns`, `p_2s <= 0.0043`) via Fisher-weighted L2 shrinkage toward `B=0` (`6.66×` smaller `‖ΔB‖²`: `7.52` vs `50.07` — per `‖ΔB‖²`, EWC drifts `3.56×` MORE on FineWeb / `1.48×` GSM8K / `2.43×` Stdlib), requiring a `44.5M`-param `F_B` buffer (`178 MB` SI / `170 MiB`) while forfeiting all SQL EX lift (`66.0% == base 66.0%`, `-2.67pp` & `+0.0119` worse NLL vs `ns`).
    - `s42` Trainable-`A+B` Controls (`a0_sha256_after != before`): `anchor_replay_10pct_ab` (`val_nll=0.1925`, `EX=70.0%`, `ancKL=0.0184`, `gsmKL=0.1077`, `stdKL=0.0504`, `1.349s/step`); `kl_penalty_ab(β=1.0)` (`val_nll=0.2001`, `EX=68.0%`, `ancKL=0.0021`, `gsmKL=0.0115` [edging `s42 NS 0.0157`], `stdKL=0.0072`, `1.372s/step`, `20.50 GiB` VRAM [`+0.85 GiB` vs `s42 NS 19.65 GiB`]).
    - Diagnostic `S = 2` (`{137, 2026}`, `df = 1`) preserves identical direction and ordering across all 3 baselines.

- **512-Step 4-Task Continual Chain + 3-Seed `MBPP+(100)` (Exp B, [`results/continual_4task_qwen25_7b.json`](results/continual_4task_qwen25_7b.json)):**
  - *Dataset Firewall & Sandbox:* Exact `15`-split (`C(15,2) = 105` pairs) `0/105` exact & 13-gram collisions (`mbppplus_id_sha16 == e6eb970d89ea0278`), `100/100` gold `MBPP+` verified in portable `unshare_root` stdin sandbox (`ThreadPoolExecutor(4)`), `60/60` segments at locked `micro_bs=2`; `T0` baselines: `SQL EX 66.0%`, `MBPP+(100) 74.0%`, `PII (n=64) 54.2%`, `SQA (n=64) 73.4%`.
  - *3-Seed Mean `R[k,k]` Diagonal & `R[4,k]` Final Val NLL (`T0` Base = `[0.7437, 0.7961, 0.3433, 1.7939]`):*

| Arm (`3`-seed mean) | Diagonal `R[k,k]` (`T1 / T2 / T3 / T4`) | Final `R[4,k]` (`T1 / T2 / T3 / T4`) | `BWT_T1` (`SQL EX`) | `4×4` NLL `BWT` (`higher=better`) | `T2_after_T4` `MBPP+(100)` (`T0=74.0%`; `42/137/2026`) | `AVG_DISC_T4` (incl. `T3_after_T4` `PII/SQA n=64`) |
|---|---|---|---:|---:|---|---:|
| `unconstrained_ab` | `0.1947 / 0.2118 / 0.0391 / 0.8263` | `0.2245 / 0.2305 / 0.0446 / 0.8263` | `-0.3pp` | `-0.0180` | `68.7%` (`70/69/67`) | `74.1%` |
| `unconstrained_frozen_a` | `0.1950 / 0.2110 / 0.0444 / 0.8334` | `0.2119 / 0.2209 / 0.0486 / 0.8334` | `+3.0pp` | `-0.0103` | `70.7%` (`71/72/69`) | `75.0%` |
| `grad_only_frozen_a` | `0.1991 / 0.2105 / 0.0479 / 0.8451` | `0.2184 / 0.2191 / 0.0502 / 0.8451` | `+2.0pp` | `-0.0101` | `70.0%` (`71/70/69`) | `75.2%` |
| **`nullspace_lora`** | **`0.1992 / 0.2106 / 0.0477 / 0.8445`** | **`0.2183 / 0.2194 / 0.0499 / 0.8445`** | `+2.0pp` | `-0.0101` | `69.3%` (`70/69/69`) | **`76.1%`** |
| `o_lora` (`4×r=8`, `λ_orth=0.5`)\* | `0.1958 / 0.2102 / 0.0460 / 0.8328` | `0.2096 / 0.2182 / 0.0531 / 0.8328` | `+3.0pp` | `-0.0096` | `68.3%` (`69/69/67`) | `75.0%` |

  - *\*Capacity disclosure:* Authentic `O-LoRA` uses `4` parallel adapters of `r_t = 8, alpha = 16` (`80.74M` total trainable params at `T4`, matching `r=32` `A+B` param parity; single-task rank `8` vs shared `r_eff ≈ 20` on `NullSpace-LoRA`), with frozen `t_{<k}` adapter SHA-256 bit-identical across tasks and analytic `L_orth` converging `0.18..0.52 -> 0.000`. Inter-task `BWT` differences vs `NullSpace-LoRA` are non-significant (`BWT_T1 p_2s = 0.580`, `4×4 NLL BWT p_2s = 0.803`).
  - *Exp B Canonical Verdicts (`0` `FALSIFIED`):* `EB-1 PARTIAL` (`grad_only` `0.180` leak vs `ns` `6.86e-8`, `T4` anchor KL `1.024×` `p=0.052`, `T4` GSM8K KL `-0.2%` [`GO 0.05511` vs `NS 0.05522`], `delta_comp_fw64 > 0` in `1/3` seeds); `EB-2a PARTIAL` (`5.10×` lower `AUC_KL`, `p=8.3e-5`; MMLU/TQA `cKL` cuts `30.9%/8.0%`, `TQA MC2` non-worse `3/3`); **`EB-2b PASS`** (`LoRI-D` frozen-`A` + `P_z` jointly drive both `AB` rescues — `MMLU 70.4%` [`NS 73.8%` / `UF 73.9%` vs `AB 71.6%`] and relaxed `GSM8K 81.0%` [`T0 82.0% -> NS 78.3% (-3.7pp)` / `UF 79.0% (-3.0pp)` vs `AB 62.7% (-19.3pp)`, `+2.0pp` vs `OL 76.3%`, `+2.3pp` vs `GO 76.0%`; strict `52.0% -> 76.3%` reflected `format_compliant 55% -> 97%`, `0%` intrusion] — while `P_z` over `UF` isolates `5.10× AUC_KL`, `TQA MC1 +1.33pp` [`p_1s=0.0019`], `30.9%` MMLU `cKL` cut, `format_compliant 97% vs 77%`, and `+1.1pp AVG_DISC_T4`); `EB-3 PARTIAL` (`ns` beats `o_lora` `3.17× / 1.65× / 1.84×` KL `p <= 0.002` & `+0.89pp` 3-suite relaxed mean [`MMLU +0.35pp`, `TQA +0.33pp`, `GSM8K-rel +2.00pp`; immutable JSON logs strict `+10.45pp` from `format_compliant 97% vs 62.7%`]; `o_lora` slightly lower `TQA cKL` `1.181 vs 1.212`); **`EB-4 PASS`** (`99.26%` diagonal NLL plasticity: `T1 99.24%`, `T2 100.08%`, `T3 98.89%`, `T4 98.84%`).

### 4.7 Cross-Backend Numerics, `7/14` Overlap & Hardware Timing Reference

- **MLX vs CUDA `gen-0` Baseline Offset:** Dense BF16 greedy decoding on `DeepSeek-Prover-V1.5-SFT` produces `250/960` on Apple Silicon MLX (`217 + 33`) vs `256/960` on NVIDIA CUDA/vLLM (`218 + 38`, paired `p = 0.1460`), and within-CUDA `gen-0` exhibits benign `+3/-3` vLLM batching swaps on MiniF2F (`0/0` OOD & MATH500). Consequently, `7 / 14` of `mlx_full_seed42`'s certified `M0` (`Gen-1`) wins overlapped CUDA `gen-0` greedy. All causal `NullSpace-LoRA` comparisons are strictly same-backend, same-seed.
- **Measured vs Estimated Hardware Timing:**
  - Lean RLVR (5 milestones): RTX 5090 32 GB `1.87–2.45h` end-to-end (`1.75–2.33h` `M0..M4`, `17–22 GiB` VRAM, **measured**); Apple M5 Max 128 GB `7.91–8.01h` end-to-end (`7.09–7.14h` `M0..M4`, `17–29 GiB` unified, **measured**); NVIDIA A100 `~2.5–3.5h` (**est.**); NVIDIA L4 `~5–7h` (**est.**); `~25–28 GiB` disk.
  - Exp 2 SFT (`Qwen2.5-7B-Instruct`, RTX 5090): As-run full 3-seed + Pareto `2.14h` (`7,715s` incl. blinded `96->128` restart; `1.87h` steady-state, `~34–35m`/seed at 128 steps, `17.88 GiB` peak run VRAM, **measured**); refactored batched `benchmarks/sft_multiseed.py` `--smoke` **`161.7s–170.5s` (`~2.7–2.8m`, measured, peak `18.65 GiB`, `4.26×–4.56×` TQA speedup)**, `--fast --no-gsm8k-gen` `~15m` (**est.**) / `--fast` `~24m` (**est.**), full 3-seed + Pareto `~1.3h` (**est.**).
  - Exp A External Baselines (`benchmarks/baselines_sft.py`, RTX 5090): `--smoke` **`66.4s`** (`18.80 GiB`, **measured**); full blinded sweeps + 3-seed Latin square + `2` `s42` `A+B` controls **`1.99h` (`7,170s`, `19.92 GiB`, `20.50 GiB` w/ `kl_penalty_ab`, measured)**.
  - Exp B 4-Task Continual Chain (`benchmarks/continual_4task.py`, RTX 5090): `--smoke` **`110.6s`** (`17.07 GiB` / `16.96 GiB`, **measured**); full 60 segments + `T0..T4` + `15/15` `MBPP+(100)` + authentic `O-LoRA` **`5.38h` (`19,375s`, `22.86 GiB`, measured; pass `--micro-batch-size 1` on 24 GB L4, where physical VRAM is `22.49 GiB` / `~22.03 GiB` usable)**.

---

## 5. Analysis, Intended Use & Limitations

### 5.1 Why Non-CoT MiniF2F Stayed Flat While ProofNet# Improved & Open Directions

1. **Direct Non-CoT Greedy vs `pass@8` Headroom on MiniF2F:** `DeepSeek-Prover-V1.5-SFT` starts at `~44.5%` greedy MiniF2F (`57%` `pass@8` on `n = 128`), and 5 short online direct-tactic milestones did not unlock multi-step greedy MiniF2F leaps without long-horizon chain-of-thought reasoning or search.
2. **Consistent Unseen ProofNet# Transfer:** Every single run (`5 / 5`) improved on unseen undergraduate ProofNet# (`+7`, `+6`, `+2`, `+5`, `+3`), driven by undergraduate Mathlib seed breakthroughs — **`Herald` (`925 / 2,277`, `40.6%`)** and **`Mathematics in Lean` (`651 / 2,277`, `28.6%`)** together accounted for **`1,576 / 2,277 = 69.2%`** of all harvested training proofs — alongside `67%–72%` OOD loop-collapse suppression on `3/3` `NullSpace-LoRA` runs.
3. **Open Directions:** Applying standalone `NullSpace-LoRA` to (a) multi-seed reasoning/CoT RLVR provers (`8K` context), (b) co-evolving theorem proposers (`STP`/`AZR`) beyond fixed statement seeds, and (c) longer-horizon continual SFT / multi-task RLHF pipelines beyond 512 steps (including periodic `P_z` refresh comparisons and on-policy/chat replay controls).

### 5.2 Hardware Requirements, Intended Use & Out-of-Scope

- **Hardware Requirements:** Native dense BF16 hardware with `>= 24 GB` VRAM / unified memory (NVIDIA RTX 5090, A100, H100, L4 [pass `--micro-batch-size 1` for Exp B on 24 GB L4]; Apple Silicon M-series with `>= 64 GB` unified memory, using `--lean-workers 2` on 64 GB Macs). Non-BF16 GPUs such as Google Colab T4 (`14.56 GB`, SM75) are intentionally refused fail-closed.
- **Intended Use:** Reproducible academic and open-source research on LoRA null-space KL-drift limiting (`NullSpace-LoRA`), continual online RLVR in Lean 4, continual SFT retention, and fail-closed formal proof auditing.
- **Out-of-Scope:** General-purpose conversational chat, safety-critical software verification, medical/legal/financial advice, or any use prohibited by Attachment A of [`LICENSES/DEEPSEEK-MODEL-LICENSE.txt`](LICENSES/DEEPSEEK-MODEL-LICENSE.txt).

---

## 6. Frozen Cryptographic Artifact & Provenance Stamps

| Artifact / Stamp | Verified 64-Hex SHA-256 / Exact Value |
|---|---|
| `release_tag` | `v1.1.0` (frozen computational engine `v1.3.4` / commit `95e5d2627f17933694f0e47caad2b9067065804d`, **0 bytes changed in `nullspace_lora/`**) |
| `hf_model_revision` (`DeepSeek-Prover-V1.5-SFT` / `Qwen2.5-7B-Instruct`) | `e9a6e6fbb67620d4e9c4944bc51ff7c435af12da` / `a09a35458c702b33eeacc393d103063234e8bc28` |
| `lean_version` | `leanprover/lean4:v4.36.0` |
| `nullspace-lora-data-v1.0.tar.gz` (`6.19 MiB`, `v1.0.0`, 0644 deterministic) | `d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5` |
| `nullspace-lora-adapters-mlx-v1.0.tar.gz` (`1.005 GiB`, `v1.0.0`, 5 minimal MLX adapters) | `3a186845339bbac4b028f57ea93df2c639b28168319023bc071d81a950d29fc2` |
| `nullspace-lora-adapters-cuda-v1.0.tar.gz` (`0.502 GiB`, `v1.0.0`, 4 minimal CUDA adapters) | `b781603cd92bf67c60fd6fc9b4f53c7396711c97fdef92339958a4653c73290e` |
| `frozen-engine-95e5d26.tar.gz` (`73.0 KiB`, `v1.0.0`, 13 original `95e5d26` engine files) | `cb98b4d050c003981cc68c4d1ce62052ad27af4082491d729b9547bdec880d07` |
| `nullspace-lora-v1.1.0-adapters-cuda-seed137-no-arm-f.tar.gz` (`264.0 MiB`, `v1.1.0`, 2 minimal CUDA `no_arm_f` adapters + licenses) | `bb9a65e76601feaad95cc089c38a6d6dabbd13d6c3b022dcdb55824886319512` |
| `nullspace-lora-v1.1.0-sft-as-run-provenance.tar.gz` (`589.3 KiB`, `v1.1.0`, verbatim Exp 2 scripts + pins + raw 2.08 MiB JSON) | `ee7b73a217a88f8c2f3568c0e21232eae98e34cd5440779bf99691f4a77b87e3` |
| `seed_sha256` (`arena_seed_v1.jsonl`) | `3725e92d9150a65709233e6cd034a8a24a1cef3dc2b64b2e7eea3325dcb1bfa2` |
| `seed_manifest_sha256` (`arena_seed_v1_manifest.json`) | `194252f271d9e75f33d1ed7ac1542c32608bb78e2589795571f89aa6e9053d0e` |
| `holdout_manifest_sha256` (`holdout_manifest_v1.json`) | `4664c771b341cfbdbc2b94026a6e1cc5533d7b4bb2675505a72ab1f4cdf51584` |
| `anchor_sha256` (`pure_nl_anchors_v1.jsonl`) | `99ccd8d3fd4b26a10bbfe394701887e4e9b4d2db3517f397d64e110f48d0d766` |
| `sft_multiseed_qwen25_7b.json` committed compact (`1,023.4 KiB`) / raw / `data_bundle.json` / as-run script SHAs | `b584ca63ee1d795173adb1b815d352277ab03072de80301eaafda6dd91a445a0` / `e597998721edd621a6a4d877181907a9b0d0b095f7219cd9737a50618ceed71e` / `dcc9c56e65e1a6c9ffd5e7dc16a352bb59c94ca767b35b41a48b5ac340e1464b` / `272bdd1f476af7e4bb487d8561b09e500e6f0a1d47f652aac5e3d1f0f9c21d8e` |
| `sft_baselines_qwen25_7b.json` (`115.3 KiB`) / `continual_4task_qwen25_7b.json` (`419.4 KiB`) SHAs | `391c8fe9c1c5c10776e9fc26a41e68585193355a21bfcc0c6a99abbbc0e0f0bd` / `40760959256e9b8d35c9816de34b2a818d452bac67bb93d68d1255fdae599ea0` (`mbppplus_id_sha16 = e6eb970d89ea0278`) |
| `mlx_full_seed42` `config_sha256` / `arm_f_pz_sha256` | `4e2075c5c1b77493f1fc3b78fe29c507ab275f6ba544b8ab59a73c56e88d2e12` / `ad440c7bafd267dc5276b6bfad639ab6541fb2178a90868019571f91bd5e4eaf` |
| `mlx_full_seed42` `active` (`gen_001`) / `training` (`M4`) adapter SHA | `7748d3ae0bdfec884e34524d7c898d250151663650f227018a4da419c8e0c20d` / `88efdcfbfd906f599261c12f972e0b1b3777ef3bc0131c06961663f227f86d8a` |
| `mlx_no_arm_f_seed42` `config_sha256` / `training` (`M4`) adapter SHA | `1d28c2713afa24316bf0f369817270cb34c2f0c9be3272bd294384941b3cf2e8` / `f54ae3cab4b7544fda2a3d399f23ec637aaa71ee78c5792e2628fc8a6982640d` |
| `cuda_full_seed137` `config_sha256` / `arm_f_pz_sha256` | `bb11b37f190b8022eda080d151909388e55af2e5153d602f84349f8827207c67` / `097fcf455087456a635a83fc0f2b0de2de0856cff0ee6d14daa01c9ae733170e` |
| `cuda_full_seed137` `active` / `training` (`M4`) adapter SHA | `base` (`Gen-0`) / `bdeee290b5dd07a00d068ef14715218b2858f2ac6782b42119ea56ffb0d48b54` |
| `cuda_no_arm_f_seed137` `config_sha256` / `training` (`M4`) adapter SHA | `ba8c4f9e2778ed281e4f949c3f11d7f6fc06688806288702f9090529df4a051b` / `601e842f5bfca3cc7d123319c5f112315a4577e905e22824ee74af95561b1692` |
| `cuda_dft_sft_seed42` `config_sha256` / `arm_f_pz_sha256` | `94e6aa88edde7720b9c51457632fb294d911d1af538b787922074a550332255f` / `c91d5840bbda2222505856cd8980da5b3da73d6487d430e1193c7ed487b176be` |
| `cuda_dft_sft_seed42` `active` / `training` (`M4`) adapter SHA | `base` (`Gen-0`) / `9ed0a14eddfbe042af8ee19dcc41d318a8244abbcd58873f54c1623e9146199e` |
