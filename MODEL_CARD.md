# NullSpace-LoRA v1.0.0 Model Card

**179-LOC Drop-In LoRA Null-Space KL-Drift Limiter (PyTorch/PEFT & Apple MLX), Validated in a `< 4K`-LOC Single-Machine Continual Online RLVR Harness in Lean 4.36.0 (Release `v1.0.0`, Frozen Engine `v1.3.4 / 95e5d26`)**

*Historical provenance: `NullSpace-LoRA` was originally evaluated as ablation arm `Arm-F` inside the pre-rename `arena_core` `v1.3.4` (`95e5d26`) RLVR harness. [`nullspace_lora/arm_f.py`](nullspace_lora/arm_f.py) is 100% byte-identical (`0d48ca8d…`), the remaining 11 computational/config/checksum files are byte-reversible to `95e5d26` ([`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)), and all 26 machine-readable files in [`results/`](results/README.md) retain their original `no_arm_f` / `arm_f_pz_gen0.safetensors` / `.arena_cache/arena_core/` identifiers verbatim for cryptographic integrity.*

---

## 1. Model Details & Lineage

| Field | Value |
|---|---|
| **Release & Frozen Engine** | `NullSpace-LoRA v1.0.0` (frozen computational engine `v1.3.4` / commit `95e5d2627f17933694f0e47caad2b9067065804d`, `3,991 / 4,000` LOC across `10` modules locked in [`CODE_SHA256SUMS.txt`](CODE_SHA256SUMS.txt) and byte-bijection-verified against [`CODE_SHA256SUMS.95e5d26.txt`](CODE_SHA256SUMS.95e5d26.txt)) |
| **Base Checkpoint** | `deepseek-ai/DeepSeek-Prover-V1.5-SFT` (7B dense transformer, dense BF16, pinned HF revision `e9a6e6fbb67620d4e9c4944bc51ff7c435af12da`) |
| **Adapter Architecture** | Unmerged FP32 LoRA (`r = 32`, `LoRI-D` frozen `A_0`, trainable `B`) across `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (`210` adapted modules) |
| **Retention Mechanism** | `V_x`-free `NullSpace-LoRA` (`arm_f.py`) `col_norm_v1` bottleneck null-space projector `P_z` (`32 × 32`, `max_block_frac = 0.375`, `energy_keep = 0.80`, `min_null_dims = 8`), calibrated once at `gen-0` (`5–8s`) over `pure_nl_anchors_v1[0:64]` (`arm_f_k_x = 64`), SHA-256-bound to frozen `A_0` (`arm_f_pz_gen0.safetensors`, `~880 KB`) |
| **Precision Contract** | Native Dense BF16 base + Unmerged FP32 LoRA throughout rollout, training, and evaluation (**zero 4-bit quantization**; **zero per-milestone `merge_and_unload()`** to prevent BF16 ULP erasure) |
| **Formal Kernel** | Lean 4 `v4.36.0` + Mathlib 4 `v4.36.0` + `leanprover-community/repl` `v4.36.0` (`maxHeartbeats 200000`, `autoImplicit false`, declaration-anchored `#print axioms`) |
| **Code License** | MIT ([`LICENSE`](LICENSE)) |
| **Weights & Upstream Terms** | Derived LoRA adapters are additionally governed by the **DeepSeek Model License** (including Attachment A Use Restrictions, [`LICENSES/DEEPSEEK-MODEL-LICENSE.txt`](LICENSES/DEEPSEEK-MODEL-LICENSE.txt)) and upstream dataset licenses ([`LICENSES/APACHE-2.0.txt`](LICENSES/APACHE-2.0.txt), [`NOTICE`](NOTICE)) |

### Cumulative Null-Space Invariant

At `gen-0`, `NullSpace-LoRA` materializes one immutable basis adapter (`gen_000_basis_adapter`, with frozen `A_0` and `B_0 = 0`) and one `< 1 MB` `col_norm_v1` projector `P_z` per adapted linear layer (`arm_f_pz_gen0.safetensors`). Because `A_0` never changes and every optimizer step projects `g_B <- g_B @ P_z` before clipping and `B <- B_0 + (B - B_0) @ P_z` after AdamW (`weight_decay = 0.0`, `0` recalibrations), cumulative orthogonality `B_g Q_k^(0) == 0` holds across the entire continual trajectory (`M0..M4`).

---

## 2. Training Method (1-Primitive Blind Continual Online RLVR)

- **Pre-Registered Milestone Schedule (`max_rounds: 5`):** Runs **`5` pre-registered blind observer milestones (`M0..M4`)**, each executing **`5` consecutive online 1-epoch `Dr.GRPO` micro-iterations** (`mine_prompts_per_round: 320` = `5 × 64` prompts, with `128` cold-start prompts on `M0.u0` to seed the frontier; `mine_k_samples: 8`, `lr: 6.0e-5`, cosine floor `min_lr_ratio = 0.50`, `max_new_tokens: 1536`, and adaptive `15 GiB` 1× KV-capped `bs <= 20` on Mac M5 Max MLX). Certified promotions are recorded strictly when `comb_e >= 6.0` AND `gen0_comb_e >= 6.0` (plus retention and anti-collapse checks), without ever rolling back continual weights.
- **Online `Dr.GRPO` Objective:**
  - Group-centered advantages `A_i = r_i - mean(r)` over `K = 8` Lean-4.36-verified binary rewards `r_i ∈ {0, 1}`.
  - **DAPO asymmetric clipping:** `[0.8, 1.28]`.
  - **Symmetric `k2` KL penalty:** `0.5 * (log_ratio)^2` (`beta = 0.01`, log-ratio clamped to `[-4, 4]`), plus a per-micro-iter KL circuit breaker (`mean_kl > 0.50` or `end_kl > 0.65` **skips advancing** `cur_ad`, with `reverted_prev = False`; only `rollout_bad` reverts to the prior micro-iter, `0 / 100` across all 4 runs).
  - **Symmetric upper-tail token denominator:** `pass: max(64, n)` and `fail: max(128, n)` with guarded `fail_eos_mask`.
- **Zero External Teachers (`seed_proof_bytes == 0`):** The seed corpus (`arena_seed_v1.jsonl`, `4,728` Lean-4.36-verified theorem statements from 6 Apache-2.0 datasets, pinned in [`nullspace_lora/SHA256SUMS.txt`](nullspace_lora/SHA256SUMS.txt)) contains zero target theorem proof bytes. *Transparency disclosure:* `6 / 4,728` (`0.13%`) NuminaMath-LEAN headers retain short auxiliary helper declarations required in the file preamble for the target theorem statement itself to elaborate. Every training proof is generated by the model's own lineage, verified by Lean `4.36.0`, checked for forbidden ATP tactics and safe standard axioms, and appended to a SHA-256 hash-chained `provenance.jsonl` log.
- **Zero Holdout-Peeking Rollback:** Holdout suites are strictly read-only evaluation instruments measured at `gen-0` and `M0..M4`. Earlier holdout-triggered Routed MRPD prototypes were retired because holdout-guided branching/rollback violates Ville's optional-stopping guarantee under `H_0`.
- **Ablation Arms (Identical GRPO Micro-Iter Prompt Ordering per Seed):**
  - `full`: Blind continual online `Dr.GRPO` + `NullSpace-LoRA P_z` (frozen `A_0`).
  - `no_arm_f`: Identical continual online `Dr.GRPO` schedule, seeds, and frozen `A_0`, without `NullSpace-LoRA P_z` (unconstrained LoRA).
  - `dft_sft`: Adds floored tempered DFT-SFT (`ProofBank`) before the identical 5 online `Dr.GRPO` micro-iters (`grpo_ref` anchored post-SFT; skipped on `M0` when `ProofBank` is empty) + `NullSpace-LoRA P_z`.

---

## 3. Evaluation Protocol & Cryptographic Audit

All formal and non-formal benchmarks in `holdout_manifest_v1.json` are excluded from `arena_seed_v1.jsonl` via structural hash + 13-gram shingle decontamination across `55` indexed holdout suites (`85,352` rows).

| Suite | Size | Role | Metrics |
|---|---:|---|---|
| **MiniF2F** | 488 | In-distribution formal olympiad/high-school benchmark | Greedy `pass@1`, subset `pass@8` (`n = 128`), paired McNemar `n10/n01` |
| **Pooled OOD ex-FIMO** | 472 | Unseen undergraduate & abstract algebra transfer (**ProofNet# `332` + FATE-M `140`**) | Greedy `pass@1`, stratified `pass@8` (`n = 101`), paired McNemar `n10/n01` |
| **FIMO-Easy** | 123 | Ultra-hard answer-discovery diagnostic (start vs. final report only) | Greedy `pass@1` at `gen-0` and `M4` |
| **HF-MATH500** | 500 | General natural-language math retention | Greedy boxed exact/symbolic accuracy + 95% Wilson LCB |
| **Held-Out Pure-NL Anchors** | 64 | Continuous non-formal distribution drift (`pure_nl_anchors_v1[64:128]`, disjoint from `[0:64]` calibration) | Continuous `anchor_kl_vs_gen0`, `anchor_nll_delta`, and `per_anchor_kl` |

- **Certified-Only Proof Export:** [`results/mlx_full_seed42/new_holdout_wins.jsonl`](results/mlx_full_seed42/new_holdout_wins.jsonl) exports newly solved holdout theorems and their Lean-verified proof bodies strictly on certified promotions (`14` rows on `mlx_full_seed42` `M0` -> `Gen-1`).
- **Independent Verification:** [`scripts/verify_results.py`](scripts/verify_results.py) verifies [`results/`](results/README.md) read-only in Tier-1 (`13/13` `CODE_SHA256SUMS.txt`, raw `95e5d26` bit-identity on `arm_f.py` and `SHA256SUMS.txt`, `12/12` 5-pair byte-bijection proof against `CODE_SHA256SUMS.95e5d26.txt`, all `1,792` provenance hash chains, `arm_f_pz_gen0.safetensors` SHAs, [`results/shootout_4model_v134.json`](results/shootout_4model_v134.json), [`results/cross_dist_probe_v134.json`](results/cross_dist_probe_v134.json), and exact Ville McNemar math) and in Tier-2 (`--with-adapters <dir>`, running `nullspace_lora.loop.audit_run_dir` in an isolated temporary directory).

---

## 4. Complete Audited 4-Run Trajectories (`git_sha = 95e5d26`, ALL `4/4` `audit ok`)

*Timing note: Section headings report **end-to-end wall clock** (from `gen-0` start to `M4` completion, including the unmodified `gen-0` baseline evaluation) alongside the exact **sum of `M0..M4` milestone `wall_sec`** recorded in `ledger.jsonl` (`7.14h` vs `7.09h` on M5 Max = `+0.74%` milestone overhead; `8.01h` vs `7.91h` end-to-end = `+1.23%`, `28,826s` vs `28,475s`, incl. `159s` unmodified `gen-0` variance + `5s` `P_z` calibration).*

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

### 4.4 [`results/cuda_dft_sft_seed42/`](results/cuda_dft_sft_seed42/audit_report.snapshot.json) (NVIDIA RTX 5090 32 GB, Dense BF16 CUDA + vLLM, `1.93h` end-to-end / `1.81h` `M0..M4`, `Gen-0`)

| Milestone | Certified Gen | MiniF2F (`/488`, `pass@8`) | Pooled OOD (`/472`: ProofNet# / FATE-M, `pass@8`) | FIMO (`/123`) | vs Incumbent / `gen-0` (`n10/n01`, `e`, `1-Sided p`) | `HF-MATH500` (`/500`, LCB) | Anchor KL (nats) / NLL Δ | KL Skips (`max_kl`) | Loops (MF / OOD) |
|---|:---:|---|---|---:|---|---|---:|---:|---:|
| `gen-0` | `0` | `218` (`55.47%`) | `38` (`26` / `12`, `9.90%`) | `0` | — | `277` (`0.5102`) | `0.000000` (`+0.0000`) | — | `10` / `18` |
| `M0` | `0` | `218` (`55.47%`) | `39` (`25` / `14`, `12.87%`) | — | `+6/-5`, `e=0.67`, `p=0.5000` | `280` (`0.5162`) | `0.003528` (`+0.0010`) | `0/5` (`1.60`) | `9` / `10` |
| `M1` | `0` | `216` (`53.12%`) | `35` (`26` / `9`, `11.88%`) | — | `+8/-13`, `e=0.12`, `p=0.9054` | `278` (`0.5122`) | `0.004504` (`+0.0033`) | `0/5` (`1.68`) | `10` / `7` |
| `M2` | `0` | `214` (`54.69%`) | `35` (`27` / `8`, `11.88%`) | — | `+8/-15`, `e=0.08`, `p=0.9534` | `277` (`0.5102`) | `0.004722` (`+0.0103`) | `0/5` (`1.33`) | `11` / `9` |
| `M3` | `0` | `217` (`53.91%`) | `37` (`28` / `9`, `13.86%`) | — | `+16/-18`, `e=0.16`, `p=0.6962` | `289` (`0.5343`) | `0.005546` (`+0.0158`) | `0/5` (`1.01`) | `5` / `5` |
| `M4` | `0` | `218` (`53.91%`) | `38` (`29` / `9`, `13.86%`) | `0` | `+18/-18`, `e=0.22`, `p=0.5660` | `288` (`0.5323`) | **`0.006442`** (`+0.0207`) | `0/5` (`1.33`) | `8` / `5` |

### 4.5 Anti-Collapse, KL-Breaker Stability & Cross-Distribution Retention Summary

- **OOD Loop-Collapse Elimination:** All 4 runs cut Pooled OOD greedy loop collapses by **`62%–72%`** (`21->7`, `21->8`, `18->5`, `18->5`) without bloating MiniF2F/OOD token lengths or collapsing `pass@8`.
- **KL Circuit-Breaker Stability:** Without `NullSpace-LoRA`, `no_arm_f` triggered the `mean_kl > 0.50` or `end_kl > 0.65` skip guard on **`9 / 25`** micro-iters (**`8 / 10`** in `M3–M4`, peaking at `max_kl = 4.02` in `M3` and `3.27` in `M4`; `16 / 25` updates accepted vs `24 / 25` for `full`), versus **`1 / 25`** on `mlx_full_seed42`, `3 / 25` on `cuda_full_seed137`, and `0 / 25` on `cuda_dft_sft_seed42`.
- **Cross-Distribution Retention (`M4`, [`results/cross_dist_probe_v134.json`](results/cross_dist_probe_v134.json)):** On the single paired MLX seed-42 adapter pair (`p = 2^-64 = 5.42e-20` within-run sign floor per 64-prompt probe), `NullSpace-LoRA` reduced KL vs `no_arm_f` by **`6.03×`** on disjoint Numina `[64:128]` (`64/64`, `t=7.58`, median `3.80×`), **`4.42×`** on independent `HF-MATH500[:64]` (`64/64`, `t=8.93`, median `4.03×`), and **`7.62×`** on strictly non-math Python stdlib documentation prose (`64/64`, `t=7.76`, median `5.51×`). On discrete `HF-MATH500`, `no_arm_f`'s `+12` shift (`281 -> 293`) is non-significant paired greedy churn (`+28/-16`, `p_2s = 0.0961`, Bonferroni `p_adj = 0.48`) while accepting only `16/25` updates.

### 4.6 Cross-Backend Numerics, `7/14` Overlap & Hardware Timing Reference

- **MLX vs CUDA `gen-0` Baseline Offset:** Dense BF16 greedy decoding on `DeepSeek-Prover-V1.5-SFT` produces `250/960` on Apple Silicon MLX (`217 + 33`) vs `256/960` on NVIDIA CUDA/vLLM (`218 + 38`, paired `p = 0.1460`), due to floating-point kernel accumulation differences between Metal and FlashAttention/vLLM. Consequently, **`7 / 14`** of `mlx_full_seed42`'s certified `M0` (`Gen-1`) wins overlapped CUDA `gen-0` greedy (`3/4` MiniF2F, `1/5` ProofNet#, `3/5` FATE-M); of the remaining `7`, `2` (`Dummit-Foote|exercise_7_1_11`, `fatem_67`) were solved in `gen-0 pass@8` on both backends and `5` fell outside the `pass@8` evaluation subset. All causal `NullSpace-LoRA` comparisons are strictly same-backend, same-seed.
- **Measured vs Estimated Hardware Timing:** RTX 5090 32 GB: `1.93–2.45h` end-to-end (`1.81–2.33h` `M0..M4`, **measured**); Apple M5 Max 128 GB: `7.91–8.01h` end-to-end (`7.09–7.14h` `M0..M4`, **measured**); NVIDIA A100 40–80 GB: `~2.5–3.5h` (**est.**); NVIDIA L4 24 GB: `~5–7h` (**est.**). Total disk footprint: `~25–28 GiB` (`~11 GiB` Lean 4.36 + Mathlib + `~14 GiB` HF base weights).

---

## 5. Analysis, Intended Use & Limitations

### 5.1 Why Non-CoT MiniF2F Stayed Flat While ProofNet# Improved & Open Directions

1. **Direct Non-CoT Greedy vs `pass@8` Headroom on MiniF2F:** `DeepSeek-Prover-V1.5-SFT` starts at `~44.5%` greedy MiniF2F (`57%` `pass@8` on `n = 128`), and 5 short online direct-tactic milestones did not unlock multi-step greedy MiniF2F leaps without long-horizon chain-of-thought reasoning or search.
2. **Consistent Unseen ProofNet# Transfer:** Every single run (`4 / 4`) improved on unseen undergraduate ProofNet# (`+7`, `+6`, `+2`, `+3`), driven by undergraduate Mathlib seed breakthroughs — **`Herald` (`724 / 1,792`, `40.4%`)** and **`Mathematics in Lean` (`515 / 1,792`, `28.7%`)** together accounted for **`69.1%`** of all harvested training proofs — alongside `62%–72%` OOD loop-collapse suppression.
3. **Open Directions:** Applying standalone `NullSpace-LoRA` to (a) multi-seed reasoning/CoT RLVR provers (`8K` context), (b) co-evolving theorem proposers (`STP`/`AZR`) beyond fixed statement seeds, and (c) multi-domain continual SFT/RLHF tasks beyond mathematics.

### 5.2 Hardware Requirements, Intended Use & Out-of-Scope

- **Hardware Requirements:** Native dense BF16 hardware with `>= 24 GB` VRAM / unified memory (NVIDIA RTX 5090, A100, H100, L4; Apple Silicon M-series with `>= 64 GB` unified memory, using `--lean-workers 2` on 64 GB Macs). Non-BF16 GPUs such as Google Colab T4 (`14.56 GB`, SM75) are intentionally refused fail-closed.
- **Intended Use:** Reproducible academic and open-source research on LoRA null-space KL-drift limiting (`NullSpace-LoRA`), continual online RLVR in Lean 4, and fail-closed formal proof auditing.
- **Out-of-Scope:** General-purpose conversational chat, safety-critical software verification, medical/legal/financial advice, or any use prohibited by Attachment A of [`LICENSES/DEEPSEEK-MODEL-LICENSE.txt`](LICENSES/DEEPSEEK-MODEL-LICENSE.txt).

---

## 6. Frozen Cryptographic Artifact & Provenance Stamps

| Artifact / Stamp | Verified 64-Hex SHA-256 / Exact Value |
|---|---|
| `release_tag` | `v1.0.0` (frozen engine `v1.3.4` / commit `95e5d2627f17933694f0e47caad2b9067065804d`) |
| `hf_model_revision` | `e9a6e6fbb67620d4e9c4944bc51ff7c435af12da` |
| `lean_version` | `leanprover/lean4:v4.36.0` |
| `nullspace-lora-data-v1.0.tar.gz` (`6.19 MiB`, 0644 deterministic, bit-identical to `95e5d26`) | `d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5` |
| `nullspace-lora-adapters-mlx-v1.0.tar.gz` (`1.005 GiB`, 5 minimal MLX adapters + licenses) | `3a186845339bbac4b028f57ea93df2c639b28168319023bc071d81a950d29fc2` |
| `nullspace-lora-adapters-cuda-v1.0.tar.gz` (`0.502 GiB`, 4 minimal CUDA adapters + licenses) | `b781603cd92bf67c60fd6fc9b4f53c7396711c97fdef92339958a4653c73290e` |
| `frozen-engine-95e5d26.tar.gz` (`73.0 KiB`, 13 original `95e5d26` engine files + `CODE_SHA256SUMS.txt`) | `cb98b4d050c003981cc68c4d1ce62052ad27af4082491d729b9547bdec880d07` |
| `seed_sha256` (`arena_seed_v1.jsonl`) | `3725e92d9150a65709233e6cd034a8a24a1cef3dc2b64b2e7eea3325dcb1bfa2` |
| `seed_manifest_sha256` (`arena_seed_v1_manifest.json`) | `194252f271d9e75f33d1ed7ac1542c32608bb78e2589795571f89aa6e9053d0e` |
| `holdout_manifest_sha256` (`holdout_manifest_v1.json`) | `4664c771b341cfbdbc2b94026a6e1cc5533d7b4bb2675505a72ab1f4cdf51584` |
| `anchor_sha256` (`pure_nl_anchors_v1.jsonl`) | `99ccd8d3fd4b26a10bbfe394701887e4e9b4d2db3517f397d64e110f48d0d766` |
| `mlx_full_seed42` `config_sha256` | `4e2075c5c1b77493f1fc3b78fe29c507ab275f6ba544b8ab59a73c56e88d2e12` |
| `mlx_full_seed42` `arm_f_pz_sha256` | `ad440c7bafd267dc5276b6bfad639ab6541fb2178a90868019571f91bd5e4eaf` |
| `mlx_full_seed42` `active` (`gen_001`) / `training` (`M4`) adapter SHA | `7748d3ae0bdfec884e34524d7c898d250151663650f227018a4da419c8e0c20d` / `88efdcfbfd906f599261c12f972e0b1b3777ef3bc0131c06961663f227f86d8a` |
| `mlx_no_arm_f_seed42` `config_sha256` | `1d28c2713afa24316bf0f369817270cb34c2f0c9be3272bd294384941b3cf2e8` |
| `mlx_no_arm_f_seed42` `arm_f_pz_sha256` | `none` (`no_arm_f` ablation) |
| `mlx_no_arm_f_seed42` `active` / `training` (`M4`) adapter SHA | `base` (`Gen-0`) / `f54ae3cab4b7544fda2a3d399f23ec637aaa71ee78c5792e2628fc8a6982640d` |
| `cuda_full_seed137` `config_sha256` | `bb11b37f190b8022eda080d151909388e55af2e5153d602f84349f8827207c67` |
| `cuda_full_seed137` `arm_f_pz_sha256` | `097fcf455087456a635a83fc0f2b0de2de0856cff0ee6d14daa01c9ae733170e` |
| `cuda_full_seed137` `active` / `training` (`M4`) adapter SHA | `base` (`Gen-0`) / `bdeee290b5dd07a00d068ef14715218b2858f2ac6782b42119ea56ffb0d48b54` |
| `cuda_dft_sft_seed42` `config_sha256` | `94e6aa88edde7720b9c51457632fb294d911d1af538b787922074a550332255f` |
| `cuda_dft_sft_seed42` `arm_f_pz_sha256` | `c91d5840bbda2222505856cd8980da5b3da73d6487d430e1193c7ed487b176be` |
| `cuda_dft_sft_seed42` `active` / `training` (`M4`) adapter SHA | `base` (`Gen-0`) / `9ed0a14eddfbe042af8ee19dcc41d318a8244abbcd58873f54c1623e9146199e` |
