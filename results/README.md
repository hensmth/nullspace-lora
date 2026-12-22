# Audited Experimental Results (`v1.1.0`, Frozen Engine `95e5d26`)

This directory contains the complete, path-normalized, cryptographically auditable artifacts from all **five** frozen-engine (`95e5d26`) Lean `4.36.0` RLVR runs (**`2,277`** hash-chained Lean `4.36.0` proofs), both `M4` cross-distribution drift probes (Apple MLX seed `42` and NVIDIA CUDA seed `137`), the consolidated `[:128]` 4-model cold-start shootout, the lossless 3-seed `Qwen/Qwen2.5-7B-Instruct` SQL SFT & Seed-42 LR-Pareto benchmark JSON (Exp 2), the 3-seed external retention baselines JSON (Exp A), and the 512-step 4-task continual chain + 3-seed `MBPP+(100)` JSON (Exp B).

*Historical provenance: `NullSpace-LoRA` was originally evaluated as ablation arm `Arm-F` inside the pre-rename `arena_core` `v1.3.4` (`95e5d26`) RLVR harness. All 13 files under `nullspace_lora/` remain **0 bytes changed** from `v1.0.0` (`arm_f.py` is 100% byte-identical `0d48ca8d…` to `95e5d26`; the remaining 11 computational/config/checksum files are byte-reversible to `95e5d26` via [`CODE_SHA256SUMS.95e5d26.txt`](../CODE_SHA256SUMS.95e5d26.txt)), and all RLVR files below retain their original `no_arm_f` / `arm_f_pz_gen0.safetensors` / `.arena_cache/arena_core/` identifiers verbatim for cryptographic integrity.*

## Contents

- [`mlx_full_seed42/`](mlx_full_seed42/audit_report.snapshot.json) — Primary `NullSpace-LoRA` continual online RLVR run (Apple M5 Max 128 GB, `Gen-1` certified at `M0`, `439` provenance proofs, `14` certified [`new_holdout_wins.jsonl`](mlx_full_seed42/new_holdout_wins.jsonl), `arm_f_pz_gen0.safetensors`).
- [`mlx_no_arm_f_seed42/`](mlx_no_arm_f_seed42/audit_report.snapshot.json) — Paired causal ablation without `NullSpace-LoRA P_z` (`no_arm_f`, Apple M5 Max 128 GB, identical seed `42` & frozen `A_0`, `467` provenance proofs).
- [`cuda_full_seed137/`](cuda_full_seed137/audit_report.snapshot.json) — Second seed on CUDA (NVIDIA RTX 5090 32 GB, seed `137`, `436` provenance proofs, `arm_f_pz_gen0.safetensors`).
- [`cuda_no_arm_f_seed137/`](cuda_no_arm_f_seed137/audit_report.snapshot.json) — Paired CUDA causal ablation without `NullSpace-LoRA P_z` (`no_arm_f`, NVIDIA RTX 5090 32 GB, identical seed `137` & frozen `A_0 = 80560ac0…`, `485` provenance proofs, `12/25` KL skips incl. `5/5` `M4` deadlock).
- [`cuda_dft_sft_seed42/`](cuda_dft_sft_seed42/audit_report.snapshot.json) — `DFT-SFT + Dr.GRPO` ablation on CUDA (NVIDIA RTX 5090 32 GB, seed `42`; skipped SFT on `M0` when `ProofBank` was empty, `450` provenance proofs, `arm_f_pz_gen0.safetensors`).
- [`shootout_4model_v134.json`](shootout_4model_v134.json) — Consolidated 4-model cold-start shootout on the exact `[:128]` slice.
- [`cross_dist_probe_v134.json`](cross_dist_probe_v134.json) — Read-only `M4` cross-distribution KL drift probe on Apple MLX seed `42` (`HF-MATH500[:64]` `4.42×`, `64/64`, median `4.03×`; `64` Python stdlib docs `7.62×`, `64/64`, median `5.51×`), reproducible via [`scripts/run_cross_dist_probe.py`](../scripts/run_cross_dist_probe.py).
- [`cross_dist_probe_cuda_seed137.json`](cross_dist_probe_cuda_seed137.json) — Read-only `M4` cross-distribution KL drift probe on NVIDIA CUDA seed `137` (`HF-MATH500[:64]` `3.14×`, `64/64`, median `2.39×`; `64` Python stdlib docs `5.83×`, `64/64`, median `4.07×`), reproducible via [`scripts/run_cross_dist_probe.py`](../scripts/run_cross_dist_probe.py).
- [`sft_multiseed_qwen25_7b.json`](sft_multiseed_qwen25_7b.json) — Option A lossless (`0.0 ULP`, `< 1.00 MiB`) 3-seed `Qwen/Qwen2.5-7B-Instruct` SQL SFT & Seed-42 LR-Pareto results (`seeds 42/137/2026`, `12` core arms + `6` Pareto arms, complete per-item arrays, `df=2` paired `t`, Holm-Bonferroni, MMLU base-correct vs base-wrong decomposition, and canonical verdicts), reproducible via [`benchmarks/sft_multiseed.py`](../benchmarks/sft_multiseed.py).
- [`sft_baselines_qwen25_7b.json`](sft_baselines_qwen25_7b.json) — Exp A 3-seed external retention baseline results (`115.3 KiB`, strict RFC-8259): blinded `s42` `β`/`λ` sweeps, pure 5-arm Latin square across `seeds 42/137/2026` (`uf_timing`, `nullspace_lora`, `anchor_replay_10pct`, `kl_penalty(β*=1.0)`, `ewc_diag_lora(λ*=0.05)`), exact `s42` Exp 2 parity bridge, `2` `s42` trainable-`A+B` controls, `S=3` (`df=2`) + `S=2` (`{137,2026}` diagnostic) stats, and closed-partition `EA-1..EA-4` verdicts, reproducible via [`benchmarks/baselines_sft.py`](../benchmarks/baselines_sft.py) (shipped SHA-256 `d316c0e7722c484954908dfe9651419f9dc064197604ab9b59608b022ac5e0fa`, bit-identical to as-run).
- [`continual_4task_qwen25_7b.json`](continual_4task_qwen25_7b.json) — Exp B 3-seed 4-task 512-step continual chain results (`419.4 KiB`, strict RFC-8259): `15`-split `0/105` collision-verified bundle (`SQL -> Python -> JSON-PII -> StrategyQA` + `mbppplus_100` `e6eb970d89ea0278`), `60/60` segments at locked `micro_bs=2`, `5` arms incl. authentic `o_lora` (`4×r=8, alpha=16, λ_orth=0.5`), continuous 512-step leakage histories, `15/15` + `T0` `MBPP+(100)` (`unshare_root` sandbox), and closed-partition `EB-1..EB-4` verdicts, reproducible via [`benchmarks/continual_4task.py`](../benchmarks/continual_4task.py) (as-run SHA-256 `3592885dd051d6c6e44f3c1b75d78da0250a81d08e3ebcf2c209034034b0a444` -> shipped `93a1d5964e089988ba19841bcad5bbeb05c9a884cb1179ac36fe6dbc9e029c0c`: stripped host-path example from an inline comment + L4 portability patches; zero math changes).

## Reading `audit_report.snapshot.json` vs `ledger.jsonl`

- `audit_report.snapshot.json` is the signed snapshot produced by `audit_run_dir` at run completion (committed under `.snapshot.json` so re-running native `nullspace-lora audit` into `.gitignore`d `audit_report.json` never dirties Git). Its `cumulative` block reports paired McNemar statistics between `gen-0` and the **last certified promotion** (`M0` `Gen-1` on `mlx_full_seed42`; `0/0` on runs that remained `Gen-0`).
- `ledger.jsonl` records every blind pre-registered milestone `M0..M4` continuously (including unpromoted `M4` metrics such as `mlx_full_seed42`'s `+15/-5`, `e = 9.41` vs `gen-0`).
- `provenance.jsonl`, `new_holdout_wins.jsonl`, and `arm_f_pz_gen0.safetensors` are committed **byte-for-byte untouched** from the audited runs. Only host-specific non-hashed paths in `frozen_config.yaml`, `gen_state.json`, `ledger.jsonl`, and `audit_report.snapshot.json` were normalized to `results/<slug>`.

## Release Binary Tarballs (Outside Git)

| Release / Asset | Size | SHA-256 |
|---|---:|---|
| `v1.0.0` · `nullspace-lora-data-v1.0.tar.gz` | `6.19 MiB` | `d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5` |
| `v1.0.0` · `nullspace-lora-adapters-mlx-v1.0.tar.gz` (`5` minimal MLX adapters + licenses) | `1.005 GiB` | `3a186845339bbac4b028f57ea93df2c639b28168319023bc071d81a950d29fc2` |
| `v1.0.0` · `nullspace-lora-adapters-cuda-v1.0.tar.gz` (`4` minimal CUDA adapters + licenses) | `0.502 GiB` | `b781603cd92bf67c60fd6fc9b4f53c7396711c97fdef92339958a4653c73290e` |
| `v1.0.0` · `frozen-engine-95e5d26.tar.gz` (`13` original `95e5d26` engine files + `CODE_SHA256SUMS.txt`) | `73.0 KiB` | `cb98b4d050c003981cc68c4d1ce62052ad27af4082491d729b9547bdec880d07` |
| `v1.1.0` · `nullspace-lora-v1.1.0-adapters-cuda-seed137-no-arm-f.tar.gz` (`2` minimal CUDA `no_arm_f` adapters + licenses) | `264.0 MiB` | `bb9a65e76601feaad95cc089c38a6d6dabbd13d6c3b022dcdb55824886319512` |
| `v1.1.0` · `nullspace-lora-v1.1.0-sft-as-run-provenance.tar.gz` (verbatim as-run Exp 2 scripts + pins + raw 2.08 MiB JSON) | `589.3 KiB` | `ee7b73a217a88f8c2f3568c0e21232eae98e34cd5440779bf99691f4a77b87e3` |

## Verifying Offline (Tier-1) & With Release Adapters (Tier-2)

```bash
# Tier-1 (default, offline, strictly read-only on results/, zero-torch/zero-scipy, ~1s):
# Verifies 13/13 CODE_SHA256SUMS, 12/12 95e5d26 byte-bijection, strict RFC-8259 JSON,
# 5/5 RLVR runs (2,277 provenance chains), arm_f_pz_gen0.safetensors SHAs, 14/14 holdout wins,
# shootout + dual MLX/CUDA cross-dist probes, lossless 3-seed SFT (Exp 2), External Baselines (Exp A),
# 4-Task 512-Step Continual Chain + 3-Seed MBPP+100 (Exp B), and Ville McNemar math.
uv run --no-sync python scripts/verify_results.py

# Tier-2 (complete 5/5 native `nullspace_lora.loop.audit_run_dir` across all 11 minimal LoRA adapters):
# First unpack nullspace-lora-data-v1.0.tar.gz via `NULLSPACE_LORA_SKIP_LEAN=1 bash scripts/reproduce.sh setup`,
# then unpack the adapter tarballs into temporary directories:
mkdir -p /tmp/unpacked_mlx /tmp/unpacked_cuda /tmp/unpacked_cuda_noaf
tar -xzf nullspace-lora-adapters-mlx-v1.0.tar.gz -C /tmp/unpacked_mlx
tar -xzf nullspace-lora-adapters-cuda-v1.0.tar.gz -C /tmp/unpacked_cuda
tar -xzf nullspace-lora-v1.1.0-adapters-cuda-seed137-no-arm-f.tar.gz -C /tmp/unpacked_cuda_noaf

uv run --no-sync python scripts/verify_results.py --require-data \
  --with-adapters /tmp/unpacked_mlx \
  --with-adapters /tmp/unpacked_cuda \
  --with-adapters /tmp/unpacked_cuda_noaf \
  --require-all-adapters
```
