# Audited Experimental Results (`v1.0.0`, Frozen Engine `95e5d26`)

This directory contains the complete, path-normalized, cryptographically auditable artifacts from all four frozen-engine (`95e5d26`) runs (`1,792` hash-chained Lean `4.36.0` proofs), plus the consolidated `[:128]` 4-model cold-start shootout and the `M4` cross-distribution drift probe.

*Historical provenance: `NullSpace-LoRA` was originally evaluated as ablation arm `Arm-F` inside the pre-rename `arena_core` `v1.3.4` (`95e5d26`) RLVR harness. [`nullspace_lora/arm_f.py`](../nullspace_lora/arm_f.py) is 100% byte-identical (`0d48ca8d…`), the remaining 11 computational/config/checksum files are byte-reversible to `95e5d26` ([`CODE_SHA256SUMS.95e5d26.txt`](../CODE_SHA256SUMS.95e5d26.txt)), and all 26 machine-readable files below retain their original `no_arm_f` / `arm_f_pz_gen0.safetensors` / `.arena_cache/arena_core/` identifiers verbatim for cryptographic integrity.*

## Contents

- [`mlx_full_seed42/`](mlx_full_seed42/audit_report.snapshot.json) — Primary `NullSpace-LoRA` continual online RLVR run (Apple M5 Max 128 GB, `Gen-1` certified at `M0`, `439` provenance proofs, `14` certified [`new_holdout_wins.jsonl`](mlx_full_seed42/new_holdout_wins.jsonl), `arm_f_pz_gen0.safetensors`).
- [`mlx_no_arm_f_seed42/`](mlx_no_arm_f_seed42/audit_report.snapshot.json) — Paired causal ablation without `NullSpace-LoRA P_z` (`no_arm_f`, Apple M5 Max 128 GB, identical seed `42` & frozen `A_0`, `467` provenance proofs).
- [`cuda_full_seed137/`](cuda_full_seed137/audit_report.snapshot.json) — Second seed on CUDA (NVIDIA RTX 5090 32 GB, no paired `no_arm_f` ablation, `436` provenance proofs, `arm_f_pz_gen0.safetensors`).
- [`cuda_dft_sft_seed42/`](cuda_dft_sft_seed42/audit_report.snapshot.json) — `DFT-SFT + Dr.GRPO` ablation on CUDA (NVIDIA RTX 5090 32 GB, seed `42`, no paired CUDA `full` seed-42 arm; skipped SFT on `M0` when `ProofBank` was empty, `450` provenance proofs, `arm_f_pz_gen0.safetensors`).
- [`shootout_4model_v134.json`](shootout_4model_v134.json) — Consolidated 4-model cold-start shootout on the exact `[:128]` slice.
- [`cross_dist_probe_v134.json`](cross_dist_probe_v134.json) — Read-only `M4` cross-distribution KL drift probe (`full` vs `no_arm_f`) across `HF-MATH500[:64]` (`4.42×`, `64/64`, median `4.03×`) and `64` non-math Python stdlib docstrings (`7.62×`, `64/64`, median `5.51×`), reproducible via [`scripts/run_cross_dist_probe.py`](../scripts/run_cross_dist_probe.py).

## Reading `audit_report.snapshot.json` vs `ledger.jsonl`

- `audit_report.snapshot.json` is the signed snapshot produced by `audit_run_dir` at run completion (committed under `.snapshot.json` so re-running native `nullspace-lora audit` into `.gitignore`d `audit_report.json` never dirties Git). Its `cumulative` block reports paired McNemar statistics between `gen-0` and the **last certified promotion** (`M0` `Gen-1` on `mlx_full_seed42`; `0/0` on runs that remained `Gen-0`).
- `ledger.jsonl` records every blind pre-registered milestone `M0..M4` continuously (including unpromoted `M4` metrics such as `mlx_full_seed42`'s `+15/-5`, `e = 9.41` vs `gen-0`).
- `provenance.jsonl`, `new_holdout_wins.jsonl`, and `arm_f_pz_gen0.safetensors` are committed **byte-for-byte untouched** from the audited runs. Only host-specific non-hashed paths in `frozen_config.yaml`, `gen_state.json`, `ledger.jsonl`, and `audit_report.snapshot.json` were normalized to `results/<slug>`.

## Release `v1.0.0` Binary Tarballs (Outside Git)

| Release Asset | Size | SHA-256 |
|---|---:|---|
| `nullspace-lora-data-v1.0.tar.gz` | `6.19 MiB` | `d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5` |
| `nullspace-lora-adapters-mlx-v1.0.tar.gz` (`5` minimal MLX adapters + licenses) | `1.005 GiB` | `3a186845339bbac4b028f57ea93df2c639b28168319023bc071d81a950d29fc2` |
| `nullspace-lora-adapters-cuda-v1.0.tar.gz` (`4` minimal CUDA adapters + licenses) | `0.502 GiB` | `b781603cd92bf67c60fd6fc9b4f53c7396711c97fdef92339958a4653c73290e` |
| `frozen-engine-95e5d26.tar.gz` (`13` original `95e5d26` engine files + `CODE_SHA256SUMS.txt`) | `73.0 KiB` | `cb98b4d050c003981cc68c4d1ce62052ad27af4082491d729b9547bdec880d07` |

## Verifying Offline (Tier-1) & With Release Adapters (Tier-2)

```bash
# Tier-1 (default, offline, strictly read-only on results/):
# Verifies 13/13 CODE_SHA256SUMS, 12/12 95e5d26 byte-bijection, strict RFC-8259 JSON,
# 1,792 provenance hash chains, arm_f_pz_gen0.safetensors SHAs, 14/14 holdout wins,
# shootout/probe math, and Ville McNemar stats.
uv run --no-sync python scripts/verify_results.py

# Tier-2 (single backend or combined 4/4 native `nullspace_lora.loop.audit_run_dir`):
# First unpack nullspace-lora-data-v1.0.tar.gz via `NULLSPACE_LORA_SKIP_LEAN=1 bash scripts/reproduce.sh setup`,
# then unpack one or both adapter tarballs into temporary directories:
mkdir -p /tmp/unpacked_mlx /tmp/unpacked_cuda
tar -xzf nullspace-lora-adapters-mlx-v1.0.tar.gz -C /tmp/unpacked_mlx
tar -xzf nullspace-lora-adapters-cuda-v1.0.tar.gz -C /tmp/unpacked_cuda

# Partial verification (MLX runs only):
uv run --no-sync python scripts/verify_results.py --require-data --with-adapters /tmp/unpacked_mlx

# Complete 4/4 Tier-2 verification (all 9 minimal LoRA adapters across MLX + CUDA):
uv run --no-sync python scripts/verify_results.py --require-data \
  --with-adapters /tmp/unpacked_mlx --with-adapters /tmp/unpacked_cuda --require-all-adapters
```
