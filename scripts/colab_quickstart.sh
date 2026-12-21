#!/usr/bin/env bash
# Turnkey Google Colab A100 (40-80 GB) / L4 (24 GB) dense-BF16 bootstrap, run, backup & audit for NullSpace-LoRA v1.0.0 (frozen engine 95e5d26).
# NOTE: Colab T4 (14.56 GB, Turing SM75) lacks native BF16 and is refused by the fail-closed guard.
#
# Usage:
#   bash scripts/colab_quickstart.sh --ablation full --seed 42
#   NULLSPACE_LORA_BACKUP_DIR=/content/drive/MyDrive/nullspace_lora_backups \
#     bash scripts/colab_quickstart.sh --ablation no_arm_f --seed 42
#   NULLSPACE_LORA_GCS_BUCKET=my-bucket \
#     NULLSPACE_LORA_DATA_URL="gs://my-bucket/nullspace_lora/nullspace-lora-data-v1.0.tar.gz" \
#     bash scripts/colab_quickstart.sh --ablation dft_sft --seed 42 --lean-workers 3
#
# CLI Flags:
#   --ablation <full|no_arm_f|dft_sft>   Ablation arm (default: $NULLSPACE_LORA_ABLATION or full)
#   --seed <int>                         Random seed (default: $NULLSPACE_LORA_SEED or 42)
#   --max-rounds <int>                   Pre-registered milestones M0..M(K-1) (default: $NULLSPACE_LORA_MAX_ROUNDS or 5)
#   --lean-workers <int>                 Lean REPL workers (default: $NULLSPACE_LORA_LEAN_WORKERS or auto 4 on L4 / 6 on A100)
#   --config <path>                      YAML config path (default: nullspace_lora/config_v1.yaml)
#   --work-dir <path>                    Run directory (default: .nullspace_lora_runs/v1_0_<ablation>_seed<seed>)
#   --backup-dir <path>                  Local/Google Drive backup root (or set NULLSPACE_LORA_BACKUP_DIR)
#   --allow-dirty                        Allow dirty git tree (pre-freeze smoke checks only)
#   -h, --help                           Show this help message
#
# Optional Environment Variables:
#   NULLSPACE_LORA_CONFIG        (default: nullspace_lora/config_v1.yaml)
#   NULLSPACE_LORA_ABLATION      (default: full; choices: full, no_arm_f, dft_sft)
#   NULLSPACE_LORA_SEED          (default: 42)
#   NULLSPACE_LORA_MAX_ROUNDS    (default: 5)
#   NULLSPACE_LORA_LEAN_DIR      (default: $HOME/nullspace_lora_lean/mathlib_pinned; falls back to ARENA_CORE_LEAN_DIR)
#   NULLSPACE_LORA_LEAN_WORKERS  (default: auto 4 on L4/<=26GB, 6 on A100>=40GB; overridden by --lean-workers)
#   NULLSPACE_LORA_USE_UV        (default: 0; set to 1 to run 'uv sync' instead of reusing Colab's preinstalled CUDA Python)
#   NULLSPACE_LORA_WORK_DIR      (default: .nullspace_lora_runs/v1_0_<ablation>_seed<seed>)
#   NULLSPACE_LORA_DATA_URL      (default: GitHub Release v1.0.0 tarball; supports local file, https://, gs://; "" builds locally)
#   NULLSPACE_LORA_DATA_SHA256   (default: pinned SHA-256 of deterministic nullspace-lora-data-v1.0.tar.gz)
#   NULLSPACE_LORA_BACKUP_DIR    (optional Drive/local backup root, e.g. /content/drive/MyDrive/nullspace_lora_backups)
#   NULLSPACE_LORA_GCS_BUCKET    (optional GCS bucket name, e.g. my-bucket -> gs://my-bucket/nullspace_lora/<run>)
#   NULLSPACE_LORA_GCS_URI       (optional explicit gs://... prefix; overrides NULLSPACE_LORA_GCS_BUCKET if set)
#   NULLSPACE_LORA_SYNC_SEC      (default: 300; background milestone checkpoint backup interval in seconds)
#   NULLSPACE_LORA_ALLOW_DIRTY   (default: 0; set to 1 only for pre-freeze smoke checks)

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

CONFIG="${NULLSPACE_LORA_CONFIG:-nullspace_lora/config_v1.yaml}"
ABLATION="${NULLSPACE_LORA_ABLATION:-full}"
SEED="${NULLSPACE_LORA_SEED:-42}"
MAX_ROUNDS="${NULLSPACE_LORA_MAX_ROUNDS:-5}"
LEAN_DIR="${NULLSPACE_LORA_LEAN_DIR:-${ARENA_CORE_LEAN_DIR:-$HOME/nullspace_lora_lean/mathlib_pinned}}"
LEAN_WORKERS_OVERRIDE="${NULLSPACE_LORA_LEAN_WORKERS:-}"
USE_UV="${NULLSPACE_LORA_USE_UV:-0}"
WORK_DIR="${NULLSPACE_LORA_WORK_DIR:-}"
BACKUP_DIR="${NULLSPACE_LORA_BACKUP_DIR:-}"
GCS_BUCKET="${NULLSPACE_LORA_GCS_BUCKET:-}"
GCS_URI="${NULLSPACE_LORA_GCS_URI:-}"
DEFAULT_DATA_URL="https://github.com/hensmth/nullspace-lora/releases/download/v1.0.0/nullspace-lora-data-v1.0.tar.gz"
DEFAULT_DATA_SHA256="d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5"
DATA_URL="${NULLSPACE_LORA_DATA_URL-$DEFAULT_DATA_URL}"
DATA_SHA256="${NULLSPACE_LORA_DATA_SHA256-$DEFAULT_DATA_SHA256}"
SYNC_SEC="${NULLSPACE_LORA_SYNC_SEC:-300}"
ALLOW_DIRTY="${NULLSPACE_LORA_ALLOW_DIRTY:-0}"

usage() {
  awk 'NR==1{next} /^#/{sub(/^# ?/,""); print; next} {exit}' "$0"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ablation)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --ablation requires a value" >&2; exit 2; }
      ABLATION="$2"
      shift 2
      ;;
    --ablation=*)
      ABLATION="${1#*=}"
      shift
      ;;
    --seed)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --seed requires a value" >&2; exit 2; }
      SEED="$2"
      shift 2
      ;;
    --seed=*)
      SEED="${1#*=}"
      shift
      ;;
    --max-rounds)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --max-rounds requires a value" >&2; exit 2; }
      MAX_ROUNDS="$2"
      shift 2
      ;;
    --max-rounds=*)
      MAX_ROUNDS="${1#*=}"
      shift
      ;;
    --lean-workers)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --lean-workers requires a value" >&2; exit 2; }
      LEAN_WORKERS_OVERRIDE="$2"
      shift 2
      ;;
    --lean-workers=*)
      LEAN_WORKERS_OVERRIDE="${1#*=}"
      shift
      ;;
    --config)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --config requires a value" >&2; exit 2; }
      CONFIG="$2"
      shift 2
      ;;
    --config=*)
      CONFIG="${1#*=}"
      shift
      ;;
    --work-dir)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --work-dir requires a value" >&2; exit 2; }
      WORK_DIR="$2"
      shift 2
      ;;
    --work-dir=*)
      WORK_DIR="${1#*=}"
      shift
      ;;
    --backup-dir)
      [[ $# -ge 2 ]] || { echo "[colab-quickstart] ERROR: --backup-dir requires a value" >&2; exit 2; }
      BACKUP_DIR="$2"
      shift 2
      ;;
    --backup-dir=*)
      BACKUP_DIR="${1#*=}"
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[colab-quickstart] ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "pyproject.toml" || ! -f "nullspace_lora/SHA256SUMS.txt" ]]; then
  echo "[colab-quickstart] ERROR: Run this script from the nullspace-lora repository root directory." >&2
  exit 2
fi

case "$ABLATION" in
  full|no_arm_f|dft_sft) ;;
  *)
    echo "[colab-quickstart] ERROR: Invalid --ablation '$ABLATION' (expected: full, no_arm_f, or dft_sft)." >&2
    exit 2
    ;;
esac

if ! [[ "$SEED" =~ ^[0-9]+$ ]]; then
  echo "[colab-quickstart] ERROR: --seed must be a non-negative integer, got '$SEED'." >&2
  exit 2
fi

if ! [[ "$MAX_ROUNDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[colab-quickstart] ERROR: --max-rounds must be a positive integer, got '$MAX_ROUNDS'." >&2
  exit 2
fi

if ! [[ "$SYNC_SEC" =~ ^[0-9]+$ ]]; then
  echo "[colab-quickstart] ERROR: NULLSPACE_LORA_SYNC_SEC must be a non-negative integer, got '$SYNC_SEC'." >&2
  exit 2
fi

if [[ -n "$LEAN_WORKERS_OVERRIDE" ]] && ! [[ "$LEAN_WORKERS_OVERRIDE" =~ ^[1-9][0-9]*$ ]]; then
  echo "[colab-quickstart] ERROR: --lean-workers must be a positive integer, got '$LEAN_WORKERS_OVERRIDE'." >&2
  exit 2
fi

if [[ -z "$WORK_DIR" ]]; then
  WORK_DIR=".nullspace_lora_runs/v1_0_${ABLATION}_seed${SEED}"
fi
RUN_NAME="$(basename "$WORK_DIR")"

if [[ -z "$GCS_URI" && -n "$GCS_BUCKET" ]]; then
  clean_bucket="${GCS_BUCKET#gs://}"
  clean_bucket="${clean_bucket%/}"
  GCS_URI="gs://${clean_bucket}/nullspace_lora/${RUN_NAME}"
fi

BACKUP_RUN_DIR=""
if [[ -n "$BACKUP_DIR" ]]; then
  BACKUP_RUN_DIR="${BACKUP_DIR%/}/${RUN_NAME}"
fi

export NULLSPACE_LORA_LEAN_DIR="$LEAN_DIR"
export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[colab-quickstart] ERROR: nvidia-smi not found (native CUDA BF16 GPU required: L4 24 GB or A100 40-80 GB)." >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if ! [[ "$VRAM_MIB" =~ ^[0-9]+$ ]]; then
  echo "[colab-quickstart] ERROR: Could not parse GPU VRAM MiB from nvidia-smi (got '$VRAM_MIB')." >&2
  exit 1
fi
echo "[colab-quickstart] Detected GPU: $GPU_INFO (${VRAM_MIB} MiB)"

if [[ -n "$LEAN_WORKERS_OVERRIDE" ]]; then
  LEAN_WORKERS="$LEAN_WORKERS_OVERRIDE"
elif (( VRAM_MIB >= 38000 )); then
  LEAN_WORKERS=6
else
  LEAN_WORKERS=4
fi

if [[ -n "${NULLSPACE_LORA_PYTHON:-}" ]]; then
  PY_CMD=("$NULLSPACE_LORA_PYTHON")
elif [[ "$USE_UV" == "1" ]]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "[colab-quickstart] ERROR: NULLSPACE_LORA_USE_UV=1 requested but 'uv' is not installed." >&2
    exit 1
  fi
  echo "[colab-quickstart] Syncing CUDA BF16 environment via uv (NULLSPACE_LORA_USE_UV=1)..."
  uv sync --extra cuda --extra dev
  PY_CMD=(".venv/bin/python")
elif [[ -x ".venv/bin/python" ]]; then
  PY_CMD=(".venv/bin/python")
else
  PY_CMD=("python3")
  MISSING_PKGS=()
  "${PY_CMD[@]}" -c "import torch" >/dev/null 2>&1 || MISSING_PKGS+=("torch>=2.5.0")
  "${PY_CMD[@]}" -c "import transformers" >/dev/null 2>&1 || MISSING_PKGS+=("transformers>=4.48.0")
  "${PY_CMD[@]}" -c "import peft" >/dev/null 2>&1 || MISSING_PKGS+=("peft>=0.14.0")
  "${PY_CMD[@]}" -c "import vllm" >/dev/null 2>&1 || MISSING_PKGS+=("vllm>=0.7.0")
  "${PY_CMD[@]}" -c "import safetensors" >/dev/null 2>&1 || MISSING_PKGS+=("safetensors>=0.4.5")
  "${PY_CMD[@]}" -c "import yaml" >/dev/null 2>&1 || MISSING_PKGS+=("pyyaml>=6.0.2")
  "${PY_CMD[@]}" -c "import sympy" >/dev/null 2>&1 || MISSING_PKGS+=("sympy>=1.13.0")
  "${PY_CMD[@]}" -c "import numpy" >/dev/null 2>&1 || MISSING_PKGS+=("numpy>=1.26.4")
  "${PY_CMD[@]}" -c "import accelerate" >/dev/null 2>&1 || MISSING_PKGS+=("accelerate>=1.2.0")
  "${PY_CMD[@]}" -c "import huggingface_hub" >/dev/null 2>&1 || MISSING_PKGS+=("huggingface-hub>=0.28.0")
  if [[ ${#MISSING_PKGS[@]} -gt 0 ]]; then
    echo "[colab-quickstart] Installing missing lightweight NullSpace-LoRA deps into Colab Python (${MISSING_PKGS[*]})..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system -q --python "$(command -v "${PY_CMD[0]}")" "${MISSING_PKGS[@]}" \
        || "${PY_CMD[@]}" -m pip install -q "${MISSING_PKGS[@]}"
    else
      "${PY_CMD[@]}" -m pip install -q "${MISSING_PKGS[@]}"
    fi
  fi
  if ! (cd / && "${PY_CMD[@]}" -c "import nullspace_lora") >/dev/null 2>&1; then
    echo "[colab-quickstart] Registering local nullspace_lora package (--no-deps -e .)..."
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system -q --python "$(command -v "${PY_CMD[0]}")" --no-deps -e . \
        || "${PY_CMD[@]}" -m pip install -q --no-deps -e .
    else
      "${PY_CMD[@]}" -m pip install -q --no-deps -e .
    fi
  fi
fi

# Verify native CUDA BF16 (fail closed on Colab T4 14.56 GB / non-BF16 GPUs)
"${PY_CMD[@]}" -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), 'Native CUDA BF16 required (Colab T4 14.56 GB lacks native BF16; switch runtime to L4 24 GB or A100 40-80 GB)'"

has_repl_binary() {
  local d="$1"
  [[ -x "$d/.lake/packages/REPL/.lake/build/bin/repl" ]] || \
  [[ -x "$d/.lake/build/bin/repl" ]]
}

if ! has_repl_binary "$LEAN_DIR"; then
  echo "[colab-quickstart] Bootstrapping Lean 4.36.0 + Mathlib 4 + REPL at $LEAN_DIR..."
  bash scripts/setup_lean.sh "$LEAN_DIR"
else
  echo "[colab-quickstart] Reusing Lean 4.36.0 REPL at $LEAN_DIR"
fi

local_sync_pull() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$src/" "$dst/" || true
  else
    cp -a "$src/." "$dst/" || true
  fi
}

local_sync_push() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || return 0
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --exclude='round_[0-9]*/' --exclude='*.tmp.*' "$src/" "$dst/" || true
  else
    local item base
    for item in "$src"/*; do
      [[ -e "$item" ]] || continue
      base="$(basename "$item")"
      [[ "$base" == round_[0-9]* ]] && continue
      [[ "$base" == *.tmp.* ]] && continue
      cp -a "$item" "$dst/" || true
    done
  fi
}

gcs_sync_pull() {
  local src="$1" dst="$2"
  mkdir -p "$dst"
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage rsync -r "$src" "$dst" || true
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m rsync -r "$src" "$dst" || true
  else
    echo "[colab-quickstart] WARNING: neither gcloud nor gsutil found; skipping GCS pull." >&2
  fi
}

gcs_sync_push() {
  local src="$1" dst="$2"
  [[ -d "$src" ]] || return 0
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage rsync -r --exclude='(round_[0-9]+/.*|.*\.tmp\..*)' "$src" "$dst" || true
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m rsync -r -x '(^round_[0-9]+/|.*\.tmp\..*)' "$src" "$dst" || true
  fi
}

backup_pull_all() {
  if [[ -n "$BACKUP_RUN_DIR" && -d "$BACKUP_RUN_DIR" ]]; then
    echo "[colab-quickstart] Restoring milestone checkpoints from Drive/backup dir -> $BACKUP_RUN_DIR"
    local_sync_pull "$BACKUP_RUN_DIR" "$WORK_DIR"
  fi
  if [[ -n "$GCS_URI" ]]; then
    echo "[colab-quickstart] Checking GCS for resumable milestone checkpoints at $GCS_URI..."
    gcs_sync_pull "$GCS_URI" "$WORK_DIR"
  fi
}

backup_push_all() {
  if [[ -n "$BACKUP_RUN_DIR" ]]; then
    local_sync_push "$WORK_DIR" "$BACKUP_RUN_DIR"
  fi
  if [[ -n "$GCS_URI" ]]; then
    gcs_sync_push "$WORK_DIR" "$GCS_URI"
  fi
}

sha256_of_file() {
  local fp="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$fp" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$fp" | awk '{print $1}'
  else
    "${PY_CMD[@]}" -c "import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())" "$fp"
  fi
}

verify_data_checksums_quiet() {
  [[ -f "nullspace_lora/SHA256SUMS.txt" ]] || return 1
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c --status nullspace_lora/SHA256SUMS.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c -s nullspace_lora/SHA256SUMS.txt
  else
    return 1
  fi
}

has_valid_local_data_cache() {
  [[ -f ".arena_cache/arena_core/arena_seed_v1.jsonl" ]] && \
  [[ -f ".arena_cache/arena_core/arena_seed_v1_manifest.json" ]] && \
  [[ -f ".arena_cache/arena_core/holdout_manifest_v1.json" ]] && \
  [[ -f ".arena_cache/arena_core/pure_nl_anchors_v1.jsonl" ]] && \
  verify_data_checksums_quiet
}

verify_data_checksums() {
  if [[ ! -f "nullspace_lora/SHA256SUMS.txt" ]]; then
    echo "[colab-quickstart] ERROR: Missing nullspace_lora/SHA256SUMS.txt; refusing to continue unverified." >&2
    exit 1
  fi
  echo "[colab-quickstart] Verifying dataset integrity against nullspace_lora/SHA256SUMS.txt..."
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c nullspace_lora/SHA256SUMS.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c nullspace_lora/SHA256SUMS.txt
  else
    echo "[colab-quickstart] ERROR: neither sha256sum nor shasum found to verify SHA256SUMS.txt." >&2
    exit 1
  fi
}

validate_tarball_safety() {
  local tar_file="$1" verbose_list="" entry="" clean="" rel=""
  local has_prefixed=0 has_bare=0 seen_files=" " file_count=0
  verbose_list="$(tar -tvzf "$tar_file")" || return 1
  if [[ -z "$verbose_list" ]]; then
    echo "[colab-quickstart] ERROR: Refusing empty tarball." >&2
    return 1
  fi
  if grep -Eq '^[^-d]' <<< "$verbose_list"; then
    echo "[colab-quickstart] ERROR: Refusing tarball containing non-regular/symlink/hardlink/device entries." >&2
    return 1
  fi
  while IFS= read -r entry; do
    [[ -z "$entry" ]] && continue
    if [[ "$entry" == /* || "$entry" == *\\* || "$entry" == ".." || "$entry" == ../* || "$entry" == */../* || "$entry" == */.. ]]; then
      echo "[colab-quickstart] ERROR: Refusing unsafe tarball path: $entry" >&2
      return 1
    fi
    clean="${entry#./}"
    if [[ "$entry" == */ ]]; then
      clean="${clean%/}"
      case "$clean" in
        ""|".") ;;
        ".arena_cache"|".arena_cache/arena_core") has_prefixed=1 ;;
        *)
          echo "[colab-quickstart] ERROR: Refusing unexpected tarball directory: $entry" >&2
          return 1
          ;;
      esac
      continue
    fi
    if [[ "$clean" == .arena_cache/arena_core/* ]]; then
      has_prefixed=1
      rel="${clean#.arena_cache/arena_core/}"
    else
      has_bare=1
      rel="$clean"
    fi
    case "$rel" in
      arena_seed_v1.jsonl|arena_seed_v1_manifest.json|holdout_manifest_v1.json|pure_nl_anchors_v1.jsonl)
        if [[ "$seen_files" == *" $rel "* ]]; then
          echo "[colab-quickstart] ERROR: Refusing duplicate tarball member: $entry" >&2
          return 1
        fi
        seen_files="${seen_files}${rel} "
        file_count=$(( file_count + 1 ))
        ;;
      *)
        echo "[colab-quickstart] ERROR: Refusing unexpected tarball member: $entry" >&2
        return 1
        ;;
    esac
  done < <(tar -tzf "$tar_file")
  if [[ "$has_prefixed" -eq 1 && "$has_bare" -eq 1 ]]; then
    echo "[colab-quickstart] ERROR: Refusing mixed prefixed/bare tarball layout." >&2
    return 1
  fi
  if [[ "$file_count" -ne 4 ]]; then
    echo "[colab-quickstart] ERROR: Refusing incomplete tarball (expected 4 allowlisted files, got $file_count)." >&2
    return 1
  fi
}

fetch_data_tarball() {
  local url="$1" tmp_tar="" got_sha="" tar_listing=""
  tmp_tar="$(mktemp "${TMPDIR:-/tmp}/nullspace_lora_data.XXXXXX")"
  if [[ -f "$url" ]]; then
    cp "$url" "$tmp_tar" || { rm -f "$tmp_tar"; return 1; }
  elif [[ "$url" == gs://* ]]; then
    if command -v gcloud >/dev/null 2>&1 && gcloud storage cp "$url" "$tmp_tar"; then
      :
    elif command -v gsutil >/dev/null 2>&1 && gsutil cp "$url" "$tmp_tar"; then
      :
    else
      echo "[colab-quickstart] WARNING: Could not fetch $url via gcloud storage cp or gsutil cp." >&2
      rm -f "$tmp_tar"
      return 1
    fi
  else
    curl -fsSL --retry 3 --connect-timeout 15 "$url" -o "$tmp_tar" || { rm -f "$tmp_tar"; return 1; }
  fi
  if [[ -n "$DATA_SHA256" ]]; then
    got_sha="$(sha256_of_file "$tmp_tar")"
    if [[ "$got_sha" != "$DATA_SHA256" ]]; then
      echo "[colab-quickstart] ERROR: Tarball SHA-256 mismatch (got $got_sha, expected $DATA_SHA256)." >&2
      echo "[colab-quickstart] If using a custom mirror tarball, pass matching NULLSPACE_LORA_DATA_SHA256=<sha256>." >&2
      rm -f "$tmp_tar"
      return 1
    fi
  fi
  if ! validate_tarball_safety "$tmp_tar"; then
    rm -f "$tmp_tar"
    return 1
  fi
  mkdir -p .arena_cache/arena_core
  tar_listing="$(tar -tzf "$tmp_tar")" || { rm -f "$tmp_tar"; return 1; }
  if grep -Eq '^(\./)?\.arena_cache/' <<< "$tar_listing"; then
    (umask 022 && tar -xzf "$tmp_tar" --no-same-owner --no-same-permissions -C .) || { rm -f "$tmp_tar"; return 1; }
  else
    (umask 022 && tar -xzf "$tmp_tar" --no-same-owner --no-same-permissions -C .arena_cache/arena_core) || { rm -f "$tmp_tar"; return 1; }
  fi
  rm -f "$tmp_tar"
}

if has_valid_local_data_cache; then
  echo "[colab-quickstart] Reusing verified local dataset bundle (all 4 SHA-256 files) in .arena_cache/arena_core/"
else
  downloaded=0
  if [[ -n "$DATA_URL" ]]; then
    echo "[colab-quickstart] Fetching NullSpace-LoRA v1.0.0 data bundle from $DATA_URL..."
    if fetch_data_tarball "$DATA_URL"; then
      downloaded=1
    else
      echo "[colab-quickstart] ERROR: Failed to fetch or verify tarball from $DATA_URL." >&2
      echo "[colab-quickstart] Set NULLSPACE_LORA_DATA_URL=\"\" to build locally, or pass a verified tarball path/URL." >&2
      exit 1
    fi
  fi
  if [[ "$downloaded" -eq 0 ]]; then
    echo "[colab-quickstart] Building statement-only datasets locally..."
    if ! "${PY_CMD[@]}" -m nullspace_lora build-data --seed 42 --lean-project-dir "$LEAN_DIR" --lean-workers "$LEAN_WORKERS"; then
      echo "[colab-quickstart] ERROR: Dataset bundle missing and local build-data could not find raw caches." >&2
      echo "[colab-quickstart] Stage all 4 files in .arena_cache/arena_core/ (matching nullspace_lora/SHA256SUMS.txt) or pass NULLSPACE_LORA_DATA_URL." >&2
      exit 1
    fi
  fi
fi

verify_data_checksums
backup_pull_all

SYNC_PID=""
cleanup() {
  if [[ -n "$SYNC_PID" ]]; then
    kill "$SYNC_PID" >/dev/null 2>&1 || true
    wait "$SYNC_PID" >/dev/null 2>&1 || true
  fi
  if [[ -n "$BACKUP_RUN_DIR" || -n "$GCS_URI" ]]; then
    echo "[colab-quickstart] Final milestone checkpoint backup..."
    backup_push_all
  fi
}
trap cleanup EXIT

if [[ ( -n "$BACKUP_RUN_DIR" || -n "$GCS_URI" ) && "$SYNC_SEC" -gt 0 ]]; then
  echo "[colab-quickstart] Enabled periodic milestone checkpoint backup every ${SYNC_SEC}s (drive='${BACKUP_RUN_DIR:-none}', gcs='${GCS_URI:-none}')."
  (
    while true; do
      sleep "$SYNC_SEC"
      backup_push_all
    done
  ) &
  SYNC_PID=$!
fi

RUN_ARGS=(
  -m nullspace_lora run
  --config "$CONFIG"
  --lean-project-dir "$LEAN_DIR"
  --lean-workers "$LEAN_WORKERS"
  --ablation "$ABLATION"
  --seed "$SEED"
  --max-rounds "$MAX_ROUNDS"
  --work-dir "$WORK_DIR"
)
if [[ "$ALLOW_DIRTY" == "1" ]]; then
  RUN_ARGS+=(--allow-dirty)
fi

echo "[colab-quickstart] Launching NullSpace-LoRA v1.0.0 (frozen engine 95e5d26; ablation=$ABLATION, seed=$SEED, milestones=$MAX_ROUNDS, workers=$LEAN_WORKERS) -> $WORK_DIR"
"${PY_CMD[@]}" "${RUN_ARGS[@]}"

echo "[colab-quickstart] Running cryptographic + statistical audit -> $WORK_DIR/audit_report.json"
"${PY_CMD[@]}" -m nullspace_lora audit --work-dir "$WORK_DIR"
