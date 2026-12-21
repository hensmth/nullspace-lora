#!/usr/bin/env bash
# End-to-end clone-and-run reproduction script for NullSpace-LoRA v1.0.0 (frozen engine 95e5d26).
# Usage:
#   bash scripts/reproduce.sh [setup|shootout|full|ablations|audit|all]
#
# Optional environment overrides:
#   NULLSPACE_LORA_LEAN_DIR      (default: $HOME/nullspace_lora_lean/mathlib_pinned; falls back to ARENA_CORE_LEAN_DIR)
#   NULLSPACE_LORA_CONFIG        (default: nullspace_lora/config_mac_m5max.yaml on Darwin, else nullspace_lora/config_v1.yaml)
#   NULLSPACE_LORA_WORK_ROOT     (default: .nullspace_lora_runs)
#   NULLSPACE_LORA_SEEDS         (default: "42 137")
#   NULLSPACE_LORA_MAX_ROUNDS    (default: 5; pre-registered blind observer milestones M0..M4)
#   NULLSPACE_LORA_DATA_URL      (default: GitHub Release v1.0.0 tarball; supports local file, https://, gs://; "" builds locally)
#   NULLSPACE_LORA_DATA_SHA256   (default: pinned SHA-256 of deterministic nullspace-lora-data-v1.0.tar.gz)
#   NULLSPACE_LORA_SKIP_LEAN     (default: 0; setup-only: skip Lean 4.36.0 bootstrap for fast data/unit-test checks)
#   NULLSPACE_LORA_SKIP_TESTS    (default: 0; setup-only: skip pytest after tarball verification)
#   NULLSPACE_LORA_PYTHON        (optional explicit python interpreter; otherwise enforces .venv)

set -euo pipefail

if [[ ! -f "pyproject.toml" || ! -f "nullspace_lora/SHA256SUMS.txt" ]]; then
  echo "[reproduce] ERROR: Run this script from the nullspace-lora repository root directory." >&2
  exit 2
fi

MODE="${1:-full}"
case "$MODE" in
  -h|--help|help)
    cat <<'EOF'
Usage: bash scripts/reproduce.sh [setup|shootout|full|ablations|audit|all]

Modes:
  setup      Bootstrap Lean 4.36.0 + fetch/verify dataset bundle + run pytest
  shootout   Run base-model BF16 shootout on [:128]
  full       Run pre-registered 5-milestone NullSpace-LoRA RLVR matrix + audit
  ablations  Run no_arm_f and dft_sft ablations (seed=42) + audit
  audit      Audit a run directory (read-only on committed results/ snapshots)
  all        Run setup, shootout, full, and ablations sequentially

Optional env: NULLSPACE_LORA_LEAN_DIR, NULLSPACE_LORA_CONFIG, NULLSPACE_LORA_SEEDS,
  NULLSPACE_LORA_MAX_ROUNDS, NULLSPACE_LORA_DATA_URL, NULLSPACE_LORA_DATA_SHA256,
  NULLSPACE_LORA_SKIP_LEAN=1 (setup only), NULLSPACE_LORA_SKIP_TESTS=1 (setup only).
EOF
    exit 0
    ;;
  setup|shootout|full|ablations|audit|all)
    ;;
  *)
    echo "Usage: bash scripts/reproduce.sh [setup|shootout|full|ablations|audit|all]" >&2
    exit 2
    ;;
esac

OS_NAME="$(uname -s)"
SKIP_LEAN="${NULLSPACE_LORA_SKIP_LEAN:-0}"
SKIP_TESTS="${NULLSPACE_LORA_SKIP_TESTS:-0}"

if [[ "$SKIP_LEAN" == "1" && "$MODE" != "setup" ]]; then
  echo "[reproduce] ERROR: NULLSPACE_LORA_SKIP_LEAN=1 is only valid with mode 'setup' (got '$MODE')." >&2
  exit 2
fi

if [[ "$OS_NAME" == "Darwin" ]]; then
  ARCH_NAME="$(uname -m)"
  if [[ "$ARCH_NAME" != "arm64" ]]; then
    echo "[reproduce] ERROR: macOS requires native Apple Silicon arm64 (got '$ARCH_NAME'; Rosetta x86_64 is unsupported)." >&2
    exit 1
  fi
  export PATH="/opt/homebrew/bin:/opt/homebrew/sbin:$PATH"
  ulimit -n 16384 2>/dev/null || ulimit -n 8192 2>/dev/null || ulimit -n 4096 2>/dev/null || true
  export NULLSPACE_LORA_MLX_WIRED_LIMIT_GB="${NULLSPACE_LORA_MLX_WIRED_LIMIT_GB:-${ARENA_MLX_WIRED_LIMIT_GB:-72}}"
else
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

has_repl_binary() {
  local d="$1"
  [[ -x "$d/.lake/packages/REPL/.lake/build/bin/repl" ]] || \
  [[ -x "$d/.lake/build/bin/repl" ]]
}

if [[ -n "${NULLSPACE_LORA_LEAN_DIR:-}" ]]; then
  LEAN_DIR="$NULLSPACE_LORA_LEAN_DIR"
elif [[ -n "${ARENA_CORE_LEAN_DIR:-}" ]]; then
  LEAN_DIR="$ARENA_CORE_LEAN_DIR"
elif [[ -n "${ARENA_LEAN_PROJECT_DIR:-}" ]]; then
  LEAN_DIR="$ARENA_LEAN_PROJECT_DIR"
else
  LEAN_DIR="$HOME/nullspace_lora_lean/mathlib_pinned"
  for _cand in "$HOME/nullspace_lora_lean/mathlib_pinned" "$HOME/arena_core_lean/mathlib_pinned" ".arena_cache/lean_env/mathlib_pinned"; do
    if has_repl_binary "$_cand"; then
      LEAN_DIR="$_cand"
      break
    fi
  done
fi

if [[ -n "${NULLSPACE_LORA_CONFIG:-}" ]]; then
  CONFIG="$NULLSPACE_LORA_CONFIG"
elif [[ "$OS_NAME" == "Darwin" ]]; then
  CONFIG="nullspace_lora/config_mac_m5max.yaml"
else
  CONFIG="nullspace_lora/config_v1.yaml"
fi

WORK_ROOT="${NULLSPACE_LORA_WORK_ROOT:-.nullspace_lora_runs}"
SEEDS="${NULLSPACE_LORA_SEEDS:-42 137}"
MAX_ROUNDS="${NULLSPACE_LORA_MAX_ROUNDS:-5}"
DEFAULT_DATA_URL="https://github.com/hensmth/nullspace-lora/releases/download/v1.0.0/nullspace-lora-data-v1.0.tar.gz"
DEFAULT_DATA_SHA256="d242dd59bb962975b091e7ba66c435b826f2c7b62475f93346e41ae678f168c5"
DATA_URL="${NULLSPACE_LORA_DATA_URL-$DEFAULT_DATA_URL}"
DATA_SHA256="${NULLSPACE_LORA_DATA_SHA256-$DEFAULT_DATA_SHA256}"

if ! [[ "$MAX_ROUNDS" =~ ^[1-9][0-9]*$ ]]; then
  echo "[reproduce] ERROR: NULLSPACE_LORA_MAX_ROUNDS must be a positive integer, got '$MAX_ROUNDS'." >&2
  exit 2
fi

export NULLSPACE_LORA_LEAN_DIR="$LEAN_DIR"
export PATH="$HOME/.elan/bin:$HOME/.local/bin:$PATH"
export PYTHONUNBUFFERED=1

if [[ -n "${NULLSPACE_LORA_PYTHON:-}" ]]; then
  PY_CMD=("$NULLSPACE_LORA_PYTHON")
elif [[ -x ".venv/bin/python" ]]; then
  PY_CMD=(".venv/bin/python")
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PY_CMD=(".venv/Scripts/python.exe")
elif command -v uv >/dev/null 2>&1; then
  if [[ "$MODE" == "audit" || ( "$MODE" == "setup" && "$SKIP_LEAN" == "1" ) ]]; then
    echo "[reproduce] .venv not found; bootstrapping lightweight env via 'uv sync --extra dev'..."
    uv sync --extra dev
  else
    if [[ "$OS_NAME" == "Darwin" ]]; then
      UV_EXTRA="mlx"
    else
      UV_EXTRA="cuda"
    fi
    echo "[reproduce] .venv not found; bootstrapping via 'uv sync --extra $UV_EXTRA --extra dev'..."
    uv sync --extra "$UV_EXTRA" --extra dev
  fi
  if [[ -x ".venv/bin/python" ]]; then
    PY_CMD=(".venv/bin/python")
  elif [[ -x ".venv/Scripts/python.exe" ]]; then
    PY_CMD=(".venv/Scripts/python.exe")
  else
    echo "[reproduce] ERROR: uv sync completed but .venv Python binary was not found." >&2
    exit 1
  fi
else
  echo "[reproduce] ERROR: .venv not found and 'uv' is not installed." >&2
  echo "[reproduce] Run 'uv sync --extra cuda --extra dev' (Linux/CUDA) or 'uv sync --extra mlx --extra dev' (macOS), or set NULLSPACE_LORA_PYTHON." >&2
  exit 1
fi

case "$MODE" in
  audit)
    IMPORT_CHECK="import nullspace_lora, yaml"
    ;;
  setup)
    if [[ "$SKIP_TESTS" == "1" ]]; then
      IMPORT_CHECK="import nullspace_lora, yaml"
    else
      IMPORT_CHECK="import nullspace_lora, yaml, pytest"
    fi
    ;;
  shootout|full|ablations|all)
    if [[ "$OS_NAME" == "Darwin" ]]; then
      IMPORT_CHECK="import nullspace_lora, yaml, mlx.core, mlx_lm"
    else
      IMPORT_CHECK="import nullspace_lora, yaml, torch, transformers, peft, vllm"
    fi
    ;;
  *)
    IMPORT_CHECK="import nullspace_lora, yaml"
    ;;
esac

if ! "${PY_CMD[@]}" -c "$IMPORT_CHECK" >/dev/null 2>&1; then
  echo "[reproduce] ERROR: Selected Python (${PY_CMD[*]}) failed import check for mode '$MODE': $IMPORT_CHECK" >&2
  if [[ "$OS_NAME" == "Darwin" ]]; then
    echo "[reproduce] Install Apple Silicon deps with: uv sync --extra mlx --extra dev" >&2
  else
    echo "[reproduce] Install CUDA deps with: uv sync --extra cuda --extra dev (or --extra dev for setup/audit)" >&2
  fi
  exit 1
fi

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
    echo "[reproduce] ERROR: Missing nullspace_lora/SHA256SUMS.txt; refusing to continue unverified." >&2
    exit 1
  fi
  echo "[reproduce] Verifying dataset integrity against nullspace_lora/SHA256SUMS.txt..."
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c nullspace_lora/SHA256SUMS.txt
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c nullspace_lora/SHA256SUMS.txt
  else
    echo "[reproduce] ERROR: neither sha256sum nor shasum found to verify SHA256SUMS.txt." >&2
    exit 1
  fi
}

validate_tarball_safety() {
  local tar_file="$1" verbose_list="" entry="" clean="" rel=""
  local has_prefixed=0 has_bare=0 seen_files=" " file_count=0
  verbose_list="$(tar -tvzf "$tar_file")" || return 1
  if [[ -z "$verbose_list" ]]; then
    echo "[reproduce] ERROR: Refusing empty tarball." >&2
    return 1
  fi
  if grep -Eq '^[^-d]' <<< "$verbose_list"; then
    echo "[reproduce] ERROR: Refusing tarball containing non-regular/symlink/hardlink/device entries." >&2
    return 1
  fi
  while IFS= read -r entry; do
    [[ -z "$entry" ]] && continue
    if [[ "$entry" == /* || "$entry" == *\\* || "$entry" == ".." || "$entry" == ../* || "$entry" == */../* || "$entry" == */.. ]]; then
      echo "[reproduce] ERROR: Refusing unsafe tarball path: $entry" >&2
      return 1
    fi
    clean="${entry#./}"
    if [[ "$entry" == */ ]]; then
      clean="${clean%/}"
      case "$clean" in
        ""|".") ;;
        ".arena_cache"|".arena_cache/arena_core") has_prefixed=1 ;;
        *)
          echo "[reproduce] ERROR: Refusing unexpected tarball directory: $entry" >&2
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
          echo "[reproduce] ERROR: Refusing duplicate tarball member: $entry" >&2
          return 1
        fi
        seen_files="${seen_files}${rel} "
        file_count=$(( file_count + 1 ))
        ;;
      *)
        echo "[reproduce] ERROR: Refusing unexpected tarball member: $entry" >&2
        return 1
        ;;
    esac
  done < <(tar -tzf "$tar_file")
  if [[ "$has_prefixed" -eq 1 && "$has_bare" -eq 1 ]]; then
    echo "[reproduce] ERROR: Refusing mixed prefixed/bare tarball layout." >&2
    return 1
  fi
  if [[ "$file_count" -ne 4 ]]; then
    echo "[reproduce] ERROR: Refusing incomplete tarball (expected 4 allowlisted files, got $file_count)." >&2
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
      echo "[reproduce] WARNING: Could not fetch $url via gcloud storage cp or gsutil cp." >&2
      rm -f "$tmp_tar"
      return 1
    fi
  else
    curl -fsSL --retry 3 --connect-timeout 15 "$url" -o "$tmp_tar" || { rm -f "$tmp_tar"; return 1; }
  fi
  if [[ -n "$DATA_SHA256" ]]; then
    got_sha="$(sha256_of_file "$tmp_tar")"
    if [[ "$got_sha" != "$DATA_SHA256" ]]; then
      echo "[reproduce] ERROR: Tarball SHA-256 mismatch (got $got_sha, expected $DATA_SHA256)." >&2
      echo "[reproduce] If using a custom mirror tarball, pass matching NULLSPACE_LORA_DATA_SHA256=<sha256>." >&2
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

run_setup() {
  if [[ "$SKIP_LEAN" == "1" ]]; then
    echo "[reproduce] NULLSPACE_LORA_SKIP_LEAN=1: skipping Lean 4.36.0 bootstrap."
  elif ! has_repl_binary "$LEAN_DIR"; then
    bash scripts/setup_lean.sh "$LEAN_DIR"
  else
    echo "[reproduce] Reusing existing Lean 4.36.0 REPL at $LEAN_DIR"
  fi
  if has_valid_local_data_cache; then
    echo "[reproduce] Reusing verified local dataset bundle (all 4 SHA-256 files) in .arena_cache/arena_core/ (skipping download)."
  else
    local downloaded=0
    if [[ -n "$DATA_URL" ]]; then
      echo "[reproduce] Fetching NullSpace-LoRA v1.0.0 data bundle from $DATA_URL..."
      if fetch_data_tarball "$DATA_URL"; then
        downloaded=1
      else
        echo "[reproduce] ERROR: Failed to fetch or verify tarball from $DATA_URL." >&2
        echo "[reproduce] Set NULLSPACE_LORA_DATA_URL=\"\" to build locally, or pass a verified tarball path/URL." >&2
        exit 1
      fi
    fi
    if [[ "$downloaded" -eq 0 ]]; then
      echo "[reproduce] Building statement-only datasets (seed_proof_bytes == 0)..."
      if ! "${PY_CMD[@]}" -m nullspace_lora build-data --seed 42; then
        echo "[reproduce] ERROR: Local build-data failed (raw datasets not cached)." >&2
        echo "[reproduce] Stage all 4 files in .arena_cache/arena_core/ matching nullspace_lora/SHA256SUMS.txt or set NULLSPACE_LORA_DATA_URL." >&2
        exit 1
      fi
    fi
  fi
  verify_data_checksums
  if [[ "$SKIP_TESTS" == "1" ]]; then
    echo "[reproduce] NULLSPACE_LORA_SKIP_TESTS=1: skipping pytest."
    return 0
  fi
  echo "[reproduce] Running NullSpace-LoRA unit tests..."
  if [[ "$SKIP_LEAN" == "1" ]]; then
    "${PY_CMD[@]}" -m pytest -v tests/ -m "not live_lean"
  else
    "${PY_CMD[@]}" -m pytest -v tests/
  fi
}

run_audit_dir() {
  local target_dir="$1"
  if [[ -f "$target_dir/audit_report.snapshot.json" && -f "scripts/verify_results.py" ]]; then
    echo "[reproduce] Auditing committed snapshot read-only via scripts/verify_results.py -> $target_dir"
    "${PY_CMD[@]}" scripts/verify_results.py --results-dir "$(dirname "$target_dir")" --runs "$(basename "$target_dir")"
  else
    echo "[reproduce] Auditing run artifacts -> $target_dir"
    "${PY_CMD[@]}" -m nullspace_lora audit --work-dir "$target_dir"
  fi
}

run_shootout() {
  echo "[reproduce] Running base-model BF16 shootout..."
  "${PY_CMD[@]}" -m nullspace_lora shootout \
    --config "$CONFIG" \
    --lean-project-dir "$LEAN_DIR" \
    --work-dir "$WORK_ROOT/shootout" \
    --shootout-max-items 128
}

run_full_matrix() {
  local s out_dir
  for s in $SEEDS; do
    out_dir="$WORK_ROOT/v1_0_full_seed${s}"
    echo "[reproduce] Launching NullSpace-LoRA v1.0.0 (frozen engine 95e5d26) full run (seed=$s, milestones=$MAX_ROUNDS, config=$CONFIG) -> $out_dir"
    "${PY_CMD[@]}" -m nullspace_lora run \
      --config "$CONFIG" \
      --lean-project-dir "$LEAN_DIR" \
      --ablation full \
      --seed "$s" \
      --max-rounds "$MAX_ROUNDS" \
      --work-dir "$out_dir"
    run_audit_dir "$out_dir"
    echo "[reproduce] Verified ledger + audit report: $out_dir/audit_report.json"
  done
}

run_ablations() {
  local abl out_dir
  for abl in no_arm_f dft_sft; do
    out_dir="$WORK_ROOT/v1_0_${abl}_seed42"
    echo "[reproduce] Launching NullSpace-LoRA v1.0.0 (frozen engine 95e5d26) ablation ($abl, seed=42, milestones=$MAX_ROUNDS, config=$CONFIG) -> $out_dir"
    "${PY_CMD[@]}" -m nullspace_lora run \
      --config "$CONFIG" \
      --lean-project-dir "$LEAN_DIR" \
      --ablation "$abl" \
      --seed 42 \
      --max-rounds "$MAX_ROUNDS" \
      --work-dir "$out_dir"
    run_audit_dir "$out_dir"
    echo "[reproduce] Verified ledger + audit report: $out_dir/audit_report.json"
  done
}

case "$MODE" in
  setup)     run_setup ;;
  shootout)  run_setup; run_shootout ;;
  full)      run_setup; run_full_matrix ;;
  ablations) run_setup; run_ablations ;;
  audit)     run_audit_dir "${2:-$WORK_ROOT/v1_0_full_seed42}" ;;
  all)       run_setup; run_shootout; run_full_matrix; run_ablations ;;
  *)
    echo "Usage: bash scripts/reproduce.sh [setup|shootout|full|ablations|audit|all]" >&2
    exit 2
    ;;
esac
