#!/usr/bin/env bash
# Portable bootstrap for pinned Lean 4.36.0 + Mathlib 4 + REPL used by `nullspace-lora` (v1.0.0).
# Usage:
#   bash scripts/setup_lean.sh [target_dir]
# Defaults to `${NULLSPACE_LORA_LEAN_DIR:-$HOME/nullspace_lora_lean/mathlib_pinned}`.

set -euo pipefail

LEAN_TOOLCHAIN="leanprover/lean4:v4.36.0"
MATHLIB_REV="v4.36.0"
REPL_REV="v4.36.0"
LEAN_DIR="${1:-${NULLSPACE_LORA_LEAN_DIR:-${ARENA_CORE_LEAN_DIR:-$HOME/nullspace_lora_lean/mathlib_pinned}}}"

for bin in curl git; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "[setup_lean] ERROR: Required tool '$bin' not found in PATH." >&2
    exit 1
  fi
done

if [[ "$(uname -s)" == "Darwin" ]]; then
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "[setup_lean] WARNING: Xcode Command Line Tools not detected (run 'xcode-select --install' if Lake builds fail)." >&2
  fi
fi

export PATH="$HOME/.elan/bin:$PATH"

if ! command -v elan >/dev/null 2>&1; then
  echo "[setup_lean] Installing elan (non-interactive)..."
  curl -sSf --retry 3 --connect-timeout 15 https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
    | sh -s -- -y --default-toolchain "$LEAN_TOOLCHAIN"
  export PATH="$HOME/.elan/bin:$PATH"
fi

echo "[setup_lean] Ensuring toolchain $LEAN_TOOLCHAIN..."
elan toolchain install "$LEAN_TOOLCHAIN" >/dev/null 2>&1 || elan toolchain install "$LEAN_TOOLCHAIN"

mkdir -p "$LEAN_DIR/NullSpaceMathlib"
cd "$LEAN_DIR"
LEAN_DIR_ABS="$(pwd)"

printf '%s\n' "$LEAN_TOOLCHAIN" > lean-toolchain

cat > lakefile.toml <<EOF
name = "NullSpaceMathlib"
version = "0.1.0"
keywords = ["math"]
defaultTargets = ["NullSpaceMathlib"]

[leanOptions]
pp.unicode.fun = true

[[require]]
name = "mathlib"
scope = "leanprover-community"
rev = "$MATHLIB_REV"

[[require]]
name = "REPL"
git = "https://github.com/leanprover-community/repl.git"
rev = "$REPL_REV"

[[lean_lib]]
name = "NullSpaceMathlib"
EOF

if [[ ! -f NullSpaceMathlib.lean ]]; then
  printf 'import NullSpaceMathlib.Basic\n' > NullSpaceMathlib.lean
fi
if [[ ! -f NullSpaceMathlib/Basic.lean ]]; then
  printf 'def nullspaceLoraReady : Nat := 1\n' > NullSpaceMathlib/Basic.lean
fi

if [[ ! -f lake-manifest.json || ! -d .lake/packages/mathlib || ! -d .lake/packages/REPL ]]; then
  echo "[setup_lean] Resolving Lake dependencies (Mathlib $MATHLIB_REV + REPL $REPL_REV)..."
  lake update
fi

MATHLIB_OLEAN=".lake/packages/mathlib/.lake/build/lib/lean/Mathlib.olean"
if [[ ! -f "$MATHLIB_OLEAN" ]]; then
  echo "[setup_lean] Fetching precompiled Mathlib .olean cache (with retry)..."
  lake exe cache get || {
    echo "[setup_lean] Retrying 'lake exe cache get' after transient failure..." >&2
    sleep 5
    lake exe cache get
  }
fi
if [[ ! -f "$MATHLIB_OLEAN" ]]; then
  echo "[setup_lean] ERROR: Expected precompiled '$MATHLIB_OLEAN' after 'lake exe cache get'." >&2
  echo "[setup_lean] Refusing to fall back to a multi-hour from-source Mathlib compile; re-run once network/cache is reachable." >&2
  exit 1
fi

echo "[setup_lean] Building Lean 4 REPL and project..."
lake build REPL:repl || lake build repl
lake build

REPL_BIN=""
for cand in \
  ".lake/packages/REPL/.lake/build/bin/repl" \
  ".lake/build/bin/repl"; do
  if [[ -x "$cand" ]]; then
    REPL_BIN="$cand"
    break
  fi
done
if [[ -z "$REPL_BIN" ]]; then
  echo "[setup_lean] ERROR: REPL binary not found under $LEAN_DIR_ABS" >&2
  exit 1
fi

echo "[setup_lean] Running Mathlib + #print axioms smoke test..."
SMOKE_OUT="$(
  printf '{"cmd": "import Mathlib\\n"}\n\n{"cmd": "set_option maxHeartbeats 200000\\nset_option autoImplicit false\\ntheorem nsl_smoke (x y : ℝ) : (x + y)^2 = x^2 + 2*x*y + y^2 := by\\n  ring\\n#print axioms nsl_smoke\\n", "env": 0}\n\n' \
    | lake env "$REPL_BIN" 2>&1 || true
)"
if ! echo "$SMOKE_OUT" | grep -Eq "'nsl_smoke' (depends on axioms:|does not depend on any axioms)" \
   || echo "$SMOKE_OUT" | grep -Eq '"severity"[[:space:]]*:[[:space:]]*"error"'; then
  echo "[setup_lean] ERROR: Smoke test failed:" >&2
  echo "$SMOKE_OUT" >&2
  exit 1
fi

echo "[setup_lean] SUCCESS: Lean 4.36.0 + Mathlib + REPL ready at: $LEAN_DIR_ABS"
echo "  export NULLSPACE_LORA_LEAN_DIR=\"$LEAN_DIR_ABS\""
