#!/usr/bin/env bash
# Assay setup for Linux and macOS: create .venv, install PyTorch and assay with the dev tools.
#
# Usage: bash scripts/setup.sh [--cuda]
#   --cuda   install the CUDA 12.6 PyTorch build instead of the CPU build (Linux only)
# Safe to re-run. Downloads no model weights; the first `assay` run fetches the model it needs.
set -euo pipefail

TORCH_INDEX="https://download.pytorch.org/whl/cpu"
case "${1:-}" in
    "") ;;
    --cuda) TORCH_INDEX="https://download.pytorch.org/whl/cu126" ;;
    -h|--help) sed -n 2,6p "$0"; exit 0 ;;
    *) echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY=""
for c in python3.12 python3.11 python3.13 python3 python; do
    if command -v "$c" >/dev/null 2>&1 &&
        "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
        PY="$c"; break
    fi
done
if [[ -z "$PY" ]]; then
    echo "Python 3.11 or newer was not found; install it and re-run." >&2
    exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
    echo "==> creating .venv with $("$PY" --version)"
    "$PY" -m venv .venv
fi
VPY="$ROOT/.venv/bin/python"

echo "==> upgrading pip"
"$VPY" -m pip install --upgrade pip
if [[ "$(uname -s)" == "Darwin" ]]; then
    echo "==> installing PyTorch (PyPI build for macOS)"
    "$VPY" -m pip install torch
else
    echo "==> installing PyTorch from $TORCH_INDEX"
    "$VPY" -m pip install torch --index-url "$TORCH_INDEX"
fi
echo "==> installing assay with the dev tools"
"$VPY" -m pip install -e ".[dev]"

"$ROOT/.venv/bin/assay" --help >/dev/null
cat <<EOF

Done. Activate the environment and try the offline smoke run:

  source .venv/bin/activate
  assay --help
  assay audit "L0 N3 +1.0" --tiny
EOF
