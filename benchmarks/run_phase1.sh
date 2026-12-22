#!/usr/bin/env bash
# Run from a tmux window. These caps are shared across all inference modes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

exec .venv/bin/python -m benchmarks.mini phase1 race \
    --workers "${1:-48}" --judge-workers "${2:-32}"
