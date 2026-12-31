#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUEHOP_DEFER_REQUEST_RETRIES=1 CUEHOP_READ_TIMEOUT="${CUEHOP_READ_TIMEOUT:-600}"
exec .venv/bin/python -B -u -m benchmarks.full_locomo_mragent "$@"
