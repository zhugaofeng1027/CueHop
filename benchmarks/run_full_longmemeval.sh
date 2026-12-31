#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUEHOP_DEFER_REQUEST_RETRIES=1
export CUEHOP_READ_TIMEOUT="${CUEHOP_READ_TIMEOUT:-900}"
PY=.venv/bin/python
RUN="${1:-full-v1}"
echo "===== preflight $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval preflight
echo "===== build $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval build --run-name "$RUN"
echo "===== repair-manifest $(date) ====="
$PY -B -u -m benchmarks.repair_longmemeval_manifest
echo "===== cuehop $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval cuehop --run-name "$RUN"
echo "===== mragent $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval mragent --run-name "$RUN"
echo "===== rag $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval rag --run-name "$RUN"
echo "===== judge $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval judge --run-name "$RUN" --arms cuehop,mragent,rag
echo "===== summary $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval_summary --run-name "$RUN" --top-level
echo "===== ALL DONE $(date) ====="
