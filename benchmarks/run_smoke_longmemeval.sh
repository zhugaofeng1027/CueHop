#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUEHOP_DEFER_REQUEST_RETRIES=1
export CUEHOP_READ_TIMEOUT="${CUEHOP_READ_TIMEOUT:-900}"
PY=.venv/bin/python
IDS=$($PY -c "import json; print(','.join(json.load(open('result/full-longmemeval/smoke10_ids.json'))['ids']))")
echo "===== build $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval build --run-name smoke10 --ids "$IDS"
echo "===== repair-manifest $(date) ====="
$PY -B -u -m benchmarks.repair_longmemeval_manifest --ids "$IDS"
echo "===== cuehop $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval cuehop --run-name smoke10 --ids "$IDS"
echo "===== mragent $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval mragent --run-name smoke10 --ids "$IDS"
echo "===== rag $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval rag --run-name smoke10 --ids "$IDS"
echo "===== judge $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval judge --run-name smoke10 --ids "$IDS" --arms cuehop,mragent,rag
echo "===== summary $(date) ====="
$PY -B -u -m benchmarks.full_longmemeval_summary --run-name smoke10
echo "===== ALL DONE $(date) ====="
