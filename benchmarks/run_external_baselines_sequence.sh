#!/usr/bin/env bash
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
bash benchmarks/run_longmemeval_baseline_loop.sh Mem0 8 result/full-longmemeval/logs/full-mem0-loop.log
bash benchmarks/run_longmemeval_baseline_loop.sh A-MEM 12 result/full-longmemeval/logs/full-a-mem-loop.log
