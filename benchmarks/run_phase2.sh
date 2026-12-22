#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd -- "$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

A=v2a_time_anchor
B=v2b_gated_rerank
C=v2c_anti_overexplore
phase2() {
    "$root/.venv/bin/python" -m benchmarks.phase2 "$@" --workers 48 --judge-workers 32
}
pilot() {
    if phase2 verify --exp_mode "$A" --max_steps=0 >/dev/null 2>&1; then
        phase2 verify --exp_mode "$A" --max_steps=0
        return
    fi
    phase2 preflight --exp_mode "$A" --max_steps=0
    phase2 run --exp_mode "$A" --max_steps=0
}
full() {
    if phase2 verify --exp_mode "$1" >/dev/null 2>&1; then
        phase2 verify --exp_mode "$1"
        return
    fi
    phase2 preflight --exp_mode "$1"
    phase2 run --exp_mode "$1"
    phase2 verify --exp_mode "$1"
}
case "${1:-pilot}" in
    pilot) pilot ;;
    a) pilot; full "$A" ;;
    sequence) pilot; full "$A"; full "$B"; full "$C" ;;
    correct-b)
        # Run only after the already-started C completes; don't repeat or discard C.
        phase2 verify --exp_mode "$C"
        phase2 refresh-summary --exp_mode "$A" --max_steps=0
        phase2 refresh-summary --exp_mode "$A"
        phase2 refresh-summary --exp_mode "$C"
        full "$B"
        ;;
    *) printf 'Usage: %s [pilot|a|sequence|correct-b]\n' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
