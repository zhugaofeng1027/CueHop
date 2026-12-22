#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
root=result/mini-v1-191
run() { .venv/bin/python -B -m benchmarks.phase4 "$@"; }
gate() {
  .venv/bin/python -B -c 'import json,operator,sys; from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text()); op={"ge":operator.ge,"le":operator.le,"gt":operator.gt}
for rule in sys.argv[2:]:
    field, cmp, target=rule.split(":")
    if not op[cmp](d[field],float(target)):
        raise SystemExit(f"Gate stopped: {field}={d[field]} ({cmp} {target} required); {sys.argv[1]}")' "$@"
}
if [[ ${1:-} == sequence ]]; then
  trap '.venv/bin/python -B -m benchmarks.phase4_report' EXIT
  gate "$root/v4_route1_smoke/summary.json" plus_correct:ge:50
  run --exp_mode v4_route1
  run --exp_mode v4_route2 --smoke
  gate "$root/v4_route2_smoke/summary.json" abs_correct:ge:3 normal_index_triggers:le:2 multihop_correct:gt:13
  run --exp_mode v4_route2
  gate "$root/v4_route1/summary.json" correct:ge:150 plus_correct:ge:50 tokens_per_question:le:15000
  gate "$root/v4_route2/summary.json" correct:ge:151 abs_correct:ge:3 normal_index_triggers:le:2
  run --exp_mode v4_route12
else
  run "$@"
fi
