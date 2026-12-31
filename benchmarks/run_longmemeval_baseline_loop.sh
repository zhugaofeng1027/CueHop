#!/usr/bin/env bash
# Run one external baseline to completion with automatic resume after the
# oneapi hard request-quota reset window.
set -u
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 ANONYMIZED_TELEMETRY=False MEM0_TELEMETRY=False CHROMA_TELEMETRY_IMPL=none
METHOD="$1"
WORKERS="$2"
LOG="$3"
PY=.venv-baselines/bin/python
mkdir -p "$(dirname "$LOG")"
while true; do
  echo "===== ${METHOD} run start $(date '+%F %T') workers=${WORKERS} =====" >> "$LOG"
  "$PY" -B -u -m benchmarks.full_longmemeval_memory_baselines "$METHOD" --stage all --workers "$WORKERS" >> "$LOG" 2>&1
  rc=$?
  echo "===== ${METHOD} run end rc=${rc} $(date '+%F %T') =====" >> "$LOG"
  if [ "$rc" -eq 0 ]; then
    echo "===== ${METHOD} COMPLETE $(date '+%F %T') =====" >> "$LOG"
    exit 0
  fi
  reset=$(tail -c 30000 "$LOG" | grep -ao '请于 [0-9-]* [0-9:]* 后继续请求' | tail -1 | sed 's/请于 //; s/ 后继续请求//')
  if [ -z "$reset" ]; then
    echo "===== ${METHOD} FAILED without quota reset time (rc=${rc}) =====" >> "$LOG"
    exit "$rc"
  fi
  wait_s=$("$PY" - "$reset" <<'PY'
import datetime, sys, time
t = datetime.datetime.strptime(sys.argv[1], "%Y-%m-%d %H:%M:%S")
print(max(60, int(t.timestamp() - time.time()) + 90))
PY
)
  echo "===== ${METHOD} quota hit; reset=${reset}; sleeping ${wait_s}s until $(date -d "@$(( $(date +%s) + wait_s ))" '+%F %T') =====" >> "$LOG"
  sleep "$wait_s"
done
