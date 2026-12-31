#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source baselines/memory_toolkits/cuehop_env.sh
exec python -B -u -m benchmarks.full_locomo_memory_baselines "$@"
