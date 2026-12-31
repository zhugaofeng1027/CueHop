#!/usr/bin/env bash
# Source this file before running the A-MEM / LangMem / Mem0 (MemZero) adapters:
#   source baselines/memory_toolkits/cuehop_env.sh
# It exports the CueHop Chat endpoint/key expected by OpenAI-compatible clients,
# sets PYTHONPATH for the toolkit, and puts the baseline venv first on PATH.

_CUEHOP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export CUEHOP_ROOT
export PYTHONPATH="${_CUEHOP_ROOT}/baselines/memory_toolkits${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${_CUEHOP_ROOT}/.venv-baselines/bin:${PATH}"
export ANONYMIZED_TELEMETRY=False
export MEM0_TELEMETRY=False
export CHROMA_TELEMETRY_IMPL=none
export TOKENIZERS_PARALLELISM=false

# Read provider settings from CueHop/api_key.yaml without echoing the key.
eval "$("${_CUEHOP_ROOT}/.venv-baselines/bin/python" - "${_CUEHOP_ROOT}" <<'PY'
import shlex, sys, yaml
from pathlib import Path
root = Path(sys.argv[1])
provider = yaml.safe_load((root / "api_key.yaml").read_text())["qianfan"]
model = yaml.safe_load((root / "model_config.yaml").read_text())["chat"]
print(f"export OPENAI_API_KEY={shlex.quote(provider['apiKey'])}")
print(f"export OPENAI_API_BASE={shlex.quote(provider['base_url'])}")
print(f"export OPENAI_BASE_URL={shlex.quote(provider['base_url'])}")
print(f"export CUEHOP_CHAT_MODEL={shlex.quote(model)}")
PY
)"
unset _CUEHOP_ROOT
