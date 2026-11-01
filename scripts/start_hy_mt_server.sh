#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PATH

dotenv_value() {
  if [ ! -x "$ROOT/.venv/bin/python" ] || [ ! -f "$ROOT/.env" ]; then
    return 0
  fi
  "$ROOT/.venv/bin/python" -c \
    'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get(sys.argv[2]) or "")' \
    "$ROOT/.env" "$1"
}

CONFIG_ACCEPTANCE=$(dotenv_value HY_MT_LICENSE_ACCEPTANCE_PATH)
CONFIG_MODEL=$(dotenv_value HY_MT_MODEL_SOURCE)
CONFIG_PORT=$(dotenv_value HY_MT_PORT)
CONFIG_ACCEPTED=$(dotenv_value HY_MT_LICENSE_ACCEPTED)
CONFIG_GPU_LAYERS=$(dotenv_value HY_MT_GPU_LAYERS)
ACCEPTANCE=${HY_MT_LICENSE_ACCEPTANCE_PATH:-${CONFIG_ACCEPTANCE:-"$ROOT/data/licenses/hy-mt2.accepted.json"}}
MODEL=${HY_MT_MODEL_SOURCE:-${CONFIG_MODEL:-tencent/Hy-MT2-1.8B-GGUF:Q4_K_M}}
PORT=${HY_MT_PORT:-${CONFIG_PORT:-8081}}
LICENSE_ACCEPTED=${HY_MT_LICENSE_ACCEPTED:-${CONFIG_ACCEPTED:-false}}
# All layers on the GPU (Metal) on the Mac. On the 8 GB CUDA PC the speech
# models need the GPU, so .env there sets 0 and Hy-MT runs on the CPU.
GPU_LAYERS=${HY_MT_GPU_LAYERS:-${CONFIG_GPU_LAYERS:-99}}
case "$ACCEPTANCE" in
  /*) ;;
  *) ACCEPTANCE="$ROOT/${ACCEPTANCE#./}" ;;
esac

if [ ! -s "$ACCEPTANCE" ] && [ "$LICENSE_ACCEPTED" != "true" ]; then
  echo "HY-MT license acceptance has not been recorded." >&2
  echo "Review the model license, then run scripts/install_edge_runtime.sh --accept-hy-mt-license." >&2
  exit 1
fi
if ! command -v llama-server >/dev/null 2>&1; then
  echo "llama-server is missing. Install llama.cpp first." >&2
  exit 1
fi

# --cache-ram 0: llama.cpp otherwise keeps a host prompt cache of up to 8 GB.
# Every caption is a new prompt, so it never helps; after three days at the
# venue it held 9.7 GB on a 16 GB Mac and pushed Nemotron and Cohere into
# swap (stalled ASR, Cohere terminated by the OS).
exec llama-server \
  -hf "$MODEL" \
  --cache-ram 0 \
  --host 127.0.0.1 \
  --port "$PORT" \
  --ctx-size 4096 \
  --parallel 2 \
  --log-disable \
  --n-gpu-layers "$GPU_LAYERS"
