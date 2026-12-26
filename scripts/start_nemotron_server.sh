#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN="$ROOT/native/nemotron-edge/.build/release/iltp-nemotron-edge"

dotenv_value() {
  if [ ! -x "$ROOT/.venv/bin/python" ] || [ ! -f "$ROOT/.env" ]; then
    return 0
  fi
  "$ROOT/.venv/bin/python" -c \
    'import sys; from dotenv import dotenv_values; print(dotenv_values(sys.argv[1]).get(sys.argv[2]) or "")' \
    "$ROOT/.env" "$1"
}

if [ "$(uname -s)" = "Linux" ]; then
  # NVIDIA GPU (the Windows PC under WSL2): scripts/nemotron_cuda_server.py
  # speaks the same protocol as the Swift sidecar.
  PYTHON="$ROOT/models/nemotron-cuda-runtime/bin/python"
  # Fewer fragmented blocks on a GPU shared by three model processes.
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
  if [ ! -x "$PYTHON" ]; then
    echo "Nemotron CUDA runtime is missing. Run scripts/install_nemotron_cuda.sh." >&2
    exit 1
  fi
  for name in NEMOTRON_NEMO_MODEL NEMOTRON_ATT_CONTEXT NEMOTRON_DTYPE NEMOTRON_LANGUAGE NEMOTRON_CHUNK_MS \
      NEMOTRON_MANAGER_POOL_SIZE HF_HOME; do
    eval "current=\${$name:-}"
    if [ -z "$current" ]; then
      value=$(dotenv_value "$name")
      if [ -n "$value" ]; then
        export "$name=$value"
      fi
    fi
  done
  cd "$ROOT"
  exec "$PYTHON" -m uvicorn scripts.nemotron_cuda_server:app \
    --host 127.0.0.1 --port "${NEMOTRON_PORT:-50062}" --no-access-log --ws-max-size 2097152
fi

if [ ! -x "$BIN" ]; then
  echo "Nemotron edge is not built. Run scripts/install_edge_runtime.sh." >&2
  exit 1
fi

CONFIG_MODEL_ROOT=$(dotenv_value NEMOTRON_MODEL_ROOT)
CONFIG_LANGUAGE=$(dotenv_value NEMOTRON_LANGUAGE)
CONFIG_CHUNK_MS=$(dotenv_value NEMOTRON_CHUNK_MS)
CONFIG_MANAGER_POOL_SIZE=$(dotenv_value NEMOTRON_MANAGER_POOL_SIZE)
export NEMOTRON_MODEL_ROOT=${NEMOTRON_MODEL_ROOT:-${CONFIG_MODEL_ROOT:-"$ROOT/models/nemotron"}}
export NEMOTRON_LANGUAGE=${NEMOTRON_LANGUAGE:-${CONFIG_LANGUAGE:-ar-AR}}
export NEMOTRON_CHUNK_MS=${NEMOTRON_CHUNK_MS:-${CONFIG_CHUNK_MS:-560}}
export NEMOTRON_MANAGER_POOL_SIZE=${NEMOTRON_MANAGER_POOL_SIZE:-${CONFIG_MANAGER_POOL_SIZE:-2}}
export FLUIDAUDIO_VAD_RMS_THRESHOLD=0
exec "$BIN"
