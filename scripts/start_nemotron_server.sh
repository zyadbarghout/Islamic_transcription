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
