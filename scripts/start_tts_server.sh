#!/bin/sh
set -eu

# Spoken translation TTS sidecar (port TTS_PORT, default 50063). Started on
# demand by the API when a session has spoken translation turned on.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON="$ROOT/models/tts-runtime/bin/python"
PORT=${TTS_PORT:-50063}

if [ ! -x "$PYTHON" ]; then
  echo "The TTS runtime is not installed. Run scripts/install_tts.sh." >&2
  exit 1
fi

# One copy per port (see start_cohere_asr_server.sh for why).
if "$PYTHON" -c 'import socket, sys; s = socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$PORT"; then
  echo "Port $PORT is already served; not starting a duplicate TTS sidecar." >&2
  sleep 30
  exit 0
fi

export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
# CUDA (PC): fewer fragmented blocks on a GPU shared by three model processes.
[ "$(uname -s)" = Darwin ] || export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$ROOT"
exec "$PYTHON" -m uvicorn scripts.tts_server:app --host 127.0.0.1 --port "$PORT" --no-access-log
