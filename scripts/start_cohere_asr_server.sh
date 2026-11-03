#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON="$ROOT/models/cohere-asr-runtime/bin/python"
PORT=${COHERE_ASR_PORT:-50061}

if [ ! -x "$PYTHON" ]; then
  echo "Cohere Arabic runtime is not installed." >&2
  echo "Run scripts/install_cohere_asr.sh after accepting model access." >&2
  exit 1
fi

# Exactly one supervisor may own this sidecar. If another copy already serves
# the port (an API-managed session copy or a stale launch agent), exit before
# loading any model: a duplicate otherwise reloads the weights, fails to bind
# and, under launchd KeepAlive, repeats that every few seconds mid-session.
if "$PYTHON" -c 'import socket, sys; s = socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$PORT"; then
  echo "Port $PORT is already served; not starting a duplicate sidecar." >&2
  sleep 30
  exit 0
fi

SAVED_HF_TOKEN_PATH=$(
  "$PYTHON" - <<'PY'
from huggingface_hub.constants import HF_TOKEN_PATH

print(HF_TOKEN_PATH)
PY
)
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-"$SAVED_HF_TOKEN_PATH"}
# Reuse the standard per-user Hugging Face cache across branch checkouts.
# Respect an explicit HF_HOME override without creating a duplicate by default.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
# CUDA (PC): fewer fragmented blocks on a GPU shared by three model processes.
[ "$(uname -s)" = Darwin ] || export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# "scripts.cohere_asr_server" resolves from the repository root.
cd "$ROOT"
exec "$PYTHON" -m uvicorn scripts.cohere_asr_server:app \
  --host 127.0.0.1 \
  --port "$PORT" \
  --no-access-log
