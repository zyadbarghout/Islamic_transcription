#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON="$ROOT/models/cohere-asr-runtime/bin/python"
PORT=${COHERE_ASR_PORT:-50061}

if [ ! -x "$PYTHON" ]; then
  echo "Cohere Arabic MLX runtime is not installed." >&2
  echo "Run scripts/install_cohere_asr.sh after accepting model access." >&2
  exit 1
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
exec "$PYTHON" -m uvicorn scripts.cohere_asr_server:app \
  --host 127.0.0.1 \
  --port "$PORT" \
  --no-access-log
