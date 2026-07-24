#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV="$ROOT/.venv-translation"
MODEL="$ROOT/models/hunyuan-mt-7b-4bit"
PORT=${HUNYUAN_TRANSLATION_PORT:-8081}

if [ ! -x "$VENV/bin/mlx_lm.server" ]; then
  python3.12 -m venv "$VENV"
  "$VENV/bin/pip" install -U pip mlx-lm
fi

if [ ! -f "$MODEL/config.json" ]; then
  HF_HUB_DISABLE_XET=1 "$VENV/bin/hf" download \
    mlx-community/Hunyuan-MT-7B-4bit \
    --local-dir "$MODEL" \
    --max-workers 1
fi

exec "$VENV/bin/mlx_lm.server" \
  --model "$MODEL" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --temp 0 \
  --max-tokens 512 \
  --log-level WARNING
