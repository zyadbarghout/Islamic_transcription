#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
VENV="$ROOT/.venv-libretranslate"
PORT=${LIBRETRANSLATE_PORT:-5000}
LANGUAGES=${LIBRETRANSLATE_LANGUAGES:-ar,en}

if command -v python3.12 >/dev/null 2>&1; then
  PYTHON=python3.12
else
  PYTHON=python3
fi

if [ ! -x "$VENV/bin/libretranslate" ]; then
  "$PYTHON" -m venv "$VENV"
  "$VENV/bin/pip" install -U pip "libretranslate==1.9.6" "chardet<6"
fi

export ARGOS_CHUNK_TYPE=${ARGOS_CHUNK_TYPE:-MINISBD}
exec "$VENV/bin/libretranslate" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --load-only "$LANGUAGES" \
  --disable-web-ui
