#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
EDGE_INTERNAL_HOST=${ILTP_EDGE_INTERNAL_HOST:-127.0.0.1}
EDGE_INTERNAL_PORT=${ILTP_EDGE_INTERNAL_PORT:-8780}

export PYTHONPATH="$ROOT/backend"
if [ -f "$ROOT/.env" ]; then
  exec "$ROOT/.venv/bin/uvicorn" app.main:app \
    --env-file "$ROOT/.env" \
    --host "$EDGE_INTERNAL_HOST" \
    --port "$EDGE_INTERNAL_PORT" \
    --no-access-log \
    --workers 1
fi
exec "$ROOT/.venv/bin/uvicorn" app.main:app \
  --host "$EDGE_INTERNAL_HOST" \
  --port "$EDGE_INTERNAL_PORT" \
  --no-access-log \
  --workers 1
