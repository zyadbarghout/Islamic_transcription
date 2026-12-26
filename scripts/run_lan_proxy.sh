#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
LAN_PORT=${VENUE_LAN_PORT:-8000}
TLS_PORT=${VENUE_TLS_PORT:-8443}
TARGET_PORT=${ILTP_EDGE_INTERNAL_PORT:-8780}

"$ROOT/scripts/generate_lan_tls.sh" >/dev/null

exec /usr/bin/python3 "$ROOT/scripts/lan_tcp_proxy.py" \
  --listen-host 0.0.0.0 \
  --listen-port "$LAN_PORT" \
  --tls-port "$TLS_PORT" \
  --tls-cert "$ROOT/data/certs/venue-server.crt" \
  --tls-key "$ROOT/data/certs/venue-server.key" \
  --target-host 127.0.0.1 \
  --target-port "$TARGET_PORT"
