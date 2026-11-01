#!/bin/sh
set -eu

# Start the captioning stack inside WSL2 on the Windows PC and keep it running
# in this window (the PC's counterpart of the Mac's launchd services).
#
#   scripts/windows/start_stack.sh            # start, then stay attached; Ctrl+C stops everything
#   scripts/windows/start_stack.sh --detach   # start and return (WSL may stop it when no window is open)
#
# Services: Hy-MT (8081), Nemotron (50062), the API (8780) and the LAN proxy
# (8000 http / 8443 https). The API starts Cohere (50061) itself when a
# Verified session begins. Logs: data/logs/*.log.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
LOGS="$ROOT/data/logs"
RUN="$ROOT/data/run"
DETACH=false
[ "${1:-}" = "--detach" ] && DETACH=true
mkdir -p "$LOGS" "$RUN"
# Services (and the Cohere sidecar the API launches) resolve paths from here.
cd "$ROOT"
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"

listening() {
  python3 -c 'import socket, sys; s = socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(("127.0.0.1", int(sys.argv[1]))) == 0 else 1)' "$1"
}

start() {  # name port command...
  name=$1 port=$2
  shift 2
  if listening "$port"; then
    echo "  $name already running on port $port"
    return 0
  fi
  nohup "$@" >>"$LOGS/$name.log" 2>&1 &
  echo $! >"$RUN/$name.pid"
  echo "  $name starting (log: data/logs/$name.log)"
}

wait_for() {  # name url seconds
  name=$1 url=$2 limit=$3 waited=0
  while [ "$waited" -lt "$limit" ]; do
    if curl -fs -m 2 "$url" >/dev/null 2>&1; then
      echo "  $name ready"
      return 0
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "  $name did not answer within ${limit}s: see data/logs/$name.log" >&2
  return 1
}

echo "Starting the captioning stack in $ROOT"
if [ -s "$ROOT/data/licenses/hy-mt2.accepted.json" ]; then
  start hy-mt 8081 "$ROOT/scripts/start_hy_mt_server.sh"
fi
start nemotron 50062 "$ROOT/scripts/start_nemotron_server.sh"
start edge-api 8780 "$ROOT/scripts/run_edge_api.sh"
start lan-proxy 8000 "$ROOT/scripts/run_lan_proxy.sh"

# Nemotron loads ~1 min the first time (and downloads the model once).
wait_for nemotron http://127.0.0.1:50062/health 300 || true
wait_for edge-api http://127.0.0.1:8780/health 120 || true

if [ ! -s "$ROOT/data/device-checks/cohere-asr.json" ]; then
  echo
  echo "Cohere has no device check yet, so Verified captions run without it."
  echo "Record it once: docs/windows.md, step 6."
fi
LAN=$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}')
echo
echo "Studio:   http://localhost:8000"
[ -n "$LAN" ] && echo "LAN:      http://$LAN:8000   (phones with microphone: https://$LAN:8443)"
echo "Readiness: curl -s http://127.0.0.1:8780/api/v2/health/ready"

if [ "$DETACH" = true ]; then
  exit 0
fi
echo
echo "Keep this window open during the khutbah. Ctrl+C stops everything."
trap '"$ROOT/scripts/windows/stop_stack.sh"; exit 0' INT TERM
tail -n 0 -F "$LOGS/nemotron.log" "$LOGS/edge-api.log" "$LOGS/cohere-asr.log" 2>/dev/null &
wait
