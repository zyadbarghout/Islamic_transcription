#!/bin/sh
set -eu

# Start and stop Bayān on a Mac.
#
#   scripts/bayan.sh start    load the services and open the studio
#   scripts/bayan.sh stop     end everything: no port listening, no model loaded
#   scripts/bayan.sh status   what is running
#
# Nothing starts at login. While Bayān runs, launchd restarts a part that
# crashes (and the API restarts a wedged Nemotron through it); Cohere and the
# voice engine are started by the API only when a session needs them. Stop
# ends those too. The Windows PC does the same with scripts/windows/
# start_stack.sh and stop_stack.sh (Start-Bayan.ps1 / Stop-Bayan.ps1).

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
USER_ID=$(id -u)
PLISTS="$ROOT/data/launchd"
STUDIO_URL="http://localhost:8000"
ALL_LABELS="com.iltp.lan-proxy com.iltp.edge-api com.iltp.hy-mt com.iltp.nemotron com.iltp.cohere-asr com.iltp.whisperkit"
# Processes the API starts on demand; they are not launchd services.
ON_DEMAND="scripts.cohere_asr_server scripts.tts_server iltp-whisperkit-edge"
PORTS="8000 8443 8081 50061 50062 50063"

services() {
  # Hy-MT (the local fallback translator) only once its license is accepted.
  if [ -s "$ROOT/data/licenses/hy-mt2.accepted.json" ] || [ -s "$ROOT/data/licenses/hy-mt1.5.accepted.json" ]; then
    echo "com.iltp.nemotron com.iltp.hy-mt com.iltp.edge-api com.iltp.lan-proxy"
  else
    echo "com.iltp.nemotron com.iltp.edge-api com.iltp.lan-proxy"
  fi
}

remove_autostart() {
  # Older installs put the services in LaunchAgents, which starts them at
  # every login and keeps them running.
  for name in $ALL_LABELS; do
    rm -f "$HOME/Library/LaunchAgents/$name.plist"
  done
}

running() {
  launchctl print "gui/$USER_ID/$1" >/dev/null 2>&1
}

listening() {
  for port in $PORTS; do
    if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
      echo "$port"
    fi
  done
}

start() {
  remove_autostart
  mkdir -p "$PLISTS" "$ROOT/data/logs"
  for name in $(services); do
    sed "s|__ROOT__|$ROOT|g" "$ROOT/infra/launchd/$name.plist.in" > "$PLISTS/$name.plist"
    if running "$name"; then
      continue
    fi
    attempt=1
    until output=$(launchctl bootstrap "gui/$USER_ID" "$PLISTS/$name.plist" 2>&1); do
      if [ "$attempt" -ge 5 ]; then
        echo "$output" >&2
        echo "Could not start $name." >&2
        exit 1
      fi
      attempt=$((attempt + 1))
      sleep 1
    done
  done
  echo "Starting Bayān…"
  waited=0
  until curl -fsS -m 2 "$STUDIO_URL/api/v2/health/live" >/dev/null 2>&1; do
    if [ "$waited" -ge 120 ]; then
      echo "The studio did not answer within 2 minutes; see $ROOT/data/logs/edge-api.error.log" >&2
      exit 1
    fi
    sleep 2
    waited=$((waited + 2))
  done
  echo "Bayān is running: $STUDIO_URL"
}

stop() {
  for name in $ALL_LABELS; do
    launchctl bootout "gui/$USER_ID/$name" >/dev/null 2>&1 || true
  done
  for pattern in $ON_DEMAND; do
    pkill -f "$pattern" >/dev/null 2>&1 || true
  done
  remove_autostart
  waited=0
  # launchd unloads asynchronously: wait for the services and their ports.
  while { [ "$(status --quiet)" = running ] || [ -n "$(listening)" ]; } && [ "$waited" -lt 15 ]; do
    sleep 1
    waited=$((waited + 1))
  done
  left=$(listening | tr '\n' ' ')
  if [ -n "$left" ]; then
    echo "Stopped Bayān, but these ports are still in use: $left" >&2
  else
    echo "Bayān stopped. Nothing is running or listening."
  fi
}

status() {
  any=""
  for name in $ALL_LABELS; do
    if running "$name"; then
      any=yes
      [ "${1:-}" = "--quiet" ] || echo "running  ${name#com.iltp.}"
    fi
  done
  for pattern in $ON_DEMAND; do
    if pgrep -f "$pattern" >/dev/null 2>&1; then
      any=yes
      [ "${1:-}" = "--quiet" ] || echo "running  ${pattern#scripts.} (started for a session)"
    fi
  done
  if [ "${1:-}" = "--quiet" ]; then
    [ -n "$any" ] && echo running || echo stopped
  elif [ -z "$any" ]; then
    echo "Bayān is stopped."
  fi
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status "${2:-}" ;;
  *)
    echo "Usage: $0 start|stop|status" >&2
    exit 2
    ;;
esac
