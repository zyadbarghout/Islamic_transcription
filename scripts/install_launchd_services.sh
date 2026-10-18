#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SOURCE="$ROOT/infra/launchd"
TARGET="$HOME/Library/LaunchAgents"
USER_ID=$(id -u)

mkdir -p "$TARGET" "$ROOT/data/logs"

# Cohere is session-scoped now. Remove an older always-on agent so it cannot
# keep several gigabytes resident while no adaptive session is active.
# Delete the plists too: a booted-out agent with RunAtLoad/KeepAlive is
# loaded again at the next login and then fights the API for the port.
for stale in com.iltp.cohere-asr com.iltp.whisperkit; do
  launchctl bootout "gui/$USER_ID/$stale" >/dev/null 2>&1 || true
  rm -f "$TARGET/$stale.plist"
done

SERVICES="com.iltp.nemotron com.iltp.edge-api com.iltp.lan-proxy"
if [ -s "$ROOT/data/licenses/hy-mt2.accepted.json" ] || [ -s "$ROOT/data/licenses/hy-mt1.5.accepted.json" ]; then
  SERVICES="com.iltp.nemotron com.iltp.hy-mt com.iltp.edge-api com.iltp.lan-proxy"
fi

for name in $SERVICES; do
  source_file="$SOURCE/$name.plist.in"
  target_file="$TARGET/$name.plist"
  sed "s|__ROOT__|$ROOT|g" "$source_file" > "$target_file"
  launchctl bootout "gui/$USER_ID/$name" >/dev/null 2>&1 || true
  attempt=1
  while :; do
    if bootstrap_output=$(launchctl bootstrap "gui/$USER_ID" "$target_file" 2>&1); then
      break
    fi
    if [ "$attempt" -ge 5 ]; then
      echo "$bootstrap_output" >&2
      echo "Could not start $name after $attempt attempts." >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    sleep 1
  done
done

echo "Installed and started the ILTP venue-edge launch agents."
