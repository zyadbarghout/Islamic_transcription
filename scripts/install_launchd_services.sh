#!/bin/sh
set -eu

# Bayān no longer installs login services that keep ports open and models
# loaded. This removes them from older installs and builds the Bayān app;
# start and stop with the app or scripts/bayan.sh.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
for name in com.iltp.nemotron com.iltp.hy-mt com.iltp.edge-api com.iltp.lan-proxy com.iltp.cohere-asr com.iltp.whisperkit; do
  rm -f "$HOME/Library/LaunchAgents/$name.plist"
done
exec "$ROOT/scripts/install_mac_app.sh"
