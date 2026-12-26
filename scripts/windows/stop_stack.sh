#!/bin/sh
set -u

# Stop everything scripts/windows/start_stack.sh started, plus the Cohere
# sidecar the API launches on demand.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
RUN="$ROOT/data/run"

for name in lan-proxy edge-api nemotron hy-mt; do
  file="$RUN/$name.pid"
  if [ -s "$file" ]; then
    pid=$(cat "$file")
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null && echo "Stopped $name"
    fi
    rm -f "$file"
  fi
done
pkill -f "scripts.cohere_asr_server" 2>/dev/null && echo "Stopped cohere"
pkill -f "scripts.tts_server" 2>/dev/null && echo "Stopped TTS"
pkill -f "scripts.nemotron_cuda_server" 2>/dev/null
pkill -f "llama-server .*--port 8081" 2>/dev/null
exit 0
