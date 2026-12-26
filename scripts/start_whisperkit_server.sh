#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
BIN="$ROOT/native/whisperkit-edge/.build/release/iltp-whisperkit-edge"
MODEL=${WHISPERKIT_MODEL:-large-v3-v20240930_626MB}
PORT=${WHISPERKIT_PORT:-50060}
CACHE_ROOT=${WHISPERKIT_CACHE_ROOT:-"$ROOT/models/huggingface"}
CACHED_MODEL=${WHISPERKIT_MODEL_PATH:-"$CACHE_ROOT/models/argmaxinc/whisperkit-coreml/openai_whisper-$MODEL"}
AUDIO_COMPUTE=${WHISPERKIT_AUDIO_COMPUTE_UNITS:-cpuAndGPU}
TEXT_COMPUTE=${WHISPERKIT_TEXT_COMPUTE_UNITS:-cpuAndGPU}

if [ ! -x "$BIN" ]; then
  echo "WhisperKit PCM edge is not built. Run scripts/install_edge_runtime.sh first." >&2
  exit 1
fi

# Exactly one supervisor may own this sidecar. If another copy already serves
# the port (an API-managed session copy or a stale launch agent), exit before
# loading any model: a duplicate otherwise reloads the weights, fails to bind
# and, under launchd KeepAlive, repeats that every few seconds mid-session.
if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $PORT is already served; not starting a duplicate sidecar." >&2
  sleep 30
  exit 0
fi

export WHISPERKIT_MODEL="$MODEL"
export WHISPERKIT_PORT="$PORT"
export WHISPERKIT_HOST=127.0.0.1
export WHISPERKIT_CACHE_ROOT="$CACHE_ROOT"
export WHISPERKIT_TOKENIZER_PATH="$CACHE_ROOT"
export WHISPERKIT_AUDIO_COMPUTE_UNITS="$AUDIO_COMPUTE"
export WHISPERKIT_TEXT_COMPUTE_UNITS="$TEXT_COMPUTE"
if [ -d "$CACHED_MODEL" ]; then
  export WHISPERKIT_MODEL_PATH="$CACHED_MODEL"
fi

exec "$BIN"
