#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$ROOT/.env"
  set +a
fi
BIN="$ROOT/native/whisperkit-edge/.build/release/iltp-whisperkit-edge"
MODEL=${WHISPERKIT_MODEL:-large-v3-v20240930_626MB}
PORT=${WHISPERKIT_PORT:-50060}
CACHE_ROOT=${WHISPERKIT_CACHE_ROOT:-"$ROOT/models/huggingface"}
CACHED_MODEL=${WHISPERKIT_MODEL_PATH:-"$CACHE_ROOT/models/argmaxinc/whisperkit-coreml/openai_whisper-$MODEL"}
AUDIO_COMPUTE=${WHISPERKIT_AUDIO_COMPUTE_UNITS:-cpuAndNeuralEngine}
TEXT_COMPUTE=${WHISPERKIT_TEXT_COMPUTE_UNITS:-cpuAndNeuralEngine}

if [ ! -x "$BIN" ]; then
  echo "WhisperKit PCM edge is not built. Run scripts/install_edge_runtime.sh first." >&2
  exit 1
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
