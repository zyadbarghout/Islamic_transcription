#!/bin/sh
set -eu

# One-time setup of the captioning stack inside WSL2 Ubuntu on the Windows PC
# (NVIDIA GPU). The Linux counterpart of scripts/install_edge_runtime.sh.
#
#   scripts/windows/install_wsl_runtime.sh [--accept-hy-mt-license] [--hy-mt-cuda]
#   INSTALL_TTS=true scripts/windows/install_wsl_runtime.sh   # also spoken translation
#
# Safe to re-run: finished steps are skipped. See docs/windows.md.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
ACCEPT_LICENSE=false
HY_MT_CUDA=false
# Empty = current llama.cpp (as Homebrew gives the Mac); set a tag to pin.
LLAMA_CPP_VERSION=${LLAMA_CPP_VERSION:-}
for argument in "$@"; do
  case "$argument" in
    --accept-hy-mt-license) ACCEPT_LICENSE=true ;;
    --hy-mt-cuda) HY_MT_CUDA=true ;;
    *)
      echo "Usage: $0 [--accept-hy-mt-license] [--hy-mt-cuda]" >&2
      exit 2
      ;;
  esac
done

if [ "$(uname -s)" != "Linux" ]; then
  echo "Run this inside WSL2 Ubuntu on the Windows PC." >&2
  exit 1
fi
case "$ROOT" in
  /mnt/*)
    echo "The checkout is on the Windows drive ($ROOT). Clone it inside WSL (e.g. ~/Islamic_transcription):" >&2
    echo "model loading and the database are many times slower across /mnt/c." >&2
    exit 1
    ;;
esac
if ! command -v nvidia-smi >/dev/null 2>&1 && [ ! -x /usr/lib/wsl/lib/nvidia-smi ]; then
  echo "nvidia-smi is missing: install the current NVIDIA driver on Windows (not inside WSL), then reopen WSL." >&2
  exit 1
fi

step() { printf '\n==> %s\n' "$1"; }

step "System packages"
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake git curl ca-certificates pkg-config \
  libcurl4-openssl-dev libsndfile1 ffmpeg openssl iproute2 lsof python3 python3-dev libssl-dev >/dev/null

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  step "uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if ! command -v npm >/dev/null 2>&1; then
  step "Node.js 22"
  curl -fsSL https://deb.nodesource.com/setup_22.x | sudo -E bash -
  sudo apt-get install -y -qq nodejs >/dev/null
fi
if ! command -v hf >/dev/null 2>&1; then
  step "Hugging Face CLI"
  uv tool install "huggingface_hub[cli]"
fi

step "Settings (.env)"
if [ ! -f "$ROOT/.env" ]; then
  cp "$ROOT/.env.windows.example" "$ROOT/.env"
  echo "Created .env from .env.windows.example: set ADMIN_PASSWORD and DEEPL_API_KEY in it."
else
  echo ".env exists; compare it with .env.windows.example for the PC settings."
fi

step "API environment"
uv sync --project "$ROOT" --group data

step "Islamic reference database"
REFERENCE_DB="$ROOT/data/references.sqlite"
# Each import writes its entry last. If one is missing the build was interrupted
# (or only the bundled Quran is there), so import again; that is repeatable.
if [ -s "$REFERENCE_DB" ] && python3 -c '
import sqlite3, sys
row = sqlite3.connect(sys.argv[1]).execute(
    "SELECT count(*) FROM reference_meta WHERE key IN (?, ?)",
    ("open_hadith_data_revision", "quranlab_hadith_license")).fetchone()
sys.exit(row[0] != 2)' "$REFERENCE_DB" 2>/dev/null; then
  echo "Found $REFERENCE_DB."
else
  echo "Building it from the public corpora (or copy data/references.sqlite from the Mac and re-run)."
  uv run --project "$ROOT" --group data python "$ROOT/scripts/import_open_hadith_data.py" --database "$REFERENCE_DB"
  uv run --project "$ROOT" --group data python "$ROOT/scripts/import_quranlab_hadith.py" \
    --database "$REFERENCE_DB" --skip-official-citations
fi

step "Studio"
npm ci --prefix "$ROOT/frontend-live"
npm run build --prefix "$ROOT/frontend-live"

step "Voice activity model"
VAD_DIR="$ROOT/models/silero-vad"
mkdir -p "$VAD_DIR"
if [ ! -s "$VAD_DIR/silero_vad.onnx" ]; then
  curl --fail --location \
    https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx \
    --output "$VAD_DIR/silero_vad.onnx"
fi

step "llama.cpp (Hy-MT local translator)"
if ! command -v llama-server >/dev/null 2>&1; then
  SOURCE="$ROOT/models/llama.cpp"
  if [ ! -d "$SOURCE/.git" ]; then
    if [ -n "$LLAMA_CPP_VERSION" ]; then
      git clone --depth 1 --branch "$LLAMA_CPP_VERSION" https://github.com/ggml-org/llama.cpp.git "$SOURCE"
    else
      git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$SOURCE"
    fi
  fi
  # CPU by default: on the 8 GB card the GPU is kept for Nemotron and Cohere,
  # and Hy-MT is only the fallback behind DeepL. --hy-mt-cuda needs the CUDA
  # toolkit for WSL (docs/windows.md) and HY_MT_GPU_LAYERS=99 in .env.
  CUDA_FLAG=OFF
  if [ "$HY_MT_CUDA" = true ]; then
    CUDA_FLAG=ON
  fi
  cmake -S "$SOURCE" -B "$SOURCE/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_CURL=ON -DGGML_CUDA="$CUDA_FLAG" >/dev/null
  cmake --build "$SOURCE/build" --config Release -j "$(nproc)" --target llama-server
  sudo install -m 755 "$SOURCE/build/bin/llama-server" /usr/local/bin/llama-server
fi
if [ "$ACCEPT_LICENSE" = true ]; then
  mkdir -p "$ROOT/data/licenses"
  printf '{"model":"tencent/Hy-MT2-1.8B-GGUF","accepted_at":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$ROOT/data/licenses/hy-mt2.accepted.json"
  echo "Recorded Hy-MT2 model acceptance."
elif [ ! -s "$ROOT/data/licenses/hy-mt2.accepted.json" ]; then
  echo "Hy-MT is not enabled: review https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF and re-run with --accept-hy-mt-license."
fi

step "Nemotron (live speech recognition, CUDA)"
"$ROOT/scripts/install_nemotron_cuda.sh"

step "Cohere (accuracy check, CUDA)"
if ! hf auth whoami >/dev/null 2>&1; then
  echo "Sign in to Hugging Face first (the Cohere model is gated): hf auth login" >&2
  echo "Then re-run this script; finished steps are skipped." >&2
  exit 3
fi
"$ROOT/scripts/install_cohere_asr.sh"

if [ "${INSTALL_TTS:-false}" = true ]; then
  step "Spoken translation (Qwen3-TTS, CUDA)"
  "$ROOT/scripts/install_tts.sh"
fi

step "Done"
echo "Start everything with: scripts/windows/start_stack.sh"
echo "Then record the Cohere device check once (docs/windows.md, step 6)."
