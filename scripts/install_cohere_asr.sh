#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SOURCE="$ROOT/models/mlx-audio"
RUNTIME="$ROOT/models/cohere-asr-runtime"
MODEL=${COHERE_ASR_MODEL:-CohereLabs/cohere-transcribe-arabic-07-2026}
MLX_AUDIO_VERSION=${MLX_AUDIO_VERSION:-d28d68c6ac4e28f7d2d66007f640b06cf3fd8ceb}
SAVED_HF_TOKEN_PATH=${HF_TOKEN_PATH:-"${HF_HOME:-$HOME/.cache/huggingface}/token"}

case "$(uname -s)/$(uname -m)" in
  Darwin/arm64) BACKEND=mlx ;;
  Linux/x86_64) BACKEND=cuda ;;
  *)
    echo "Cohere Arabic needs an Apple-silicon Mac (MLX) or Linux/WSL2 with an NVIDIA GPU (CUDA)." >&2
    exit 1
    ;;
esac
if [ "$BACKEND" = cuda ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is missing: install the NVIDIA Windows driver (WSL2 picks it up) first." >&2
  exit 1
fi

if ! hf download "$MODEL" config.json --quiet >/dev/null
then
  echo >&2
  echo "Accept Cohere's Hugging Face access form while signed into the" >&2
  echo "account used by 'hf auth login', then rerun this installer:" >&2
  echo "https://huggingface.co/$MODEL" >&2
  exit 3
fi

export HF_TOKEN_PATH=${HF_TOKEN_PATH:-"$SAVED_HF_TOKEN_PATH"}
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}

if [ "$BACKEND" = cuda ]; then
  # Same runtime path as on the Mac, so start_cohere_asr_server.sh is shared.
  if [ ! -x "$RUNTIME/bin/python" ]; then
    uv venv --python 3.12 "$RUNTIME"
  fi
  uv pip install --python "$RUNTIME/bin/python" \
    --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" \
    "torch>=2.7" "torchaudio>=2.7"
  uv pip install --python "$RUNTIME/bin/python" \
    "transformers>=4.57" "accelerate" "bitsandbytes>=0.45" "sentencepiece" "librosa" "soundfile" \
    "numpy<2.3" "huggingface_hub" \
    "fastapi==0.115.12" \
    "python-multipart==0.0.20" \
    "uvicorn[standard]==0.34.2"
  (cd "$ROOT" && "$RUNTIME/bin/python" - "$MODEL" <<'PY'
import sys
from scripts.cohere_cuda_runtime import load

load(sys.argv[1])
print("Cohere Arabic weights are downloaded and load on CUDA.")
PY
  )
  mkdir -p "$ROOT/data/installs"
  printf '{"model":"%s","backend":"cuda","installed_at":"%s"}\n' \
    "$MODEL" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$ROOT/data/installs/cohere-asr.json"
  echo
  echo "Cohere Arabic installed (CUDA). Start the stack with scripts/windows/start_stack.sh,"
  echo "then profile it with scripts/check_cohere_asr.py <55-65 s Arabic WAV>."
  exit 0
fi

if [ ! -d "$SOURCE/.git" ]; then
  git clone https://github.com/Blaizzy/mlx-audio.git "$SOURCE"
fi
git -C "$SOURCE" fetch --depth 1 origin "$MLX_AUDIO_VERSION"
git -C "$SOURCE" checkout --detach "$MLX_AUDIO_VERSION"

if [ ! -x "$RUNTIME/bin/python" ]; then
  uv venv --python 3.12 "$RUNTIME"
fi
uv pip install --python "$RUNTIME/bin/python" \
  "$SOURCE[stt]" \
  "fastapi==0.115.12" \
  "python-multipart==0.0.20" \
  "uvicorn[standard]==0.34.2"

export HF_TOKEN_PATH=${HF_TOKEN_PATH:-"$SAVED_HF_TOKEN_PATH"}
# Keep Hugging Face's standard per-user cache so every branch reuses the same
# multi-gigabyte model weights. A caller can still isolate the cache with
# HF_HOME when that is explicitly required.
# The model repository currently exposes one Xet pointer that older/newer
# hf-xet combinations can misparse. Standard authenticated HTTP downloads are
# slower but deterministic and resume from the same cache.
export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
"$RUNTIME/bin/python" - "$MODEL" <<'PY'
import sys
from mlx_audio.stt import load

load(sys.argv[1])
print("Cohere Arabic MLX weights are downloaded and loadable.")
PY

mkdir -p "$ROOT/data/installs"
printf '{"model":"%s","mlx_audio_commit":"%s","installed_at":"%s"}\n' \
  "$MODEL" \
  "$MLX_AUDIO_VERSION" \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > "$ROOT/data/installs/cohere-asr.json"

echo
echo "Cohere Arabic installed. Start Bayān (the app or scripts/bayan.sh start),"
echo "then profile it with scripts/check_cohere_asr.py."
