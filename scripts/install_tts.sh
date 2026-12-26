#!/bin/sh
set -eu

# Spoken translation: Qwen3-TTS in its own runtime (models/tts-runtime), so the
# speech recognisers' runtimes are never changed by it.
#   Mac (Apple silicon): MLX through mlx-audio, same pinned source as Cohere.
#   Linux/WSL2 (NVIDIA): PyTorch + Qwen's qwen-tts package on CUDA, or with
#   TTS_STREAMING=1 faster-qwen3-tts, whose first sound comes much sooner.
# Downloads the model once into the standard Hugging Face cache and checks it
# loads. See docs/spoken-translation.md.

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
RUNTIME="$ROOT/models/tts-runtime"
SOURCE="$ROOT/models/mlx-audio"
MLX_AUDIO_VERSION=${MLX_AUDIO_VERSION:-d28d68c6ac4e28f7d2d66007f640b06cf3fd8ceb}

case "$(uname -s)/$(uname -m)" in
  Darwin/arm64)
    BACKEND=mlx
    MODEL=${TTS_MODEL:-mlx-community/Qwen3-TTS-12Hz-0.6B-Base-bf16}
    ;;
  Linux/x86_64)
    BACKEND=cuda
    MODEL=${TTS_MODEL:-Qwen/Qwen3-TTS-12Hz-0.6B-Base}
    ;;
  *)
    echo "Spoken translation needs an Apple-silicon Mac or Linux/WSL2 with an NVIDIA GPU." >&2
    exit 1
    ;;
esac

if [ ! -x "$RUNTIME/bin/python" ]; then
  uv venv --python 3.12 "$RUNTIME"
fi
COMMON="fastapi==0.115.12 python-multipart==0.0.20 uvicorn[standard]==0.34.2 numpy soundfile"
if [ "$BACKEND" = mlx ]; then
  if [ ! -d "$SOURCE/.git" ]; then
    git clone https://github.com/Blaizzy/mlx-audio.git "$SOURCE"
  fi
  if [ "$(git -C "$SOURCE" rev-parse HEAD)" != "$MLX_AUDIO_VERSION" ]; then
    git -C "$SOURCE" fetch --depth 1 origin "$MLX_AUDIO_VERSION"
    git -C "$SOURCE" checkout --detach "$MLX_AUDIO_VERSION"
  fi
  # shellcheck disable=SC2086
  uv pip install --python "$RUNTIME/bin/python" "$SOURCE[tts]" $COMMON
else
  uv pip install --python "$RUNTIME/bin/python" \
    --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" \
    "torch>=2.7" "torchaudio>=2.7"
  # Both provide the module qwen_tts, so only one of them may be installed.
  if [ "${TTS_STREAMING:-0}" = 1 ]; then
    uv pip uninstall --python "$RUNTIME/bin/python" qwen-tts
    PACKAGE="faster-qwen3-tts==0.5.4"
  else
    uv pip uninstall --python "$RUNTIME/bin/python" faster-qwen3-tts qwen-tts-hf
    PACKAGE="qwen-tts"
  fi
  # shellcheck disable=SC2086
  uv pip install --python "$RUNTIME/bin/python" "$PACKAGE" $COMMON
fi

export HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-1}
if [ "$BACKEND" = mlx ] && [ -z "${TTS_MODEL:-}" ]; then
  # Phase 0 (docs/evaluation.md): 6-bit keeps up with both languages on an
  # M1 Pro where bf16 does not. Quantize the downloaded weights locally.
  QUANTIZED="$ROOT/models/qwen3-tts-0.6b-base-6bit"
  if [ ! -d "$QUANTIZED" ]; then
    SNAPSHOT=$("$RUNTIME/bin/python" -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))")
    "$RUNTIME/bin/python" -m mlx_audio.convert --hf-path "$SNAPSHOT" --mlx-path "$QUANTIZED" \
      -q --q-bits 6 --model-domain tts
  fi
  MODEL="$QUANTIZED"
fi
(cd "$ROOT" && TTS_MODEL="$MODEL" TTS_BACKEND="$BACKEND" "$RUNTIME/bin/python" - <<'PY'
import os

from scripts.tts_runtime import load_tts

engine = load_tts(os.environ["TTS_MODEL"], os.environ["TTS_BACKEND"])
print(f"{engine.model_id} loads ({engine.backend}); languages: {', '.join(engine.languages)}")
PY
)

mkdir -p "$ROOT/data/installs"
printf '{"model":"%s","backend":"%s","installed_at":"%s"}\n' \
  "$MODEL" "$BACKEND" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$ROOT/data/installs/tts.json"
echo "Spoken translation TTS installed ($BACKEND, $MODEL)."
