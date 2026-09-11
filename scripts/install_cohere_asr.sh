#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
SOURCE="$ROOT/models/mlx-audio"
RUNTIME="$ROOT/models/cohere-asr-runtime"
MODEL=${COHERE_ASR_MODEL:-CohereLabs/cohere-transcribe-arabic-07-2026}
MLX_AUDIO_VERSION=${MLX_AUDIO_VERSION:-d28d68c6ac4e28f7d2d66007f640b06cf3fd8ceb}
SAVED_HF_TOKEN_PATH=$(
  uv run --project "$ROOT" python - <<'PY'
from huggingface_hub.constants import HF_TOKEN_PATH

print(HF_TOKEN_PATH)
PY
)

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "Cohere Arabic MLX requires an Apple-silicon Mac." >&2
  exit 1
fi

if ! uv run --project "$ROOT" python - "$MODEL" <<'PY'
import sys
from huggingface_hub import hf_hub_download

try:
    hf_hub_download(sys.argv[1], "config.json")
except Exception as exc:
    print(f"Model access is not available: {type(exc).__name__}", file=sys.stderr)
    raise SystemExit(1)
PY
then
  echo >&2
  echo "Accept Cohere's Hugging Face access form while signed into the" >&2
  echo "account used by 'hf auth login', then rerun this installer:" >&2
  echo "https://huggingface.co/$MODEL" >&2
  exit 3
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
export HF_HOME=${HF_HOME:-"$ROOT/models/huggingface"}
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
echo "Cohere Arabic installed. Run scripts/install_launchd_services.sh,"
echo "then profile it with scripts/check_cohere_asr.py."
