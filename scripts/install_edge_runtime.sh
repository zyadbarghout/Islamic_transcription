#!/bin/sh
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ARGMAX_SOURCE="$ROOT/models/argmax-oss-swift"
WHISPERKIT_EDGE="$ROOT/native/whisperkit-edge"
NEMOTRON_EDGE="$ROOT/native/nemotron-edge"
ARGMAX_VERSION=${ARGMAX_VERSION:-v1.0.0}
VAD_DIR="$ROOT/models/silero-vad"
ACCEPT_LICENSE=false
REFRESH_CORPORA=false

for argument in "$@"; do
  case "$argument" in
    --accept-hy-mt-license) ACCEPT_LICENSE=true ;;
    --refresh-corpora) REFRESH_CORPORA=true ;;
    *)
      echo "Unknown option: $argument" >&2
      echo "Usage: $0 [--accept-hy-mt-license] [--refresh-corpora]" >&2
      exit 2
      ;;
  esac
done

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "The production edge runtime requires an Apple-silicon Mac." >&2
  exit 1
fi

for command in git swift uv npm curl; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Missing required command: $command" >&2
    exit 1
  fi
done

if ! command -v llama-server >/dev/null 2>&1; then
  if ! command -v brew >/dev/null 2>&1; then
    echo "Install llama.cpp or Homebrew before continuing." >&2
    exit 1
  fi
  brew install llama.cpp
fi

uv sync --project "$ROOT" --group data
REFERENCE_DB="$ROOT/data/references.sqlite"
CORPORA_READY=false
if [ "$REFRESH_CORPORA" = false ] && [ -s "$REFERENCE_DB" ]; then
  if "$ROOT/.venv/bin/python" - "$REFERENCE_DB" <<'PY'
import sqlite3
import sys

try:
    with sqlite3.connect(sys.argv[1], timeout=2) as db:
        quran = db.execute("SELECT COUNT(*) FROM quran_ayahs").fetchone()[0]
        hadith = db.execute("SELECT COUNT(*) FROM hadiths").fetchone()[0]
    raise SystemExit(0 if quran >= 6236 and hadith >= 100_000 else 1)
except sqlite3.Error:
    raise SystemExit(1)
PY
  then
    CORPORA_READY=true
  fi
fi
if [ "$CORPORA_READY" = true ]; then
  echo "Existing complete local reference snapshot found; skipping corpus rebuild."
  echo "Use --refresh-corpora only when an explicit corpus refresh is needed."
else
  uv run --project "$ROOT" --group data \
    python "$ROOT/scripts/import_open_hadith_data.py" \
    --database "$REFERENCE_DB"
  uv run --project "$ROOT" --group data \
    python "$ROOT/scripts/import_quranlab_hadith.py" \
    --database "$REFERENCE_DB" \
    --skip-official-citations
fi
npm ci --prefix "$ROOT/frontend-live"
npm run build --prefix "$ROOT/frontend-live"

if [ ! -d "$ARGMAX_SOURCE/.git" ]; then
  git clone --depth 1 --branch "$ARGMAX_VERSION" \
    https://github.com/argmaxinc/argmax-oss-swift.git \
    "$ARGMAX_SOURCE"
fi
(
  cd "$WHISPERKIT_EDGE"
  swift build -c release --product iltp-whisperkit-edge
)
(
  cd "$NEMOTRON_EDGE"
  swift package resolve
  "$ROOT/scripts/prepare_nemotron_runtime.sh"
  swift build -c release --product iltp-nemotron-edge
)

mkdir -p "$VAD_DIR"
if [ ! -s "$VAD_DIR/silero_vad.onnx" ]; then
  curl --fail --location \
    https://raw.githubusercontent.com/snakers4/silero-vad/master/src/silero_vad/data/silero_vad.onnx \
    --output "$VAD_DIR/silero_vad.onnx"
fi

if [ "$ACCEPT_LICENSE" = true ]; then
  mkdir -p "$ROOT/data/licenses"
  printf '{"model":"tencent/Hy-MT2-1.8B-GGUF","accepted_at":"%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "$ROOT/data/licenses/hy-mt2.accepted.json"
  echo "Recorded Hy-MT2 model acceptance for this venue."
else
  echo
  echo "HY-MT was not enabled."
  echo "Review https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF"
  echo "and rerun with --accept-hy-mt-license to enable local translation."
fi

echo
echo "Edge runtime installed. Run scripts/install_mac_app.sh, then start Bayān from Applications (nothing starts at login)."
