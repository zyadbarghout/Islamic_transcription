#!/bin/sh
set -eu

: "${MOBIUS_ROOT:?Set MOBIUS_ROOT to a FluidInference/mobius checkout}"
: "${NEMOTRON_NEMO:?Set NEMOTRON_NEMO to the fine-tuned .nemo checkpoint}"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
CONVERTER="$MOBIUS_ROOT/models/stt/nemotron-asr-streaming-multilingual-0.6b/coreml/conversion_scripts"
OUTPUT=${NEMOTRON_COREML_OUTPUT:-"$ROOT/models/nemotron/finetuned-1120ms-fp16"}
CHUNK_FRAMES=${NEMOTRON_COREML_CHUNK_FRAMES:-112}
ATT_CONTEXT=${NEMOTRON_COREML_ATT_CONTEXT:-56,0}

if [ ! -f "$CONVERTER/convert_nemotron_multilingual.py" ]; then
  echo "Mobius multilingual converter not found: $CONVERTER" >&2
  exit 2
fi

cd "$CONVERTER"
uv sync
uv run python inspect_model.py --nemo-path "$NEMOTRON_NEMO" --target-lang ar-AR
uv run python convert_nemotron_multilingual.py \
  --nemo-path "$NEMOTRON_NEMO" \
  --output-dir "$OUTPUT" \
  --precision FLOAT16 \
  --att-context "$ATT_CONTEXT" \
  --chunk-mel-frames "$CHUNK_FRAMES"

echo "Core ML candidate written to $OUTPUT"
echo "Set NEMOTRON_MODEL_PATH=$OUTPUT only after parity and held-out evaluation pass."
