#!/bin/sh
set -eu

# Optional CUDA path. It is deliberately separate from the local production
# runtime and refuses a dataset whose benchmark-exclusion audit is missing.
: "${NEMO_ROOT:?Set NEMO_ROOT to an NVIDIA NeMo-Speech checkout}"
: "${NEMOTRON_NEMO:?Set NEMOTRON_NEMO to the source .nemo checkpoint}"
: "${ASR_TRAINING_ROOT:?Set ASR_TRAINING_ROOT to the generated dataset root}"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TRAIN_MANIFEST="$ASR_TRAINING_ROOT/train.jsonl"
VAL_MANIFEST="$ASR_TRAINING_ROOT/validation.jsonl"
METADATA="$ASR_TRAINING_ROOT/dataset-metadata.json"
OUTPUT_ROOT=${ASR_FINETUNE_OUTPUT_ROOT:-"$ROOT/training/runs/nemotron-sermon-v1"}
PYTHON=${PYTHON:-python}

for path in "$NEMOTRON_NEMO" "$TRAIN_MANIFEST" "$VAL_MANIFEST" "$METADATA"; do
  if [ ! -e "$path" ]; then
    echo "Required input is missing: $path" >&2
    exit 2
  fi
done

"$PYTHON" - "$METADATA" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("benchmark_overlap_count") != 0:
    raise SystemExit("Refusing contaminated training data")
if not payload.get("evaluation_sermons_excluded"):
    raise SystemExit("Benchmark-exclusion audit is missing")
PY

"$PYTHON" "$ROOT/scripts/check_cuda_asr_cluster.py" --require-ready

if [ ! -d "$NEMO_ROOT/nemo" ]; then
  echo "NeMo Python package not found below NEMO_ROOT: $NEMO_ROOT" >&2
  exit 2
fi

export PYTHONPATH="$NEMO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$PYTHON" "$ROOT/scripts/finetune_nemotron_prompt.py" \
  --model "$NEMOTRON_NEMO" \
  --train-manifest "$TRAIN_MANIFEST" \
  --validation-manifest "$VAL_MANIFEST" \
  --output "$OUTPUT_ROOT" \
  --epochs "${ASR_FINETUNE_EPOCHS:-12}" \
  --batch-size "${ASR_FINETUNE_BATCH_SIZE:-8}" \
  --learning-rate "${ASR_FINETUNE_LEARNING_RATE:-0.00001}"
