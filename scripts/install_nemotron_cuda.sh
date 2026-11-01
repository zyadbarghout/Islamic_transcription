#!/bin/sh
set -eu

# Nemotron streaming ASR on an NVIDIA GPU (the Windows PC under WSL2).
# Creates models/nemotron-cuda-runtime with PyTorch (CUDA) and NVIDIA NeMo,
# downloads the checkpoint and checks that it loads with the Arabic prompt.
# The Mac uses native/nemotron-edge instead (scripts/install_edge_runtime.sh).

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
RUNTIME="$ROOT/models/nemotron-cuda-runtime"
MODEL=${NEMOTRON_NEMO_MODEL:-nvidia/nemotron-3.5-asr-streaming-0.6b}
# EncDecRNNTBPEModelWithPrompt and PromptStreamingMixin are in NeMo's main
# branch; pin a commit here once one has been tested on the PC.
NEMO_PIP_SPEC=${NEMO_PIP_SPEC:-"nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main"}

if [ "$(uname -s)" != "Linux" ]; then
  echo "This installer is for Linux/WSL2 with an NVIDIA GPU. On a Mac use scripts/install_edge_runtime.sh." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1 && [ ! -x /usr/lib/wsl/lib/nvidia-smi ]; then
  echo "nvidia-smi is missing: install the NVIDIA Windows driver first (WSL2 picks it up)." >&2
  exit 1
fi

if [ ! -x "$RUNTIME/bin/python" ]; then
  uv venv --python 3.12 "$RUNTIME"
fi
uv pip install --python "$RUNTIME/bin/python" \
  --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}" \
  "torch>=2.7" "torchaudio>=2.7"
uv pip install --python "$RUNTIME/bin/python" \
  "$NEMO_PIP_SPEC" \
  "fastapi==0.115.12" \
  "uvicorn[standard]==0.34.2" \
  "websockets==16.1.1" \
  "python-dotenv==1.2.2"

cd "$ROOT"
NEMOTRON_NEMO_MODEL="$MODEL" "$RUNTIME/bin/python" - <<'PY'
import os

import torch
from nemo.collections.asr.models import ASRModel

name = os.environ["NEMOTRON_NEMO_MODEL"]
print(f"CUDA available: {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU'})")
model = ASRModel.restore_from(name) if name.endswith(".nemo") else ASRModel.from_pretrained(name)
prompts = model.cfg.get("model_defaults", {}).get("prompt_dictionary") or {}
print(f"Loaded {type(model).__name__}; ar-AR prompt index: {prompts.get('ar-AR')}")
if "ar-AR" not in prompts:
    raise SystemExit("The checkpoint has no ar-AR language prompt")
for method in ("set_inference_prompt", "_apply_prompt_to_encoded"):
    if not hasattr(model, method):
        print(f"Note: this NeMo has no {method}; the sidecar applies the prompt itself")
PY

mkdir -p "$ROOT/data/installs"
printf '{"model":"%s","nemo":"%s","installed_at":"%s"}\n' \
  "$MODEL" "$NEMO_PIP_SPEC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > "$ROOT/data/installs/nemotron-cuda.json"
echo
echo "Nemotron (CUDA) installed. scripts/start_nemotron_server.sh starts it on port 50062."
