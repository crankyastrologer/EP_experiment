#!/usr/bin/env bash
# setup_local.sh — local WSL environment. Idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-python3.12}"
export PATH="$HOME/.local/bin:/snap/bin:/usr/local/bin:$PATH"
command -v "$PY" >/dev/null || { echo "need $PY"; exit 1; }
command -v uv  >/dev/null || { echo "need uv (https://docs.astral.sh/uv/)"; exit 1; }

if [ ! -d .venv ]; then
  uv venv .venv --python "$PY"
fi

# torch first, from the CUDA index; everything else from PyPI
uv pip install --python .venv/bin/python torch \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python \
  "transformers>=5.24,<6" datasets accelerate safetensors \
  "huggingface_hub>=0.30" numpy pandas pyarrow matplotlib pytest

.venv/bin/python - <<'PY'
import torch, transformers, sys
print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "cuda", torch.version.cuda)
print("cuda avail  ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device      ", torch.cuda.get_device_name(0),
          f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
print("transformers", transformers.__version__)
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("Qwen/Qwen3.6-35B-A3B")
print("model_type  ", getattr(cfg, "model_type", None), "| text:", cfg.text_config.model_type)
print("experts     ", cfg.text_config.num_experts, "top", cfg.text_config.num_experts_per_tok)
print("layers      ", cfg.text_config.num_hidden_layers, "| mtp:", cfg.text_config.mtp_num_hidden_layers)
PY

echo
echo "OK. next: .venv/bin/python -m pytest -q"
