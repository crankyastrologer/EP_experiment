#!/usr/bin/env bash
# run_perfect_bench.sh — Bulletproof serving-kernel benchmark on 1x H100 SXM (or A100/L40S).
#
# Run inside a `vllm/vllm-openai` container (torch, numpy, vllm pre-installed;
# ZERO 35 GB model download needed!).
#
# Runs:
#   1. Fused vLLM `fused_experts` roofline (FP8 + bf16, 32 local experts, CUDA-graphed)
#   2. Direct real-trace kernel replay (if `traces/` is present; Half A fit -> Half B eval)
#   3. Full-layer Amdahl breakdown (QKV+O, SDPA, router, shared expert, routed MoE)
#
# Usage:
#   ./scripts/run_perfect_bench.sh
#   TRACES=/workspace/traces ./scripts/run_perfect_bench.sh
#   DTYPE=bf16 ./scripts/run_perfect_bench.sh        # e.g. on A100 SXM
#   QUICK=1 ./scripts/run_perfect_bench.sh           # ~2 min smoke test

set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-python}"
if [ -x "$REPO/.venv/bin/python" ] && [ "${PY}" = "python" ]; then
  PY="$REPO/.venv/bin/python"
fi

export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl}"

GPU_TAG="$("$PY" -c 'import torch, re; name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "nogpu"; print(re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"))')"
TAG="${TAG:-$GPU_TAG}"
OUT_DIR="${OUT_DIR:-$REPO/results/perfect_${TAG}}"
TRACES="${TRACES:-$REPO/traces}"
DTYPE="${DTYPE:-fp8}"
mkdir -p "$OUT_DIR"

EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then
  EXTRA+=(--quick)
fi

echo "== Perfect Serving-Kernel Benchmark -> $OUT_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$OUT_DIR/gpu.txt" || true
"$PY" -c 'import torch, vllm; print("torch:", torch.__version__, "cuda:", torch.version.cuda, "vllm:", vllm.__version__)' | tee -a "$OUT_DIR/gpu.txt"

"$PY" -m moe_ep.bench_serving_kernel \
  --step all \
  --traces "$TRACES" \
  --dtype "$DTYPE" \
  --out "$OUT_DIR" \
  "${EXTRA[@]}" 2>&1 | tee "$OUT_DIR/run.log"

TAR="$REPO/results/perfect_${TAG}.tgz"
tar -czf "$TAR" -C "$REPO/results" "perfect_${TAG}"
echo ""
echo "== Done! Packed results -> $TAR ($(du -h "$TAR" | cut -f1))"
echo "Copy $TAR back to your local machine, or paste $OUT_DIR/run.log."
