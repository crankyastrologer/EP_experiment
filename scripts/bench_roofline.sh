#!/usr/bin/env bash
# bench_roofline.sh — Standalone GPU roofline & fused-MoE knee benchmark (~2 min).
#
# Runs ONLY `moe_ep.bench_expert_mlp` (no model weights download, < 1 GB VRAM):
#   1. Single-expert CUDA-graph sweep (bf16 + fp8 if supported), n = 1..16384
#   2. Fused grouped-MoE sweep (vLLM fused_experts across 32 local experts), if vLLM is installed
#
# Outputs CSV, JSON, meta.json, and time-vs-n PNG plots to results/roofline_<tag>/
#
# Usage:
#   ./scripts/bench_roofline.sh              # auto-tags by GPU name
#   TAG=h100_sxm ./scripts/bench_roofline.sh
#   QUICK=1 ./scripts/bench_roofline.sh      # fast smoke test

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
OUT_DIR="${OUT_DIR:-$REPO/results/roofline_${TAG}}"
mkdir -p "$OUT_DIR"

EXTRA=()
if [ "${QUICK:-0}" = "1" ]; then
  EXTRA+=(--quick)
fi

echo "== GPU roofline benchmark -> $OUT_DIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true

echo ""
echo "== [1/3] Single-expert CUDA-graph sweep (bf16)"
"$PY" -m moe_ep.bench_expert_mlp --mode single --dtype bf16 "${EXTRA[@]}" \
  --out "$OUT_DIR/single_bf16" | tee "$OUT_DIR/single_bf16.log"

echo ""
echo "== [2/3] Single-expert CUDA-graph sweep (fp8 / auto)"
"$PY" -m moe_ep.bench_expert_mlp --mode single --dtype fp8 "${EXTRA[@]}" \
  --out "$OUT_DIR/single_fp8" | tee "$OUT_DIR/single_fp8.log" \
  || echo "NOTE: single fp8 unavailable on this GPU"

if "$PY" -c "import vllm" >/dev/null 2>&1; then
  echo ""
  echo "== [3/3] Fused grouped-MoE sweep (vLLM fused_experts, 32 local experts)"
  "$PY" -m moe_ep.bench_expert_mlp --mode fused --dtype fp8 --experts 32 "${EXTRA[@]}" \
    --out "$OUT_DIR/fused_fp8" | tee "$OUT_DIR/fused_fp8.log" \
    || echo "NOTE: fused fp8 unavailable; trying fused bf16"
  "$PY" -m moe_ep.bench_expert_mlp --mode fused --dtype bf16 --experts 32 "${EXTRA[@]}" \
    --out "$OUT_DIR/fused_bf16" | tee "$OUT_DIR/fused_bf16.log" \
    || echo "NOTE: fused bf16 unavailable"
else
  echo ""
  echo "== [3/3] vLLM not installed; skipping fused grouped-MoE sweep"
fi

echo ""
echo "== Summary ($OUT_DIR)"
"$PY" - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
print(f"{'Run':14s} {'Backend':15s} {'t_mem(us)':>10s} {'small_n(us)':>12s} {'n_break':>8s} {'knee_n':>8s} {'TFLOPS':>8s}")
for p in sorted(root.glob("*.meta.json")):
    d = json.loads(p.read_text())
    m = d["model"]
    t_mem = m["t_mem"] * 1000.0
    nb = (m["t_mem"] / m["b"]) if m["b"] > 0 else float("inf")
    knee = str(d.get("empirical_knee_n") or "none")
    print(f"{p.stem.replace('.meta',''):14s} {d['backend']:15s} {t_mem:10.2f} {d['measured_small_n_ms']*1000:12.2f} {nb:8.0f} {knee:>8s} {d['implied_tflops']:8.1f}")
PY
