#!/usr/bin/env bash
# preflight_cpu.sh - everything that can be checked without a GPU.
#
#   ./scripts/preflight_cpu.sh
#
# Runs the test suite, the toy trace, the E0a/E0c trust checks on the toy model,
# the E7b simulator on the newest toy trace, and a paraphrase dry run.

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY="${PY:-.venv/bin/python}"

echo "== pytest"
"$PY" -m pytest -q

echo "== toy capture"
"$PY" -m moe_ep.toy

echo "== E0a/E0c on the toy model"
"$PY" -m moe_ep.checks --toy --max-len 32 --chunk-size 8 \
  --out results/e0_checks_toy.json

echo "== E7b on the newest toy trace"
TRACE="$(ls -dt traces/toy-* 2>/dev/null | head -1 || true)"
if [ -z "${TRACE:-}" ]; then
  echo "no toy trace found" >&2
  exit 1
fi
"$PY" -m moe_ep.eplb_sim --trace "$TRACE" --out results/e7b_toy.csv \
  --gpus 4 --tokens-per-step 8 --window 4 --interval 4

echo "== paraphrase dry run"
"$PY" -m moe_ep.paraphrase --samples data/samples_chat_smoke.jsonl \
  --out results/paraphrase_dry.jsonl --n 3 --dry-run

echo "preflight OK"
