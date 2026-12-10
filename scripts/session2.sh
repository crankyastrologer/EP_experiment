#!/usr/bin/env bash
# session2.sh — 8x H100, <= 50 min: real EP, linear placement only, text only.
#
# Four default launches (+ optional ep8_no_eplb baseline for logging-overhead check):
#   ep8_frozen   DP=8, EPLB on but never rebalances (R=0, huge interval)
#   ep8_live     DP=8, EPLB with R=8, window/interval 64
#   ep4_frozen   DP=4, frozen
#   ep2_frozen   DP=2, frozen (only if time)
#   ep8_no_eplb  DP=8, EPLB completely disabled (optional throughput control)
#
# Replays real prompts from `data/samples_chat.jsonl` via `moe_ep.bench_replay`
# when available (matching Session 1 traces); falls back to `vllm bench serve
# --dataset-name random` if missing or if `USE_RANDOM=1`.
#
#   ./session2.sh                 # all four, in order
#   CONFIGS="ep8_frozen ep8_live" ./session2.sh
#   DRY_RUN=1 ./session2.sh
#
# Assumes vllm is on PATH (host or container), weights cached, and check_box.sh
# passed. Run check_box.sh with EXPECT_GPUS=8 EXPECT_NVLINK=1 first.

set -euo pipefail

REPO="${REPO:-$HOME/EP_experiment}"
DRY_RUN="${DRY_RUN:-0}"
BOOT_MIN="${BOOT_MIN:-50}"

MODEL="Qwen/Qwen3.6-35B-A3B-FP8"
REV="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
SERVED="qwen36"

OUT="${OUT:-$REPO/results/e7_ep/$(date -u +%Y%m%d-%H%M%S)}"
CONFIGS="${CONFIGS:-ep8_frozen ep8_live ep4_frozen ep2_frozen}"
NUM_PROMPTS="${NUM_PROMPTS:-200}"
MAX_TOKENS="${MAX_TOKENS:-256}"
MAX_CONC="${MAX_CONC:-32}"
REPLAY_SAMPLES="${REPLAY_SAMPLES:-$REPO/data/samples_chat.jsonl}"
USE_RANDOM="${USE_RANDOM:-0}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
if [ -d /usr/local/cuda/bin ]; then
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export PATH="/usr/local/cuda/bin:$PATH"
fi
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

say() { printf '\n== %s  %s\n' "$*" "$(date -u +%H:%M:%S)"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run() { printf '+ %s\n' "$*"; if [ "$DRY_RUN" != "1" ]; then "$@"; fi; }

FROZEN='{"num_redundant_experts":0,"step_interval":1000000000,"window_size":64,"log_balancedness":true,"log_balancedness_interval":1}'
LIVE='{"num_redundant_experts":8,"step_interval":64,"window_size":64,"log_balancedness":true,"log_balancedness_interval":1}'

gpus_for() {
  case "$1" in
    ep8_frozen|ep8_live|ep8_no_eplb) echo "0,1,2,3,4,5,6,7" ;;
    ep4_frozen)                      echo "0,1,2,3" ;;
    ep2_frozen)                      echo "0,1" ;;
    *) return 1 ;;
  esac
}

eplb_for() {
  case "$1" in
    ep8_live)    echo "$LIVE" ;;
    ep8_no_eplb) echo "" ;;
    *)           echo "$FROZEN" ;;
  esac
}

scrape_eplb() {
  local log="$1" csv="$2"
  if [ "$DRY_RUN" = "1" ]; then echo "+ parse EPLB lines -> $csv"; return 0; fi
  python - "$log" "$csv" <<'PY'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
pat = re.compile(r"EPLB step: (\d+).*?avg_tokens=([\d.]+), max_tokens=(\d+), balancedness=([\d.]+)")
rows = []
with open(src, errors="ignore") as fh:
    for line in fh:
        m = pat.search(line)
        if m:
            rows.append(m.groups())
with open(dst, "w") as fh:
    fh.write("step,avg_tokens,max_tokens,balancedness\n")
    for r in rows:
        fh.write(",".join(r) + "\n")
print(f"{len(rows)} EPLB records -> {dst}")
PY
}

run_config() {
  local name="$1" gpus ngpu log
  gpus="$(gpus_for "$name")" || die "unknown config $name"
  ngpu=$(awk -F, '{print NF}' <<< "$gpus")
  log="$OUT/$name.server.log"
  say "$name: DP=$ngpu gpus=$gpus"

  local eplb_cfg
  eplb_cfg="$(eplb_for "$name")"
  if [ "$DRY_RUN" = "1" ]; then
    echo "CUDA_VISIBLE_DEVICES=$gpus vllm serve $MODEL --data-parallel-size $ngpu ${eplb_cfg:+--enable-eplb }..."
    if [ "$USE_RANDOM" != "1" ] && [ -f "$REPLAY_SAMPLES" ]; then
      echo "python -m moe_ep.bench_replay --samples $REPLAY_SAMPLES --model $SERVED --num-prompts $NUM_PROMPTS --max-concurrency $MAX_CONC"
    else
      echo "vllm bench serve --model $SERVED --dataset-name random ..."
    fi
    return 0
  fi

  local eplb_args=()
  if [ -n "$eplb_cfg" ]; then
    eplb_args=(--enable-eplb --eplb-config "$eplb_cfg")
  fi

  CUDA_VISIBLE_DEVICES="$gpus" vllm serve "$MODEL" \
    --revision "$REV" \
    --served-model-name "$SERVED" \
    --tensor-parallel-size 1 \
    --data-parallel-size "$ngpu" \
    --enable-expert-parallel \
    --all2all-backend allgather_reducescatter \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.9 \
    "${eplb_args[@]}" \
    > "$log" 2>&1 &
  local pid=$!

  local ok=0
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:8000/health" >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 "$pid" 2>/dev/null; then break; fi
    sleep 5
  done
  if [ "$ok" != "1" ]; then
    echo "server did not become healthy; see $log" >&2
    tail -40 "$log" >&2 || true
    kill "$pid" 2>/dev/null || true
    return 1
  fi
  echo "healthy after $(( $(date +%s) - start_ts ))s" 2>/dev/null || true

  if [ "$USE_RANDOM" != "1" ] && [ -f "$REPLAY_SAMPLES" ]; then
    python -m moe_ep.bench_replay \
      --samples "$REPLAY_SAMPLES" \
      --model "$SERVED" \
      --num-prompts "$NUM_PROMPTS" \
      --max-tokens "$MAX_TOKENS" \
      --max-concurrency "$MAX_CONC" \
      --seed 0 \
      --json-out "$OUT/$name.bench.json" \
      > "$OUT/$name.bench.txt" 2>&1 || echo "replay bench failed; see $OUT/$name.bench.txt"
  else
    vllm bench serve \
      --model "$SERVED" \
      --tokenizer "$MODEL" \
      --dataset-name random \
      --num-prompts "$NUM_PROMPTS" \
      --random-input-len 512 \
      --random-output-len "$MAX_TOKENS" \
      --max-concurrency "$MAX_CONC" \
      --seed 0 \
      > "$OUT/$name.bench.txt" 2>&1 || echo "bench failed; see $OUT/$name.bench.txt"
  fi

  kill "$pid" 2>/dev/null || true
  pkill -TERM -P "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  for _ in $(seq 1 10); do
    curl -sf "http://127.0.0.1:8000/health" >/dev/null 2>&1 || break
    sleep 2
  done
  sleep 2
  scrape_eplb "$log" "$OUT/$name.eplb.csv"
}

main() {
  [ "$DRY_RUN" = "1" ] || { command -v vllm >/dev/null || die "vllm not on PATH"; command -v curl >/dev/null || die "curl missing"; mkdir -p "$OUT"; }
  say "session2 -> $OUT"

  if [ "$DRY_RUN" != "1" ]; then
    if [ "$BOOT_MIN" != "0" ] && command -v sudo >/dev/null 2>&1; then
      sudo shutdown -h "+$BOOT_MIN" 2>/dev/null || echo "shutdown timer not set"
      echo "box will shut down in $BOOT_MIN minutes"
    fi
    nvidia-smi -L | tee "$OUT/gpus.txt"
    nvidia-smi topo -m | tee "$OUT/topo.txt"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee -a "$OUT/gpus.txt"

    say "pre-cache FP8 weights (single process before DP=8)"
    python - "$MODEL" "$REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
print("cached", sys.argv[1], snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2]))
PY
  else
    echo "+ snapshot_download($MODEL)"
  fi

  for name in $CONFIGS; do
    start_ts=$(date +%s)
    run_config "$name" || echo "config $name FAILED"
  done

  say "summary"
  for f in "$OUT"/*.bench.txt; do
    [ -e "$f" ] || continue
    echo "-- $(basename "$f")"
    grep -E "Request throughput|Output token throughput|Mean TPOT|Mean TTFT|Mean ITL" "$f" || true
  done
  for f in "$OUT"/*.eplb.csv; do
    [ -e "$f" ] || continue
    echo "-- $(basename "$f")"
    awk -F, 'NR>1 {b+=$4; n++} END {if (n) printf "mean balancedness %.4f over %d records\n", b/n, n}' "$f"
  done

  if [ "$DRY_RUN" != "1" ] && [ -n "${TRACE_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
    say "upload Session 2 results"
    python - "$OUT" "$TRACE_REPO" "session2_e7_ep/$(basename "$OUT")" <<'PY'
import sys
from huggingface_hub import HfApi
src, repo, dst = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path=src, path_in_repo=dst, repo_id=repo, repo_type="dataset")
print("uploaded to", repo, dst)
PY
  fi
  say "done"
}

main "$@"
