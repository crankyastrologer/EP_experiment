#!/usr/bin/env bash
# session1.sh — one H100, <= 4 h: traces, vision, precision, cost model.
#
# Runs INSIDE the vLLM container (needs vllm, transformers, datasets, PIL,
# torchvision) with the repo mounted. Run check_box.sh on the host first.
#
#   STAGE=env ./session1.sh              # one stage
#   ./session1.sh all                    # everything, in order
#   DRY_RUN=1 ./session1.sh all          # print the plan, run nothing
#
# Env:
#   REPO=~/EP_experiment        repo location
#   HF_HOME=/workspace/hf       persistent cache (must survive the box)
#   TRACE_REPO=<user>/ep-traces-3.6   private HF dataset for upload (optional)
#   HF_TOKEN=...                needed for upload
#   BOOT_MIN=240                self-destruct timer; 0 disables
#   KEEP_WEIGHTS=0              store gate weights (doubles trace size)
#   N_PER_DOMAIN=500

set -euo pipefail

REPO="${REPO:-$HOME/EP_experiment}"
STAGE="${1:-all}"
DRY_RUN="${DRY_RUN:-0}"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

MODEL="Qwen/Qwen3.6-35B-A3B-FP8"
REV="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
BF16_MODEL="Qwen/Qwen3.6-35B-A3B"
BF16_REV="345d467b117d1fd5eda9b879a5988de9ae5f47a7"
N="${N_PER_DOMAIN:-500}"
N_PARAPHRASE="${N_PARAPHRASE:-100}"
KEEP_WEIGHTS="${KEEP_WEIGHTS:-0}"
BOOT_MIN="${BOOT_MIN:-0}"

RUNDIR="${RUNDIR:-$REPO/results/run_$(date -u +%Y%m%d-%H%M%S)}"
export RUNDIR
mkdir -p "$RUNDIR" "$REPO/traces" "$REPO/data" "$REPO/results"

say()  { printf '\n== %s  %s\n' "$*" "$(date -u +%H:%M:%S)"; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
run()  { printf '+ %s\n' "$*"; [ "$DRY_RUN" = "1" ] || "$@"; }

# --------------------------------------------------------------------- stages
stage_env() {
  say "env"
  if [ "$DRY_RUN" = "1" ]; then echo "+ write env.txt, set shutdown timer"; return 0; fi
  {
    echo "date_utc $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host $(hostname)"
    echo "repo $REPO"
    echo "hf_home $HF_HOME"
    uname -a
    nvidia-smi -L || true
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    nvidia-smi topo -m || true
    python -c 'import sys, torch, transformers; print("python", sys.version.split()[0]); print("torch", torch.__version__, "cuda", torch.version.cuda); print("transformers", transformers.__version__)' || true
    python -c 'import vllm; print("vllm", vllm.__version__)' || echo "vllm MISSING"
    df -h "$HF_HOME" "$REPO" || true
    free -g || true
  } 2>&1 | tee "$RUNDIR/env.txt"
  if [ "$BOOT_MIN" != "0" ]; then
    if command -v sudo >/dev/null 2>&1; then
      sudo shutdown -h "+$BOOT_MIN" 2>/dev/null || echo "shutdown timer not set (container?)"
      echo "box will shut down in $BOOT_MIN minutes"
    fi
  fi
  python - <<'PY'
import importlib
for m in ("torch", "transformers", "vllm", "datasets", "pandas", "PIL", "torchvision"):
    try:
        importlib.import_module(m)
        print("ok     ", m)
    except Exception as e:
        print("MISSING", m, type(e).__name__, e)
PY
}

stage_smoke() {
  say "smoke: tokenizer + processor (no weights)"
  if [ "$DRY_RUN" = "1" ]; then echo "+ gen_charts --per-type 1"; echo "+ probe_vision"; return 0; fi
  python "$REPO/scripts/gen_charts.py" --out "$REPO/data/vision" --per-type 1
  python "$REPO/scripts/probe_vision.py" 2>&1 | tee "$RUNDIR/smoke_vision.txt"
}

stage_download() {
  say "download weights"
  if [ "$DRY_RUN" = "1" ]; then echo "+ snapshot_download($MODEL, $BF16_MODEL)"; return 0; fi
  python - "$MODEL" "$REV" "$BF16_MODEL" "$BF16_REV" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo, rev in ((sys.argv[1], sys.argv[2]), (sys.argv[3], sys.argv[4])):
    p = snapshot_download(repo_id=repo, revision=rev)
    print("cached", repo, p)
PY
}

stage_data() {
  say "sample prompts"
  for d in chat code math hindi; do
    run python -m moe_ep.data --domain "$d" --n "$N" --seed 0 --window 5000 \
      --out "$REPO/data/samples_${d}.jsonl" 2>&1 | tee -a "$RUNDIR/data.log"
  done
}

stage_generate() {
  say "generate responses (vLLM)"
  for d in chat code math hindi; do
    run python -m moe_ep.generate \
      --samples "$REPO/data/samples_${d}.jsonl" \
      --out "$REPO/data/gen_${d}.jsonl" \
      --model "$MODEL" --revision "$REV" \
      --max-tokens 256 --max-model-len 8192 --seed 0 \
      2>&1 | tee -a "$RUNDIR/generate_${d}.log"
  done
}

stage_capture() {
  say "capture text routing (HF eager + hooks)"
  extra=""
  if [ "$KEEP_WEIGHTS" = "1" ]; then extra="--keep-weights"; fi
  for d in chat code math hindi; do
    run python -m moe_ep.capture_text \
      --samples "$REPO/data/gen_${d}.jsonl" \
      --out "$REPO/traces/text_${d}" \
      --model "$MODEL" --revision "$REV" \
      --max-len 8192 --limit "$N" $extra \
      2>&1 | tee -a "$RUNDIR/capture_${d}.log"
  done
}

stage_vision() {
  say "charts + image capture"
  if [ "$DRY_RUN" = "1" ]; then echo "+ gen_charts 510"; echo "+ capture_vision"; return 0; fi
  python "$REPO/scripts/gen_charts.py" --out "$REPO/data/vision" --per-type 170
  run python -m moe_ep.capture_vision \
    --csv "$REPO/data/vision/charts.csv" \
    --out "$REPO/traces/vision" \
    --model "$MODEL" --revision "$REV" \
    2>&1 | tee -a "$RUNDIR/capture_vision.log" \
    || echo "WARNING: vision capture failed; continuing" >&2
}

stage_paraphrase() {
  say "E9 paraphrases (generate + prompt-only capture)"
  run python -m moe_ep.paraphrase \
    --samples "$REPO/data/samples_chat.jsonl" \
    --out "$REPO/data/paraphrase.jsonl" \
    --model "$MODEL" --revision "$REV" \
    --n "$N_PARAPHRASE" --variants 3 \
    2>&1 | tee -a "$RUNDIR/paraphrase_gen.log" \
    || echo "WARNING: paraphrase generation failed; continuing" >&2
  run python -m moe_ep.capture_text \
    --samples "$REPO/data/paraphrase.jsonl" \
    --out "$REPO/traces/paraphrase" \
    --model "$MODEL" --revision "$REV" \
    --max-len 4096 \
    2>&1 | tee -a "$RUNDIR/capture_paraphrase.log" \
    || echo "WARNING: paraphrase capture failed; continuing" >&2
}

stage_checks() {
  say "trust checks: determinism + chunked prefill (E0a/E0c)"
  samples="$REPO/data/gen_chat.jsonl"
  if [ ! -f "$samples" ]; then samples="$REPO/data/samples_chat.jsonl"; fi
  run python -m moe_ep.checks \
    --samples "$samples" \
    --out "$REPO/results/e0_checks.json" \
    --model "$MODEL" --revision "$REV" \
    --limit 2 --max-len 4096 --chunk-size 1024 \
    2>&1 | tee -a "$RUNDIR/checks.log" \
    || echo "WARNING: trust checks failed; continuing" >&2
}

stage_sim() {
  say "E7b: simulate frozen vs live EPLB on the traces (CPU)"
  if [ "$DRY_RUN" = "1" ]; then
    echo "+ moe_ep.eplb_sim traces/text_chat (decode + prefill)"
    return 0
  fi
  for d in chat code math hindi; do
    t="$REPO/traces/text_${d}"
    [ -d "$t" ] || continue
    python -m moe_ep.eplb_sim --trace "$t" --out "$REPO/results/e7b_${d}_decode.csv" \
      --gpus 8 --tokens-per-step 128 --window 64 --interval 64 \
      2>&1 | tee -a "$RUNDIR/e7b.log" \
      || echo "WARNING: e7b ${d} decode failed; continuing" >&2
    python -m moe_ep.eplb_sim --trace "$t" --out "$REPO/results/e7b_${d}_prefill.csv" \
      --gpus 8 --tokens-per-step 2048 --window 64 --interval 64 \
      2>&1 | tee -a "$RUNDIR/e7b.log" \
      || echo "WARNING: e7b ${d} prefill failed; continuing" >&2
  done
  if [ -d "$REPO/traces/vision" ]; then
    python -m moe_ep.eplb_sim --trace "$REPO/traces/vision" \
      --out "$REPO/results/e7b_vision.csv" \
      --gpus 8 --tokens-per-step 256 --window 64 --interval 64 \
      2>&1 | tee -a "$RUNDIR/e7b.log" \
      || echo "WARNING: e7b vision failed; continuing" >&2
  fi
}

stage_analyze() {
  say "E1/E2/E3/E8/E9 analysis (CPU)"
  if [ "$DRY_RUN" = "1" ]; then echo "+ moe_ep.analysis"; return 0; fi
  if [ ! -d "$REPO/traces/text_chat" ]; then
    echo "no text traces; skipping analysis"
    return 0
  fi
  cost=""
  if [ -f "$REPO/results/cost_model_h100.json" ]; then
    cost="--cost-model $REPO/results/cost_model_h100.json"
  fi
  python -m moe_ep.analysis --traces "$REPO/traces" --out "$REPO/results/analysis" \
    --gpus 8 --strategy greedy $cost 2>&1 | tee -a "$RUNDIR/analysis.log" \
    || echo "WARNING: analysis failed; continuing" >&2
}

stage_precision() {
  say "FP8 vs bf16 routing (P9)"
  run python -m moe_ep.precision_check \
    --samples "$REPO/data/samples_chat.jsonl" \
    --out "$REPO/results/precision" \
    --limit 8 --max-len 4096 \
    --fp8-model "$MODEL" --fp8-revision "$REV" \
    --bf16-model "$BF16_MODEL" --bf16-revision "$BF16_REV" \
    2>&1 | tee -a "$RUNDIR/precision.log" \
    || echo "WARNING: precision check failed; continuing" >&2
}

stage_cost() {
  say "cost model sweep"
  run python -m moe_ep.bench_expert_mlp --dtype auto \
    --out "$REPO/results/cost_model_h100" 2>&1 | tee -a "$RUNDIR/cost.log" \
    || echo "WARNING: cost sweep failed; continuing" >&2
}

stage_pack() {
  say "pack and upload"
  if [ "$DRY_RUN" = "1" ]; then echo "+ tar + upload"; return 0; fi
  TAR="$RUNDIR/artifacts.tgz"
  tar -czf "$TAR" -C "$REPO" traces results data 2>/dev/null || \
    tar -czf "$TAR" -C "$REPO" traces results
  sha256sum "$TAR" | tee "$RUNDIR/artifacts.sha256"
  du -h "$TAR" | tee -a "$RUNDIR/env.txt"
  if [ -n "${TRACE_REPO:-}" ] && [ -n "${HF_TOKEN:-}" ]; then
    python - "$TAR" "$TRACE_REPO" "$(basename "$RUNDIR")" <<'PY'
import sys
from huggingface_hub import HfApi
tar, repo, run = sys.argv[1], sys.argv[2], sys.argv[3]
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_file(path_or_fileobj=tar, path_in_repo=f"{run}/artifacts.tgz", repo_id=repo, repo_type="dataset")
print("uploaded to", repo, run)
PY
  else
    echo "TRACE_REPO/HF_TOKEN not set; artifacts remain at $TAR"
  fi
}

# ----------------------------------------------------------------------- main
if [ "$DRY_RUN" != "1" ]; then
  mkdir -p "$HF_HOME"
  [ -d "$REPO" ] || die "repo not found at $REPO"
  command -v python >/dev/null || die "python not on PATH"
fi

case "$STAGE" in
  env)       stage_env ;;
  smoke)     stage_smoke ;;
  download)  stage_download ;;
  data)      stage_data ;;
  generate)  stage_generate ;;
  capture)   stage_capture ;;
  paraphrase) stage_paraphrase ;;
  vision)    stage_vision ;;
  checks)    stage_checks ;;
  precision) stage_precision ;;
  cost)      stage_cost ;;
  sim)       stage_sim ;;
  analyze)   stage_analyze ;;
  pack)      stage_pack ;;
  all)
    stage_env
    stage_smoke
    stage_download
    stage_data
    stage_generate
    stage_capture
    stage_paraphrase
    stage_vision
    stage_checks
    stage_precision
    stage_cost
    stage_sim
    stage_analyze
    stage_pack
    ;;
  *) die "unknown stage '$STAGE' (env|smoke|download|data|generate|capture|paraphrase|vision|checks|precision|cost|sim|analyze|pack|all)" ;;
esac

say "done: $STAGE"
echo "run dir: $RUNDIR"
