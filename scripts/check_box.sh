#!/usr/bin/env bash
# check_box.sh — first command on every rented GPU box. Run before downloading
# anything or starting a container. Hard-fails on anything that would waste the
# session. Prints a pasteable report and writes it to ./check_box.log.
#
#   EXPECT_GPUS=1              single H100 (Session 1)
#   EXPECT_GPUS=8 EXPECT_NVLINK=1   EP node (Session 2)
#
# Exit codes: 0 all hard checks pass; 1 one or more hard checks failed.

set -uo pipefail

EXPECT_GPUS="${EXPECT_GPUS:-1}"
EXPECT_NVLINK="${EXPECT_NVLINK:-$([ "$EXPECT_GPUS" -gt 1 ] && echo 1 || echo 0)}"
MIN_DRIVER="${MIN_DRIVER:-580.65}"
ALLOW_DRIVER_LT_580="${ALLOW_DRIVER_LT_580:-0}"
WEIGHTS_DIR="${WEIGHTS_DIR:-/workspace}"
MIN_FREE_GB="${MIN_FREE_GB:-200}"
MIN_RAM_GB="${MIN_RAM_GB:-32}"
ALLOW2ALL="${ALLOW2ALL:-allgather_reducescatter}"

LOG="check_box.log"
: > "$LOG"
FAILS=0
WARNS=0

say()  { printf '%s\n' "$*" | tee -a "$LOG"; }
ok()   { printf 'PASS  %s\n' "$*" | tee -a "$LOG"; }
warn() { printf 'WARN  %s\n' "$*" | tee -a "$LOG"; WARNS=$((WARNS+1)); }
fail() { printf 'FAIL  %s\n' "$*" | tee -a "$LOG"; FAILS=$((FAILS+1)); }
sec()  { printf '\n== %s\n' "$*" | tee -a "$LOG"; }

say "check_box.sh  $(date -u +%Y-%m-%dT%H:%M:%SZ)  host=$(hostname)"
say "expect: gpus=$EXPECT_GPUS nvlink=$EXPECT_NVLINK driver>=$MIN_DRIVER"

# ---------------------------------------------------------------- GPU + driver
sec "GPU and driver"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  fail "nvidia-smi not found (driver not installed / not passed into container)"
else
  nvidia-smi -L 2>&1 | tee -a "$LOG"
  NG=$(nvidia-smi -L | grep -c '^GPU ')
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' \r')
  CUDA=$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -1 | awk '{print $3}')
  say "gpus=$NG driver=$DRV cuda_runtime_max=$CUDA"
  [ "$NG" -eq "$EXPECT_GPUS" ] && ok "gpu count = $EXPECT_GPUS" \
    || fail "gpu count $NG != expected $EXPECT_GPUS"

  dmajor=${DRV%%.*}; rest=${DRV#*.}; dminor=${rest%%.*}
  [ "$rest" = "$DRV" ] && dminor=0
  mmajor=${MIN_DRIVER%%.*}; mrest=${MIN_DRIVER#*.}; mminor=${mrest%%.*}
  [ "$mrest" = "$MIN_DRIVER" ] && mminor=0
  if [ -n "$dmajor" ] && { [ "$dmajor" -gt "$mmajor" ] || { [ "$dmajor" -eq "$mmajor" ] && [ "${dminor:-0}" -ge "${mminor:-0}" ]; }; }; then
    ok "driver $DRV satisfies CUDA 13 minimum ($MIN_DRIVER)"
  else
    if [ "$ALLOW_DRIVER_LT_580" = "1" ]; then
      warn "driver $DRV < $MIN_DRIVER: vllm/vllm-openai:v0.34.0 will NOT start; use CUDA-12 image or upgrade driver"
    else
      fail "driver $DRV < $MIN_DRIVER required by vllm v0.34.0 (CUDA 13.0.3). Destroy or use a CUDA-12 vLLM image."
    fi
  fi

  nvidia-smi --query-gpu=index,name,memory.total,clocks.max.sm,power.limit \
    --format=csv | tee -a "$LOG"

  # H100 80GB class check (allow 79.x GiB HBM)
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' \r')
  if [ "${MEM:-0}" -ge 75000 ]; then ok "gpu memory ${MEM} MiB"; else fail "gpu memory ${MEM} MiB < 75000 (not an 80GB class card)"; fi

  if nvidia-smi -q | grep -qi 'MIG Mode.*Enabled'; then
    warn "MIG enabled: EP/DP across MIG slices usually unsupported; use full GPUs"
  fi
fi

# --------------------------------------------------------------------- NVLink
sec "Topology"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi topo -m 2>&1 | tee -a "$LOG"
  if [ "$EXPECT_NVLINK" = "1" ]; then
    NVL=$(nvidia-smi topo -m | awk '/^GPU[0-9]+/{for(i=2;i<=NF;i++) if($i ~ /^NV[0-9]+$/) c++} END{print c+0}')
    NEED=$((EXPECT_GPUS * (EXPECT_GPUS - 1)))
    if [ "$NVL" -ge "$NEED" ]; then
      ok "NVLink on all $NEED ordered gpu pairs ($NVL NV entries)"
    else
      fail "NVLink entries $NVL < $NEED: node is not fully NVLink-connected; EP8 numbers would be PCIe-bound"
    fi
    # a single NV# size, so we notice asymmetric fabrics
    SIZES=$(nvidia-smi topo -m | grep -o 'NV[0-9]*' | sort -u | tr '\n' ' ')
    say "nvlink widths seen: $SIZES"
  fi
else
  fail "cannot check topology without nvidia-smi"
fi

# ---------------------------------------------------------------- disk + memory
sec "Disk and RAM"
if [ ! -d "$WEIGHTS_DIR" ]; then
  fail "$WEIGHTS_DIR does not exist; mount or set WEIGHTS_DIR before starting"
fi
for d in "$WEIGHTS_DIR" "$HOME" /tmp; do
  if [ -d "$d" ]; then
    FREE=$(df -BG --output=avail "$d" 2>/dev/null | tail -1 | tr -dc '0-9')
    say "$d free=${FREE:-?}G"
    if [ "$d" = "$WEIGHTS_DIR" ] && [ "${FREE:-0}" -lt "$MIN_FREE_GB" ]; then
      fail "$WEIGHTS_DIR has ${FREE}G free, need ${MIN_FREE_GB}G for the 35GB checkpoint + traces"
    fi
  fi
done
RAMG=$(free -g | awk '/^Mem:/{print $2}')
say "ram=${RAMG}G"
[ "${RAMG:-0}" -ge "$MIN_RAM_GB" ] && ok "ram ${RAMG}G" \
  || warn "ram ${RAMG}G < ${MIN_RAM_GB}G: 8 DP ranks loading a 35GB checkpoint will thrash page cache"
[ "$(ulimit -l)" = "unlimited" ] && ok "memlock unlimited" || warn "ulimit -l=$(ulimit -l) (DeepEP only; not needed for $ALLOW2ALL)"

# ------------------------------------------------------------------- download
sec "Download speed (HuggingFace, 15s sample)"
SPEED=""
if command -v curl >/dev/null 2>&1; then
  READ=$(curl -sL --max-time 15 -r 0-314572799 -o /dev/null \
    -w '%{speed_download} %{size_download} %{time_total}' \
    "https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/resolve/main/layers-0.safetensors" 2>/dev/null)
  BPS=$(printf '%s' "$READ" | awk '{print $1}')
  MB=$(printf '%s' "$READ" | awk '{print int($2/1000000)}')
  SECS=$(printf '%s' "$READ" | awk '{print $3}')
  if [ -n "${BPS:-}" ] && [ "${BPS%.*}" -gt 0 ] 2>/dev/null; then
    MBPS=$(( ${BPS%.*} / 1000000 ))
    say "downloaded ${MB} MB in ${SECS}s -> ~${MBPS} MB/s"
    if [ "$MBPS" -ge 200 ]; then ok "download ${MBPS} MB/s (35GB in ~3 min)"
    elif [ "$MBPS" -ge 50 ]; then warn "download ${MBPS} MB/s (35GB in ~12 min)"
    else fail "download ${MBPS} MB/s: too slow to pull 35GB inside the session"; fi
  else
    warn "HF ranged download returned nothing (blocked? token? try again)"
  fi
else
  warn "curl missing"
fi

# ---------------------------------------------------------------------- docker
sec "Container runtime"
if command -v docker >/dev/null 2>&1; then
  if docker info >/dev/null 2>&1; then
    ok "docker daemon reachable"
    docker image inspect vllm/vllm-openai:v0.34.0 >/dev/null 2>&1 \
      && ok "image vllm/vllm-openai:v0.34.0 cached" \
      || warn "image not cached; pull ~10GB before the clock matters"
  else
    fail "docker present but daemon not reachable (permissions?)"
  fi
else
  warn "no docker: run vLLM from a python env instead (slower to set up)"
fi

# --------------------------------------------------------------------- summary
sec "Summary"
say "failures=$FAILS warnings=$WARNS"
if [ "$FAILS" -eq 0 ]; then
  ok "box looks usable"
  say "next: export HF_HOME=$WEIGHTS_DIR/hf; run scripts/session1.sh (or session2.sh)"
  exit 0
else
  fail "do not start the session; destroy this box and pick another"
  exit 1
fi
