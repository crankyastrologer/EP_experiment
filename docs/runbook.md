# Runbook

Exact commands. Prices and hosts change; the shape does not.

## 0. Before renting anything (free)

```bash
cd ~/EP_experiment
./scripts/setup_local.sh
PYTHONPATH=src .venv/bin/python -m pytest -q
DRY_RUN=1 ./scripts/session1.sh all                  # the plan, no execution
DRY_RUN=1 ./scripts/session2.sh                      # four configs, no execution
```

## 0.5 Minimum instance spec

What the provider listing must satisfy, beyond "H100 SXM 80GB":

| Requirement | Why | Gate |
|---|---|---|
| **>= 200 GB free disk** (250 GB total) | 35 GB FP8 + 70 GB bf16 + ~30 GB container image + datasets/traces | `check_box.sh` hard-fails below 200 |
| **driver >= 580.65** | vLLM v0.34.0 is CUDA 13.0.3; older drivers cannot start the image | `check_box.sh` hard-fails |
| **download >= 50 MB/s** | 105 GB of weights must land inside the session | `check_box.sh` warns below, fails under 50 |
| 8 vCPU | capture is single-process; fine | none |
| 125 GB RAM | enough for the 70 GB bf16 load via mmap | `MIN_RAM_GB=32`; only 8-rank load thrashes |

Budget at $4.39/GPU-hr: Session 1 at 3 h = $13.17; Session 2 at
8 x $4.39 = $35.12/hr for 50 min = $29.27; total ~$42.44. A full 4 h Session 1
pushes it to ~$46.8, so cap Session 1 at ~3 h or accept a small overage.
Confirm billing granularity (per-minute vs rounded-up hour) before renting.

For Session 2, the same node scaled to 8 GPUs needs **full NVLink** and
preferably 16+ vCPU; 8 vCPU is one per DP rank and will be tight.

Two provider gotchas:

- Quoted "container disk" is **total**, but `check_box.sh` measures **free**.
  After the OS and image, a 200 GB total disk has ~180-190 GB free, so it fails
  the 200 GB gate. Take 250 GB (disk is ~$0.03/hr, so cents per session) or
  mount a separate 200 GB volume at `/workspace`.
- Pin `vllm/vllm-openai:v0.34.0`. A `vllm-latest` template can ship a different
  vLLM with changed EPLB flags and will not reproduce E7.
- Host CUDA 13.x is fine, including 13.2: the pinned image ships its own CUDA
  13.0.3 runtime and a newer driver is backward compatible. What matters is the
  driver version reported by `nvidia-smi`, not the toolkit label.
- Provider templates often recommend **40 GB at `/workspace`**, sized for their
  default small model. This project needs **250 GB** there: 105 GB of weights
  alone. Mount it at exactly `/workspace`; `HF_HOME` and the session scripts
  assume that path.

### Pod providers: getting a shell from the vLLM image

`vllm/vllm-openai` has `ENTRYPOINT ["vllm", "serve"]` (verified in
`docker/Dockerfile`), and a template's "start command" is usually just its
arguments. So `sleep infinity` becomes `vllm serve sleep infinity` and the pod
exits. Options, in order:

1. If the provider exposes an entrypoint override, set it to
   `/bin/bash -lc 'sleep infinity'`.
2. Otherwise use a base image with a bash entrypoint (CUDA 13.x) and install
   the pinned stack:
   `pip install vllm==0.34.0 transformers==5.24.1 --extra-index-url https://download.pytorch.org/whl/cu130`
   plus `datasets pandas pyarrow pillow matplotlib` and a matching `torchvision`.
3. Do **not** kill PID 1: if the container's main process is `vllm serve`,
   killing it stops the pod and you lose the session.

Never leave a template's `vllm serve --model ...` command: it downloads the
wrong (often gated) model, and `--enforce-eager` invalidates E7 throughput
numbers.

### Storage choice (Runpod)

- **Global volume**: $0.09/GB-month after the account-wide 100 GB free; charges
  are calculated once a day, so short use is prorated, not a monthly minimum.
  Requests are billed separately from the first one ($0.005/1k writes, creates,
  lists; $0.0005/1k reads). Object-backed: no permission bits, no atomic rename
  or hard links, eventual consistency, slower writes. Good for read-only
  weights, risky as an HF cache.
- **Network volume**: $0.07/GB-month, full POSIX and fast writes, but locked to
  one data center. Use this for `HF_HOME`; 150 GB covers both checkpoints.
- **Volume disk**: $0.10/GB-month running, $0.20 stopped, erased on pod
  termination. Scratch only, never for the weights.
- On a global volume `chmod +x` does not stick: invoke
  `bash scripts/session1.sh ...`, not `./scripts/session1.sh`.

## 1. Session 1 — 1x H100 SXM, <= 4 h

### If you have one 8-hour block

8 h on an 8-GPU node is ~8 x $4.39 x 8 = **~$281**, far outside the $45 budget.
Do one of these instead:

- **Preferred:** 3 h on 1x H100 (~$13) + 1 h on 8x H100 (~$35), same volume.
  Total ~$48 and you keep the buffer.
- **If the pod is fixed at 8 GPUs:** run Session 1 with
  `CUDA_VISIBLE_DEVICES=0` for ~3 h, then Session 2 on all 8 for ~1 h. Seven
  idle H100s cost ~$30/h, so do not leave it running for 8 h.
- **A single 1-GPU pod cannot run Session 2.** EP needs at least 2 GPUs;
  EP8 needs 8.

**On the host, first command, always:**

```bash
EXPECT_GPUS=1 MIN_FREE_GB=200 WEIGHTS_DIR=/workspace ./scripts/check_box.sh
# PASS required. Driver >= 580.65, 80GB card, >= 200GB free, download >= 50 MB/s.
```

**Start the container** (the image entrypoint is `vllm serve`, so override it):

```bash
docker run --gpus all --ipc=host --shm-size=16g --network host \
  --entrypoint bash -it \
  -v /workspace:/workspace \
  -v "$HOME/EP_experiment":/repo \
  -e HF_HOME=/workspace/hf \
  -e HF_TOKEN="$HF_TOKEN" \
  vllm/vllm-openai:v0.34.0
```

**Inside:**

```bash
cd /repo
pip install datasets pandas pyarrow pillow matplotlib  # usually present; cheap if not
python -c "import torchvision" || \
  pip install --index-url https://download.pytorch.org/whl/cu130 torchvision

REPO=/repo HF_HOME=/workspace/hf BOOT_MIN=240 \
  ./scripts/session1.sh env
REPO=/repo BOOT_MIN=240 ./scripts/session1.sh smoke      # tokenizer + image processor
REPO=/repo BOOT_MIN=240 ./scripts/session1.sh download   # 35GB FP8 + 70GB bf16
REPO=/repo BOOT_MIN=240 ./scripts/session1.sh data
REPO=/repo BOOT_MIN=240 ./scripts/session1.sh generate   # first real model load
```

At this point the run is viable. Continue while time remains:

```bash
REPO=/repo ./scripts/session1.sh capture      # 4 domains, ~400k tokens (single model load)
REPO=/repo ./scripts/session1.sh paraphrase   # 100 x 3 rewrites + base, prompt-only
REPO=/repo ./scripts/session1.sh vision       # 512 images (charts + dense heatmaps), ~98k image tokens
REPO=/repo ./scripts/session1.sh checks       # no-hook + determinism + chunked prefill
REPO=/repo ./scripts/session1.sh cost         # H100 cost model (~5 min; run before 70 GB bf16 pull)
REPO=/repo ./scripts/session1.sh precision    # FP8 vs bf16, ~2k tokens (downloads 70 GB bf16 here)
REPO=/repo TRACE_REPO=<you>/ep-traces-3.6 ./scripts/session1.sh pack
# Or run all GPU stages + pack in one command (skips CPU sim/analyze to save H100 billing):
#   REPO=/repo HF_HOME=/workspace/hf BOOT_MIN=200 TRACE_REPO=<you>/ep-traces-3.6 ./scripts/session1.sh gpu-only
# Then terminate the H100 and run CPU stages locally for free:
#   ./scripts/session1.sh cpu
```

Cut order if behind: full E9 to 50x2 -> Q4 -> E7 live (keep frozen) -> vision
last. Protect `checks` and `precision`; they are the trust story. Every stage is
resumable by re-running it; `generate` and `paraphrase` skip finished ids.

Teardown: `pack` first, then destroy the instance. Never "stop" it.

## 2. Session 2 — 8x H100 SXM, <= 50 min

**Host:**

```bash
EXPECT_GPUS=8 EXPECT_NVLINK=1 ./scripts/check_box.sh
# all 56 ordered pairs must show NV18, driver >= 580.65, >= 200GB free
```

**Container:** same as Session 1 with `--gpus all`, `HF_HOME` pointing at the
same persistent volume (weights are already cached).

```bash
cd /repo
CONFIGS="ep8_frozen ep8_live ep4_frozen ep2_frozen" \
  BOOT_MIN=50 ./scripts/session2.sh
```

Each config: start server (DP=k, EP, allgather_reducescatter), wait for
`/health`, run 200 random prompts at concurrency 32, scrape
`EPLB step ... balancedness=...`, kill. Four launches is the cap; drop `ep2`
first if time is short.

The only placements measured are `linear` plus vLLM's EPLB. Greedy,
round-robin and replication remain simulated; say so.

## 3. If a box fails the check

- Driver < 580.65: the v0.34.0 image will not start. Destroy it; do not debug.
- No NVLink: EP8 numbers would be PCIe-bound. Use it only for EP2/EP4, or destroy.
- Slow disk (< 50 MB/s): the 105GB of weights will eat the session. Destroy.

## 4. After the session

```bash
# artifacts are in results/run_*/artifacts.tgz, uploaded if TRACE_REPO was set
tar -tzf artifacts.tgz | head
PYTHONPATH=src .venv/bin/python -m moe_ep.trace_io traces/text_chat
```

Then: E1/E2/E3/E4 analysis on the laptop, then the write-up. Nothing in the
analysis needs a GPU.
