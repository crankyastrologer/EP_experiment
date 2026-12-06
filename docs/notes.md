# Lab notebook

Append-only. Every entry gets a date and an ID. Decisions record what was
chosen, why, what was rejected, and the evidence. Bugs record the symptom, the
cause, the fix, and what it cost. Nothing is rewritten after the fact; if a
decision changes, add a new entry that supersedes the old one.

The write-up is assembled from this file, so entries should be specific enough
to survive being quoted.

Format:

```
### D<n> — <short title>   (YYYY-MM-DD)
Decision:
Why:
Rejected:
Evidence:
Supersedes / superseded by:
```

---

## Decisions

### D1 — Work in WSL, repo at ~/EP_experiment   (2026-11-27)
**Decision:** all code, traces and analysis live in the WSL Ubuntu filesystem,
not under `/mnt/c`.
**Why:** the trace pipeline writes hundreds of MB and reads them back for
analysis; the 9p mount to Windows is much slower for that, and Linux paths make
the rented-box scripts identical to local ones.
**Rejected:** a Windows-side repo with WSL as an interpreter.
**Evidence:** 868 GB free on the WSL volume; `nvidia-smi` works inside WSL.

### D2 — Model: Qwen3.6-35B-A3B-FP8, not 3.5   (2026-11-27)
**Decision:** `Qwen/Qwen3.6-35B-A3B-FP8`, revision `c653bba4`.
**Why:** identical architecture to 3.5 (verified field by field), same 34.9 GB
FP8 size, same vLLM model classes, but the checkpoint is Nov 2026 (Qwen3.6 launched April
2026) and with no routing or placement study found for this revision. 3.5's
skew is already published with numbers (2608.13962: 6.77x hottest/mean, Gini
0.491).
**Rejected:** Qwen3.5-35B-A3B (covered), Qwen3.5-122B-A10B (122 GB breaks
single-H100 capture), GLM-5.2 (already measured by 2608.13962),
MiniMax-M3.1-Flash (licence/custom-code/mxfp8 risk), DeepSeek-V4-Flash (kept as
the CPU hash control).
**Evidence:** config diff identical on layers/experts/top-k/intermediate/shared/
pattern/MTP; 42 shards; 2.97M downloads.
**Risk accepted:** vLLM v0.34.0 shipped nine days after this checkpoint; smoke test
first.

**Correction (2026-12-06):** earlier drafts called `c653bba4` a 2026-11-07 model
release. That date is the checkpoint push, not the model launch: the Qwen card's
citation gives **April 2026** for Qwen3.6-35B-A3B (and says it follows the
February Qwen3.5 release). Fixed in README, `vllm-support.md` and
`changes-from-v2.md`. The experiment is unchanged; the revision hash is the
reproducibility anchor, and "new model" is not the novelty claim.

### D3 — Add modality as a first-class axis (Q7 / E8)   (2026-11-27)
**Decision:** trace image tokens as well as text, on synthetic charts.
**Why:** every published trace of this family is text, yet the model is a VLM.
Image patches are spatially correlated, so a batch of screenshots may concentrate
routing far harder than text; if so, a text-fitted placement is wrong for
production traffic. This is the most defensible uncovered area.
**Rejected:** "text only", as in plan v2.
**Evidence:** toy VLM rehearsal, 2 images, 8 image tokens captured, deterministic.

### D4 — Add phrasing stability (Q8 / E9)   (2026-11-27)
**Decision:** measure hot-set stability across paraphrases of the same question.
**Why:** placement is fitted offline and cached. If the hot set is lexical, the
fit is fragile; if semantic, caching is safe. No published study does this.
**Rejected:** prompt-perturbation via whitespace/system-prompt changes (weaker,
not semantically equivalent).

### D5 — E7 narrowed: `linear` placement only, text only   (2026-11-27)
**Decision:** the real EP run tests EP2/4/8 with EPLB frozen vs live, `linear`
only, text prompts only.
**Why:** vLLM v0.34.0's `--expert-placement-strategy round_robin` falls back to
`linear` unless the model has grouped routing (it has none) and other
constraints hold; there is no path to load greedy or replicated maps. EP is
text-only to keep the 50-minute run simple; vision routing is measured in HF.
**Rejected:** pretending the EP run validates placement strategies; it does not.
**Evidence:** `expert_map_manager.py:116-147`, `parallel.py:37`.

### D6 — Capture in HF eager, not in vLLM   (2026-11-27)
**Decision:** generate text with vLLM, then teacher-force prompt+response
through HuggingFace with forward hooks to get routing.
**Why:** vLLM runs CUDA graphs for decode; a Python forward hook fires during
graph capture, not on replay, and `.cpu()` inside it would break capture.
vLLM only exposes per-expert counts, not per-token ids.
**Rejected:** patching vLLM's fused MoE to write top-k ids into a static buffer
(possible, model-specific, too risky for a weekend).
**Evidence:** `nn.Module._call_impl` invokes hooks on the host after `forward`;
vLLM EPLB uses a device buffer (`expert_load_pass`) plus a host copy, which is
the graph-safe pattern.

### D7 — Dropless is verified, not assumed   (2026-11-27)
**Decision:** rely on routing being independent of batch composition.
**Why:** HF's `Qwen3_5MoeExperts.forward` processes every assigned token
(`torch.where` per expert); vLLM pads but never drops. So a token's top-8 depends
only on its own hidden state and rows can be re-batched in the simulator.
**Rejected:** assuming it from the architecture alone.
**Evidence:** HF modeling code; vLLM `moe_align_block_size` semantics.

### D8 — Null floors are simulated, not analytic   (2026-11-27)
**Decision:** every skew number is reported next to a simulated uniform-routing
floor at the same token count.
**Why:** the analytic normal approximation understates the floor at small T
(512 tokens: 1.71 analytic vs 1.78 simulated). At decode B=128 the floor is
2.63 (p99 3.25), which changes the interpretation of the published 6.77x:
about 28% of the visible excess is noise.
**Rejected:** quoting "6.77x" without a denominator.

### D9 — Placement simulation uses the measured cost curve   (2026-11-27)
**Decision:** `cost(n) = max(t_mem, a + b n)`, fitted on H100, applied per
expert per layer; replication splits tokens evenly across copies.
**Why:** decode is memory-bound and prefill is compute-bound; a token-count
model would get the decode regime wrong.
**Rejected:** cost proportional to tokens everywhere.

### D10 — Drop OLMoE as a required local check   (2026-11-27)
**Decision:** no OLMoE on the 4060.
**Why:** 14 GB in bf16, so only 4-bit fits, which perturbs routing and needs
bitsandbytes on WSL. Its job (sanity-check the analysis code on real routing) is
covered by the toy VLM and by E0a on the H100.
**Rejected:** 4-bit OLMoE (slow setup, weaker evidence).

### D11 — Trace destination: private HF dataset, fallback tarball   (2026-11-27)
**Decision:** upload traces to `<user>/ep-traces-3.6` (private) with `HF_TOKEN`;
keep a local tarball. Not final until the user confirms.
**Why:** inbound scp to a NAT'd laptop is fragile; 500 MB is trivial for HF.
**Rejected:** S3 (extra credentials), leaving artifacts only on the box (they
die with it).

### D12 — Predictions are pre-registered and not edited   (2026-11-27)
**Decision:** P1-P10 + G in the README are fixed before data. Changes go to
`docs/deviations.md` with a date and a reason.
**Why:** the entire value of the result is that the predictions were written
first. A post-hoc range is not a prediction.

### D13 — Capture design: render the template twice, one forward per sample   (2026-11-27)
**Decision:** `capture_text.py` renders the chat template with
`add_generation_prompt=True` and again with the assistant turn appended, asserts
the first is an exact prefix of the second, then runs one forward per sample
with `use_cache=False`.
**Why:** the prefix assertion is the only cheap way to know the generated/prompt
boundary is right; without it `is_generated` silently marks template tokens as
model output. One sample per forward keeps memory bounded for 262k-context
models and makes a failure attributable to one sample. Throughput is irrelevant
offline.
**Rejected:** batching samples with padding (padding tokens would enter the
routing counts and need masking; no benefit for capture).
**Evidence:** 4 unit tests against a fake model/tokenizer, including the prefix
mismatch and all-skipped cases.

### D14 — Hindi source: Aya → Hindi Wikipedia   (2026-11-27)
**Decision:** `wikimedia/wikipedia` config `20231101.hi`, first 2000 chars,
wrapped in "Summarize the following Hindi text in Hindi."
**Why:** Aya is too sparse for Hindi in a bounded stream: **10 matches in the
first 2000 rows** (top languages sin/tam/yor/zsm). Getting 500 would mean
streaming ~100k rows. Hindi Wikipedia is dense, clean, CC BY-SA, and one config.
**Rejected:** scanning Aya until 500 matches (slow, still biased by stream
order); translation corpora (not natural instructions).
**Evidence:** `--inspect` language scan; first Wikipedia row loads correctly.

### D15 — Vision capture: real processor, one image per forward, no generation   (2026-11-27)
**Decision:** `capture_vision.py` runs the real `Qwen3VLProcessor` on one image +
question at a time, takes modality from `mm_token_type_ids`, and captures only
the prompt + image tokens. 510 synthetic 512x384 charts (~108k image tokens).
**Why:** the processor determines the actual token layout (192 image tokens + 20
text tokens per chart), so approximating it would be measuring a different
model. No generation: mixing generated text into the modality comparison would
confound E8.
**Rejected:** generating captions first (extra stage, murkier comparison);
downscaling images to force a fixed token count (changes the real layout).
**Evidence:** `scripts/probe_vision.py` on the real processor: 212 input ids,
192 image tokens, grid 1x24x32.

### D16 — Cost floor from bandwidth, not from a single-expert launch   (2026-11-27)
**Decision:** `t_mem = expert_bytes / measured_HBM_bandwidth`; the slope `b`
comes from a linear fit (with intercept) to the matmul sweep at n >= 64, and
`a = 0`.
**Why:** a single-expert microbenchmark per launch pays 50-100 us of launch
overhead, which the fused kernel pays **once per layer, not once per expert**.
Using it as `t_mem` would charge decode up to 32x too much (32 experts per rank
at EP8). The physical floor is the weight read: 3.15 MB at HBM bandwidth.
**Rejected:** fitting `max(t_mem, a+bn)` directly to the per-launch curve; the
intercept absorbs launch overhead and `n_break` collapses to 0.
**Evidence (4060, bf16, sanity only):** 214 GB/s -> 29 us for 6.3 MB; slope
3.1 us/token; n_break ~ 10 tokens. H100 numbers are measured on the box.

### D17 — Sessions are stage dispatchers with a dry run   (2026-11-27)
**Decision:** `session1.sh` and `session2.sh` take `STAGE=` / `CONFIGS=`,
support `DRY_RUN=1`, log every stage to `results/run_*/`, and are rehearsed
locally before any rental.
**Why:** no exploring on a paid clock. Each stage is independently re-runnable,
so a failure costs one stage, not the session. `generate` is resumable by
sample id; capture is one trace per domain.
**Frozen EPLB config:** `num_redundant_experts=0`, `step_interval=1e9`,
`log_balancedness=true` — static linear placement with a per-step log, which is
the only way to get load numbers out of vLLM without patching it.
**Evidence:** both scripts pass `bash -n` and `DRY_RUN=1 ... all` locally;
`docs/runbook.md` has the exact docker commands.

### D18 — Hook copies stay on device until harvest   (2026-12-05)
**Decision:** the `RouterCapture` forward hook appends gate indices (and
optional weights) without a host copy; `take()` stacks all 40 layers and makes
**one** GPU->CPU transfer per sample.
**Why:** a blocking `.cpu()` inside the hook forces a CUDA sync once per layer,
40x per sample, draining the launch queue for a 320 B/token payload. Holding it
on device costs ~2.6 MB per 8k-token sample and removes every per-layer stall.
The hook still returns `None`, so the forward pass is untouched.
**Cost:** 40 Python calls + one transfer per sample, negligible against an
eager 35B forward. The dominant capture cost is eager mode and batch size 1,
not the hooks.
**Evidence:** 28 tests pass, toy captures byte-identical. H100 timing recorded
in Session 1 (`capture_*.log` has tokens and seconds).

---

## Bugs, surprises and fixes

### B1 — Torch install never happened; a file named `=4.57` appeared   (2026-11-27)
**Symptom:** venv had no packages, no error in the log, and `./=4.57` existed in
the repo root.
**Cause:** running `uv pip install ... "transformers>=4.57" ...` through
`wsl.exe bash -lc '...'` let the shell interpret `>` as redirection; the package
spec became `=4.57` and the install aborted quietly behind `| tail`.
**Fix:** run installs from script files (`scripts/setup_local.sh`), never inline
quoted commands. Deleted the stray file.
**Cost:** ~15 minutes and one confusing empty venv.

### B2 — `setup_local.sh` could not find `uv`   (2026-11-27)
**Symptom:** "need uv" from a non-interactive bash, though `uv` works in a shell.
**Cause:** `uv` is installed from snap at `/snap/bin`, which is not on the PATH
of a non-interactive `bash -lc`.
**Fix:** `export PATH="$HOME/.local/bin:/snap/bin:/usr/local/bin:$PATH"` at the
top of the script.

### B3 — `.venv/Scripts/uv.exe` does not exist   (2026-11-27)
**Symptom:** "The module '.venv' could not be loaded" on Windows.
**Cause:** `uv` creates a venv but does not install itself into it.
**Fix:** `uv pip install --python .venv/bin/python ...` (or `--python` on
Windows). Never assume a `uv` binary inside the venv.

### B4 — Toy VLM could not be built   (2026-11-27)
**Symptom:** `AttributeError: 'Qwen3_5MoeTextConfig' object has no attribute 'text_config'`.
**Cause:** a text config was passed where a top-level multimodal config is
required.
**Fix:** `Qwen3_5MoeConfig(text_config=..., vision_config=..., image_token_id=...)`,
then `Qwen3_5MoeForConditionalGeneration(top)`. 0.25M params.

### B5 — VLM forward demands `mm_token_type_ids`   (2026-11-27)
**Symptom:** transformers 5.24 raises "Multimodal data was passed ... but
`mm_token_type_ids` is missing".
**Cause:** M-RoPE needs per-token modality types: 0 text, 1 image, 2 video.
**Fix:** build `mm_token_type_ids` alongside `input_ids`. Only the image
placeholder run gets type 1; `vision_start`/`vision_end` must stay type 0 or the
group length no longer matches the vision feature count.

### B6 — Test imported `loads_from_routes` from the wrong module   (2026-11-27)
**Symptom:** one failing test.
**Cause:** the helper lives in `nulls.py`, not `metrics.py`.
**Fix:** import `nulls` in the test. Lesson: keep helpers in one place.

### B7 — `validate_trace` hard-coded 40 layers and top-8   (2026-11-27)
**Symptom:** the toy trace "failed" validation with `K=2, expected 8`.
**Cause:** real-model constants baked into a generic validator.
**Fix:** `validate_trace(..., exp_layers=40, exp_k=8)`; toy calls with 2/2.

### B8 — Analytic and simulated null floors disagree at 512 tokens   (2026-11-27)
**Symptom:** 1.71 analytic vs 1.78 simulated.
**Cause:** integer counts and the expected-max approximation; at small T the
distribution is far from normal.
**Fix:** quote the simulated number. Added a 128-token row when the B=128 decode
case turned out to be the relevant one.
**Consequence:** the published 6.77x is 3.5x the null excess, not 6.8x.

### B9 — `check_box.sh` underestimated download speed   (2026-11-27)
**Symptom:** 210 MB fetched in under 15 s reported as 14 MB/s.
**Cause:** dividing by the timeout instead of the measured elapsed time.
**Fix:** use curl's `%{speed_download}` directly.

### B10 — `round_robin` is silently downgraded in vLLM   (2026-11-27)
**Symptom:** none at runtime; discovered by reading source.
**Cause:** round-robin only applies to models with `num_expert_group > 1`, no
redundant experts, no EPLB, and a DeepEP/NIXL backend.
**Fix (plan):** treat it as simulated. This is also a legitimate upstream docs
issue: the flag accepts the value and warns in a log, rather than failing.
**Consequence:** the real EP run cannot validate the placement comparison.

### B11 — First null-floor estimate for B=128 was wrong   (2026-11-27)
**Symptom:** README initially said "~2.4x floor at B=128, so roughly a third to
two-thirds of the skew is noise".
**Cause:** eyeballed interpolation instead of simulating the actual 128-token
case.
**Fix:** simulated 2.63 (p99 3.25); corrected README, prior-art and
changes-from-v2 to "about 28% of the visible excess".
**Lesson:** the floor is cheap to simulate; never interpolate it.

### B12 — Nested quotes through `wsl.exe bash -lc` are unreliable   (2026-11-27)
**Symptom:** `python -c "..."` and `curl -w "..."` arrived mangled; one command
even created a file named `=4.57`.
**Cause:** Windows → WSL argument passing does not preserve nested quoting.
**Fix:** write a `.sh` or `.py` file and execute it; keep one level of quoting.
This is now the default for anything non-trivial.

### B13 — WSL has a 7.4 GB RAM cap   (2026-11-27)
**Symptom:** only 5.0 GB available; dataset loading will be the first thing to
OOM, not the GPU.
**Fix:** stream datasets; a `.wslconfig` with `memory=16GB` is the alternative.
**Note:** VRAM is not the constraint for local work (8.0 GB, 6.9 free).

### B14 — Chat-template tokenisation returned a BatchEncoding, not ids   (2026-11-27)
**Symptom:** every prompt tokenised to exactly **2 tokens** in the dry run.
**Cause:** transformers 5.x `apply_chat_template(tokenize=True)` returns a
`BatchEncoding` (batch of 1). `list(...)` gave an `Encoding` object, and `len`
gave 2. The fake-tokenizer unit tests could not catch it because the fake
returned a flat list.
**Fix:** a single `chatids.chat_ids()` helper normalises flat list / nested list
/ dict / object-with-`input_ids`; capture and generation both use it. Four
regression tests cover the shapes.
**Consequence:** this would have corrupted every trace on the H100, and only a
dry run with the real tokenizer found it. Dry-run with the real tokenizer is now
part of the pre-flight.

### B15 — Qwen3.6 renders a `<think>` block by default   (2026-11-27)
**Symptom:** the rendered prompt ends with `<|im_start|>assistant\n<think>\n`.
**Cause:** the chat template enables thinking unless told otherwise.
**Fix (decision):** keep it for the main run and log it; generated tokens are
the object of study, not answer quality. Revisit if `max_tokens` truncates
before any answer appears.

### B16 — `AutoProcessor` failed for images without torchvision   (2026-11-27)
**Symptom:** `ImportError: Qwen3VLVideoProcessor requires the Torchvision
library` while building the processor, even though only images are used.
**Cause:** the composite processor always constructs the video sub-processor.
**Fix:** install `torchvision==0.26.0+cu128` from the cu128 index; it must match
the torch build.
**Note:** this is a box-setup requirement for E8, not just local.

### B17 — `(uint8_array + 1) % 256` overflows under NumPy 2   (2026-11-27)
**Symptom:** `OverflowError: Python integer 256 out of bounds for uint8` in the
precision-check dry run.
**Cause:** NumPy 2 is strict about out-of-dtype Python scalars.
**Fix:** cast to int16, add, mod, cast back. Trivial but it stopped the dry run.

### D19 — 6 Dec prep: lock predictions, build the missing checks   (2026-12-06)
**Decision:** P1-P10 + G locked before any trace. Implemented determinism +
chunked-prefill checks (E0a/E0c), paraphrase generation (E9), and a CPU E7b
simulator for frozen vs live EPLB. Repo, CI and MIT license added.
**Why:** the GPU run is one block; everything that can fail without a GPU has to
fail now. The trust checks become results, not assumptions.
**Evidence:** 46 tests; toy chunked prefill 100% identical at 32 tokens / 4
chunks; paraphrase dry run builds 9 prompts; E7b toy run moves 8 entries =
25.2 MB under live.
**Caveat:** the toy validates the plumbing, not the 40-layer GDN/attention cache.
E0c on the real model is the check that matters.

---

## Measurements that changed the plan

| ID | Date | Measurement | Consequence |
|---|---|---|---|
| M1 | 11-27 | Qwen3.6 config identical to 3.5 | model swap is ~free |
| M2 | 11-27 | vLLM v0.34.0 defaults to CUDA 13.0.3 | driver >= 580.65 or the box is unusable |
| M3 | 11-27 | vLLM EPLB balancedness = mean/max **tokens per rank**, summed over layers | compare token-count imbalance, not cost imbalance, in E7 |
| M4 | 11-27 | Null floors: 2.63 @128, 1.37 @2048, 1.05 @100k | the noise share is quantifiable and large at decode |
| M5 | 11-27 | 3.6 FP8 ships as 42 shards, not 14 | more file opens at load; check_box URL updated |
| M6 | 11-27 | transformers 5.x chat template returns `BatchEncoding`; 3.6 renders `<think>` by default | one normalisation helper; thinking mode logged |
| M7 | 11-27 | 512x384 chart = 212 tokens (192 image + 20 text), grid 1x24x32; 510 charts ~ 108k image tokens | E8 meets the 100k-token rule |
| M8 | 11-27 | 4060 bf16: 214 GB/s, expert floor 29 us, slope 3.1 us/token, n_break ~10 | harness sanity only; H100 numbers decide |
| M9 | 12-06 | 46 tests; toy chunked prefill 100% identical (32 tokens, 4 chunks); E7b toy moves 8 entries = 25.2 MB under live | checks/sim plumbing works; H100 confirms |

---

## Open questions

- Does HF load the block-wise FP8 checkpoint? Ladder in README §8.
- Do the dataset schemas match the loaders? Verify with `--inspect` on first run.
- Where do traces land: HF dataset or tarball (D11)?
- Does 3.6 load in vLLM v0.34.0 with the 3.5 tokenizer/template?
- Does the DP frontend's request balancing swamp the expert-load signal?

---

## Session log

| Date | Where | What | Cost |
|---|---|---|---|
| 11-27 | local 4060 | env, hooks, toy text, toy VLM, null floors, docs | $0 |
| 11-27 | local 4060 | capture_text core + 4 tests (17 total) | $0 |
| 12-04 | local 4060 | data/generate/vision/precision/cost, session scripts, 28 tests | $0 |
| 12-06 | local 4060 | repo + CI + license, E0a/E0c, E9, E7b, 46 tests | $0 |
