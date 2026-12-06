# EP_experiment

How much of MoE routing skew survives the finite-batch noise floor — and does a
placement learned on one traffic mix survive a different modality and phrasing?

**Model: `Qwen/Qwen3.6-35B-A3B-FP8`**, revision `c653bba4` (checkpoint pushed
Nov 2026; Qwen3.6-35B-A3B released April 2026; base `345d467b`). 40 layers,
256 routed experts, top-8 + 1 shared, 34.9 GB block FP8. Architecturally
identical to Qwen3.5-35B-A3B; no routing or placement study exists for this
checkpoint, as far as I can find.

**Status 2026-12-06: predictions locked; no real traces yet; one GPU session
scheduled.** Sections 4 and 5 are the contract. Any change after data exists
goes in `docs/deviations.md` with a date and a reason.

Why this and not Qwen3.5: the skew measurement on 3.5 is already published
(arXiv 2608.13962, Alibaba/HKUST, Aug 2026: hottest/mean 6.77×, Gini 0.491,
top-8 share 15.4%). Repeating it would be a book report. See
`docs/prior-art.md` for exactly what is taken and what is not.

---

## 1. The question

Expert parallelism splits a MoE across GPUs; a step ends when the busiest GPU
finishes. Per-step imbalance has a floor: with a finite token batch, even a
perfectly uniform router produces a ragged load. Published work reports the
skew but subtracts no floor. That is the first gap.

The second gap is transfer. A placement is fitted on some traffic and deployed
on another. Every published study fits and evaluates on text from one or two
domains. This model is a **vision-language** model, and image tokens are
spatially correlated, so the traffic a deployed server sees is not the traffic
the placement was fitted on. Nobody has measured whether that matters.

- **Q1** How skewed is routing per layer, and how much is above the null floor
  at the same tokens per step?
- **Q2** Is the skew stable across batches, halves of a run, and text domains
  (chat, code, math, Hindi)?
- **Q3** How much does placement (and replicating hot experts) reduce max-GPU
  cost at EP2/4/8, in-domain on held-out data, cross-domain, and **cross-modal**?
- **Q4** Prefill vs decode: does the answer change when per-expert cost is
  memory-bound? Do generated tokens route differently from prompt tokens?
- **Q5** What does rebalancing cost in bytes and milliseconds, and when does it
  pay off?
- **Q6 (control)** Learned-router skew vs the deterministic token-frequency skew
  of DeepSeek-V4-Flash's hash-routed layers.
- **Q7 (new)** Do image tokens route like text? Is within-image routing more
  concentrated, and does a text-fitted placement survive image traffic?
- **Q8 (new)** Does the hot set survive paraphrasing the same question, or is it
  lexical? This decides whether an offline placement is safe to cache.

Plus three checks that make the traces trustworthy, reported as results rather
than footnotes: FP8-vs-bf16 routing agreement, chunked-prefill invariance, and
QLoRA-free determinism (same input, same top-8).

---

## 2. What is already verified (not assumed)

| Item | Fact | How |
|---|---|---|
| Model | 3.6 config identical to 3.5: 40 layers, 256 experts, top-8, expert int 512, shared 512, hidden 2048, 3 GDN + 1 attention per block, 1 MTP layer | HF `config.json`, 2026-11-27 |
| Arch string | `Qwen3_5MoeForConditionalGeneration` — vLLM routes it to the same classes as 3.5 | config + vLLM registry |
| Router hook | `model.model.language_model.layers[i].mlp.gate`, class `Qwen3_5MoeTopKRouter`, returns `(logits, weights, indices)` | transformers modeling code |
| Router weights | softmax over 256, top-8, renormalised to 1 | same |
| Checkpoint | 34.9 GB, **42 shards** (`layers-<i>.safetensors` + `outside.safetensors`), block FP8 128x128 | HF API |
| Expert size | 3.15 M params = 3.15 MB at FP8 | config arithmetic |
| Dropless | HF processes every assigned token (`torch.where` per expert); vLLM pads, never drops | HF code; vLLM FusedMoE |
| Datasets | ultrachat_200k, humaneval, mbpp, gsm8k, MATH-500, wikimedia/wikipedia (20231101.hi) — public, ungated | HF API |
| vLLM | v0.34.0 supports the arch and EPLB; only `linear` placement is loadable; `round_robin` silently falls back | `docs/vllm-support.md` |
| Vision path | `Qwen3_5MoeForConditionalGeneration` with `pixel_values` + `image_grid_thw`; image tokens interleave in the text sequence | modeling code |

Traps already identified: the VLM wrapper (use `model.language_model`), the MTP
layer (must be excluded or traces show 41 layers), and the fact that vLLM
v0.34.0 shipped **nine days after** 3.6 — so smoke-test loading before the full
sweep. None of these is assumed away.

---

## 3. Prior art in one paragraph

The basic measurement exists: 2608.13962 reports measured Qwen3.5-35B-A3B
decode traces (Alpaca + code, B ∈ {8, 64, 128}) with hottest/mean 6.77×, Gini
0.491, top-8 share 15.4%, hot-set persistence 40.1%, and active-expert union
growing 8 → 168.6 of 256 at B=64. JarvisLabs benchmarked EP on 4×H100 with this
family and found EPLB hurt throughput. LLEP, EasyBalance, FreeBalance and Weave
cover dynamic rebalancing. None of them subtract a sampling-noise floor, none
touch image or paraphrase traffic, and none test placement transfer across
modality. Details, exact numbers and caveats: `docs/prior-art.md`.

---

## 4. Pre-registered predictions

**Locked 2026-12-06, before any trace exists.** Changes after data goes in
`docs/deviations.md`, with a date and a reason.

Written before any trace exists. Ranges are what I expect to defend, not the
point estimate. Null = simulated floor at the same token count and batch shape.

| # | Prediction | Expected range | Falsified if |
|---|---|---|---|
| **P1** | Per-layer `expert_skew` (max/mean over 256), 100k in-domain tokens, median over 40 layers | **1.8-2.6** vs null **1.05** | median < 1.15, or fewer than half the layers above the null p99 |
| **P1b** | Template/special tokens change the picture | median skew moves ≤ 0.2; layer ranking Spearman > 0.95 | skew moves > 0.4 |
| **P1c** | 3.6 reproduces the 3.5 per-step signature at B=128 decode | hottest/mean **5-8.5×** (3.5: 6.77×), Gini 0.42-0.56 (0.491), top-8 share 13-18% (15.4%), null floor **2.63** (p99 3.25) | outside all three, or a 2× difference from 3.5 |
| **P2** | Stability, same domain, 50k per half | Spearman **0.90-0.98**, top-32 Jaccard 0.7-0.9 | < 0.7 (no stable structure; P3 dead) or > 0.99 (bug) |
| **P2b** | Stability across small batches | 2k-token batches 0.3-0.6; 8k 0.7-0.85 | 2k already at 0.8+ |
| **P2c** | Cross-domain | Spearman **0.55-0.8**; math-code highest, Hindi-English lowest; top-32 Jaccard 0.35-0.55 | all pairs < 0.3 |
| **P3** | EP8, prefill 2048 tokens/step: linear vs greedy-LPT | linear **1.15-1.30** (null ~1.08), greedy **1.09-1.16**, recovery **30-50%** | greedy never > 2% better, or recovery > 70% (leakage) |
| **P3b** | Scaling | EP4 recovery 20-40%, EP2 10-25% | EP2 beats EP8 |
| **P3c** | Cross-domain + replication | recovery halves cross-domain; top-8 replication +2-5% in-domain, 0-3% **loss** cross-domain | replication is free and general |
| **P4** | Decode is memory-bound | B=1: 2.0-3.0 with the same null floor; B=8: 1.2-1.4; B=32: < 1.15; > 90% of 32 local experts active at B=32 | decode mirrors prefill ordering at B ≤ 8 |
| **P4b** | Generated vs prompt tokens | per-layer skew differs < 0.2; generated more stable | generated 2× more skewed |
| **P5** | Rebalance cost | 3.15 MB per layer-expert; 5% of 10,240 = 512 moves = 1.6 GB; **4-8 ms** NVLink, **30-60 ms** PCIe | a move takes > 1 s |
| **P5b** | Break-even | 3% of a 10 ms step = 0.3 ms → **13-27 steps** NVLink, **100-200** PCIe | > 1000 steps on NVLink |
| **P6** | Hash control | max/mean **2.0-4.0** at 100k, half-split Spearman > 0.9, does not wash out with more tokens; placement recovery ~2× the learned case | hash sits at the null floor |
| **P7 (modality)** | Image tokens are more concentrated within a request but less stable across requests | hottest/mean at 256 image + 64 text tokens **8-15×**; across-image top-32 Jaccard **0.25-0.45** (text 0.6-0.8); text→image placement transfer recovers **< 10%** of the in-domain gain | vision ≈ text on all three |
| **P8 (phrasing)** | Part of the hot set is lexical | across-paraphrase top-32 Jaccard **0.5-0.75** vs 0.8-0.9 for same-phrasing batches; Spearman 0.6-0.85; skew magnitude within 10% | Jaccard > 0.85 (purely semantic) or < 0.35 (placement cannot be cached) |
| **P9 (quant)** | FP8 barely changes routing | top-8 set agreement **≥ 99%**, Jaccard ≥ 0.98 on 2k tokens; placement recovery loss < 5% | < 95% agreement |
| **P10 (chunking)** | Chunked prefill is routing-invariant | ≥ 99.9% identical top-8 sets between full prefill and 512-token chunks | > 1% differ |
| **G** | Where the money is | at decode B ≤ 8, **> 70%** of imbalance above 1.0 is the null floor; at prefill ≥ 2k systematic skew dominates | either half wrong |

### Null model, computed before looking

Uniform independent top-8 of 256 over T tokens. Per-expert count has mean `T/32`
and `sd/mean = sqrt(31/T)`; max over 256 ≈ `1 + 2.88 sd/mean`.

| tokens/step | sd/mean | analytic | **simulated mean (p99)** |
|---|---|---|---|
| 128 | 0.492 | 2.42 | **2.63 (3.25)** |
| 512 | 0.246 | 1.71 | **1.78 (2.13)** |
| 2,048 | 0.123 | 1.35 | **1.37 (1.52)** |
| 8,192 | 0.062 | 1.18 | **1.18 (1.24)** |
| 32,768 | 0.031 | 1.09 | **1.09 (1.13)** |
| 100,000 | 0.018 | 1.05 | **1.05 (1.06)** |

`results/null_floors.csv`, `scripts/null_floors.py`, seed 0. In decode,
"tokens per step" equals the batch size (one token per sequence), so the
published B=128 measurement sits on the **128 row: floor 2.63, p99 3.25**. The
published 6.77× is therefore 3.5× the null's excess above 1.0, not 6.8×: about
28% of the visible excess is sampling noise.

### Decision rules fixed in advance

- If **P1** fails (mild skew), the headline becomes "placement cannot fix
  noise". Publish it.
- If **P2** fails (no stable structure), drop static placement (E3) and move to
  dynamic rebalancing (E5).
- If **P7** fails (vision ≈ text), cross-modal transfer is a negative result and
  the novelty rests on the noise floor and phrasing.
- No prediction is edited after seeing data.

---

## 5. Measured vs simulated

| Thing | Status |
|---|---|
| Text routing traces | **measured**, teacher-forced hooks |
| Image-token routing traces | **measured**, same hooks, HF only |
| Cost model `max(t_mem, a+bn)` | **measured** on one H100 |
| Placement strategies (linear, round-robin, greedy, +replication) | **simulated** on real traces |
| EP2/4/8 throughput, TPOT, EPLB balancedness | **measured**, text-only, `linear` only |
| Rebalancing bytes/ms | **estimate**; only EPLB's own rearrange is measurable |

vLLM v0.34.0 exposes only `--expert-placement-strategy linear` for this model;
`round_robin` needs grouped routing and is downgraded. There is no path to load
a greedy map. So the EP run validates the cost model and aggregate imbalance,
not the placement comparison. Every placement number says "simulated".

---

## 6. Metrics, defined once

- `expert_skew(layer) = max_e load[e] / mean_e load[e]` over a window, with and
  without template tokens, split by `modality`.
- `gpu_imbalance(step) = max_g cost[g] / mean_g cost[g]`, mean and p99 over
  steps. Never max/mean of aggregate load.
- `null_floor`: same statistic under uniform top-8 at the same T and batch shape.
- `excess = observed - 1`; `recovery = (linear - strategy) / (linear - null)`,
  reported only when linear is clearly above the floor.
- `cost(n) = max(t_mem, a + b n)`, n = tokens to that expert in the step.
- Stability: Spearman, JS divergence, top-32 Jaccard, bootstrap 95% CIs over
  samples (not tokens).
- `transfer_recovery`: recovery on traffic B of a placement fitted on traffic A.

Shared expert excluded (runs on every GPU, cancels). Dropless, no capacity
factor. No comms model. Per-layer placements independent.

---

## 7. Experiments

Full definitions in `docs/experiments.md`. One line each:

- **E0** validation: capture matches the router, FP8/bf16 agreement, chunking.
- **E1** text skew vs null (4 domains, prefill and decode token sets).
- **E2** stability: halves, batch sizes, domains.
- **E3** placement at EP2/4/8; fit on half A, evaluate on held-out, cross-domain, mixed stream.
- **E4** prefill vs decode under `cost(n)`.
- **E5** rebalancing bytes, ms, break-even.
- **E6** DeepSeek-V4-Flash hash-routing control (CPU).
- **E7** real vLLM EP: linear only, EPLB frozen vs live, EP2/4/8, text-only.
- **E8** modality: image-token skew, within vs across image, text→image transfer.
- **E9** phrasing: paraphrase stability of the hot set.
- **E10 (optional)** 3.5 vs 3.6 on the same 20k tokens: does routing structure drift between generations?

---

## 8. Environment

- WSL2 Ubuntu (`~/EP_experiment`), 16 vCPU, **7 GB RAM cap**, RTX 4060 8 GB,
  driver 617.42. Python 3.12.3, torch 2.11.0+cu128, transformers 5.24.1.
- Rented: 1× H100 SXM (Session 1: traces + cost sweep + vision), 8× H100 SXM
  (Session 2, ≤ 50 min: real EP). CUDA 13.0.3 image needs driver ≥ 580.65;
  `scripts/check_box.sh` enforces it.
- Public checkpoints and datasets only. No employer data.

**Open risk, decided in advance:** HF may not load block-wise FP8. Ladder:
(1) HF-FP8; (2) HF-bf16 (70 GB, fits one 80 GB H100 at batch 1); (3) manual
block dequantisation, stated as "dequantised weights, not FP8 matmul rounding".
The rung used is recorded in `meta.json`.

**Second risk:** vision capture (`pixel_values`, `image_grid_thw`, interleaved
image tokens) is the only genuinely new engineering in this project. Rehearse
with two images on the 4060. If it fights, ship text + paraphrase and mark E8
as missing rather than fudging it.

---

## 9. Repo layout

```
EP_experiment/
  README.md                 question, predictions, scope
  docs/
    prior-art.md            what is published, with numbers, and what is not
    experiments.md          E0-E10, inputs/outputs/cost
    vllm-support.md         what vLLM v0.34.0 can and cannot do
    trace-format.md         on-disk layout, incl. modality
    runbook.md              exact commands for both rented sessions
    changes-from-v2.md      what changed from the 27 Nov plan, and why
    notes.md                lab notebook: decisions, bugs, measurements
    deviations.md           created only if a prediction changes
  scripts/
    check_box.sh            first command on every box; hard-fails
    setup_local.sh          WSL venv + deps
    null_floors.py          simulated null table
    probe_local.py          what the local box can run
    probe_vision.py         real-processor pre-flight for E8
    gen_charts.py           510 deterministic chart images + CSV
    session1.sh             traces + cost sweep, staged and resumable
    session2.sh             real EP: four launches, linear only
  src/moe_ep/
    hooks.py                router capture
    trace_io.py             write/read/validate
    chatids.py              chat-template tokenisation, one normalised shape
    data.py                 dataset registry + deterministic sampling
    generate.py             vLLM offline generation (resumable JSONL)
    capture_text.py         teacher-forced text capture (prefix-checked)
    capture_vision.py       image + question capture (real processor)
    bench_expert_mlp.py     cost(n) sweep: bandwidth floor + matmul slope
    precision_check.py      FP8 vs bf16 top-8 agreement
    checks.py               determinism + chunked-prefill invariance
    paraphrase.py           E9 rewrites, resumable, prompt-only capture
    eplb_sim.py             E7b window/interval EPLB simulation (CPU)
    analysis.py             E1/E2/E3/E8/E9 CPU analysis -> CSV + JSON
    metrics.py              skew, imbalance, stability, recovery
    placement.py            linear / round-robin / greedy / replication
    costs.py                cost-model fit
    nulls.py                uniform null
    toy.py                  toy text-MoE rehearsal
    toy_vlm.py              toy vision rehearsal (2 images, interleaved)
  tests/                    52 passing
  traces/ results/ data/    gitignored
  docs/deviations.md        empty until a prediction changes
  .github/workflows/ci.yml  pytest on push
  LICENSE                   MIT
```

---

## 10. Status (Sun 6 Dec) checklist

- [x] model, config, router path, datasets, vLLM limits verified
- [x] check_box.sh written; fails as intended on a 4060
- [x] toy 3.5-MoE config runs on the 4060; hooks deterministic
- [x] null floors simulated
- [x] prior art reviewed (`docs/prior-art.md`)
- [x] **predictions locked 2026-12-06**
- [x] model swapped to 3.6 in the scripts that exist
- [x] vision path rehearsed locally: toy VLM, 2 images, 8 image tokens, hooks see them
- [ ] 3.6 FP8 + vision smoke-tested on hardware (tonight)
- [x] text capture core written and tested
- [x] dataset loaders + prompt sampling; schemas verified against the live Hub
- [x] generation script written; tokenizer dry run passes, vLLM path untested
- [x] vision capture written and tested; real processor pre-flight passes (192 image tokens/chart)
- [x] cost-model bench written; local bf16 smoke passes (harness only)
- [x] precision check written; comparison logic tested
- [x] paraphrase generator written; prompt-only capture tested
- [x] determinism + chunked-prefill checks written; toy chunked == full
- [x] E7b EPLB simulator written; unit-tested on synthetic loads
- [x] session1.sh / session2.sh written; `bash -n` and DRY_RUN pass locally
- [x] repo, CI and LICENSE
- [ ] provider accounts + card (yours)

---

## 11. Reproduction

```bash
cd ~/EP_experiment
./scripts/setup_local.sh
.venv/bin/python -m pytest -q
PYTHONPATH=src .venv/bin/python -m moe_ep.toy
PYTHONPATH=src .venv/bin/python scripts/null_floors.py

# CPU preflight for the trust checks and the E7b simulator
PYTHONPATH=src .venv/bin/python -m moe_ep.checks --toy --max-len 32 --chunk-size 8
PYTHONPATH=src .venv/bin/python -m moe_ep.eplb_sim \
  --trace traces/<toy-trace> --out results/e7b_toy.csv \
  --gpus 4 --tokens-per-step 8 --window 4 --interval 4

EXPECT_GPUS=8 EXPECT_NVLINK=1 ./scripts/check_box.sh
```

Every session script writes exact versions, seeds, shas and `nvidia-smi topo -m`
to `results/run_<timestamp>/env.txt`.

---

## 12. Honesty rules

- "Simulated" on every placement number that vLLM cannot load.
- Results are for this model, this revision, these datasets.
- No employer data, no customer numbers, public artefacts only.
- Predictions are not edited; deviations are dated and explained.
- The claim is only ever what the data supports, including "mostly noise".
