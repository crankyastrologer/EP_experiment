# Experiments E0-E10

Each entry: question, inputs, method, output artefact, cost, failure mode. The
plan is sized for **Session 1 ≤ 4 h on one H100** and **Session 2 ≤ 50 min on
eight**. If Session 1 overruns, cut in the order marked CUT below.

Model `Qwen/Qwen3.6-35B-A3B-FP8` rev `c653bba4` unless stated.

---

## E0 — Validation (must pass before any result is quoted)

**E0a capture correctness.** One 2k-token sample: hook output vs a clean
no-hook forward. Requirement: identical top-8 sets for every token and layer.
Hand-check 3 prompts. Cost: minutes.

**E0b FP8 vs bf16.** Same 2k tokens through FP8 and bf16 weights. Report top-8
set agreement per layer (mean, min), Jaccard, and how many tokens change at
least one expert. This is P9. Cost: one bf16 70 GB load, ~30 min on one H100.
CUT: drop to 500 tokens if the session is behind.

**E0c chunked prefill.** One 4k prompt: full forward vs four 1k chunks, same
final token. Compare top-8 sets per position. This tests an assumption every
trace-based simulator makes. Cost: minutes. This is P10.

Output: `results/e0_validation.json` plus a short paragraph in the write-up.

---

## E1 — Text skew vs the null floor

**Question:** per-layer `expert_skew`, and how far above the same-T null.

Data: 100k tokens per domain (chat, code, math, Hindi), prompt + generated,
fixed seeds. Token sets: all, prompt-only, generated-only, no-template.

Method: `metrics.expert_load` per layer; `expert_skew`; null floor from
`nulls.expert_skew_floor` at the same token count (and at the same *per-step*
count for the decode view). Report median, IQR, p99 across 40 layers; every
number next to its floor.

Output: `results/e1_skew.csv`, `figures/e1_skew_vs_null.png`.

Cost: capture time only (Session 1); analysis on CPU.

---

## E2 — Stability

**Question:** is the load vector stable across halves, batches, and domains?

Method per layer: Spearman, JS divergence, top-32 Jaccard. Split by
(a) early/late half of each domain, (b) synthetic 2k/8k-token batches,
(c) domain pairs. Bootstrap 95% CIs over samples, not tokens.

Output: `results/e2_stability.csv`, heatmap of domain-pair Spearman.

Cost: CPU.

---

## E3 — Placement simulation (the core)

**Question:** how much max-GPU cost does placement remove at EP2/4/8, and does
it survive held-out, cross-domain and cross-modal traffic?

Strategies: `linear` (vLLM's only real option), `round_robin`, `greedy` (LPT on
the cost model), `greedy + top-N replication` at equal memory.

Protocol:
1. Fit placement on half A of a domain.
2. Evaluate on half B (in-domain), on each other text domain (cross-domain),
   and on image traffic (cross-modal, E8).
3. Also a mixed-traffic stream with a fixed domain ratio.

Report `gpu_imbalance` mean and p99, `recovery` against the null floor, and
`transfer_recovery` for each (fit, eval) pair.

Label: **simulated** everywhere. vLLM cannot load any of these except linear.

Output: `results/e3_placement.csv`, `figures/e3_transfer_matrix.png`.

Cost: CPU. This is where the headline number comes from.

---

## E4 — Prefill vs decode

**Question:** does the ranking of strategies change when cost per expert is
memory-bound instead of compute-bound?

Method: cost model from Session 1 (`costs.py`), tokens per step ∈ {1, 8, 32,
128, 256, 2048}. Active experts per step, `gpu_imbalance` per strategy.

Prediction P4: at B ≤ 8 the floor explains >70% of imbalance; at 2k prefill the
systematic part dominates.

Output: `results/e4_regimes.csv`, `figures/e4_imbalance_vs_batch.png`.

---

## E5 — Rebalancing cost and break-even

**Question:** bytes, milliseconds, and how many steps until a move pays back?

Method: 3.15 MB per layer-expert; count moves between the fitted placement and
the deployed one; divide by measured or assumed link bandwidth (NVLink and PCIe
cases separately). Compare with per-step savings from E3/E4. Label **estimate**.

Output: `results/e5_breakeven.csv`, one chart with break-even contours.

---

## E6 — Hash-routing control (CPU only)

**Question:** how does learned-router skew compare with deterministic
token-frequency skew?

Data: DeepSeek-V4-Flash `tid2eid` for the hash-routed layers, same four text
datasets, tokenised with the DeepSeek tokenizer.

Method: exact expert load from the frozen table; same skew-vs-null and
stability analysis; half-split and cross-domain. No GPU.

Caveat to verify first: which layers are hash-routed and where `tid2eid` lives
in the checkpoint.

Output: `results/e6_hash_vs_learned.csv`.

---

## E7 — Real EP run (Session 2, 8× H100, text only)

**Question:** does the trace-based prediction order the configurations
correctly, and what does the balancedness trace show?

Configs, four launches maximum:
1. EP8, EPLB frozen (`num_redundant_experts=0`, `step_interval=1e9`,
   `log_balancedness=true`), linear.
2. EP8, EPLB live (`num_redundant_experts=8`, `window_size=64`,
   `step_interval=64`), linear.
3. EP4, EPLB frozen.
4. EP2, EPLB frozen, if time.

Fixed replay of the same prompts and concurrency; throughput, TPOT, per-step
balancedness. `--all2all-backend allgather_reducescatter`,
`--enable-expert-parallel`, `--data-parallel-size k`, `--tensor-parallel-size 1`,
`--language-model-only` (verify the flag exists in v0.34.0).

Predictions compared: ordering of EP2/4/8 and EPLB on/off; the aggregate
balancedness from traces vs the EPLB log. Only `linear` is measured. Text only —
say so.

Output: `results/e7_ep/` (logs + env.txt + plots), one paragraph comparing
predicted and measured ordering.

---

## E8 — Modality (new)

**Question:** do image tokens route differently, and does a text-fitted
placement survive them?

Data, in order of preference:
1. **Synthetic charts**, generated deterministically with matplotlib (fixed
   seed, **510 images**, 3 chart types). No licence issue, fully reproducible, and
   representative of the "screenshot/document" traffic that VLMs actually see.
   At 212 tokens each (192 image + 20 text) that is ~108k tokens.
2. A public document/chart set (DocVQA, ChartQA) **only if the licence permits
   redistribution** of derived traces; check before use.

Capture: 100 images with a fixed question ("Describe the trend…" / "What is the
maximum?"), 256-1,024 image tokens each depending on grid. Record `modality`,
`image_id`, and the image grid in `token_meta`/`meta`.

Analysis:
- within-image concentration: per-image `expert_skew`, vs text at matched token
  count;
- across-image stability: top-32 Jaccard between images (same chart type and
  different types);
- cross-modal transfer: placement fitted on text (E3 half A) evaluated on image
  steps;
- image tokens vs the text tokens in the same request.

Prediction P7. Output: `results/e8_modality.csv`,
`figures/e8_within_vs_across.png`.

Failure mode: if the HF vision path fights (processor, `image_grid_thw`,
interleaving), ship without E8 and say so. Do not silently drop image tokens.

---

## E9 — Phrasing (new)

**Question:** is the hot set semantic or lexical?

Data: 100 chat questions, each rewritten 3 ways by a pinned small model at
temperature 0, seed 0 (logged). The rewritten CSV is committed so the set is
reproducible without re-running the generator. Alternatively a human-written
paraphrase set if a suitably licensed one exists.

Method: capture all 400 prompts; per layer compare top-32 Jaccard and Spearman
across paraphrases vs across same-wording batches of equal size. Also compare
skew magnitude.

Prediction P8. Output: `results/e9_paraphrase.csv`.

Why it matters: a placement is fitted offline and cached. If the hot set is
lexical, the fit is fragile; if it is semantic, caching is safe. This is the
most directly actionable result for a serving team.

CUT: if Session 1 is behind, cut E9 to 50 questions × 2 rewrites.

---

## E10 — Generation drift (optional, cheap)

**Question:** does routing structure change between Qwen3.5 and Qwen3.6, which
share an architecture?

Method: the same 20k tokens through both checkpoints; compare per-layer load
vectors (Spearman), top-32 Jaccard, and skew. Cost: one extra model load
(35 GB) and ~10 min. Only if Session 1 is ahead of schedule.

Why it is interesting: it turns "we used the new model" into a measured
statement about how stable routing is across a model generation.

---

## Session budget

**Session 1 (1× H100, 240 min cap)**

| Stage | Budget |
|---|---|
| box check, image pull, weights download | 30 |
| vLLM smoke test (text + image) | 15 |
| generation for 4 text domains | 20 |
| text capture (400k tokens) | 40 |
| vision capture (100 images) | 25 |
| paraphrase capture | 15 |
| bf16 load + P9 check | 35 |
| cost-model sweep | 20 |
| copy artefacts off, teardown | 15 |
| buffer | 25 |

**Session 2 (8× H100, 50 min cap):** four launches at 8-10 min each including
startup, plus 10 min buffer.

## Definition of done for the weekend

- E0 passes, or the failing check is documented.
- E1/E2 with null floors and CIs, four domains.
- E3 transfer matrix incl. cross-modal, **labelled simulated**.
- E4 regime chart.
- E7 measured EP ordering vs predicted, or a stated reason it is missing.
- E8/E9 if time; explicitly marked missing if not.
- Every chart reproducible from a committed script and a committed seed.
