# Part 2: Does a Learned MoE Placement Survive the Real World? Domains, Images, Phrasing, and Numerical Drift

*Continuation of [Part 1](part1_skew_cost_and_real_ep.md). All traces measured on `Qwen/Qwen3.6-35B-A3B-FP8` (rev `c653bba4`, 1,065,668 tokens). Placement transfer numbers are **simulated** on real traces (half A fit → held-out half B per-step evaluation).*

---

## 1. The transfer problem

Part 1 showed that on H100 FP8, small `512`-intermediate experts are HBM-bound and Gloo-staged EPLB rearranges take 4.6–6.5 seconds — so live rebalancing hurt real 8× H100 throughput by 10.2%.

Suppose instead you are in a **compute-bound** regime (larger batches, larger experts, or bf16) where token count directly drives GPU time (`cost(n) = n`), and you fit a **static offline placement** on logged traffic to avoid runtime move overhead. Does that placement survive when deployed traffic shifts to:
1. A different **text domain** (or a mixed stream)?
2. **Image tokens** in this vision-language model?
3. **Paraphrased versions** of the exact same user questions?
4. Different **quantization (FP8 vs. bf16)** or **chunked prefill**?

---

## 2. Cross-domain and mixed-stream placement transfer collapses (`E2`, `E3`)

Within a single domain, routing is highly stable across halves (`half A` vs. `half B` split by `sample_id`):
- **Same-domain half-split Spearman (`P2`):** Chat **0.976** (`J32 0.778`), Code **0.900** (`0.524`), Hindi **0.991** (`0.939`), Math **0.666** (`0.306` — lower because half A is GSM8K and half B is MATH-500).
- **Small-batch stability (`P2b`):** Even 2k-token batches reach Spearman **0.730** (chat) and **0.830** (code), rising to **0.858 / 0.931** at 8k tokens.

Across domains, however, stability collapses: **Spearman drops to `0.17–0.67`** and **top-32 Jaccard to `0.08–0.31`** (`code↔hindi: 0.17`, `chat↔code: 0.23`, `chat↔math: 0.26`; `code↔math: 0.61`, `chat↔hindi: 0.67`). For comparison, our deterministic hash-routing control (**E6**) on the exact same tokens has cross-domain Spearman **`0.47–0.85`** — showing that Qwen3.6's learned router is strongly domain-specialized.

### Simulated EP8 transfer recovery above null (`cost(n) = n`, fit half A → eval held-out half B)

| Fitted on ↓ \ Eval on → | Chat | Code | Math | Hindi |
|---|---:|---:|---:|---:|
| **Chat** | **+68.2%** | +1.7% | +59.4% | +12.3% |
| **Code** | +49.2% | **+51.3%** | **-3.9%** | **-9.4%** |
| **Math** | +21.3% | **-8.5%** | **+44.1%** | +0.2% |
| **Hindi** | **-18.9%** | **-14.0%** | +56.6% | **+52.8%** |

- **In-domain (diagonal):** greedy recovers **44–68%** of above-null imbalance.
- **Cross-domain (off-diagonal):** recovery collapses and frequently turns **negative** (worse than naive `linear`).
- **Mixed-domain stream (`E3`):** fitting greedy (or greedy + 8 replicas) on half A of a balanced 4-domain stream and evaluating on half B yields **`-22.6%` recovery** at EP8 (`linear 1.085` → `greedy 1.103`), whereas `round_robin` stays mildly positive (`+4.5%`).

![E3 token-count transfer matrix (simulated)](../../results/figures/e3_transfer_matrix_tokens.png)

*(Under the measured H100 FP8 `cost(n)` curve, `linear` is already `1.009–1.016`, and cross-domain greedy recovery is negative on 12 of 16 cells — see [e3_transfer_matrix.png](../../results/figures/e3_transfer_matrix.png).)*

---

## 3. Image tokens route to a different expert pool — and text-fitted placements fail on them (`E8` / `P7`)

Modality specialization in multimodal MoEs (vision vs. text expert separation and modality collapse) is well documented in the LVLM literature; here we measure it for the first time on **Qwen3.6-35B-A3B**, paired with a **dense zero-white-canvas control** and **cross-modal EP placement transfer**.

We captured **512 deterministic 512×384 images** (`192` merged vision tokens + `20` text tokens each = `98,304` image tokens + `11,136` text tokens) through the real `Qwen3VLProcessor`: 3 white-canvas chart types (`line`, `bar`, `scatter`, 128 each) plus **128 full-bleed dense 2D `heatmap` images with zero white background** to test whether high within-image concentration is merely white-canvas sparsity.

| Slice (`E8`, measured) | Image tokens | Corpus skew (median) | Within-image skew (median) |
|---|---:|---:|---:|
| All image tokens | 98,304 | **12.43×** | **15.71×** |
| `bar` (white canvas) | 24,576 | 13.18× | 13.08× |
| **`heatmap` (full-bleed, zero white canvas)** | 24,576 | **14.05×** | **14.08×** |
| `line` (white canvas) | 24,576 | 16.95× | 17.00× |
| `scatter` (white canvas) | 24,576 | 19.00× | 19.17× |

![E8 vision vs text skew by chart type](../../results/figures/e8_within_vs_across.png)

1. **Not a white-background artifact:** Full-bleed dense `heatmap` images hit **14.08×** within-image skew — higher than `bar` charts (`13.08×`) and right alongside `line`/`scatter`.
2. **Low across-image and text↔image overlap:** Across-image per-layer top-32 Jaccard is **`0.422`** (inside `P7`'s `0.25–0.45`). Comparing the image tokens against the text tokens *in the exact same requests* gives Spearman **`0.299`** and top-32 Jaccard **`0.164`** — the two modalities barely share experts.
3. **Text→Image placement transfer fails (`P7` confirmed):** Taking a greedy placement fitted on `text_chat` half A and evaluating per-step (`256` tokens/step) on image tokens recovers **`+0.02%`** under measured H100 `cost(n)` and **`-25.8%` (actively hurts)** under token-count cost (`linear 1.070` → `fitted 1.083`).

---

## 4. Phrasing stability (`E9` / `P8`): only `concise` rewrites are significant at `N=100`

To test whether an offline placement's hot set is semantic or lexical, we took 100 `ultrachat` questions (`paraphrase_id = 0`) and rewrote each 3 ways at `temperature = 0` with thinking disabled (`1 = formal`, `2 = casual`, `3 = concise`), capturing all 400 prompt-only traces (`30,948` tokens).

Because `N=100` prompts is a finite sample, we ran a **matched 50-vs-50 sample-level bootstrap** (`500` random splits) comparing same-phrasing splits against across-paraphrase pairs on the exact same 50 questions:

| Comparison (50 prompts vs. 50 prompts) | Top-32 Jaccard [95% CI] | Spearman [95% CI] | `Same − Cross` J32 diff [95% CI] |
|---|---:|---:|---:|
| **Same phrasing** (style 0 half A vs. B) | **0.433** `[0.340, 0.488]` | **0.836** `[0.790, 0.870]` | — |
| Same 50 Qs, `0 vs 1 (formal)` | 0.356 `[0.280, 0.488]` | 0.774 `[0.693, 0.864]` | `+0.077 [-0.063, +0.182]` *(NS)* |
| Same 50 Qs, `0 vs 2 (casual)` | 0.390 `[0.280, 0.515]` | 0.788 `[0.702, 0.878]` | `+0.043 [-0.119, +0.155]` *(NS)* |
| **Same 50 Qs, `0 vs 3 (concise)`** | **0.303** `[0.255, 0.377]` | **0.739** `[0.665, 0.821]` | **`+0.130 [+0.028, +0.214]`** *(sig.)* |

*(Per-prompt mean J32 bootstrapped over all 100 questions: `0.528 [0.499, 0.557]`.)*

**Honest reading:** At `N=100`, `formal` and `casual` rewrites have 95% CIs crossing zero against the same-phrasing baseline, so we do **not** claim a general lexical drop for stylistic rewrites. Only **concise** rewrites (which also shorten prompts) significantly shift the top-32 hot set (`-0.130`, 95% CI strictly above zero).

---

## 5. Two falsified numerical trust assumptions (`E0`, `P9`, `P10`)

Every trace-based MoE simulator assumes routing is invariant to weight quantization and prefill chunking. Our capture hooks passed E0a cleanly (`no_hook` logit diff `= 0.0`, determinism `= True`), yet **both `P9` and `P10` were falsified**:

1. **FP8 vs. bf16 (`P9` — predicted `≥ 99%`, measured `68.4%`):**
   - Even though `mlp.gate` itself is unquantized `bf16`, running the exact same 1,351 tokens through FP8 vs. bf16 weights yields **68.4% exact top-8 set agreement** and **0.923 mean Jaccard**.
   - Disagreement starts at **Layer 0 (`89.3%` exact, `J=0.976`)** from FP8 linear projections and compounds smoothly with depth to **Layer 39 (`56.7%` exact, `J=0.888`)**.
   - *Explicit limitation:* Session 1 ran `precision_check` with `keep_weights=False` and did not store final logits, so we have **not** yet measured the gate-weight mass of the flipped tail expert or downstream output logit divergence. Those flips are likely concentrated in near-tied tail experts (given `0.923` Jaccard), which warrants a dedicated follow-up check before claiming quality impact.
2. **Chunked prefill (`P10` — predicted `≥ 99.9%`, measured `99.40%` and `88.23%`):**
   - Splitting ~290-token prompts into two 256-token chunks gives **0 flips in Layers 0–11** on Sample 0 (`99.40%` exact, `J=0.9986`) and **0 flips in Layers 0–5** on Sample 1 (`88.23%` exact, `J=0.9727`).
   - Crucially, **Gated DeltaNet layers (30) and full-attention layers (10) show nearly identical agreement** (`0.994` vs. `0.993` on Sample 0; `0.888` vs. `0.865` on Sample 1). That rules out a GDN-specific bug and points to **GEMM/kernel reduction-shape differences** (`256 + 38` vs. `294`) accumulating into near-tied router margins mid-network.

---

## 6. Practical takeaways for MoE serving teams

1. **Measure `cost(n)` before optimizing token counts.** On H100 FP8, small `512`-intermediate experts remain HBM-bound up to ~2,500 tokens/expert; balancing token counts barely reduces step time, and CPU-staged EPLB (`4.6–6.5 s` per rearrange) actively hurts throughput (`-10.2%`).
2. **Never deploy a single text-fitted static placement on VLM or mixed-domain traffic.** Text→image transfer is zero-to-negative (`+0.02%` H100 cost / `-25.8%` token-count), and mixed-domain transfer is `-22.6%`. Multimodal/multi-domain serving needs dynamic token-level scheduling or modality-separated pools rather than one static map.
3. **Expect early-step `<think>` synchronization spikes.** Batched reasoning models open with identical boilerplate tokens that drive ~28× transient skew before settling to ~6.7× steady-state decode.
4. **Don't assume FP8 or chunked prefill is routing-invariant.** Both measurably perturb top-8 sets on Qwen3.6; trace-based simulators should report these checks rather than assume 100%.

Full per-experiment tables and the locked P1–P10 + G scorecard are in [RESULTS.md](../../RESULTS.md); all code, tests (74 passing), and figure scripts live in this repository.
