# Part 1: Where MoE Routing Skew Actually Lives — And Why Better Balance Can Still Hurt on H100

*Model: `Qwen/Qwen3.6-35B-A3B-FP8` (rev `c653bba4`, 40 layers, 256 routed experts, top-8 + 1 shared). Hardware: 1× H100 NVL 94 GB (trace capture + cost sweep) and 8× H100 SXM NVLink (`vllm v0.34.0`, real EP2/4/8 serving). Predictions were pre-registered and locked in `README.md` before any trace existed.*

---

## 1. The missing denominator in MoE routing studies

Expert parallelism (EP) shards a Mixture-of-Experts model across GPUs; every step waits for the slowest GPU to finish. Published routing studies on this model family (e.g. arXiv 2608.13962 on Qwen3.5-35B-A3B) report large per-step skew — hottest/mean **6.77×**, Gini **0.491**, top-8 share **15.4%** at decode batch `B=128` — and jump straight to load balancing.

There is a missing denominator. With a finite token batch, **even a perfectly uniform random router produces a ragged step**. For top-8 of 256 experts at `B=128` (1,024 assignments, mean 4 per expert), simulating a uniform router gives a hottest/mean **null floor of 2.63× (p99 3.25×)** — not 1.0×. At `B=128`, ~28% of the visible excess above 1.0 in the published 6.77× number is pure sampling noise; at smaller decode batches (`B ≤ 8`), noise dominates.

In this two-part study, we captured **1,065,668 real tokens** across 6 validated traces (`text_chat`, `text_code`, `text_math`, `text_hindi`, `vision`, `paraphrase`) on `Qwen3.6-35B-A3B-FP8`, measured its per-expert H100 FP8 cost curve, and ran controlled EP2/4/8 serving benchmarks on 8× H100 SXM.

- **Part 1 (this post)** asks: *how much routing skew sits above the finite-batch noise floor, what does it actually cost on an H100, and why did live EPLB make real 8× H100 throughput 10% worse even while improving balancedness?*
- **Part 2** asks: *does a learned placement survive when traffic shifts across domains, images, phrasings, quantization, and chunking?*

---

## 2. Routing skew is real — and steady-state decode matches Qwen3.5 (with a `<think>` twist)

Every text trace was captured via non-mutating forward hooks on all 40 `mlp.gate` modules (bit-exact `0.0` logit diff vs. unhooked forward; 100% deterministic).

### Corpus-level skew vs. simulated uniform null (`E1`, measured)

| Domain | Tokens | Median per-layer skew (95% CI) | Gini | Top-8 share | Uniform null mean (p99) | Layers > null p99 |
|---|---:|---:|---:|---:|---:|---:|
| **Chat** (`ultrachat_200k`) | 224,519 | **6.30×** `[6.07, 6.53]` | 0.519 | 14.0% | 1.05 (1.06) | **40 / 40** |
| **Math** (`gsm8k` + `MATH-500`) | 167,033 | **10.55×** `[10.35, 10.91]` | 0.539 | 18.2% | 1.05 (1.06) | **40 / 40** |
| **Code** (`humaneval` + `mbpp`) | 137,059 | **12.26×** `[11.88, 12.60]` | 0.603 | 21.0% | 1.05 (1.06) | **40 / 40** |
| **Hindi** (`wiki_hi`) | 396,669 | **19.53×** `[19.09, 19.88]` | 0.641 | 27.8% | 1.05 (1.06) | **40 / 40** |

Removing chat-template / special tokens shifts median skew by **≤ 0.03** across all four domains (`P1b` confirmed). As a CPU control (**E6**), routing the exact same token streams through a deterministic token-ID hash table (`tid2eid`) produces **2.16–3.53×** skew (`P6` confirmed) — real, but 3–6× milder than Qwen3.6's learned router.

![E1 per-layer skew vs null floor](../../results/figures/e1_skew_vs_null.png)

### Apples-to-apples `B=128` decode check (`P1c`) — and the `<think>` synchronization spike

A subtle trap in trace analysis is slicing 128 *contiguous* tokens (which are correlated within one request) instead of forming a true decode batch of **1 generated token from each of 128 distinct sequences**. Even across 128 distinct sequences, `Qwen3.6` defaults to thinking mode (`<think>\n`), so early decode steps (`0..15`) synchronize on boilerplate openings (`"Thinking Process: 1. ..."`):

| Chat `B=128` decode (128 distinct sequences) | Hottest / mean | Gini | Top-8 share | Uniform null (`T=128`) |
|---|---:|---:|---:|---:|
| Early steps `0..15` (`<think>` boilerplate) | **27.88×** | 0.914 | 65.8% | 2.63× (p99 3.25×) |
| **Steady-state steps `128..255`** | **6.67×** | **0.574** | **15.6%** | 2.63× (p99 3.25×) |
| Published Qwen3.5 (arXiv 2608.13962, `B=128`) | **6.77×** | **0.491** | **15.4%** | — |

On steady-state `B=128` chat decode, Qwen3.6 reproduces Qwen3.5's published signature almost identically (**6.67× vs. 6.77×**, **15.6% vs. 15.4%** top-8 share; `P1c` confirmed). Meanwhile, synchronized reasoning prefixes create a massive ~28× transient skew spike at the start of batched generations (code steady-state decode also remains higher at **11.68×**, Gini `0.624`, top-8 `21.7%`).

---

## 3. Why huge routing skew barely moves H100 FP8 step cost (`E4`, `E5`)

If routing skew is 6–20×, why didn't static placement or EPLB deliver big speedups on H100?

We benchmarked a single Qwen3.6 SwiGLU expert (`2048 → 512 → 2048`, 3.15 MB at FP8) directly on the H100 NVL using vLLM's CUTLASS FP8 kernel (`fp8_vllm`, `bench_expert_mlp.py`):
- **Measured HBM3 read bandwidth:** **2,995 GB/s** → per-active-expert memory floor **`t_mem = 1.05 µs`** (`3.15 MB / 2995 GB/s`).
- **Measured compute slope (`n = 64..4096`):** **`b = 4.22 × 10⁻⁷ ms/token`**.
- **Compute-vs-memory break-even:** **`n_break = t_mem / b = 2,493 tokens per expert`**.

Because each fine-grained expert is tiny (`512` intermediate) relative to Hopper's FP8 Tensor Cores, **an active expert stays HBM-bandwidth-bound up to ~2,500 tokens**. In a 2,048-token prefill step across 256 experts (mean 64 tokens/expert), almost every active expert pays the flat `t_mem` floor regardless of whether it receives 10 tokens or 400 tokens.

Evaluating `gpu_imbalance = max_g cost[g] / mean_g cost[g]` per step on held-out chat traffic (`E4`, **simulated** under measured `cost(n)`):

| Tokens / step | Linear (sim) | Greedy (sim) | Uniform null floor | Noise share of excess | Greedy recovery |
|---:|---:|---:|---:|---:|---:|
| **1** (decode B=1) | 1.274 | 1.299 | 1.208 | **76%** | **-38.8%** (hurts) |
| **8** (decode B=8) | 1.134 | 1.099 | 1.082 | **61%** | +65.6% |
| **32** | 1.078 | 1.060 | 1.034 | 44% | +42.8% |
| **128** | 1.045 | 1.035 | 1.005 | 12% | +25.0% |
| **2048** (prefill) | **1.014** | **1.013** | 1.000 | 0% | **+7.3%** |

![E4 decode to prefill imbalance](../../results/figures/e4_imbalance_vs_batch.png)

Two consequences follow immediately:
1. **At small decode batches (`B=1`), 76% of imbalance above 1.0 is pure finite-batch noise** (`P4`/`G` confirmed), and static greedy placement actually makes it worse (`-38.8%`).
2. **At prefill (`2,048` tokens/step), GPU cost imbalance is only 1.014×** — even though token-count imbalance is `1.096×`. Moving 8,974 layer-experts (28.3 GB) from `linear` to `greedy` saves only `0.0013 ms/step`, requiring **~55,000 steps** to break even even at 400 GB/s NVLink (`E5`, **estimate**; `P5b` falsified).

![E5 rebalance breakeven estimate](../../results/figures/e5_breakeven.png)

---

## 4. Real 8× H100 SXM serving (`E7`, measured): balancedness up, throughput down 10%

To test whether these trace-based predictions hold on real hardware, we ran `vllm v0.34.0` (`--moe-backend triton`, `--all2all-backend allgather_reducescatter`, `--enable-expert-parallel`, `linear` placement — the only static placement v0.34.0 supports for flat 256-expert routing) on an **8× H100 SXM full-NVLink** node. Every config replayed the exact same **200 real `samples_chat.jsonl` prompts** (max 256 output tokens, concurrency 32; 800/800 succeeded, 0 errors):

| Config (measured, linear EP) | Wall (s) | Output tok/s | Mean TTFT (ms) | Mean TPOT (ms) | Mean Balancedness | p10 Balancedness | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ep2_frozen`** (2 GPUs) | 17.92 | 2,857.5 | 316.8 | 9.13 | **0.9145** | 0.8842 | 1,833 |
| **`ep4_frozen`** (4 GPUs) | 15.62 | **3,277.3** | **307.0** | 7.78 | **0.8175** | 0.7601 | 1,822 |
| **`ep8_frozen`** (8 GPUs) | 15.67 | 3,266.7 | 356.0 | **7.56** | **0.6793** | 0.5904 | 1,820 |
| **`ep8_live`** (8 GPUs, R=8, W=64, I=64) | 17.45 | **2,933.4** (`-10.2%`) | **407.9** (`+14.6%`) | **8.45** (`+11.8%`) | **0.7133** (`+0.0340`) | **0.6284** (`+0.0380`) | 1,822 |

![E7 measured 8x H100 throughput and balancedness](../../results/figures/e7_ep_real.png)

### Three concrete findings from Session 2
1. **The CPU trace simulator predicted the real EPLB balancedness gain to 0.004:** Before renting the 8× H100, our per-layer CPU simulator (`eplb_sim.py` on `text_chat` decode) predicted live EPLB would lift mean balancedness by **`+0.0302`**. Real 8× H100 vLLM measured **`+0.0340`** (`0.6793 → 0.7133`, p10 `+0.0380`), and balancedness scaled monotonically across EP2 → EP4 → EP8 (`0.9145 → 0.8175 → 0.6793`).
2. **Yet live EPLB degraded every serving metric by 10–15% (`-10.2%` tok/s, `+11.8%` TPOT, `+14.6%` TTFT).** The server logs expose the exact cause:
   - First, because `512`-intermediate FP8 experts are HBM-bound on H100, a `+3.4%` improvement in token-count balancedness produces almost no kernel speedup.
   - Second, vLLM's async EPLB initialized **`TorchDistGlooStagedEplbCommunicator`** (CPU-staged Gloo transfers, not NVLink) and took **4.59–6.47 seconds** per 40-layer rearrangement (`6.47s`, `4.62s`, `4.59s`) — directly falsifying `P5` (*"< 1 s per move"*) and dragging down a 17-second serving run.
3. **EP4 beats EP8 on throughput and TTFT at concurrency 32:** EP4 hits **3,277 tok/s** and **307 ms** TTFT with `0.818` balancedness; EP8 trims decode TPOT slightly (`7.56` vs. `7.78 ms`) while paying higher TTFT (`356 ms`) and sharper imbalance (`0.679`).

---

**Next in [Part 2](part2_transfer_modality_and_trust.md):** Even if a workload *is* compute-bound (where token-count placement recovers 44–68% in-domain), does a learned placement survive when traffic shifts to another domain, to **image tokens**, or to **paraphrased prompts** — and are FP8 and chunked prefill actually routing-invariant?
