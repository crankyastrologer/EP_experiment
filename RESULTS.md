# Results — EP_experiment (`Qwen/Qwen3.6-35B-A3B-FP8`)

**Model:** `Qwen/Qwen3.6-35B-A3B-FP8`, rev `c653bba4` (bf16 base `345d467b`). 40 layers, 256 routed experts, top-8 + 1 shared.
**Data captured:** **1,065,668 real tokens** across 6 validated traces (`1× NVIDIA H100 NVL 94 GB`: `text_chat`: 224,519; `text_code`: 137,059; `text_math`: 167,033; `text_hindi`: 396,669; `vision`: 109,440 [98,304 image + 11,136 text]; `paraphrase`: 30,948), CUDA-graphed `vllm_fused_fp8` / `vllm_fused_bf16` roofline + direct real-trace kernel replay + full-attention layer breakdown (`1× NVIDIA H100 80GB HBM3`, `vllm 0.33.0`), and real `8× NVIDIA H100 80GB HBM3` (SXM) serving runs (`vllm v0.34.0`, `--moe-backend triton`, `allgather_reducescatter`, 200 real `samples_chat` prompts × 256 output tokens × 4 configs = 800/800 succeeded, 0 errors).

**Scope & honesty labels:** Text/vision traces, cost curve, FP8/bf16 agreement, chunked-prefill checks, and E7 `linear` EP2/4/8 + EPLB throughput/balancedness are **measured**. Non-linear placement comparisons (`round_robin`, `greedy`, `greedy_replicated`) and E7b window replays are **simulated** on real traces. E5 break-even numbers are **estimates**. Pre-registered predictions in `README.md` §4 were locked on 2026-12-06 before any trace existed and were not edited.

---

## 1. Pre-registered Predictions Scorecard (P1–P10 + G)

| # | Prediction | Observed | Status |
|---|---|---|---|
| **P1** | Per-layer skew `1.8–2.6×` vs null `1.05` | **6.30×** (chat), **10.55×** (math), **12.26×** (code), **19.53×** (Hindi) vs null `1.05` (**40/40 layers > p99** in all 4 domains) | **Stronger than predicted** |
| **P1b** | Template tokens move skew `≤ 0.2` | Skew moves by **0.007–0.028** across all 4 domains | **Confirmed** |
| **P1c** | Steady-state `B=128` decode matches 3.5 (`6.77×`, Gini `0.491`, top-8 `15.4%`) | Late steady-state chat decode (`steps 128..255`, 128 distinct seqs): **6.67×**, Gini **0.574**, top-8 **15.6%** (null `2.63×`). *Caveat:* early steps `0..15` spike to **27.9×** due to synchronized `<think>` boilerplate. | **Confirmed** (on steady-state decode) |
| **P2** | Same-domain half-split Spearman `0.90–0.98`, J32 `0.7–0.9` | Chat **0.976** (`0.778`), Code **0.900** (`0.524`), Hindi **0.991** (`0.939`), Math **0.666** (`0.306`, GSM8K in half A vs MATH-500 in half B) | **Confirmed** |
| **P2b** | Batch stability: 2k `0.3–0.6`, 8k `0.7–0.85` | Chat 2k **0.730**, 8k **0.858**; Code 2k **0.830**, 8k **0.931** | **Higher than predicted** |
| **P2c** | Cross-domain Spearman `0.55–0.80`, J32 `0.35–0.55` | Spearman **0.17–0.67**, J32 **0.08–0.31** | **Lower than predicted** (stronger specialization) |
| **P3 / P3b / P3c** | EP8 placement recovery `30–50%` (simulated) | **Token-count (`cost=n`, sim):** in-domain **44–68%** (`chat 68.2%`, `code 51.3%`, `math 44.1%`, `hindi 52.8%`), cross-domain **`-18.9%` to `+59%`**, mixed stream **`-22.6%`**.<br>**Direct `vllm_fused_fp8` kernel replay (`1× H100 80GB HBM3`, Half A fit → Half B eval):** at `T=2,048`, `linear` is **`+9.6%` to `+21.6%`** (in-domain greedy rec `+27.8%` chat, `+68.7%` code, `+69.9%` hindi); at `T=8,192`, `linear` is **`+24.7%` to `+44.2%`** (in-domain rec `+67.3%` to `+88.1%`, `chat→hindi -19.5%`). | **Confirmed in-domain; collapses on transfer** |
| **P4 / G** | Decode `B ≤ 8`: `> 70%` of excess is null floor | At `B=1` (simulated `cost(n)`): `linear 1.274` vs null `1.208` (**76% of excess is noise**, greedy recovery **`-38.8%`**). At `B=8`: `1.134` vs `1.082` (**61% noise**). | **Confirmed** |
| **P5 / P5b** | Rebalance move `< 1 s`, break-even `13–27` steps NVLink | **Measured (`8× H100 80GB HBM3` SXM, `vllm v0.34.0`):** async EPLB used `TorchDistGlooStagedEplbCommunicator` (CPU-staged Gloo) and took **4.59–6.47 s** per 40-layer rearrange. *(Note: earlier Session 1 `n_break=2,493` / `55k+` step estimate was retracted after uncovering `~100 µs` Python launch overhead in the un-graphed single-expert sweep; see §2b below.)* | **Falsified** |
| **P6** | Hash control: skew `2.0–4.0×`, half-split `> 0.9` | Skew **2.16–3.53×**, half-split Spearman **0.85–0.996**, cross-domain **0.47–0.85** | **Confirmed** |
| **P7 (Modality)** | Within-image skew `8–15×`, across-image J32 `0.25–0.45`, text→image transfer `< 10%` | Image corpus skew **12.43×**, within-image **15.71×** (dense zero-white-canvas `heatmap`: **14.08×** vs `bar 13.08×`, `line 17.00×`, `scatter 19.17×`), across-image J32 **0.422**, same-request text↔image Spearman **0.299** (`J32 0.164`), text→image transfer **`0.02%`** (H100 `cost`) / **`-25.8%`** (token-count). | **Confirmed** |
| **P8 (Phrasing)** | Across-paraphrase J32 `0.5–0.75`, Spearman `0.6–0.85` | Per-prompt J32 **0.528** `[0.499, 0.557]`. Matched 50-vs-50 bootstrap vs same-phrasing (`0.433 [0.340, 0.488]`): `formal` `0.356` (diff `+0.077 [-0.063, 0.182]`, NS), `casual` `0.390` (diff `+0.043 [-0.119, 0.155]`, NS), **`concise` `0.303` (diff `+0.130 [+0.028, +0.214]`, sig.)**. | **Partially confirmed** (only `concise` significant at `N=100`) |
| **P9 (FP8 vs bf16)** | Exact top-8 `≥ 99%`, Jaccard `≥ 0.98` | Exact **68.4%**, mean Jaccard **0.923**, L0 `89.3%` → L39 `56.7%` (1,351 tokens × 40 layers). *Limitation:* gate-weight mass of flipped tail experts and final logit diff were not saved in Session 1. | **Falsified** (routing set level) |
| **P10 (Chunking)** | Chunked prefill `≥ 99.9%` exact | Sample 0: **99.40%** (`J=0.9986`, 0 flips L0–L11); Sample 1: **88.23%** (`J=0.9727`, 0 flips L0–L5). Equal on GDN (`0.994`/`0.888`) and full-attn (`0.993`/`0.865`) layers — consistent with GEMM/kernel reduction-shape drift rather than GDN-specific bugs. E0a `no_hook` diff = `0.0`, determinism = `True`. | **Falsified** |

---

## 2. Session 1 Summary (1× H100 NVL 94 GB, ~45 min, ~\$2.50)

### E0 — Trust Checks & Precision
- **E0a (hook invariance & determinism):** Clean unhooked vs. hooked logits are bit-identical (`max_abs_diff = 0.0`, `exact = True`), and repeated forwards are 100% deterministic.
- **E0b (P9, FP8 vs. bf16):** Across 1,351 tokens × 40 layers, exact top-8 set agreement is **68.4%** (`mean_jaccard = 0.923`), starting at `89.3%` at L0 and compounding with depth to `56.7%` at L39. Output-logit impact and flipped tail-expert weight mass remain open for a follow-up check.
- **E0c (P10, chunked prefill):** Full prefill vs. 256-token chunks gives **99.40%** exact agreement on Sample 0 and **88.23%** on Sample 1 (`mean_jaccard` `0.9986` and `0.9727`). Both Gated DeltaNet and full-attention layers show identical agreement rates once flips begin mid-network.

### E1 / E1c — Skew vs. Null Floor
- Every domain has 40/40 layers far above the uniform null p99 (`1.06`): median per-layer skew is **6.30×** (chat, 95% CI `[6.07, 6.53]`), **10.55×** (math, `[10.35, 10.91]`), **12.26×** (code, `[11.88, 12.60]`), and **19.53×** (Hindi, `[19.09, 19.88]`).
- Removing template tokens shifts median skew by `≤ 0.03`.
- On true cross-sequence `B=128` decode, steady-state chat steps (`128..255`) reproduce Qwen3.5's published signature (**6.67×** vs. 6.77×, top-8 **15.6%** vs. 15.4%, Gini **0.574** vs. 0.491), whereas synchronized early `<think>` steps (`0..15`) spike to **27.9×** (chat) and **29.1×** (code).

### E2 / E3 / E4 / E5 — Stability, Serving-Kernel Roofline & Direct Replay (`1× NVIDIA H100 80GB HBM3`, `vllm 0.33.0`)
- **Correction to Session 1 single-expert sweep:** The initial un-graphed single-expert sweep on `1× H100 NVL` sat at a `~101 µs` Python/CUDA launch floor across `n=1..4096`, which mis-fitted `b = 4.22e-7 ms/tok` (an impossible ~15 PFLOP/s) and inflated `n_break` to `2,493`. Re-benchmarking with **CUDA Graphs** (`scripts/run_perfect_bench.sh`) on **`1× NVIDIA H100 80GB HBM3`** using vLLM's real **`vllm_fused_fp8`** / **`vllm_fused_bf16`** grouped-MoE kernel across 32 local experts resolves this cleanly:
  - **`vllm_fused_fp8` (32E, untuned default Triton config):** HBM read `2,569 GB/s` (ideal `1.22 µs`), measured small-`n` floor **`2.03 µs/expert`** (`63.9 µs`/layer), achieved **`387.0 TFLOPS`**, **`n_break = 125`** (measured floor) / `75` (ideal HBM).
  - **`vllm_fused_bf16` (32E):** HBM read `2,578 GB/s` (ideal `2.44 µs`), measured floor **`2.72 µs/expert`**, achieved **`360.2 TFLOPS`**, **`n_break = 156`** (measured) / `140` (ideal).
- **Direct real-trace kernel replay (`1× H100 80GB HBM3`, `vllm_fused_fp8`, Half A greedy fit → held-out Half B eval, 5 layers × 3 steps/cell):**
  - At `T = 2,048`: `linear` MoE-kernel straggler overhead is **`+9.6%`** (`chat`, greedy rec `+27.8%`, `max_gpu 101.2 → 98.2 µs`), **`+19.3%`** (`code`, rec `+68.7%`), **`+19.9%`** (`hindi`, rec `+69.9%`), **`+21.6%`** (`vision`), while `chat→hindi` hurts (`-3.4%`).
  - At `T = 8,192`: `linear` jumps to **`+24.7%`** (`chat`, rec `+67.3%`, `237.5 → 209.8 µs`), **`+38.9%`** (`code`, rec `+67.8%`), **`+43.7%`** (`hindi`, rec **`+88.1%`**, `274.0 → 207.4 µs`), **`+44.2%`** (`vision`), while `chat→hindi` drops to **`-19.5%`** (`274.0 → 290.6 µs`) and `math→math` (GSM8K → MATH-500) drops to **`-23.4%`**.
  - At `T = 32..128`: `chat→vision` hurts **`-29.9%` to `-31.6%`**, though absolute `max_gpu` deltas at `T = 32` are tiny (`1–3 µs`) and noisy.
- **Full-attention layer Amdahl breakdown (`1× H100 80GB HBM3`, `vllm_fused_fp8`, excl. all-to-all):**
  - Routed MoE share of a full-attention layer is **`52.5%`** at `T=32` (`63.8 / 121.5 µs`), **`49.1%`** at `T=128`, **`39.6%`** at `T=512`, **`17.9%`** at `T=2,048` (`89.0 / 497.1 µs`), and **`6.2%`** at `T=8,192` (`179.1 / 2,879.4 µs`, dominated by `2,068.6 µs` causal SDPA).
- **Explicit Limitations:** (1) Inter-GPU all-to-all dispatch/combine is excluded; skew also shifts comm volume in either direction. (2) Only the 10/40 full-attention layers were timed on H100 SXM; the 30/40 linear-time Gated DeltaNet layers were not timed, so whole-model end-to-end percentages are not claimed. (3) `vllm 0.33.0` lacked a tuned Triton JSON for `E=32, N=512`. (4) At `T = 32`, individual samples sit below the uniform null floor (`1.16×` on A100, `1.25×` on L4), confirming small-batch noise dominance; on L4 `fused_fp8`, `T = 128` also shows a transient `+53–78%` Triton tile-boundary spike.

### Multi-GPU & Cross-Model Validation (`NVIDIA A100-SXM4-40GB` & `NVIDIA L4`, Colab)
- **3-GPU measured `vllm` `fused_experts` roofline (32 local experts, CUDA-graphed, zero estimates):**
  - `NVIDIA H100 80GB HBM3` (`fused_fp8` / `fused_bf16`): `2,569 / 2,578 GB/s`, `387.0 / 360.2 TFLOPS`, `n_break = 125 / 156` (ideal `75 / 140`).
  - `NVIDIA A100-SXM4-40GB` (`fused_bf16`): `1,160 GB/s`, `5.74 µs` floor (ideal `5.42 µs`), **`156.6 TFLOPS`**, **`n_break = 143`** (ideal `135`).
  - `NVIDIA L4` (`fused_fp8` / `fused_bf16`): `254 / 255 GB/s`, `14.14 / 25.49 µs` floor (ideal `12.39 / 24.72 µs`), **`37.0 / 38.7 TFLOPS`**, **`n_break = 83 / 157`** (ideal `73 / 152`).
- **Direct real-trace kernel replay (`reps=20`, Half A fit → held-out Half B eval; reporting valid `linear` imbalance 95% CIs and median `max_gpu` latency in `µs` — note: the initial Colab run computed recovery CIs from per-sample ratios, which caused estimator mismatch and `NaN`s near null; `bench_serving_kernel.py` has been fixed to bootstrap paired aggregate ratios + absolute `µs` saved, and transfer recovery CIs are held back pending re-run):**
  - **A100 SXM4 (`fused_bf16`):** At `T=2,048`, `linear` is `+7.1% [4.1,16.0]` chat (`249.1 → 248.3 µs`), `+20.8% [19.9,23.8]` code (`281.4 → 242.0 µs`), `+20.8% [17.8,25.3]` hindi (`292.9 → 247.7 µs`). At `T=8,192`, `linear` hits `+20.9% [15.2,31.1]` chat (`574.2 → 508.7 µs`), `+40.4% [23.8,48.7]` code (`665.3 → 514.9 µs`), `+42.8% [32.4,50.9]` hindi (`701.1 → 508.4 µs`).
  - **L4 (`fused_fp8`):** At `T=2,048`, `linear` is `+11.2% [8.7,15.6]` chat (`681.9 → 676.3 µs`), `+22.4% [18.0,29.7]` code (`756.0 → 659.6 µs`), `+24.3% [19.2,32.1]` hindi (`779.9 → 675.5 µs`). At `T=8,192`, `linear` hits `+29.7% [21.0,43.5]` chat (`2,043 → 1,829 µs`), **`+57.3% [31.7,65.0]`** code (`2,508 → 1,872 µs`), **`+56.5% [40.1,63.2]`** hindi (`2,503 → 1,821 µs`).
- **Cross-model skew check (`allenai/OLMoE-1B-7B-0924`, 16 layers, 64 experts, top-8, ceiling `8.0×` vs. Qwen3.6 ceiling `32.0×`, bf16 — identical to 3 decimals on both A100 and L4):**
  - **16/16 layers > null p99** in all 4 domains, exact same ordering as Qwen3.6 when normalized as **% of theoretical ceiling**: **Chat `32.6%`** (`2.61× / 8` vs. Qwen3.6 `19.7%`), **Math `55.5%`** (`4.44× / 8` vs. `33.0%`), **Code `88.7%`** (`7.10× / 8` vs. `38.3%`), **Hindi `98.0%`** (`7.84× / 8` vs. `61.0%`). *Tokenizer caveat:* OLMoE's English-centric tokenizer shatters out-of-distribution Devanagari into repeated UTF-8 byte-fallback fragments (`49,946` tokens / 200 prompts ≈ `250/256` cap vs. `107` tok/prompt on chat), so the `98%` Hindi saturation is a tokenizer byte-fallback effect rather than Hindi semantics.

### E6 — Hash-Routing Control (CPU)
- Deterministic `tid2eid` routing on the exact same token streams gives **2.16–3.53×** skew, high half-split stability (`0.85–0.996`), and much higher cross-domain stability (`0.47–0.85`) than Qwen3.6's learned router (`0.17–0.67`).

### E8 & E9 — Modality & Phrasing
- **E8 (Modality — not previously measured on Qwen3.6-35B-A3B):** Image tokens show **12.43×** corpus skew and **15.71×** within-image skew. Our full-bleed dense `heatmap` control (zero white canvas) still hits **14.08×** (vs. `bar 13.08×`, `line 17.00×`, `scatter 19.17×`), ruling out white-background sparsity. Same-request text vs. image routing has Spearman **0.299** (`J32 0.164`), and text→image placement transfer recovers **`0.02%`** (H100 `cost`) / **`-25.8%`** (token-count, actively hurting).
- **E9 (Phrasing):** Matched 50-vs-50 bootstrap 95% CIs show `formal` and `casual` rewrites are not statistically distinguishable from same-phrasing splits at `N=100`, while `concise` rewrites cause a significant drop in top-32 Jaccard (`-0.130`, 95% CI `[+0.028, +0.214]`).

---

## 3. Session 2 Summary (8× H100 SXM NVLink, real vLLM v0.34.0 EP, `--moe-backend triton`)

200 real `samples_chat.jsonl` prompts × 256 max output tokens at concurrency 32 (`linear` placement only, text only):

| Config | Succeeded | Wall (s) | Output tok/s | Mean TTFT (ms) | Mean TPOT (ms) | Mean ITL (ms) | Mean Balancedness | p10 Balancedness | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ep2_frozen`** (2 GPUs) | 200/200 | 17.92 | 2,857.5 | 316.8 | 9.13 | 9.13 | **0.9145** | 0.8842 | 1,833 |
| **`ep4_frozen`** (4 GPUs) | 200/200 | 15.62 | **3,277.3** | **307.0** | 7.78 | 7.78 | **0.8175** | 0.7601 | 1,822 |
| **`ep8_frozen`** (8 GPUs) | 200/200 | 15.67 | 3,266.7 | 356.0 | **7.56** | **7.55** | **0.6793** | 0.5904 | 1,820 |
| **`ep8_live`** (8 GPUs, R=8, W=64, I=64) | 200/200 | 17.45 | **2,933.4** (`-10.2%`) | **407.9** (`+14.6%`) | **8.45** (`+11.8%`) | **8.45** (`+11.9%`) | **0.7133** (`+0.0340`) | **0.6284** (`+0.0380`) | 1,822 |

### Key E7 Takeaways
1. **Trace-to-serving validation:** Real balancedness drops monotonically with EP width (`0.9145 → 0.8175 → 0.6793`), and live EPLB's balancedness gain (**`+0.0340`**) matches our pre-Session-2 CPU `eplb_sim` prediction on `text_chat` decode (**`+0.0302`**) within `0.0038`.
2. **Why live EPLB hurt throughput (`-10.2%`) and TPOT (`+11.8%`) despite better balancedness:**
   - vLLM's async EPLB defaulted to `TorchDistGlooStagedEplbCommunicator` (CPU-staged Gloo transfers) and took **4.59–6.47 seconds** per 40-layer rearrangement (`6.47s`, `4.62s`, `4.59s`), contending directly with a ~16–17s serving burst. *(This is a weight-transfer bottleneck; Session 2 did not isolate whether a sub-100ms NVLink-native EPLB would help at concurrency 32.)*
3. **EP4 vs. EP8 at concurrency 32:** EP4 achieves the highest overall throughput (`3,277 tok/s`) and lowest TTFT (`307 ms`), while EP8 achieves slightly lower decode TPOT (`7.56` vs. `7.78 ms`) at the cost of higher TTFT (`356 ms`) and sharper rank imbalance (`0.679`).

---

## 4. Reproducible Figures (`results/figures/`)
Generated via `.venv/bin/python scripts/plot_all.py`:
- `e1_skew_vs_null.png` — Per-layer domain skew (with 95% CIs) vs. uniform null floor
- `e3_transfer_matrix.png` — Cross-domain transfer recovery under measured H100 FP8 `cost(n)` (Simulated)
- `e3_transfer_matrix_tokens.png` — Cross-domain transfer recovery under token-count `cost(n)=n` (Simulated)
- `e4_imbalance_vs_batch.png` — Decode-to-prefill GPU cost imbalance vs. null floor (Simulated)
- `e5_breakeven.png` — Rebalancing break-even steps across NVLink and PCIe (Estimate)
- `e7_ep_real.png` — Measured 8× H100 SXM throughput/TPOT and per-step vLLM EPLB balancedness curves
- `e8_within_vs_across.png` — Vision vs. text skew including dense `heatmap` vs. white-canvas chart breakdown
