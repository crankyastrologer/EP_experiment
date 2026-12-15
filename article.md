# Part 1: Understanding MoE Routing Skew (and What It Actually Costs on Real GPUs)

Mixture of Experts (MoE) models are built on a simple idea: individual neurons specialize in different tokens and domains, and add little value outside of them. Instead of sending every token through the entire network, a router targets only the specialized parts (the experts), saving compute on all the neurons we skip while keeping the knowledge capacity of a much larger model.

During pretraining, the router is trained on heterogeneous data so every expert gets used roughly equally. In real-world applications, especially predictable enterprise use cases, a model often runs on one specific domain or even a narrow set of tokens. On a single GPU that barely matters. With **Expert Parallelism (EP)**, where experts are scattered across multiple GPUs, every step waits for the busiest GPU to finish.

I measured this on `Qwen/Qwen3.6-35B-A3B-FP8` (and cross-checked on `allenai/OLMoE-1B-7B-0924`) across three real GPUs (H100 SXM, A100 SXM4, and L4) running vLLM's grouped-MoE serving kernel. **Routing skew costs 7% to 57% extra time inside the routed MoE kernel at prefill (T = 2,048 to 8,192).** Yet on H100 SXM, the routed MoE kernel is only 6% to 53% of a full-attention layer (shrinking as batches grow), so single-layer end-to-end gains are much smaller. Part 1 measures the skew across two models and three GPUs; Part 2 tests what happens when we try to fix it.

## Understanding Qwen3.6-35B-A3B

For this study I used `Qwen/Qwen3.6-35B-A3B-FP8` (35B total parameters, ~3B active per token, 34.9 GB in block FP8). The model has 40 layers (10 repeating blocks of 3 Gated DeltaNet layers + 1 Full Attention layer), and experts are routed independently at every single layer. Inside each layer, every token goes through 1 always-active shared expert (running on every GPU) plus a router gate (`mlp.gate`) that scores 256 routed experts with softmax and picks the top-8. Each routed expert is a small 2048 -> 512 -> 2048 MLP with 3.15M parameters (3.15 MB at FP8). Under 8-GPU Expert Parallelism (EP8), those 256 experts are split 32 per GPU at every layer.

![Qwen3.6-35B-A3B Architecture](results/figures/blog/qwen36_architecture.png)

## Understanding the skew

Usually, the router in an MoE model is not trained to route tokens by the overall domain of a query; it never sees the whole query as a label. Instead, it routes token by token, so experts end up specializing in specific tokens and local patterns.

The side effect is that each domain has its own token distribution. Tokens of a specific language like Hindi rarely appear in English chat, and Python code has far more `()`, indentation, and syntax tokens than literature. As a result, the experts that handle those tokens become much more active whenever traffic comes from that domain.

So when you deploy a model as an LLM-as-a-judge, a coding agent, or a domain-specific summarizer, skew emerges naturally and a small subset of experts does most of the work.

Before calling any uneven load "skew", we have to subtract random chance (like throwing 8 balls randomly into 8 buckets). At decode batch size B = 1, 76% of the GPU imbalance above 1.0 is just dice-roll noise (1.27x observed vs. 1.21x uniform random floor). At 100k tokens, random chance flattens out to 1.05x, which proves our 6.3x to 19.5x numbers (captured on 1x NVIDIA H100 NVL 94 GB) are overwhelmingly real across all 40/40 layers.

<video autoplay loop muted playsinline width="691" style="border-radius: 10px; max-width: 100%; height: auto;">
  <source src="results/figures/blog/noise_floor.mp4" type="video/mp4" />
</video>

| Domain (1x H100 NVL 94 GB traces) | Tokens Captured | Median Expert Skew (max / mean) | Uniform Null Floor |
|---|---:|---:|---:|
| **Chat** (`ultrachat_200k`) | 224,519 | **6.30x** | 1.05x |
| **Math** (`gsm8k` + `MATH-500`) | 167,033 | **10.55x** | 1.05x |
| **Code** (`humaneval` + `mbpp`) | 137,059 | **12.26x** | 1.05x |
| **Hindi** (`wiki_hi`) | 396,669 | **19.53x** | 1.05x |
| **Vision** (image tokens only) | 98,304 | **12.43x** (15.71x within-image) | 1.05x |

Removing chat-template special tokens moves median skew by less than 0.03 across all four text domains.

### Is this just Qwen3.6? Cross-checking on OLMoE-1B-7B

To check whether this domain skew is specific to Qwen3.6, I ran the same four text domains through `allenai/OLMoE-1B-7B-0924` (16 layers, 64 routed experts, top-8, trained with an explicit auxiliary load-balancing loss) on both NVIDIA A100-SXM4-40GB and NVIDIA L4 (reproducing identical medians to 3 decimal places).

Because raw max / mean skew depends on expert count (the hard ceiling is 64 / 8 = 8.0x for OLMoE vs. 256 / 8 = 32.0x for Qwen3.6), the fair cross-model comparison is **skew as a fraction of the theoretical ceiling** (equivalently, the share of all tokens routed to the single hottest expert):

| Domain | Qwen3.6 (256E, raw / **% ceiling**) | OLMoE-1B-7B (64E, raw / **% ceiling**) | OLMoE Null (p99) | OLMoE Layers > p99 |
|---|---:|---:|---:|---:|
| **Chat** (`ultrachat_200k`) | 6.30x (**19.7%**) | 2.61x (**32.6%**) | 1.04x (1.06x) | **16 / 16** |
| **Math** (`gsm8k`) | 10.55x (**33.0%**) | 4.44x (**55.5%**) | 1.06x (1.09x) | **16 / 16** |
| **Code** (`humaneval`) | 12.26x (**38.3%**) | 7.10x (**88.7%**) | 1.04x (1.05x) | **16 / 16** |
| **Hindi** (`wiki_hi`) | 19.53x (**61.0%**) | 7.84x (**98.0%**) | 1.03x (1.04x) | **16 / 16** |

Every layer (**16 / 16**) sits far above the uniform null in the exact same domain order (Chat < Math < Code < Hindi). Note an important caveat on why OLMoE Hindi nearly saturates at **98.0%** even with load-balancing training: Hindi is largely out-of-distribution for OLMoE's English-centric tokenizer, so Devanagari text shatters into repeated UTF-8 byte-fallback tokens (our 200 Hindi prompts averaged 250 / 256 tokens up against the truncation cap, vs. 107 tokens/prompt on English chat). That extreme 98% saturation is a **tokenizer byte-fallback effect, not Hindi semantics**, which directly reinforces the token-frequency mechanism described above.

## The thinking token effect

The thinking patterns of reasoning agents are very repetitive: they open with boilerplate tokens, which causes a sharp skew spike right at the start of generation. The spike lasts only a few steps, though, before sequences diverge into distinct answers.

In our actual Qwen3.6 chat traces (1x H100 NVL 94 GB), almost every sequence opens with `"Here's a thinking process:\n1. ..."` right after `<think>`. When 128 distinct requests decode in lockstep, the first 15 steps spike to **27.9x** skew (29.1x on code) before diverging and settling down to **6.67x** steady-state decode (still well above the 2.63x uniform null floor for B = 128).

<video autoplay loop muted playsinline width="691" style="border-radius: 10px; max-width: 100%; height: auto;">
  <source src="results/figures/blog/think_spike.mp4" type="video/mp4" />
</video>

## The image skew

Qwen is also a vision-language model: a separate vision encoder turns images into vision patch tokens that are fed into the main model. The important part is that those vision tokens still go through the exact same 256 experts as normal text tokens, so they behave like another specialized token subset and skew routing heavily.

In our measurements (1x H100 NVL 94 GB), image tokens hit **12.43x** skew across the corpus and **15.71x** within a single image. Even on full-bleed dense heatmaps with zero white background, skew still hits **14.08x**, and inside the same request image tokens route very differently from the text question (Spearman = 0.299).

<video autoplay loop muted playsinline width="691" style="border-radius: 10px; max-width: 100%; height: auto;">
  <source src="results/figures/blog/router_domains.mp4" type="video/mp4" />
</video>

## What we lose in the skew (measured across H100 SXM, A100 SXM4, and L4)

To measure what this 6x to 20x routing skew actually costs in wall-clock time without relying on an idealized `cost(n)` proxy, I benchmarked vLLM's actual grouped-MoE serving kernel (`fused_experts`, 32 local experts, CUDA-graphed) across **three real datacenter GPUs** spanning a 10x range in bandwidth and compute:

### 1. Measured serving-kernel rooflines

| Exact GPU (Architecture) | Kernel (32 experts) | Measured Bandwidth | Small-n Floor (ideal) | Achieved TFLOPS | `n_break` (meas / ideal) |
|---|---|---:|---:|---:|---:|
| **NVIDIA H100 80GB HBM3** *(Hopper SXM)* | `vllm_fused_fp8` | 2,569 GB/s | 2.03 us (1.22 us) | **387.0 TFLOPS** | **125 / 75** |
| **NVIDIA H100 80GB HBM3** *(Hopper SXM)* | `vllm_fused_bf16` | 2,578 GB/s | 2.72 us (2.44 us) | **360.2 TFLOPS** | **156 / 140** |
| **NVIDIA A100-SXM4-40GB** *(Ampere SXM)* | `vllm_fused_bf16` | 1,160 GB/s | 5.74 us (5.42 us) | **156.6 TFLOPS** | **143 / 135** |
| **NVIDIA L4** *(Ada GDDR6)* | `vllm_fused_fp8` | 254 GB/s | 14.14 us (12.39 us) | **37.0 TFLOPS** | **83 / 73** |
| **NVIDIA L4** *(Ada GDDR6)* | `vllm_fused_bf16` | 255 GB/s | 25.49 us (24.72 us) | **38.7 TFLOPS** | **157 / 152** |

Across all three architectures, `vllm_fused_bf16` lands at almost the exact same break-even (`n_break` = 143 to 157 tokens/expert) because memory bandwidth and achieved Triton compute scale together by ~10x from L4 to H100. On `vllm_fused_fp8`, weight reads halve while untuned Triton FP8 throughput stays close to bf16, dropping `n_break` to 83 (L4) and 125 (H100 SXM).

### 2. Direct real-trace kernel replay across all three GPUs

Feeding each of the 8 GPUs' exact 32-expert token counts from held-out Half B directly into vLLM's `fused_experts` kernel (with greedy placement fitted strictly on Half A, 5 layers x 3 steps = 15 samples per cell; A100 and L4 report medians with 95% bootstrap CIs on imbalance over 20 reps/call) shows consistent MoE-kernel straggler overhead and absolute `max_gpu` latency savings across all three cards:

| Batch T & Domain (In-Domain) | **H100 SXM (`fused_fp8`)** lin (`max_gpu` us) | **A100 SXM4 (`fused_bf16`)** lin [95% CI] (`max_gpu` us) | **L4 (`fused_fp8`)** lin [95% CI] (`max_gpu` us) |
|---|---|---|---|
| **T = 2,048 Chat** | +9.6% (101.2 -> 98.2 us) | +7.1% [4.1, 16.0] (249.1 -> 248.3 us) | +11.2% [8.7, 15.6] (681.9 -> 676.3 us) |
| **T = 2,048 Code** | +19.3% (106.6 -> 95.4 us) | +20.8% [19.9, 23.8] (281.4 -> 242.0 us) | +22.4% [18.0, 29.7] (756.0 -> 659.6 us) |
| **T = 2,048 Hindi** | +19.9% (109.0 -> 96.6 us) | +20.8% [17.8, 25.3] (292.9 -> 247.7 us) | +24.3% [19.2, 32.1] (779.9 -> 675.5 us) |
| **T = 8,192 Chat** | +24.7% (237.5 -> 209.8 us) | +20.9% [15.2, 31.1] (574.2 -> 508.7 us) | +29.7% [21.0, 43.5] (2,043 -> 1,829 us) |
| **T = 8,192 Code** | +38.9% (264.6 -> 218.8 us) | +40.4% [23.8, 48.7] (665.3 -> 514.9 us) | +57.3% [31.7, 65.0] (2,508 -> 1,872 us) |
| **T = 8,192 Hindi** | +43.7% (274.0 -> 207.4 us) | +42.8% [32.4, 50.9] (701.1 -> 508.4 us) | +56.5% [40.1, 63.2] (2,503 -> 1,821 us) |

On the real serving kernel, routing skew is **not** invisible on any of these three GPUs: it adds **+7% to +24%** straggler overhead inside the MoE kernel at T = 2,048 and **+21% to +57%** at T = 8,192, where in-domain greedy placement cuts `max_gpu` latency by roughly 28 to 67 us per layer on H100 SXM, 66 to 193 us on A100 SXM4, and 214 to 682 us on L4. At T = 32, individual samples frequently sit near or below the uniform null floor (1.16x on A100, 1.25x on L4), confirming that low-batch decode is noise-dominated. *(Cross-domain and cross-modal transfer recovery percentages with paired aggregate-ratio CIs and absolute us-saved CIs are deferred to Part 2 after re-running with the fixed paired aggregate bootstrap.)*

### Why end-to-end gains are still smaller (the Amdahl squeeze)

Those +10% to +44% H100 numbers are **inside the routed MoE kernel only**. To see how much of a layer the routed MoE kernel actually represents, I timed the other components of a Qwen3.6 **full-attention layer** (QKV+O projections, causal SDPA, router gate, shared expert, and `vllm_fused_fp8` routed MoE, excluding inter-GPU all-to-all) on the same **1x NVIDIA H100 80GB HBM3**:

| Batch T (1x H100 80GB HBM3, full-attn layer) | Attn Proj + SDPA | Gate + Shared | Routed MoE (`fused_fp8`) | **Routed MoE Share** |
|---:|---:|---:|---:|---:|
| **32** | 24.0 us | 33.7 us | 63.8 us | **52.5%** |
| **128** | 36.4 us | 35.5 us | 69.4 us | **49.1%** |
| **512** | 77.0 us | 42.0 us | 77.8 us | **39.6%** |
| **2,048** | 333.4 us | 74.7 us | 89.0 us | **17.9%** |
| **8,192** | 2,474.0 us | 226.3 us | 179.1 us | **6.2%** |

That creates a squeeze from both ends:
- At **small batches (T = 32 to 128)**, routed MoE is **~50%** of a full-attention layer, but the absolute time saved by greedy placement is tiny (1 to 3 us per layer, roughly 1% of the layer) and noisy.
- At **large single-sequence prefill (T = 8,192)**, MoE straggler overhead jumps to **+25% to +44%** on H100, but quadratic SDPA (2,069 us) shrinks routed MoE to **6.2%** of a full-attention layer (so even saving 66.6 us on Hindi is roughly 2.3% of a full-attention layer).

## Limitations

Several important caveats bound these measurements:
- **All-to-all communication is excluded:** On EP8, routing skew also changes token dispatch and combine volume across GPUs, so real multi-GPU end-to-end impact could move in either direction.
- **Only 10 of 40 layers are full-attention layers:** The layer breakdown above times Qwen3.6's 10 full-attention layers. The other 30 layers are linear-time Gated DeltaNet (GDN) layers, whose latency was not timed here; because GDN does not grow quadratically with sequence length, MoE's share in those 30 layers will be larger than 6.2% at T = 8,192. Whole-model end-to-end percentages require timing GDN layers directly.
- **Untuned Triton config for `E=32, N=512`:** `vllm 0.33.0` logged that no hand-tuned Triton JSON exists for `E=32, N=512` on H100 SXM (which is also why FP8 was only ~7% faster than bf16 at large n). A tuned kernel config would shift `n_break` and the exact straggler percentages.
- **Small-batch variance:** T = 32 deltas are tiny (1 to 3 us on H100) and individual samples frequently sit below the uniform null floor (producing undefined per-sample recovery CIs on A100 and L4), so small-batch recovery estimates should be read cautiously. On L4 `fused_fp8`, T = 128 also showed a sharp transient imbalance spike (+53% to +78%) likely from a Triton tile/occupancy boundary before settling back to +17% at T = 512.

## Next in Part 2: Trying to fix it (and what breaks)

Part 1 shows that skew costs **7% to 57%** inside the routed MoE kernel across H100, A100, and L4, while on H100 SXM the MoE kernel is **6% to 53%** of a full-attention layer. In Part 2, we test two separate ways of fixing it:
- **Live load balancing (vLLM EPLB) on 8x NVIDIA H100 80GB HBM3 (SXM):** balancedness improved (+0.034), yet end-to-end throughput dropped **10.2%** because async EPLB spent **4.6s to 6.5s per rearrange** staging weights through CPU RAM over Gloo (a weight-transfer bottleneck, separate from the kernel roofline above).
- **Offline static placement and transfer whiplash:** testing how in-domain greedy placement holds up when traffic shifts across domains, images, and reworded prompts (evaluated with paired aggregate-ratio CIs and absolute us-saved CIs).
- **Numerical trust checks:** FP8 vs. bf16 (68.4% exact top-8) and chunked prefill (88.2%) quietly flipping router decisions across 40 layers.

## Appendix and methodology

- **Model:** `Qwen/Qwen3.6-35B-A3B-FP8` (rev `c653bba4`, bf16 base `345d467b`), 40 MoE layers (30 Gated DeltaNet + 10 Full Attention), 256 routed experts, top-8 + 1 shared.
- **Trace capture (1x NVIDIA H100 NVL 94 GB):** 1,065,668 real tokens captured via non-mutating PyTorch forward hooks on all 40 `mlp.gate` modules (0.0 max logit diff vs. unhooked forward, 100% deterministic). Responses were generated offline with vLLM (`max_tokens=256`, greedy) and teacher-forced through HuggingFace Transformers.
- **Datasets:** `ultrachat_200k` (chat), `humaneval` + `mbpp` (code), `gsm8k` + `MATH-500` (math), `wikimedia/wikipedia` `20231101.hi` (Hindi), and 512 deterministic synthetic charts (bar, line, scatter, plus zero-white-canvas dense heatmaps) for vision.
- **Serving-kernel benchmarks (all CUDA-graphed `vllm` `fused_experts`, 32 local experts):** 1x NVIDIA H100 80GB HBM3 (`torch 2.14.0+cu130`, `vllm 0.33.0`, also used for the full-attention layer breakdown), 1x NVIDIA A100-SXM4-40GB (`torch 2.14.1+cu130`, 20 reps + 95% bootstrap CIs), and 1x NVIDIA L4 (`torch 2.14.1+cu130`, 20 reps + 95% bootstrap CIs).
- **Cross-model check:** `allenai/OLMoE-1B-7B-0924` (16 layers, 64 experts, top-8, bf16) hooked on NVIDIA A100-SXM4-40GB and NVIDIA L4 across chat, code, math, and hindi.
- **Full results:** All pre-registered predictions, raw CSVs, and reproduction scripts are in [`RESULTS.md`](RESULTS.md).
