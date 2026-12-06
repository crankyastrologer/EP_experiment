# Prior art, and what is actually new

Checked 2026-11-27. Verification status is marked per entry: **[read]** = I read
the abstract/section text; **[snippet]** = search-result excerpt only, verify
before citing a number.

The short version: the skew measurement on this model family is published. The
noise floor, the modality axis and the phrasing axis are not. The project is
positioned on those three, not on "we measured skew first".

---

## 1. The paper that changes the framing

**arXiv 2608.13962 — "MoE Expert Execution in Disaggregated LLM Serving with a
High-Bandwidth ReRAM Near-Memory Architecture"** (Shao et al., HKUST + Alibaba
Cloud, 14 Aug 2026). **[read]**

Measured Qwen3.5-35B-A3B decode routing (Alpaca ×2 seeds, code, B ∈ {8, 64,
128}) and reports, in its Table II and Fig. 4:

| Quantity | Qwen3.5-35B | Qwen3.5-397B |
|---|---|---|
| Hottest / mean load (per layer, per step) | **6.77×** | 12.5× |
| Global peak hottest / mean | **9.83×** | 47.3× |
| Range across campaign | [6.4, 9.9]× | [12.5, 18.2]× |
| Top-8 slot share (uniform) | **15.4%** (3.13%) | 12.7% (1.56%) |
| Top-16 slot share (uniform) | 25.4% (6.25%) | 20.3% (3.13%) |
| Mean per-layer Gini | **0.491** | 0.534 |
| Hot-set persistence | **40.1%** | 49.4% |
| Active-expert union vs batch | 8 → **168.6 / 256** at B=64 | — |

What this takes off the table: "per-layer skew is large", "hot experts persist",
"the active union grows with batch", "routing is skewed enough to create
stragglers". It also has a uniform-routing reference — but only as the analytic
slot share (3.13% = 8/256), not as a finite-batch null distribution.

What it does **not** do: subtract a sampling floor; test modality or phrasing;
fit a placement on one domain and evaluate on another; report prefill; compare
against a hash-routed control. Its batch sweep is B ≤ 128 decode, and its
purpose is a ReRAM architecture, so the placement logic is coactivation-aware
hardware mapping, not `max-GPU cost` under an EP cost model.

It also gives us a validation target. At B=128 there are 1,024 assignments,
mean 4 per expert, so the uniform floor for hottest/mean is **2.63×** (simulated,
p99 3.25), not 1.0.
Our trace capture should reproduce the 6.77× / Gini 0.491 / 15.4% shape on 3.5
(if we run it as a bridge) or a close variant on 3.6. If it does not, debug
before spending the session.

---

## 2. The EP benchmark that already exists

**JarvisLabs, "Expert Parallelism and Mixed Parallelism Strategies in vLLM"**
(Jaydev Tonde, 13 Apr 2026). **[read]**

4× H100 80 GB, Qwen3.5-35B-A3B, ShareGPT, 1000 prompts, concurrency 60-420,
`vllm bench serve`. Configs: no-EP TP2, EP+TP2, EP+TP4, EP+DP2, EP+DP4,
EP+DP2+EPLB. Headline results: EP+TP4 best (7,188 tok/s at 360, 33% over the
no-EP baseline); **EPLB reduced throughput, TTFT, TPOT and ITL**; EP+DP4 falls
over at concurrency 300; EP+DP4+EPLB crashed.

Why this does not kill E7, but narrows it:

- Their EPLB run used the default `window_size=1000`, `step_interval=3000`, so
  it never rebalanced meaningfully inside a benchmark.
- No balancedness logs, no per-rank load analysis, no frozen-EPLB control.
- No trace-based prediction to compare against.
- It is a blog, not a controlled experiment, and the numbers contain an
  acknowledged anomaly.

Our E7 is therefore "does the trace-based prediction order the configs
correctly, and what does the balancedness trace show", not "EPLB is good/bad".
Cite them; do not compete with them.

---

## 3. Routing structure on this exact model

**arXiv 2607.20427 — "Is MoE Routing a Huffman Code?"** (Tsao, Lin, Wang; NTU +
A*STAR, 8 May 2026). **[read]**

Argues routing looks like Huffman coding (frequent tokens → short codes) in
Phi-3.5-MoE and Gemma-4-27B-A4B, and identifies a **redundancy trap in
Qwen3.5-35B-A3B**: at low effective sparsity, load balancing creates functional
duplicate experts, masking the signal. Has appendices with expert functional
profiles and pruning levels for this model.

Overlap: expert specialization / redundancy on this model, and an argument that
load balancing shapes routing. Difference: it is about *why* routing looks the
way it does and what to prune; we are about *where tokens land per step* and
what that costs under EP. Cite it when discussing functional redundancy and do
not claim to discover expert specialization.

---

## 4. Load balancing that is already better than static placement

| Work | Idea | Status |
|---|---|---|
| **LLEP** — arXiv 2601.17111, "Least-Loaded Expert Parallelism" | Dynamic rerouting of excess tokens + expert params; up to 5× speedup, 4× memory reduction; ~1.9× on gpt-oss-120b | **[read]** |
| **EasyBalance** — arXiv 2608.07964 | Cross-layer scheduling, no remapping; >40% GPU-idle reduction | **[read]** |
| **Weave** — arXiv 2611.27765 | Routing-adaptive warp scheduling in MoE megakernels; EPLB combination experiment across six models | **[read abstract]**; the "1.37 → 1.27 with 32 redundant experts" figure is **[snippet]** — verify before citing |
| **FreeBalance** — arXiv 2608.14205 | Pre-routing online balancing via residual workload prediction | **[snippet]** |
| **Decoding the Skew** — arXiv 2607.23099 | Distribution-aware MoE inference with adaptive kernel dispatch | **[snippet]**, title only |

Consequence for E3: static placement is not the state of the art, and a
reviewer will say so. Our answer is not "static placement wins" — it is "here
is the part of the imbalance a static placement can and cannot fix, measured
against the noise floor, and here is how it transfers". LLEP/EasyBalance are the
baselines the discussion must acknowledge; EasyBalance in particular is the
strongest argument that per-layer placement is the wrong lever.

---

## 5. Adjacent, not yet read carefully

- **arXiv 2609.04575**, "Training-Free Halving of Activated Experts in
  Fine-Grained MoE": Qwen3.6-35B-A3B, 8 → 4 experts, 4.65-point MMLU drop.
  **[snippet]** Confirms 3.6 is already being studied, but for pruning, not
  routing or EP.
- **vLLM Ascend EPLB docs** name Qwen3.6-35B-A3B as a supported deployment.
  Deployment documentation, no analysis.
- **NVIDIA-NeMo Automodel discussion #1266**: per-expert routing visibility
  during training. Tooling, not inference.

---

## 6. What is still ours

| Claim | Why it is open | Confidence |
|---|---|---|
| Finite-batch **null floor** for per-step skew | Published work compares to an analytic uniform *share*, never simulates the same-T floor | high |
| **Modality** axis: image-token routing, within vs across image | All published traces are text; the model is a VLM | high |
| **Cross-modal placement transfer** | Follows from the above; nobody fits on text and evaluates on images | high |
| **Phrasing** stability of the hot set | No paraphrase study found | medium-high |
| **Cross-domain transfer** incl. math and Hindi | Published campaign is Alpaca + code | medium-high |
| **Hash-routing control** (DeepSeek-V4-Flash `tid2eid`) | No comparable analysis found | high |
| **Prefill vs decode** under a measured `cost(n)` | Published work is decode-only; EP blog is end-to-end | medium |
| **Trace → simulator → real EP** ordering check | EP numbers and traces exist separately, never linked | medium |
| FP8-vs-bf16 routing agreement, chunked-prefill invariance | Rarely reported anywhere | high (but small) |

## 7. How to position the write-up

Open with the published number, not with "MoE routing is skewed":

> A recent measured study reports hottest/mean 6.77× on Qwen3.5-35B-A3B decode
> at B=128. At that batch the uniform-routing floor is 2.63× (p99 3.25). So
> about 28% of the visible excess above 1.0 is the floor, and the fraction
> changes with batch size, domain, modality and phrasing. This work measures
> that fraction and asks whether a placement fitted on one traffic mix survives
> another.

That framing is defensible against every paper in this file, and it makes the
negative result ("placement cannot fix noise") a contribution rather than a
failure.
