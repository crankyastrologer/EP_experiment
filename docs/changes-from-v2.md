# What changed from plan v2, and why

Plan v2 was written on Fri 27 Nov 2026 and replaced by this repo's README +
`docs/experiments.md` the same day, before any data existed. Reasons are short.

## 1. Model: Qwen3.5-35B-A3B -> Qwen3.6-35B-A3B

**Why.** The skew measurement on 3.5 is already published: arXiv 2608.13962
reports measured 3.5 decode traces with hottest/mean 6.77x, Gini 0.491, top-8
share 15.4%, hot-set persistence 40.1%. Repeating it would be a book report.
JarvisLabs also benchmarked EP on this family on 4x H100, including EPLB.

**Cost of the switch.** Near zero: 3.6 has the identical config (40 layers, 256
experts, top-8, expert int 512, shared 512, hidden 2048, same layer pattern,
same MTP), the same architecture string, the same 34.9 GB FP8 size, and the same
vLLM classes. It is the Nov 2026 checkpoint of a model released in April 2026,
so no routing or placement study exists for this revision as far as I can find.

**New risk.** vLLM v0.34.0 shipped nine days after 3.6. A one-prompt + one-image
smoke test is now the first job on the box. If it fails, fall back to 3.5 and
say so; the methods do not change.

## 2. Novelty repositioned

**Before.** "How skewed is routing, and how much does placement recover."

**After.** "How much of the skew is above the finite-batch noise floor, and does
a placement fitted on one traffic mix survive a different modality and
phrasing."

The basic measurement is no longer a contribution. The contributions are the
null floor, modality, phrasing, cross-modal transfer, and the hash control.
Full evidence table in `docs/prior-art.md`.

## 3. New questions and predictions

- **Q7 / P7 modality**: image-token routing; within-image concentration vs
  across-image stability; text -> image placement transfer.
- **Q8 / P8 phrasing**: does the hot set survive paraphrasing, or is it lexical?
- **P9 quantization**: FP8 vs bf16 top-8 agreement (was a footnote check, now a
  reported result).
- **P10 chunking**: chunked-prefill invariance, an assumption every trace-based
  simulator makes.
- **P1c**: 3.6 should reproduce the 3.5 per-step signature within ~25%, with the
  null floor subtracted explicitly (the published 6.77x sits on a 2.63x floor at
  B=128, so about 28% of the visible excess is noise).

## 4. New experiments

- **E8 modality** (vision capture, text->image transfer).
- **E9 phrasing** (paraphrase stability).
- **E0** split into three named checks: capture correctness, FP8/bf16, chunking.
- **E10 optional**: 3.5 vs 3.6 on the same 20k tokens, to measure
  generation-to-generation routing drift.

## 5. Sessions

- **Session 1** grows by ~40 min: vision capture (100 images), paraphrase
  capture, and the bf16 load for P9. Still inside the 4 h cap, with a stated cut
  order.
- **Session 2** unchanged in shape: 4 launches, EP8 frozen / EP8 live / EP4 /
  EP2, `linear` only, text only. The EPLB-on-vs-off comparison is now framed as
  "predicted ordering vs measured", not as a novel finding, because JarvisLabs
  already reported EPLB hurting throughput.

## 6. What was dropped

- The claim of being first to measure skew on this model.
- Any implication that the real EP run validates round-robin or greedy
  placement. vLLM cannot load them; they stay simulated.
- "Text only" as a blanket statement: vision routing is now measured in HF,
  while the EP run remains text-only. Every result says which.
- **OLMoE-1B-7B as a local sanity check** (plan v2, section 3). It is 14 GB in
  bf16, so on an 8 GB 4060 it only runs 4-bit, which changes routing slightly
  and needs bitsandbytes on WSL. Its job — "does the analysis code work on real
  routing" — is now covered twice: the toy VLM proves the plumbing, and E0a on
  the H100 proves the capture against the real router. Deferred, not required.
  If Session 1 finishes early, it can come back as a 4-bit check.

## 7. What did not change

- The dropless assumption, the trace format (plus three columns), the null
  model, the cost model, the honesty rules, and the rule that predictions are
  not edited after data exists.
