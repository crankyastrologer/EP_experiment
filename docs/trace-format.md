# Trace format

One directory per capture: `traces/<run_id>/`. `run_id` is
`YYYYMMDD-HHMMSS-<domain>-<split>`. Everything needed to reproduce it is inside.

Routing is captured by a forward hook on every MoE gate, holding the
teacher-forced sequence fixed. This works for text and for interleaved image
tokens alike: the gate sees every token, including image patches, in the same
way.

Routing is **dropless** here: every token's top-8 assignment is executed, with
no capacity factor and no token dropping. That is verified, not assumed. The HF
reference (`Qwen3_5MoeExperts.forward`) builds
`expert_mask = one_hot(top_k_index, num_experts + 1)` and then, for each expert,
takes `torch.where(expert_mask[expert_idx])` — every assigned token is
processed. vLLM's `FusedMoE` sorts tokens by expert and pads them to a block
size for the grouped GEMM; it never discards an assignment.

So the number of tokens in a step changes how long an expert takes, but not
*which* experts a token asks for. Tokens can be re-batched freely in the
simulator after capture.

What this does **not** claim:

- Context still matters. A token's hidden state depends on its own prefix, which
  is why the capture is teacher-forced on the exact prompt + response rather
  than on isolated tokens.
- Numerics still matter, weakly. Batching changes GEMM reduction order, and
  near-ties in the router can flip top-8. That is what E0b (FP8 vs bf16) and
  E0c (chunking) measure; report them, do not assume 100%.
- MTP / speculative decoding is excluded: those layers route on draft states.
- EPLB changes where experts live, not where tokens go, so it does not
  invalidate a trace.

If a capacity factor ever appears, this file is wrong and the traces are too:
routing would then be a function of the batch composition, and the simulator
would have to re-run the router per candidate batch.

## Files

| File | dtype / shape | Meaning |
|---|---|---|
| `meta.json` | — | everything needed to reproduce and cite |
| `tokens.npy` | int32 `[N]` | token ids, one row per captured token, in capture order |
| `expert_ids.npy` | uint8 `[N, L, 8]` | top-8 routed expert ids per layer per token |
| `gate_weights.npy` | float16 `[N, L, 8]`, optional | renormalised gate weights (sum to 1 across the 8) |
| `token_meta.parquet` | — | one row per token, aligned with `tokens.npy` |
| `layers.json` | — | ordered layer indices captured, `[0..39]` |

`L = 40`. Expert ids fit in uint8 exactly because there are 256 of them
(`0..255`). The MTP layer is **not** captured; if `L != 40`, the capture is
wrong.

## `token_meta.parquet`

| Column | Type | Meaning |
|---|---|---|
| `domain` | string | `chat` \| `code` \| `math` \| `hindi` \| `vision` |
| `sample_id` | int32 | dataset-sample identifier, stable across runs |
| `pos` | int32 | position within the sample, 0-based |
| `token_id` | int32 | duplicate of `tokens.npy`, for join sanity |
| `modality` | string | `text` \| `image` — image = a vision patch token |
| `image_id` | int32 | -1 when no image; otherwise the image's id in `meta.json` |
| `paraphrase_id` | int32 | 0 for the canonical prompt; 1-3 for rewrites (E9) |
| `is_generated` | bool | true for tokens produced by the model |
| `is_template` | bool | true for chat-template / special tokens |
| `is_first` | bool | position 0 of a sample (own analysis bucket) |

Aligned row-for-row with `tokens.npy`. `N` is the number of captured tokens
(prompt + generated + image patches + template). Analysis slices on `modality`,
`domain`, `paraphrase_id` and the boolean flags; nothing is dropped by default.

For vision, `modality="image"` marks the patch tokens produced by the
processor. The number of image tokens per image is recorded in `meta.json`
under `datasets.vision.tokens_per_image`; it must equal the count in
`token_meta` or the capture is wrong.

## `meta.json`

Required keys, all written by the capture script, none inferred later:

```json
{
  "run_id": "...",
  "captured_at_utc": "...",
  "model": {"id": "Qwen/Qwen3.6-35B-A3B-FP8", "revision": "c653bba4...",
            "quant": "fp8", "dtype": "float8_e4m3fn", "weights_rung": "hf-fp8"},
  "tokenizer": {"id": "...", "revision": "<sha>"},
  "datasets": {
    "text":  {"chat": {"id": "...", "revision": "...", "n_samples": 500,
                        "sample_ids_sha256": "..."},
              "code": {}, "math": {}, "hindi": {}},
    "vision": {"id": "synthetic-charts-v1", "generator": "scripts/gen_charts.py",
                "seed": 0, "n_images": 510, "tokens_per_image": 192},
    "paraphrase": {"generator": "pinned model <id>@<sha>, T=0, seed 0",
                    "n_base": 100, "n_variants": 3, "csv": "data/paraphrase.csv (to generate)"}
  },
  "generation": {"engine": "vllm|hf", "version": "...", "temperature": 0.0,
                  "top_p": 1.0, "max_tokens": 256, "seed": 0},
  "capture": {"engine": "transformers", "version": "...", "torch": "...",
              "cuda": "...", "gpu": "H100 SXM", "driver": "...",
              "layers": 40, "top_k": 8, "num_experts": 256},
  "counts": {"tokens": 523000, "text_tokens": 410000, "image_tokens": 96000,
              "prompt_tokens": 300000, "generated_tokens": 223000,
              "samples": 610, "images": 100},
  "notes": "text-only EP run; vision captured in HF only"
}
```

## Validation (must pass before a trace is used)

1. Shape: `expert_ids.shape == (N, 40, 8)`, values in `[0, 255]`, and
   `gate_weights` rows sum to 1 within 2e-2 (bf16 rounding margin).
2. E0a: recompute the router for one sample with no hooks; top-8 sets must match
   exactly.
3. Hand-check 3 prompts (one text, one image, one paraphrase).
4. `is_template` covers every special token id; assert count > 0 and that no
   template token leaks into the clean slice.
5. Vision: `#(modality == "image")` equals `n_images * tokens_per_image`, and
   each `image_id` has a contiguous run of positions (interleaved, not
   scattered).
6. Paraphrase: every `paraphrase_id` in 1-3 shares a `sample_id` with a
   `paraphrase_id == 0` row.

## Size

40 layers x 8 ids x 1 byte = 320 B/token for `expert_ids`, plus 640 B/token if
weights are kept. 1M tokens ~ 320 MB raw, ~960 MB with weights. Image tokens
are just tokens: 100 images x 256 patches adds 25.6k rows, negligible.

Store `.npy` (uncompressed, memmap-friendly); parquet compresses well but is
slower to slice by layer.
