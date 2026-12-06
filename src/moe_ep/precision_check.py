"""FP8 vs bf16 routing agreement (P9 / E0b).

Sequential loads: the FP8 checkpoint (35 GB) and the bf16 checkpoint (70 GB)
cannot be resident together on one 80 GB H100. So: capture FP8, free it, load
bf16, capture again on the same token sequences, compare top-8 sets.

Note: the router itself is not quantised (`mlp.gate` is in
`modules_to_not_convert`). Differences come from hidden states drifting through
FP8 expert weights, which is exactly what we want to measure.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np


def compare_sets(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: [N, L, K] expert ids. Returns per-layer and overall agreement."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    n, layers, k = a.shape
    sa = np.sort(a, axis=-1)
    sb = np.sort(b, axis=-1)
    eq = sa == sb  # [N, L, K]
    exact = eq.all(axis=-1)  # [N, L]
    # Jaccard per token per layer, using sets of the K ids
    jac = np.empty((n, layers), dtype=np.float64)
    for l in range(layers):
        for i in range(n):
            x, y = set(a[i, l].tolist()), set(b[i, l].tolist())
            jac[i, l] = len(x & y) / len(x | y)
    per_layer = []
    for l in range(layers):
        per_layer.append(
            {
                "layer": l,
                "exact_agreement": float(exact[:, l].mean()),
                "mean_jaccard": float(jac[:, l].mean()),
                "tokens_any_change": int((~exact[:, l]).sum()),
            }
        )
    return {
        "tokens": int(n),
        "layers": int(layers),
        "exact_agreement": float(exact.mean()),
        "mean_jaccard": float(jac.mean()),
        "worst_layer_agreement": float(min(p["exact_agreement"] for p in per_layer)),
        "per_layer": per_layer,
    }


def _load(model_id: str, revision: str, dtype):
    from transformers import AutoModelForImageTextToText

    return AutoModelForImageTextToText.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="JSONL of samples (prompt-only is fine)")
    ap.add_argument("--out", default="results/precision")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--fp8-model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--fp8-revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--bf16-model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--bf16-revision", default="345d467b117d1fd5eda9b879a5988de9ae5f47a7")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (100, 40, 8), dtype=np.uint8)
        b = a.copy()
        b[:3, :, 0] = ((b[:3, :, 0].astype(np.int16) + 1) % 256).astype(np.uint8)
        r = compare_sets(a, b)
        print(json.dumps({k: r[k] for k in ("tokens", "layers", "exact_agreement", "mean_jaccard")}, indent=2))
        return 0

    import torch
    from transformers import AutoTokenizer

    from .capture_text import capture_samples, read_samples

    tok = AutoTokenizer.from_pretrained(args.fp8_model, revision=args.fp8_revision)
    samples = read_samples(args.samples, args.limit)

    t0 = time.perf_counter()
    print(f"loading FP8 {args.fp8_model}")
    model = _load(args.fp8_model, args.fp8_revision, "auto")
    fp8 = capture_samples(model, tok, samples, max_len=args.max_len, keep_weights=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"fp8 done in {time.perf_counter()-t0:.0f}s")

    t1 = time.perf_counter()
    print(f"loading bf16 {args.bf16_model}")
    model = _load(args.bf16_model, args.bf16_revision, torch.bfloat16)
    bf16 = capture_samples(model, tok, samples, max_len=args.max_len, keep_weights=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"bf16 done in {time.perf_counter()-t1:.0f}s")

    if fp8["tokens"].tolist() != bf16["tokens"].tolist():
        raise RuntimeError("token sequences differ between runs; tokenizer mismatch")

    r = compare_sets(fp8["expert_ids"], bf16["expert_ids"])
    r["model"] = {"fp8": args.fp8_revision, "bf16": args.bf16_revision}
    r["samples"] = args.samples
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(r, indent=2))
    with out.with_suffix(".csv").open("w", encoding="utf-8") as fh:
        fh.write("layer,exact_agreement,mean_jaccard,tokens_any_change\n")
        for p in r["per_layer"]:
            fh.write(
                f"{p['layer']},{p['exact_agreement']:.6f},"
                f"{p['mean_jaccard']:.6f},{p['tokens_any_change']}\n"
            )
    print(
        f"exact top-8 agreement {r['exact_agreement']:.4f}, "
        f"mean Jaccard {r['mean_jaccard']:.4f}, "
        f"worst layer {r['worst_layer_agreement']:.4f}"
    )
    print(f"wrote {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
