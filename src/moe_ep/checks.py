"""Trust checks E0a/E0c: determinism and chunked-prefill invariance.

E0a (determinism): the same input twice must choose the same top-8 everywhere.

E0c (chunked prefill): a full forward and a KV-cached chunked forward must choose
the same experts at every position. Every trace-based simulator assumes routing
depends on the prefix, not on how the prefix was batched. This measures it.

Both are cheap. Run them before quoting any trace result.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from .hooks import RouterCapture
from .precision_check import compare_sets


def _chunk_forward(model, chunk: torch.Tensor, past, attn, start: int):
    params = inspect.signature(model.forward).parameters
    cache_key = "cache" if "cache" in params else "past_key_values"
    kwargs = {
        "input_ids": chunk,
        "attention_mask": attn[:, : start + chunk.shape[1]],
        cache_key: past,
        "use_cache": True,
    }
    cache_pos = torch.arange(start, start + chunk.shape[1], device=chunk.device)
    try:
        return model(cache_position=cache_pos, **kwargs)
    except TypeError:
        # Some wrappers do not expose cache_position; the cache length is enough.
        return model(**kwargs)


def capture_full(model, ids: torch.Tensor) -> np.ndarray:
    """One forward over the whole sequence. Returns [T, L, K] uint8."""
    with torch.no_grad(), RouterCapture(model) as cap:
        model(input_ids=ids, use_cache=False)
    return cap.take().expert_ids.numpy()


def capture_chunked(model, ids: torch.Tensor, chunk_size: int) -> np.ndarray:
    """KV-cached chunked forward. Returns [T, L, K] uint8."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    total = ids.shape[1]
    attn = torch.ones((1, total), dtype=torch.long, device=ids.device)
    parts: list[np.ndarray] = []
    past = None
    for start in range(0, total, chunk_size):
        chunk = ids[:, start : start + chunk_size]
        with torch.no_grad(), RouterCapture(model) as cap:
            out = _chunk_forward(model, chunk, past, attn, start)
        parts.append(cap.take().expert_ids.numpy())
        past = out.past_key_values
    if len(parts) == 1:
        return parts[0]
    return np.concatenate(parts, axis=0)


def no_hook_invariance(model, ids: torch.Tensor) -> dict:
    """E0a: verify RouterCapture hooks do not perturb forward output logits."""
    with torch.no_grad():
        clean = model(input_ids=ids, use_cache=False).logits
    with torch.no_grad(), RouterCapture(model) as cap:
        hooked = model(input_ids=ids, use_cache=False).logits
    cap.take()
    exact = bool(torch.equal(clean, hooked))
    max_diff = float((clean.float() - hooked.float()).abs().max().item())
    return {"exact": exact, "max_abs_diff": max_diff}


def determinism(model, ids: torch.Tensor, runs: int = 2) -> dict:
    first = capture_full(model, ids)
    same = True
    for _ in range(runs - 1):
        again = capture_full(model, ids)
        same = same and bool(np.array_equal(first, again))
    return {"runs": runs, "exact": same}


def chunked_invariance(
    model, ids: torch.Tensor, chunk_size: int
) -> dict:
    full = capture_full(model, ids)
    chunked = capture_chunked(model, ids, chunk_size)
    if chunked.shape != full.shape:
        raise RuntimeError(f"chunked shape {chunked.shape} != full {full.shape}")
    cmp = compare_sets(full, chunked)
    return {
        "tokens": int(full.shape[0]),
        "layers": int(full.shape[1]),
        "chunk_size": int(chunk_size),
        "n_chunks": int(np.ceil(full.shape[0] / chunk_size)),
        "exact_agreement": cmp["exact_agreement"],
        "mean_jaccard": cmp["mean_jaccard"],
        "worst_layer_agreement": cmp["worst_layer_agreement"],
        "per_layer": cmp["per_layer"],
    }


def _run_toy(args) -> dict:
    from transformers import Qwen3_5MoeForCausalLM

    from .toy import tiny_config

    torch.manual_seed(0)
    cfg = tiny_config()
    model = Qwen3_5MoeForCausalLM(cfg).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    ids = torch.randint(0, cfg.vocab_size, (1, args.max_len), device=dev)
    no_hook = no_hook_invariance(model, ids)
    det = determinism(model, ids, runs=2)
    chunk = chunked_invariance(model, ids, chunk_size=args.chunk_size)
    return {
        "toy": True,
        "device": dev,
        "layers": cfg.num_hidden_layers,
        "experts": cfg.num_experts,
        "no_hook": no_hook,
        "determinism": det,
        "chunked": chunk,
    }


def _run_real(args) -> dict:
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from .capture_text import encode, read_samples

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        dtype="auto",
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    dev = next(model.parameters()).device

    samples = read_samples(args.samples, args.limit)
    out = []
    for s in samples:
        _, full_ids = encode(tok, s)
        ids_np = full_ids[: args.max_len]
        ids = torch.tensor(ids_np, device=dev)[None]
        # Ensure we actually exercise multi-chunk KV caching even on short prompts.
        eff_chunk = (
            args.chunk_size
            if len(ids_np) > args.chunk_size
            else max(1, len(ids_np) // 4)
        )
        no_hook = no_hook_invariance(model, ids)
        det = determinism(model, ids, runs=2)
        chunk = chunked_invariance(model, ids, chunk_size=eff_chunk)
        out.append(
            {
                "sample_id": s.sample_id,
                "tokens": int(len(ids_np)),
                "no_hook": no_hook,
                "determinism": det,
                "chunked": chunk,
            }
        )
    return {"toy": False, "samples": out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", help="JSONL samples; required unless --toy")
    ap.add_argument("--out", default="results/e0_checks.json")
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--toy", action="store_true")
    args = ap.parse_args()

    if args.toy:
        result = _run_toy(args)
    else:
        if not args.samples:
            ap.error("--samples is required unless --toy")
        result = _run_real(args)

    # P10: >= 99.9% identical sets; no-hook and determinism must be exact.
    checks = []
    if args.toy:
        checks.append(result["no_hook"]["exact"])
        checks.append(result["determinism"]["exact"])
        checks.append(result["chunked"]["exact_agreement"] >= 0.999)
    else:
        for s in result["samples"]:
            checks.append(s["no_hook"]["exact"])
            checks.append(s["determinism"]["exact"])
            checks.append(s["chunked"]["exact_agreement"] >= 0.999)
    result["summary"] = {"pass": all(checks), "checks": len(checks)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["summary"]))
    if args.toy:
        print(json.dumps(result["chunked"], indent=2))
    print(f"wrote {out}")
    return 0 if result["summary"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
