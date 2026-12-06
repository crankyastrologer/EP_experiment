"""Capture routing for image + question samples (E8).

One image per forward, through the real processor, so the token layout is
exactly what serving sees. Images come from `scripts/gen_charts.py`, which is
deterministic and licence-free.

No generation here: we capture the prompt and the image tokens. Generated text
is a separate stage (E1), and mixing the two would make the modality comparison
harder to interpret.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from .hooks import RouterCapture
from .trace_io import save_trace


def read_items(csv_path: str | Path, limit: int | None = None) -> list[dict]:
    with open(csv_path, encoding="utf-8") as fh:
        items = list(csv.DictReader(fh))
    if limit:
        items = items[:limit]
    if not items:
        raise ValueError(f"no rows in {csv_path}")
    return items


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of True as (start, end_exclusive)."""
    out, start = [], None
    for i, f in enumerate(flags.tolist()):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(flags)))
    return out


def capture_images(model, processor, items, *, log=print) -> dict:
    device = next(model.parameters()).device
    tok = processor.tokenizer
    special = set(getattr(tok, "all_special_ids", []) or [])
    merge = processor.image_processor.merge_size

    tok_parts, id_parts, w_parts, meta_parts = [], [], [], []
    t0 = time.perf_counter()

    for n, item in enumerate(items):
        img = Image.open(item["path"]).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": item["question"]},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        ids = inputs["input_ids"][0].cpu().numpy()
        mm = inputs["mm_token_type_ids"][0].cpu().numpy()
        grid = inputs["image_grid_thw"]
        expected = int(grid.prod()) // (merge * merge)
        if int(mm.sum()) != expected:
            raise RuntimeError(
                f"image token count {int(mm.sum())} != grid/merge^2 {expected}"
            )
        runs = _runs(mm == 1)
        if len(runs) != len(grid):
            raise RuntimeError(f"{len(runs)} image runs for {len(grid)} images")

        with torch.no_grad(), RouterCapture(model, keep_weights=True) as cap:
            model(**inputs, use_cache=False)
        c = cap.take()
        if c.expert_ids.shape[0] != len(ids):
            raise RuntimeError(f"captured {c.expert_ids.shape[0]} != {len(ids)} tokens")

        image_col = np.full(len(ids), -1, dtype=np.int64)
        for k, (a, b) in enumerate(runs):
            image_col[a:b] = int(item["image_id"])

        tok_parts.append(ids.astype(np.int32))
        id_parts.append(c.expert_ids.numpy())
        w_parts.append(c.gate_weights.numpy())
        meta_parts.append(
            pd.DataFrame(
                {
                    "domain": "vision",
                    "sample_id": int(item["image_id"]),
                    "pos": np.arange(len(ids), dtype=np.int32),
                    "token_id": ids.astype(np.int32),
                    "modality": np.where(mm == 1, "image", "text"),
                    "image_id": image_col,
                    "chart_type": item.get("chart_type", "unknown"),
                    "paraphrase_id": 0,
                    "is_generated": False,
                    "is_template": np.isin(ids, list(special)),
                    "is_first": np.arange(len(ids)) == 0,
                }
            )
        )
        if (n + 1) % 10 == 0:
            dt = time.perf_counter() - t0
            log(f"  {n+1}/{len(items)} images, {sum(map(len, tok_parts))} tokens, {dt:.0f}s")

    tokens = np.concatenate(tok_parts)
    expert_ids = np.concatenate(id_parts, axis=0)
    weights = np.concatenate(w_parts, axis=0)
    meta = pd.concat(meta_parts, ignore_index=True)
    if expert_ids.shape[0] != len(tokens):
        raise RuntimeError(f"rows {expert_ids.shape[0]} vs tokens {len(tokens)}")
    return {
        "tokens": tokens,
        "expert_ids": expert_ids,
        "gate_weights": weights,
        "token_meta": meta,
        "layers": c.layers,
        "images": len(items),
    }


def build_meta(args, bundle: dict, model_cfg, items: list[dict]) -> dict:
    tm = bundle["token_meta"]
    return {
        "run_id": Path(args.out).name,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "id": args.model,
            "revision": args.revision,
            "quant": "bf16"
            if args.weights_rung == "hf-bf16"
            else (getattr(model_cfg, "quantization_config", None) and "fp8" or "bf16"),
            "weights_rung": args.weights_rung,
        },
        "datasets": {
            "vision": {
                "id": "synthetic-charts-v1",
                "generator": "scripts/gen_charts.py",
                "csv": args.csv,
                "n_images": len(items),
                "chart_types": sorted({i["chart_type"] for i in items}),
            }
        },
        "capture": {
            "engine": "transformers",
            "layers": len(bundle["layers"]),
            "top_k": int(getattr(model_cfg.text_config, "num_experts_per_tok", 0)),
            "num_experts": int(getattr(model_cfg.text_config, "num_experts", 0)),
        },
        "counts": {
            "tokens": int(len(bundle["tokens"])),
            "images": int(bundle["images"]),
            "image_tokens": int((tm["modality"] == "image").sum()),
            "text_tokens": int((tm["modality"] == "text").sum()),
        },
        "notes": "no generation; image + question only",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/vision/charts.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--weights-rung", default="hf-fp8", choices=["hf-fp8", "hf-bf16", "dequant"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    load_dtype = torch.bfloat16 if args.weights_rung == "hf-bf16" else "auto"
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=load_dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()

    items = read_items(args.csv, args.limit)
    print(f"{len(items)} images from {args.csv}")
    bundle = capture_images(model, processor, items)
    meta = build_meta(args, bundle, model.config, items)
    save_trace(
        args.out,
        tokens=bundle["tokens"],
        expert_ids=bundle["expert_ids"],
        gate_weights=bundle["gate_weights"],
        token_meta=bundle["token_meta"],
        meta=meta,
        layers=bundle["layers"],
    )
    print(json.dumps(meta["counts"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
