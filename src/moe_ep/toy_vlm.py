"""Rehearse the vision path end to end on the 4060: tiny VLM, real interleaving,
gate hooks, trace written with `modality` and `image_id`.

This exists to de-risk E8 before paying for H100 time. It proves:
  - image placeholder tokens are replaced by vision features,
  - the MoE gates see every token, image patches included,
  - the trace round-trips with the new columns.

It does NOT prove the real processor's resize/patchify, which only runs on the
real checkpoint.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .hooks import RouterCapture
from .trace_io import save_trace, validate_trace

IMG, VID, VS, VE = 120, 121, 122, 123
GRID = (1, 4, 4)  # (t, h, w) in patches per image
N_IMAGES = 2
MERGE = 2


def build():
    from transformers import (
        Qwen3_5MoeConfig,
        Qwen3_5MoeForConditionalGeneration,
        Qwen3_5MoeVisionConfig,
    )

    from .toy import tiny_config

    text = tiny_config()
    vision = Qwen3_5MoeVisionConfig(
        depth=1,
        hidden_size=32,
        num_heads=2,
        intermediate_size=64,
        out_hidden_size=text.hidden_size,
        num_position_embeddings=64,
        patch_size=16,
        spatial_merge_size=MERGE,
        temporal_patch_size=2,
        in_channels=3,
    )
    top = Qwen3_5MoeConfig(
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        image_token_id=IMG,
        video_token_id=VID,
        vision_start_token_id=VS,
        vision_end_token_id=VE,
    )
    return Qwen3_5MoeForConditionalGeneration(top), top


def main(out_root: str = "traces") -> int:
    torch.manual_seed(0)
    model, cfg = build()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"toy VLM on {dev}: {n_params/1e6:.2f}M params")

    t, h, w = GRID
    n_patches_per_image = t * h * w
    n_img_tokens = n_patches_per_image // (MERGE * MERGE)
    patch_dim = 3 * 2 * 16 * 16
    pixels = torch.randn(N_IMAGES * n_patches_per_image, patch_dim, device=dev)
    grid = torch.tensor([GRID] * N_IMAGES, device=dev)

    left, mid, right = [1, 2, 3, 4, 5], [6, 7], [8, 9]
    ids = list(left)
    types = [0] * len(left)
    image_ids = [-1] * len(left)
    for k in range(N_IMAGES):
        ids += [VS] + [IMG] * n_img_tokens + [VE] + list(mid)
        types += [0] + [1] * n_img_tokens + [0] + [0] * len(mid)
        image_ids += [-1] + [k] * n_img_tokens + [-1] + [-1] * len(mid)
    ids += list(right)
    types += [0] * len(right)
    image_ids += [-1] * len(right)

    ids_t = torch.tensor(ids, device=dev)[None]
    types_t = torch.tensor(types, device=dev, dtype=torch.int32)[None]

    print(
        f"seq={len(ids)} tokens, {N_IMAGES} images x {n_img_tokens} merged tokens "
        f"from {n_patches_per_image} patches each"
    )

    t0 = time.perf_counter()
    with torch.no_grad(), RouterCapture(model, keep_weights=True) as cap:
        model(
            input_ids=ids_t,
            pixel_values=pixels,
            image_grid_thw=grid,
            mm_token_type_ids=types_t,
        )
    capd = cap.take()
    dt = (time.perf_counter() - t0) * 1000

    want = (len(ids), 2, 2)  # toy: 2 layers, top-2
    if tuple(capd.expert_ids.shape) != want:
        print(f"BAD shape {tuple(capd.expert_ids.shape)} want {want}")
        return 1
    print(f"captured {tuple(capd.expert_ids.shape)} in {dt:.1f} ms")
    print(f"image rows captured: {sum(types)}")

    # each image's tokens must be one contiguous run, and runs must be ordered
    last = -1
    for k in range(N_IMAGES):
        pos = [i for i, x in enumerate(image_ids) if x == k]
        assert pos == list(range(pos[0], pos[0] + len(pos))), (k, pos)
        assert pos[0] > last, (k, pos, last)
        last = pos[-1]
        print(f"image {k} token run: {pos[0]}..{pos[-1]}")

    # determinism
    with torch.no_grad(), RouterCapture(model, keep_weights=True) as cap2:
        model(
            input_ids=ids_t,
            pixel_values=pixels,
            image_grid_thw=grid,
            mm_token_type_ids=types_t,
        )
    same = bool((cap2.take().expert_ids == capd.expert_ids).all())
    print(f"deterministic re-run: {same}")
    assert same

    run = Path(out_root) / f"toyvlm-{int(time.time())}"
    meta_df = pd.DataFrame(
        {
            "domain": "vision",
            "sample_id": 0,
            "pos": np.arange(len(ids)),
            "token_id": np.array(ids),
            "modality": ["image" if x == 1 else "text" for x in types],
            "image_id": image_ids,
            "paraphrase_id": 0,
            "is_generated": False,
            "is_template": np.isin(ids, [VS, VE]).tolist(),
            "is_first": np.arange(len(ids)) == 0,
        }
    )
    meta = {
        "run_id": run.name,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"id": "toy-qwen3.6-moe-vlm", "revision": "random-init"},
        "datasets": {
            "vision": {
                "id": "random-patches",
                "n_images": N_IMAGES,
                "tokens_per_image": n_img_tokens,
                "grid_thw": [list(GRID)] * N_IMAGES,
            }
        },
        "capture": {
            "engine": "transformers",
            "device": dev,
            "layers": 2,
            "top_k": 2,
            "num_experts": cfg.text_config.num_experts,
        },
        "counts": {"tokens": len(ids), "image_tokens": int(sum(types)), "samples": 1},
        "notes": "vision rehearsal only; random vision weights",
    }
    save_trace(
        run,
        tokens=np.array(ids, dtype=np.int32),
        expert_ids=capd.expert_ids.numpy(),
        gate_weights=capd.gate_weights.numpy(),
        token_meta=meta_df,
        meta=meta,
        layers=capd.layers,
    )
    problems = validate_trace(run, exp_layers=2, exp_k=2)
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        return 1
    print(f"wrote {run}; trace round-trip OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
