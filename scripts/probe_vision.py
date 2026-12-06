"""Pre-flight: does the real processor produce what capture_vision expects?

Run locally (no model weights needed):
    .venv/bin/python scripts/probe_vision.py
"""

import argparse
import json
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
REV = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
DEFAULT_IMG = Path(__file__).resolve().parent.parent / "data/vision/line_000.png"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(DEFAULT_IMG))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--revision", default=REV)
    args = ap.parse_args()

    proc = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    print("processor:", type(proc).__name__)

    img = Image.open(args.image).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": "Describe the trend shown in this chart."},
            ],
        }
    ]
    inputs = proc.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    print("keys:", sorted(inputs.keys()))
    for k, v in inputs.items():
        shape = tuple(v.shape) if hasattr(v, "shape") else type(v).__name__
        print(f"  {k:22s} {shape}")

    if "image_grid_thw" in inputs:
        grid = inputs["image_grid_thw"]
        print("image_grid_thw:", grid.tolist())
        n_img = int(grid.prod()) // (proc.image_processor.merge_size**2)
        print("image tokens expected:", n_img)

    ids = inputs["input_ids"][0]
    print("input_ids:", len(ids))
    print("decoded:", json.dumps(proc.tokenizer.decode(ids)[:300]))

    if "mm_token_type_ids" in inputs:
        mm = inputs["mm_token_type_ids"][0]
        vals, counts = mm.unique(return_counts=True)
        print("mm_token_type_ids:", dict(zip(vals.tolist(), counts.tolist())))
    else:
        print("mm_token_type_ids: ABSENT")


if __name__ == "__main__":
    main()
