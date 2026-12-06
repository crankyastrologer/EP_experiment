"""Pre-flight: does the real processor produce what capture_vision expects?

Run locally (no model weights needed):
    .venv/bin/python scripts/probe_vision.py
"""

import json

from PIL import Image
from transformers import AutoProcessor

MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"


def main() -> None:
    proc = AutoProcessor.from_pretrained(MODEL)
    print("processor:", type(proc).__name__)

    path = "data/vision/line_000.png"
    img = Image.open(path).convert("RGB")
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
