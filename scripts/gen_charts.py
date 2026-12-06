"""Generate deterministic chart images for E8 (modality).

No dataset licence, no network, same images on every machine: matplotlib with a
per-image seed. Four visual types x 128 images = 512 by default (three white-canvas
charts plus one full-bleed dense heatmap to control for white-background sparsity),
all 512x384 so the token count per image is constant.

Writes data/vision/charts.csv with columns:
    image_id, path, chart_type, question, seed
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TYPES = ("line", "bar", "scatter", "heatmap")
QUESTIONS = {
    "line": "Describe the trend shown in this chart.",
    "bar": "Which category is largest, and by how much?",
    "scatter": "Summarize the relationship between the two variables.",
    "heatmap": "Where are the highest-intensity regions in this image?",
}
SIZE = (5.12, 3.84)  # inches at dpi 100 -> 512x384


def make(path: Path, kind: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=SIZE, dpi=100)
    x = np.arange(12)
    if kind == "line":
        y = np.cumsum(rng.normal(0, 1, size=len(x))) + 20
        ax.plot(x, y, marker="o", linewidth=1.8)
        ax.set_xlabel("month")
        ax.set_ylabel("value")
        ax.set_title(f"{kind} {seed}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
    elif kind == "bar":
        v = rng.integers(5, 40, size=6)
        ax.bar(["A", "B", "C", "D", "E", "F"], v)
        ax.set_ylabel("count")
        ax.set_title(f"{kind} {seed}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
    elif kind == "scatter":
        a = rng.normal(0, 1, 80)
        b = 0.6 * a + rng.normal(0, 0.6, 80)
        ax.scatter(a, b, s=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{kind} {seed}")
        ax.grid(alpha=0.3)
        fig.tight_layout()
    else:
        # Full-bleed dense 2D field (no white canvas) to separate general image
        # patch routing from white-background chart sparsity.
        yy, xx = np.mgrid[0:48, 0:64]
        field = np.zeros_like(xx, dtype=np.float64)
        for _ in range(5):
            cx, cy = rng.uniform(5, 59), rng.uniform(5, 43)
            sx, sy = rng.uniform(4, 14), rng.uniform(4, 12)
            amp = rng.uniform(0.5, 2.0)
            field += amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        field += rng.normal(0, 0.15, size=field.shape)
        cmaps = ("viridis", "plasma", "inferno", "magma", "cividis")
        ax.imshow(field, cmap=cmaps[seed % len(cmaps)], aspect="auto")
        ax.axis("off")
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/vision")
    ap.add_argument("--per-type", type=int, default=128, help="128 x 4 = 512 images ~ 98k image tokens")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    image_id = 0
    for kind in TYPES:
        for i in range(args.per_type):
            seed = args.seed + 1000 * TYPES.index(kind) + i
            path = root / f"{kind}_{i:03d}.png"
            make(path, kind, seed)
            rows.append(
                {
                    "image_id": image_id,
                    "path": str(path),
                    "chart_type": kind,
                    "question": QUESTIONS[kind],
                    "seed": seed,
                }
            )
            image_id += 1

    with (root / "charts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} images to {root} and {root/'charts.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
