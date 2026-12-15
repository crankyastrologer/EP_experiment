"""Downscale (Lanczos supersampling) and optimize all animations to 960x540
for a 691px personal blog column + social sharing.

Reads high-res masters from results/figures/gifs/*.webp and writes optimized
web-ready WebPs to results/figures/web/*.webp (keeping ~2/3 of frames for ~9-10 fps
smooth motion at ~3.5-5x smaller file size).
"""

from __future__ import annotations

import shutil
from pathlib import Path
from PIL import Image

SRC_DIR = Path("results/figures/gifs")
OUT_DIR = Path("results/figures/web")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = [
    "noise_floor",
    "think_spike",
    "eplb_race",
    "router_domains",
    "transfer_whiplash",
    "rounding_cascade",
    "hbm_cliff_dark",
]

W, H = 960, 540


def optimize_one(name: str) -> None:
    src = SRC_DIR / f"{name}.webp"
    if not src.exists():
        print(f"skip {name} (missing {src})")
        return

    im = Image.open(src)
    frames: list[Image.Image] = []
    durations: list[int] = []

    # Keep 2 out of every 3 short frames (merging dropped frame's duration so total
    # playback speed stays IDENTICAL!), while always keeping long hold frames (>150ms).
    carry_dur = 0
    for i in range(im.n_frames):
        im.seek(i)
        dur = int(im.info.get("duration", 75))
        is_hold = dur > 150 or i == 0 or i == im.n_frames - 1
        if not is_hold and (i % 3 == 2):
            carry_dur += dur
            continue
        rgb = im.convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        frames.append(rgb)
        durations.append(dur + carry_dur)
        carry_dur = 0
    if carry_dur and durations:
        durations[-1] += carry_dur

    dst_webp = OUT_DIR / f"{name}.webp"
    frames[0].save(
        dst_webp,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        quality=72,
        method=4,
    )
    src_kb = src.stat().st_size / 1024
    dst_kb = dst_webp.stat().st_size / 1024
    print(f"{name:20s}  {src_kb:7.0f} KB -> {dst_kb:6.0f} KB  ({src_kb / max(dst_kb, 1):.1f}x smaller)  [{len(frames)}/{im.n_frames} frames]")


def main() -> None:
    for name in TARGETS:
        optimize_one(name)
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.webp")) / (1024 * 1024)
    print(f"\nTotal optimized WebP (all {len(TARGETS)} files): {total_mb:.2f} MB in {OUT_DIR}")
    print("ffmpeg on PATH:", shutil.which("ffmpeg"))


if __name__ == "__main__":
    main()
