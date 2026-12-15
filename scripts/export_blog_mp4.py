"""Batch-convert blog-native animated WebPs (results/figures/blog/*.webp)
into crisp, lightweight H.264 MP4s for personal blog (<video>), X, and LinkedIn.

Usage:
    .venv/bin/python scripts/export_blog_mp4.py
    .venv/bin/python scripts/export_blog_mp4.py --only router_domains
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image


def webp_to_mp4(src: Path, dst: Path, crf: int = 20) -> None:
    im = Image.open(src)
    w, h = im.size
    # H.264 yuv420p requires even width and height
    w_even = w - (w % 2)
    h_even = h - (h % 2)

    # Determine base frame duration (im.load() is required for Pillow WebP to populate duration!)
    durs = []
    for i in range(im.n_frames):
        im.seek(i)
        im.load()
        durs.append(int(im.info.get("duration", 85)))
    short_durs = [d for d in durs if d <= 150] or durs
    base_ms = min(short_durs)
    fps = 1000.0 / max(base_ms, 1)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w_even}x{h_even}",
        "-r", f"{fps:.4f}",
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", "slow",
        "-movflags", "+faststart",
        str(dst),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    total_written = 0
    for i in range(im.n_frames):
        im.seek(i)
        rgb = im.convert("RGB")
        if (w_even, h_even) != (w, h):
            rgb = rgb.crop((0, 0, w_even, h_even))
        raw = rgb.tobytes()
        reps = max(1, int(round(durs[i] / base_ms)))
        for _ in range(reps):
            proc.stdin.write(raw)
            total_written += 1
    proc.stdin.close()
    err = proc.stderr.read().decode(errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}) on {src}:\n{err[-800:]}")
    src_kb = src.stat().st_size / 1024
    dst_kb = dst.stat().st_size / 1024
    print(f"{src.stem:20s}  {w_even}x{h_even}  WebP {src_kb:6.0f} KB -> MP4 {dst_kb:5.0f} KB  ({src_kb / max(dst_kb, 1):.1f}x smaller)  [{total_written}f @ {fps:.1f}fps]")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/figures/blog")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    root = Path(args.dir)
    files = sorted(root.glob("*.webp"))
    if args.only:
        files = [p for p in files if p.stem == args.only]
    for p in files:
        webp_to_mp4(p, p.with_suffix(".mp4"), crf=args.crf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
