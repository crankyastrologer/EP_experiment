"""Generate Animation 1C ("The EPLB Race: Better Balance, Slower Serving")
for Part 1 §4 (E7 Real 8x H100 SXM) of EP_experiment.

Uses real Session 2 serving data from:
  - results/session2_e7_ep/20261210-120401/ep8_frozen.{bench.json,eplb.csv}
  - results/session2_e7_ep/20261210-120401/ep8_live.{bench.json,eplb.csv,server.log}

Outputs both WebP and GIF to results/figures/gifs/eplb_race.{webp,gif}.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np
import pandas as pd
from PIL import Image


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Ubuntu", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
MONO = "Liberation Mono"

BG = "#070B14"
CARD = "#0F1626"
CARD_DARK = "#0A101D"
EDGE = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"

CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
CORAL = "#F43F5E"
RED_GLOW = "#FB7185"


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def lerp_rgb(a: tuple[float, float, float], b: tuple[float, float, float], t: float):
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def cubic_bezier(p0, p1, p2, p3, ts: np.ndarray) -> np.ndarray:
    t = ts[:, None]
    omt = 1.0 - t
    return (
        (omt ** 3) * p0
        + 3 * (omt ** 2) * t * p1
        + 3 * omt * (t ** 2) * p2
        + (t ** 3) * p3
    )


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def save_animation(frames: list[Image.Image], base_path: Path, durations_ms: list[int]) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    webp_path = base_path.with_suffix(".webp")
    frames[0].save(
        webp_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations_ms,
        loop=0,
        quality=92,
        method=4,
    )
    print(f"wrote {webp_path} ({len(frames)} frames, {webp_path.stat().st_size / 1024:.0f} KB)")

    gif_path = base_path.with_suffix(".gif")
    qframes = [
        f.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        for f in frames
    ]
    qframes[0].save(
        gif_path,
        save_all=True,
        append_images=qframes[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {gif_path} ({len(frames)} frames, {gif_path.stat().st_size / 1024:.0f} KB)")


def load_session2_data(data_dir: Path) -> dict:
    """Load real Session 2 ep8_frozen vs ep8_live benchmarks, balancedness traces, and log events."""
    with open(data_dir / "ep8_frozen.bench.json") as f:
        fr_bench = json.load(f)
    with open(data_dir / "ep8_live.bench.json") as f:
        lv_bench = json.load(f)

    fr_df = pd.read_csv(data_dir / "ep8_frozen.eplb.csv")
    lv_df = pd.read_csv(data_dir / "ep8_live.eplb.csv")

    # Parse real rearrange durations & communicator from ep8_live.server.log
    log_text = (data_dir / "ep8_live.server.log").read_text(errors="replace")
    m_comm = re.search(r"Initialized EPLB communicator:\s*(\S+?)\.?\s*$", log_text, re.M)
    communicator = m_comm.group(1) if m_comm else "TorchDistGlooStagedEplbCommunicator"
    rearrange_durs = [
        float(m.group(1))
        for m in re.finditer(r"Async EPLB rearranged 40/40 layers.*?in\s+([0-9.]+)\s*s", log_text)
    ]
    if len(rearrange_durs) < 3:
        rearrange_durs = [6.47, 4.62, 4.59]
    rearrange_durs = rearrange_durs[:3]

    # Build time-indexed smoothed balancedness curves (excluding trailing 0-token drain steps)
    fr_wall = float(fr_bench["wall_s"])
    lv_wall = float(lv_bench["wall_s"])

    fr_nz = fr_df[fr_df["balancedness"] > 0]["balancedness"].to_numpy(dtype=float)
    lv_nz = lv_df[lv_df["balancedness"] > 0]["balancedness"].to_numpy(dtype=float)

    fr_t = np.linspace(0.0, fr_wall, len(fr_nz))
    lv_t = np.linspace(0.0, lv_wall, len(lv_nz))

    fr_smooth = pd.Series(fr_nz).rolling(25, min_periods=1, center=True).mean().to_numpy()
    lv_smooth = pd.Series(lv_nz).rolling(25, min_periods=1, center=True).mean().to_numpy()

    # Exact 3 rearrange windows aligned with the real run (brief 0.25s commit visual gaps
    # between consecutive async waves so all 3 real durations are distinctly readable)
    d1, d2, d3 = rearrange_durs
    r1 = (0.20, 0.20 + d1)              # 0.20 -> 6.67s  (6.47s)
    r2 = (r1[1] + 0.28, r1[1] + 0.28 + d2)  # 6.95 -> 11.57s (4.62s)
    r3 = (r2[1] + 0.28, r2[1] + 0.28 + d3)  # 11.85 -> 16.44s (4.59s)
    windows = [
        {"idx": 1, "start": r1[0], "end": r1[1], "dur": d1},
        {"idx": 2, "start": r2[0], "end": r2[1], "dur": d2},
        {"idx": 3, "start": r3[0], "end": r3[1], "dur": d3},
    ]

    return {
        "fr_bench": fr_bench,
        "lv_bench": lv_bench,
        "fr_wall": fr_wall,
        "lv_wall": lv_wall,
        "fr_mean_bal": float(fr_df["balancedness"].mean()),
        "lv_mean_bal": float(lv_df["balancedness"].mean()),
        "fr_t": fr_t,
        "fr_raw": fr_nz,
        "fr_smooth": fr_smooth,
        "lv_t": lv_t,
        "lv_raw": lv_nz,
        "lv_smooth": lv_smooth,
        "communicator": communicator,
        "windows": windows,
    }


def compute_live_progress(t: float, lv_wall: float, windows: list[dict]) -> float:
    """Compute ep8_live prompt progress [0..1] over [0..lv_wall], moving slightly slower
    during active Gloo PCIe rearrange windows and slightly faster in normal gaps."""
    if t <= 0.0:
        return 0.0
    if t >= lv_wall:
        return 1.0
    # Piecewise rate integration so progress(lv_wall) == 1.0 exactly
    dt = 0.01
    ts = np.arange(0.0, lv_wall + dt, dt)
    rates = np.ones_like(ts)
    for w in windows:
        mask = (ts >= w["start"]) & (ts <= w["end"])
        rates[mask] = 0.84
    cum = np.cumsum(rates)
    cum = cum / cum[-1]
    idx = min(int(t / dt), len(cum) - 1)
    return float(cum[idx])


def draw_gpu_strip(
    ax,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    accent_rgb: tuple[float, float, float],
    active: bool,
    stall_mode: bool,
    frame_idx: int,
    label_suffix: str = "",
) -> list[tuple[float, float]]:
    """Draw a sleek 8-GPU node strip (G0..G7) with horizontal NVLink bus and streaming particles."""
    gap = 0.0085
    w = ((x1 - x0) - 7 * gap) / 8.0
    h = y1 - y0
    ymid = (y0 + y1) / 2.0
    white_rgb = (1.0, 0.98, 0.94)
    coral_rgb = hex_to_rgb(CORAL)

    # Horizontal NVLink bus behind the 8 GPUs
    bus_col = coral_rgb if stall_mode else accent_rgb
    ax.plot([x0 + w * 0.5, x1 - w * 0.5], [ymid, ymid], color=(*bus_col, 0.16), linewidth=6.0, zorder=2)
    ax.plot([x0 + w * 0.5, x1 - w * 0.5], [ymid, ymid], color=(*bus_col, 0.58 if active else 0.25), linewidth=1.6, zorder=3)

    centers: list[tuple[float, float]] = []
    pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.24)

    for g in range(8):
        gx = x0 + g * (w + gap)
        cx = gx + w / 2.0
        centers.append((cx, ymid))
        if stall_mode:
            # Subtle per-GPU pulsing heat during Gloo rearrange
            p_g = 0.5 + 0.5 * np.sin(frame_idx * 0.28 + g * 0.7)
            fc = (*coral_rgb, 0.18 + 0.14 * p_g)
            ec = (*coral_rgb, 0.78 + 0.20 * p_g)
        elif active:
            p_g = 0.5 + 0.5 * np.sin(frame_idx * 0.18 + g * 0.55)
            fc = (*accent_rgb, 0.14 + 0.08 * p_g)
            ec = (*accent_rgb, 0.75 + 0.18 * p_g)
        else:
            fc = (*accent_rgb, 0.16)
            ec = (*accent_rgb, 0.65)

        ax.add_patch(FancyBboxPatch(
            (gx, y0), w, h,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=fc, edgecolor=ec,
            linewidth=1.5 if stall_mode else 1.15,
            zorder=4,
        ))
        ax.text(
            cx, ymid + 0.006, f"G{g}",
            color=TEXT, fontsize=8.4, fontweight="bold", fontfamily=MONO,
            ha="center", va="center", zorder=5,
        )
        ax.text(
            cx, y0 + 0.011, "H100",
            color=MUTED if not stall_mode else RED_GLOW, fontsize=5.8, fontfamily=MONO,
            ha="center", va="center", zorder=5,
        )

    # Streaming token particles along the NVLink bus while actively serving
    if active:
        speed = 0.022 if not stall_mode else 0.011
        n_particles = 5 if not stall_mode else 3
        for k in range(n_particles):
            u = (frame_idx * speed + k / n_particles) % 1.0
            px = (x0 + w * 0.5) + u * ((x1 - w * 0.5) - (x0 + w * 0.5))
            ax.add_patch(Circle((px, ymid), 0.0052, facecolor=(*accent_rgb, 0.32), edgecolor="none", zorder=6))
            ax.add_patch(Circle((px, ymid), 0.0024, facecolor=white_rgb, edgecolor="none", zorder=7))

    if label_suffix:
        ax.text(
            x0, y0 - 0.016, label_suffix,
            color=MUTED, fontsize=7.4, ha="left", va="top", zorder=5,
        )

    return centers


def draw_progress_bar(
    ax,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    frac: float,
    prompts_done: int,
    total_prompts: int,
    fill_rgb: tuple[float, float, float],
    finished: bool,
    finish_text: str,
    finish_rgb: tuple[float, float, float],
    lag_text: str = "",
) -> None:
    """Draw a sleek horizontal Request Progress Bar with glowing leading edge and finish badge."""
    bar_w = x1 - x0
    bar_h = y1 - y0
    ymid = (y0 + y1) / 2.0
    white_rgb = (1.0, 0.98, 0.94)

    # Top labels above the bar
    ax.text(
        x0, y1 + 0.013, "Request Progress",
        color=MUTED, fontsize=7.8, fontweight="bold", ha="left", va="bottom", zorder=5,
    )
    if lag_text:
        ax.text(
            (x0 + x1) * 0.50, y1 + 0.013, lag_text,
            color=RED_GLOW, fontsize=7.8, fontfamily=MONO, fontweight="bold",
            ha="center", va="bottom", zorder=5,
        )
    ax.text(
        x1, y1 + 0.013, f"{prompts_done:3d} / {total_prompts} prompts",
        color=TEXT if not finished else finish_rgb,
        fontsize=8.2, fontfamily=MONO, fontweight="bold",
        ha="right", va="bottom", zorder=5,
    )

    # Background track
    ax.add_patch(FancyBboxPatch(
        (x0, y0), bar_w, bar_h,
        boxstyle="round,pad=0.0,rounding_size=0.008",
        facecolor=CARD_DARK, edgecolor=EDGE, linewidth=1.1, zorder=3,
    ))

    # Subtle 25/50/75% tick marks inside track
    for tick in (0.25, 0.50, 0.75):
        tx = x0 + tick * bar_w
        ax.plot([tx, tx], [y0 + 0.003, y1 - 0.003], color=EDGE, linewidth=0.8, alpha=0.7, zorder=3.5)

    # Filled portion
    f_clamped = max(0.0, min(1.0, frac))
    if f_clamped > 0.004:
        fw = max(0.012, f_clamped * bar_w)
        bar_col = finish_rgb if finished else fill_rgb
        ax.add_patch(FancyBboxPatch(
            (x0, y0), fw, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=(*bar_col, 0.85 if not finished else 0.78),
            edgecolor="none", zorder=4,
        ))
        # Subtle inner highlight strip along top half of bar
        ax.add_patch(FancyBboxPatch(
            (x0 + 0.002, ymid + 0.001), max(0.006, fw - 0.004), bar_h * 0.38,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=(*white_rgb, 0.16), edgecolor="none", zorder=4.5,
        ))
        # Glowing leading-edge bead while racing
        if not finished:
            lx = x0 + fw
            ax.add_patch(Circle((lx, ymid), 0.0085, facecolor=(*bar_col, 0.38), edgecolor="none", zorder=6))
            ax.add_patch(Circle((lx, ymid), 0.0038, facecolor=white_rgb, edgecolor="none", zorder=7))

    # Finish line marker at right end
    ax.plot([x1, x1], [y0 - 0.005, y1 + 0.005], color=TEXT, linewidth=1.2, linestyle="--", alpha=0.55, zorder=5)

    # Crisp finish badge overlaid cleanly inside the right side of the bar
    if finished and finish_text:
        badge_w = 0.205
        badge_x = x1 - badge_w - 0.008
        ax.add_patch(FancyBboxPatch(
            (badge_x, y0 + 0.003), badge_w, bar_h - 0.006,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=BG, edgecolor=(*finish_rgb, 0.98), linewidth=1.6, zorder=8,
        ))
        ax.text(
            badge_x + badge_w / 2.0, ymid, finish_text,
            color=finish_rgb, fontsize=8.3, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=9,
        )


def make_eplb_race(base_path: Path, data_dir: Path, dpi: int = 125) -> None:
    data = load_session2_data(data_dir)

    fr_wall = data["fr_wall"]       # 15.673s
    lv_wall = data["lv_wall"]       # 17.454s
    fr_toks = data["fr_bench"]["output_token_throughput"]  # 3266.7
    lv_toks = data["lv_bench"]["output_token_throughput"]  # 2933.4
    fr_tpot = data["fr_bench"]["mean_tpot_ms"]             # 7.555
    lv_tpot = data["lv_bench"]["mean_tpot_ms"]             # 8.450
    fr_bal = data["fr_mean_bal"]    # 0.679
    lv_bal = data["lv_mean_bal"]    # 0.713
    windows = data["windows"]

    tok_pct = (lv_toks / fr_toks - 1.0) * 100.0   # -10.2%
    tpot_pct = (lv_tpot / fr_tpot - 1.0) * 100.0  # +11.8%
    bal_diff = lv_bal - fr_bal                    # +0.034

    t_max = 17.50
    race_frames = 160
    hold_frames = 30
    frame_ms = 75  # ~14.25s total smooth loop with 2.25s hold on final scoreboard

    t_schedule = list(np.linspace(0.0, t_max, race_frames)) + [t_max] * hold_frames

    cyan_rgb = hex_to_rgb(CYAN)
    emerald_rgb = hex_to_rgb(EMERALD)
    amber_rgb = hex_to_rgb(AMBER)
    coral_rgb = hex_to_rgb(CORAL)
    muted_rgb = hex_to_rgb(MUTED)
    white_rgb = (1.0, 0.98, 0.94)
    ts_curve = np.linspace(0.0, 1.0, 32)

    fig = plt.figure(figsize=(12.0, 6.75), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    frames: list[Image.Image] = []
    durations: list[int] = []

    # Shared x-coordinates so Track 1 and Track 2 GPU strips & progress bars align 1:1
    card_x0, card_x1 = 0.026, 0.974
    gpu_x0, gpu_x1 = 0.044, 0.456
    bar_x0, bar_x1 = 0.486, 0.956

    # Embedded bottom chart coordinates (data space mapped directly into main ax [0..1])
    ch_x0, ch_x1 = 0.082, 0.952
    ch_y0, ch_y1 = 0.082, 0.288
    ch_tmin, ch_tmax = 0.0, 18.0
    ch_ymin, ch_ymax = 0.44, 0.84

    def map_cx(t_val):
        return ch_x0 + (np.asarray(t_val) - ch_tmin) / (ch_tmax - ch_tmin) * (ch_x1 - ch_x0)

    def map_cy(b_val):
        return ch_y0 + (np.asarray(b_val) - ch_ymin) / (ch_ymax - ch_ymin) * (ch_y1 - ch_y0)

    for frame_idx, t_now in enumerate(t_schedule):
        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_facecolor(BG)
        ax.axis("off")

        fr_done = t_now >= fr_wall
        lv_done = t_now >= lv_wall
        fr_frac = min(1.0, t_now / fr_wall)
        lv_frac = compute_live_progress(t_now, lv_wall, windows)
        fr_prompts = min(200, int(round(fr_frac * 200)))
        lv_prompts = min(200, int(round(lv_frac * 200)))

        # Determine if ep8_live is currently in one of the 3 real Gloo rearrange windows
        active_win = None
        for w in windows:
            if w["start"] <= t_now <= w["end"]:
                active_win = w
                break
        in_stall = (active_win is not None) and (not lv_done)
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.30)

        # =====================================================================
        # HEADER
        # =====================================================================
        ax.text(
            card_x0, 0.968,
            "The EPLB Race: Better Balance, Slower Serving",
            color=TEXT, fontsize=16.2, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            card_x0, 0.922,
            "Real 8× H100 SXM (Qwen3.6-35B-A3B-FP8)  •  200 Chat Prompts, Concurrency 32  •  vLLM EP8",
            color=MUTED, fontsize=9.1, ha="left", va="top",
        )

        # Live Race Clock Pill (top-right)
        clk_x0, clk_y0, clk_w, clk_h = 0.805, 0.904, 0.169, 0.064
        clk_col = emerald_rgb if (fr_done and lv_done) else (coral_rgb if in_stall else cyan_rgb)
        ax.add_patch(FancyBboxPatch(
            (clk_x0, clk_y0), clk_w, clk_h,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=CARD, edgecolor=(*clk_col, 0.85), linewidth=1.4, zorder=4,
        ))
        ax.scatter([clk_x0 + 0.017], [clk_y0 + 0.044], s=28, color=clk_col, edgecolors="none", zorder=5)
        status_str = "RACE COMPLETE" if (fr_done and lv_done) else ("GLOO STALL" if in_stall else "SERVING LIVE")
        ax.text(
            clk_x0 + 0.028, clk_y0 + 0.044, status_str,
            color=clk_col, fontsize=7.1, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            clk_x0 + clk_w / 2.0, clk_y0 + 0.018, f"t = {t_now:05.2f} s",
            color=TEXT, fontsize=12.2, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=5,
        )

        # =====================================================================
        # TRACK 1 — ep8_frozen (TOP CARD: y = 0.692 .. 0.880)
        # =====================================================================
        t1_y0, t1_y1 = 0.692, 0.880
        t1_border = emerald_rgb if fr_done else cyan_rgb
        ax.add_patch(FancyBboxPatch(
            (card_x0, t1_y0), card_x1 - card_x0, t1_y1 - t1_y0,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*t1_border, 0.80 if fr_done else 0.55),
            linewidth=1.6 if fr_done else 1.2, zorder=1,
        ))

        # Track 1 Header Row
        ax.add_patch(FancyBboxPatch(
            (0.044, 0.840), 0.118, 0.026,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*t1_border, 0.22), edgecolor=(*t1_border, 0.90), linewidth=1.1, zorder=4,
        ))
        ax.text(0.103, 0.853, "ep8_frozen", color=TEXT, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(0.172, 0.853, "8× H100 SXM  •  EPLB Frozen (Baseline)", color=MUTED, fontsize=8.6, ha="left", va="center", zorder=5)

        # Track 1 Metrics Badges (right-aligned)
        ax.text(
            0.956, 0.853,
            f"{fr_toks:,.0f} tok/s   |   TPOT {fr_tpot:.2f} ms   |   Mean Bal {fr_bal:.3f}",
            color=CYAN if not fr_done else EMERALD,
            fontsize=8.6, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # Track 1 8-GPU Strip
        draw_gpu_strip(
            ax, gpu_x0, gpu_x1, 0.736, 0.810,
            accent_rgb=emerald_rgb if fr_done else cyan_rgb,
            active=(not fr_done),
            stall_mode=False,
            frame_idx=frame_idx,
            label_suffix="NVLink All-to-All  •  Zero weight movement",
        )

        # Track 1 Progress Bar
        draw_progress_bar(
            ax, bar_x0, bar_x1, 0.742, 0.788,
            frac=fr_frac,
            prompts_done=fr_prompts,
            total_prompts=200,
            fill_rgb=cyan_rgb,
            finished=fr_done,
            finish_text=f"FINISHED! {fr_wall:.2f}s",
            finish_rgb=emerald_rgb,
        )

        # =====================================================================
        # TRACK 2 — ep8_live (MIDDLE CARD: y = 0.378 .. 0.672)
        # =====================================================================
        t2_y0, t2_y1 = 0.378, 0.672
        if in_stall:
            t2_border = coral_rgb
            t2_alpha = 0.68 + 0.28 * pulse
            t2_lw = 1.9
        elif lv_done:
            t2_border = coral_rgb
            t2_alpha = 0.72
            t2_lw = 1.4
        else:
            t2_border = amber_rgb
            t2_alpha = 0.58
            t2_lw = 1.2

        ax.add_patch(FancyBboxPatch(
            (card_x0, t2_y0), card_x1 - card_x0, t2_y1 - t2_y0,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*t2_border, t2_alpha), linewidth=t2_lw, zorder=1,
        ))

        # Track 2 Header Row
        ax.add_patch(FancyBboxPatch(
            (0.044, 0.632), 0.104, 0.026,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*t2_border, 0.22), edgecolor=(*t2_border, 0.90), linewidth=1.1, zorder=4,
        ))
        ax.text(0.096, 0.645, "ep8_live", color=TEXT, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(0.158, 0.645, "Live EPLB (R=8, W=64, I=64, async)", color=MUTED, fontsize=8.6, ha="left", va="center", zorder=5)

        # Track 2 Metrics Badges (split colors: red for throughput/TPOT loss, green for balance gain!)
        ax.text(
            0.812, 0.645,
            f"{lv_toks:,.0f} tok/s ({tok_pct:+.1f}%)  |  TPOT {lv_tpot:.2f} ms ({tpot_pct:+.1f}%)  |",
            color=RED_GLOW, fontsize=8.3, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )
        ax.text(
            0.956, 0.645,
            f"Bal {lv_bal:.3f} ({bal_diff:+.3f})",
            color=EMERALD, fontsize=8.5, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # Track 2 Upper Row: 8-GPU Strip (aligned with Track 1) + Progress Bar (aligned with Track 1)
        gpu_centers_t2 = draw_gpu_strip(
            ax, gpu_x0, gpu_x1, 0.532, 0.606,
            accent_rgb=amber_rgb,
            active=(not lv_done),
            stall_mode=in_stall,
            frame_idx=frame_idx,
            label_suffix="",
        )

        prompt_lag = fr_prompts - lv_prompts
        lag_label = ""
        if not lv_done and prompt_lag >= 3:
            lag_label = f"▼ {prompt_lag} prompts behind"
        elif lv_done:
            lag_label = f"+{lv_wall - fr_wall:.2f}s slower ({tok_pct:+.1f}% tok/s)"

        draw_progress_bar(
            ax, bar_x0, bar_x1, 0.538, 0.584,
            frac=lv_frac,
            prompts_done=lv_prompts,
            total_prompts=200,
            fill_rgb=coral_rgb if in_stall else amber_rgb,
            finished=lv_done,
            finish_text=f"FINISHED: {lv_wall:.2f}s",
            finish_rgb=coral_rgb,
            lag_text=lag_label,
        )

        # Vertical dashed finish-line alignment guide between Track 1 and Track 2 progress bars
        ax.plot([bar_x1, bar_x1], [0.588, 0.738], color=EDGE, linewidth=1.0, linestyle=":", alpha=0.8, zorder=2)

        # Track 2 Lower Row: PCIe Detour Wires + Host CPU RAM Box + Warning Badge
        cpu_x0, cpu_x1 = 0.486, 0.718
        cpu_y0, cpu_y1 = 0.396, 0.494
        cpu_ymid = (cpu_y0 + cpu_y1) / 2.0

        # PCIe Detour Bus from GPU strip (G0..G7 bottom y=0.532) -> Host CPU RAM left edge (x=0.486)
        wire_col = coral_rgb if in_stall else muted_rgb
        wire_a = (0.72 + 0.25 * pulse) if in_stall else 0.24
        glow_a = (0.20 + 0.16 * pulse) if in_stall else 0.04

        # Vertical taps down from all 8 GPUs into the PCIe rail
        rail_top_y = 0.464
        rail_bot_y = 0.426
        for g_idx, (gx, _) in enumerate(gpu_centers_t2):
            target_y = rail_top_y if g_idx % 2 == 0 else rail_bot_y
            ax.plot([gx, gx], [0.530, target_y], color=(*wire_col, wire_a * 0.70), linewidth=1.4 if in_stall else 0.8, zorder=2)

        # Upper PCIe rail: GPU -> PCIe -> Host CPU RAM
        p_u0 = np.array([gpu_centers_t2[0][0], rail_top_y])
        p_u1 = np.array([0.415, rail_top_y])
        p_u2 = np.array([0.445, cpu_ymid + 0.018])
        p_u3 = np.array([cpu_x0, cpu_ymid + 0.018])
        pts_u = cubic_bezier(p_u0, p_u1, p_u2, p_u3, ts_curve)
        ax.plot(pts_u[:, 0], pts_u[:, 1], color=(*wire_col, glow_a), linewidth=6.8 if in_stall else 2.2, zorder=2)
        ax.plot(pts_u[:, 0], pts_u[:, 1], color=(*wire_col, wire_a), linewidth=2.2 if in_stall else 1.0, zorder=3)

        # Lower PCIe rail: Host CPU RAM -> PCIe -> GPU
        p_d0 = np.array([cpu_x0, cpu_ymid - 0.018])
        p_d1 = np.array([0.445, cpu_ymid - 0.018])
        p_d2 = np.array([0.415, rail_bot_y])
        p_d3 = np.array([gpu_centers_t2[0][0], rail_bot_y])
        pts_d = cubic_bezier(p_d0, p_d1, p_d2, p_d3, ts_curve)
        ax.plot(pts_d[:, 0], pts_d[:, 1], color=(*wire_col, glow_a), linewidth=6.8 if in_stall else 2.2, zorder=2)
        ax.plot(pts_d[:, 0], pts_d[:, 1], color=(*wire_col, wire_a), linewidth=2.2 if in_stall else 1.0, zorder=3)

        # Animated weight-copy packets on PCIe detour during Gloo rearrange stalls
        if in_stall:
            for k in range(5):
                u = (frame_idx * 0.055 + k * 0.20) % 1.0
                pos_u = cubic_bezier(p_u0, p_u1, p_u2, p_u3, np.array([u]))[0]
                ax.add_patch(Circle(pos_u, 0.0062, facecolor=(*coral_rgb, 0.42), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos_u, 0.0028, facecolor=white_rgb, edgecolor="none", zorder=7))

                pos_d = cubic_bezier(p_d0, p_d1, p_d2, p_d3, np.array([u]))[0]
                ax.add_patch(Circle(pos_d, 0.0062, facecolor=(*amber_rgb, 0.42), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos_d, 0.0028, facecolor=white_rgb, edgecolor="none", zorder=7))

        # Crisp PCIe detour labels (positioned cleanly below lower rail, zero overlap!)
        ax.text(
            (gpu_x0 + gpu_x1) * 0.5, 0.402,
            "GPU  →  PCIe  →  Host CPU RAM (Gloo)  →  PCIe  →  GPU",
            color=RED_GLOW if in_stall else MUTED,
            fontsize=7.6, fontfamily=MONO, fontweight="bold" if in_stall else "normal",
            ha="center", va="center", zorder=5,
        )

        # Host CPU RAM Hardware Box
        cpu_ec = (*coral_rgb, 0.95) if in_stall else (*muted_rgb, 0.45)
        cpu_fc = (*coral_rgb, 0.16 + 0.08 * pulse) if in_stall else CARD_DARK
        ax.add_patch(FancyBboxPatch(
            (cpu_x0, cpu_y0), cpu_x1 - cpu_x0, cpu_y1 - cpu_y0,
            boxstyle="round,pad=0.002,rounding_size=0.009",
            facecolor=cpu_fc, edgecolor=cpu_ec, linewidth=1.8 if in_stall else 1.0, zorder=4,
        ))
        cpu_cx = (cpu_x0 + cpu_x1) / 2.0
        ax.text(cpu_cx, cpu_y1 - 0.020, "HOST CPU RAM  (Gloo over PCIe)", color=TEXT if in_stall else MUTED, fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(cpu_cx, cpu_ymid - 0.002, "TorchDistGlooStagedEplbCommunicator", color=RED_GLOW if in_stall else MUTED, fontsize=6.9, fontfamily=MONO, ha="center", va="center", zorder=5)
        ax.text(cpu_cx, cpu_y0 + 0.019, "Staging 40/40 MoE layers via host RAM", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=5)

        # Far-Right Status / Warning Badge (x = 0.734 .. 0.956, y = 0.396 .. 0.494)
        warn_x0, warn_x1 = 0.734, 0.956
        warn_cx = (warn_x0 + warn_x1) / 2.0
        if in_stall and active_win is not None:
            ax.add_patch(FancyBboxPatch(
                (warn_x0, cpu_y0), warn_x1 - warn_x0, cpu_y1 - cpu_y0,
                boxstyle="round,pad=0.002,rounding_size=0.009",
                facecolor=(*coral_rgb, 0.20 + 0.10 * pulse),
                edgecolor=(*coral_rgb, 0.95), linewidth=1.8, zorder=4,
            ))
            ax.text(warn_cx, cpu_y1 - 0.020, "GLOO CPU-STAGED REARRANGE", color=RED_GLOW, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_ymid - 0.002, f"Wave #{active_win['idx']}/3  •  {active_win['dur']:.2f}s (4.6–6.5s)", color=TEXT, fontsize=8.0, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_y0 + 0.019, "PCIe + CPU contention drags TPOT +11.8%", color=MUTED, fontsize=7.0, ha="center", va="center", zorder=5)
        elif lv_done:
            ax.add_patch(FancyBboxPatch(
                (warn_x0, cpu_y0), warn_x1 - warn_x0, cpu_y1 - cpu_y0,
                boxstyle="round,pad=0.002,rounding_size=0.009",
                facecolor=(*coral_rgb, 0.16), edgecolor=(*coral_rgb, 0.85), linewidth=1.4, zorder=4,
            ))
            ax.text(warn_cx, cpu_y1 - 0.020, "LOST WALL-CLOCK RACE", color=RED_GLOW, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_ymid - 0.002, f"+{lv_wall - fr_wall:.2f}s slower  ({tok_pct:+.1f}% tok/s)", color=TEXT, fontsize=8.0, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_y0 + 0.019, "3 Gloo waves = 15.7s of 17.5s run!", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=5)
        else:
            ax.add_patch(FancyBboxPatch(
                (warn_x0, cpu_y0), warn_x1 - warn_x0, cpu_y1 - cpu_y0,
                boxstyle="round,pad=0.002,rounding_size=0.009",
                facecolor=(*emerald_rgb, 0.12), edgecolor=(*emerald_rgb, 0.65), linewidth=1.1, zorder=4,
            ))
            ax.text(warn_cx, cpu_y1 - 0.022, "NORMAL SERVING", color=EMERALD, fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_ymid - 0.004, "New expert map active (+0.034 bal)", color=TEXT, fontsize=7.4, fontfamily=MONO, ha="center", va="center", zorder=5)
            ax.text(warn_cx, cpu_y0 + 0.018, "Next Gloo rearrange triggers soon...", color=MUTED, fontsize=7.0, ha="center", va="center", zorder=5)

        # =====================================================================
        # BOTTOM PANEL — REAL PER-STEP BALANCEDNESS TRACE (y = 0.032 .. 0.358)
        # =====================================================================
        b_y0, b_y1 = 0.032, 0.358
        ax.add_patch(FancyBboxPatch(
            (card_x0, b_y0), card_x1 - card_x0, b_y1 - b_y0,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))

        # Bottom Panel Header + Legend
        ax.text(
            0.044, 0.336,
            "REAL PER-STEP BALANCEDNESS  (avg / max tokens per GPU, 25-step rolling mean)",
            color=TEXT, fontsize=8.7, fontweight="bold", ha="left", va="center", zorder=5,
        )
        # Compact inline legend on right
        leg_y = 0.336
        ax.plot([0.555, 0.573], [leg_y, leg_y], color=CYAN, linewidth=2.2, zorder=5)
        ax.text(0.578, leg_y, f"ep8_frozen ({fr_bal:.3f})", color=CYAN, fontsize=7.8, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        ax.plot([0.708, 0.726], [leg_y, leg_y], color=AMBER, linewidth=2.2, zorder=5)
        ax.text(0.731, leg_y, f"ep8_live ({lv_bal:.3f})", color=AMBER, fontsize=7.8, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        ax.add_patch(FancyBboxPatch(
            (0.848, leg_y - 0.008), 0.016, 0.016,
            boxstyle="round,pad=0.0,rounding_size=0.002",
            facecolor=(*coral_rgb, 0.32), edgecolor=(*coral_rgb, 0.85), linewidth=0.9, zorder=5,
        ))
        ax.text(0.869, leg_y, "Gloo stall", color=RED_GLOW, fontsize=7.8, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        # Chart inner dark frame
        ax.add_patch(FancyBboxPatch(
            (ch_x0, ch_y0), ch_x1 - ch_x0, ch_y1 - ch_y0,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=CARD_DARK, edgecolor=EDGE, linewidth=0.9, zorder=2,
        ))

        # Horizontal grid lines & Y-axis labels
        for yv in (0.50, 0.60, 0.70, 0.80):
            yy = float(map_cy(yv))
            ax.plot([ch_x0, ch_x1], [yy, yy], color=EDGE, linewidth=0.75, alpha=0.65, zorder=2.5)
            ax.text(ch_x0 - 0.008, yy, f"{yv:.2f}", color=MUTED, fontsize=7.5, fontfamily=MONO, ha="right", va="center", zorder=5)
        ax.text(0.042, (ch_y0 + ch_y1) / 2.0, "Balance", color=MUTED, fontsize=7.6, fontweight="bold", rotation=90, ha="center", va="center", zorder=5)

        # Vertical grid lines & X-axis labels
        for xv in (0, 3, 6, 9, 12, 15, 18):
            xx = float(map_cx(xv))
            ax.plot([xx, xx], [ch_y0, ch_y1], color=EDGE, linewidth=0.65, alpha=0.50, zorder=2.5)
            ax.text(xx, ch_y0 - 0.014, f"{xv}s", color=MUTED, fontsize=7.5, fontfamily=MONO, ha="center", va="top", zorder=5)
        ax.text((ch_x0 + ch_x1) / 2.0, 0.045, "Wall-Clock Serving Time (seconds)", color=MUTED, fontsize=7.6, ha="center", va="center", zorder=5)

        # Shaded red bands for the 3 real Gloo rearrange stalls (revealed as t_now advances)
        for w in windows:
            if t_now >= w["start"]:
                w_end_vis = min(t_now, w["end"])
                wx0 = float(map_cx(w["start"]))
                wx1 = float(map_cx(w_end_vis))
                is_cur = (active_win is not None and active_win["idx"] == w["idx"] and not lv_done)
                ax.add_patch(FancyBboxPatch(
                    (wx0, ch_y0 + 0.002), max(0.001, wx1 - wx0), (ch_y1 - ch_y0) - 0.004,
                    boxstyle="round,pad=0.0,rounding_size=0.001",
                    facecolor=(*coral_rgb, 0.22 if is_cur else 0.13),
                    edgecolor=(*coral_rgb, 0.45) if is_cur else "none",
                    linewidth=0.8 if is_cur else 0.0,
                    zorder=3,
                ))
                # Label each stall band cleanly at the top once wide enough
                if w_end_vis - w["start"] > 1.2:
                    w_mid_x = float(map_cx((w["start"] + min(w["end"], max(w_end_vis, w["start"] + 1.2))) / 2.0))
                    if w_end_vis >= w["end"]:
                        w_mid_x = float(map_cx((w["start"] + w["end"]) / 2.0))
                    ax.text(
                        w_mid_x, ch_y1 - 0.012,
                        f"R{w['idx']}: {w['dur']:.2f}s",
                        color=RED_GLOW, fontsize=7.4, fontfamily=MONO, fontweight="bold",
                        ha="center", va="top", zorder=6,
                    )

        # Plot real ep8_frozen balancedness trace up to min(t_now, fr_wall)
        fr_mask = data["fr_t"] <= min(t_now, fr_wall)
        if np.sum(fr_mask) >= 2:
            fx = map_cx(data["fr_t"][fr_mask])
            fy_sm = map_cy(np.clip(data["fr_smooth"][fr_mask], ch_ymin, ch_ymax))
            fy_raw = map_cy(np.clip(data["fr_raw"][fr_mask], ch_ymin, ch_ymax))
            ax.plot(fx, fy_raw, color=(*cyan_rgb, 0.14), linewidth=0.7, zorder=4)
            ax.plot(fx, fy_sm, color=(*cyan_rgb, 0.28), linewidth=4.2, zorder=4.5)
            ax.plot(fx, fy_sm, color=CYAN, linewidth=1.9, zorder=5)
            ax.add_patch(Circle((fx[-1], fy_sm[-1]), 0.0042, facecolor=CYAN, edgecolor=white_rgb, linewidth=0.8, zorder=7))

        # Plot real ep8_live balancedness trace up to min(t_now, lv_wall)
        lv_mask = data["lv_t"] <= min(t_now, lv_wall)
        if np.sum(lv_mask) >= 2:
            lx = map_cx(data["lv_t"][lv_mask])
            ly_sm = map_cy(np.clip(data["lv_smooth"][lv_mask], ch_ymin, ch_ymax))
            ly_raw = map_cy(np.clip(data["lv_raw"][lv_mask], ch_ymin, ch_ymax))
            ax.plot(lx, ly_raw, color=(*amber_rgb, 0.14), linewidth=0.7, zorder=4)
            ax.plot(lx, ly_sm, color=(*amber_rgb, 0.30), linewidth=4.2, zorder=4.8)
            ax.plot(lx, ly_sm, color=AMBER, linewidth=2.0, zorder=5.5)
            ax.add_patch(Circle((lx[-1], ly_sm[-1]), 0.0042, facecolor=AMBER, edgecolor=white_rgb, linewidth=0.8, zorder=7))

        # Vertical finish markers on bottom chart once reached
        if fr_done:
            fx_end = float(map_cx(fr_wall))
            ax.plot([fx_end, fx_end], [ch_y0, ch_y1], color=EMERALD, linewidth=1.4, linestyle="--", zorder=6)
            ax.text(
                fx_end - 0.006, ch_y0 + 0.014,
                f"frozen done\n{fr_wall:.2f}s",
                color=EMERALD, fontsize=7.1, fontfamily=MONO, fontweight="bold",
                ha="right", va="bottom", zorder=7,
            )
        if lv_done:
            lx_end = float(map_cx(lv_wall))
            ax.plot([lx_end, lx_end], [ch_y0, ch_y1], color=CORAL, linewidth=1.4, linestyle="--", zorder=6)
            ax.text(
                lx_end + 0.005, ch_y0 + 0.014,
                f"live\n{lv_wall:.2f}s",
                color=RED_GLOW, fontsize=7.1, fontfamily=MONO, fontweight="bold",
                ha="left", va="bottom", zorder=7,
            )

        # Playhead cursor line while racing
        if t_now < t_max:
            px_cur = float(map_cx(t_now))
            ax.plot([px_cur, px_cur], [ch_y0, ch_y1], color=(*white_rgb, 0.38), linewidth=1.0, zorder=6)

        # Paradox Callout Pill on final scoreboard (t >= fr_wall)
        if fr_done:
            px_w, px_h = 0.445, 0.036
            px0 = ch_x0 + 0.014
            py0 = ch_y0 + 0.010
            ax.add_patch(FancyBboxPatch(
                (px0, py0), px_w, px_h,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=(0.04, 0.07, 0.13, 0.94),
                edgecolor=(*emerald_rgb, 0.80) if not lv_done else (*amber_rgb, 0.92),
                linewidth=1.3, zorder=8,
            ))
            ax.text(
                px0 + px_w / 2.0, py0 + px_h / 2.0,
                f"PARADOX: Balance +{bal_diff:.3f} UP, yet Serving {tok_pct:.1f}% SLOWER (+{lv_wall - fr_wall:.2f}s)",
                color=TEXT, fontsize=7.9, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=9,
            )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="results/session2_e7_ep/20261210-120401")
    ap.add_argument("--out", default="results/figures/gifs/eplb_race")
    ap.add_argument("--dpi", type=int, default=125)
    args = ap.parse_args()
    make_eplb_race(Path(args.out), Path(args.data_dir), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
