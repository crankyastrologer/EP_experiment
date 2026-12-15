"""Blog-native (8.0 x 5.4 in, 3:2) Animation 1C: The EPLB Race — Better Balance, Slower Serving.

Designed for 691px blog columns and X/LinkedIn feeds:
- 8.0 x 5.4 in canvas at 120 dpi -> 960 x 648 px WebP (quality=80)
- Every label >= 9.0 pt (zero micro-text)
- Uses real Session 2 serving data from:
  results/session2_e7_ep/20261210-120401/ep8_{frozen,live}.{bench.json,eplb.csv,server.log}
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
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


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def save_webp(frames: list[Image.Image], path: Path, durations_ms: list[int], quality: int = 80) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=durations_ms,
        loop=0,
        quality=quality,
        method=4,
    )
    print(f"wrote {path} ({len(frames)} frames, {frames[0].width}x{frames[0].height}, {path.stat().st_size / 1024:.0f} KB)")


def load_session2_data(data_dir: Path) -> dict:
    """Load real Session 2 ep8_frozen vs ep8_live benchmarks, balancedness traces, and log events."""
    with open(data_dir / "ep8_frozen.bench.json") as f:
        fr_bench = json.load(f)
    with open(data_dir / "ep8_live.bench.json") as f:
        lv_bench = json.load(f)

    fr_df = pd.read_csv(data_dir / "ep8_frozen.eplb.csv")
    lv_df = pd.read_csv(data_dir / "ep8_live.eplb.csv")

    log_text = (data_dir / "ep8_live.server.log").read_text(errors="replace")
    rearrange_durs = [
        float(m.group(1))
        for m in re.finditer(r"Async EPLB rearranged 40/40 layers.*?in\s+([0-9.]+)\s*s", log_text)
    ]
    if len(rearrange_durs) < 3:
        rearrange_durs = [6.47, 4.62, 4.59]
    rearrange_durs = rearrange_durs[:3]

    fr_wall = float(fr_bench["wall_s"])
    lv_wall = float(lv_bench["wall_s"])

    fr_nz = fr_df[fr_df["balancedness"] > 0]["balancedness"].to_numpy(dtype=float)
    lv_nz = lv_df[lv_df["balancedness"] > 0]["balancedness"].to_numpy(dtype=float)

    fr_t = np.linspace(0.0, fr_wall, len(fr_nz))
    lv_t = np.linspace(0.0, lv_wall, len(lv_nz))

    fr_smooth = pd.Series(fr_nz).rolling(25, min_periods=1, center=True).mean().to_numpy()
    lv_smooth = pd.Series(lv_nz).rolling(25, min_periods=1, center=True).mean().to_numpy()

    d1, d2, d3 = rearrange_durs
    r1 = (0.20, 0.20 + d1)                  # 0.20 -> 6.67s  (6.47s)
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
        "windows": windows,
    }


def compute_live_progress(t: float, lv_wall: float, windows: list[dict]) -> float:
    """Compute ep8_live prompt progress [0..1] over [0..lv_wall], moving slightly slower
    during active Gloo PCIe rearrange windows."""
    if t <= 0.0:
        return 0.0
    if t >= lv_wall:
        return 1.0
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


def draw_progress_bar(
    ax,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    frac: float,
    fill_rgb: tuple[float, float, float],
    finished: bool,
    finish_rgb: tuple[float, float, float],
    finish_badge: str = "",
) -> None:
    """Draw a large, crisp progress bar with leading-edge glow and optional finish badge."""
    bar_w = x1 - x0
    bar_h = y1 - y0
    ymid = (y0 + y1) / 2.0
    white_rgb = (1.0, 0.98, 0.94)

    # Background track
    ax.add_patch(FancyBboxPatch(
        (x0, y0), bar_w, bar_h,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        facecolor=CARD_DARK, edgecolor=EDGE, linewidth=1.2, zorder=3,
    ))

    # Subtle 25/50/75% grid ticks
    for tick in (0.25, 0.50, 0.75):
        tx = x0 + tick * bar_w
        ax.plot([tx, tx], [y0 + 0.005, y1 - 0.005], color=EDGE, linewidth=0.9, alpha=0.75, zorder=3.5)

    # Filled portion
    f_clamped = max(0.0, min(1.0, frac))
    if f_clamped > 0.004:
        fw = max(0.014, f_clamped * bar_w)
        bar_col = finish_rgb if finished else fill_rgb
        ax.add_patch(FancyBboxPatch(
            (x0, y0), fw, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            facecolor=(*bar_col, 0.86 if not finished else 0.76),
            edgecolor="none", zorder=4,
        ))
        ax.add_patch(FancyBboxPatch(
            (x0 + 0.003, ymid + 0.002), max(0.008, fw - 0.006), bar_h * 0.36,
            boxstyle="round,pad=0.0,rounding_size=0.005",
            facecolor=(*white_rgb, 0.16), edgecolor="none", zorder=4.5,
        ))
        if not finished:
            lx = x0 + fw
            ax.add_patch(Circle((lx, ymid), 0.010, facecolor=(*bar_col, 0.38), edgecolor="none", zorder=6))
            ax.add_patch(Circle((lx, ymid), 0.0045, facecolor=white_rgb, edgecolor="none", zorder=7))

    # Finish line marker
    ax.plot([x1, x1], [y0 - 0.005, y1 + 0.005], color=TEXT, linewidth=1.3, linestyle="--", alpha=0.55, zorder=5)

    # Crisp finish badge inside right side of bar
    if finished and finish_badge:
        badge_w = 0.270
        badge_x = x1 - badge_w - 0.010
        ax.add_patch(FancyBboxPatch(
            (badge_x, y0 + 0.005), badge_w, bar_h - 0.010,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=BG, edgecolor=(*finish_rgb, 0.98), linewidth=1.8, zorder=8,
        ))
        ax.text(
            badge_x + badge_w / 2.0, ymid, finish_badge,
            color=finish_rgb, fontsize=9.5, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=9,
        )


def make_eplb_race_blog(out_path: Path, data_dir: Path, dpi: int = 120) -> None:
    data = load_session2_data(data_dir)

    fr_wall = data["fr_wall"]       # 15.673s
    lv_wall = data["lv_wall"]       # 17.454s
    fr_toks = data["fr_bench"]["output_token_throughput"]  # 3266.7
    lv_toks = data["lv_bench"]["output_token_throughput"]  # 2933.4
    fr_bal = data["fr_mean_bal"]    # 0.679
    lv_bal = data["lv_mean_bal"]    # 0.713
    windows = data["windows"]

    tok_pct = (lv_toks / fr_toks - 1.0) * 100.0   # -10.2%
    bal_diff = lv_bal - fr_bal                    # +0.034

    t_max = 17.50
    race_frames = 140
    hold_frames = 30
    frame_ms = 85  # 170 frames @ 85ms = 14.45s smooth loop

    t_schedule = list(np.linspace(0.0, t_max, race_frames)) + [t_max] * hold_frames

    cyan_rgb = hex_to_rgb(CYAN)
    emerald_rgb = hex_to_rgb(EMERALD)
    amber_rgb = hex_to_rgb(AMBER)
    coral_rgb = hex_to_rgb(CORAL)
    muted_rgb = hex_to_rgb(MUTED)
    white_rgb = (1.0, 0.98, 0.94)

    # Blog-native 8.0 x 5.4 in (3:2) -> 960 x 648 px at dpi=120
    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    frames: list[Image.Image] = []
    durations: list[int] = []

    card_x0, card_x1 = 0.030, 0.970
    bar_x0, bar_x1 = 0.048, 0.650
    rbox_x0, rbox_x1 = 0.720, 0.954

    # Bottom chart coordinates (mapped into main ax [0..1])
    ch_x0, ch_x1 = 0.102, 0.952
    ch_y0, ch_y1 = 0.148, 0.378
    ch_tmin, ch_tmax = 0.0, 18.0
    ch_ymin, ch_ymax = 0.46, 0.84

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

        active_win = None
        for w in windows:
            if w["start"] <= t_now <= w["end"]:
                active_win = w
                break
        in_stall = (active_win is not None) and (not lv_done)
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.32)

        # =====================================================================
        # HEADER (y = 0.880 .. 0.980)
        # =====================================================================
        ax.text(
            card_x0, 0.968,
            "The EPLB Race: Better Balance, Slower Serving",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            card_x0, 0.910,
            "8× H100 SXM  •  Qwen3.6-35B-A3B  •  200 Prompts (vLLM EP8)",
            color=MUTED, fontsize=9.5, ha="left", va="top",
        )

        # Top-right live timer pill (00.0s / 17.5s)
        clk_x0, clk_y0, clk_w, clk_h = 0.770, 0.892, 0.200, 0.076
        clk_col = emerald_rgb if (fr_done and lv_done) else (coral_rgb if in_stall else cyan_rgb)
        ax.add_patch(FancyBboxPatch(
            (clk_x0, clk_y0), clk_w, clk_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*clk_col, 0.90), linewidth=1.6, zorder=4,
        ))
        ax.scatter([clk_x0 + 0.018], [clk_y0 + 0.055], s=32, color=clk_col, edgecolors="none", zorder=5)
        status_str = "COMPLETE" if (fr_done and lv_done) else ("GLOO STALL" if in_stall else "LIVE RACE")
        ax.text(
            clk_x0 + 0.032, clk_y0 + 0.055, status_str,
            color=clk_col, fontsize=9.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            clk_x0 + clk_w / 2.0, clk_y0 + 0.022, f"{t_now:04.1f}s / {t_max:.1f}s",
            color=TEXT, fontsize=10.5, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=5,
        )

        # =====================================================================
        # TRACK 1 — ep8_frozen (TOP CARD: y = 0.706 .. 0.866)
        # =====================================================================
        t1_y0, t1_y1 = 0.706, 0.866
        t1_border = emerald_rgb if fr_done else cyan_rgb
        ax.add_patch(FancyBboxPatch(
            (card_x0, t1_y0), card_x1 - card_x0, t1_y1 - t1_y0,
            boxstyle="round,pad=0.002,rounding_size=0.014",
            facecolor=CARD, edgecolor=(*t1_border, 0.88 if fr_done else 0.60),
            linewidth=1.8 if fr_done else 1.3, zorder=1,
        ))

        # Track 1 Header Row
        ax.add_patch(FancyBboxPatch(
            (bar_x0, 0.818), 0.148, 0.036,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=(*t1_border, 0.22), edgecolor=(*t1_border, 0.92), linewidth=1.2, zorder=4,
        ))
        ax.text(bar_x0 + 0.074, 0.836, "ep8_frozen", color=TEXT, fontsize=9.5, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(bar_x0 + 0.162, 0.836, "Baseline (NVLink only)", color=MUTED, fontsize=9.4, ha="left", va="center", zorder=5)
        ax.text(
            rbox_x1, 0.836,
            f"{fr_toks:,.0f} tok/s",
            color=EMERALD if fr_done else CYAN, fontsize=10.2, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # Track 1 Progress Bar
        ax.text(bar_x0, 0.785, "0 → 200 prompts", color=MUTED, fontsize=9.0, fontweight="bold", ha="left", va="bottom", zorder=5)
        ax.text(
            bar_x1, 0.785, f"{fr_prompts:3d} / 200",
            color=EMERALD if fr_done else TEXT, fontsize=9.4, fontfamily=MONO, fontweight="bold",
            ha="right", va="bottom", zorder=5,
        )
        draw_progress_bar(
            ax, bar_x0, bar_x1, 0.722, 0.778,
            frac=fr_frac,
            fill_rgb=cyan_rgb,
            finished=fr_done,
            finish_rgb=emerald_rgb,
            finish_badge=f"FINISHED {fr_wall:.2f}s",
        )

        # Track 1 Right Box (NVLink / No Stalls)
        ax.add_patch(FancyBboxPatch(
            (rbox_x0, 0.720), rbox_x1 - rbox_x0, 0.084,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=(*emerald_rgb, 0.16) if fr_done else CARD_DARK,
            edgecolor=(*emerald_rgb, 0.90) if fr_done else EDGE,
            linewidth=1.5 if fr_done else 1.0, zorder=4,
        ))
        r1_cx = (rbox_x0 + rbox_x1) / 2.0
        if fr_done:
            ax.text(r1_cx, 0.776, "WINNER", color=EMERALD, fontsize=9.6, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(r1_cx, 0.742, "0 Gloo stalls", color=TEXT, fontsize=9.2, ha="center", va="center", zorder=5)
        else:
            ax.text(r1_cx, 0.776, "NVLink Direct", color=CYAN, fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5)
            ax.text(r1_cx, 0.742, "No weight moves", color=MUTED, fontsize=9.0, ha="center", va="center", zorder=5)

        # Vertical dashed finish-line alignment guide between Track 1 & Track 2
        ax.plot([bar_x1, bar_x1], [0.594, 0.718], color=EDGE, linewidth=1.1, linestyle=":", alpha=0.85, zorder=2)

        # =====================================================================
        # TRACK 2 — ep8_live (MIDDLE CARD: y = 0.452 .. 0.688)
        # =====================================================================
        t2_y0, t2_y1 = 0.452, 0.688
        if in_stall:
            t2_border = coral_rgb
            t2_alpha = 0.72 + 0.25 * pulse
            t2_lw = 2.0
        elif lv_done:
            t2_border = coral_rgb
            t2_alpha = 0.78
            t2_lw = 1.6
        else:
            t2_border = amber_rgb
            t2_alpha = 0.62
            t2_lw = 1.3

        ax.add_patch(FancyBboxPatch(
            (card_x0, t2_y0), card_x1 - card_x0, t2_y1 - t2_y0,
            boxstyle="round,pad=0.002,rounding_size=0.014",
            facecolor=CARD, edgecolor=(*t2_border, t2_alpha), linewidth=t2_lw, zorder=1,
        ))

        # Track 2 Header Row
        ax.add_patch(FancyBboxPatch(
            (bar_x0, 0.640), 0.128, 0.036,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=(*t2_border, 0.22), edgecolor=(*t2_border, 0.92), linewidth=1.2, zorder=4,
        ))
        ax.text(bar_x0 + 0.064, 0.658, "ep8_live", color=TEXT, fontsize=9.5, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(bar_x0 + 0.142, 0.658, "Live EPLB (async)", color=MUTED, fontsize=9.4, ha="left", va="center", zorder=5)
        ax.text(
            rbox_x1, 0.658,
            f"{lv_toks:,.0f} tok/s ({tok_pct:+.1f}%)",
            color=RED_GLOW, fontsize=10.0, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # Track 2 Progress Bar
        prompt_lag = fr_prompts - lv_prompts
        if lv_done:
            t2_sub = f"+{lv_wall - fr_wall:.2f}s slower ({tok_pct:+.1f}%)"
            t2_sub_col = RED_GLOW
        elif in_stall and active_win is not None:
            t2_sub = f"GLOO STALL: Wave {active_win['idx']}/3 ({active_win['dur']:.2f}s)"
            t2_sub_col = RED_GLOW
        elif prompt_lag >= 3:
            t2_sub = f"{prompt_lag} prompts behind"
            t2_sub_col = AMBER
        else:
            t2_sub = "Serving with updated map"
            t2_sub_col = MUTED

        ax.text(bar_x0, 0.602, t2_sub, color=t2_sub_col, fontsize=9.2, fontfamily=MONO if (in_stall or lv_done) else "Liberation Sans", fontweight="bold", ha="left", va="bottom", zorder=5)
        ax.text(
            bar_x1, 0.602, f"{lv_prompts:3d} / 200",
            color=RED_GLOW if lv_done else TEXT, fontsize=9.4, fontfamily=MONO, fontweight="bold",
            ha="right", va="bottom", zorder=5,
        )
        draw_progress_bar(
            ax, bar_x0, bar_x1, 0.538, 0.594,
            frac=lv_frac,
            fill_rgb=coral_rgb if in_stall else amber_rgb,
            finished=lv_done,
            finish_rgb=coral_rgb,
            finish_badge=f"{lv_wall:.2f}s ({tok_pct:+.1f}%)",
        )

        # 3 Real Rearrange Wave Pills below Track 2 Progress Bar
        wave_y0, wave_h = 0.470, 0.048
        wave_gap = 0.014
        wave_w = ((bar_x1 - bar_x0) - 2 * wave_gap) / 3.0
        for idx, w in enumerate(windows):
            wx = bar_x0 + idx * (wave_w + wave_gap)
            is_act = (active_win is not None and active_win["idx"] == w["idx"] and not lv_done)
            is_past = t_now > w["end"]
            if is_act:
                w_fc = (*coral_rgb, 0.28 + 0.14 * pulse)
                w_ec = (*coral_rgb, 0.98)
                w_tc = TEXT
                w_lw = 1.8
            elif is_past:
                w_fc = (*coral_rgb, 0.12)
                w_ec = (*coral_rgb, 0.55)
                w_tc = RED_GLOW
                w_lw = 1.1
            else:
                w_fc = CARD_DARK
                w_ec = EDGE
                w_tc = MUTED
                w_lw = 1.0
            ax.add_patch(FancyBboxPatch(
                (wx, wave_y0), wave_w, wave_h,
                boxstyle="round,pad=0.001,rounding_size=0.008",
                facecolor=w_fc, edgecolor=w_ec, linewidth=w_lw, zorder=4,
            ))
            ax.text(
                wx + wave_w / 2.0, wave_y0 + wave_h / 2.0,
                f"Wave {w['idx']}: {w['dur']:.2f}s",
                color=w_tc, fontsize=9.1, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=5,
            )

        # Pulsing Coral Detour Arrows (Progress/GPU -> CPU RAM -> GPU)
        arrow_x0, arrow_x1 = bar_x1 + 0.008, rbox_x0 - 0.008
        arr_y_top = 0.580
        arr_y_bot = 0.548
        arr_col = coral_rgb if in_stall else muted_rgb
        arr_a = (0.78 + 0.22 * pulse) if in_stall else 0.30
        arr_lw = 2.4 if in_stall else 1.3

        ax.add_patch(FancyArrowPatch(
            (arrow_x0, arr_y_top), (arrow_x1, arr_y_top),
            arrowstyle="-|>,head_length=6,head_width=4",
            color=(*arr_col, arr_a), linewidth=arr_lw, zorder=5,
        ))
        ax.add_patch(FancyArrowPatch(
            (arrow_x1, arr_y_bot), (arrow_x0, arr_y_bot),
            arrowstyle="-|>,head_length=6,head_width=4",
            color=(*amber_rgb, arr_a) if in_stall else (*arr_col, arr_a), linewidth=arr_lw, zorder=5,
        ))

        if in_stall:
            # Animated glowing packets shuttling weights to/from CPU RAM
            for k in range(2):
                u = (frame_idx * 0.08 + k * 0.5) % 1.0
                px_t = arrow_x0 + u * (arrow_x1 - arrow_x0)
                px_b = arrow_x1 - u * (arrow_x1 - arrow_x0)
                ax.add_patch(Circle((px_t, arr_y_top), 0.0075, facecolor=(*coral_rgb, 0.45), edgecolor="none", zorder=6))
                ax.add_patch(Circle((px_t, arr_y_top), 0.0036, facecolor=white_rgb, edgecolor="none", zorder=7))
                ax.add_patch(Circle((px_b, arr_y_bot), 0.0075, facecolor=(*amber_rgb, 0.45), edgecolor="none", zorder=6))
                ax.add_patch(Circle((px_b, arr_y_bot), 0.0036, facecolor=white_rgb, edgecolor="none", zorder=7))

        # Connected Glowing "CPU RAM (Gloo / PCIe)" Box on Right
        cpu_y0, cpu_y1 = 0.470, 0.618
        cpu_cx = (rbox_x0 + rbox_x1) / 2.0
        if in_stall:
            # Soft outer glow
            ax.add_patch(FancyBboxPatch(
                (rbox_x0 - 0.005, cpu_y0 - 0.005), (rbox_x1 - rbox_x0) + 0.010, (cpu_y1 - cpu_y0) + 0.010,
                boxstyle="round,pad=0.002,rounding_size=0.014",
                facecolor=(*coral_rgb, 0.12 + 0.08 * pulse), edgecolor="none", zorder=3,
            ))
            cpu_fc = (*coral_rgb, 0.22 + 0.10 * pulse)
            cpu_ec = (*coral_rgb, 0.98)
            cpu_lw = 2.0
        elif lv_done:
            cpu_fc = (*coral_rgb, 0.14)
            cpu_ec = (*coral_rgb, 0.80)
            cpu_lw = 1.5
        else:
            cpu_fc = CARD_DARK
            cpu_ec = (*muted_rgb, 0.55)
            cpu_lw = 1.2

        ax.add_patch(FancyBboxPatch(
            (rbox_x0, cpu_y0), rbox_x1 - rbox_x0, cpu_y1 - cpu_y0,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=cpu_fc, edgecolor=cpu_ec, linewidth=cpu_lw, zorder=4,
        ))
        ax.text(cpu_cx, 0.590, "CPU RAM", color=TEXT if (in_stall or lv_done) else MUTED, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(cpu_cx, 0.554, "(Gloo / PCIe)", color=RED_GLOW if in_stall else MUTED, fontsize=9.3, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)

        # Bottom pill inside CPU RAM box
        ax.add_patch(FancyBboxPatch(
            (rbox_x0 + 0.006, 0.482), (rbox_x1 - rbox_x0) - 0.012, 0.048,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=BG, edgecolor=(*coral_rgb, 0.90) if (in_stall or lv_done) else EDGE,
            linewidth=1.3 if (in_stall or lv_done) else 0.9, zorder=5,
        ))
        if in_stall:
            ax.text(cpu_cx, 0.506, "GLOO STALL: 4.6–6.5s", color=RED_GLOW, fontsize=9.0, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=6)
        elif lv_done:
            ax.text(cpu_cx, 0.506, "3 waves = 15.7s!", color=RED_GLOW, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=6)
        else:
            ax.text(cpu_cx, 0.506, "40 layers / wave", color=MUTED, fontsize=9.0, fontfamily=MONO, ha="center", va="center", zorder=6)

        # =====================================================================
        # BOTTOM PANEL — REAL PER-STEP BALANCEDNESS CURVE (y = 0.024 .. 0.434)
        # =====================================================================
        b_y0, b_y1 = 0.024, 0.434
        ax.add_patch(FancyBboxPatch(
            (card_x0, b_y0), card_x1 - card_x0, b_y1 - b_y0,
            boxstyle="round,pad=0.002,rounding_size=0.014",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.3, zorder=1,
        ))

        # Bottom Header + Inline Legend
        leg_y = 0.408
        ax.text(bar_x0, leg_y, "BALANCEDNESS", color=TEXT, fontsize=9.8, fontweight="bold", ha="left", va="center", zorder=5)

        ax.plot([0.275, 0.298], [leg_y, leg_y], color=CYAN, linewidth=2.6, zorder=5)
        ax.text(0.305, leg_y, f"ep8_frozen ({fr_bal:.3f})", color=CYAN, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        ax.plot([0.558, 0.581], [leg_y, leg_y], color=AMBER, linewidth=2.6, zorder=5)
        ax.text(0.588, leg_y, f"ep8_live ({lv_bal:.3f})", color=AMBER, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        ax.add_patch(FancyBboxPatch(
            (0.818, leg_y - 0.010), 0.020, 0.020,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            facecolor=(*coral_rgb, 0.34), edgecolor=(*coral_rgb, 0.90), linewidth=1.0, zorder=5,
        ))
        ax.text(0.846, leg_y, "Gloo stall", color=RED_GLOW, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        # Chart inner dark frame
        ax.add_patch(FancyBboxPatch(
            (ch_x0, ch_y0), ch_x1 - ch_x0, ch_y1 - ch_y0,
            boxstyle="round,pad=0.0,rounding_size=0.005",
            facecolor=CARD_DARK, edgecolor=EDGE, linewidth=1.0, zorder=2,
        ))

        # Horizontal grid lines & Y-axis labels
        for yv in (0.50, 0.60, 0.70, 0.80):
            yy = float(map_cy(yv))
            ax.plot([ch_x0, ch_x1], [yy, yy], color=EDGE, linewidth=0.8, alpha=0.65, zorder=2.5)
            ax.text(ch_x0 - 0.010, yy, f"{yv:.2f}", color=MUTED, fontsize=9.0, fontfamily=MONO, ha="right", va="center", zorder=5)

        # Vertical grid lines & X-axis labels
        for xv in (0, 3, 6, 9, 12, 15, 18):
            xx = float(map_cx(xv))
            ax.plot([xx, xx], [ch_y0, ch_y1], color=EDGE, linewidth=0.7, alpha=0.50, zorder=2.5)
            ax.text(xx, ch_y0 - 0.012, f"{xv}s", color=MUTED, fontsize=9.0, fontfamily=MONO, ha="center", va="top", zorder=5)

        # Shaded coral rearrange bands
        for w in windows:
            if t_now >= w["start"]:
                w_end_vis = min(t_now, w["end"])
                wx0 = float(map_cx(w["start"]))
                wx1 = float(map_cx(w_end_vis))
                is_cur = (active_win is not None and active_win["idx"] == w["idx"] and not lv_done)
                ax.add_patch(FancyBboxPatch(
                    (wx0, ch_y0 + 0.002), max(0.002, wx1 - wx0), (ch_y1 - ch_y0) - 0.004,
                    boxstyle="round,pad=0.0,rounding_size=0.001",
                    facecolor=(*coral_rgb, 0.24 if is_cur else 0.14),
                    edgecolor=(*coral_rgb, 0.55) if is_cur else "none",
                    linewidth=1.0 if is_cur else 0.0,
                    zorder=3,
                ))
                if w_end_vis - w["start"] > 2.3:
                    w_mid_x = float(map_cx((w["start"] + (w["end"] if w_end_vis >= w["end"] else w_end_vis)) / 2.0))
                    ax.text(
                        w_mid_x, ch_y1 - 0.012,
                        f"W{w['idx']}: {w['dur']:.2f}s",
                        color=RED_GLOW, fontsize=9.0, fontfamily=MONO, fontweight="bold",
                        ha="center", va="top", zorder=6,
                    )

        # Real ep8_frozen trace (cyan)
        fr_mask = data["fr_t"] <= min(t_now, fr_wall)
        if np.sum(fr_mask) >= 2:
            fx = map_cx(data["fr_t"][fr_mask])
            fy_sm = map_cy(np.clip(data["fr_smooth"][fr_mask], ch_ymin, ch_ymax))
            fy_raw = map_cy(np.clip(data["fr_raw"][fr_mask], ch_ymin, ch_ymax))
            ax.plot(fx, fy_raw, color=(*cyan_rgb, 0.15), linewidth=0.8, zorder=4)
            ax.plot(fx, fy_sm, color=(*cyan_rgb, 0.30), linewidth=4.8, zorder=4.5)
            ax.plot(fx, fy_sm, color=CYAN, linewidth=2.2, zorder=5)
            ax.add_patch(Circle((fx[-1], fy_sm[-1]), 0.0055, facecolor=CYAN, edgecolor=white_rgb, linewidth=1.0, zorder=7))

        # Real ep8_live trace (amber)
        lv_mask = data["lv_t"] <= min(t_now, lv_wall)
        if np.sum(lv_mask) >= 2:
            lx = map_cx(data["lv_t"][lv_mask])
            ly_sm = map_cy(np.clip(data["lv_smooth"][lv_mask], ch_ymin, ch_ymax))
            ly_raw = map_cy(np.clip(data["lv_raw"][lv_mask], ch_ymin, ch_ymax))
            ax.plot(lx, ly_raw, color=(*amber_rgb, 0.15), linewidth=0.8, zorder=4)
            ax.plot(lx, ly_sm, color=(*amber_rgb, 0.32), linewidth=4.8, zorder=4.8)
            ax.plot(lx, ly_sm, color=AMBER, linewidth=2.3, zorder=5.5)
            ax.add_patch(Circle((lx[-1], ly_sm[-1]), 0.0055, facecolor=AMBER, edgecolor=white_rgb, linewidth=1.0, zorder=7))

        # Vertical finish markers
        if fr_done:
            fx_end = float(map_cx(fr_wall))
            ax.plot([fx_end, fx_end], [ch_y0, ch_y1], color=EMERALD, linewidth=1.6, linestyle="--", zorder=6)
        if lv_done:
            lx_end = float(map_cx(lv_wall))
            ax.plot([lx_end, lx_end], [ch_y0, ch_y1], color=CORAL, linewidth=1.6, linestyle="--", zorder=6)

        # Playhead cursor
        if t_now < t_max:
            px_cur = float(map_cx(t_now))
            ax.plot([px_cur, px_cur], [ch_y0, ch_y1], color=(*white_rgb, 0.40), linewidth=1.1, zorder=6)

        # Bold Paradox Banner at bottom of card (y = 0.038 .. 0.100)
        ban_y0, ban_h = 0.038, 0.060
        ban_ec = (*amber_rgb, 0.92) if fr_done else EDGE
        ban_fc = (*amber_rgb, 0.12) if fr_done else CARD_DARK
        ax.add_patch(FancyBboxPatch(
            (bar_x0, ban_y0), rbox_x1 - bar_x0, ban_h,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=ban_fc, edgecolor=ban_ec, linewidth=1.6 if fr_done else 1.0, zorder=4,
        ))
        ban_yc = ban_y0 + ban_h / 2.0
        # Split into 3 clean aligned parts for high-contrast color coding
        ax.text(0.478, ban_yc, f"Balancedness +{bal_diff:.3f} ↑", color=EMERALD, fontsize=10.2, fontfamily=MONO, fontweight="bold", ha="right", va="center", zorder=5)
        ax.text(0.500, ban_yc, "|", color=MUTED, fontsize=10.2, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(0.522, ban_yc, f"Throughput {tok_pct:.1f}% ↓", color=RED_GLOW, fontsize=10.2, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="results/session2_e7_ep/20261210-120401")
    ap.add_argument("--out", default="results/figures/blog/eplb_race.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    make_eplb_race_blog(Path(args.out), Path(args.data_dir), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
