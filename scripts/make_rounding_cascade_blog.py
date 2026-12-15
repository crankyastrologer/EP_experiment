"""Blog-native (8.0 x 5.4 in, 3:2) animation 2C: The Rounding Butterfly Effect.

Designed for crystal-clear legibility at 691 px blog width and X/LinkedIn feeds:
- 8.0 x 5.4 in @ 120 dpi -> 960 x 648 px
- Minimum font size >= 9.0 pt (no tiny micro-labels)
- Spacious 2-column layout:
    Left:  Top-8 Cutoff Swap mini-card (#8 <-> #9 flip on ±1e-4 nudge) stacked
           above a 40-Layer Parallel Cascade Stack (Chunked S1 vs FP8 vs bf16)
           with glowing downward scanline.
    Right: Large Exact Top-8 Agreement vs. Depth (L0 -> L39) chart tracing
           Sample 0 (99.4%), Sample 1 (88.2%), and FP8 vs bf16 (89.3% -> 56.7%)
           against the 99% dashed threshold.
    Bottom: Clean full-width 10 pt bold mono summary strip.

Outputs results/figures/blog/rounding_cascade.webp.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch
import numpy as np
from PIL import Image


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Ubuntu", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
MONO = "Liberation Mono"

BG = "#070B14"
CARD = "#0F1626"
CARD_INNER = "#0B1120"
EDGE = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#34D399"
AMBER = "#FBBF24"
CORAL = "#FB7185"
RED = "#F43F5E"


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def lerp_rgb(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def agreement_color(agr: float) -> tuple[float, float, float]:
    """Map exact Top-8 agreement [0.55..1.0] -> coral red -> amber -> emerald."""
    c_em = hex_to_rgb(EMERALD)
    c_am = hex_to_rgb(AMBER)
    c_co = hex_to_rgb(RED)
    if agr >= 0.999:
        return c_em
    if agr >= 0.85:
        u = (agr - 0.85) / 0.15
        return lerp_rgb(c_am, c_em, u)
    u = np.clip((agr - 0.56) / (0.85 - 0.56), 0.0, 1.0)
    return lerp_rgb(c_co, c_am, float(u))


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


def load_trust_data(root: Path) -> dict:
    with open(root / "results/e0_checks.json") as f:
        e0 = json.load(f)
    with open(root / "results/precision.json") as f:
        prec = json.load(f)

    s0 = e0["samples"][0]["chunked"]
    s1 = e0["samples"][1]["chunked"]

    s0_agr = np.array([row["exact_agreement"] for row in s0["per_layer"]], dtype=float)
    s1_agr = np.array([row["exact_agreement"] for row in s1["per_layer"]], dtype=float)
    s1_chg = np.array([row["tokens_any_change"] for row in s1["per_layer"]], dtype=int)
    fp8_agr = np.array([row["exact_agreement"] for row in prec["per_layer"]], dtype=float)
    fp8_chg = np.array([row["tokens_any_change"] for row in prec["per_layer"]], dtype=int)

    return {
        "s0_agr": s0_agr,
        "s0_overall": float(s0["exact_agreement"]),
        "s0_jaccard": float(s0["mean_jaccard"]),
        "s1_agr": s1_agr,
        "s1_chg": s1_chg,
        "s1_tokens": int(s1["tokens"]),
        "s1_overall": float(s1["exact_agreement"]),
        "s1_jaccard": float(s1["mean_jaccard"]),
        "fp8_agr": fp8_agr,
        "fp8_chg": fp8_chg,
        "fp8_tokens": int(prec["tokens"]),
        "fp8_overall": float(prec["exact_agreement"]),
        "fp8_jaccard": float(prec["mean_jaccard"]),
    }


def build_schedule() -> list[dict]:
    """Build 152-frame schedule at 85 ms/frame (~12.9 s loop)."""
    sched: list[dict] = []

    # Phase 1: Intro hold at L0 (10 frames)
    for _ in range(10):
        sched.append({
            "wave": 0.0,
            "swap_u": 0.0,
            "phase": "L0 ENTRY",
            "highlight_l6": False,
            "final": False,
        })

    # Phase 2: Smooth sweep L0 -> L6 (20 frames)
    for i in range(1, 21):
        u = ease_in_out(i / 20.0)
        w = 6.0 * u
        sched.append({
            "wave": w,
            "swap_u": 0.0,
            "phase": "L0–L5 LOCKED" if w < 5.5 else "1st FLIP @ L6",
            "highlight_l6": w >= 5.6,
            "final": False,
        })

    # Phase 3: Pause at L6 while #8 <-> #9 swaps across cutoff (20 frames)
    for i in range(20):
        swap_u = ease_in_out(min(1.0, i / 12.0))
        sched.append({
            "wave": 6.0,
            "swap_u": swap_u,
            "phase": "1st FLIP @ L6",
            "highlight_l6": True,
            "final": False,
        })

    # Phase 4: Smooth cascade sweep L6 -> L39 (72 frames)
    for i in range(1, 73):
        t = i / 72.0
        w = 6.0 + 33.0 * (0.15 * ease_in_out(t) + 0.85 * t)
        sched.append({
            "wave": w,
            "swap_u": 1.0,
            "phase": "CASCADE DRIFT",
            "highlight_l6": False,
            "final": False,
        })

    # Phase 5: Final hold at L39 (30 frames)
    for _ in range(30):
        sched.append({
            "wave": 39.0,
            "swap_u": 1.0,
            "phase": "L39 COMPLETE",
            "highlight_l6": False,
            "final": True,
        })

    return sched


def make_rounding_cascade_blog(out_path: Path, root: Path, dpi: int = 120) -> None:
    data = load_trust_data(root)
    schedule = build_schedule()
    frame_ms = 85

    cyan_rgb = hex_to_rgb(CYAN)
    em_rgb = hex_to_rgb(EMERALD)
    am_rgb = hex_to_rgb(AMBER)
    co_rgb = hex_to_rgb(CORAL)
    red_rgb = hex_to_rgb(RED)
    muted_rgb = hex_to_rgb(MUTED)
    unvisited_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.95)

    # Blog-native 8.0 x 5.4 in (3:2) -> 960 x 648 px at dpi=120
    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    # Large right-column chart axes
    ax_c = fig.add_axes([0.525, 0.215, 0.425, 0.595], facecolor=CARD_INNER)

    layers = np.arange(40)
    s0_pct = data["s0_agr"] * 100.0
    s1_pct = data["s1_agr"] * 100.0
    fp8_pct = data["fp8_agr"] * 100.0

    # Vertical geometry for 40-layer parallel stacks (bottom-left card)
    stack_y_top = 0.482
    stack_y_bot = 0.192
    layer_step = (stack_y_top - stack_y_bot) / 39.0
    bar_h = layer_step * 0.76
    left_x0, left_w = 0.088, 0.148
    right_x0, right_w = 0.264, 0.148
    spine_x = 0.250

    def layer_y(l_val: float) -> float:
        return stack_y_top - l_val * layer_step

    def add_dot(x: float, y: float, r_y: float, **kwargs) -> None:
        """Draw a visually true circle in 8.0 x 5.4 normalized coordinates."""
        ax.add_patch(Ellipse((x, y), width=r_y * 2.0 * (5.4 / 8.0), height=r_y * 2.0, **kwargs))

    frames: list[Image.Image] = []
    durations: list[int] = []

    for frame_idx, st in enumerate(schedule):
        wave = float(st["wave"])
        cur_l = min(39, int(round(wave)))
        swap_u = float(st["swap_u"])
        phase = st["phase"]
        is_final = bool(st["final"])
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.22)

        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_facecolor(BG)
        ax.axis("off")

        # =====================================================================
        # HEADER BAND
        # =====================================================================
        ax.text(
            0.030, 0.964,
            "The Rounding Butterfly Effect: 40-Layer Cascade",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.908,
            "Qwen3.6-35B-A3B  •  ±1e-4 nudges flip Top-8 experts & compound down depth",
            color=MUTED, fontsize=9.5, ha="left", va="top",
        )

        # Top-right Depth & Phase Pill
        badge_col = em_rgb if wave < 5.6 else (am_rgb if st["highlight_l6"] else co_rgb)
        ax.add_patch(FancyBboxPatch(
            (0.778, 0.892), 0.192, 0.074,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=(*badge_col, 0.14), edgecolor=(*badge_col, 0.88),
            linewidth=1.5, zorder=4,
        ))
        add_dot(0.798, 0.929, 0.0075, facecolor=badge_col, edgecolor="none", zorder=5)
        add_dot(0.798, 0.929, 0.0125 + 0.003 * pulse, facecolor=(*badge_col, 0.28), edgecolor="none", zorder=4)
        ax.text(
            0.816, 0.944, f"L{cur_l:02d} / 39",
            color=TEXT, fontsize=10.2, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.816, 0.912, phase,
            color=badge_col, fontsize=9.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )

        # =====================================================================
        # LEFT TOP MINI-CARD: TOP-8 CUTOFF SWAP (#8 <-> #9)
        # =====================================================================
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.598), 0.400, 0.268,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(
            0.046, 0.850, "1. TOP-8 CUTOFF SWAP",
            color=CYAN, fontsize=9.5, fontweight="bold", ha="left", va="top", zorder=3,
        )
        if swap_u > 0.05:
            ax.add_patch(FancyBboxPatch(
                (0.286, 0.826), 0.130, 0.030,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=(*am_rgb, 0.22), edgecolor=(*am_rgb, 0.95),
                linewidth=1.2, zorder=5,
            ))
            ax.text(
                0.351, 0.841, "±1e-4 FLIP!",
                color=AMBER, fontsize=9.0, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=6,
            )
        else:
            ax.text(
                0.416, 0.850, "Router logits",
                color=MUTED, fontsize=9.0, ha="right", va="top", zorder=3,
            )

        # Cutoff dashed line between #8 and #9
        cutoff_y = 0.700
        ax.plot([0.046, 0.416], [cutoff_y, cutoff_y], color=(*red_rgb, 0.85), linestyle="--", linewidth=1.3, zorder=3)
        ax.add_patch(FancyBboxPatch(
            (0.158, cutoff_y - 0.014), 0.150, 0.028,
            boxstyle="round,pad=0.001,rounding_size=0.005",
            facecolor=CARD, edgecolor=(*red_rgb, 0.85), linewidth=0.9, zorder=4,
        ))
        ax.text(
            0.233, cutoff_y, "TOP-8 CUTOFF",
            color=CORAL, fontsize=9.0, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=5,
        )

        # 3 clean, generously spaced ranked bars: #7, #8, (#9 below cutoff)
        rank_ys = [0.795, 0.745, 0.652]
        rank_txts = ["#7", "#8", "#9"]
        for ry, rtxt in zip(rank_ys, rank_txts):
            in_top8 = rtxt != "#9"
            ax.text(
                0.062, ry, rtxt,
                color=TEXT if in_top8 else MUTED,
                fontsize=9.4, fontfamily=MONO, fontweight="bold" if in_top8 else "normal",
                ha="center", va="center", zorder=4,
            )

        y_e204 = rank_ys[1] + (rank_ys[2] - rank_ys[1]) * swap_u
        y_e087 = rank_ys[2] + (rank_ys[1] - rank_ys[2]) * swap_u
        val_e204 = 2.3501 - 0.0002 * swap_u
        val_e087 = 2.3500 + 0.0002 * swap_u

        col_e204 = lerp_rgb(em_rgb, muted_rgb, swap_u * 0.85)
        col_e087 = lerp_rgb(muted_rgb, am_rgb, swap_u)

        bars = [
            ("E112", rank_ys[0], 0.95, 2.3910, em_rgb, False),
            ("E204", y_e204,     0.80 - 0.03 * swap_u, val_e204, col_e204, swap_u > 0.05),
            ("E087", y_e087,     0.77 + 0.04 * swap_u, val_e087, col_e087, swap_u > 0.05),
        ]

        bar_x0 = 0.090
        bar_max_w = 0.212
        for eid, by, wfrac, lval, bcol, is_swapping in bars:
            bw = bar_max_w * wfrac
            above = by > cutoff_y
            alpha_fill = 0.90 if above else 0.34
            ax.add_patch(FancyBboxPatch(
                (bar_x0, by - 0.017), bw, 0.034,
                boxstyle="round,pad=0.0,rounding_size=0.006",
                facecolor=(*bcol, alpha_fill),
                edgecolor=(*white_rgb, 0.92) if (is_swapping and above) else (*bcol, 0.78),
                linewidth=1.3 if is_swapping else 0.7,
                zorder=4,
            ))
            ax.text(
                bar_x0 + 0.012, by, eid,
                color=BG if above else TEXT,
                fontsize=9.2, fontfamily=MONO, fontweight="bold",
                ha="left", va="center", zorder=5,
            )
            ax.text(
                0.416, by, f"{lval:.4f}",
                color=AMBER if (is_swapping and above) else (TEXT if above else MUTED),
                fontsize=9.2, fontfamily=MONO, fontweight="bold" if is_swapping else "normal",
                ha="right", va="center", zorder=5,
            )

        # Concise mechanism note at bottom of mini-card
        ax.text(
            0.230, 0.614,
            "#8 ↔ #9 swap → different MLP → hidden drift" if swap_u > 0.2 else "1 rounded bit swaps #8 ↔ #9 across cutoff",
            color=AMBER if swap_u > 0.2 else MUTED,
            fontsize=9.0, fontweight="bold" if swap_u > 0.2 else "normal",
            ha="center", va="center", zorder=4,
        )

        # =====================================================================
        # LEFT BOTTOM CARD: 40-LAYER PARALLEL CASCADE STACK (L0 -> L39)
        # =====================================================================
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.124), 0.400, 0.458,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(
            0.046, 0.570, "2. 40-LAYER CASCADE (L0 → L39)",
            color=CYAN, fontsize=9.5, fontweight="bold", ha="left", va="top", zorder=3,
        )

        # Column headers for the two parallel stacks
        ax.add_patch(FancyBboxPatch(
            (left_x0, 0.499), left_w, 0.034,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*am_rgb, 0.15), edgecolor=(*am_rgb, 0.78), linewidth=1.0, zorder=3,
        ))
        ax.text(
            left_x0 + left_w / 2, 0.516, "Chunked S1",
            color=AMBER, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4,
        )

        ax.add_patch(FancyBboxPatch(
            (right_x0, 0.499), right_w, 0.034,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*co_rgb, 0.15), edgecolor=(*co_rgb, 0.78), linewidth=1.0, zorder=3,
        ))
        ax.text(
            right_x0 + right_w / 2, 0.516, "FP8 vs bf16",
            color=CORAL, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4,
        )

        # Center vertical spine between stacks
        ax.plot([spine_x, spine_x], [stack_y_top + 0.004, stack_y_bot - 0.004], color=(*cyan_rgb, 0.20), linewidth=1.3, zorder=2)
        y_wave = layer_y(wave)
        ax.plot([spine_x, spine_x], [stack_y_top + 0.004, y_wave], color=(*cyan_rgb, 0.70), linewidth=2.0, zorder=3)

        # 40 layer bars
        for l_idx in range(40):
            cy = layer_y(l_idx)
            visited = l_idx <= wave + 0.15
            near_wave = abs(l_idx - wave) < 1.1 and not is_final

            if l_idx in (0, 10, 20, 30, 39):
                ax.text(
                    left_x0 - 0.008, cy, f"L{l_idx}",
                    color=CYAN if near_wave else MUTED,
                    fontsize=9.0, fontfamily=MONO, fontweight="bold" if near_wave else "normal",
                    ha="right", va="center", zorder=4,
                )

            for sx0, sw, agr_arr in [
                (left_x0, left_w, data["s1_agr"]),
                (right_x0, right_w, data["fp8_agr"]),
            ]:
                agr = float(agr_arr[l_idx])
                ax.add_patch(FancyBboxPatch(
                    (sx0, cy - bar_h / 2), sw, bar_h,
                    boxstyle="round,pad=0.0,rounding_size=0.0018",
                    facecolor=unvisited_rgb,
                    edgecolor=(*cyan_rgb, 0.50) if near_wave else EDGE,
                    linewidth=0.8 if near_wave else 0.35,
                    zorder=2,
                ))
                if visited:
                    col = agreement_color(agr)
                    if near_wave:
                        col = lerp_rgb(col, white_rgb, 0.30)
                    if agr < 0.999:
                        ax.add_patch(FancyBboxPatch(
                            (sx0 + sw * agr, cy - bar_h / 2), sw * (1.0 - agr), bar_h,
                            boxstyle="round,pad=0.0,rounding_size=0.0012",
                            facecolor=(*red_rgb, 0.22), edgecolor="none", zorder=3,
                        ))
                    ax.add_patch(FancyBboxPatch(
                        (sx0, cy - bar_h / 2), sw * agr, bar_h,
                        boxstyle="round,pad=0.0,rounding_size=0.0018",
                        facecolor=(*col, 0.92),
                        edgecolor=(*white_rgb, 0.65) if near_wave else "none",
                        linewidth=0.7 if near_wave else 0.0,
                        zorder=4,
                    ))

        # L6 first-flip callout badge
        if wave >= 5.8:
            y_l6 = layer_y(6)
            add_dot(left_x0 + left_w + 0.007, y_l6, 0.0052, facecolor=AMBER, edgecolor=white_rgb, linewidth=0.7, zorder=7)
            if st["highlight_l6"]:
                ax.add_patch(FancyBboxPatch(
                    (left_x0 + 0.004, y_l6 - 0.020), 0.214, 0.040,
                    boxstyle="round,pad=0.001,rounding_size=0.007",
                    facecolor=BG, edgecolor=AMBER, linewidth=1.4, zorder=8,
                ))
                ax.text(
                    left_x0 + 0.111, y_l6, "L6: 1st FLIP (7 tok)",
                    color=AMBER, fontsize=9.0, fontfamily=MONO, fontweight="bold",
                    ha="center", va="center", zorder=9,
                )

        # Glowing downward scanline
        if not is_final:
            ax.plot(
                [left_x0 - 0.006, right_x0 + right_w + 0.006], [y_wave, y_wave],
                color=(*cyan_rgb, 0.25), linewidth=7.0, zorder=5,
            )
            ax.plot(
                [left_x0 - 0.006, right_x0 + right_w + 0.006], [y_wave, y_wave],
                color=(*white_rgb, 0.94), linewidth=1.3, zorder=6,
            )
            add_dot(spine_x, y_wave, 0.0095, facecolor=(*cyan_rgb, 0.36), edgecolor="none", zorder=6)
            add_dot(spine_x, y_wave, 0.0045, facecolor=white_rgb, edgecolor="none", zorder=7)

        # Live telemetry pills under both stacks
        s1_cur = float(s1_pct[cur_l])
        fp8_cur = float(fp8_pct[cur_l])
        s1_col = agreement_color(data["s1_agr"][cur_l])
        fp8_col = agreement_color(data["fp8_agr"][cur_l])

        ax.add_patch(FancyBboxPatch(
            (left_x0, 0.136), left_w, 0.042,
            boxstyle="round,pad=0.001,rounding_size=0.007",
            facecolor=CARD_INNER, edgecolor=(*s1_col, 0.78), linewidth=1.1, zorder=3,
        ))
        ax.text(
            left_x0 + left_w / 2, 0.157, f"L{cur_l:02d}: {s1_cur:5.1f}%",
            color=s1_col, fontsize=9.8, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=4,
        )

        ax.add_patch(FancyBboxPatch(
            (right_x0, 0.136), right_w, 0.042,
            boxstyle="round,pad=0.001,rounding_size=0.007",
            facecolor=CARD_INNER, edgecolor=(*fp8_col, 0.78), linewidth=1.1, zorder=3,
        ))
        ax.text(
            right_x0 + right_w / 2, 0.157, f"L{cur_l:02d}: {fp8_cur:5.1f}%",
            color=fp8_col, fontsize=9.8, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", zorder=4,
        )

        # =====================================================================
        # RIGHT COLUMN CARD: BIG EXACT TOP-8 AGREEMENT vs. DEPTH CHART
        # =====================================================================
        ax.add_patch(FancyBboxPatch(
            (0.448, 0.124), 0.522, 0.742,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(
            0.466, 0.850, "3. EXACT TOP-8 AGREEMENT vs. DEPTH",
            color=CYAN, fontsize=9.8, fontweight="bold", ha="left", va="top", zorder=3,
        )

        # Synchronized live inset line chart
        ax_c.clear()
        ax_c.set_facecolor(CARD_INNER)
        ax_c.set_xlim(-0.8, 40.5)
        ax_c.set_ylim(50.0, 107.0)
        ax_c.grid(True, color=EDGE, linewidth=0.7, alpha=0.80)
        for sp in ("top", "right"):
            ax_c.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax_c.spines[sp].set_color(EDGE)
            ax_c.spines[sp].set_linewidth(1.0)
        ax_c.tick_params(colors=MUTED, labelsize=9.5, length=3.5)
        ax_c.set_xticks([0, 10, 20, 30, 39])
        ax_c.set_xticklabels(["L0", "L10", "L20", "L30", "L39"], fontfamily=MONO)
        ax_c.set_yticks([55, 65, 75, 85, 95, 100])
        ax_c.set_yticklabels(["55%", "65%", "75%", "85%", "95%", "100%"], fontfamily=MONO)
        ax_c.set_xlabel("Transformer Layer Depth", color=MUTED, fontsize=10.0, labelpad=5)
        ax_c.set_ylabel("Exact Top-8 Agreement", color=MUTED, fontsize=10.0, labelpad=5)

        # Pre-registered 99% threshold dashed line
        ax_c.axhline(99.0, color=TEXT, linestyle="--", linewidth=1.3, alpha=0.72, zorder=2)
        ax_c.text(
            0.6, 102.6, "99% bar",
            color=TEXT, fontsize=9.5, fontfamily=MONO, fontweight="bold",
            alpha=0.88, ha="left", va="center", zorder=3,
        )

        # Ghosted full curves for visual context
        ax_c.plot(layers, s0_pct, color=EMERALD, linewidth=1.1, alpha=0.16, zorder=2)
        ax_c.plot(layers, s1_pct, color=AMBER, linewidth=1.1, alpha=0.16, zorder=2)
        ax_c.plot(layers, fp8_pct, color=CORAL, linewidth=1.1, alpha=0.16, zorder=2)

        # Interpolated live curves up to `wave`
        idx_hi = int(np.floor(wave))
        xs_live = list(layers[: idx_hi + 1].astype(float))
        y_s0_live = list(s0_pct[: idx_hi + 1])
        y_s1_live = list(s1_pct[: idx_hi + 1])
        y_fp8_live = list(fp8_pct[: idx_hi + 1])
        if wave > idx_hi and idx_hi < 39:
            frac = wave - idx_hi
            xs_live.append(wave)
            y_s0_live.append(s0_pct[idx_hi] + frac * (s0_pct[idx_hi + 1] - s0_pct[idx_hi]))
            y_s1_live.append(s1_pct[idx_hi] + frac * (s1_pct[idx_hi + 1] - s1_pct[idx_hi]))
            y_fp8_live.append(fp8_pct[idx_hi] + frac * (fp8_pct[idx_hi + 1] - fp8_pct[idx_hi]))

        # Vertical scanline at current depth
        ax_c.axvline(wave, color=CYAN, linewidth=1.3, alpha=0.55, zorder=3)

        # Shaded area under FP8 curve
        ax_c.fill_between(xs_live, 50.0, y_fp8_live, color=CORAL, alpha=0.10, zorder=2)

        # Live drawn curves
        ax_c.plot(xs_live, y_s0_live, color=EMERALD, linewidth=2.5, zorder=4)
        ax_c.plot(xs_live, y_s1_live, color=AMBER, linewidth=2.5, zorder=5)
        ax_c.plot(xs_live, y_fp8_live, color=CORAL, linewidth=2.7, zorder=6)

        # Glowing live tip dots
        for y_tip, col_tip in [
            (y_s0_live[-1], EMERALD),
            (y_s1_live[-1], AMBER),
            (y_fp8_live[-1], CORAL),
        ]:
            ax_c.scatter([xs_live[-1]], [y_tip], s=74, color=col_tip, alpha=0.32, edgecolors="none", zorder=7)
            ax_c.scatter([xs_live[-1]], [y_tip], s=28, color=col_tip, edgecolors=TEXT, linewidths=0.8, zorder=8)

        # Direct, ultra-readable 10 pt curve labels in clean open regions
        ax_c.text(
            39.2, 102.6, "Sample 0: 99.4%",
            color=EMERALD, fontsize=10.0, fontweight="bold",
            ha="right", va="center", zorder=9,
            bbox=dict(facecolor=CARD_INNER, edgecolor="none", alpha=0.78, pad=1.2),
        )
        ax_c.text(
            39.2, 90.2, "Sample 1: 88.2%",
            color=AMBER, fontsize=10.0, fontweight="bold",
            ha="right", va="center", zorder=9,
            bbox=dict(facecolor=CARD_INNER, edgecolor="none", alpha=0.78, pad=1.2),
        )
        ax_c.text(
            0.8, 53.6, "FP8 vs bf16: 89.3% → 56.7%",
            color=CORAL, fontsize=10.0, fontweight="bold",
            ha="left", va="center", zorder=9,
            bbox=dict(facecolor=CARD_INNER, edgecolor="none", alpha=0.82, pad=1.2),
        )

        # =====================================================================
        # FULL-WIDTH BOTTOM SUMMARY STRIP (10 pt BOLD MONO)
        # =====================================================================
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.024), 0.940, 0.078,
            boxstyle="round,pad=0.002,rounding_size=0.011",
            facecolor=CARD, edgecolor=(*badge_col, 0.72), linewidth=1.4, zorder=4,
        ))
        ax.text(
            0.050, 0.063, f"S0: {data['s0_overall']*100:.1f}% PASS",
            color=EMERALD, fontsize=10.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.252, 0.063, f"S1: {data['s1_overall']*100:.1f}% FAIL",
            color=AMBER, fontsize=10.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.456, 0.063, f"FP8: {data['fp8_overall']*100:.1f}% FAIL",
            color=CORAL, fontsize=10.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.950, 0.063, "Jaccard ≥ 0.92 (1-of-8 flips)",
            color=TEXT, fontsize=10.0, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/blog/rounding_cascade.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    make_rounding_cascade_blog(root / args.out, root=root, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
