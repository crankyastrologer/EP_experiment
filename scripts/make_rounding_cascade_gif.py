"""Generate Animation 2C: 'The Rounding Butterfly Effect: 40-Layer Cascade'
for Part 2 §5 (E0b FP8 vs bf16 & E0c Chunked Prefill).

Visualizes:
  1. Left conceptual panel: How a tiny ±1e-4 floating-point rounding nudge swaps
     rank #8 and #9 across the hard Top-8 router cutoff, executing a completely
     different MLP and perturbing the hidden state into the next layer.
  2. Center architectural panel: Two parallel 40-layer transformer stacks
     (Chunked Prefill Sample 1 vs. FP8 vs. bf16) illuminated top-to-bottom by a
     glowing forward-pass wave using real per-layer agreement data.
  3. Right live chart: Synchronized exact Top-8 agreement vs. depth for Sample 0
     Chunked (99.4%), Sample 1 Chunked (88.2%), and FP8 vs. bf16 (68.4%) against
     the pre-registered 99% threshold.

Outputs both .webp and .gif in results/figures/gifs/rounding_cascade.{webp,gif}.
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

# Obsidian architectural circuit palette (matching make_router_gif.py)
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
    """Build ~170-frame schedule at 75 ms/frame (~12.75 s loop)."""
    sched: list[dict] = []

    # Phase 1: Intro hold at Layer 0 (14 frames = 1.05s)
    for i in range(14):
        sched.append({
            "wave": 0.0,
            "swap_u": 0.0,
            "phase": "L0 ENTRY",
            "highlight_l6": False,
            "final": False,
        })

    # Phase 2: Smooth sweep L0 -> L6 (24 frames = 1.80s)
    for i in range(1, 25):
        u = ease_in_out(i / 24.0)
        sched.append({
            "wave": 6.0 * u,
            "swap_u": 0.0,
            "phase": "L0–L5 LOCKED" if (6.0 * u) < 5.5 else "1st FLIP @ L6",
            "highlight_l6": (6.0 * u) >= 5.6,
            "final": False,
        })

    # Phase 3: Pause at L6 while #8 <-> #9 swaps across the Top-8 cutoff (20 frames = 1.50s)
    for i in range(20):
        swap_u = ease_in_out(min(1.0, i / 12.0))
        sched.append({
            "wave": 6.0,
            "swap_u": swap_u,
            "phase": "1st FLIP @ L6!",
            "highlight_l6": True,
            "final": False,
        })

    # Phase 4: Smooth cascade sweep L6 -> L39 (78 frames = 5.85s)
    for i in range(1, 79):
        t = i / 78.0
        # Slight ease at start and end for silky motion
        w = 6.0 + 33.0 * (0.15 * ease_in_out(t) + 0.85 * t)
        sched.append({
            "wave": w,
            "swap_u": 1.0,
            "phase": "CASCADE DRIFT",
            "highlight_l6": False,
            "final": False,
        })

    # Phase 5: Final hold at L39 (34 frames = 2.55s)
    for i in range(34):
        sched.append({
            "wave": 39.0,
            "swap_u": 1.0,
            "phase": "CASCADE COMPLETE",
            "highlight_l6": False,
            "final": True,
        })

    return sched


def make_rounding_cascade(base_path: Path, root: Path, dpi: int = 125) -> None:
    data = load_trust_data(root)
    schedule = build_schedule()
    frame_ms = 75

    cyan_rgb = hex_to_rgb(CYAN)
    em_rgb = hex_to_rgb(EMERALD)
    am_rgb = hex_to_rgb(AMBER)
    co_rgb = hex_to_rgb(CORAL)
    red_rgb = hex_to_rgb(RED)
    muted_rgb = hex_to_rgb(MUTED)
    unvisited_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.95)

    fig = plt.figure(figsize=(12.0, 6.75), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    # Inset axes for Panel 3 synchronized line chart
    ax_c = fig.add_axes([0.706, 0.285, 0.248, 0.495], facecolor=CARD_INNER)

    layers = np.arange(40)
    s0_pct = data["s0_agr"] * 100.0
    s1_pct = data["s1_agr"] * 100.0
    fp8_pct = data["fp8_agr"] * 100.0

    # Vertical geometry for the 40-layer stacks in Panel 2
    stack_y_top = 0.735
    stack_y_bot = 0.172
    layer_step = (stack_y_top - stack_y_bot) / 39.0
    bar_h = layer_step * 0.74
    left_x0, left_w = 0.354, 0.122
    right_x0, right_w = 0.504, 0.122

    def layer_y(l_val: float) -> float:
        return stack_y_top - l_val * layer_step

    def add_dot(x: float, y: float, r_y: float, **kwargs) -> None:
        """Draw a visually true circle in 16:9 normalized axes coordinates."""
        ax.add_patch(Ellipse((x, y), width=r_y * 2.0 * (6.75 / 12.0), height=r_y * 2.0, **kwargs))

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
        # TOP HEADER BAND
        # =====================================================================
        ax.text(
            0.028, 0.962,
            "The Rounding Butterfly Effect: 40-Layer Routing Cascade",
            color=TEXT, fontsize=15.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.028, 0.910,
            "Real Qwen3.6-35B-A3B trust checks  •  Tiny ±1e-4 rounding nudges swap Top-8 experts and compound down depth",
            color=MUTED, fontsize=8.8, ha="left", va="top",
        )

        # Live Depth & Status Pill (top-right)
        badge_col = em_rgb if wave < 5.6 else (am_rgb if st["highlight_l6"] else co_rgb)
        ax.add_patch(FancyBboxPatch(
            (0.774, 0.900), 0.198, 0.058,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=(*badge_col, 0.12), edgecolor=(*badge_col, 0.85),
            linewidth=1.4, zorder=4,
        ))
        add_dot(0.790, 0.929, 0.0068, facecolor=badge_col, edgecolor="none", zorder=5)
        add_dot(0.790, 0.929, 0.0115 + 0.0025 * pulse, facecolor=(*badge_col, 0.28), edgecolor="none", zorder=4)
        ax.text(
            0.804, 0.940, f"DEPTH  L{cur_l:02d} / 39",
            color=TEXT, fontsize=8.6, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            0.804, 0.916, phase,
            color=badge_col, fontsize=7.4, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5,
        )

        # =====================================================================
        # PANEL 1 (LEFT): WHY A ±1e-4 ROUNDING NUDGE FLIPS AN EXPERT
        # =====================================================================
        p1_x, p1_y, p1_w, p1_h = 0.028, 0.072, 0.270, 0.796
        ax.add_patch(FancyBboxPatch(
            (p1_x, p1_y), p1_w, p1_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(0.044, 0.846, "1. WHY ±1e-4 FLIPS AN EXPERT", color=CYAN, fontsize=8.8, fontweight="bold", ha="left", va="top", zorder=3)
        ax.text(0.044, 0.818, "Hard Top-8 cutoff turns noise into discrete jumps", color=MUTED, fontsize=7.7, ha="left", va="top", zorder=3)

        # Sub-card A: Top-8 Router Cutoff
        ax.add_patch(FancyBboxPatch(
            (0.040, 0.456), 0.246, 0.340,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=CARD_INNER, edgecolor=EDGE, linewidth=0.9, zorder=2,
        ))
        ax.text(0.052, 0.781, "RANKED ROUTER LOGITS", color=MUTED, fontsize=7.0, fontfamily=MONO, fontweight="bold", ha="left", va="top", zorder=3)

        # Cutoff dashed line between #8 and #9
        cutoff_y = 0.584
        ax.plot([0.048, 0.278], [cutoff_y, cutoff_y], color=(*red_rgb, 0.85), linestyle="--", linewidth=1.25, zorder=4)
        ax.add_patch(FancyBboxPatch(
            (0.116, cutoff_y - 0.011), 0.104, 0.022,
            boxstyle="round,pad=0.001,rounding_size=0.005",
            facecolor=CARD_INNER, edgecolor=(*red_rgb, 0.8), linewidth=0.8, zorder=5,
        ))
        ax.text(0.168, cutoff_y, "TOP-8 CUTOFF", color=CORAL, fontsize=6.6, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=6)

        # Static rank labels on left
        rank_ys = [0.735, 0.684, 0.630, 0.538, 0.487]
        rank_txts = ["#6", "#7", "#8", "#9", "#10"]
        for ry, rtxt in zip(rank_ys, rank_txts):
            in_top8 = rtxt in ("#6", "#7", "#8")
            ax.text(
                0.056, ry, rtxt,
                color=TEXT if in_top8 else MUTED,
                fontsize=7.6, fontfamily=MONO, fontweight="bold" if in_top8 else "normal",
                ha="center", va="center", zorder=4,
            )

        # Animated expert bars (#8 and #9 swap across cutoff_y!)
        # Bars: (id_label, y_pos, width_frac, logit_val, color, edge_hi)
        y_e204 = rank_ys[2] + (rank_ys[3] - rank_ys[2]) * swap_u
        y_e087 = rank_ys[3] + (rank_ys[2] - rank_ys[3]) * swap_u
        val_e204 = 2.3501 - 0.0002 * swap_u
        val_e087 = 2.3500 + 0.0002 * swap_u

        col_e204 = lerp_rgb(em_rgb, muted_rgb, swap_u * 0.85)
        col_e087 = lerp_rgb(muted_rgb, am_rgb, swap_u)

        bars = [
            ("E41",  rank_ys[0], 0.96, 2.4180, em_rgb, False),
            ("E112", rank_ys[1], 0.87, 2.3910, em_rgb, False),
            ("E204", y_e204,     0.78 - 0.02 * swap_u, val_e204, col_e204, swap_u > 0.05),
            ("E087", y_e087,     0.76 + 0.03 * swap_u, val_e087, col_e087, swap_u > 0.05),
            ("E193", rank_ys[4], 0.60, 2.2840, (*muted_rgb,), False),
        ]

        bar_x0 = 0.074
        bar_max_w = 0.140
        for eid, by, wfrac, lval, bcol, is_swapping in bars:
            bw = bar_max_w * wfrac
            alpha_fill = 0.88 if by > cutoff_y else 0.35
            ax.add_patch(FancyBboxPatch(
                (bar_x0, by - 0.015), bw, 0.030,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor=(*bcol, alpha_fill),
                edgecolor=(*white_rgb, 0.90) if (is_swapping and by > cutoff_y) else (*bcol, 0.75),
                linewidth=1.2 if is_swapping else 0.6,
                zorder=4,
            ))
            ax.text(
                bar_x0 + 0.007, by, eid,
                color=BG if by > cutoff_y else TEXT,
                fontsize=7.2, fontfamily=MONO, fontweight="bold",
                ha="left", va="center", zorder=5,
            )
            ax.text(
                0.278, by, f"{lval:.4f}",
                color=AMBER if (is_swapping and by > cutoff_y) else (TEXT if by > cutoff_y else MUTED),
                fontsize=7.3, fontfamily=MONO, fontweight="bold" if is_swapping else "normal",
                ha="right", va="center", zorder=5,
            )

        # Nudge callout pill when swap is active (cleanly separated from title & bars)
        if swap_u > 0.05:
            ax.add_patch(FancyBboxPatch(
                (0.194, 0.761), 0.084, 0.024,
                boxstyle="round,pad=0.001,rounding_size=0.005",
                facecolor=(*am_rgb, 0.22), edgecolor=(*am_rgb, 0.95), linewidth=1.1, zorder=6,
            ))
            ax.text(0.236, 0.773, "±1e-4 SWAP!", color=AMBER, fontsize=6.8, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=7)

        # Sub-diagram B: Cascade Feedback Circuit
        ax.text(0.044, 0.436, "HOW ONE FLIP COMPOUNDS", color=MUTED, fontsize=7.3, fontfamily=MONO, fontweight="bold", ha="left", va="top", zorder=3)

        step_boxes = [
            (0.342, "1. Boundary Swap (#8 ↔ #9)", "FP8 quant or 256-tok GEMM", am_rgb),
            (0.236, "2. Different MLP Executed", "Completely different weights", co_rgb),
            (0.130, "3. Perturbed Hidden State", "Shifts next-layer router logits", red_rgb),
        ]
        bx0, bw_card, bh_card = 0.042, 0.220, 0.068
        for idx, (by0, title_s, sub_s, scol) in enumerate(step_boxes):
            active = swap_u > 0.2
            edge_a = 0.92 if active else 0.35
            fill_a = 0.14 if active else 0.05
            ax.add_patch(FancyBboxPatch(
                (bx0, by0), bw_card, bh_card,
                boxstyle="round,pad=0.002,rounding_size=0.009",
                facecolor=(*scol, fill_a), edgecolor=(*scol, edge_a),
                linewidth=1.3 if active else 0.8, zorder=3,
            ))
            ax.text(bx0 + 0.010, by0 + 0.045, title_s, color=TEXT if active else MUTED, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=4)
            ax.text(bx0 + 0.010, by0 + 0.019, sub_s, color=MUTED, fontsize=7.1, ha="left", va="center", zorder=4)

            # Connecting downward arrow between boxes
            if idx < 2:
                arr_x = bx0 + bw_card * 0.50
                y_start = by0 - 0.003
                y_end = step_boxes[idx + 1][0] + bh_card + 0.007
                ax.plot([arr_x, arr_x], [y_start, y_end], color=(*scol, 0.75 if active else 0.30), linewidth=1.6, zorder=3)
                ax.scatter([arr_x], [y_end], marker="v", s=24, color=(*scol, 0.90 if active else 0.35), zorder=4)
                if active:
                    tp = (frame_idx * 0.06 + idx * 0.4) % 1.0
                    py = y_start + tp * (y_end - y_start)
                    add_dot(arr_x, py, 0.0050, facecolor=white_rgb, edgecolor="none", zorder=6)

        # Return feedback wire on the right of the 3 boxes: Box 3 -> Box 1
        rx = 0.275
        y_bot_ret = 0.164
        y_top_ret = 0.376
        ret_col = co_rgb if swap_u > 0.2 else muted_rgb
        ax.plot([bx0 + bw_card + 0.002, rx, rx, bx0 + bw_card + 0.006], [y_bot_ret, y_bot_ret, y_top_ret, y_top_ret],
                color=(*ret_col, 0.72 if swap_u > 0.2 else 0.28), linewidth=1.4, zorder=3)
        ax.scatter([bx0 + bw_card + 0.006], [y_top_ret], marker="<", s=22, color=(*ret_col, 0.9 if swap_u > 0.2 else 0.35), zorder=4)
        if swap_u > 0.2:
            tp_ret = (frame_idx * 0.045) % 1.0
            py_ret = y_bot_ret + tp_ret * (y_top_ret - y_bot_ret)
            add_dot(rx, py_ret, 0.0065, facecolor=(*co_rgb, 0.35), edgecolor="none", zorder=5)
            add_dot(rx, py_ret, 0.0032, facecolor=white_rgb, edgecolor="none", zorder=6)
        ax.text(
            rx + 0.011, (y_bot_ret + y_top_ret) * 0.5, "×40 layers",
            color=CORAL if swap_u > 0.2 else MUTED,
            fontsize=6.9, fontfamily=MONO, fontweight="bold",
            ha="center", va="center", rotation=90, zorder=4,
        )

        # Bottom takeaway line inside Panel 1
        ax.text(
            0.163, 0.095,
            "1 rounded bit → nonlinear MLP jump",
            color=MUTED, fontsize=7.6, style="italic", ha="center", va="center", zorder=4,
        )

        # =====================================================================
        # PANEL 2 (CENTER): 40-LAYER TRANSFORMER CASCADE (L0 -> L39)
        # =====================================================================
        p2_x, p2_y, p2_w, p2_h = 0.314, 0.072, 0.328, 0.796
        ax.add_patch(FancyBboxPatch(
            (p2_x, p2_y), p2_w, p2_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(0.330, 0.846, "2. 40-LAYER CASCADE (L0 → L39)", color=CYAN, fontsize=8.8, fontweight="bold", ha="left", va="top", zorder=3)
        ax.text(0.330, 0.818, "Bar width & color = exact Top-8 agreement per layer", color=MUTED, fontsize=7.7, ha="left", va="top", zorder=3)

        # Column headers for the two parallel 40-layer stacks
        # Stack 1: Chunked Prefill (Sample 1)
        ax.add_patch(FancyBboxPatch(
            (left_x0, 0.754), left_w, 0.042,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*am_rgb, 0.14), edgecolor=(*am_rgb, 0.72), linewidth=1.0, zorder=3,
        ))
        ax.text(left_x0 + left_w / 2, 0.782, "CHUNKED PREFILL", color=AMBER, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(left_x0 + left_w / 2, 0.764, "256-tok (Sample 1)", color=MUTED, fontsize=6.6, fontfamily=MONO, ha="center", va="center", zorder=4)

        # Stack 2: FP8 vs bf16
        ax.add_patch(FancyBboxPatch(
            (right_x0, 0.754), right_w, 0.042,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*co_rgb, 0.14), edgecolor=(*co_rgb, 0.72), linewidth=1.0, zorder=3,
        ))
        ax.text(right_x0 + right_w / 2, 0.782, "FP8 vs. bf16", color=CORAL, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(right_x0 + right_w / 2, 0.764, "1,351 tokens", color=MUTED, fontsize=6.6, fontfamily=MONO, ha="center", va="center", zorder=4)

        # Subtle vertical spine between the two stacks
        spine_x = 0.490
        ax.plot([spine_x, spine_x], [stack_y_top + 0.005, stack_y_bot - 0.005], color=(*cyan_rgb, 0.18), linewidth=1.2, zorder=2)
        y_wave = layer_y(wave)
        ax.plot([spine_x, spine_x], [stack_y_top + 0.005, y_wave], color=(*cyan_rgb, 0.65), linewidth=1.8, zorder=3)

        # Draw all 40 layers for both stacks
        for l_idx in range(40):
            cy = layer_y(l_idx)
            visited = l_idx <= wave + 0.15
            near_wave = abs(l_idx - wave) < 1.1 and not is_final

            # Left depth axis ticks
            if l_idx in (0, 5, 10, 15, 20, 25, 30, 35, 39):
                ax.text(
                    left_x0 - 0.007, cy, f"L{l_idx}",
                    color=CYAN if near_wave else MUTED,
                    fontsize=6.8, fontfamily=MONO, fontweight="bold" if near_wave else "normal",
                    ha="right", va="center", zorder=4,
                )

            for sx0, sw, agr_arr in [
                (left_x0, left_w, data["s1_agr"]),
                (right_x0, right_w, data["fp8_agr"]),
            ]:
                agr = float(agr_arr[l_idx])
                # Background track (full width = 100%)
                ax.add_patch(FancyBboxPatch(
                    (sx0, cy - bar_h / 2), sw, bar_h,
                    boxstyle="round,pad=0.0,rounding_size=0.002",
                    facecolor=unvisited_rgb,
                    edgecolor=(*cyan_rgb, 0.45) if near_wave else EDGE,
                    linewidth=0.8 if near_wave else 0.35,
                    zorder=2,
                ))
                if visited:
                    col = agreement_color(agr)
                    if near_wave:
                        col = lerp_rgb(col, white_rgb, 0.30)
                    # Flipped portion tint on right side of bar
                    if agr < 0.999:
                        ax.add_patch(FancyBboxPatch(
                            (sx0 + sw * agr, cy - bar_h / 2), sw * (1.0 - agr), bar_h,
                            boxstyle="round,pad=0.0,rounding_size=0.0015",
                            facecolor=(*red_rgb, 0.20), edgecolor="none", zorder=3,
                        ))
                    # Exact-agreement filled bar
                    ax.add_patch(FancyBboxPatch(
                        (sx0, cy - bar_h / 2), sw * agr, bar_h,
                        boxstyle="round,pad=0.0,rounding_size=0.002",
                        facecolor=(*col, 0.92),
                        edgecolor=(*white_rgb, 0.65) if near_wave else "none",
                        linewidth=0.7 if near_wave else 0.0,
                        zorder=4,
                    ))

        # Highlight marker at L6 on Chunked stack once reached
        if wave >= 5.8:
            y_l6 = layer_y(6)
            add_dot(left_x0 + left_w + 0.007, y_l6, 0.0046, facecolor=AMBER, edgecolor=white_rgb, linewidth=0.6, zorder=7)
            if st["highlight_l6"]:
                ax.add_patch(FancyBboxPatch(
                    (left_x0 + 0.010, y_l6 - 0.016), 0.102, 0.032,
                    boxstyle="round,pad=0.001,rounding_size=0.006",
                    facecolor=BG, edgecolor=AMBER, linewidth=1.3, zorder=8,
                ))
                ax.text(
                    left_x0 + 0.061, y_l6, "L6: 1st FLIP (7 tok)",
                    color=AMBER, fontsize=6.7, fontfamily=MONO, fontweight="bold",
                    ha="center", va="center", zorder=9,
                )

        # Glowing forward-pass scanline sweeping across both stacks
        if not is_final:
            ax.plot([left_x0 - 0.005, right_x0 + right_w + 0.005], [y_wave, y_wave],
                    color=(*cyan_rgb, 0.22), linewidth=7.5, zorder=5)
            ax.plot([left_x0 - 0.005, right_x0 + right_w + 0.005], [y_wave, y_wave],
                    color=(*white_rgb, 0.92), linewidth=1.2, zorder=6)
            add_dot(spine_x, y_wave, 0.0085, facecolor=(*cyan_rgb, 0.35), edgecolor="none", zorder=6)
            add_dot(spine_x, y_wave, 0.0040, facecolor=white_rgb, edgecolor="none", zorder=7)

        # Bottom live telemetry readouts under the two stacks
        s1_cur = float(s1_pct[cur_l])
        fp8_cur = float(fp8_pct[cur_l])
        s1_col = agreement_color(data["s1_agr"][cur_l])
        fp8_col = agreement_color(data["fp8_agr"][cur_l])

        # Left telemetry box (Chunked Sample 1)
        ax.add_patch(FancyBboxPatch(
            (0.328, 0.086), 0.148, 0.066,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=CARD_INNER, edgecolor=(*s1_col, 0.72), linewidth=1.1, zorder=3,
        ))
        ax.text(
            0.402, 0.132,
            f"L{cur_l:02d}: {s1_cur:5.1f}%",
            color=s1_col, fontsize=9.6, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=4,
        )
        ax.text(
            0.402, 0.103,
            f"All: {data['s1_overall']*100:.1f}% • J={data['s1_jaccard']:.3f}",
            color=MUTED, fontsize=6.8, fontfamily=MONO, ha="center", va="center", zorder=4,
        )

        # Right telemetry box (FP8 vs bf16)
        ax.add_patch(FancyBboxPatch(
            (0.484, 0.086), 0.144, 0.066,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=CARD_INNER, edgecolor=(*fp8_col, 0.72), linewidth=1.1, zorder=3,
        ))
        ax.text(
            0.556, 0.132,
            f"L{cur_l:02d}: {fp8_cur:5.1f}%",
            color=fp8_col, fontsize=9.6, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=4,
        )
        ax.text(
            0.556, 0.103,
            f"All: {data['fp8_overall']*100:.1f}% • J={data['fp8_jaccard']:.3f}",
            color=MUTED, fontsize=6.8, fontfamily=MONO, ha="center", va="center", zorder=4,
        )

        # =====================================================================
        # PANEL 3 (RIGHT): LIVE EXACT TOP-8 AGREEMENT vs. DEPTH
        # =====================================================================
        p3_x, p3_y, p3_w, p3_h = 0.658, 0.072, 0.314, 0.796
        ax.add_patch(FancyBboxPatch(
            (p3_x, p3_y), p3_w, p3_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(0.674, 0.846, "3. EXACT AGREEMENT vs. DEPTH", color=CYAN, fontsize=8.8, fontweight="bold", ha="left", va="top", zorder=3)
        ax.text(0.674, 0.818, "All three trust checks vs. 99% pre-reg bar", color=MUTED, fontsize=7.7, ha="left", va="top", zorder=3)

        # Bottom summary scorecard inside Panel 3
        score_rows = [
            (0.184, "Chunked S0 (294 tok)", f"{data['s0_overall']*100:.1f}%", f"J={data['s0_jaccard']:.3f}", "PASS", em_rgb),
            (0.140, "Chunked S1 (283 tok)", f"{data['s1_overall']*100:.1f}%", f"J={data['s1_jaccard']:.3f}", "FAIL", am_rgb),
            (0.096, "FP8 vs bf16 (1351t)",  f"{data['fp8_overall']*100:.1f}%", f"J={data['fp8_jaccard']:.3f}", "FAIL", co_rgb),
        ]
        for ry, name_s, pct_s, jac_s, status_s, rcol in score_rows:
            ax.add_patch(FancyBboxPatch(
                (0.670, ry - 0.016), 0.290, 0.034,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=CARD_INNER, edgecolor=(*rcol, 0.50), linewidth=0.9, zorder=3,
            ))
            add_dot(0.681, ry + 0.001, 0.0050, facecolor=rcol, edgecolor="none", zorder=4)
            ax.text(0.691, ry + 0.001, name_s, color=TEXT, fontsize=7.1, ha="left", va="center", zorder=4)
            ax.text(0.858, ry + 0.001, pct_s, color=rcol, fontsize=7.5, fontfamily=MONO, fontweight="bold", ha="right", va="center", zorder=4)
            ax.text(0.909, ry + 0.001, jac_s, color=MUTED, fontsize=6.7, fontfamily=MONO, ha="right", va="center", zorder=4)
            st_col = em_rgb if status_s == "PASS" else red_rgb
            ax.add_patch(FancyBboxPatch(
                (0.916, ry - 0.010), 0.038, 0.022,
                boxstyle="round,pad=0.001,rounding_size=0.004",
                facecolor=(*st_col, 0.20), edgecolor=(*st_col, 0.85), linewidth=0.7, zorder=4,
            ))
            ax.text(0.935, ry + 0.001, status_s, color=st_col, fontsize=6.4, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)

        # --- Draw synchronized inset line chart ---
        ax_c.clear()
        ax_c.set_facecolor(CARD_INNER)
        ax_c.set_xlim(-0.5, 39.8)
        ax_c.set_ylim(50.0, 105.5)
        ax_c.grid(True, color=EDGE, linewidth=0.6, alpha=0.75)
        for sp in ("top", "right"):
            ax_c.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax_c.spines[sp].set_color(EDGE)
            ax_c.spines[sp].set_linewidth(0.9)
        ax_c.tick_params(colors=MUTED, labelsize=7.2, length=3)
        ax_c.set_xticks([0, 10, 20, 30, 39])
        ax_c.set_xticklabels(["L0", "L10", "L20", "L30", "L39"], fontfamily=MONO)
        ax_c.set_yticks([55, 65, 75, 85, 95, 100])
        ax_c.set_yticklabels(["55%", "65%", "75%", "85%", "95%", "100%"], fontfamily=MONO)
        ax_c.set_xlabel("Transformer Layer Depth", color=MUTED, fontsize=7.6, labelpad=4)

        # Pre-registered 99% threshold dashed line
        ax_c.axhline(99.0, color=TEXT, linestyle="--", linewidth=1.1, alpha=0.65, zorder=2)
        ax_c.text(
            0.5, 102.2, "99% pre-reg threshold ↓",
            color=TEXT, fontsize=6.7, fontfamily=MONO, alpha=0.82, ha="left", va="center", zorder=3,
        )

        # Ghosted full curves in background for subtle context
        ax_c.plot(layers, s0_pct, color=EMERALD, linewidth=0.9, alpha=0.14, zorder=2)
        ax_c.plot(layers, s1_pct, color=AMBER, linewidth=0.9, alpha=0.14, zorder=2)
        ax_c.plot(layers, fp8_pct, color=CORAL, linewidth=0.9, alpha=0.14, zorder=2)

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

        # Vertical glowing scanline at current depth
        ax_c.axvline(wave, color=CYAN, linewidth=1.2, alpha=0.55, zorder=3)

        # Shaded glow under FP8 curve to emphasize compounding gap
        ax_c.fill_between(xs_live, 50.0, y_fp8_live, color=CORAL, alpha=0.09, zorder=2)

        # Live drawn lines
        ax_c.plot(xs_live, y_s0_live, color=EMERALD, linewidth=2.1, zorder=4)
        ax_c.plot(xs_live, y_s1_live, color=AMBER, linewidth=2.1, zorder=5)
        ax_c.plot(xs_live, y_fp8_live, color=CORAL, linewidth=2.3, zorder=6)

        # Glowing live tip dots
        for y_tip, col_tip in [
            (y_s0_live[-1], EMERALD),
            (y_s1_live[-1], AMBER),
            (y_fp8_live[-1], CORAL),
        ]:
            ax_c.scatter([xs_live[-1]], [y_tip], s=58, color=col_tip, alpha=0.30, edgecolors="none", zorder=7)
            ax_c.scatter([xs_live[-1]], [y_tip], s=22, color=col_tip, edgecolors=TEXT, linewidths=0.7, zorder=8)

        # Clean endpoint value annotations when near/at end
        if wave >= 34.0:
            ax_c.text(38.8, 101.2, "97.3%", color=EMERALD, fontsize=6.9, fontfamily=MONO, fontweight="bold", ha="right", va="bottom", zorder=9)
            ax_c.text(38.8, 72.8, "76.0%", color=AMBER, fontsize=6.9, fontfamily=MONO, fontweight="bold", ha="right", va="top", zorder=9)
            ax_c.text(38.8, 51.8, "56.7%", color=CORAL, fontsize=6.9, fontfamily=MONO, fontweight="bold", ha="right", va="bottom", zorder=9)

        # Annotate L0 FP8 drop early (cleanly to the right of the curve)
        ax_c.text(2.4, 88.8, "L0: 89.3%", color=CORAL, fontsize=6.7, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=9)

        # =====================================================================
        # FOOTER BAR
        # =====================================================================
        # Compact color key on bottom-left
        key_items = [
            (0.032, em_rgb, "100% Exact"),
            (0.132, am_rgb, "~85% Drift"),
            (0.228, red_rgb, "≤60% Heavy Cascade"),
        ]
        for kx, kcol, ktxt in key_items:
            ax.add_patch(FancyBboxPatch(
                (kx, 0.028), 0.012, 0.015,
                boxstyle="round,pad=0.0,rounding_size=0.003",
                facecolor=kcol, edgecolor="none", zorder=3,
            ))
            ax.text(kx + 0.017, 0.0355, ktxt, color=MUTED, fontsize=7.6, ha="left", va="center", zorder=3)

        ax.text(
            0.970, 0.0355,
            "Exact Top-8 agreement drops sharply with depth, yet Jaccard stays ≥0.89 (mostly 1-of-8 boundary flips)",
            color=MUTED, fontsize=7.8, ha="right", va="center", zorder=3,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/gifs/rounding_cascade")
    ap.add_argument("--dpi", type=int, default=125)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    make_rounding_cascade(root / args.out, root=root, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
