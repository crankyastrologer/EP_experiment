"""Blog-native (8.0 x 5.4 in, 3:2) animation: The Noise Floor Illusion.

Designed for 691 px blog column and X/LinkedIn feeds:
- 960 x 648 px output (8.0 x 5.4 in @ 120 dpi), WebP quality=80
- All typography >= 9.0 pt so every label is effortless to read at 691 px
- Real Layer-20 routing traces from traces/text_chat (256 experts, 8 GPUs)
  vs. uniform random top-8 routing as batch size T scales from 1 to 100k.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np
from PIL import Image

from moe_ep.trace_io import load_trace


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

EMERALD = "#34D399"
CYAN = "#38BDF8"
AMBER = "#FBBF24"
CORAL = "#F43F5E"


def ease_in_out(t: float) -> float:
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


def cubic_bezier(p0, p1, p2, p3, ts: np.ndarray) -> np.ndarray:
    t = ts[:, None]
    omt = 1.0 - t
    return (
        (omt ** 3) * p0
        + 3.0 * (omt ** 2) * t * p1
        + 3.0 * omt * (t ** 2) * p2
        + (t ** 3) * p3
    )


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def save_webp(
    frames: list[Image.Image],
    path: Path,
    durations_ms: list[int],
    quality: int = 80,
) -> None:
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
    print(
        f"wrote {path} ({len(frames)} frames, "
        f"{frames[0].width}x{frames[0].height}, {path.stat().st_size / 1024:.0f} KB)"
    )


def load_batch_stops(layer: int = 20) -> list[dict]:
    """Compute real Layer-20 text_chat vs. uniform random top-8 loads at 5 batch stops."""
    tr = load_trace("traces/text_chat")
    e_layer = tr["expert_ids"][:, layer, :]  # (N, 8)
    rng = np.random.default_rng(0)

    stop_specs = [
        {
            "T": 1,
            "pill": "T=1",
            "callout_title": "B=1 Decode: 76% of excess imbalance is pure noise",
            "callout_body": "Even a perfect uniform router hits 3.00× GPU / 32× expert — both sides look ragged.",
            "callout_accent": AMBER,
        },
        {
            "T": 8,
            "pill": "T=8",
            "callout_title": "Small Batch (T=8): Random noise floor still dominates",
            "callout_body": "64 expert hits across 256 experts — sampling variance still masks structural skew.",
            "callout_accent": AMBER,
        },
        {
            "T": 128,
            "pill": "T=128",
            "callout_title": "Divergence (T=128): Uniform null cools fast; Qwen3.6 stays hot",
            "callout_body": "Random GPU load settles to 1.11× while real routing stays locked on hot GPUs (1.88×).",
            "callout_accent": CYAN,
        },
        {
            "T": 2048,
            "pill": "T=2k",
            "callout_title": "Prefill Scale (T=2k): Random floor nearly vanishes",
            "callout_body": "Uniform flattens to 1.45× expert (1.02× GPU); Qwen3.6 remains fiercely skewed (12.69×).",
            "callout_accent": CYAN,
        },
        {
            "T": 100000,
            "pill": "T=100k",
            "callout_title": "Asymptotic Truth (T=100k): 1.04× Uniform vs 6.30× Qwen3.6",
            "callout_body": "Noise vanishes (1.04× / 1.00× flat emerald); real skew stays 7.33× L20 (6.30× median).",
            "callout_accent": CORAL,
        },
    ]

    stops = []
    for sp in stop_specs:
        T = sp["T"]
        r_slice = e_layer[:T]
        r_exp = np.bincount(r_slice.ravel(), minlength=256).astype(float)
        r_exp_norm = r_exp / max(r_exp.mean(), 1e-9)
        r_gpu = r_exp.reshape(8, 32).sum(axis=1)
        r_gpu_norm = r_gpu / max(r_gpu.mean(), 1e-9)

        if T <= 2048:
            u_exp = np.zeros(256, dtype=float)
            for _ in range(T):
                u_exp[rng.choice(256, size=8, replace=False)] += 1.0
        else:
            u_exp = rng.multinomial(T * 8, np.full(256, 1.0 / 256.0)).astype(float)
        u_exp_norm = u_exp / max(u_exp.mean(), 1e-9)
        u_gpu = u_exp.reshape(8, 32).sum(axis=1)
        u_gpu_norm = u_gpu / max(u_gpu.mean(), 1e-9)

        stops.append({
            **sp,
            "u_gpu_norm": u_gpu_norm,
            "u_exp_skew": float(u_exp_norm.max()),
            "u_gpu_imb": float(u_gpu_norm.max()),
            "r_gpu_norm": r_gpu_norm,
            "r_exp_skew": float(r_exp_norm.max()),
            "r_gpu_imb": float(r_gpu_norm.max()),
        })
    return stops


def draw_router_card(
    ax,
    *,
    panel_x0: float,
    panel_x1: float,
    panel_y0: float,
    panel_y1: float,
    title: str,
    router_label: str,
    router_sub: str,
    gpu_norm: np.ndarray,
    gpu_imb: float,
    exp_skew: float,
    is_real: bool,
    t_log_progress: float,
    frame_idx: int,
    ts_curve: np.ndarray,
) -> None:
    """Draw one side of the blog-native comparison card."""
    emerald_rgb = hex_to_rgb(EMERALD)
    cyan_rgb = hex_to_rgb(CYAN)
    amber_rgb = hex_to_rgb(AMBER)
    coral_rgb = hex_to_rgb(CORAL)
    edge_rgb = hex_to_rgb(EDGE)
    muted_rgb = hex_to_rgb(MUTED)
    white_rgb = (1.0, 0.98, 0.94)

    panel_w = panel_x1 - panel_x0
    panel_cx = (panel_x0 + panel_x1) * 0.5

    if not is_real:
        flatness = float(np.clip((t_log_progress - 0.15) / 0.65, 0.0, 1.0))
        base_rgb = lerp_rgb(cyan_rgb, emerald_rgb, flatness)
        hot_rgb = lerp_rgb(amber_rgb, emerald_rgb, flatness * 0.85)
        border_rgb = lerp_rgb(edge_rgb, emerald_rgb, 0.28 + 0.42 * flatness)
        metric_col = emerald_rgb if exp_skew < 1.6 else amber_rgb
    else:
        base_rgb = cyan_rgb
        hot_rgb = coral_rgb
        border_rgb = lerp_rgb(edge_rgb, coral_rgb, 0.55)
        metric_col = coral_rgb

    # Outer Card
    ax.add_patch(FancyBboxPatch(
        (panel_x0, panel_y0), panel_w, panel_y1 - panel_y0,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=CARD, edgecolor=(*border_rgb, 0.85), linewidth=1.6, zorder=1,
    ))

    # Card Header
    hdr_y = panel_y1 - 0.032
    ax.text(
        panel_cx, hdr_y, title,
        color=TEXT, fontsize=10.8, fontweight="bold",
        ha="center", va="center", zorder=5,
    )

    # Bar / GPU column coordinates (leave clean left margin for "1.0x" label)
    inner_x0 = panel_x0 + 0.056
    inner_x1 = panel_x1 - 0.018
    bar_cx = (inner_x0 + inner_x1) * 0.5
    gpu_gap = 0.007
    gpu_w = ((inner_x1 - inner_x0) - 7 * gpu_gap) / 8.0

    # Compact Router Hub centered over the 8 GPUs
    router_y = panel_y1 - 0.104
    router_w, router_h = 0.250, 0.072
    pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.16 + (1.2 if is_real else 0.0))
    hub_col = coral_rgb if is_real else base_rgb

    ax.add_patch(FancyBboxPatch(
        (bar_cx - router_w * 0.5 - 0.006, router_y - router_h * 0.5 - 0.005),
        router_w + 0.012, router_h + 0.010,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=(*hub_col, 0.09 + 0.05 * pulse), edgecolor="none", zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (bar_cx - router_w * 0.5, router_y - router_h * 0.5),
        router_w, router_h,
        boxstyle="round,pad=0.002,rounding_size=0.011",
        facecolor=CARD_INNER, edgecolor=(*hub_col, 0.92), linewidth=1.8, zorder=5,
    ))
    ax.text(
        bar_cx, router_y + 0.014, router_label,
        color=TEXT, fontsize=9.5, fontweight="bold",
        ha="center", va="center", zorder=6,
    )
    ax.text(
        bar_cx, router_y - 0.015, router_sub,
        color=hub_col, fontsize=9.0, fontfamily=MONO, fontweight="bold",
        ha="center", va="center", zorder=6,
    )

    # Vertical positions for GPU ports & load bars
    port_y = panel_y1 - 0.232
    port_h = 0.036
    bar_top_y = port_y - 0.044
    bar_base_y = panel_y0 + 0.140
    bar_max_h = bar_top_y - bar_base_y  # corresponds to 3.0x
    bar_ref_y = bar_base_y + (1.0 / 3.0) * bar_max_h  # exact 1.0x reference

    # Baseline + 1.0x dashed reference line
    ax.plot(
        [inner_x0 - 0.004, inner_x1 + 0.004], [bar_base_y, bar_base_y],
        color=(*edge_rgb, 0.90), linewidth=1.1, zorder=2,
    )
    ax.plot(
        [inner_x0 - 0.004, inner_x1 + 0.004], [bar_ref_y, bar_ref_y],
        color=(*muted_rgb, 0.65), linestyle="--", linewidth=1.1, zorder=2,
    )
    ax.text(
        inner_x0 - 0.008, bar_ref_y, "1.0×",
        color=MUTED, fontsize=9.0, fontfamily=MONO, fontweight="bold",
        ha="right", va="center", zorder=5,
    )

    r_out_y = router_y - router_h * 0.5 - 0.002

    for g in range(8):
        gx0 = inner_x0 + g * (gpu_w + gpu_gap)
        gcx = gx0 + gpu_w * 0.5
        g_load = float(gpu_norm[g])

        is_hot_gpu = g_load > 1.13
        is_zero_gpu = g_load < 0.08
        if is_zero_gpu:
            trunk_col = edge_rgb
        elif is_hot_gpu:
            trunk_col = hot_rgb
        else:
            trunk_col = base_rgb

        # Bezier trunk from Router bottom -> GPU port pill top
        dep_x = bar_cx + (g - 3.5) * 0.024
        p0 = np.array([dep_x, r_out_y])
        p1 = np.array([dep_x, r_out_y - 0.036])
        p2 = np.array([gcx, port_y + port_h * 0.5 + 0.038])
        p3 = np.array([gcx, port_y + port_h * 0.5 + 0.002])
        pts = cubic_bezier(p0, p1, p2, p3, ts_curve)

        g_str = float(np.clip(g_load / 1.8, 0.08, 1.0))
        if is_zero_gpu:
            ax.plot(pts[:, 0], pts[:, 1], color=(*edge_rgb, 0.50), linewidth=1.0, zorder=2)
        else:
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=(*trunk_col, 0.16 + 0.22 * g_str),
                linewidth=1.8 + 3.6 * g_str, zorder=2,
            )
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=(*trunk_col, 0.52 + 0.44 * g_str),
                linewidth=0.95 + 1.20 * g_str, zorder=3,
            )

            n_packets = 2 if (is_hot_gpu or g_load > 1.4) else 1
            speed = 0.022 + 0.008 * g_str
            for k in range(n_packets):
                tp = (frame_idx * speed + g * 0.137 + k * 0.5) % 1.0
                pos = cubic_bezier(p0, p1, p2, p3, np.array([tp]))[0]
                ax.add_patch(Circle(pos, 0.0064, facecolor=(*trunk_col, 0.36), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos, 0.0030, facecolor=white_rgb, edgecolor="none", zorder=7))

        # GPU Port Pill (G0..G7)
        ax.add_patch(FancyBboxPatch(
            (gx0, port_y - port_h * 0.5), gpu_w, port_h,
            boxstyle="round,pad=0.001,rounding_size=0.006",
            facecolor=(*trunk_col, 0.26 if not is_zero_gpu else 0.12),
            edgecolor=(*trunk_col, 0.94 if not is_zero_gpu else 0.45),
            linewidth=1.5 if is_hot_gpu else 0.95, zorder=5,
        ))
        ax.text(
            gcx, port_y, f"G{g}",
            color=TEXT if not is_zero_gpu else MUTED,
            fontsize=9.0, fontweight="bold",
            ha="center", va="center", zorder=6,
        )

        # Vertical guide / feeder line from GPU port down to bar top
        bar_h = min(bar_max_h, max(0.006, (g_load / 3.0) * bar_max_h))
        bar_y_top = bar_base_y + bar_h
        ax.plot(
            [gcx, gcx], [port_y - port_h * 0.5 - 0.002, bar_y_top],
            color=(*trunk_col, 0.42 if not is_zero_gpu else 0.22),
            linestyle=":" if is_zero_gpu else "-",
            linewidth=1.2 if is_hot_gpu else 0.95,
            zorder=2,
        )

        # GPU Load Bar
        bar_col = hot_rgb if is_hot_gpu else (base_rgb if not is_zero_gpu else edge_rgb)
        ax.add_patch(FancyBboxPatch(
            (gx0 + 0.003, bar_base_y), gpu_w - 0.006, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=(*bar_col, 0.92 if not is_zero_gpu else 0.40),
            edgecolor=(*white_rgb, 0.65) if is_hot_gpu else "none",
            linewidth=0.8 if is_hot_gpu else 0.0,
            zorder=3,
        ))

    # Big Bold max/mean Callout Box at bottom of card
    box_x0 = panel_x0 + 0.018
    box_x1 = panel_x1 - 0.018
    box_y0 = panel_y0 + 0.016
    box_h = 0.106
    ax.add_patch(FancyBboxPatch(
        (box_x0, box_y0), box_x1 - box_x0, box_h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=CARD_INNER, edgecolor=(*border_rgb, 0.65), linewidth=1.1, zorder=3,
    ))
    mid_x = (box_x0 + box_x1) * 0.5
    ax.plot(
        [mid_x, mid_x], [box_y0 + 0.016, box_y0 + box_h - 0.016],
        color=EDGE, linewidth=1.1, zorder=4,
    )

    left_cx = (box_x0 + mid_x) * 0.5
    right_cx = (mid_x + box_x1) * 0.5

    ax.text(
        left_cx, box_y0 + box_h - 0.026, "GPU max/mean",
        color=MUTED, fontsize=9.2, fontweight="bold",
        ha="center", va="center", zorder=5,
    )
    ax.text(
        left_cx, box_y0 + 0.034, f"{gpu_imb:.2f}×",
        color=metric_col, fontsize=12.8, fontfamily=MONO, fontweight="bold",
        ha="center", va="center", zorder=5,
    )

    ax.text(
        right_cx, box_y0 + box_h - 0.026, "Expert max/mean",
        color=MUTED, fontsize=9.2, fontweight="bold",
        ha="center", va="center", zorder=5,
    )
    ax.text(
        right_cx, box_y0 + 0.034, f"{exp_skew:.2f}×",
        color=TEXT if not is_real else metric_col,
        fontsize=12.8, fontfamily=MONO, fontweight="bold",
        ha="center", va="center", zorder=5,
    )


def make_noise_floor_blog(out_path: Path, dpi: int = 120) -> None:
    stops = load_batch_stops(layer=20)
    n_stops = len(stops)

    # 188 frames @ 85 ms/frame (~16.0 s total loop)
    frame_ms = 85
    hold_counts = [30, 28, 30, 28, 36]
    trans_frames = 9

    schedule: list[tuple[int, int, float]] = []
    for s in range(n_stops):
        for _ in range(hold_counts[s]):
            schedule.append((s, s, 0.0))
        if s < n_stops - 1:
            for f in range(1, trans_frames + 1):
                schedule.append((s, s + 1, ease_in_out(f / trans_frames)))

    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    ts_curve = np.linspace(0.0, 1.0, 36)
    cyan_rgb = hex_to_rgb(CYAN)
    edge_rgb = hex_to_rgb(EDGE)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for frame_idx, (s0, s1, u) in enumerate(schedule):
        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_facecolor(BG)
        ax.axis("off")

        st0, st1 = stops[s0], stops[s1]
        cur = st0 if u < 0.5 else st1
        active_idx = s0 if u < 0.5 else s1

        u_gpu_norm = (1.0 - u) * st0["u_gpu_norm"] + u * st1["u_gpu_norm"]
        r_gpu_norm = (1.0 - u) * st0["r_gpu_norm"] + u * st1["r_gpu_norm"]
        u_exp_skew = (1.0 - u) * st0["u_exp_skew"] + u * st1["u_exp_skew"]
        u_gpu_imb = (1.0 - u) * st0["u_gpu_imb"] + u * st1["u_gpu_imb"]
        r_exp_skew = (1.0 - u) * st0["r_exp_skew"] + u * st1["r_exp_skew"]
        r_gpu_imb = (1.0 - u) * st0["r_gpu_imb"] + u * st1["r_gpu_imb"]

        log_t0 = np.log10(st0["T"]) / 5.0
        log_t1 = np.log10(st1["T"]) / 5.0
        t_log_prog = (1.0 - u) * log_t0 + u * log_t1

        # --- Header ---
        ax.text(
            0.030, 0.964,
            "The Noise Floor Illusion: Random vs. Real Skew",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.906,
            "Qwen3.6-35B-A3B (Chat, L20, EP8) vs. Uniform Top-8 as batch size T scales",
            color=MUTED, fontsize=9.8, ha="left", va="top",
        )

        # --- Full-Width Top Stepper Tabs (T=1 | T=8 | T=128 | T=2k | T=100k) ---
        tab_x0, tab_x1 = 0.030, 0.970
        tab_gap = 0.014
        tab_w = (tab_x1 - tab_x0 - 4 * tab_gap) / 5.0
        tab_y = 0.830
        tab_h = 0.052

        # Progress rail behind opaque tab pills
        rail_x0 = tab_x0 + tab_w * 0.5
        rail_x1 = tab_x1 - tab_w * 0.5
        ax.plot([rail_x0, rail_x1], [tab_y, tab_y], color=EDGE, linewidth=2.4, zorder=2)
        prog_x = rail_x0 + ((s0 + u * (s1 - s0)) / (n_stops - 1)) * (rail_x1 - rail_x0)
        ax.plot([rail_x0, prog_x], [tab_y, tab_y], color=CYAN, linewidth=2.8, zorder=3)

        for idx, st in enumerate(stops):
            tx = tab_x0 + idx * (tab_w + tab_gap)
            is_act = idx == active_idx
            is_past = idx < active_idx
            pc = hex_to_rgb(st["callout_accent"]) if is_act else (cyan_rgb if is_past else edge_rgb)

            ax.add_patch(FancyBboxPatch(
                (tx, tab_y - tab_h * 0.5), tab_w, tab_h,
                boxstyle="round,pad=0.002,rounding_size=0.010",
                facecolor=CARD, edgecolor="none", linewidth=0.0, zorder=4,
            ))
            ax.add_patch(FancyBboxPatch(
                (tx, tab_y - tab_h * 0.5), tab_w, tab_h,
                boxstyle="round,pad=0.002,rounding_size=0.010",
                facecolor=(*pc, 0.24) if is_act else "none",
                edgecolor=(*pc, 0.95) if is_act else ((*cyan_rgb, 0.55) if is_past else EDGE),
                linewidth=1.8 if is_act else 0.95, zorder=5,
            ))
            ax.text(
                tx + tab_w * 0.5, tab_y, st["pill"],
                color=TEXT if (is_act or is_past) else MUTED,
                fontsize=9.5, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=6,
            )

        # --- Two Clean Side-by-Side Cards ---
        panel_y0, panel_y1 = 0.146, 0.782
        draw_router_card(
            ax,
            panel_x0=0.030, panel_x1=0.488,
            panel_y0=panel_y0, panel_y1=panel_y1,
            title="Uniform Random Router (Null)",
            router_label="UNIFORM ROUTER",
            router_sub="Uniform Top-8 / 256",
            gpu_norm=u_gpu_norm,
            gpu_imb=u_gpu_imb,
            exp_skew=u_exp_skew,
            is_real=False,
            t_log_progress=t_log_prog,
            frame_idx=frame_idx,
            ts_curve=ts_curve,
        )
        draw_router_card(
            ax,
            panel_x0=0.512, panel_x1=0.970,
            panel_y0=panel_y0, panel_y1=panel_y1,
            title="Real Qwen3.6 Router (Chat)",
            router_label="QWEN3.6 ROUTER",
            router_sub="Softmax Top-8 / 256",
            gpu_norm=r_gpu_norm,
            gpu_imb=r_gpu_imb,
            exp_skew=r_exp_skew,
            is_real=True,
            t_log_progress=t_log_prog,
            frame_idx=frame_idx,
            ts_curve=ts_curve,
        )

        # --- Full-Width Bottom Takeaway Strip ---
        ca_rgb = hex_to_rgb(cur["callout_accent"])
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.022), 0.940, 0.100,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*ca_rgb, 0.85), linewidth=1.6, zorder=4,
        ))
        ax.text(
            0.500, 0.091, cur["callout_title"],
            color=ca_rgb, fontsize=11.0, fontweight="bold",
            ha="center", va="center", zorder=5,
        )
        ax.text(
            0.500, 0.049, cur["callout_body"],
            color=TEXT, fontsize=9.6,
            ha="center", va="center", zorder=5,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/blog/noise_floor.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    make_noise_floor_blog(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
