"""Generate Animation 1A ("The Noise Floor Illusion") for Part 1 §1 of EP_experiment.

Split-screen architectural comparison using real Layer-20 routing traces from
traces/text_chat (256 experts, 8 GPUs, linear placement) vs. uniform random
top-8 routing (np.random.default_rng(0)) as batch size T sweeps:
    T = 1 (decode B=1) -> T = 8 -> T = 128 -> T = 2,048 -> T = 100,000

Outputs both WebP and GIF in results/figures/gifs/noise_floor.{webp,gif}.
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
COLD_TILE = "#131C2E"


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


def load_batch_stops(layer: int = 20) -> list[dict]:
    """Compute real Layer-20 text_chat vs. uniform random top-8 loads at 5 batch stops."""
    tr = load_trace("traces/text_chat")
    e_layer = tr["expert_ids"][:, layer, :]  # (N, 8)
    rng = np.random.default_rng(0)

    stop_specs = [
        {
            "T": 1,
            "pill": "T = 1 (B=1)",
            "callout_title": 'B=1 DECODE: 76% OF EXCESS IMBALANCE IS PURE NOISE',
            "callout_body": 'Even a perfect uniform router drops "8 balls in 8 buckets" — both sides look ragged.',
            "callout_accent": AMBER,
        },
        {
            "T": 8,
            "pill": "T = 8",
            "callout_title": "SMALL BATCH (T = 8): NOISE FLOOR STILL DOMINATES",
            "callout_body": "64 expert hits across 256 experts — random variance still masks true structural skew.",
            "callout_accent": AMBER,
        },
        {
            "T": 128,
            "pill": "T = 128",
            "callout_title": "DIVERGENCE BEGINS: RANDOM NOISE DROPS FAST",
            "callout_body": "Uniform null cools toward 1.0× while Qwen3.6's hot experts stay locked on hot GPUs.",
            "callout_accent": CYAN,
        },
        {
            "T": 2048,
            "pill": "T = 2,048",
            "callout_title": "PREFILL SCALE: RANDOM FLOOR ALMOST VANISHES",
            "callout_body": "Uniform experts flatten to 1.45× (GPU 1.02×); real Qwen3.6 remains fiercely skewed.",
            "callout_accent": CYAN,
        },
        {
            "T": 100000,
            "pill": "T = 100,000",
            "callout_title": "ASYMPTOTIC TRUTH: NOISE GONE, REAL SKEW REMAINS",
            "callout_body": "Uniform hits 1.04× / 1.00× flat emerald; Qwen3.6 stays 7.33× L20 (6.30× median).",
            "callout_accent": CORAL,
        },
    ]

    stops = []
    for sp in stop_specs:
        T = sp["T"]
        # Real slice from traces/text_chat Layer 20
        r_slice = e_layer[:T]
        r_exp = np.bincount(r_slice.ravel(), minlength=256).astype(float)
        r_exp_norm = r_exp / max(r_exp.mean(), 1e-9)
        r_gpu = r_exp.reshape(8, 32).sum(axis=1)
        r_gpu_norm = r_gpu / max(r_gpu.mean(), 1e-9)

        # Uniform random top-8 without replacement per token (multinomial for T=100k)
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
            "u_exp_norm": u_exp_norm,
            "u_gpu_norm": u_gpu_norm,
            "u_exp_skew": float(u_exp_norm.max()),
            "u_gpu_imb": float(u_gpu_norm.max()),
            "r_exp_norm": r_exp_norm,
            "r_gpu_norm": r_gpu_norm,
            "r_exp_skew": float(r_exp_norm.max()),
            "r_gpu_imb": float(r_gpu_norm.max()),
        })
    return stops


def draw_router_side(
    ax,
    *,
    panel_x0: float,
    panel_x1: float,
    panel_y0: float,
    panel_y1: float,
    title: str,
    badge: str,
    router_sub: str,
    exp_norm: np.ndarray,
    gpu_norm: np.ndarray,
    is_real: bool,
    t_log_progress: float,
    frame_idx: int,
    ts_curve: np.ndarray,
) -> None:
    """Draw one half of the split-screen architectural circuit."""
    cold_rgb = hex_to_rgb(COLD_TILE)
    emerald_rgb = hex_to_rgb(EMERALD)
    cyan_rgb = hex_to_rgb(CYAN)
    amber_rgb = hex_to_rgb(AMBER)
    coral_rgb = hex_to_rgb(CORAL)
    white_rgb = (1.0, 0.98, 0.94)

    panel_w = panel_x1 - panel_x0
    panel_cx = (panel_x0 + panel_x1) * 0.5

    # Determine accent color based on side & flatness
    gpu_imb = float(gpu_norm.max())
    exp_skew = float(exp_norm.max())
    if not is_real:
        # Left (Uniform): cools from amber/cyan at small T into calm emerald at large T
        flatness = np.clip((t_log_progress - 0.15) / 0.65, 0.0, 1.0)
        base_rgb = lerp_rgb(cyan_rgb, emerald_rgb, flatness)
        hot_rgb = lerp_rgb(amber_rgb, emerald_rgb, flatness * 0.85)
        border_rgb = lerp_rgb(hex_to_rgb(EDGE), emerald_rgb, 0.25 + 0.35 * flatness)
    else:
        # Right (Real Qwen3.6): stays electric sky + blazing coral/amber
        base_rgb = cyan_rgb
        hot_rgb = coral_rgb
        border_rgb = lerp_rgb(hex_to_rgb(EDGE), coral_rgb, 0.45)

    # Outer Panel Card
    ax.add_patch(FancyBboxPatch(
        (panel_x0, panel_y0), panel_w, panel_y1 - panel_y0,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=CARD, edgecolor=(*border_rgb, 0.80), linewidth=1.35, zorder=1,
    ))

    # Header inside panel
    hdr_y = panel_y1 - 0.026
    ax.text(
        panel_x0 + 0.016, hdr_y, title,
        color=TEXT, fontsize=10.3, fontweight="bold", ha="left", va="center", zorder=5,
    )
    badge_w = 0.096
    badge_col = coral_rgb if is_real else base_rgb
    ax.add_patch(FancyBboxPatch(
        (panel_x1 - 0.014 - badge_w, hdr_y - 0.012), badge_w, 0.024,
        boxstyle="round,pad=0.001,rounding_size=0.006",
        facecolor=(*badge_col, 0.18), edgecolor=(*badge_col, 0.85), linewidth=1.0, zorder=4,
    ))
    ax.text(
        panel_x1 - 0.014 - badge_w * 0.5, hdr_y, badge,
        color=badge_col, fontsize=7.5, fontfamily=MONO, fontweight="bold",
        ha="center", va="center", zorder=5,
    )

    # Router Hub at top-center of panel
    router_y = panel_y1 - 0.088
    router_w, router_h = 0.156, 0.062
    pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.16 + (1.2 if is_real else 0.0))
    ax.add_patch(FancyBboxPatch(
        (panel_cx - router_w * 0.5 - 0.006, router_y - router_h * 0.5 - 0.005),
        router_w + 0.012, router_h + 0.010,
        boxstyle="round,pad=0.002,rounding_size=0.014",
        facecolor=(*badge_col, 0.08 + 0.05 * pulse), edgecolor="none", zorder=2,
    ))
    ax.add_patch(FancyBboxPatch(
        (panel_cx - router_w * 0.5, router_y - router_h * 0.5),
        router_w, router_h,
        boxstyle="round,pad=0.002,rounding_size=0.011",
        facecolor=CARD_INNER, edgecolor=(*badge_col, 0.92), linewidth=1.7, zorder=5,
    ))
    ax.text(
        panel_cx, router_y + 0.010,
        "QWEN3.6 ROUTER" if is_real else "UNIFORM ROUTER",
        color=TEXT, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=6,
    )
    ax.text(
        panel_cx, router_y - 0.014, router_sub,
        color=badge_col, fontsize=7.3, fontfamily=MONO, ha="center", va="center", zorder=6,
    )

    # 8 GPU columns layout inside panel
    inner_x0 = panel_x0 + 0.016
    inner_x1 = panel_x1 - 0.016
    gpu_gap = 0.007
    gpu_w = ((inner_x1 - inner_x0) - 7 * gpu_gap) / 8.0

    port_y = panel_y1 - 0.194
    grid_y1 = port_y - 0.022
    grid_y0 = panel_y0 + 0.168
    row_h = (grid_y1 - grid_y0) / 16.0
    col_w = (gpu_w - 0.005) / 2.0

    bar_base_y = panel_y0 + 0.036
    bar_max_h = 0.104  # corresponds to 3.0x
    bar_ref_y = bar_base_y + (1.0 / 3.0) * bar_max_h  # exact 1.00x dashed line

    # Subtle 1.00x reference line across GPU load bars
    ax.plot(
        [inner_x0 - 0.004, inner_x1 + 0.004], [bar_ref_y, bar_ref_y],
        color=(*hex_to_rgb(MUTED), 0.50), linestyle="--", linewidth=0.9, zorder=2,
    )
    ax.text(
        inner_x1 + 0.002, bar_ref_y + 0.006, "1.0×",
        color=MUTED, fontsize=6.6, fontfamily=MONO, ha="right", va="bottom", zorder=4,
    )

    r_out_y = router_y - router_h * 0.5 - 0.002
    # Color scale reference for expert tiles: make 1.0x calm, >2.5x visibly hot
    tile_vmax = max(min(exp_skew, 12.0), 3.0) if (is_real or t_log_progress < 0.35) else 2.2

    for g in range(8):
        gx0 = inner_x0 + g * (gpu_w + gpu_gap)
        gx1 = gx0 + gpu_w
        gcx = gx0 + gpu_w * 0.5
        g_load = float(gpu_norm[g])

        is_hot_gpu = g_load > 1.13
        is_zero_gpu = g_load < 0.08
        if is_zero_gpu:
            trunk_col = hex_to_rgb(EDGE)
        elif is_hot_gpu:
            trunk_col = hot_rgb
        else:
            trunk_col = base_rgb

        # Bezier trunk from Router bottom -> GPU ingress port top
        # Spread departure slightly along router bottom edge for clean parallel curves
        dep_x = panel_cx + (g - 3.5) * 0.015
        p0 = np.array([dep_x, r_out_y])
        p1 = np.array([dep_x, r_out_y - 0.036])
        p2 = np.array([gcx, port_y + 0.044])
        p3 = np.array([gcx, port_y + 0.013])
        pts = cubic_bezier(p0, p1, p2, p3, ts_curve)

        g_str = float(np.clip(g_load / 1.8, 0.06, 1.0))
        if is_zero_gpu:
            ax.plot(pts[:, 0], pts[:, 1], color=(*hex_to_rgb(EDGE), 0.45), linewidth=0.9, zorder=2)
        else:
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=(*trunk_col, 0.14 + 0.20 * g_str),
                linewidth=1.6 + 3.4 * g_str, zorder=2,
            )
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=(*trunk_col, 0.50 + 0.45 * g_str),
                linewidth=0.85 + 1.15 * g_str, zorder=3,
            )

            # Traveling token packets along trunk
            n_packets = 2 if (is_hot_gpu or (g_load > 1.4)) else 1
            speed = 0.022 + 0.008 * g_str
            for k in range(n_packets):
                tp = (frame_idx * speed + g * 0.137 + k * 0.5) % 1.0
                pos = cubic_bezier(p0, p1, p2, p3, np.array([tp]))[0]
                ax.add_patch(Circle(pos, 0.0052, facecolor=(*trunk_col, 0.34), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos, 0.0024, facecolor=white_rgb, edgecolor="none", zorder=7))

        # GPU Ingress Port Pill (G0..G7)
        ax.add_patch(FancyBboxPatch(
            (gx0 + 0.001, port_y - 0.012), gpu_w - 0.002, 0.024,
            boxstyle="round,pad=0.001,rounding_size=0.005",
            facecolor=(*trunk_col, 0.24 if not is_zero_gpu else 0.12),
            edgecolor=(*trunk_col, 0.92 if not is_zero_gpu else 0.45),
            linewidth=1.3 if is_hot_gpu else 0.85, zorder=5,
        ))
        ax.text(
            gcx, port_y, f"G{g}",
            color=TEXT if not is_zero_gpu else MUTED,
            fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=6,
        )

        # GPU Enclosure containing its 32 experts (2 x 16 tiles)
        ax.add_patch(FancyBboxPatch(
            (gx0, grid_y0 - 0.004), gpu_w, (grid_y1 - grid_y0) + 0.008,
            boxstyle="round,pad=0.001,rounding_size=0.005",
            facecolor=CARD_INNER,
            edgecolor=(*hot_rgb, 0.65) if is_hot_gpu else EDGE,
            linewidth=1.15 if is_hot_gpu else 0.75, zorder=2,
        ))

        # Draw 32 expert tiles inside GPU g
        for local_idx in range(32):
            e = g * 32 + local_idx
            c = local_idx % 2
            r = local_idx // 2
            cx = (gx0 + 0.0025 + col_w * 0.5) if c == 0 else (gx1 - 0.0025 - col_w * 0.5)
            cy = grid_y1 - (r + 0.5) * row_h
            v = float(exp_norm[e])

            if v < 0.05:
                col = cold_rgb
                is_spike = False
            elif not is_real and t_log_progress > 0.55:
                # Calm uniform emerald mapping as T becomes large
                dev = np.clip((v - 0.75) / 0.85, 0.0, 1.0)
                col = lerp_rgb(lerp_rgb(cold_rgb, emerald_rgb, 0.45), emerald_rgb, dev)
                is_spike = v > 1.8
            else:
                heat = float(np.clip(v / tile_vmax, 0.0, 1.0) ** 0.65)
                if heat < 0.52:
                    col = lerp_rgb(cold_rgb, base_rgb, heat / 0.52)
                else:
                    col = lerp_rgb(base_rgb, hot_rgb, (heat - 0.52) / 0.48)
                is_spike = v > max(tile_vmax * 0.68, 2.8)
                if is_spike:
                    col = lerp_rgb(col, white_rgb, 0.35)

            ax.add_patch(FancyBboxPatch(
                (cx - col_w * 0.41, cy - row_h * 0.36), col_w * 0.82, row_h * 0.72,
                boxstyle="round,pad=0.0,rounding_size=0.002",
                facecolor=col,
                edgecolor=(*white_rgb, 0.80) if is_spike else "none",
                linewidth=0.55 if is_spike else 0.0,
                zorder=4,
            ))

        # Bottom GPU Load Bar
        bar_h = min(bar_max_h, max(0.004, (g_load / 3.0) * bar_max_h))
        bar_col = hot_rgb if is_hot_gpu else (base_rgb if not is_zero_gpu else hex_to_rgb(EDGE))
        ax.add_patch(FancyBboxPatch(
            (gx0 + 0.004, bar_base_y), gpu_w - 0.008, bar_h,
            boxstyle="round,pad=0.0,rounding_size=0.003",
            facecolor=(*bar_col, 0.90 if not is_zero_gpu else 0.45),
            edgecolor="none", zorder=3,
        ))
        ax.text(
            gcx, bar_base_y - 0.015, f"{g_load:.2f}×",
            color=hot_rgb if is_hot_gpu else (TEXT if g_load >= 0.92 else MUTED),
            fontsize=6.9, fontfamily=MONO,
            fontweight="bold" if is_hot_gpu else "normal",
            ha="center", va="center", zorder=5,
        )

    # Small label for GPU load bars
    ax.text(
        panel_x0 + 0.016, grid_y0 - 0.020,
        "GPU LOAD (EP8 LINEAR · 32 EXPERTS / GPU)",
        color=MUTED, fontsize=6.8, fontweight="bold", ha="left", va="center", zorder=4,
    )


def make_noise_floor_animation(base_path: Path, dpi: int = 125) -> None:
    stops = load_batch_stops(layer=20)
    n_stops = len(stops)

    # Schedule: ~2.6-3.0s hold per stop + ~0.82s smooth transition = 216 frames @ 75 ms/frame
    frame_ms = 75
    hold_counts = [34, 34, 34, 34, 40]
    trans_frames = 10

    schedule: list[tuple[int, int, float]] = []
    for s in range(n_stops):
        for _ in range(hold_counts[s]):
            schedule.append((s, s, 0.0))
        if s < n_stops - 1:
            for f in range(1, trans_frames + 1):
                schedule.append((s, s + 1, ease_in_out(f / trans_frames)))

    fig = plt.figure(figsize=(12.0, 6.75), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    ts_curve = np.linspace(0.0, 1.0, 36)
    emerald_rgb = hex_to_rgb(EMERALD)
    coral_rgb = hex_to_rgb(CORAL)
    cyan_rgb = hex_to_rgb(CYAN)
    amber_rgb = hex_to_rgb(AMBER)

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

        # Interpolated distributions & metrics
        u_exp_norm = (1.0 - u) * st0["u_exp_norm"] + u * st1["u_exp_norm"]
        u_gpu_norm = (1.0 - u) * st0["u_gpu_norm"] + u * st1["u_gpu_norm"]
        r_exp_norm = (1.0 - u) * st0["r_exp_norm"] + u * st1["r_exp_norm"]
        r_gpu_norm = (1.0 - u) * st0["r_gpu_norm"] + u * st1["r_gpu_norm"]

        u_exp_skew = (1.0 - u) * st0["u_exp_skew"] + u * st1["u_exp_skew"]
        u_gpu_imb = (1.0 - u) * st0["u_gpu_imb"] + u * st1["u_gpu_imb"]
        r_exp_skew = (1.0 - u) * st0["r_exp_skew"] + u * st1["r_exp_skew"]
        r_gpu_imb = (1.0 - u) * st0["r_gpu_imb"] + u * st1["r_gpu_imb"]

        # Log-space batch progress in [0, 1] for smooth color/scale interpolation
        log_t0 = np.log10(st0["T"]) / 5.0
        log_t1 = np.log10(st1["T"]) / 5.0
        t_log_prog = (1.0 - u) * log_t0 + u * log_t1

        # --- Top Title & Subtitle ---
        ax.text(
            0.028, 0.966,
            "The Noise Floor Illusion: Random Sampling vs. Real MoE Skew",
            color=TEXT, fontsize=15.2, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.028, 0.918,
            "Real Qwen3.6-35B-A3B (Chat, Layer 20, 256 experts, EP8 linear) vs. Uniform Random Top-8 as batch size T scales",
            color=MUTED, fontsize=8.8, ha="left", va="top",
        )

        # --- Batch Size Stepper Strip (5 stops) ---
        strip_x0, strip_x1 = 0.028, 0.972
        pill_gap = 0.018
        pill_w = ((strip_x1 - strip_x0) - 4 * pill_gap) / 5.0
        pill_y = 0.858
        pill_h = 0.036

        # Connecting rail behind pills
        ax.plot(
            [strip_x0 + pill_w * 0.5, strip_x1 - pill_w * 0.5], [pill_y, pill_y],
            color=EDGE, linewidth=2.2, zorder=2,
        )
        prog_x = (strip_x0 + pill_w * 0.5) + ((s0 + u * (s1 - s0)) / (n_stops - 1)) * (
            (strip_x1 - pill_w * 0.5) - (strip_x0 + pill_w * 0.5)
        )
        ax.plot(
            [strip_x0 + pill_w * 0.5, prog_x], [pill_y, pill_y],
            color=CYAN, linewidth=2.6, zorder=3,
        )

        for idx, st in enumerate(stops):
            px = strip_x0 + idx * (pill_w + pill_gap)
            is_act = idx == active_idx
            is_past = idx < active_idx
            pc = hex_to_rgb(st["callout_accent"]) if is_act else (cyan_rgb if is_past else hex_to_rgb(EDGE))
            # Opaque base pill so the progress rail never bleeds behind the label
            ax.add_patch(FancyBboxPatch(
                (px, pill_y - pill_h * 0.5), pill_w, pill_h,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=CARD, edgecolor="none", linewidth=0.0, zorder=4,
            ))
            ax.add_patch(FancyBboxPatch(
                (px, pill_y - pill_h * 0.5), pill_w, pill_h,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=(*pc, 0.22) if is_act else "none",
                edgecolor=(*pc, 0.95) if is_act else ((*cyan_rgb, 0.55) if is_past else EDGE),
                linewidth=1.7 if is_act else 0.9, zorder=5,
            ))
            ax.text(
                px + pill_w * 0.5, pill_y, st["pill"],
                color=TEXT if (is_act or is_past) else MUTED,
                fontsize=8.6, fontfamily=MONO,
                fontweight="bold" if is_act else "normal",
                ha="center", va="center", zorder=6,
            )

        # --- Split-Screen Architectural Comparison ---
        panel_y0, panel_y1 = 0.160, 0.822
        draw_router_side(
            ax,
            panel_x0=0.028, panel_x1=0.486,
            panel_y0=panel_y0, panel_y1=panel_y1,
            title="Uniform Random Router",
            badge="NULL FLOOR",
            router_sub="Uniform Top-8 / 256",
            exp_norm=u_exp_norm,
            gpu_norm=u_gpu_norm,
            is_real=False,
            t_log_progress=t_log_prog,
            frame_idx=frame_idx,
            ts_curve=ts_curve,
        )
        draw_router_side(
            ax,
            panel_x0=0.514, panel_x1=0.972,
            panel_y0=panel_y0, panel_y1=panel_y1,
            title="Real Qwen3.6 Router",
            badge="CHAT · L20",
            router_sub="Softmax Top-8 / 256",
            exp_norm=r_exp_norm,
            gpu_norm=r_gpu_norm,
            is_real=True,
            t_log_progress=t_log_prog,
            frame_idx=frame_idx,
            ts_curve=ts_curve,
        )

        # Center VS badge between routers
        ax.add_patch(Circle((0.500, 0.734), 0.016, facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=7))
        ax.text(0.500, 0.734, "VS", color=MUTED, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=8)

        # --- Bottom Summary Bar (Live Metrics + Contextual Callout) ---
        sum_y0, sum_h = 0.024, 0.116
        ax.add_patch(FancyBboxPatch(
            (0.028, sum_y0), 0.944, sum_h,
            boxstyle="round,pad=0.002,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=3,
        ))

        # Subtle vertical dividers inside bottom summary bar
        ax.plot([0.296, 0.296], [sum_y0 + 0.016, sum_y0 + sum_h - 0.016], color=EDGE, linewidth=1.0, zorder=4)
        ax.plot([0.704, 0.704], [sum_y0 + 0.016, sum_y0 + sum_h - 0.016], color=EDGE, linewidth=1.0, zorder=4)

        # Left Zone: Uniform Null live readouts
        u_col = emerald_rgb if u_exp_skew < 1.6 else amber_rgb
        ax.text(
            0.044, sum_y0 + sum_h - 0.024, "UNIFORM NULL (RANDOM)",
            color=u_col, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            0.044, sum_y0 + 0.056, f"Expert max/mean:  {u_exp_skew:5.2f}×",
            color=TEXT, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            0.044, sum_y0 + 0.024, f"GPU imbalance:    {u_gpu_imb:5.2f}×",
            color=u_col, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5,
        )

        # Center Zone: Dynamic Callout for current T
        ca_rgb = hex_to_rgb(cur["callout_accent"])
        ax.text(
            0.500, sum_y0 + sum_h - 0.028, cur["callout_title"],
            color=ca_rgb, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=5,
        )
        ax.text(
            0.500, sum_y0 + 0.040, cur["callout_body"],
            color=TEXT, fontsize=8.3, ha="center", va="center", linespacing=1.35, zorder=5,
        )

        # Right Zone: Real Qwen3.6 Chat live readouts
        ax.text(
            0.956, sum_y0 + sum_h - 0.024, "QWEN3.6 CHAT (LAYER 20)",
            color=coral_rgb, fontsize=8.0, fontweight="bold", ha="right", va="center", zorder=5,
        )
        ax.text(
            0.956, sum_y0 + 0.056, f"Expert max/mean:  {r_exp_skew:5.2f}×",
            color=TEXT, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="right", va="center", zorder=5,
        )
        ax.text(
            0.956, sum_y0 + 0.024, f"GPU imbalance:    {r_gpu_imb:5.2f}×",
            color=coral_rgb, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="right", va="center", zorder=5,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/gifs/noise_floor")
    ap.add_argument("--dpi", type=int, default=125)
    args = ap.parse_args()
    make_noise_floor_animation(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
