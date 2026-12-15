"""Blog-native (8.0 x 5.4 in, 3:2) Animation 1B: "The <think> Lockstep Spike -> Steady-State Decode".

Designed specifically for a 691px blog column and X/LinkedIn feeds:
- 8.0 x 5.4 in at dpi=120 -> 960 x 648 px
- Minimum typography >= 9.0 pt across all labels and ticks
- Real B=128 cross-sequence decode steps (s = 0..199) from traces/text_chat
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
from moe_ep import metrics


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Ubuntu", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
MONO = "Liberation Mono"

BG = "#070B14"
CARD = "#0F1626"
EDGE = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"

# Phase palette
CORAL = "#F43F5E"
AMBER = "#FBBF24"
ORANGE = "#FB923C"
CYAN = "#38BDF8"
EMERALD = "#34D399"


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
        + 3 * (omt ** 2) * t * p1
        + 3 * omt * (t ** 2) * p2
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
        f"wrote {path} ({len(frames)} frames, {frames[0].width}x{frames[0].height}, "
        f"{path.stat().st_size / 1024:.0f} KB)"
    )


def load_decode_steps(
    trace_path: str = "traces/text_chat",
    batch_size: int = 128,
    n_steps: int = 200,
    layer: int = 20,
) -> dict[str, np.ndarray]:
    """Load real B=128 cross-sequence decode steps aligned by step s = 0..n_steps-1."""
    tr = load_trace(trace_path)
    eids = tr["expert_ids"]
    meta = tr["token_meta"]

    gen = meta[meta["is_generated"] == True]  # noqa: E712
    counts = gen.groupby("sample_id").size()
    valid_sids = counts[counts >= n_steps].index[:batch_size]
    if len(valid_sids) < batch_size:
        valid_sids = counts.sort_values(ascending=False).index[:batch_size]
        n_steps = int(min(n_steps, counts.loc[valid_sids].min()))

    step_idx = np.zeros((n_steps, len(valid_sids)), dtype=np.int64)
    for j, sid in enumerate(valid_sids):
        sub_df = gen[gen["sample_id"] == sid].sort_values("pos")
        step_idx[:, j] = sub_df.index.to_numpy()[:n_steps]

    l20_norm = np.zeros((n_steps, 256), dtype=np.float64)
    l20_active = np.zeros(n_steps, dtype=np.int32)
    median_skew = np.zeros(n_steps, dtype=np.float64)
    l20_skew = np.zeros(n_steps, dtype=np.float64)

    for s in range(n_steps):
        sub = eids[step_idx[s]]  # [B, 40, 8]
        loads = metrics.expert_load(sub, 256).astype(np.float64)  # [40, 256]
        layer_skews = loads.max(axis=1) / np.maximum(loads.mean(axis=1), 1e-9)
        median_skew[s] = float(np.median(layer_skews))
        l20_skew[s] = float(layer_skews[layer])
        l20 = loads[layer]
        l20_norm[s] = l20 / max(float(l20.mean()), 1e-9)
        l20_active[s] = int((l20 > 0).sum())

    return {
        "n_steps": np.array(n_steps),
        "batch_size": np.array(len(valid_sids)),
        "l20_norm": l20_norm,
        "l20_active": l20_active,
        "median_skew": median_skew,
        "l20_skew": l20_skew,
    }


def phase_info(step: int) -> dict:
    """Return concise phase styling and readable copy for decode step s."""
    if step <= 15:
        return {
            "idx": 0,
            "badge": "LOCKSTEP <think>",
            "accent": CORAL,
            "hot": AMBER,
            "rows": [
                "S1: Here's a thinking...",
                "S2: Here's a thinking...",
                "S3: Here's a thinking...",
            ],
            "note": "128/128 emit identical prefix\n→ extreme router collision",
        }
    elif step <= 64:
        return {
            "idx": 1,
            "badge": "DIVERGING",
            "accent": AMBER,
            "hot": CORAL,
            "rows": [
                "S1: Break down goals...",
                "S2: Compare solar cells",
                "S3: Check SQL join keys",
            ],
            "note": "Prompt-specific reasoning\nsplits across distinct tokens",
        }
    else:
        return {
            "idx": 2,
            "badge": "STEADY-STATE",
            "accent": CYAN,
            "hot": ORANGE,
            "rows": [
                "S1: ...urgent deadlines",
                "S2: ...peak efficiency",
                "S3: ...B-tree index scan",
            ],
            "note": "Independent answers spread\nacross the expert pool",
        }


def build_frame_schedule(n_steps: int) -> list[int]:
    """~166 frames: brief hold at s=0, slow over 0..15, moderate 16..24, stride-2 over 26..199, hold."""
    sched: list[int] = []
    # Brief hold at s=0
    sched.extend([0] * 3)
    # Slow over <think> spike (0..15): 3 frames per step
    for s in range(0, min(16, n_steps)):
        sched.extend([s] * 3)
    # Moderate over early divergence (16..24): 2 frames per step
    for s in range(16, min(25, n_steps)):
        sched.extend([s] * 2)
    # Step by 2 from 26..n_steps-1
    for s in range(26, n_steps, 2):
        sched.append(s)
    if sched[-1] != n_steps - 1:
        sched.append(n_steps - 1)
    # Hold at end
    sched.extend([n_steps - 1] * 9)
    return sched


def make_think_spike_blog(out_path: Path, dpi: int = 120) -> None:
    data = load_decode_steps("traces/text_chat", batch_size=128, n_steps=200, layer=20)
    n_steps = int(data["n_steps"])
    batch_size = int(data["batch_size"])
    l20_norm = data["l20_norm"]       # [200, 256]
    l20_active = data["l20_active"]   # [200]
    median_skew = data["median_skew"] # [200]

    schedule = build_frame_schedule(n_steps)
    frame_ms = 85

    # Router & Right EP8 Rack geometry (8.0 x 5.4 in blog-native 3:2)
    router_x, router_y = 0.392, 0.562

    grid_x0, grid_x1 = 0.468, 0.970
    grid_y0, grid_y1 = 0.435, 0.728
    port_y = 0.766
    gpu_gap = 0.010
    spine_gap = 0.007
    total_w = (grid_x1 - grid_x0) - 7 * gpu_gap
    gpu_w = total_w / 8.0
    col_w = (gpu_w - spine_gap) / 2.0
    row_h = (grid_y1 - grid_y0) / 16.0

    exp_xy = np.zeros((256, 2))
    gpu_bounds: list[tuple[float, float]] = []
    gpu_spine_x = np.zeros(8)

    for g in range(8):
        gx0 = grid_x0 + g * (gpu_w + gpu_gap)
        gx1 = gx0 + gpu_w
        gpu_bounds.append((gx0, gx1))
        gpu_spine_x[g] = gx0 + gpu_w / 2.0
        for local_idx in range(32):
            e = g * 32 + local_idx
            c = local_idx % 2
            r = local_idx // 2
            cx = (gx0 + col_w * 0.5) if c == 0 else (gx1 - col_w * 0.5)
            cy = grid_y1 - (r + 0.5) * row_h
            exp_xy[e] = (cx, cy)

    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax_osc = fig.add_axes([0.092, 0.072, 0.864, 0.208], facecolor="#090F1D")

    cold_rgb = hex_to_rgb("#131C2E")
    coral_rgb = hex_to_rgb(CORAL)
    amber_rgb = hex_to_rgb(AMBER)
    cyan_rgb = hex_to_rgb(CYAN)
    white_rgb = (1.0, 0.98, 0.94)
    ts_curve = np.linspace(0.0, 1.0, 36)

    xs_all = np.arange(n_steps)
    frames: list[Image.Image] = []
    durations: list[int] = []

    for frame_idx, s in enumerate(schedule):
        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_facecolor(BG)
        ax.axis("off")

        norm = l20_norm[s]
        skew_now = float(median_skew[s])
        act_now = int(l20_active[s])
        pinfo = phase_info(s)
        acc_rgb = hex_to_rgb(pinfo["accent"])
        hot_rgb = hex_to_rgb(pinfo["hot"])

        # --- Header ---
        ax.text(
            0.030, 0.964,
            "The <think> Lockstep Spike → Steady-State Decode",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.906,
            f"Real B = {batch_size} decode steps (Qwen3.6-35B-A3B, Layer 20)  •  40-layer median skew",
            color=MUTED, fontsize=9.8, ha="left", va="top",
        )

        # --- Left Top: Big Live Decode Step Counter Card ---
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.736), 0.410, 0.118,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.88), linewidth=1.6, zorder=4,
        ))
        ax.text(
            0.044, 0.825,
            f"Decode Step {s:3d} / {n_steps}",
            color=TEXT, fontsize=12.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.426, 0.825,
            f"B={batch_size}",
            color=acc_rgb, fontsize=9.8, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )
        ax.text(
            0.044, 0.781,
            f"Skew: {skew_now:5.1f}×",
            color=hot_rgb if s <= 15 else acc_rgb,
            fontsize=9.8, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.426, 0.781,
            f"Active: {act_now:3d}/256",
            color=MUTED, fontsize=9.2, fontfamily=MONO,
            ha="right", va="center", zorder=5,
        )
        # Step progress bar
        bar_x0, bar_w, bar_y = 0.044, 0.382, 0.748
        ax.add_patch(FancyBboxPatch(
            (bar_x0, bar_y), bar_w, 0.011,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor="#162033", edgecolor="none", zorder=5,
        ))
        prog = max(0.015, (s + 1) / float(n_steps))
        ax.add_patch(FancyBboxPatch(
            (bar_x0, bar_y), bar_w * prog, 0.011,
            boxstyle="round,pad=0.0,rounding_size=0.004",
            facecolor=acc_rgb, edgecolor="none", zorder=6,
        ))

        # --- Left Mid: Phase Badge & Concise Synchronized Batch Card ---
        card_x0, card_y0, card_w, card_h = 0.030, 0.398, 0.270, 0.314
        ax.add_patch(FancyBboxPatch(
            (card_x0, card_y0), card_w, card_h,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=(*acc_rgb, 0.09) if s <= 15 else CARD,
            edgecolor=(*acc_rgb, 0.92),
            linewidth=1.8 if s <= 15 else 1.4,
            zorder=4,
        ))
        # Phase badge pill
        ax.add_patch(FancyBboxPatch(
            (card_x0 + 0.010, card_y0 + card_h - 0.056), card_w - 0.020, 0.044,
            boxstyle="round,pad=0.001,rounding_size=0.008",
            facecolor=(*acc_rgb, 0.24), edgecolor=(*acc_rgb, 0.90), linewidth=1.2, zorder=5,
        ))
        ax.text(
            card_x0 + card_w / 2.0, card_y0 + card_h - 0.034,
            pinfo["badge"],
            color=TEXT if s <= 15 else acc_rgb,
            fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=6,
        )

        # 3 concise readable sequence rows + glowing wires into Router
        row_ys = [0.620, 0.562, 0.504]
        for i, (row_txt, ry) in enumerate(zip(pinfo["rows"], row_ys)):
            ax.add_patch(FancyBboxPatch(
                (card_x0 + 0.010, ry - 0.022), card_w - 0.020, 0.044,
                boxstyle="round,pad=0.001,rounding_size=0.007",
                facecolor="#0B1220",
                edgecolor=(*acc_rgb, 0.58 if s <= 15 else 0.30),
                linewidth=1.0,
                zorder=5,
            ))
            ax.text(
                card_x0 + 0.018, ry,
                row_txt,
                color=TEXT if s <= 15 else "#CBD5E1",
                fontsize=9.1, fontfamily=MONO,
                ha="left", va="center", zorder=6,
            )

            # Curved Bezier wire from card right edge -> Router left edge
            p0 = np.array([card_x0 + card_w + 0.002, ry])
            p1 = np.array([card_x0 + card_w + 0.020, ry])
            p2 = np.array([router_x - 0.062, router_y])
            p3 = np.array([router_x - 0.048, router_y])
            pts = cubic_bezier(p0, p1, p2, p3, ts_curve)
            ax.plot(
                pts[:, 0], pts[:, 1],
                color=(*acc_rgb, 0.56 if s <= 15 else 0.34),
                linewidth=2.0 if s <= 15 else 1.3,
                zorder=2,
            )

            # Animated packet: lockstep synchronized vs staggered
            if s <= 15:
                tp = (frame_idx * 0.055) % 1.0
            elif s <= 64:
                tp = (frame_idx * 0.042 + i * 0.14) % 1.0
            else:
                tp = (frame_idx * 0.036 + i * 0.33) % 1.0
            pos = cubic_bezier(p0, p1, p2, p3, np.array([tp]))[0]
            ax.add_patch(Circle(pos, 0.0068, facecolor=(*acc_rgb, 0.34), edgecolor="none", zorder=6))
            ax.add_patch(Circle(pos, 0.0032, facecolor=white_rgb, edgecolor="none", zorder=7))

        # Concise readable phase summary note (9.5 pt)
        ax.text(
            card_x0 + card_w / 2.0, card_y0 + 0.042,
            pinfo["note"],
            color=hot_rgb if s <= 15 else TEXT,
            fontsize=9.5, fontweight="bold" if s <= 15 else "normal",
            ha="center", va="center", linespacing=1.32, zorder=6,
        )

        # --- Compact Glowing MoE Router Hub ---
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.22)
        halo_boost = 0.008 if s <= 15 else 0.0
        for rad, a in [
            (0.062 + halo_boost + 0.004 * pulse, 0.09 if s <= 15 else 0.06),
            (0.048 + halo_boost * 0.6 + 0.002 * pulse, 0.18 if s <= 15 else 0.12),
        ]:
            ax.add_patch(Circle((router_x, router_y), rad, facecolor=(*acc_rgb, a), edgecolor="none", zorder=3))
        ax.add_patch(FancyBboxPatch(
            (router_x - 0.048, router_y - 0.072), 0.096, 0.144,
            boxstyle="round,pad=0.003,rounding_size=0.014",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.95), linewidth=2.1, zorder=6,
        ))
        ax.text(router_x, router_y + 0.030, "ROUTER", color=TEXT, fontsize=10.0, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.004, "Top-8", color=acc_rgb, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.038, "L20", color=MUTED, fontsize=9.2, fontfamily=MONO, ha="center", va="center", zorder=7)

        # --- Right Column: 8-GPU x 256-Expert Architectural Rack ---
        ax.text(
            grid_x0, 0.854,
            "EP8 GPU BUS  →  256 EXPERTS (L20)",
            color=MUTED, fontsize=9.2, fontweight="bold", ha="left", va="top",
        )
        gpu_loads = np.array([norm[g * 32 : (g + 1) * 32].mean() for g in range(8)])
        r_out = np.array([router_x + 0.048, router_y])
        fixed_vmax = 18.0

        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            sx = gpu_spine_x[g]
            g_load = float(gpu_loads[g])
            g_str = float(np.clip((g_load - 0.55) / 1.65, 0.14, 1.0))
            is_hot_gpu = g_load > 1.35
            trunk_col = coral_rgb if g_load > 1.65 else (hot_rgb if is_hot_gpu else acc_rgb)

            # Arched glowing trunk: Router -> GPU g top ingress port
            p_end = np.array([sx, port_y + 0.018])
            arch_y = 0.806 + g * 0.0026
            c1 = np.array([router_x + 0.056, router_y + 0.220])
            c2 = np.array([sx - 0.022, arch_y + 0.014])
            pts = cubic_bezier(r_out, c1, c2, p_end, ts_curve)

            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.12 + 0.22 * g_str), linewidth=4.8 * g_str + 1.1, zorder=2)
            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.38 + 0.56 * g_str), linewidth=1.3 * g_str + 0.7, zorder=3)

            # GPU Port Pill (G0..G7)
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.001, port_y - 0.018), (gx1 - gx0) - 0.002, 0.036,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=(*trunk_col, 0.28 if is_hot_gpu else 0.15),
                edgecolor=(*trunk_col, 0.95 if is_hot_gpu else 0.68),
                linewidth=1.5 if is_hot_gpu else 0.95,
                zorder=5,
            ))
            ax.text(sx, port_y, f"G{g}", color=TEXT, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=6)

            # GPU Enclosure Box
            ax.add_patch(FancyBboxPatch(
                (gx0 - 0.002, grid_y0 - 0.005), (gx1 - gx0) + 0.004, (grid_y1 - grid_y0) + 0.010,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=CARD, edgecolor=(*trunk_col, 0.74) if is_hot_gpu else EDGE,
                linewidth=1.4 if is_hot_gpu else 0.9, zorder=1,
            ))

            # Vertical GPU Spine + Hot Expert Taps
            local_norm = norm[g * 32 : (g + 1) * 32]
            hot_thresh = 8.0 if s <= 15 else 4.2
            hot_locals = np.where(local_norm > hot_thresh)[0]
            ax.plot([sx, sx], [port_y - 0.018, grid_y0 + 0.006], color=(*acc_rgb, 0.16), linewidth=1.0, zorder=2)

            if len(hot_locals) > 0:
                lowest_e = g * 32 + int(hot_locals.max())
                lowest_y = float(exp_xy[lowest_e, 1])
                ax.plot([sx, sx], [port_y - 0.018, lowest_y], color=(*trunk_col, 0.25), linewidth=3.4, zorder=2)
                ax.plot([sx, sx], [port_y - 0.018, lowest_y], color=(*trunk_col, 0.84), linewidth=1.2, zorder=3)
                for loc in hot_locals:
                    e = g * 32 + int(loc)
                    ex, ey = exp_xy[e]
                    ev = float(norm[e])
                    e_col = coral_rgb if ev > 12.0 else (amber_rgb if ev > 7.0 else acc_rgb)
                    ax.plot([sx, ex], [ey, ey], color=(*e_col, 0.88), linewidth=1.4, zorder=3)

            # 2-stage traveling particle along Trunk -> GPU Spine
            n_p = 2 if is_hot_gpu else 1
            for k in range(n_p):
                tp = (frame_idx * (0.028 + 0.010 * g_str) + g * 0.13 + k * 0.5) % 1.0
                if tp < 0.66:
                    pos = cubic_bezier(r_out, c1, c2, p_end, np.array([tp / 0.66]))[0]
                    pcol = trunk_col
                else:
                    u_sp = (tp - 0.66) / 0.34
                    target_e = g * 32 + int(np.argmax(local_norm))
                    ty = float(exp_xy[target_e, 1])
                    py = (port_y - 0.018) + u_sp * (ty - (port_y - 0.018))
                    pos = np.array([sx, py])
                    pcol = coral_rgb if float(norm[target_e]) > 12.0 else acc_rgb
                ax.add_patch(Circle(pos, 0.0066, facecolor=(*pcol, 0.34), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos, 0.0030, facecolor=white_rgb, edgecolor="none", zorder=7))

            # Bottom GPU Load Bar + Readable Multiplier (>= 9.0 pt)
            bar_h = min(0.038, max(0.007, (g_load - 0.35) * 0.017))
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.003, grid_y0 - 0.048), (gx1 - gx0) - 0.006, bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.0025",
                facecolor=(*trunk_col, 0.90), edgecolor="none", zorder=3,
            ))
            ax.text(
                sx, grid_y0 - 0.068,
                f"{g_load:.1f}×",
                color=trunk_col if is_hot_gpu else MUTED,
                fontsize=9.0, fontfamily=MONO, fontweight="bold" if is_hot_gpu else "normal",
                ha="center", va="center",
            )

        # --- Draw all 256 Expert Tiles ---
        for e in range(256):
            cx, cy = exp_xy[e]
            v = float(norm[e])
            if v <= 0.01:
                col = cold_rgb
                is_blinding = False
            else:
                heat = float(np.clip(v / fixed_vmax, 0.0, 1.0)) ** 0.62
                if heat < 0.42:
                    col = lerp_rgb(cold_rgb, cyan_rgb, heat / 0.42)
                elif heat < 0.72:
                    col = lerp_rgb(cyan_rgb, amber_rgb, (heat - 0.42) / 0.30)
                else:
                    col = lerp_rgb(amber_rgb, coral_rgb, (heat - 0.72) / 0.28)
                is_blinding = v >= 12.0

            if is_blinding:
                col = lerp_rgb(col, white_rgb, 0.56)
                ax.add_patch(Circle((cx, cy), col_w * 0.86, facecolor=(*coral_rgb, 0.36), edgecolor="none", zorder=3))
                ax.add_patch(Circle((cx, cy), col_w * 0.56, facecolor=(*amber_rgb, 0.38), edgecolor="none", zorder=3))
            elif v >= 5.5:
                ax.add_patch(Circle((cx, cy), col_w * 0.52, facecolor=(*amber_rgb, 0.20), edgecolor="none", zorder=3))

            ax.add_patch(FancyBboxPatch(
                (cx - col_w * 0.40, cy - row_h * 0.36), col_w * 0.80, row_h * 0.72,
                boxstyle="round,pad=0.0,rounding_size=0.0025",
                facecolor=col,
                edgecolor=(*white_rgb, 0.92) if is_blinding else "none",
                linewidth=0.9 if is_blinding else 0.0,
                zorder=4,
            ))

        # --- Bottom Full-Width Oscilloscope Card ---
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.020), 0.940, 0.312,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=CARD, edgecolor=EDGE, linewidth=1.2, zorder=1,
        ))
        ax.text(
            0.044, 0.310,
            "40-LAYER MEDIAN SKEW (MAX / MEAN, s = 0..199)",
            color=MUTED, fontsize=9.2, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            0.956, 0.310,
            f"s = {s:3d}  |  {skew_now:5.2f}×",
            color=acc_rgb, fontsize=9.6, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # --- Oscilloscope Inset Axes ---
        ax_osc.clear()
        ax_osc.set_facecolor("#090F1D")
        ax_osc.set_xlim(-2, n_steps + 2)
        ax_osc.set_ylim(0.0, 37.5)

        # Phase-shaded regions
        ax_osc.axvspan(0, 15.5, color=CORAL, alpha=0.10, zorder=0)
        ax_osc.axvspan(15.5, 64.5, color=AMBER, alpha=0.055, zorder=0)
        ax_osc.axvspan(64.5, n_steps, color=CYAN, alpha=0.04, zorder=0)

        ax_osc.grid(True, axis="y", color="#1E293B", linewidth=0.6, alpha=0.65, zorder=1)
        ax_osc.grid(True, axis="x", color="#1E293B", linewidth=0.45, alpha=0.40, zorder=1)

        # Reference lines
        ax_osc.axhline(2.63, color=EMERALD, linestyle="--", linewidth=1.2, alpha=0.88, zorder=2)
        ax_osc.axhline(6.67, color=CYAN, linestyle="--", linewidth=1.2, alpha=0.88, zorder=2)

        # Crisp, well-spaced reference labels (9-10 pt bold)
        ax_osc.text(
            198.0, 2.63, " 2.63× null ",
            color=EMERALD, fontsize=9.2, fontfamily=MONO, fontweight="bold",
            ha="right", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#090F1D", edgecolor="none", alpha=0.90),
            zorder=6,
        )
        ax_osc.text(
            198.0, 15.2, " 6.67× steady ",
            color=CYAN, fontsize=9.2, fontfamily=MONO, fontweight="bold",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#090F1D", edgecolor="none", alpha=0.90),
            zorder=6,
        )
        ax_osc.text(
            18.5, 31.2,
            "← ~27.9× <think> spike",
            color=CORAL, fontsize=9.6, fontfamily=MONO, fontweight="bold",
            ha="left", va="center",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#090F1D", edgecolor="none", alpha=0.78),
            zorder=6,
        )

        # Plot real skew trace from 0..s colored by phase
        if s == 0:
            ax_osc.scatter([0], [median_skew[0]], s=42, color=CORAL, zorder=6)
        else:
            end1 = min(s, 15)
            if end1 >= 1:
                x1, y1 = xs_all[: end1 + 1], median_skew[: end1 + 1]
                ax_osc.plot(x1, y1, color=CORAL, linewidth=5.0, alpha=0.24, zorder=3)
                ax_osc.plot(x1, y1, color=CORAL, linewidth=2.0, alpha=0.96, zorder=4)
            if s > 15:
                end2 = min(s, 64)
                x2, y2 = xs_all[15 : end2 + 1], median_skew[15 : end2 + 1]
                ax_osc.plot(x2, y2, color=AMBER, linewidth=4.6, alpha=0.22, zorder=3)
                ax_osc.plot(x2, y2, color=AMBER, linewidth=1.9, alpha=0.95, zorder=4)
            if s > 64:
                x3, y3 = xs_all[64 : s + 1], median_skew[64 : s + 1]
                ax_osc.plot(x3, y3, color=CYAN, linewidth=4.4, alpha=0.22, zorder=3)
                ax_osc.plot(x3, y3, color=CYAN, linewidth=1.85, alpha=0.95, zorder=4)

        # Vertical glowing playhead & live head marker
        ax_osc.axvline(s, color=pinfo["accent"], linewidth=1.2, alpha=0.58, zorder=4)
        ax_osc.scatter([s], [skew_now], s=120, color=pinfo["accent"], alpha=0.32, edgecolors="none", zorder=5)
        ax_osc.scatter([s], [skew_now], s=30, color=white_rgb, edgecolors=pinfo["accent"], linewidths=1.4, zorder=6)

        # Clean ticks & spines (>= 9.0 pt)
        ax_osc.set_yticks([0, 10, 20, 30])
        ax_osc.set_yticklabels(["0×", "10×", "20×", "30×"], color=MUTED, fontsize=9.0, fontfamily=MONO)
        ax_osc.set_xticks([0, 15, 50, 100, 150, 199])
        ax_osc.set_xticklabels(
            ["0", "15", "50", "100", "150", "199"],
            color=MUTED, fontsize=9.0, fontfamily=MONO,
        )
        ax_osc.tick_params(axis="both", length=3, width=0.8, color=EDGE, pad=3)
        ax_osc.set_ylabel("Skew", color=MUTED, fontsize=9.2, fontweight="bold", labelpad=4)
        for spine in ["top", "right"]:
            ax_osc.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax_osc.spines[spine].set_color(EDGE)
            ax_osc.spines[spine].set_linewidth(0.9)

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/blog/think_spike.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    make_think_spike_blog(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
