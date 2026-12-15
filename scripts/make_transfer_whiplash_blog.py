"""Blog-native (8.0 x 5.4 in, 3:2) Animation 2B: Placement Transfer Whiplash.

Designed for crystal-clear legibility at 691px blog width and on X/LinkedIn:
- 960 x 648 px output (8.0 x 5.4 in @ 120 dpi), 200 frames @ 85 ms/frame
- Minimum typography >= 9.0 pt (no tiny micro-labels)
- Real Qwen3.6-35B-A3B Layer-20 routing (256 experts, EP8, cost(n)=n)
  across Chat Half B (linear & Chat-A greedy), Code, Hindi, and Vision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch
import numpy as np
from PIL import Image

from moe_ep.analysis import split_halves
from moe_ep import metrics, placement
from moe_ep.trace_io import load_trace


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


def load_real_data(layer: int = 20) -> dict:
    """Load real Layer-20 loads and placements (linear & Chat-A greedy)."""
    tr_chat = load_trace("traces/text_chat")
    half_a, half_b = split_halves(tr_chat)

    loads_chat_a = metrics.expert_load(tr_chat["expert_ids"][half_a], 256)[layer].astype(float)
    loads_chat_b = metrics.expert_load(tr_chat["expert_ids"][half_b], 256)[layer].astype(float)

    tr_code = load_trace("traces/text_code")
    loads_code = metrics.expert_load(tr_code["expert_ids"], 256)[layer].astype(float)

    tr_hindi = load_trace("traces/text_hindi")
    loads_hindi = metrics.expert_load(tr_hindi["expert_ids"], 256)[layer].astype(float)

    tr_vis = load_trace("traces/vision")
    img_mask = (tr_vis["token_meta"]["modality"] == "image").to_numpy()
    loads_vision = metrics.expert_load(tr_vis["expert_ids"][img_mask], 256)[layer].astype(float)

    cost_fn = lambda n: n
    p_lin = placement.linear(256, 8)
    p_grd = placement.greedy(loads_chat_a, 8, cost_fn)

    def normalize(v: np.ndarray) -> np.ndarray:
        return v / max(float(v.mean()), 1e-9)

    def gpu_ratios(loads: np.ndarray, p: list[list[int]]) -> np.ndarray:
        gl = np.array([loads[exps].sum() for exps in p], dtype=float)
        return gl / max(float(gl.mean()), 1e-9)

    return {
        "p_lin": p_lin,
        "p_grd": p_grd,
        "loads_chat_a_norm": normalize(loads_chat_a),
        "domains": {
            "chat_lin": {
                "norm": normalize(loads_chat_b),
                "gpu": gpu_ratios(loads_chat_b, p_lin),
                "lin_max": float(gpu_ratios(loads_chat_b, p_lin).max()),
            },
            "chat_grd": {
                "norm": normalize(loads_chat_b),
                "gpu": gpu_ratios(loads_chat_b, p_grd),
                "lin_max": float(gpu_ratios(loads_chat_b, p_lin).max()),
            },
            "code_grd": {
                "norm": normalize(loads_code),
                "gpu": gpu_ratios(loads_code, p_grd),
                "lin_max": float(gpu_ratios(loads_code, p_lin).max()),
            },
            "hindi_grd": {
                "norm": normalize(loads_hindi),
                "gpu": gpu_ratios(loads_hindi, p_grd),
                "lin_max": float(gpu_ratios(loads_hindi, p_lin).max()),
            },
            "vision_grd": {
                "norm": normalize(loads_vision),
                "gpu": gpu_ratios(loads_vision, p_grd),
                "lin_max": float(gpu_ratios(loads_vision, p_lin).max()),
            },
        },
    }


def draw_padlock(ax, cx: float, cy: float, color, scale: float = 1.0, zorder: int = 7) -> None:
    """Draw a crisp vector padlock icon centered at (cx, cy)."""
    bw = 0.015 * scale
    bh = 0.018 * scale
    ax.add_patch(Arc(
        (cx, cy + bh * 0.34), bw * 0.72, bh * 0.85,
        angle=0, theta1=0, theta2=180,
        edgecolor=color, linewidth=1.9 * scale, zorder=zorder,
    ))
    ax.add_patch(FancyBboxPatch(
        (cx - bw / 2.0, cy - bh * 0.56), bw, bh * 0.90,
        boxstyle="round,pad=0.0,rounding_size=0.002",
        facecolor=(*color, 0.28), edgecolor=color, linewidth=1.5 * scale, zorder=zorder,
    ))
    ax.add_patch(Circle(
        (cx, cy - bh * 0.12), 0.0020 * scale,
        facecolor=color, edgecolor="none", zorder=zorder + 1,
    ))


def bar_color_for_load(g_load: float) -> tuple[float, float, float]:
    """Color-code GPU load bar relative to 1.00x ideal."""
    if abs(g_load - 1.0) <= 0.10:
        return hex_to_rgb("#34D399")  # Emerald: balanced
    if g_load > 1.25:
        return hex_to_rgb("#F43F5E")  # Rose-red: severe bottleneck
    if g_load > 1.10:
        return hex_to_rgb("#FBBF24")  # Amber: overloaded
    if g_load < 0.75:
        return hex_to_rgb("#475569")  # Slate: severely underloaded
    return hex_to_rgb("#38BDF8")      # Sky blue: mild underload


def make_transfer_whiplash_blog(out_path: Path, dpi: int = 120) -> None:
    data = load_real_data(layer=20)
    p_lin = data["p_lin"]
    p_grd = data["p_grd"]

    phases = [
        {
            "key": "chat_lin",
            "tab": "1. LINEAR",
            "accent": "#38BDF8",
            "hot": "#F43F5E",
            "pinned": False,
            "badge_text": "LINEAR SLOTS (0..255)",
            "callout_title": "1. Linear Baseline (Chat)",
            "callout_sub": "Contiguous slots clump hot experts across G0–G7",
            "corpus_val": "0.0%",
            "corpus_label": "Linear ref (E3)",
            "corpus_color": "#94A3B8",
        },
        {
            "key": "chat_grd",
            "tab": "2. GREEDY",
            "accent": "#34D399",
            "hot": "#38BDF8",
            "pinned": False,
            "badge_text": "GREEDY (FIT ON CHAT A)",
            "callout_title": "2. Greedy Re-Packing (Chat)",
            "callout_sub": "Hot & cold experts pair — bars lock flat near 1.00×",
            "corpus_val": "+68.2%",
            "corpus_label": "Chat→Chat (E3)",
            "corpus_color": "#34D399",
        },
        {
            "key": "code_grd",
            "tab": "3. CODE",
            "accent": "#A78BFA",
            "hot": "#F43F5E",
            "pinned": True,
            "badge_text": "PINNED TO CHAT",
            "callout_title": "3. Traffic Shifts to Code",
            "callout_sub": "Python syntax shifts hot experts — gains evaporate",
            "corpus_val": "+1.7%",
            "corpus_label": "Chat→Code (E3)",
            "corpus_color": "#FBBF24",
        },
        {
            "key": "hindi_grd",
            "tab": "4. HINDI",
            "accent": "#FBBF24",
            "hot": "#EF4444",
            "pinned": True,
            "badge_text": "PINNED TO CHAT",
            "callout_title": "4. Traffic Shifts to Hindi",
            "callout_sub": "Disjoint skew swings GPUs 0.60× to 1.50×",
            "corpus_val": "-18.9%",
            "corpus_label": "Mismatch (E3)",
            "corpus_color": "#FB923C",
        },
        {
            "key": "vision_grd",
            "tab": "5. VISION",
            "accent": "#FB7185",
            "hot": "#FDE047",
            "pinned": True,
            "badge_text": "PINNED TO CHAT",
            "callout_title": "5. Vision: Worse Than Linear!",
            "callout_sub": "Disjoint image pool hurts vs. linear (1.29×)",
            "corpus_val": "-25.8%",
            "corpus_label": "Text→Image (E8)",
            "corpus_color": "#F43F5E",
        },
    ]

    # Geometry: 8 GPU columns aligned vertically with the GPU Load Bars below
    grid_x0, grid_x1 = 0.088, 0.970
    rack_y0, rack_y1 = 0.436, 0.684
    port_y = 0.710
    gpu_gap = 0.014
    total_w = (grid_x1 - grid_x0) - 7 * gpu_gap
    gpu_w = total_w / 8.0

    # 4 x 8 crisp square-ish tiles per GPU (32 experts/GPU x 8 GPUs = 256 experts)
    n_cols, n_rows = 4, 8
    inner_px = 0.005
    inner_py = 0.006
    tile_gx = 0.0035
    tile_gy = 0.0045
    tile_w = (gpu_w - 2 * inner_px - (n_cols - 1) * tile_gx) / n_cols
    tile_h = ((rack_y1 - rack_y0) - 2 * inner_py - (n_rows - 1) * tile_gy) / n_rows

    gpu_bounds = []
    gpu_cx = np.zeros(8)
    for g in range(8):
        gx0 = grid_x0 + g * (gpu_w + gpu_gap)
        gx1 = gx0 + gpu_w
        gpu_bounds.append((gx0, gx1))
        gpu_cx[g] = 0.5 * (gx0 + gx1)

    def slot_coords(p: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        xy = np.zeros((256, 2))
        gpu_of = np.zeros(256, dtype=int)
        for g in range(8):
            gx0, _ = gpu_bounds[g]
            for local_idx, e in enumerate(p[g]):
                c = local_idx % n_cols
                r = local_idx // n_cols
                cx = gx0 + inner_px + c * (tile_w + tile_gx) + tile_w * 0.5
                cy = rack_y1 - inner_py - r * (tile_h + tile_gy) - tile_h * 0.5
                xy[e] = (cx, cy)
                gpu_of[e] = g
        return xy, gpu_of

    xy_lin, gpu_lin = slot_coords(p_lin)
    xy_grd, gpu_grd = slot_coords(p_grd)

    # Top moving hot experts on Chat Half A for glowing emerald migration arcs
    chat_a_norm = data["loads_chat_a_norm"]
    moving_experts = [e for e in range(256) if gpu_lin[e] != gpu_grd[e]]
    moving_experts.sort(key=lambda e: chat_a_norm[e], reverse=True)
    highlight_movers = moving_experts[:22]

    # Precompute Bezier control points for all 256 experts
    ctrl_p1 = np.zeros((256, 2))
    ctrl_p2 = np.zeros((256, 2))
    for e in range(256):
        p0 = xy_lin[e]
        p3 = xy_grd[e]
        dx = p3[0] - p0[0]
        arch = 0.028 + 0.082 * abs(dx) + (0.010 if (e % 2 == 0) else -0.008)
        mid_y = min(max(p0[1], p3[1]) + arch, rack_y1 - 0.006)
        ctrl_p1[e] = np.array([p0[0] + dx * 0.25, mid_y])
        ctrl_p2[e] = np.array([p0[0] + dx * 0.75, mid_y])

    # 200-frame schedule @ 85 ms/frame (17.0 s seamless loop)
    # Entry: (phase_from, phase_to, u_domain, pos_u, show_arcs)
    frame_ms = 85
    schedule = []
    for _ in range(26):
        schedule.append((0, 0, 0.0, 0.0, False))
    for f in range(1, 23):
        u = ease_in_out(f / 22.0)
        schedule.append((0, 1, u, u, True))
    for _ in range(30):
        schedule.append((1, 1, 0.0, 1.0, False))
    for f in range(1, 11):
        u = ease_in_out(f / 10.0)
        schedule.append((1, 2, u, 1.0, False))
    for _ in range(26):
        schedule.append((2, 2, 0.0, 1.0, False))
    for f in range(1, 11):
        u = ease_in_out(f / 10.0)
        schedule.append((2, 3, u, 1.0, False))
    for _ in range(26):
        schedule.append((3, 3, 0.0, 1.0, False))
    for f in range(1, 11):
        u = ease_in_out(f / 10.0)
        schedule.append((3, 4, u, 1.0, False))
    for _ in range(30):
        schedule.append((4, 4, 0.0, 1.0, False))
    for f in range(1, 11):
        u = ease_in_out(f / 10.0)
        schedule.append((4, 0, u, 1.0 - u, False))

    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    cold_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.94)
    emerald_rgb = hex_to_rgb("#34D399")
    amber_rgb = hex_to_rgb("#FBBF24")
    rose_rgb = hex_to_rgb("#F43F5E")
    ts_arc = np.linspace(0.0, 1.0, 28)

    # Bar chart geometry (Center-Bottom, aligned with G0-G7)
    bar_y0 = 0.178
    bar_y1 = 0.354
    bar_ymax = 1.80

    def load_to_bar_y(val: float) -> float:
        return bar_y0 + (min(val, bar_ymax) / bar_ymax) * (bar_y1 - bar_y0)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for frame_idx, (i0, i1, u_dom, pos_u, show_arcs) in enumerate(schedule):
        ax.clear()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_facecolor(BG)
        ax.axis("off")

        ph0, ph1 = phases[i0], phases[i1]
        cur = ph0 if u_dom < 0.5 else ph1
        dom0 = data["domains"][ph0["key"]]
        dom1 = data["domains"][ph1["key"]]

        norm = (1.0 - u_dom) * dom0["norm"] + u_dom * dom1["norm"]
        gpu_loads = (1.0 - u_dom) * dom0["gpu"] + u_dom * dom1["gpu"]

        acc_rgb = lerp_rgb(hex_to_rgb(ph0["accent"]), hex_to_rgb(ph1["accent"]), u_dom)
        hot_rgb = lerp_rgb(hex_to_rgb(ph0["hot"]), hex_to_rgb(ph1["hot"]), u_dom)
        vmax = max(float(norm.max()), 4.2)

        max_g = float(gpu_loads.max())
        hot_g = int(np.argmax(gpu_loads))
        imbal_col = emerald_rgb if max_g <= 1.11 else (amber_rgb if max_g <= 1.25 else rose_rgb)

        # --- Header ---
        ax.text(
            0.030, 0.966,
            "Placement Transfer Whiplash: Static Packing Breaks",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.908,
            "Real Qwen3.6-35B-A3B (Layer 20, EP8)  •  Greedy fitted once on Chat Half A",
            color=MUTED, fontsize=9.5, ha="left", va="top",
        )

        # --- Full-width 5-phase Stepper Tabs ---
        tab_x0, tab_x1 = 0.030, 0.970
        tab_gap = 0.012
        tab_w = (tab_x1 - tab_x0 - 4 * tab_gap) / 5.0
        active_idx = i0 if u_dom < 0.5 else i1
        for idx, ph in enumerate(phases):
            tx = tab_x0 + idx * (tab_w + tab_gap)
            is_act = idx == active_idx
            pc = hex_to_rgb(ph["accent"])
            ax.add_patch(FancyBboxPatch(
                (tx, 0.808), tab_w, 0.052,
                boxstyle="round,pad=0.002,rounding_size=0.010",
                facecolor=(*pc, 0.24) if is_act else CARD,
                edgecolor=(*pc, 0.95) if is_act else EDGE,
                linewidth=1.8 if is_act else 0.9,
                zorder=4,
            ))
            ax.text(
                tx + tab_w / 2.0, 0.834, ph["tab"],
                color=TEXT if is_act else MUTED,
                fontsize=9.2, fontweight="bold",
                ha="center", va="center", zorder=5,
            )

        # --- Rack Section Label + Status / Pinned Badge ---
        ax.text(
            0.030, 0.766,
            "EP8 GPU RACKS (G0–G7)  •  256 REAL EXPERTS",
            color=MUTED, fontsize=9.2, fontweight="bold", ha="left", va="center",
        )

        is_migrating = show_arcs and (0.02 < pos_u < 0.98)
        if is_migrating:
            badge_col = emerald_rgb
            badge_txt = "RE-PACKING → GREEDY"
            show_lock = False
        elif cur["pinned"]:
            badge_col = rose_rgb if cur["key"] == "vision_grd" else amber_rgb
            badge_txt = cur["badge_text"]
            show_lock = True
        else:
            badge_col = acc_rgb
            badge_txt = cur["badge_text"]
            show_lock = False

        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.22)
        badge_w = 0.290 if not show_lock else 0.255
        badge_x0 = 0.970 - badge_w
        ax.add_patch(FancyBboxPatch(
            (badge_x0, 0.742), badge_w, 0.048,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=(*badge_col, 0.16 + (0.07 * pulse if show_lock else 0.0)),
            edgecolor=(*badge_col, 0.95),
            linewidth=1.6 if (show_lock or is_migrating) else 1.2,
            zorder=4,
        ))
        if show_lock:
            draw_padlock(ax, badge_x0 + 0.026, 0.766, badge_col, scale=0.95, zorder=6)
            ax.text(
                badge_x0 + 0.048, 0.766, badge_txt,
                color=badge_col, fontsize=9.4, fontweight="bold",
                ha="left", va="center", zorder=6,
            )
        else:
            ax.text(
                badge_x0 + badge_w / 2.0, 0.766, badge_txt,
                color=badge_col if is_migrating else TEXT,
                fontsize=9.2, fontweight="bold",
                ha="center", va="center", zorder=6,
            )

        # --- Center-Top: 8 GPU Racks (G0–G7) ---
        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            cx = gpu_cx[g]
            g_load = float(gpu_loads[g])
            g_col = bar_color_for_load(g_load)
            is_hot = g_load > 1.22

            # Top GPU header pill
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.002, port_y - 0.018), (gx1 - gx0) - 0.004, 0.036,
                boxstyle="round,pad=0.001,rounding_size=0.007",
                facecolor=(*g_col, 0.26 if is_hot else 0.15),
                edgecolor=(*g_col, 0.95 if is_hot else 0.68),
                linewidth=1.6 if is_hot else 1.0,
                zorder=5,
            ))
            ax.text(
                cx, port_y, f"G{g}",
                color=TEXT, fontsize=9.4, fontweight="bold",
                ha="center", va="center", zorder=6,
            )

            # GPU Rack enclosure
            ax.add_patch(FancyBboxPatch(
                (gx0 - 0.001, rack_y0 - 0.004), (gx1 - gx0) + 0.002, (rack_y1 - rack_y0) + 0.008,
                boxstyle="round,pad=0.001,rounding_size=0.008",
                facecolor=CARD,
                edgecolor=(*g_col, 0.78) if is_hot else EDGE,
                linewidth=1.5 if is_hot else 0.9,
                zorder=1,
            ))

        # Glowing emerald migration arcs during Phase 1 -> 2 glide
        if show_arcs and 0.01 < pos_u < 0.99:
            arc_alpha = np.sin(np.pi * pos_u)
            for rank, e in enumerate(highlight_movers):
                pts = cubic_bezier(xy_lin[e], ctrl_p1[e], ctrl_p2[e], xy_grd[e], ts_arc)
                a_col = emerald_rgb if rank < 12 else hex_to_rgb("#38BDF8")
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=(*a_col, 0.16 * arc_alpha), linewidth=4.6, zorder=6,
                )
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=(*a_col, 0.68 * arc_alpha), linewidth=1.4, zorder=7,
                )

        # Draw all 256 real expert tiles
        for e in range(256):
            if pos_u <= 0.0:
                cx, cy = xy_lin[e]
            elif pos_u >= 1.0:
                cx, cy = xy_grd[e]
            else:
                stagger = (e % 16) * 0.012
                local_t = ease_in_out((pos_u - stagger) / max(1.0 - 15 * 0.012, 0.5))
                pos = cubic_bezier(
                    xy_lin[e], ctrl_p1[e], ctrl_p2[e], xy_grd[e], np.array([local_t])
                )[0]
                cx, cy = float(pos[0]), float(pos[1])

            v = float(norm[e])
            heat = np.clip((v - 0.25) / (vmax * 0.60), 0.0, 1.0) ** 0.72
            if heat < 0.56:
                col = lerp_rgb(cold_rgb, acc_rgb, heat / 0.56)
            else:
                col = lerp_rgb(acc_rgb, hot_rgb, (heat - 0.56) / 0.44)

            is_hot_tile = v > vmax * 0.62
            if is_hot_tile:
                col = lerp_rgb(col, white_rgb, 0.34)

            in_flight = show_arcs and (0.02 < pos_u < 0.98) and (e in highlight_movers)
            z_tile = 9 if in_flight else (5 if is_hot_tile else 3)

            if in_flight:
                ax.add_patch(Circle(
                    (cx, cy), tile_w * 0.65,
                    facecolor=(*emerald_rgb, 0.32), edgecolor="none", zorder=8,
                ))
            elif is_hot_tile:
                ax.add_patch(Circle(
                    (cx, cy), tile_w * 0.58,
                    facecolor=(*hot_rgb, 0.26), edgecolor="none", zorder=4,
                ))

            ax.add_patch(FancyBboxPatch(
                (cx - tile_w * 0.46, cy - tile_h * 0.44), tile_w * 0.92, tile_h * 0.88,
                boxstyle="round,pad=0.0,rounding_size=0.0028",
                facecolor=col,
                edgecolor=(*white_rgb, 0.88) if (is_hot_tile or in_flight) else "none",
                linewidth=0.9 if (is_hot_tile or in_flight) else 0.0,
                zorder=z_tile,
            ))

        # --- Center-Bottom: GPU Load Bars (Tokens / mean) ---
        ax.text(
            grid_x0, 0.408,
            "LIVE GPU LOAD (TOKENS / MEAN)  •  DASHED = 1.00× IDEAL",
            color=MUTED, fontsize=9.0, fontweight="bold", ha="left", va="center",
        )

        # Bar panel card
        ax.add_patch(FancyBboxPatch(
            (grid_x0 - 0.008, 0.144), (grid_x1 - grid_x0) + 0.016, 0.244,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=CARD, edgecolor=EDGE, linewidth=0.9, zorder=1,
        ))

        # Baseline + reference gridlines (0.5x, 1.5x)
        ax.plot([grid_x0, grid_x1], [bar_y0, bar_y0], color=EDGE, linewidth=1.1, zorder=2)
        for ref_v in (0.5, 1.5):
            ry = load_to_bar_y(ref_v)
            ax.plot(
                [grid_x0, grid_x1], [ry, ry],
                color=(*hex_to_rgb(EDGE), 0.75), linewidth=0.8, linestyle=":", zorder=2,
            )
            ax.text(
                grid_x0 - 0.016, ry, f"{ref_v:.1f}×",
                color=MUTED, fontsize=9.0, fontfamily=MONO, ha="right", va="center", zorder=3,
            )

        # Ideal 1.00x dashed line
        ideal_y = load_to_bar_y(1.0)
        is_flat = max_g <= 1.11
        ideal_col = emerald_rgb if is_flat else hex_to_rgb("#CBD5E1")
        ax.plot(
            [grid_x0, grid_x1], [ideal_y, ideal_y],
            color=(*ideal_col, 0.92 if is_flat else 0.68),
            linewidth=1.8 if is_flat else 1.3,
            linestyle=(0, (5, 4)),
            zorder=5,
        )
        ax.text(
            grid_x0 - 0.016, ideal_y, "1.0×",
            color=ideal_col, fontsize=9.0, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=6,
        )

        # Draw 8 vertical GPU load bars
        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            cx = gpu_cx[g]
            g_load = float(gpu_loads[g])
            b_col = bar_color_for_load(g_load)
            b_top = load_to_bar_y(g_load)
            b_h = max(0.010, b_top - bar_y0)
            b_w = (gx1 - gx0) * 0.68
            is_bottleneck = g_load > 1.25

            ax.add_patch(FancyBboxPatch(
                (cx - b_w / 2.0, bar_y0), b_w, b_h,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor=(*b_col, 0.90),
                edgecolor=(*white_rgb, 0.88) if is_bottleneck else (*b_col, 1.0),
                linewidth=1.4 if is_bottleneck else 0.6,
                zorder=4,
            ))

            # Crisp readable bar value above each bar (dark pill backdrop)
            ax.text(
                cx, b_top + 0.009, f"{g_load:.2f}×",
                color=b_col if (is_bottleneck or is_flat) else TEXT,
                fontsize=9.2, fontfamily=MONO, fontweight="bold",
                ha="center", va="bottom",
                bbox=dict(facecolor=CARD, edgecolor="none", pad=1.3, alpha=0.92),
                zorder=7,
            )

            # GPU label below baseline
            ax.text(
                cx, bar_y0 - 0.018, f"G{g}",
                color=TEXT if g == hot_g else MUTED,
                fontsize=9.2, fontfamily=MONO,
                fontweight="bold" if g == hot_g else "normal",
                ha="center", va="center", zorder=6,
            )

        # --- Full-Width Bottom Callout Strip ---
        corp_col = hex_to_rgb(cur["corpus_color"])
        strip_edge = rose_rgb if cur["key"] == "vision_grd" else acc_rgb
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.022), 0.940, 0.100,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*strip_edge, 0.82), linewidth=1.6, zorder=4,
        ))

        # Left: Phase title & insight
        ax.text(
            0.048, 0.092, cur["callout_title"],
            color=acc_rgb, fontsize=11.4, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            0.048, 0.048, cur["callout_sub"],
            color=TEXT, fontsize=9.4,
            ha="left", va="center", zorder=5,
        )

        # Vertical divider 1
        ax.plot([0.562, 0.562], [0.036, 0.108], color=EDGE, linewidth=1.1, zorder=5)

        # Mid-Right: Layer 20 GPU max/mean
        ax.text(
            0.732, 0.092, f"{max_g:.2f}×",
            color=imbal_col, fontsize=12.5, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )
        ax.text(
            0.732, 0.048, "L20 GPU max/mean",
            color=MUTED, fontsize=9.0, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        # Vertical divider 2
        ax.plot([0.752, 0.752], [0.036, 0.108], color=EDGE, linewidth=1.1, zorder=5)

        # Far-Right: Corpus E3/E8 recovery
        ax.text(
            0.952, 0.092, cur["corpus_val"],
            color=corp_col, fontsize=12.5, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=5,
        )
        ax.text(
            0.952, 0.048, cur["corpus_label"],
            color=corp_col if cur["key"] in ("chat_grd", "vision_grd") else MUTED,
            fontsize=9.0, fontweight="bold",
            ha="right", va="center", zorder=5,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/blog/transfer_whiplash.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    make_transfer_whiplash_blog(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
