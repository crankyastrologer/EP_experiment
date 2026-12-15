"""Generate Animation 2B ("Placement Transfer Whiplash") for Part 2 §2–3 (E3 + E8).

Visualizes real Qwen3.6-35B-A3B Layer-20 routing (256 experts, EP8, cost(n)=n)
using `moe_ep.placement.linear` and `moe_ep.placement.greedy` fitted on Chat Half A:
  1. Naive `linear` on Chat (Held-out Half B)
  2. Greedy Re-Packing (Fit on Chat Half A): experts physically glide along
     glowing curved arcs into balanced GPU slots -> bars lock flat emerald
  3. Traffic shifts to Code (Placement pinned to Chat) -> balance evaporates
  4. Traffic shifts to Hindi (Placement pinned to Chat) -> lopsided swings
  5. Traffic shifts to Vision / Image tokens (Placement pinned to Chat) ->
     actively worse than naive `linear`!

Outputs both `.webp` and `.gif` matching the obsidian-dark architectural theme
of `make_router_gif.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle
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
    bw = 0.014 * scale
    bh = 0.017 * scale
    # Shackle arc
    ax.add_patch(Arc(
        (cx, cy + bh * 0.35), bw * 0.72, bh * 0.85,
        angle=0, theta1=0, theta2=180,
        edgecolor=color, linewidth=2.0 * scale, zorder=zorder,
    ))
    # Body
    ax.add_patch(FancyBboxPatch(
        (cx - bw / 2, cy - bh * 0.55), bw, bh * 0.90,
        boxstyle="round,pad=0.0,rounding_size=0.002",
        facecolor=(*color, 0.28), edgecolor=color, linewidth=1.6 * scale, zorder=zorder,
    ))
    # Keyhole dot
    ax.add_patch(Circle((cx, cy - bh * 0.12), 0.0018 * scale, facecolor=color, edgecolor="none", zorder=zorder + 1))


def bar_color_for_load(g_load: float, is_balanced_phase: bool) -> tuple[float, float, float]:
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


def make_transfer_whiplash(base_path: Path, dpi: int = 125) -> None:
    data = load_real_data(layer=20)
    p_lin = data["p_lin"]
    p_grd = data["p_grd"]

    # 5 Story Phases
    phases = [
        {
            "key": "chat_lin",
            "tab": "1. LINEAR",
            "accent": "#38BDF8",
            "hot": "#F43F5E",
            "pinned": False,
            "mode_title": "PLACEMENT: LINEAR (0..255)",
            "mode_sub": "Default contiguous slots • Chat Half B",
            "corpus_pair": "Linear baseline",
            "corpus_val": "0.0%",
            "corpus_note": "Unpacked reference (40-layer E3)",
            "corpus_color": "#94A3B8",
            "caption_title": "1. Default Linear Packing (Chat)",
            "caption_body": "Experts sit in contiguous slots 0..255.\nHot experts clump, skewing GPU load.",
        },
        {
            "key": "chat_grd",
            "tab": "2. GREEDY",
            "accent": "#34D399",
            "hot": "#38BDF8",
            "pinned": False,
            "mode_title": "PLACEMENT: GREEDY (CHAT A)",
            "mode_sub": "Re-packed on Chat Half A • Eval Chat B",
            "corpus_pair": "Chat → Chat",
            "corpus_val": "+68.2%",
            "corpus_note": "Corpus E3 recovery — imbalance slashed",
            "corpus_color": "#34D399",
            "caption_title": "2. Greedy Re-Packing Works In-Domain",
            "caption_body": "Hot & cold experts pair across G0–G7.\nGPU bars lock near the 1.00× ideal line.",
        },
        {
            "key": "code_grd",
            "tab": "3. CODE",
            "accent": "#A78BFA",
            "hot": "#F43F5E",
            "pinned": True,
            "mode_title": "PLACEMENT PINNED TO CHAT",
            "mode_sub": "Experts stay fixed • Traffic shifts to Code",
            "corpus_pair": "Chat → Code",
            "corpus_val": "+1.7%",
            "corpus_note": "Corpus E3 recovery — gains evaporate",
            "corpus_color": "#FBBF24",
            "caption_title": "3. Traffic Shifts to Code (Pinned!)",
            "caption_body": "Different experts light up for Python.\nBalanced Chat slots warp back out of sync.",
        },
        {
            "key": "hindi_grd",
            "tab": "4. HINDI",
            "accent": "#FBBF24",
            "hot": "#EF4444",
            "pinned": True,
            "mode_title": "PLACEMENT PINNED TO CHAT",
            "mode_sub": "Experts stay fixed • Traffic shifts to Hindi",
            "corpus_pair": "Hindi → Chat",
            "corpus_val": "-18.9%",
            "corpus_note": "Cross-domain mismatch (Chat→Hindi +12.3%)",
            "corpus_color": "#FB923C",
            "caption_title": "4. Traffic Shifts to Hindi (Pinned!)",
            "caption_body": "Extreme skew hits a disjoint expert set.\nGPU bars swing wildly from 0.60× to 1.50×.",
        },
        {
            "key": "vision_grd",
            "tab": "5. VISION",
            "accent": "#FB7185",
            "hot": "#FDE047",
            "pinned": True,
            "mode_title": "PLACEMENT PINNED TO CHAT",
            "mode_sub": "Experts stay fixed • Image tokens arrive",
            "corpus_pair": "Text → Image",
            "corpus_val": "-25.8%",
            "corpus_note": "Corpus E8 recovery — actively hurts!",
            "corpus_color": "#F43F5E",
            "caption_title": "5. Vision Tokens: Worse Than Linear!",
            "caption_body": "Image patches route to a disjoint pool.\nChat packing hurts vs. naive linear (1.29×).",
        },
    ]

    # Geometry: Right Stage (8 GPU Racks + Large Load Bars)
    grid_x0, grid_x1 = 0.362, 0.968
    rack_y0, rack_y1 = 0.435, 0.748
    port_y = 0.774
    gpu_gap = 0.012
    total_w = (grid_x1 - grid_x0) - 7 * gpu_gap
    gpu_w = total_w / 8.0
    inner_pad = 0.005
    col_gap = 0.004
    col_w = (gpu_w - 2 * inner_pad - col_gap) / 2.0
    row_h = (rack_y1 - rack_y0) / 16.0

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
                c = local_idx % 2
                r = local_idx // 2
                cx = gx0 + inner_pad + (col_w * 0.5 if c == 0 else col_w + col_gap + col_w * 0.5)
                cy = rack_y1 - (r + 0.5) * row_h
                xy[e] = (cx, cy)
                gpu_of[e] = g
        return xy, gpu_of

    xy_lin, gpu_lin = slot_coords(p_lin)
    xy_grd, gpu_grd = slot_coords(p_grd)

    # Identify top moving hot experts on Chat Half A for glowing migration arcs
    chat_a_norm = data["loads_chat_a_norm"]
    moving_experts = [e for e in range(256) if gpu_lin[e] != gpu_grd[e]]
    moving_experts.sort(key=lambda e: chat_a_norm[e], reverse=True)
    highlight_movers = moving_experts[:22]

    # Precompute Bezier control points for all 256 experts (used during 0->1 glide and 4->0 reset)
    ctrl_p1 = np.zeros((256, 2))
    ctrl_p2 = np.zeros((256, 2))
    for e in range(256):
        p0 = xy_lin[e]
        p3 = xy_grd[e]
        dx = p3[0] - p0[0]
        # Arch height scales with horizontal jump distance; keep cleanly below G0-G7 header pills
        arch = 0.032 + 0.095 * abs(dx) + (0.012 if (e % 2 == 0) else -0.010)
        mid_y = max(p0[1], p3[1]) + arch
        mid_y = min(mid_y, rack_y1 - 0.008)
        ctrl_p1[e] = np.array([p0[0] + dx * 0.25, mid_y])
        ctrl_p2[e] = np.array([p0[0] + dx * 0.75, mid_y])

    # Build smooth 240-frame schedule at 75 ms/frame (18.0 seconds)
    # Each entry: (phase_from, phase_to, u_domain, pos_u, show_arcs)
    # pos_u = 0.0 -> linear positions; pos_u = 1.0 -> greedy positions
    frame_ms = 75
    schedule = []

    # Phase 0 hold (Linear on Chat B)
    for _ in range(30):
        schedule.append((0, 0, 0.0, 0.0, False))
    # Transition 0 -> 1 (Physical Greedy Re-Packing glide!)
    for f in range(1, 23):
        u = ease_in_out(f / 22.0)
        schedule.append((0, 1, u, u, True))
    # Phase 1 hold (Greedy on Chat B)
    for _ in range(34):
        schedule.append((1, 1, 0.0, 1.0, False))
    # Transition 1 -> 2 (Code shift, pinned!)
    for f in range(1, 15):
        u = ease_in_out(f / 14.0)
        schedule.append((1, 2, u, 1.0, False))
    # Phase 2 hold (Code)
    for _ in range(32):
        schedule.append((2, 2, 0.0, 1.0, False))
    # Transition 2 -> 3 (Hindi shift, pinned!)
    for f in range(1, 15):
        u = ease_in_out(f / 14.0)
        schedule.append((2, 3, u, 1.0, False))
    # Phase 3 hold (Hindi)
    for _ in range(32):
        schedule.append((3, 3, 0.0, 1.0, False))
    # Transition 3 -> 4 (Vision shift, pinned!)
    for f in range(1, 15):
        u = ease_in_out(f / 14.0)
        schedule.append((3, 4, u, 1.0, False))
    # Phase 4 hold (Vision)
    for _ in range(36):
        schedule.append((4, 4, 0.0, 1.0, False))
    # Transition 4 -> 0 (Clean reset to Linear for seamless loop)
    for f in range(1, 13):
        u = ease_in_out(f / 12.0)
        schedule.append((4, 0, u, 1.0 - u, False))

    fig = plt.figure(figsize=(12.0, 6.75), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    cold_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.94)
    emerald_rgb = hex_to_rgb("#34D399")
    amber_rgb = hex_to_rgb("#FBBF24")
    rose_rgb = hex_to_rgb("#F43F5E")
    ts_arc = np.linspace(0.0, 1.0, 28)

    # Bar chart geometry (Right Bottom)
    bar_y0 = 0.110
    bar_y1 = 0.355
    bar_ymax = 1.80  # accommodates up to 1.50x + label comfortably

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
        lin_ref_max = (1.0 - u_dom) * dom0["lin_max"] + u_dom * dom1["lin_max"]

        acc_rgb = lerp_rgb(hex_to_rgb(ph0["accent"]), hex_to_rgb(ph1["accent"]), u_dom)
        hot_rgb = lerp_rgb(hex_to_rgb(ph0["hot"]), hex_to_rgb(ph1["hot"]), u_dom)
        vmax = max(float(norm.max()), 4.2)

        # --- Top Title & Subtitle ---
        ax.text(
            0.030, 0.962,
            "Placement Transfer Whiplash: Static Packing Breaks Under Domain Shift",
            color=TEXT, fontsize=15.4, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.910,
            "Real Qwen3.6-35B-A3B routing (Layer 20, 256 experts, EP8, cost(n)=n)  •  Greedy fitted once on Chat Half A",
            color=MUTED, fontsize=8.9, ha="left", va="top",
        )

        # --- Top-Right 5-Phase Stepper Tabs ---
        tab_x0, tab_x1 = 0.362, 0.968
        tab_gap = 0.009
        tab_w = (tab_x1 - tab_x0 - 4 * tab_gap) / 5.0
        active_idx = i0 if u_dom < 0.5 else i1
        for idx, ph in enumerate(phases):
            tx = tab_x0 + idx * (tab_w + tab_gap)
            is_act = idx == active_idx
            pc = hex_to_rgb(ph["accent"])
            ax.add_patch(FancyBboxPatch(
                (tx, 0.834), tab_w, 0.036,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=(*pc, 0.22) if is_act else CARD,
                edgecolor=(*pc, 0.95) if is_act else EDGE,
                linewidth=1.6 if is_act else 0.8,
                zorder=4,
            ))
            ax.text(
                tx + tab_w / 2.0, 0.852, ph["tab"],
                color=TEXT if is_act else MUTED,
                fontsize=8.3, fontweight="bold" if is_act else "normal",
                ha="center", va="center", zorder=5,
            )

        # =====================================================================
        # LEFT TELEMETRY COLUMN (x = 0.030 .. 0.312)
        # =====================================================================
        lx0, lw = 0.030, 0.282

        # 1) Placement Status / Lock Badge (y = 0.728 .. 0.818)
        is_migrating = show_arcs and (0.02 < pos_u < 0.98)
        if is_migrating:
            badge_col = emerald_rgb
            badge_title = "RE-PACKING → GREEDY"
            badge_sub = "Hot & cold experts gliding across G0–G7"
            show_lock = False
        elif cur["pinned"]:
            badge_col = rose_rgb if cur["key"] == "vision_grd" else amber_rgb
            badge_title = cur["mode_title"]
            badge_sub = cur["mode_sub"]
            show_lock = True
        else:
            badge_col = acc_rgb
            badge_title = cur["mode_title"]
            badge_sub = cur["mode_sub"]
            show_lock = False

        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.22)
        ax.add_patch(FancyBboxPatch(
            (lx0, 0.728), lw, 0.088,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=(*badge_col, 0.13 + (0.06 * pulse if show_lock else 0.0)),
            edgecolor=(*badge_col, 0.92),
            linewidth=1.7 if (show_lock or is_migrating) else 1.2,
            zorder=4,
        ))
        text_x = lx0 + (0.044 if show_lock else 0.016)
        if show_lock:
            draw_padlock(ax, lx0 + 0.022, 0.774, badge_col, scale=1.05, zorder=6)
        ax.text(
            text_x, 0.788, badge_title,
            color=badge_col if (show_lock or is_migrating) else TEXT,
            fontsize=9.3, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            text_x, 0.752, badge_sub,
            color=MUTED, fontsize=8.0, ha="left", va="center", zorder=5,
        )

        # 2) Live Layer-20 Imbalance Card (y = 0.495 .. 0.705)
        max_g = float(gpu_loads.max())
        min_g = float(gpu_loads.min())
        hot_g = int(np.argmax(gpu_loads))
        cold_g = int(np.argmin(gpu_loads))
        imbal_col = emerald_rgb if max_g <= 1.11 else (amber_rgb if max_g <= 1.25 else rose_rgb)

        ax.add_patch(FancyBboxPatch(
            (lx0, 0.495), lw, 0.208,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=CARD, edgecolor=(*imbal_col, 0.75), linewidth=1.4, zorder=4,
        ))
        ax.text(
            lx0 + 0.016, 0.684, "LIVE LAYER-20 GPU IMBALANCE",
            color=MUTED, fontsize=8.0, fontweight="bold", ha="left", va="top", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.618, f"{max_g:.2f}×",
            color=imbal_col, fontsize=27.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            lx0 + 0.145, 0.625, "max / mean",
            color=TEXT, fontsize=9.2, fontweight="bold", ha="left", va="center", zorder=5,
        )
        ax.text(
            lx0 + 0.145, 0.596, "(ideal = 1.00×)",
            color=MUTED, fontsize=8.0, fontfamily=MONO, ha="left", va="center", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.552,
            f"Peak: G{hot_g} ({max_g:.2f}×)   Min: G{cold_g} ({min_g:.2f}×)",
            color=TEXT, fontsize=8.3, fontfamily=MONO, ha="left", va="center", zorder=5,
        )
        if cur["key"] == "chat_lin":
            ref_txt = "Baseline linear placement on Chat B"
            ref_col = MUTED
        elif max_g > lin_ref_max + 0.003:
            ref_txt = f"Worse than naive linear ({lin_ref_max:.2f}×)!"
            ref_col = rose_rgb
        else:
            ref_txt = f"vs. naive linear on same traffic: {lin_ref_max:.2f}×"
            ref_col = emerald_rgb if cur["key"] == "chat_grd" else MUTED
        ax.text(
            lx0 + 0.016, 0.518, ref_txt,
            color=ref_col, fontsize=8.0, fontweight="bold" if ref_col == rose_rgb else "normal",
            ha="left", va="center", zorder=5,
        )

        # 3) Corpus-Level E3 / E8 Recovery Card (y = 0.268 .. 0.472)
        corp_col = hex_to_rgb(cur["corpus_color"])
        ax.add_patch(FancyBboxPatch(
            (lx0, 0.268), lw, 0.202,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=CARD, edgecolor=(*corp_col, 0.78), linewidth=1.4, zorder=4,
        ))
        ax.text(
            lx0 + 0.016, 0.452, "CORPUS RECOVERY (E3 / E8, 40 LAYERS)",
            color=MUTED, fontsize=7.8, fontweight="bold", ha="left", va="top", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.415, cur["corpus_pair"],
            color=TEXT, fontsize=10.5, fontweight="bold", ha="left", va="top", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.345, cur["corpus_val"],
            color=corp_col, fontsize=24.0, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.292, cur["corpus_note"],
            color=corp_col if cur["key"] in ("chat_grd", "vision_grd") else MUTED,
            fontsize=8.0, fontweight="bold" if cur["key"] == "vision_grd" else "normal",
            ha="left", va="center", zorder=5,
        )

        # 4) Bottom-Left Narrative Caption Card (y = 0.080 .. 0.245)
        ax.add_patch(FancyBboxPatch(
            (lx0, 0.080), lw, 0.162,
            boxstyle="round,pad=0.003,rounding_size=0.011",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.70), linewidth=1.2, zorder=4,
        ))
        ax.text(
            lx0 + 0.016, 0.222, cur["caption_title"],
            color=acc_rgb, fontsize=9.8, fontweight="bold", ha="left", va="top", zorder=5,
        )
        ax.text(
            lx0 + 0.016, 0.180, cur["caption_body"],
            color=TEXT, fontsize=8.5, ha="left", va="top", linespacing=1.48, zorder=5,
        )

        # =====================================================================
        # RIGHT TOP: 8 GPU RACKS (G0–G7) + 256 REAL EXPERT TILES
        # =====================================================================
        ax.text(
            grid_x0, 0.806,
            "EP8 GPU RACKS (G0–G7)  •  256 REAL EXPERTS (2 × 16 PER GPU)",
            color=MUTED, fontsize=8.2, fontweight="bold", ha="left", va="center",
        )

        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            cx = gpu_cx[g]
            g_load = float(gpu_loads[g])
            g_col = bar_color_for_load(g_load, cur["key"] == "chat_grd")
            is_hot = g_load > 1.22

            # Top GPU header pill
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.001, port_y - 0.015), (gx1 - gx0) - 0.002, 0.030,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=(*g_col, 0.24 if is_hot else 0.14),
                edgecolor=(*g_col, 0.95 if is_hot else 0.65),
                linewidth=1.5 if is_hot else 1.0,
                zorder=5,
            ))
            ax.text(
                cx, port_y, f"G{g}",
                color=TEXT, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=6,
            )

            # GPU Rack enclosure
            ax.add_patch(FancyBboxPatch(
                (gx0 - 0.001, rack_y0 - 0.006), (gx1 - gx0) + 0.002, (rack_y1 - rack_y0) + 0.012,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=CARD,
                edgecolor=(*g_col, 0.72) if is_hot else EDGE,
                linewidth=1.4 if is_hot else 0.9,
                zorder=1,
            ))

        # Draw glowing migration Bezier arcs for top hot experts during Phase 1 -> 2 glide
        if show_arcs and 0.01 < pos_u < 0.99:
            arc_alpha = np.sin(np.pi * pos_u)
            for rank, e in enumerate(highlight_movers):
                p0 = xy_lin[e]
                p3 = xy_grd[e]
                pts = cubic_bezier(p0, ctrl_p1[e], ctrl_p2[e], p3, ts_arc)
                a_col = emerald_rgb if rank < 10 else hex_to_rgb("#38BDF8")
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=(*a_col, 0.14 * arc_alpha), linewidth=4.2, zorder=6,
                )
                ax.plot(
                    pts[:, 0], pts[:, 1],
                    color=(*a_col, 0.62 * arc_alpha), linewidth=1.2, zorder=7,
                )

        # Draw all 256 expert tiles (interpolated along curved arcs when pos_u in (0, 1))
        for e in range(256):
            if pos_u <= 0.0:
                cx, cy = xy_lin[e]
            elif pos_u >= 1.0:
                cx, cy = xy_grd[e]
            else:
                # Subtle stagger by expert rank during glide so motion feels organic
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
                col = lerp_rgb(col, white_rgb, 0.32)

            in_flight = show_arcs and (0.02 < pos_u < 0.98) and (e in highlight_movers)
            z_tile = 9 if in_flight else (5 if is_hot_tile else 3)

            if in_flight:
                ax.add_patch(Circle((cx, cy), col_w * 0.58, facecolor=(*emerald_rgb, 0.30), edgecolor="none", zorder=8))
            elif is_hot_tile:
                ax.add_patch(Circle((cx, cy), col_w * 0.50, facecolor=(*hot_rgb, 0.24), edgecolor="none", zorder=4))

            ax.add_patch(FancyBboxPatch(
                (cx - col_w * 0.42, cy - row_h * 0.36), col_w * 0.84, row_h * 0.72,
                boxstyle="round,pad=0.0,rounding_size=0.0025",
                facecolor=col,
                edgecolor=(*white_rgb, 0.85) if (is_hot_tile or in_flight) else "none",
                linewidth=0.8 if (is_hot_tile or in_flight) else 0.0,
                zorder=z_tile,
            ))

        # =====================================================================
        # RIGHT BOTTOM: LARGE GPU LOAD BARS (TOKENS / MEAN) + 1.00× IDEAL LINE
        # =====================================================================
        ax.text(
            grid_x0, 0.388,
            "LIVE LAYER-20 GPU LOAD (TOKENS / MEAN)  •  DASHED LINE = 1.00× IDEAL",
            color=MUTED, fontsize=8.2, fontweight="bold", ha="left", va="center",
        )

        # Bar panel background card
        ax.add_patch(FancyBboxPatch(
            (grid_x0 - 0.006, 0.080), (grid_x1 - grid_x0) + 0.012, 0.292,
            boxstyle="round,pad=0.002,rounding_size=0.010",
            facecolor=CARD, edgecolor=EDGE, linewidth=0.9, zorder=1,
        ))

        # Subtle horizontal gridlines (0.5x, 1.5x) & baseline (0.0x)
        ax.plot([grid_x0, grid_x1], [bar_y0, bar_y0], color=EDGE, linewidth=1.0, zorder=2)
        for ref_v in (0.5, 1.5):
            ry = load_to_bar_y(ref_v)
            ax.plot([grid_x0, grid_x1], [ry, ry], color=(*hex_to_rgb(EDGE), 0.75), linewidth=0.7, linestyle=":", zorder=2)
            ax.text(
                grid_x0 - 0.012, ry, f"{ref_v:.1f}×",
                color=MUTED, fontsize=7.0, fontfamily=MONO, ha="right", va="center", zorder=3,
            )

        # Ideal 1.00x dashed line
        ideal_y = load_to_bar_y(1.0)
        is_flat = max_g <= 1.11
        ideal_col = emerald_rgb if is_flat else hex_to_rgb("#CBD5E1")
        ax.plot(
            [grid_x0, grid_x1], [ideal_y, ideal_y],
            color=(*ideal_col, 0.90 if is_flat else 0.65),
            linewidth=1.6 if is_flat else 1.2,
            linestyle=(0, (5, 4)),
            zorder=5,
        )
        ax.text(
            grid_x0 - 0.012, ideal_y, "1.0×",
            color=ideal_col, fontsize=7.5, fontfamily=MONO, fontweight="bold",
            ha="right", va="center", zorder=6,
        )

        # Draw each GPU's vertical bar
        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            cx = gpu_cx[g]
            g_load = float(gpu_loads[g])
            b_col = bar_color_for_load(g_load, cur["key"] == "chat_grd")
            b_top = load_to_bar_y(g_load)
            b_h = max(0.008, b_top - bar_y0)
            b_w = (gx1 - gx0) * 0.72

            # Glow border on severe bottleneck bar
            is_bottleneck = g_load > 1.25
            ax.add_patch(FancyBboxPatch(
                (cx - b_w / 2.0, bar_y0), b_w, b_h,
                boxstyle="round,pad=0.0,rounding_size=0.005",
                facecolor=(*b_col, 0.88),
                edgecolor=(*white_rgb, 0.85) if is_bottleneck else (*b_col, 1.0),
                linewidth=1.3 if is_bottleneck else 0.6,
                zorder=4,
            ))

            # Value label right above each bar (dark pill backdrop so 1.0x dashed line never strikes through)
            ax.text(
                cx, b_top + 0.010, f"{g_load:.2f}×",
                color=b_col if (is_bottleneck or is_flat) else TEXT,
                fontsize=8.2, fontfamily=MONO,
                fontweight="bold" if (is_bottleneck or g == hot_g or is_flat) else "normal",
                ha="center", va="bottom",
                bbox=dict(facecolor=CARD, edgecolor="none", pad=1.2, alpha=0.92),
                zorder=7,
            )

            # GPU label below baseline
            ax.text(
                cx, bar_y0 - 0.015, f"G{g}",
                color=TEXT if g == hot_g else MUTED,
                fontsize=8.0, fontfamily=MONO,
                fontweight="bold" if g == hot_g else "normal",
                ha="center", va="center", zorder=6,
            )

        # --- Footer Legend ---
        ax.text(
            0.030, 0.032,
            "Tile brightness = Layer-20 expert load  •  Bars = live Layer-20 GPU load / mean  •  Corpus E3/E8 = 40-layer recovery vs. naive linear",
            color=MUTED, fontsize=7.9, ha="left", va="center",
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/gifs/transfer_whiplash")
    ap.add_argument("--dpi", type=int, default=125)
    args = ap.parse_args()
    make_transfer_whiplash(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
