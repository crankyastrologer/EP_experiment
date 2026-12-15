"""Generate blog-native (8.0 x 5.4 in, 960x648) architectural diagram of
Qwen3.6-35B-A3B-FP8 matching the obsidian-dark circuit style of the blog animations.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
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
CARD2 = "#131C30"
EDGE = "#1E293B"
TEXT = "#F8FAFC"
MUTED = "#94A3B8"
CYAN = "#38BDF8"
VIOLET = "#A78BFA"
EMERALD = "#34D399"
AMBER = "#FBBF24"
CORAL = "#FB7185"


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def bezier(p0, p1, p2, p3, n=40):
    t = np.linspace(0.0, 1.0, n)[:, None]
    omt = 1.0 - t
    return (omt**3) * p0 + 3 * (omt**2) * t * p1 + 3 * omt * (t**2) * p2 + (t**3) * p3


def arrow_h(ax, x0, x1, y, color, lw=1.8):
    ax.plot([x0, x1], [y, y], color=color, linewidth=lw, zorder=4)
    ax.scatter([x1], [y], marker=">", s=32, color=color, zorder=5)


def arrow_v(ax, x, y0, y1, color, lw=1.8):
    ax.plot([x, x], [y0, y1], color=color, linewidth=lw, zorder=4)
    ax.scatter([x], [y1], marker="v" if y1 < y0 else "^", s=32, color=color, zorder=5)


def box(ax, x, y, w, h, fc=CARD, ec=EDGE, lw=1.3, r=0.012, z=3):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    ))


def make_qwen_arch(out_path: Path, dpi: int = 120) -> None:
    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    c_cyan = hex_to_rgb(CYAN)
    c_violet = hex_to_rgb(VIOLET)
    c_emerald = hex_to_rgb(EMERALD)
    c_amber = hex_to_rgb(AMBER)
    c_coral = hex_to_rgb(CORAL)

    # --- Header ---
    ax.text(0.032, 0.958, "Qwen3.6-35B-A3B Architecture: Per-Layer MoE Routing",
            color=TEXT, fontsize=14.2, fontweight="bold", ha="left", va="top")
    ax.text(0.032, 0.902, "35B total params (~3B active / token)  •  40 MoE layers  •  256 routed + 1 shared expert",
            color=MUTED, fontsize=9.5, ha="left", va="top")

    # =========================================================================
    # LEFT COLUMN: Inputs (Text + Vision -> Unified Token Stream -> 40-Layer Stack)
    # =========================================================================
    ax.text(0.032, 0.835, "1. UNIFIED INPUTS", color=MUTED, fontsize=9.0, fontweight="bold", va="top")

    # Text box
    box(ax, 0.032, 0.725, 0.135, 0.075, fc=(*c_cyan, 0.12), ec=(*c_cyan, 0.85), lw=1.4)
    ax.text(0.0995, 0.774, "Text Tokens", color=TEXT, fontsize=9.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.0995, 0.744, "chat / code / hi", color=CYAN, fontsize=8.4, fontfamily=MONO, ha="center", va="center", zorder=5)

    # Vision box
    box(ax, 0.182, 0.725, 0.155, 0.075, fc=(*c_coral, 0.12), ec=(*c_coral, 0.85), lw=1.4)
    ax.text(0.2595, 0.774, "Vision Encoder", color=TEXT, fontsize=9.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.2595, 0.744, "img -> patches", color=CORAL, fontsize=8.4, fontfamily=MONO, ha="center", va="center", zorder=5)

    # Merge arrows into Interleaved Stream
    for x_src, col in [(0.0995, CYAN), (0.2595, CORAL)]:
        pts = bezier(np.array([x_src, 0.722]), np.array([x_src, 0.678]),
                     np.array([0.185, 0.678]), np.array([0.185, 0.650]))
        ax.plot(pts[:, 0], pts[:, 1], color=col, linewidth=1.6, zorder=3)
    ax.scatter([0.185], [0.650], marker="v", s=30, color=TEXT, zorder=5)

    # Token Stream pill
    box(ax, 0.032, 0.585, 0.305, 0.060, fc=CARD2, ec=(*c_cyan, 0.65), lw=1.3)
    ax.text(0.1845, 0.623, "Interleaved Token Stream", color=TEXT, fontsize=9.4, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.1845, 0.598, "hidden dim d = 2,048  (same experts!)", color=MUTED, fontsize=8.3, fontfamily=MONO, ha="center", va="center", zorder=5)

    arrow_v(ax, 0.185, 0.582, 0.542, CYAN, lw=1.8)

    # 40-Layer Hybrid Stack Box
    ax.text(0.032, 0.530, "2. 40 LAYERS (10 × 4-LAYER BLOCKS)", color=MUTED, fontsize=8.8, fontweight="bold", va="top")
    box(ax, 0.032, 0.165, 0.305, 0.335, fc=CARD, ec=(*c_violet, 0.75), lw=1.5, r=0.014)

    layers = [
        ("L 4k+0", "DeltaNet + MoE", CYAN, False),
        ("L 4k+1", "DeltaNet + MoE", CYAN, False),
        ("L 4k+2", "DeltaNet + MoE", CYAN, True),   # highlighted zoom source!
        ("L 4k+3", "Full Attn + MoE", VIOLET, False),
    ]
    for i, (l_idx, desc, col, hi) in enumerate(layers):
        ly = 0.425 - i * 0.072
        c_l = hex_to_rgb(col)
        box(
            ax, 0.048, ly, 0.273, 0.056,
            fc=(*c_amber, 0.18) if hi else (*c_l, 0.12),
            ec=(*c_amber, 0.95) if hi else (*c_l, 0.65),
            lw=1.8 if hi else 1.1, r=0.008, z=4,
        )
        ax.text(0.060, ly + 0.028, l_idx, color=AMBER if hi else col, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="left", va="center", zorder=5)
        ax.text(0.308, ly + 0.028, desc, color=TEXT, fontsize=8.8, fontweight="bold" if hi else "normal", ha="right", va="center", zorder=5)

    ax.text(0.185, 0.184, "× 10 blocks  =  40 MoE layers", color=MUTED, fontsize=8.4, fontfamily=MONO, ha="center", va="center", zorder=5)

    # Zoom-out connector from highlighted layer -> Right MoE Zoom Panel
    pts_z1 = bezier(np.array([0.323, 0.335]), np.array([0.360, 0.335]), np.array([0.360, 0.790]), np.array([0.392, 0.790]))
    pts_z2 = bezier(np.array([0.323, 0.282]), np.array([0.360, 0.282]), np.array([0.360, 0.175]), np.array([0.392, 0.175]))
    ax.plot(pts_z1[:, 0], pts_z1[:, 1], color=(*c_amber, 0.55), linestyle="--", linewidth=1.3, zorder=2)
    ax.plot(pts_z2[:, 0], pts_z2[:, 1], color=(*c_amber, 0.55), linestyle="--", linewidth=1.3, zorder=2)

    # =========================================================================
    # RIGHT COLUMN: Zoom Inside ONE MoE Layer (Per-Layer Routing + EP8 Sharding)
    # =========================================================================
    ax.text(0.395, 0.835, "3. INSIDE EACH MoE LAYER  (ROUTED EVERY LAYER)", color=AMBER, fontsize=9.0, fontweight="bold", va="top")
    box(ax, 0.395, 0.165, 0.573, 0.640, fc=CARD, ec=(*c_amber, 0.80), lw=1.6, r=0.015, z=2)

    # Incoming hidden state x
    box(ax, 0.415, 0.715, 0.533, 0.062, fc=CARD2, ec=(*c_cyan, 0.70), lw=1.3, r=0.009, z=4)
    ax.text(0.6815, 0.755, "Token Hidden State  x  (dim = 2,048)", color=TEXT, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.6815, 0.728, "Each token is routed independently at every layer", color=MUTED, fontsize=8.4, ha="center", va="center", zorder=5)

    # Split to Shared Expert (left) and Router (right)
    pts_sh = bezier(np.array([0.51, 0.712]), np.array([0.51, 0.680]), np.array([0.49, 0.680]), np.array([0.49, 0.645]))
    pts_rt = bezier(np.array([0.75, 0.712]), np.array([0.75, 0.680]), np.array([0.75, 0.680]), np.array([0.75, 0.645]))
    ax.plot(pts_sh[:, 0], pts_sh[:, 1], color=EMERALD, linewidth=1.8, zorder=3)
    ax.scatter([0.49], [0.645], marker="v", s=30, color=EMERALD, zorder=5)
    ax.plot(pts_rt[:, 0], pts_rt[:, 1], color=AMBER, linewidth=1.8, zorder=3)
    ax.scatter([0.75], [0.645], marker="v", s=30, color=AMBER, zorder=5)

    # Shared Expert Card
    box(ax, 0.415, 0.525, 0.165, 0.115, fc=(*c_emerald, 0.14), ec=(*c_emerald, 0.85), lw=1.5, r=0.010, z=4)
    ax.text(0.4975, 0.612, "1 Shared Expert", color=EMERALD, fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.4975, 0.578, "Always active", color=TEXT, fontsize=8.8, ha="center", va="center", zorder=5)
    ax.text(0.4975, 0.548, "Runs on every GPU", color=MUTED, fontsize=8.2, ha="center", va="center", zorder=5)

    # Router Card
    box(ax, 0.605, 0.552, 0.343, 0.088, fc=(*c_amber, 0.14), ec=(*c_amber, 0.92), lw=1.6, r=0.010, z=4)
    ax.text(0.7765, 0.614, "Router Gate (mlp.gate)", color=AMBER, fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=5)
    ax.text(0.7765, 0.576, "Softmax(256) → Top-8 / token", color=TEXT, fontsize=8.8, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)

    # 8 GPU Shards (32 routed experts per GPU!) inside the MoE Layer
    ax.text(0.7765, 0.526, "256 Routed Experts across 8 GPUs (EP8)", color=MUTED, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)
    gx_start, gx_end = 0.605, 0.948
    g_gap = 0.008
    g_w = (gx_end - gx_start - 7 * g_gap) / 8.0
    g_y0, g_y1 = 0.305, 0.464
    hot_gpus = {1, 3, 6}  # illustrative active routes for one token

    for g in range(8):
        gx = gx_start + g * (g_w + g_gap)
        gcx = gx + g_w / 2
        is_hot = g in hot_gpus
        col = CORAL if g == 3 else (CYAN if is_hot else EDGE)
        c_g = hex_to_rgb(col)

        # Router -> GPU wire (curves cleanly below subtitle)
        pts_g = bezier(np.array([0.7765, 0.548]), np.array([0.7765, 0.492]),
                       np.array([gcx, 0.492]), np.array([gcx, g_y1 + 0.003]))
        ax.plot(pts_g[:, 0], pts_g[:, 1],
                color=(*c_g, 0.85 if is_hot else 0.25),
                linewidth=2.0 if is_hot else 0.9, zorder=3)

        # GPU box
        box(ax, gx, g_y0, g_w, g_y1 - g_y0,
            fc=(*c_g, 0.16) if is_hot else CARD2,
            ec=(*c_g, 0.95) if is_hot else EDGE,
            lw=1.5 if is_hot else 0.9, r=0.006, z=4)
        ax.text(gcx, g_y1 - 0.020, f"G{g}", color=TEXT if is_hot else MUTED,
                fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=5)

        # Mini 2x6 expert tiles inside each GPU
        for r in range(6):
            for c_idx in range(2):
                tx = gx + 0.005 + c_idx * ((g_w - 0.013) / 2)
                ty = g_y1 - 0.044 - r * 0.019
                tw = (g_w - 0.016) / 2
                th = 0.013
                lit = (g == 3 and r in (1, 3, 4)) or (g == 1 and r in (2, 5)) or (g == 6 and r in (0, 2, 4))
                ax.add_patch(FancyBboxPatch(
                    (tx, ty), tw, th,
                    boxstyle="round,pad=0.0,rounding_size=0.002",
                    facecolor=CORAL if (g == 3 and lit) else (CYAN if lit else "#1A253A"),
                    edgecolor="none", zorder=5,
                ))

    ax.text(0.7765, 0.280, "1 expert: 2048→512→2048 (3.15 MB FP8)",
            color=MUTED, fontsize=8.3, fontfamily=MONO, ha="center", va="center", zorder=5)

    # Combine Shared + Weighted Sum of Top-8 Routed -> Output
    pts_c1 = bezier(np.array([0.4975, 0.522]), np.array([0.4975, 0.215]), np.array([0.555, 0.215]), np.array([0.570, 0.215]))
    ax.plot(pts_c1[:, 0], pts_c1[:, 1], color=EMERALD, linewidth=1.6, zorder=3)
    ax.plot([0.7765, 0.7765], [0.266, 0.246], color=CYAN, linewidth=1.6, zorder=3)

    box(ax, 0.575, 0.188, 0.373, 0.055, fc=CARD2, ec=(*c_emerald, 0.75), lw=1.3, r=0.009, z=4)
    ax.text(0.7615, 0.2155, "Output = Shared(x) + Σ wᵢ·Eᵢ(x)", color=TEXT, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)

    # =========================================================================
    # BOTTOM SPEC STRIP
    # =========================================================================
    box(ax, 0.032, 0.032, 0.936, 0.095, fc=CARD, ec=(*c_cyan, 0.65), lw=1.4, r=0.012, z=4)
    specs = [
        ("TOTAL / ACTIVE", "35B / ~3B", CYAN),
        ("MOE LAYERS", "40 layers", VIOLET),
        ("EXPERTS / LAYER", "256 + 1 shared", AMBER),
        ("EXPERT SIZE (FP8)", "3.15 MB", CORAL),
        ("CHECKPOINT", "34.9 GB FP8", EMERALD),
    ]
    sw = 0.936 / len(specs)
    for i, (k, v, col) in enumerate(specs):
        sx = 0.032 + (i + 0.5) * sw
        if i > 0:
            ax.plot([0.032 + i * sw, 0.032 + i * sw], [0.048, 0.112], color=EDGE, linewidth=1.0, zorder=5)
        ax.text(sx, 0.100, k, color=MUTED, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(sx, 0.060, v, color=col, fontsize=10.8, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=BG)
    plt.close(fig)
    print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    make_qwen_arch(Path("results/figures/blog/qwen36_architecture.png"))
