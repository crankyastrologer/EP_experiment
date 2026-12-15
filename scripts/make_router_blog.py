"""Blog-native (8.0 x 5.4 in, 3:2) architectural animation: One Router, Five Domains.

Designed specifically for a 691px blog column and X/LinkedIn feeds:
larger relative typography (>= 9.5pt on 8.0in width -> >= 11 CSS px at 691px),
taller 3:2 canvas, and crisp 1120x756 output.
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


def ease_in_out(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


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


def load_domain_profiles(layer: int = 20) -> list[dict]:
    specs = [
        {
            "key": "chat",
            "title": "Chat (English)",
            "skew_label": "6.30× skew",
            "sub": "Broad conversational pool",
            "color": "#38BDF8",
            "hot": "#F43F5E",
            "sentence": "Explain how prioritizing\ntasks helps students.",
            "tokens": ["Explain", "how", "priorit", "izing", "tasks"],
            "path": "traces/text_chat",
            "mask_modality": None,
        },
        {
            "key": "code",
            "title": "Code (Python)",
            "skew_label": "12.26× skew",
            "sub": "Syntax shifts the hot set",
            "color": "#A78BFA",
            "hot": "#F43F5E",
            "sentence": "def fib(n): return n\nif n < 2 else fib(n-1)",
            "tokens": ["def", "fib(", "n):", "return", "if n"],
            "path": "traces/text_code",
            "mask_modality": None,
        },
        {
            "key": "math",
            "title": "Math (GSM8K)",
            "skew_label": "10.55× skew",
            "sub": "Symbols shift load again",
            "color": "#34D399",
            "hot": "#FBBF24",
            "sentence": "Solve 3x^2 + 5x - 2 = 0\nfor all real values of x.",
            "tokens": ["Solve", "3x^2", "+ 5x", "- 2", "= 0"],
            "path": "traces/text_math",
            "mask_modality": None,
        },
        {
            "key": "hindi",
            "title": "Hindi (Wiki)",
            "skew_label": "19.53× skew",
            "sub": "Extreme expert concentration",
            "color": "#FBBF24",
            "hot": "#EF4444",
            "sentence": "Bharat ek vishal aur\nvividh desh hai. (Hindi)",
            "tokens": ["Bha", "rat", "ek", "vish", "al"],
            "path": "traces/text_hindi",
            "mask_modality": None,
        },
        {
            "key": "vision",
            "title": "Vision (Images)",
            "skew_label": "15.71× skew",
            "sub": "Disjoint pool (r = 0.30)",
            "color": "#FB7185",
            "hot": "#FDE047",
            "sentence": "[Chart: 192 patches]\nWhat is the peak value?",
            "tokens": ["<img0>", "<img1>", "<img2>", "peak", "value?"],
            "path": "traces/vision",
            "mask_modality": "image",
        },
    ]

    profiles = []
    for sp in specs:
        tr = load_trace(sp["path"])
        eids = tr["expert_ids"]
        if sp["mask_modality"] is not None:
            mask = (tr["token_meta"]["modality"] == sp["mask_modality"]).to_numpy()
            eids = eids[mask]
        loads = metrics.expert_load(eids, 256)[layer].astype(float)
        norm = loads / max(loads.mean(), 1e-9)
        sp["norm"] = norm
        profiles.append(sp)
    return profiles


def make_router_blog(out_path: Path, dpi: int = 120) -> None:
    profiles = load_domain_profiles(layer=20)
    n_domains = len(profiles)

    # Blog-native 8.0 x 5.4 in (3:2) -> 960 x 648 px at dpi=120
    router_x, router_y = 0.340, 0.375

    # Right: 8 GPU columns (x = 0.455..0.970, y = 0.215..0.635)
    grid_x0, grid_x1 = 0.455, 0.970
    grid_y0, grid_y1 = 0.220, 0.620
    port_y = 0.668
    gpu_gap = 0.012
    spine_gap = 0.008
    total_w = (grid_x1 - grid_x0) - 7 * gpu_gap
    gpu_w = total_w / 8.0
    col_w = (gpu_w - spine_gap) / 2.0
    row_h = (grid_y1 - grid_y0) / 16.0

    exp_xy = np.zeros((256, 2))
    gpu_bounds = []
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

    # Calm readable pacing: 32 hold frames + 10 transition frames @ 85ms (~12 fps)
    hold_frames = 32
    trans_frames = 10
    frame_ms = 85

    schedule = []
    for d in range(n_domains):
        d_next = (d + 1) % n_domains
        for _ in range(hold_frames):
            schedule.append((d, d, 0.0))
        for f in range(1, trans_frames + 1):
            schedule.append((d, d_next, ease_in_out(f / trans_frames)))

    fig = plt.figure(figsize=(8.0, 5.4), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    cold_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.94)
    ts_curve = np.linspace(0.0, 1.0, 36)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for frame_idx, (d0, d1, u) in enumerate(schedule):
        ax.clear()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_facecolor(BG)
        ax.axis("off")

        p0, p1 = profiles[d0], profiles[d1]
        norm = (1.0 - u) * p0["norm"] + u * p1["norm"]
        cur = p0 if u < 0.5 else p1
        acc_rgb = lerp_rgb(hex_to_rgb(p0["color"]), hex_to_rgb(p1["color"]), u)
        hot_rgb = lerp_rgb(hex_to_rgb(p0["hot"]), hex_to_rgb(p1["hot"]), u)
        vmax = max(float(norm.max()), 4.0)

        # --- Header (Big, bold, zero clutter) ---
        ax.text(
            0.030, 0.962,
            "One Router, Five Domains: Shifting Expert Overloads",
            color=TEXT, fontsize=14.5, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.030, 0.905,
            "Real Qwen3.6-35B-A3B routing (Layer 20)  •  256 experts across 8 GPUs",
            color=MUTED, fontsize=9.8, ha="left", va="top",
        )

        # Full-width 5-domain tabs
        tab_x0, tab_x1 = 0.030, 0.970
        tab_gap = 0.012
        tab_w = (tab_x1 - tab_x0 - 4 * tab_gap) / 5.0
        for idx, prof in enumerate(profiles):
            tx = tab_x0 + idx * (tab_w + tab_gap)
            is_active = idx == (d0 if u < 0.5 else d1)
            pc = hex_to_rgb(prof["color"])
            ax.add_patch(FancyBboxPatch(
                (tx, 0.805), tab_w, 0.052,
                boxstyle="round,pad=0.002,rounding_size=0.010",
                facecolor=(*pc, 0.24) if is_active else CARD,
                edgecolor=(*pc, 0.95) if is_active else EDGE,
                linewidth=1.8 if is_active else 0.9,
                zorder=4,
            ))
            ax.text(
                tx + tab_w / 2, 0.831, prof["key"].upper(),
                color=TEXT if is_active else MUTED,
                fontsize=9.8, fontweight="bold",
                ha="center", va="center", zorder=5,
            )

        # --- Left Top: Prompt Sentence ---
        ax.text(0.030, 0.772, "1. PROMPT", color=MUTED, fontsize=9.2, fontweight="bold", va="top")
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.625), 0.285, 0.112,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.85), linewidth=1.5, zorder=4,
        ))
        ax.text(
            0.044, 0.681, cur["sentence"],
            color=TEXT, fontsize=9.4, fontfamily=MONO, fontweight="bold",
            ha="left", va="center", linespacing=1.42, zorder=5,
        )

        # Tokenize arrow
        ax.plot([0.115, 0.115], [0.621, 0.576], color=(*acc_rgb, 0.85), linewidth=1.8, zorder=3)
        ax.scatter([0.115], [0.576], marker="v", s=34, color=acc_rgb, zorder=4)
        ax.text(0.130, 0.598, "tokenize", color=acc_rgb, fontsize=9.2, fontweight="bold", va="center")

        # --- Left Mid: 5 Big Readable Token Pills -> Router ---
        ax.text(0.030, 0.556, "2. TOKENS", color=MUTED, fontsize=9.2, fontweight="bold", va="top")
        for i, tok_txt in enumerate(cur["tokens"]):
            ly = 0.500 - i * 0.072
            ax.add_patch(FancyBboxPatch(
                (0.030, ly - 0.025), 0.125, 0.050,
                boxstyle="round,pad=0.002,rounding_size=0.010",
                facecolor=(*acc_rgb, 0.16), edgecolor=(*acc_rgb, 0.80), linewidth=1.3, zorder=5,
            ))
            ax.text(
                0.0925, ly, tok_txt,
                color=TEXT, fontsize=9.6, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=6,
            )
            p_t0 = np.array([0.158, ly])
            p_t1 = np.array([0.220, ly])
            p_t2 = np.array([0.235, router_y])
            p_t3 = np.array([router_x - 0.062, router_y])
            pts = cubic_bezier(p_t0, p_t1, p_t2, p_t3, ts_curve)
            ax.plot(pts[:, 0], pts[:, 1], color=(*acc_rgb, 0.34), linewidth=1.5, zorder=2)

            tp = (frame_idx * 0.028 + i * 0.20) % 1.0
            pos = cubic_bezier(p_t0, p_t1, p_t2, p_t3, np.array([tp]))[0]
            ax.add_patch(Circle(pos, 0.0075, facecolor=(*acc_rgb, 0.32), edgecolor="none", zorder=5))
            ax.add_patch(Circle(pos, 0.0036, facecolor=white_rgb, edgecolor="none", zorder=6))

        # --- Center: Glowing Router Hub ---
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.16)
        ax.add_patch(Circle((router_x, router_y), 0.076 + 0.005 * pulse, facecolor=(*acc_rgb, 0.08), edgecolor="none", zorder=3))
        ax.add_patch(FancyBboxPatch(
            (router_x - 0.060, router_y - 0.075), 0.120, 0.150,
            boxstyle="round,pad=0.004,rounding_size=0.016",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.95), linewidth=2.2, zorder=6,
        ))
        ax.text(router_x, router_y + 0.028, "ROUTER", color=TEXT, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.005, "Softmax", color=acc_rgb, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.038, "Top-8", color=MUTED, fontsize=9.2, fontfamily=MONO, fontweight="bold", ha="center", va="center", zorder=7)

        # --- Right: Connected EP8 GPU Bus -> 256 Experts ---
        ax.text(grid_x0, 0.772, "3. EP8 GPU BUS  →  256 EXPERTS", color=MUTED, fontsize=9.2, fontweight="bold", va="top")
        gpu_loads = np.array([norm[g * 32 : (g + 1) * 32].mean() for g in range(8)])
        max_gpu_load = max(float(gpu_loads.max()), 1.25)
        r_out = np.array([router_x + 0.062, router_y])

        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            sx = gpu_spine_x[g]
            g_load = float(gpu_loads[g])
            g_str = np.clip((g_load - 0.65) / (max_gpu_load - 0.65), 0.14, 1.0)
            is_hot_gpu = g_load > 1.15
            trunk_col = hot_rgb if is_hot_gpu else acc_rgb

            p_end = np.array([sx, port_y + 0.022])
            arch_y = 0.715 + g * 0.0045
            c1 = np.array([router_x + 0.075, router_y + 0.29])
            c2 = np.array([sx - 0.035, arch_y + 0.030])
            pts = cubic_bezier(r_out, c1, c2, p_end, ts_curve)

            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.14 + 0.22 * g_str), linewidth=5.2 * g_str + 1.2, zorder=2)
            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.42 + 0.54 * g_str), linewidth=1.4 * g_str + 0.8, zorder=3)

            # GPU Port Pill
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.002, port_y - 0.020), (gx1 - gx0) - 0.004, 0.040,
                boxstyle="round,pad=0.001,rounding_size=0.007",
                facecolor=(*trunk_col, 0.28 if is_hot_gpu else 0.15),
                edgecolor=(*trunk_col, 0.95 if is_hot_gpu else 0.70),
                linewidth=1.6 if is_hot_gpu else 1.0,
                zorder=5,
            ))
            ax.text(sx, port_y, f"G{g}", color=TEXT, fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=6)

            # GPU Enclosure
            ax.add_patch(FancyBboxPatch(
                (gx0 - 0.002, grid_y0 - 0.006), (gx1 - gx0) + 0.004, (grid_y1 - grid_y0) + 0.012,
                boxstyle="round,pad=0.001,rounding_size=0.007",
                facecolor=CARD, edgecolor=(*hot_rgb, 0.75) if is_hot_gpu else EDGE,
                linewidth=1.5 if is_hot_gpu else 0.9, zorder=1,
            ))

            # Vertical GPU Spine + Hot Expert Taps
            local_norm = norm[g * 32 : (g + 1) * 32]
            hot_locals = np.where(local_norm > vmax * 0.32)[0]
            ax.plot([sx, sx], [port_y - 0.020, grid_y0 + 0.008], color=(*acc_rgb, 0.18), linewidth=1.1, zorder=2)

            if len(hot_locals) > 0:
                lowest_e = g * 32 + int(hot_locals.max())
                lowest_y = float(exp_xy[lowest_e, 1])
                ax.plot([sx, sx], [port_y - 0.020, lowest_y], color=(*trunk_col, 0.24), linewidth=3.6, zorder=2)
                ax.plot([sx, sx], [port_y - 0.020, lowest_y], color=(*trunk_col, 0.82), linewidth=1.3, zorder=3)
                for loc in hot_locals:
                    e = g * 32 + int(loc)
                    ex, ey = exp_xy[e]
                    e_col = hot_rgb if float(norm[e]) > vmax * 0.58 else acc_rgb
                    ax.plot([sx, ex], [ey, ey], color=(*e_col, 0.88), linewidth=1.5, zorder=3)

            # Continuous 2-stage particle
            for k in range(2 if is_hot_gpu else 1):
                tp = (frame_idx * (0.022 + 0.009 * g_str) + g * 0.13 + k * 0.5) % 1.0
                if tp < 0.66:
                    pos = cubic_bezier(r_out, c1, c2, p_end, np.array([tp / 0.66]))[0]
                    pcol = trunk_col
                else:
                    u_sp = (tp - 0.66) / 0.34
                    target_e = g * 32 + int(np.argmax(local_norm))
                    ty = float(exp_xy[target_e, 1])
                    py = (port_y - 0.020) + u_sp * (ty - (port_y - 0.020))
                    pos = np.array([sx, py])
                    pcol = hot_rgb if float(norm[target_e]) > vmax * 0.58 else acc_rgb
                ax.add_patch(Circle(pos, 0.0072, facecolor=(*pcol, 0.34), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos, 0.0034, facecolor=white_rgb, edgecolor="none", zorder=7))

            # Bottom GPU Load Bar + Readable Multiplier
            bar_h = min(0.048, max(0.009, (g_load - 0.45) * 0.036))
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.003, grid_y0 - 0.062), (gx1 - gx0) - 0.006, bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.003",
                facecolor=(*trunk_col, 0.90), edgecolor="none", zorder=3,
            ))
            ax.text(
                sx, grid_y0 - 0.084, f"{g_load:.2f}×",
                color=hot_rgb if is_hot_gpu else MUTED,
                fontsize=8.8, fontfamily=MONO, fontweight="bold" if is_hot_gpu else "normal",
                ha="center", va="center",
            )

        # --- Draw 256 Expert Tiles ---
        for e in range(256):
            cx, cy = exp_xy[e]
            v = float(norm[e])
            heat = np.clip((v - 0.3) / (vmax * 0.62), 0.0, 1.0) ** 0.72
            if heat < 0.58:
                col = lerp_rgb(cold_rgb, acc_rgb, heat / 0.58)
            else:
                col = lerp_rgb(acc_rgb, hot_rgb, (heat - 0.58) / 0.42)
            is_overloaded = v > vmax * 0.65
            if is_overloaded:
                col = lerp_rgb(col, white_rgb, 0.35)
                ax.add_patch(Circle((cx, cy), col_w * 0.64, facecolor=(*hot_rgb, 0.28), edgecolor="none", zorder=3))
            ax.add_patch(FancyBboxPatch(
                (cx - col_w * 0.41, cy - row_h * 0.36), col_w * 0.82, row_h * 0.72,
                boxstyle="round,pad=0.0,rounding_size=0.003",
                facecolor=col,
                edgecolor=(*white_rgb, 0.88) if is_overloaded else "none",
                linewidth=0.9 if is_overloaded else 0.0,
                zorder=4,
            ))

        # --- Full-Width Bottom Callout Strip (Big, crisp numbers!) ---
        ax.add_patch(FancyBboxPatch(
            (0.030, 0.025), 0.940, 0.084,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.80), linewidth=1.5, zorder=4,
        ))
        hottest_id = int(np.argmax(norm))
        ax.text(0.050, 0.082, cur["title"], color=acc_rgb, fontsize=12.0, fontweight="bold", ha="left", va="center", zorder=5)
        ax.text(0.050, 0.046, cur["sub"], color=TEXT, fontsize=9.8, ha="left", va="center", zorder=5)
        ax.text(0.950, 0.082, cur["skew_label"], color=hot_rgb, fontsize=12.2, fontfamily=MONO, fontweight="bold", ha="right", va="center", zorder=5)
        ax.text(
            0.950, 0.046,
            f"Layer 20 hottest: E{hottest_id} ({norm[hottest_id]:.1f}× mean, G{hottest_id // 32})",
            color=MUTED, fontsize=9.4, fontfamily=MONO, ha="right", va="center", zorder=5,
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_webp(frames, out_path, durations, quality=80)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/blog/router_domains.webp")
    ap.add_argument("--dpi", type=int, default=120)
    args = ap.parse_args()
    make_router_blog(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
