"""Generate architectural network animation: a single domain sentence is
tokenized, flows into the MoE Router, dispatches over connected EP8 GPU trunks
(G0..G7), and travels down each GPU's spine into overloaded real experts.

Uses real Layer-20 per-expert routing loads from traces/text_{chat,code,math,hindi}
and traces/vision.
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


def load_domain_profiles(layer: int = 20) -> list[dict]:
    """Load real normalized per-expert loads [256] at `layer` for each domain."""
    specs = [
        {
            "key": "chat",
            "title": "Chat (English)",
            "skew_label": "6.30× median skew",
            "sub": "Broad conversational pool — moderate hot spots",
            "color": "#38BDF8",
            "hot": "#F43F5E",
            "sentence": "Explain how prioritizing tasks\nhelps students stay balanced.",
            "tokens": ["Explain", "how", "priorit", "izing", "tasks", "helps"],
            "path": "traces/text_chat",
            "mask_modality": None,
        },
        {
            "key": "code",
            "title": "Code (Python)",
            "skew_label": "12.26× median skew",
            "sub": "Syntax & indentation hammer a different expert cluster",
            "color": "#A78BFA",
            "hot": "#F43F5E",
            "sentence": "def fib(n): return n if n < 2\nelse fib(n-1) + fib(n-2)",
            "tokens": ["def", "fib(", "n):", "return", "if n", "< 2"],
            "path": "traces/text_code",
            "mask_modality": None,
        },
        {
            "key": "math",
            "title": "Math (GSM8K / MATH)",
            "skew_label": "10.55× median skew",
            "sub": "Symbolic & arithmetic tokens shift the hot set again",
            "color": "#34D399",
            "hot": "#FBBF24",
            "sentence": "Solve 3x^2 + 5x - 2 = 0\nfor all real values of x.",
            "tokens": ["Solve", "3x^2", "+ 5x", "- 2", "= 0", "real x"],
            "path": "traces/text_math",
            "mask_modality": None,
        },
        {
            "key": "hindi",
            "title": "Hindi (Wikipedia)",
            "skew_label": "19.53× median skew",
            "sub": "Extreme concentration — a few experts carry massive load",
            "color": "#FBBF24",
            "hot": "#EF4444",
            "sentence": "Bharat ek vishal aur vividh\ndesha hai. (Hindi Wikipedia)",
            "tokens": ["Bha", "rat", "ek", "vish", "al", "desh"],
            "path": "traces/text_hindi",
            "mask_modality": None,
        },
        {
            "key": "vision",
            "title": "Vision (Image Tokens)",
            "skew_label": "15.71× within-image skew",
            "sub": "Nearly disjoint expert pool (Spearman 0.299 vs. text)",
            "color": "#FB7185",
            "hot": "#FDE047",
            "sentence": "[Chart image: 192 patches]\nWhat is the peak value?",
            "tokens": ["<img0>", "<img1>", "<img2>", "<img3>", "peak", "value?"],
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


def make_router_network(base_path: Path, dpi: int = 125) -> None:
    profiles = load_domain_profiles(layer=20)
    n_domains = len(profiles)

    # Router positioned center-left
    router_x, router_y = 0.345, 0.455

    # 8 GPU columns on the right, each with a top ingress port & central vertical spine
    grid_x0, grid_x1 = 0.495, 0.960
    grid_y0, grid_y1 = 0.140, 0.655
    port_y = 0.705
    gpu_gap = 0.013
    spine_gap = 0.008  # clean central bus spine between left & right expert column inside each GPU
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

    # Slower, relaxed pacing (~3.3s hold per domain + ~1.0s smooth morph)
    hold_frames = 44
    trans_frames = 14
    frame_ms = 75  # ~13.3 fps, calm & readable

    schedule = []
    for d in range(n_domains):
        d_next = (d + 1) % n_domains
        for f in range(hold_frames):
            schedule.append((d, d, 0.0))
        for f in range(1, trans_frames + 1):
            u = ease_in_out(f / trans_frames)
            schedule.append((d, d_next, u))

    fig = plt.figure(figsize=(12.0, 6.75), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)

    cold_rgb = hex_to_rgb("#131C2E")
    white_rgb = (1.0, 0.98, 0.94)
    ts_curve = np.linspace(0.0, 1.0, 40)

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

        # --- Top Title ---
        ax.text(
            0.032, 0.958,
            "How One MoE Router Overloads Different Experts Across Domains",
            color=TEXT, fontsize=16.0, fontweight="bold", ha="left", va="top",
        )
        ax.text(
            0.032, 0.906,
            "Real Qwen3.6-35B-A3B routing (Layer 20)  •  Prompt → Tokens → Router → EP8 GPU Bus → 256 Experts",
            color=MUTED, fontsize=9.2, ha="left", va="top",
        )

        # Domain selector tabs
        tab_x0 = 0.495
        tab_w = (0.960 - tab_x0 - 4 * 0.008) / 5.0
        for idx, prof in enumerate(profiles):
            tx = tab_x0 + idx * (tab_w + 0.008)
            is_active = idx == (d0 if u < 0.5 else d1)
            pc = hex_to_rgb(prof["color"])
            ax.add_patch(FancyBboxPatch(
                (tx, 0.824), tab_w, 0.038,
                boxstyle="round,pad=0.002,rounding_size=0.008",
                facecolor=(*pc, 0.22) if is_active else CARD,
                edgecolor=(*pc, 0.95) if is_active else EDGE,
                linewidth=1.6 if is_active else 0.8,
                zorder=4,
            ))
            ax.text(
                tx + tab_w / 2, 0.843, prof["key"].upper(),
                color=TEXT if is_active else MUTED,
                fontsize=8.5, fontweight="bold" if is_active else "normal",
                ha="center", va="center", zorder=5,
            )

        # --- Left Top: Single Input Sentence Card ---
        ax.text(0.032, 0.810, "1. INPUT SENTENCE", color=MUTED, fontsize=8.3, fontweight="bold")
        sent_box = FancyBboxPatch(
            (0.032, 0.695), 0.235, 0.095,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.85), linewidth=1.4, zorder=4,
        )
        ax.add_patch(sent_box)
        ax.text(
            0.044, 0.743, cur["sentence"],
            color=TEXT, fontsize=9.0, fontfamily=MONO, ha="left", va="center", linespacing=1.45, zorder=5,
        )

        # Downward "tokenize" arrow from sentence card into token stream
        ax.plot([0.145, 0.145], [0.692, 0.654], color=(*acc_rgb, 0.75), linewidth=1.6, zorder=3)
        ax.scatter([0.145], [0.654], marker="v", s=26, color=acc_rgb, zorder=4)
        ax.text(0.156, 0.673, "tokenize", color=acc_rgb, fontsize=8.0, fontweight="bold", va="center")

        # --- Left Mid: Sequential Tokens Broken Out & Flowing Into Router ---
        ax.text(0.032, 0.625, "2. BROKEN INTO TOKENS", color=MUTED, fontsize=8.3, fontweight="bold")
        tok_list = cur["tokens"]
        for i, tok_txt in enumerate(tok_list):
            ly = 0.575 - i * 0.068
            # Fixed token pill showing the broken sentence pieces
            pill = FancyBboxPatch(
                (0.032, ly - 0.020), 0.092, 0.040,
                boxstyle="round,pad=0.002,rounding_size=0.009",
                facecolor=(*acc_rgb, 0.14), edgecolor=(*acc_rgb, 0.72), linewidth=1.1, zorder=5,
            )
            ax.add_patch(pill)
            ax.text(
                0.078, ly, tok_txt,
                color=TEXT, fontsize=8.5, fontfamily=MONO, fontweight="bold",
                ha="center", va="center", zorder=6,
            )

            # Smooth connected wire from token pill -> Router left edge
            p_t0 = np.array([0.127, ly])
            p_t1 = np.array([0.210, ly])
            p_t2 = np.array([0.235, router_y])
            p_t3 = np.array([router_x - 0.048, router_y])
            pts = cubic_bezier(p_t0, p_t1, p_t2, p_t3, ts_curve)
            ax.plot(pts[:, 0], pts[:, 1], color=(*acc_rgb, 0.30), linewidth=1.3, zorder=2)

            # Slow glowing token packet traveling from this token into the router
            tp = (frame_idx * 0.024 + i * 0.165) % 1.0
            pos = cubic_bezier(p_t0, p_t1, p_t2, p_t3, np.array([tp]))[0]
            ax.add_patch(Circle(pos, 0.0060, facecolor=(*acc_rgb, 0.30), edgecolor="none", zorder=5))
            ax.add_patch(Circle(pos, 0.0028, facecolor=white_rgb, edgecolor="none", zorder=6))

        # --- Center-Left: Glowing MoE Router Hub ---
        pulse = 0.5 + 0.5 * np.sin(frame_idx * 0.14)
        for rad, a in [(0.066 + 0.005 * pulse, 0.06), (0.052 + 0.003 * pulse, 0.13)]:
            ax.add_patch(Circle((router_x, router_y), rad, facecolor=(*acc_rgb, a), edgecolor="none", zorder=3))
        ax.add_patch(FancyBboxPatch(
            (router_x - 0.046, router_y - 0.072), 0.092, 0.144,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.95), linewidth=2.2, zorder=6,
        ))
        ax.text(router_x, router_y + 0.024, "ROUTER", color=TEXT, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.008, "Softmax", color=acc_rgb, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax.text(router_x, router_y - 0.036, "Top-8 / 256", color=MUTED, fontsize=8.0, fontfamily=MONO, ha="center", va="center", zorder=7)

        # --- Stage 1 Connected Bus: Router -> 8 GPU Ingress Ports (G0..G7) ---
        ax.text(grid_x0, 0.796, "3. CONNECTED EP8 GPU BUS  →  256 EXPERTS (32 / GPU)", color=MUTED, fontsize=8.3, fontweight="bold")
        gpu_loads = np.array([norm[g * 32 : (g + 1) * 32].mean() for g in range(8)])
        max_gpu_load = max(float(gpu_loads.max()), 1.25)
        r_out = np.array([router_x + 0.048, router_y])

        for g in range(8):
            gx0, gx1 = gpu_bounds[g]
            sx = gpu_spine_x[g]
            g_load = float(gpu_loads[g])
            g_str = np.clip((g_load - 0.65) / (max_gpu_load - 0.65), 0.12, 1.0)
            is_hot_gpu = g_load > 1.15
            trunk_col = hot_rgb if is_hot_gpu else acc_rgb

            # Clean arched trunk from Router right edge -> GPU g top ingress port!
            p_end = np.array([sx, port_y + 0.018])
            # Arc rises cleanly above the GPU rack so all 8 wires stay 100% unobstructed & connected
            arch_y = 0.755 + g * 0.0055
            c1 = np.array([router_x + 0.085, router_y + 0.24])
            c2 = np.array([sx - 0.035, arch_y + 0.035])
            pts = cubic_bezier(r_out, c1, c2, p_end, ts_curve)

            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.12 + 0.20 * g_str), linewidth=5.0 * g_str + 1.2, zorder=2)
            ax.plot(pts[:, 0], pts[:, 1], color=(*trunk_col, 0.38 + 0.55 * g_str), linewidth=1.3 * g_str + 0.7, zorder=3)

            # GPU Ingress Port Pill (G0..G7) right at top of each GPU column
            port_pill = FancyBboxPatch(
                (gx0 + 0.002, port_y - 0.016), (gx1 - gx0) - 0.004, 0.032,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=(*trunk_col, 0.25 if is_hot_gpu else 0.14),
                edgecolor=(*trunk_col, 0.95 if is_hot_gpu else 0.65),
                linewidth=1.5 if is_hot_gpu else 1.0,
                zorder=5,
            )
            ax.add_patch(port_pill)
            ax.text(sx, port_y, f"G{g}", color=TEXT, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=6)

            # GPU Enclosure Box
            ax.add_patch(FancyBboxPatch(
                (gx0 - 0.002, grid_y0 - 0.006), (gx1 - gx0) + 0.004, (grid_y1 - grid_y0) + 0.012,
                boxstyle="round,pad=0.001,rounding_size=0.006",
                facecolor=CARD, edgecolor=(*hot_rgb, 0.65) if is_hot_gpu else EDGE,
                linewidth=1.3 if is_hot_gpu else 0.9, zorder=1,
            ))

            # --- Stage 2 Connected Spine inside GPU g: Port -> Vertical Bus -> Hot Expert Taps ---
            local_norm = norm[g * 32 : (g + 1) * 32]
            hot_locals = np.where(local_norm > vmax * 0.32)[0]
            # Vertical spine goes from port down to the lowest hot expert (or full height dimly)
            ax.plot([sx, sx], [port_y - 0.016, grid_y0 + 0.008], color=(*acc_rgb, 0.16), linewidth=1.0, zorder=2)

            if len(hot_locals) > 0:
                lowest_e = g * 32 + int(hot_locals.max())
                lowest_y = float(exp_xy[lowest_e, 1])
                # Bright energized spine segment down to the lowest hot expert
                ax.plot([sx, sx], [port_y - 0.016, lowest_y], color=(*trunk_col, 0.22), linewidth=3.4, zorder=2)
                ax.plot([sx, sx], [port_y - 0.016, lowest_y], color=(*trunk_col, 0.78), linewidth=1.2, zorder=3)

                for loc in hot_locals:
                    e = g * 32 + int(loc)
                    ex, ey = exp_xy[e]
                    ev = float(norm[e])
                    e_col = hot_rgb if ev > vmax * 0.58 else acc_rgb
                    # Crisp horizontal tap from central spine right into the expert tile!
                    ax.plot([sx, ex], [ey, ey], color=(*e_col, 0.85), linewidth=1.4, zorder=3)

            # Continuous 2-stage particle: travels along Trunk (0..0.68), then straight down GPU Spine (0.68..1.0)!
            n_p = 2 if is_hot_gpu else 1
            for k in range(n_p):
                tp = (frame_idx * (0.018 + 0.008 * g_str) + g * 0.13 + k * 0.5) % 1.0
                if tp < 0.68:
                    u_tr = tp / 0.68
                    pos = cubic_bezier(r_out, c1, c2, p_end, np.array([u_tr]))[0]
                    pcol = trunk_col
                else:
                    u_sp = (tp - 0.68) / 0.32
                    target_e = g * 32 + int(np.argmax(local_norm))
                    ty = float(exp_xy[target_e, 1])
                    py = (port_y - 0.016) + u_sp * (ty - (port_y - 0.016))
                    pos = np.array([sx, py])
                    pcol = hot_rgb if float(norm[target_e]) > vmax * 0.58 else acc_rgb
                ax.add_patch(Circle(pos, 0.0058, facecolor=(*pcol, 0.32), edgecolor="none", zorder=6))
                ax.add_patch(Circle(pos, 0.0028, facecolor=white_rgb, edgecolor="none", zorder=7))

            # Bottom GPU Load Bar
            bar_h = min(0.052, max(0.008, (g_load - 0.45) * 0.038))
            ax.add_patch(FancyBboxPatch(
                (gx0 + 0.004, grid_y0 - 0.068), (gx1 - gx0) - 0.008, bar_h,
                boxstyle="round,pad=0.0,rounding_size=0.003",
                facecolor=(*trunk_col, 0.88), edgecolor="none", zorder=3,
            ))
            ax.text(
                sx, grid_y0 - 0.086, f"{g_load:.2f}×",
                color=hot_rgb if is_hot_gpu else MUTED,
                fontsize=7.6, fontfamily=MONO, fontweight="bold" if is_hot_gpu else "normal",
                ha="center", va="center",
            )

        # --- Draw all 256 Expert Tiles ---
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
                ax.add_patch(Circle((cx, cy), col_w * 0.62, facecolor=(*hot_rgb, 0.26), edgecolor="none", zorder=3))

            ax.add_patch(FancyBboxPatch(
                (cx - col_w * 0.40, cy - row_h * 0.36), col_w * 0.80, row_h * 0.72,
                boxstyle="round,pad=0.0,rounding_size=0.003",
                facecolor=col,
                edgecolor=(*white_rgb, 0.85) if is_overloaded else "none",
                linewidth=0.8 if is_overloaded else 0.0,
                zorder=4,
            ))

        # --- Bottom-Left Info Card ---
        ax.add_patch(FancyBboxPatch(
            (0.032, 0.038), 0.425, 0.132,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor=CARD, edgecolor=(*acc_rgb, 0.75), linewidth=1.4, zorder=4,
        ))
        ax.text(0.050, 0.145, cur["title"], color=acc_rgb, fontsize=12.5, fontweight="bold", ha="left", va="top", zorder=5)
        ax.text(0.440, 0.143, cur["skew_label"], color=hot_rgb, fontsize=10.0, fontfamily=MONO, fontweight="bold", ha="right", va="top", zorder=5)
        ax.text(0.050, 0.092, cur["sub"], color=TEXT, fontsize=9.0, ha="left", va="top", zorder=5)
        hottest_id = int(np.argmax(norm))
        ax.text(
            0.050, 0.058,
            f"Layer 20 hottest: E{hottest_id} ({norm[hottest_id]:.1f}× mean) on GPU {hottest_id // 32}",
            color=MUTED, fontsize=8.3, fontfamily=MONO, ha="left", va="top", zorder=5,
        )

        # Mini footer legend under GPU bars
        ax.text(
            grid_x0, 0.032,
            "Glowing trunks = Router → GPU dispatch  •  Vertical GPU spines → overloaded experts  •  Bottom = GPU load",
            color=MUTED, fontsize=7.8, ha="left", va="center",
        )

        frames.append(fig_to_pil(fig))
        durations.append(frame_ms)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/gifs/router_domains")
    ap.add_argument("--dpi", type=int, default=125)
    args = ap.parse_args()
    make_router_network(Path(args.out), dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
