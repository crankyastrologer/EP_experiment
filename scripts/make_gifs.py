"""Generate studio-grade, code-driven animations from real EP_experiment traces.

Outputs both full-24-bit animated WebP (zero color banding, small file) and
high-DPI GIF (for platforms that only accept .gif).

Usage:
    PYTHONPATH=src .venv/bin/python scripts/make_gifs.py --only hbm_cliff
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

from moe_ep.trace_io import load_trace
from moe_ep.costs import CostModel
from moe_ep import metrics, placement


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Ubuntu Sans", "Ubuntu", "Liberation Sans", "DejaVu Sans"],
    "axes.unicode_minus": False,
})
MONO_FONT = "Ubuntu Sans Mono"


# --------------------------------------------------------------------------- theme
DARK = {
    "bg": "#0B0F17",
    "card": "#121826",
    "card_edge": "#232D42",
    "grid": "#1E293B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "cyan": "#38BDF8",
    "amber": "#FBBF24",
    "coral": "#FB7185",
    "coral_bright": "#F43F5E",
    "green": "#34D399",
    "bar_tok": "#38BDF8",
    "bar_time_flat": "#10B981",
    "bar_time_hot": "#F43F5E",
    "mean_line": "#64748B",
}

LIGHT = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "card_edge": "#E2E8F0",
    "grid": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#64748B",
    "cyan": "#0284C7",
    "amber": "#D97706",
    "coral": "#E11D48",
    "coral_bright": "#E11D48",
    "green": "#059669",
    "bar_tok": "#0284C7",
    "bar_time_flat": "#059669",
    "bar_time_hot": "#E11D48",
    "mean_line": "#94A3B8",
}


def ease_in_out(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf, mode="RGBA").convert("RGB")


def save_animation(frames: list[Image.Image], base_path: Path, durations_ms: list[int]) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Full 24-bit animated WebP (crisp, zero banding, plays in all modern browsers)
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

    # 2. High-DPI GIF with per-frame FASTOCTREE quantization (crisp text anti-aliasing)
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


def _lerp_color(hex_a: str, hex_b: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    a = [int(hex_a[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_b[i : i + 2], 16) for i in (1, 3, 5)]
    c = [int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3)]
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


def _draw_rounded_bars(ax, xs, heights, y_lo, colors, width=0.60):
    for x, h, col in zip(xs, heights, colors):
        bh = max(0.0, float(h) - y_lo)
        patch = FancyBboxPatch(
            (x - width / 2, y_lo),
            width,
            bh,
            boxstyle="round,pad=0.0,rounding_size=0.035",
            facecolor=col,
            edgecolor="none",
            zorder=3,
        )
        ax.add_patch(patch)


# --------------------------------------------------------------------------- GIF 3: HBM Cliff
def make_hbm_cliff(base_path: Path, theme: str = "dark", dpi: int = 160) -> None:
    C = DARK if theme == "dark" else LIGHT
    trace = load_trace("traces/text_chat")
    eids = trace["expert_ids"]
    num_layers = eids.shape[1]
    num_experts = 256
    gpus = 8
    T_step = 2048

    step_eids = eids[10 * T_step : 11 * T_step]
    loads_all = metrics.expert_load(step_eids, num_experts)
    lin_p = placement.linear(num_experts, gpus)

    gpu_toks_per_layer = np.zeros((num_layers, gpus))
    for l in range(num_layers):
        for g, exps in enumerate(lin_p):
            gpu_toks_per_layer[l, g] = loads_all[l, exps].sum()
    layer_imbs = gpu_toks_per_layer.max(axis=1) / gpu_toks_per_layer.mean(axis=1)
    rep_layer = int(np.argsort(layer_imbs)[int(0.75 * num_layers)])
    rep_loads = loads_all[rep_layer]
    rep_gpu_toks = np.array([rep_loads[exps].sum() for exps in lin_p], dtype=float)
    tok_norm = rep_gpu_toks / rep_gpu_toks.mean()
    tok_imb = float(tok_norm.max())

    stops = [
        (2493.0, "H100 FP8 (measured)", "HBM-bound"),
        (1200.0, "H200 FP8 (est.)", "still HBM-bound"),
        (600.0,  "H100 bf16 (est.)", "hottest experts cross"),
        (150.0,  "A100 bf16 (est.)", "compute-bound"),
        (16.0,   "Compute-bound (cost ≈ n)", "skew = wall-clock"),
    ]

    schedule: list[tuple[float, str, str, int]] = []
    hold_ms = 1100
    step_ms = 42  # ~24 fps smooth motion
    n_interp = 18
    for i, (nb, lbl, tag) in enumerate(stops):
        schedule.append((nb, lbl, tag, hold_ms))
        if i + 1 < len(stops):
            nb_next, lbl_next, tag_next = stops[i + 1]
            log_a, log_b = np.log(nb), np.log(nb_next)
            for s in range(1, n_interp):
                u = ease_in_out(s / n_interp)
                nb_u = float(np.exp(log_a + (log_b - log_a) * u))
                schedule.append((nb_u, lbl if u < 0.5 else lbl_next, tag if u < 0.5 else tag_next, step_ms))
    log_a, log_b = np.log(stops[-1][0]), np.log(stops[0][0])
    for s in range(1, 20):
        u = ease_in_out(s / 20)
        nb_u = float(np.exp(log_a + (log_b - log_a) * u))
        schedule.append((nb_u, "Resetting to H100 FP8", "HBM-bound", step_ms))

    fig = plt.figure(figsize=(11.2, 6.2), dpi=dpi, facecolor=C["bg"])
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.0, 1.0],
        left=0.07, right=0.96, top=0.77, bottom=0.11, wspace=0.25, hspace=0.44,
    )
    ax_roof = fig.add_subplot(gs[:, 0])
    ax_tok = fig.add_subplot(gs[0, 1])
    ax_time = fig.add_subplot(gs[1, 1])

    x_curve = np.geomspace(1.0, 4096.0, 400)
    gpu_x = np.arange(gpus)
    gpu_labels = [f"G{g}" for g in range(gpus)]
    y_lo = 0.55
    y_hi = float(tok_norm.max()) + 0.19

    def style_ax(ax):
        ax.set_facecolor(C["card"])
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(C["card_edge"])
            ax.spines[sp].set_linewidth(1.1)
        ax.tick_params(colors=C["muted"], labelsize=9.5, length=4, width=0.9)
        ax.grid(axis="y", color=C["grid"], linestyle="-", linewidth=0.7, alpha=0.85)
        ax.set_axisbelow(True)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for nb, lbl, tag, dur in schedule:
        fig.texts.clear()
        for ax in (ax_roof, ax_tok, ax_time):
            ax.clear()
            style_ax(ax)

        # Crisp header + pill-style status line
        fig.text(
            0.07, 0.945,
            "Why Huge Token Skew Disappears on H100 FP8",
            color=C["text"], fontsize=17, fontweight="bold", ha="left", va="top",
        )
        fig.text(
            0.07, 0.880,
            f"Real Qwen3.6 chat prefill (T = 2,048, Layer {rep_layer}, EP8 linear)  |  {lbl}  •  {tag}",
            color=C["amber"], fontsize=10.5, ha="left", va="top",
        )

        # --- Left: Roofline curve + glow + 256 real experts ---
        y_curve = np.maximum(1.0, x_curve / nb)
        # Subtle glow under curve
        ax_roof.plot(x_curve, y_curve, color=C["cyan"], linewidth=6.5, alpha=0.14, zorder=2)
        ax_roof.plot(x_curve, y_curve, color=C["cyan"], linewidth=2.6, zorder=3, label="cost(n) = max(1, n / n_break)")
        ax_roof.axvline(nb, color=C["amber"], linestyle="--", linewidth=1.8, alpha=0.9, zorder=2)

        ax_roof.axvspan(1.0, min(nb, 4096.0), color=C["green"], alpha=0.07, zorder=1)
        ax_roof.text(
            1.35, 1.42,
            "HBM-bound\n(flat time)", color=C["green"], fontsize=9, ha="left", va="bottom", fontweight="bold"
        )

        active_n = rep_loads[rep_loads > 0]
        active_y = np.maximum(1.0, active_n / nb)
        above = active_n > nb
        ax_roof.scatter(
            active_n[~above], active_y[~above],
            color=C["green"], s=28, alpha=0.72, edgecolors="none", zorder=4, label="Expert on HBM floor"
        )
        if above.any():
            # Glow halo for compute-bound experts
            ax_roof.scatter(active_n[above], active_y[above], color=C["coral_bright"], s=85, alpha=0.18, edgecolors="none", zorder=4)
            ax_roof.scatter(
                active_n[above], active_y[above],
                color=C["coral_bright"], s=34, alpha=0.95, edgecolors=C["bg"], linewidths=0.5, zorder=5,
                label=f"Compute-bound ({int(above.sum())}/256)"
            )

        ax_roof.set_xscale("log")
        ax_roof.set_yscale("log")
        ax_roof.set_xlim(1, 4096)
        ax_roof.set_ylim(0.85, 65)
        ax_roof.set_xlabel("Tokens routed to a single expert in one step (n)", color=C["text"], fontsize=10, labelpad=6)
        ax_roof.set_ylabel("Relative expert time  cost(n) / t_mem", color=C["text"], fontsize=10, labelpad=6)
        ax_roof.set_title("Per-Expert Roofline (256 real experts)", color=C["text"], fontsize=11.5, pad=10, fontweight="bold")
        if nb > 600:
            ax_roof.text(nb * 0.84, 13.5, f"n_break = {nb:,.0f}", color=C["amber"], fontsize=10,
                         fontweight="bold", fontfamily=MONO_FONT, ha="right")
        else:
            ax_roof.text(nb * 1.18, 13.5, f"n_break = {nb:,.0f}", color=C["amber"], fontsize=10,
                         fontweight="bold", fontfamily=MONO_FONT, ha="left")
        leg = ax_roof.legend(loc="upper left", frameon=True, facecolor=C["bg"], edgecolor=C["card_edge"], fontsize=8.8)
        for txt in leg.get_texts():
            txt.set_color(C["text"])

        # --- Top-right: Token count per GPU ---
        tok_colors = [C["coral_bright"] if v == tok_norm.max() else C["bar_tok"] for v in tok_norm]
        _draw_rounded_bars(ax_tok, gpu_x, tok_norm, y_lo, tok_colors)
        ax_tok.axhline(1.0, color=C["mean_line"], linestyle=":", linewidth=1.3, zorder=2)
        ax_tok.set_xlim(-0.6, gpus - 0.4)
        ax_tok.set_xticks(gpu_x)
        ax_tok.set_xticklabels(gpu_labels)
        ax_tok.set_ylim(y_lo, y_hi)
        ax_tok.set_ylabel("Tokens / mean", color=C["text"], fontsize=9.5)
        ax_tok.set_title(
            f"1. Token Load per GPU   (max/mean = {tok_imb:.2f}×)",
            color=C["text"], fontsize=10.8, pad=8, fontweight="bold",
        )
        max_g_tok = int(np.argmax(tok_norm))
        ax_tok.text(
            max_g_tok, tok_norm[max_g_tok] + 0.035, f"{tok_norm[max_g_tok]:.2f}×",
            color=C["coral_bright"], fontsize=9.5, fontweight="bold", fontfamily=MONO_FONT, ha="center"
        )

        # --- Bottom-right: Real Wall-Clock Time per GPU ---
        cost = CostModel(1.0, 0.0, 1.0 / nb)
        g_costs = metrics.gpu_costs(rep_loads, lin_p, cost)
        time_norm = g_costs / g_costs.mean()
        time_imb = float(time_norm.max())

        sev = (time_imb - 1.08) / max(tok_imb - 1.08, 1e-6)
        max_g_time = int(np.argmax(time_norm))
        bar_col = _lerp_color(C["bar_time_flat"], C["amber"], sev * 0.72)
        peak_col = _lerp_color(C["bar_time_flat"], C["bar_time_hot"], sev)
        t_colors = [peak_col if g == max_g_time else bar_col for g in range(gpus)]

        _draw_rounded_bars(ax_time, gpu_x, time_norm, y_lo, t_colors)
        ax_time.axhline(1.0, color=C["mean_line"], linestyle=":", linewidth=1.3, zorder=2)
        ax_time.set_xlim(-0.6, gpus - 0.4)
        ax_time.set_xticks(gpu_x)
        ax_time.set_xticklabels(gpu_labels)
        ax_time.set_ylim(y_lo, y_hi)
        ax_time.set_ylabel("Wall time / mean", color=C["text"], fontsize=9.5)
        ax_time.set_title(
            f"2. GPU Wall-Clock Time   (max/mean = {time_imb:.2f}×)",
            color=peak_col if sev > 0.35 else C["green"],
            fontsize=10.8, pad=8, fontweight="bold",
        )
        ax_time.text(
            max_g_time, time_norm[max_g_time] + 0.035, f"{time_norm[max_g_time]:.2f}×",
            color=peak_col, fontsize=9.5, fontweight="bold", fontfamily=MONO_FONT, ha="center"
        )

        frames.append(fig_to_pil(fig))
        durations.append(dur)

    plt.close(fig)
    save_animation(frames, base_path, durations)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/gifs")
    ap.add_argument("--theme", default="dark", choices=["dark", "light"])
    ap.add_argument("--dpi", type=int, default=160)
    ap.add_argument("--only", default="hbm_cliff")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.only in ("all", "hbm_cliff"):
        make_hbm_cliff(out_dir / f"hbm_cliff_{args.theme}", theme=args.theme, dpi=args.dpi)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
