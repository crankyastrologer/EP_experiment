#!/usr/bin/env python
"""Generate all project figures deterministically from `results/analysis/`.

Reads CSV/JSON outputs written by `python -m moe_ep.analysis` and saves
publication-clean PNGs under `--out` (default `results/figures/`). Every
placement figure is explicitly labelled "Simulated".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_e1_skew(df: pd.DataFrame, dst: Path) -> bool:
    sub = df[df["subset"] == "all"].copy()
    if sub.empty:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    x = np.arange(len(sub))
    y = sub["skew_median"].to_numpy(dtype=float)
    yerr = None
    if "skew_ci_lo" in sub and "skew_ci_hi" in sub:
        lo = np.maximum(0.0, y - sub["skew_ci_lo"].to_numpy(dtype=float))
        hi = np.maximum(0.0, sub["skew_ci_hi"].to_numpy(dtype=float) - y)
        yerr = np.vstack([lo, hi])
    ax.bar(x - 0.16, y, width=0.32, yerr=yerr, capsize=3, label="Observed median skew (95% CI)")
    ax.bar(
        x + 0.16,
        sub["null_mean"].to_numpy(dtype=float),
        width=0.32,
        alpha=0.75,
        label="Uniform null floor (mean)",
    )
    ax.scatter(
        x + 0.16,
        sub["null_p99"].to_numpy(dtype=float),
        marker="_",
        s=140,
        color="black",
        zorder=5,
        label="Uniform null p99",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sub["domain"].tolist())
    ax.set_ylabel("Per-layer expert skew (max / mean)")
    ax.set_title("E1: Per-layer routing skew vs. finite-batch uniform null floor")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return True


def plot_e3_transfer(df: pd.DataFrame, dst: Path) -> bool:
    if df.empty or not {"fit", "eval", "recovery_mean"}.issubset(df.columns):
        return False
    piv = df.pivot(index="fit", columns="eval", values="recovery_mean")
    mat = piv.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=150)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.25, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_xticklabels(piv.columns.tolist())
    ax.set_yticklabels(piv.index.tolist())
    ax.set_xlabel("Evaluated on (held-out half B)")
    ax.set_ylabel("Fitted on (half A)")
    ax.set_title("E3: Placement transfer recovery above null floor (Simulated)")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt = "nan" if np.isnan(v) else f"{v:.2f}"
            ax.text(j, i, txt, ha="center", va="center", color="black", fontsize=9)
    fig.colorbar(im, ax=ax, label="Recovery fraction")
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return True


def plot_e4_regimes(df: pd.DataFrame, dst: Path) -> bool:
    if df.empty:
        return False
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    x = df["tokens_per_step"].to_numpy(dtype=float)
    ax.plot(x, df["linear"], marker="o", label="Linear (simulated)")
    ax.plot(x, df["fitted"], marker="s", label="Fitted placement (simulated)")
    ax.plot(x, df["null_mean"], marker="^", linestyle="--", label="Uniform null floor")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Tokens per step (decode B -> prefill)")
    ax.set_ylabel("GPU cost imbalance (max / mean)")
    ax.set_title("E4: Prefill vs. decode imbalance under measured cost(n) (Simulated)")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return True


def plot_e5_breakeven(df: pd.DataFrame, dst: Path) -> bool:
    if df.empty:
        return False
    finite = df[np.isfinite(df["breakeven_steps"])].copy()
    if finite.empty:
        return False
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    y = np.arange(len(finite))
    ax.barh(y, finite["breakeven_steps"].to_numpy(dtype=float))
    ax.set_yticks(y)
    ax.set_yticklabels(finite["link"].tolist())
    ax.set_xlabel("Break-even steps (Estimate)")
    ax.set_title("E5: Rebalancing break-even steps across interconnects (Estimate)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return True


def plot_e8_modality(e8: dict, dst: Path) -> bool:
    if not e8:
        return False
    labels = ["Text (in vision req)", "Image (all)", "Within-image median"]
    vals = [
        e8.get("text_skew_median"),
        e8.get("image_skew_median"),
        e8.get("within_image_skew_median"),
    ]
    by_type = e8.get("by_chart_type") or {}
    for ct, info in sorted(by_type.items()):
        labels.append(f"Within-{ct}")
        vals.append(info.get("within_image_skew_median"))
    pairs = [(l, float(v)) for l, v in zip(labels, vals) if v is not None and not np.isnan(v)]
    if not pairs:
        return False
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    x = np.arange(len(pairs))
    ax.bar(x, [v for _, v in pairs])
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in pairs], rotation=20, ha="right")
    ax.set_ylabel("Per-layer expert skew (max / mean)")
    ax.set_title("E8: Image vs. text routing skew (incl. chart-type breakdown)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(dst)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()

    src = Path(args.analysis)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    made = []
    if (src / "e1_skew.csv").exists():
        if plot_e1_skew(pd.read_csv(src / "e1_skew.csv"), out / "e1_skew_vs_null.png"):
            made.append("e1_skew_vs_null.png")
    if (src / "e3_transfer.csv").exists():
        if plot_e3_transfer(pd.read_csv(src / "e3_transfer.csv"), out / "e3_transfer_matrix.png"):
            made.append("e3_transfer_matrix.png")
    if (src / "e4_regimes.csv").exists():
        if plot_e4_regimes(pd.read_csv(src / "e4_regimes.csv"), out / "e4_imbalance_vs_batch.png"):
            made.append("e4_imbalance_vs_batch.png")
    if (src / "e5_breakeven.csv").exists():
        if plot_e5_breakeven(pd.read_csv(src / "e5_breakeven.csv"), out / "e5_breakeven.png"):
            made.append("e5_breakeven.png")
    if (src / "analysis.json").exists():
        data = json.loads((src / "analysis.json").read_text())
        if "e8" in data and plot_e8_modality(data["e8"], out / "e8_within_vs_across.png"):
            made.append("e8_within_vs_across.png")

    print(f"wrote {len(made)} figures to {out}: {', '.join(made) or '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
