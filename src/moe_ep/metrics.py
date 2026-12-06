"""Metrics: skew, GPU imbalance under a cost model, stability, recovery.

Conventions
-----------
- A load vector is counts per expert for one layer over a token window.
- A placement maps experts to GPUs; replication means one expert sits on
  several GPUs and its tokens are split evenly (the "even split" policy).
- `gpu_imbalance` sums cost over the MoE layers of a step, then takes
  max/mean across GPUs. That is the quantity EP actually pays.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Cost = Callable[[np.ndarray], np.ndarray]


# --------------------------------------------------------------------- basics
def expert_load(expert_ids: np.ndarray, num_experts: int = 256) -> np.ndarray:
    """[N, L, K] uint8 -> [L, E] int64 counts."""
    n, l, _ = expert_ids.shape
    out = np.zeros((l, num_experts), dtype=np.int64)
    for layer in range(l):
        out[layer] = np.bincount(
            expert_ids[:, layer, :].ravel(), minlength=num_experts
        )
    return out


def expert_skew(load: np.ndarray) -> np.ndarray:
    """max/mean per row. [L, E] -> [L]."""
    mean = load.mean(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = load.max(axis=-1) / mean
    return np.where(mean > 0, s, np.nan)


def gini(load: np.ndarray) -> np.ndarray:
    """Gini coefficient per row. [..., E] -> [...]. 0 = uniform, ~1 = single expert."""
    arr = np.asarray(load, dtype=np.float64)
    xs = np.sort(arr, axis=-1)
    e = xs.shape[-1]
    idx = np.arange(1, e + 1, dtype=np.float64)
    total = xs.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = ((2.0 * idx - e - 1.0) * xs).sum(axis=-1) / (e * total)
    return np.where(total > 0, g, np.nan)


def topk_share(load: np.ndarray, k: int = 8) -> np.ndarray:
    """Fraction of load captured by the top-k experts per row. [..., E] -> [...]."""
    arr = np.asarray(load, dtype=np.float64)
    k = min(k, arr.shape[-1])
    xs = np.sort(arr, axis=-1)[..., -k:]
    total = arr.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = xs.sum(axis=-1) / total
    return np.where(total > 0, s, np.nan)


def active_experts(load: np.ndarray) -> np.ndarray:
    """Count of experts with >0 tokens per row. [..., E] -> [...]."""
    return (np.asarray(load) > 0).sum(axis=-1)


def gpu_costs(
    load_layer: np.ndarray,
    placement: Sequence[Sequence[int]],
    cost: Cost,
) -> np.ndarray:
    """Cost per GPU for one layer.

    `placement[g]` is the list of experts with a replica on GPU g. If an expert
    appears on r GPUs its tokens are split evenly, so each replica pays
    cost(n_e / r).
    """
    g = len(placement)
    counts = np.zeros(len(load_layer), dtype=np.int64)
    for experts in placement:
        for e in experts:
            counts[e] += 1
    per_expert = np.zeros(len(load_layer), dtype=np.float64)
    has = counts > 0
    per_expert[has] = cost(load_layer[has] / counts[has])

    out = np.zeros(g, dtype=np.float64)
    for gi, experts in enumerate(placement):
        if experts:
            out[gi] = per_expert[list(experts)].sum()
    return out


def gpu_imbalance(
    loads: np.ndarray,
    placement: Sequence[Sequence[int]],
    cost: Cost,
) -> float:
    """[L, E] loads, one placement for every layer -> max/mean across GPUs."""
    return gpu_imbalance_layered(loads, [placement] * loads.shape[0], cost)


def gpu_imbalance_layered(
    loads: np.ndarray,
    placements: Sequence[Sequence[Sequence[int]]],
    cost: Cost,
) -> float:
    """Per-layer placements -> max_gpu/mean_gpu of cost summed over layers."""
    g = len(placements[0])
    total = np.zeros(g, dtype=np.float64)
    for layer in range(loads.shape[0]):
        total += gpu_costs(loads[layer], placements[layer], cost)
    m = total.mean()
    return float(total.max() / m) if m > 0 else float("nan")


def excess(x: float) -> float:
    return x - 1.0


def recovery(baseline: float, new: float, null_floor: float) -> float:
    """Fraction of the above-floor imbalance removed. NaN if baseline is at floor."""
    denom = baseline - null_floor
    if denom <= 1e-9:
        return float("nan")
    return (baseline - new) / denom


# ------------------------------------------------------------------- stability
def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared (no scipy)."""
    x = np.asarray(x)
    sorter = np.argsort(x, kind="mergesort")
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(x))
    xs = x[sorter]
    obs = np.r_[True, xs[1:] != xs[:-1]]
    dense = obs.cumsum()[inv]
    count = np.r_[np.nonzero(obs)[0], len(x)]
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = rankdata(a), rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence in bits between two load vectors."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int = 32) -> float:
    ta = set(np.argsort(a)[-k:].tolist())
    tb = set(np.argsort(b)[-k:].tolist())
    return len(ta & tb) / len(ta | tb)


def bootstrap_ci(
    values: np.ndarray,
    stat: Callable[[np.ndarray], float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile CI over rows of `values` (e.g. per-sample loads)."""
    rng = np.random.default_rng(seed)
    n = len(values)
    draws = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = stat(values[idx])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(stat(values)), float(lo), float(hi)
