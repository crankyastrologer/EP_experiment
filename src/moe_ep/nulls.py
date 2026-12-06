"""Null model: uniform random top-k over experts, at the same token count.

If the measured imbalance is not clearly above these floors, the honest reading
is "this is sampling noise", and the write-up says so. Simulate, never rely on
the normal approximation except as a sanity check.
"""

from __future__ import annotations

import numpy as np


def uniform_routes(
    n_tokens: int,
    num_experts: int = 256,
    top_k: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """[T, K] expert ids drawn without replacement per token, uniform."""
    rng = np.random.default_rng(seed)
    # argpartition of random scores is a correct uniform sample of K distinct
    # ids per token, in O(E) instead of a Python loop over T.
    scores = rng.random((n_tokens, num_experts), dtype=np.float32)
    idx = np.argpartition(scores, top_k - 1, axis=1)[:, :top_k]
    return idx.astype(np.uint8)


def loads_from_routes(routes: np.ndarray, num_experts: int = 256) -> np.ndarray:
    """[T, K] -> [E] counts."""
    return np.bincount(routes.ravel(), minlength=num_experts)


def skew_from_routes(routes: np.ndarray, num_experts: int = 256) -> float:
    load = loads_from_routes(routes, num_experts)
    return float(load.max() / load.mean())


def expert_skew_floor(
    n_tokens: int,
    num_experts: int = 256,
    top_k: int = 8,
    trials: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Distribution of max/mean under the null at a given token count."""
    vals = np.empty(trials)
    for t in range(trials):
        routes = uniform_routes(n_tokens, num_experts, top_k, seed=seed + t)
        vals[t] = skew_from_routes(routes, num_experts)
    return {
        "mean": float(vals.mean()),
        "p50": float(np.quantile(vals, 0.50)),
        "p99": float(np.quantile(vals, 0.99)),
        "max": float(vals.max()),
    }
