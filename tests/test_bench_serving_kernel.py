"""Unit tests for moe_ep.bench_serving_kernel (CPU-safe, no GPU/vLLM required)."""

from __future__ import annotations

import numpy as np
import torch

from moe_ep.bench_serving_kernel import (
    HIDDEN,
    _bootstrap_median_ci,
    make_routing_tensors_from_counts,
)


def test_bootstrap_median_ci():
    med, lo, hi = _bootstrap_median_ci([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    assert abs(med - 1.3) < 1e-9
    assert lo <= med <= hi
    assert _bootstrap_median_ci([2.5]) == (2.5, 2.5, 2.5)


def test_make_routing_tensors_exact_counts():
    counts = np.array([0, 3, 0, 5, 2], dtype=np.int64)
    x, ids, w = make_routing_tensors_from_counts(counts, device="cpu")
    assert x.shape == (10, HIDDEN)
    assert x.dtype == torch.bfloat16
    assert ids.shape == (10, 1)
    assert w.shape == (10, 1)
    recovered = np.bincount(ids.squeeze(-1).numpy(), minlength=len(counts))
    np.testing.assert_array_equal(recovered, counts)


def test_make_routing_tensors_zero_total():
    counts = np.zeros(32, dtype=np.int64)
    x, ids, w = make_routing_tensors_from_counts(counts, device="cpu")
    assert x.shape == (0, HIDDEN)
    assert ids.shape == (0, 1)
    assert w.shape == (0, 1)
