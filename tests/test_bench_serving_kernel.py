"""Unit tests for moe_ep.bench_serving_kernel (CPU-safe, no GPU/vLLM required)."""

from __future__ import annotations

import numpy as np
import torch

from moe_ep.bench_serving_kernel import (
    HIDDEN,
    _bootstrap_aggregate_recovery,
    _bootstrap_median_ci,
    _bootstrap_paired_delta_us,
    make_routing_tensors_from_counts,
)


def test_bootstrap_median_ci():
    med, lo, hi = _bootstrap_median_ci([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    assert abs(med - 1.3) < 1e-9
    assert lo <= med <= hi
    assert _bootstrap_median_ci([2.5]) == (2.5, 2.5, 2.5)


def test_bootstrap_aggregate_recovery_point_inside_ci_even_with_below_null_sample():
    # One sample sits below null (1.05 < 1.10), which used to produce NaNs in per-sample ratios
    lin = [1.05, 1.20, 1.25, 1.30, 1.22, 1.28]
    grd = [1.06, 1.12, 1.15, 1.14, 1.13, 1.16]
    nul = [1.09, 1.10, 1.11, 1.10]
    pt, lo, hi = _bootstrap_aggregate_recovery(lin, grd, nul)
    assert np.isfinite(pt) and np.isfinite(lo) and np.isfinite(hi)
    assert lo <= pt <= hi


def test_bootstrap_paired_delta_us():
    lin = [0.250, 0.260, 0.255, 0.270, 0.265]
    grd = [0.210, 0.215, 0.220, 0.215, 0.225]
    pt, lo, hi = _bootstrap_paired_delta_us(lin, grd)
    assert abs(pt - 43.0) < 1e-6
    assert lo <= pt <= hi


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
