import numpy as np
import pytest

from moe_ep import eplb_sim as es


def test_balancedness_uniform():
    assert es.balancedness(np.array([2.0, 2.0, 2.0, 2.0])) == pytest.approx(1.0)


def test_balancedness_zero_is_nan():
    assert np.isnan(es.balancedness(np.zeros(4)))


def test_linear_copies_contiguous():
    copies = es.linear_copies(8, 4)
    assert copies == [[0], [0], [1], [1], [2], [2], [3], [3]]


def test_rank_counts_splits_replicas_evenly():
    copies = [[0, 1], [1], [0]]
    counts = es.rank_counts(np.array([4, 2, 2]), copies, 2)
    assert counts.tolist() == pytest.approx([4.0, 4.0])


def test_step_loads_shape_and_totals():
    ids = np.zeros((6, 2, 2), dtype=np.uint8)
    ids[:, :, 0] = 1
    ids[0, :, 1] = 2
    loads = es.step_loads(ids, tokens_per_step=3)
    assert loads.shape == (2, 2, 3)
    assert loads.sum() == ids.size


def test_assign_balanced_capacity_without_replicas():
    load = np.arange(8, dtype=np.float64)
    copies = es.assign_balanced(load, gpus=4, replicas=0)
    assert sum(len(c) for c in copies) == 8
    per_rank = [0] * 4
    for ranks in copies:
        for g in ranks:
            per_rank[g] += 1
    assert per_rank == [2, 2, 2, 2]


def test_assign_balanced_with_replicas_fills_slots():
    load = np.arange(8, dtype=np.float64)
    copies = es.assign_balanced(load, gpus=4, replicas=4)
    assert sum(len(c) for c in copies) == 12
    per_rank = [0] * 4
    for ranks in copies:
        for g in ranks:
            per_rank[g] += 1
    assert per_rank == [3, 3, 3, 3]


def test_pair_changes_counts_a_swap_as_two_moves():
    old = [[0], [1], [2], [3]]
    new = [[1], [0], [2], [3]]
    assert es.pair_changes(old, new) == 2


def test_simulate_frozen_never_moves():
    rng = np.random.default_rng(0)
    loads = rng.integers(0, 20, size=(5, 2, 8))
    rows = es.simulate(loads, 4, window=2, interval=0)
    assert len(rows) == 5
    assert all(r["moved_entries"] == 0 for r in rows)
    assert all(r["moved_bytes"] == 0 for r in rows)


def test_simulate_live_improves_skewed_placement():
    loads = np.zeros((4, 1, 8), dtype=np.int64)
    loads[:, 0, 0] = 8
    loads[:, 0, 1] = 8
    frozen = es.simulate(loads, 4, window=1, interval=0)
    live = es.simulate(loads, 4, window=1, interval=1)
    assert es.summarise(live)["balancedness_mean"] > es.summarise(frozen)[
        "balancedness_mean"
    ]
    assert sum(r["moved_entries"] for r in live) > 0


def test_simulate_replicas_split_a_single_hot_expert():
    loads = np.zeros((4, 1, 8), dtype=np.int64)
    loads[:, 0, 0] = 8
    no_rep = es.simulate(loads, 4, window=1, interval=1, replicas=0)
    rep = es.simulate(loads, 4, window=1, interval=1, replicas=4)
    assert es.summarise(rep)["balancedness_mean"] > es.summarise(no_rep)[
        "balancedness_mean"
    ]


def test_simulate_is_per_layer_and_counts_all_layers():
    # Layer 0 hot on experts 0,1,2,3 (GPUs 0,1 under linear);
    # Layer 1 hot on experts 0,1,4,5 (GPUs 0,2 under linear).
    # Summed linear counts are [40, 20, 20, 0] -> balancedness 0.5.
    # Per-layer EPLB spreads each layer's 4 hot experts 1 per GPU -> [20,20,20,20] (1.0).
    loads = np.zeros((4, 2, 8), dtype=np.int64)
    loads[:, 0, [0, 1, 2, 3]] = 10
    loads[:, 1, [0, 1, 4, 5]] = 10
    frozen = es.simulate(loads, 4, window=1, interval=0)
    live = es.simulate(loads, 4, window=1, interval=1)
    assert es.summarise(live)["balancedness_mean"] > es.summarise(frozen)["balancedness_mean"]
    assert live[-1]["balancedness"] == pytest.approx(1.0)
    assert sum(r["moved_entries"] for r in live) >= 4
