import numpy as np

from moe_ep.precision_check import compare_sets


def test_identical_sets_agree():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (50, 4, 8), dtype=np.uint8)
    r = compare_sets(a, a.copy())
    assert r["exact_agreement"] == 1.0
    assert r["mean_jaccard"] == 1.0


def test_one_expert_flip_is_detected():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 256, (50, 4, 8), dtype=np.uint8)
    a = np.stack([np.sort(x, axis=-1) for x in a])  # distinct, sorted
    b = a.copy()
    b[0, 0, 0] = (int(b[0, 0, 0]) + 1) % 256
    r = compare_sets(a, b)
    assert r["exact_agreement"] < 1.0
    assert r["mean_jaccard"] < 1.0
    assert r["per_layer"][0]["tokens_any_change"] == 1


def test_shape_mismatch_raises():
    a = np.zeros((2, 3, 8), dtype=np.uint8)
    b = np.zeros((2, 4, 8), dtype=np.uint8)
    try:
        compare_sets(a, b)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
