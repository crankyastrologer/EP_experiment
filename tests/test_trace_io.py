import numpy as np
import pandas as pd
import pytest

from moe_ep.trace_io import load_trace, save_trace, validate_trace


def _fake_trace(tmp_path, n=64, l=40, k=8, weight_err=0.0):
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 256, size=(n, l, k), dtype=np.uint8)
    w = np.full((n, l, k), 1.0 / k, dtype=np.float16)
    w[0, 0, 0] = np.float16(w[0, 0, 0] + weight_err)
    meta = pd.DataFrame(
        {
            "domain": "chat",
            "sample_id": np.zeros(n, dtype=np.int32),
            "pos": np.arange(n, dtype=np.int32),
            "token_id": rng.integers(0, 1000, size=n, dtype=np.int32),
            "is_generated": False,
            "is_template": False,
        }
    )
    return ids, w, meta


def test_round_trip(tmp_path):
    ids, w, meta = _fake_trace(tmp_path)
    d = save_trace(
        tmp_path / "run",
        tokens=meta["token_id"].to_numpy(),
        expert_ids=ids,
        gate_weights=w,
        token_meta=meta,
        meta={"run_id": "x"},
        layers=list(range(40)),
    )
    t = load_trace(d)
    assert t["expert_ids"].shape == (64, 40, 8)
    assert t["expert_ids"].dtype == np.uint8
    assert np.array_equal(t["tokens"], meta["token_id"].to_numpy())
    assert validate_trace(d) == []


def test_bad_weight_sum_is_caught(tmp_path):
    ids, w, meta = _fake_trace(tmp_path, weight_err=0.05)
    d = save_trace(
        tmp_path / "bad",
        tokens=meta["token_id"].to_numpy(),
        expert_ids=ids,
        gate_weights=w,
        token_meta=meta,
        meta={},
        layers=list(range(40)),
    )
    assert any("sum" in p for p in validate_trace(d))


def test_wrong_layer_count_is_caught(tmp_path):
    ids, w, meta = _fake_trace(tmp_path, l=41)
    d = save_trace(
        tmp_path / "bad_l",
        tokens=meta["token_id"].to_numpy(),
        expert_ids=ids,
        gate_weights=w,
        token_meta=meta,
        meta={},
        layers=list(range(41)),
    )
    assert any("expected 40" in p for p in validate_trace(d))


def test_mismatched_meta_length_raises(tmp_path):
    ids, w, meta = _fake_trace(tmp_path)
    with pytest.raises(ValueError):
        save_trace(
            tmp_path / "x",
            tokens=meta["token_id"].to_numpy()[:-1],
            expert_ids=ids,
            token_meta=meta,
            meta={},
            layers=list(range(40)),
        )
