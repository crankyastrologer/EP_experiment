import numpy as np
import pandas as pd

from moe_ep import analysis
from moe_ep.costs import CostModel


def _trace(n=40, layers=2, k=2, experts=8, seed=0):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, experts, (n, layers, k), dtype=np.uint8)
    meta = pd.DataFrame(
        {
            "sample_id": np.repeat(np.arange(n // 10), 10),
            "is_generated": np.tile([False] * 5 + [True] * 5, n // 10),
            "is_template": False,
            "modality": "text",
            "image_id": -1,
            "paraphrase_id": 0,
        }
    )
    return {"expert_ids": ids, "token_meta": meta}


def test_loads_from_trace_and_mask():
    t = _trace()
    load = analysis.loads_from_trace(t)
    assert load.shape == (2, 8)
    assert load.sum() == t["expert_ids"].size
    mask = t["token_meta"]["is_generated"].to_numpy(dtype=bool)
    prompt = analysis.loads_from_trace(t, mask=~mask)
    assert prompt.sum() + analysis.loads_from_trace(t, mask=mask).sum() == load.sum()


def test_skew_vs_null_returns_floor():
    t = _trace()
    r = analysis.skew_vs_null(
        analysis.loads_from_trace(t), top_k=2, trials=2
    )
    assert r["tokens"] == 40
    assert r["null_mean"] >= 1.0
    assert r["layers"] == 2


def test_stability_identical_is_one():
    t = _trace()
    load = analysis.loads_from_trace(t)
    r = analysis.stability(load, load)
    assert r["spearman_median"] == 1.0
    assert r["jaccard32_median"] == 1.0


def test_fit_eval_linear_matches_linear_baseline():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 50, (2, 8)).astype(float)
    b = rng.integers(0, 50, (2, 8)).astype(float)
    r = analysis.fit_eval(
        a,
        b,
        gpus=2,
        cost=CostModel(0.0, 0.0, 1.0),
        strategy="linear",
        top_k=2,
        null_trials=1,
    )
    assert r["fitted"] == r["linear"]
    assert np.isnan(r["recovery_mean"]) or r["recovery_mean"] <= 1.0


def test_transfer_matrix_shape_and_floor():
    traces = {"a": _trace(seed=1), "b": _trace(seed=2)}
    df = analysis.transfer_matrix(
        traces, gpus=2, cost=CostModel(0.0, 0.0, 1.0), strategy="linear", replicas=0
    )
    assert df.shape == (4, 8)
    assert (df["null_mean"] >= 1.0).all()


def test_paraphrase_summary_runs():
    n = 60
    ids = np.zeros((n, 2, 2), dtype=np.uint8)
    meta = pd.DataFrame(
        {
            "sample_id": np.repeat([1, 2], 30),
            "paraphrase_id": np.tile(np.repeat([0, 1, 2], 10), 2),
        }
    )
    # Make variant loads differ but remain valid.
    ids[:30, :, 0] = np.arange(30)[:, None] % 8
    ids[30:, :, 0] = (np.arange(30)[:, None] + 1) % 8
    t = {"expert_ids": ids, "token_meta": meta}
    r = analysis.paraphrase_summary(t)
    assert r["pairs"] == 4
    assert 0.0 <= r["jaccard32_median"] <= 1.0
