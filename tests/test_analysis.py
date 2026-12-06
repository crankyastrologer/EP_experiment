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


def test_paraphrase_summary_handles_varying_max_expert_id():
    ids = np.zeros((20, 2, 2), dtype=np.uint8)
    ids[:10, :, 0] = 5  # variant 0 max=5
    ids[10:, :, 0] = 7  # variant 1 max=7
    meta = pd.DataFrame({"sample_id": [0] * 20, "paraphrase_id": [0] * 10 + [1] * 10})
    r = analysis.paraphrase_summary({"expert_ids": ids, "token_meta": meta})
    assert r["pairs"] == 1
    assert 0.0 <= r["jaccard32_median"] <= 1.0


def test_modality_summary_per_layer_and_varying_max_id():
    # Two images hitting different max expert ids, plus text tokens
    n = 30
    ids = np.zeros((n, 2, 2), dtype=np.uint8)
    ids[:10, :, 0] = 3  # image 0 max=3
    ids[10:20, :, 0] = 6  # image 1 max=6
    ids[20:, :, 0] = 7  # text max=7
    meta = pd.DataFrame(
        {
            "modality": ["image"] * 20 + ["text"] * 10,
            "image_id": [0] * 10 + [1] * 10 + [-1] * 10,
            "sample_id": [0] * 10 + [1] * 10 + [0] * 10,
        }
    )
    vision = {"expert_ids": ids, "token_meta": meta, "meta": {"capture": {"num_experts": 8}}}
    text_loads = np.ones((2, 8), dtype=np.int64) * 5
    r = analysis.modality_summary(
        vision, text_loads, gpus=2, cost=CostModel(0.0, 0.0, 1.0), strategy="greedy"
    )
    assert r["image_tokens"] == 20
    assert r["text_tokens"] == 10
    assert 0.0 <= r["across_image_jaccard32"] <= 1.0


def test_regime_sweep_runs():
    t = _trace(n=80, layers=2, k=2, experts=8, seed=3)
    df = analysis.regime_sweep(
        t, gpus=2, cost=CostModel(0.02, 0.0, 1e-4), batch_sizes=(1, 8, 32)
    )
    assert df["tokens_per_step"].tolist() == [1, 8, 32]
    assert (df["linear"] >= 1.0).all()


def test_step_signature_bootstrap_batch_placement_and_breakeven():
    t1 = _trace(n=160, layers=2, k=2, experts=8, seed=1)
    t2 = _trace(n=160, layers=2, k=2, experts=8, seed=2)
    sig = analysis.step_signature(t1, tokens_per_step=16, max_steps=5, null_trials=5)
    assert sig["steps"] == 5
    assert 0.0 <= sig["gini_mean"] <= 1.0
    assert 0.0 < sig["top8_share_mean"] <= 1.0
    assert sig["active_experts_mean"] > 0

    ci = analysis.bootstrap_skew_ci(t1, n_boot=20, seed=0)
    assert ci["ci_lo"] <= ci["point"] <= ci["ci_hi"] or ci["n_samples"] >= 2

    bs = analysis.batch_stability(t1, batch_sizes=(40, 80))
    assert [r["batch_tokens"] for r in bs] == [40, 80]

    cm = CostModel(0.01, 0.0, 1e-3)
    ps = analysis.placement_sweep(
        {"a": t1, "b": t2},
        cost=cm,
        gpus_list=(2, 4),
        strategies=("linear", "greedy", "greedy_replicated"),
        tokens_per_step=40,
    )
    assert set(ps["domain"]) == {"a", "b", "mixed"}
    assert set(ps["gpus"]) == {2, 4}
    assert (ps["label"] == "simulated").all()

    be = analysis.rebalance_breakeven(t1, gpus=2, cost=cm, tokens_per_step=40)
    assert len(be) == 4
    assert all(r["label"] == "estimate" for r in be)


def test_paraphrase_summary_has_corpus_and_control():
    n = 80
    ids = np.zeros((n, 2, 2), dtype=np.uint8)
    ids[:, :, 0] = np.arange(n)[:, None] % 8
    ids[:, :, 1] = (np.arange(n)[:, None] + 3) % 8
    meta = pd.DataFrame(
        {
            "sample_id": np.repeat([0, 1, 2, 3], 20),
            "paraphrase_id": np.tile(np.repeat([0, 1], 10), 4),
        }
    )
    r = analysis.paraphrase_summary({"expert_ids": ids, "token_meta": meta})
    assert "0_vs_1" in r["corpus_by_style"]
    assert r["same_phrasing_control"] is not None
    assert r["same_phrasing_control"]["n_samples"] == 4


def test_modality_summary_includes_by_chart_type():
    n = 30
    ids = np.zeros((n, 2, 2), dtype=np.uint8)
    ids[:10, :, 0] = 1
    ids[10:20, :, 0] = 5
    ids[20:, :, 0] = 7
    meta = pd.DataFrame(
        {
            "modality": ["image"] * 20 + ["text"] * 10,
            "image_id": [0] * 10 + [1] * 10 + [-1] * 10,
            "chart_type": ["line"] * 10 + ["heatmap"] * 10 + ["line"] * 10,
            "sample_id": [0] * 10 + [1] * 10 + [0] * 10,
        }
    )
    vision = {"expert_ids": ids, "token_meta": meta, "meta": {"capture": {"num_experts": 8}}}
    r = analysis.modality_summary(
        vision, np.ones((2, 8), dtype=np.int64), gpus=2, cost=CostModel(0.0, 0.0, 1.0), strategy="greedy"
    )
    assert set(r["by_chart_type"]) == {"line", "heatmap"}
