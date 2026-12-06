import numpy as np
import pytest

from moe_ep import metrics, nulls, placement
from moe_ep.costs import CostModel, fit
from moe_ep.nulls import expert_skew_floor, uniform_routes


def test_linear_and_round_robin_partition_experts():
    for g in (2, 4, 8):
        for f in (placement.linear, placement.round_robin):
            p = f(256, g)
            assert sum(len(x) for x in p) == 256
            assert sorted(e for x in p for e in x) == list(range(256))
            assert all(set(x).isdisjoint(y) for i, x in enumerate(p) for y in p[i + 1 :])


def test_greedy_never_worse_than_linear_on_same_load():
    rng = np.random.default_rng(0)
    load = rng.zipf(1.6, 256).astype(np.float64)
    cost = CostModel(t_mem=0.02, a=0.001, b=1e-3)
    lin = placement.linear(256, 8)
    gre = placement.greedy(load, 8, cost)
    c_lin = metrics.gpu_costs(load, lin, cost)
    c_gre = metrics.gpu_costs(load, gre, cost)
    assert c_gre.max() <= c_lin.max() + 1e-9


def test_replication_reduces_or_matches_max_cost():
    rng = np.random.default_rng(1)
    load = rng.zipf(1.5, 256).astype(np.float64)
    cost = CostModel(t_mem=0.02, a=0.001, b=1e-3)
    base = placement.greedy(load, 8, cost)
    rep = placement.replicate(load, 8, cost, 8, base=base)
    c0 = metrics.gpu_costs(load, base, cost).max()
    c1 = metrics.gpu_costs(load, rep, cost).max()
    assert c1 <= c0 + 1e-9


def test_skew_of_uniform_routes_is_near_one_at_large_n():
    routes = uniform_routes(200_000, seed=3)
    s = metrics.expert_skew(nulls.loads_from_routes(routes)[None, :])[0]
    assert 1.0 < s < 1.15


def test_null_floor_shrinks_with_tokens():
    small = expert_skew_floor(512, trials=40, seed=0)["p99"]
    big = expert_skew_floor(32768, trials=40, seed=0)["mean"]
    assert small > big


def test_spearman_perfect_and_inverted():
    a = np.arange(50, dtype=float)
    assert metrics.spearman(a, a) == pytest.approx(1.0)
    assert metrics.spearman(a, a[::-1]) == pytest.approx(-1.0)


def test_js_divergence_zero_for_identical():
    p = np.array([1.0, 2.0, 3.0])
    assert metrics.js_divergence(p, p) == pytest.approx(0.0, abs=1e-9)


def test_cost_fit_recovers_synthetic_model():
    true = CostModel(t_mem=0.05, a=0.01, b=2e-4)
    n = np.array([1, 2, 4, 8, 16, 64, 256, 1024])
    fitted = fit(n, true(n))
    assert fitted.t_mem == pytest.approx(true.t_mem, rel=0.05)
    assert fitted.b == pytest.approx(true.b, rel=0.15)
    assert fitted.n_break == pytest.approx(true.n_break, rel=0.25)


def test_gpu_imbalance_of_perfect_balance_is_one():
    loads = np.full((4, 256), 8.0)
    p = placement.linear(256, 8)
    cost = CostModel(t_mem=1.0, a=0.0, b=0.0)
    assert metrics.gpu_imbalance(loads, p, cost) == pytest.approx(1.0)


def test_fit_slope_recovers_marginal_cost():
    from moe_ep.costs import fit_slope

    n = np.array([1, 4, 16, 64, 256, 1024], dtype=float)
    b = 2e-4
    launch = 0.05  # per-call overhead, must not enter the per-expert model
    m = fit_slope(n, launch + b * n, t_mem=1e-3, min_n=64)
    assert m.b == pytest.approx(b, rel=1e-6)
    assert m.t_mem == 1e-3
    assert m.a == 0.0
    assert m.n_break == pytest.approx(1e-3 / b)


def test_cost_model_zero_tokens_is_zero():
    cm = CostModel(t_mem=0.02, a=0.001, b=1e-4)
    assert float(cm(0.0)) == 0.0
    assert cm(np.array([0.0, 1.0])).tolist() == pytest.approx([0.0, 0.02])
    # Decode B=1: all 8 active experts on GPU 0 under linear EP8 -> imbalance = 8.0
    load = np.zeros((1, 256), dtype=np.int64)
    load[0, :8] = 1
    assert metrics.gpu_imbalance(load, placement.linear(256, 8), cm) == pytest.approx(8.0)


def test_replicate_handles_multiple_hot_experts():
    load = np.zeros(16, dtype=np.float64)
    load[0] = 100.0
    load[1] = 99.0
    load[2:] = 1.0
    cost = CostModel(t_mem=0.0, a=0.0, b=1.0)
    base = placement.greedy(load, 4, cost)
    rep = placement.replicate(load, 4, cost, n_replicas=4, base=base)
    assert sum(len(g) for g in rep) > 17  # must not stop after only 1 replica
    c0 = metrics.gpu_costs(load, base, cost).max()
    c1 = metrics.gpu_costs(load, rep, cost).max()
    assert c1 < c0 * 0.7


def test_gini_topk_share_and_active_experts():
    uniform = np.full((2, 16), 4.0)
    assert metrics.gini(uniform).tolist() == pytest.approx([0.0, 0.0])
    assert metrics.topk_share(uniform, k=4).tolist() == pytest.approx([0.25, 0.25])
    assert metrics.active_experts(uniform).tolist() == [16, 16]

    concentrated = np.zeros((1, 16), dtype=np.float64)
    concentrated[0, 0] = 100.0
    assert metrics.gini(concentrated)[0] == pytest.approx(15.0 / 16.0)
    assert metrics.topk_share(concentrated, k=1)[0] == pytest.approx(1.0)
    assert metrics.active_experts(concentrated)[0] == 1
