"""Placement strategies over 256 experts.

All strategies return a placement: `list[list[int]]` of length G, where
`placement[g]` is the set of experts with a copy on GPU g. An expert may appear
on several GPUs (replication); `metrics.gpu_costs` splits its tokens evenly.

These are simulations on real traces. vLLM v0.34.0 can only load `linear` for
this model (see docs/vllm-support.md), so every non-linear result is simulated.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Cost = Callable[[np.ndarray], np.ndarray]


def linear(num_experts: int, gpus: int) -> list[list[int]]:
    """Contiguous blocks, remainder to the first ranks. Matches vLLM `linear`."""
    base, rem = divmod(num_experts, gpus)
    out, start = [], 0
    for g in range(gpus):
        n = base + (1 if g < rem else 0)
        out.append(list(range(start, start + n)))
        start += n
    assert start == num_experts
    return out


def round_robin(num_experts: int, gpus: int) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(gpus)]
    for e in range(num_experts):
        out[e % gpus].append(e)
    return out


def _cost_of(experts: list[int], load: np.ndarray, cost: Cost) -> float:
    if not experts:
        return 0.0
    return float(cost(load[experts]).sum())


def greedy(
    load: np.ndarray,
    gpus: int,
    cost: Cost,
    *,
    capacity: int | None = None,
) -> list[list[int]]:
    """LPT-style cost-aware packing: hottest expert first, to the GPU where it
    adds the least to that GPU's total cost.

    `capacity` caps experts per GPU; by default ceil(E/G), which keeps the
    no-replication case even in memory as well as in cost.
    """
    num_experts = len(load)
    if capacity is None:
        capacity = int(np.ceil(num_experts / gpus))
    placement: list[list[int]] = [[] for _ in range(gpus)]
    totals = np.zeros(gpus, dtype=np.float64)
    order = np.argsort(load)[::-1]
    for e in order:
        c = float(cost(np.array([load[e]]))[0])
        best, best_val = -1, np.inf
        for g in range(gpus):
            if len(placement[g]) >= capacity:
                continue
            val = totals[g] + c
            if val < best_val:
                best, best_val = g, val
        if best < 0:
            raise RuntimeError("capacity too small for the expert count")
        placement[best].append(int(e))
        totals[best] += c
    return placement


def replicate(
    load: np.ndarray,
    gpus: int,
    cost: Cost,
    n_replicas: int,
    base: list[list[int]] | None = None,
) -> list[list[int]]:
    """Add up to `n_replicas` copies of experts on the bottleneck GPU, each
    time choosing the (expert, target GPU) pair that reduces max GPU cost most.
    """
    if base is None:
        base = greedy(load, gpus, cost)
    placement = [list(x) for x in base]
    num_experts = len(load)
    owners: list[list[int]] = [[] for _ in range(num_experts)]
    for g, experts in enumerate(placement):
        for e in experts:
            owners[e].append(g)

    def _expert_cost(e: int, copies: int) -> float:
        return float(cost(np.array([load[e] / copies]))[0])

    totals = np.zeros(gpus, dtype=np.float64)
    for e in range(num_experts):
        c = len(owners[e])
        if c > 0:
            ec = _expert_cost(e, c)
            for g in owners[e]:
                totals[g] += ec

    for _ in range(n_replicas):
        cur_max = float(totals.max())
        g_max = int(np.argmax(totals))
        best_move: tuple[float, int, int, np.ndarray] | None = None
        # Only experts currently placed on the bottleneck GPU can lower cur_max.
        for e in set(placement[g_max]):
            c = len(owners[e])
            if c == 0 or c >= gpus or load[e] <= 0:
                continue
            old_c = _expert_cost(e, c)
            new_c = _expert_cost(e, c + 1)
            delta_existing = new_c - old_c
            for g in range(gpus):
                if g in owners[e]:
                    continue
                cand = totals.copy()
                for h in owners[e]:
                    cand[h] += delta_existing
                cand[g] += new_c
                after_max = float(cand.max())
                gain = cur_max - after_max
                if gain > 1e-12 and (best_move is None or gain > best_move[0]):
                    best_move = (gain, e, g, cand)
        if best_move is None:
            break
        _, pick_e, pick_g, totals = best_move
        placement[pick_g].append(pick_e)
        owners[pick_e].append(pick_g)
    return placement


def build(
    loads: np.ndarray,
    gpus: int,
    cost: Cost,
    strategy: str,
    *,
    n_replicas: int = 0,
) -> list[list[list[int]]]:
    """[L, E] loads -> per-layer placement. Fits one strategy per layer.

    Strategies: "linear", "round_robin", "greedy", "greedy_replicated".
    Replication adds up to `n_replicas` extra slots per layer (`n_replicas / G`
    extra slots per rank on average).
    """
    out = []
    for layer in range(loads.shape[0]):
        load = loads[layer]
        if strategy == "linear":
            p = linear(len(load), gpus)
        elif strategy == "round_robin":
            p = round_robin(len(load), gpus)
        elif strategy == "greedy":
            p = greedy(load, gpus, cost)
        elif strategy == "greedy_replicated":
            p = replicate(load, gpus, cost, n_replicas)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        out.append(p)
    return out
