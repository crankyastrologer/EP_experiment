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
    """Add `n_replicas` copies of the hottest experts, each to the GPU where the
    copy reduces the max GPU cost most. Equal memory budget = same total slots.
    """
    if base is None:
        base = greedy(load, gpus, cost)
    placement = [list(x) for x in base]
    for _ in range(n_replicas):
        # hottest expert by standalone cost, not yet on every GPU
        order = np.argsort(load)[::-1]
        pick = None
        for e in order:
            if sum(e in p for p in placement) < gpus:
                pick = int(e)
                break
        if pick is None:
            break
        # current max cost, and the best GPU to add a copy on
        def total(g: int) -> float:
            counts = {}
            for p in placement:
                for x in p:
                    counts[x] = counts.get(x, 0) + 1
            return sum(
                float(cost(np.array([load[x] / counts[x]]))[0]) for x in set(placement[g])
            )

        cur = max(total(g) for g in range(gpus))
        best_g, best_gain = -1, 0.0
        for g in range(gpus):
            if pick in placement[g]:
                continue
            placement[g].append(pick)
            after = max(total(h) for h in range(gpus))
            placement[g].pop()
            if cur - after > best_gain:
                best_g, best_gain = g, cur - after
        if best_g < 0:
            break
        placement[best_g].append(pick)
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
    Replication uses ceil(E/G) + n_replicas slots per rank on average.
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
