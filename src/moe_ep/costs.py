"""Per-expert cost model for one MoE layer, fitted to a measured sweep.

    cost(n) = max(t_mem, a + b * n)

`n` is the number of tokens routed to one expert in one step. At small n the
expert's weights have to be read regardless of how many rows are multiplied, so
the cost flattens to `t_mem`; that is the decode regime. At large n it is
compute-bound and linear. One expert's weights are ~3.15 MB at FP8, which is why
`t_mem` is not negligible.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CostModel:
    t_mem: float  # ms, floor per active expert
    a: float  # ms, intercept of the compute regime
    b: float  # ms per token routed to that expert

    def __call__(self, n: np.ndarray | float) -> np.ndarray:
        n = np.asarray(n, dtype=np.float64)
        active = np.maximum(self.t_mem, self.a + self.b * n)
        return np.where(n > 0, active, 0.0)

    @property
    def n_break(self) -> float:
        """Tokens per expert at which compute overtakes the memory floor."""
        if self.b <= 0:
            return float("inf")
        return max(0.0, (self.t_mem - self.a) / self.b)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CostModel":
        return cls(**json.loads(Path(path).read_text()))


def fit(n: np.ndarray, cost_ms: np.ndarray) -> CostModel:
    """Fit from a measured sweep. n and cost_ms are 1-D, same length.

    Memory floor = median of the smallest few points (robust to one noisy
    launch). Linear regime = points at least 5% above the floor, least squares
    through them. Falls back to a pure floor if there is no usable slope.
    """
    n = np.asarray(n, dtype=np.float64)
    cost_ms = np.asarray(cost_ms, dtype=np.float64)
    if n.shape != cost_ms.shape or n.ndim != 1:
        raise ValueError("n and cost_ms must be 1-D and the same length")
    order = np.argsort(n)
    n, cost_ms = n[order], cost_ms[order]

    k = max(1, min(3, len(n)))
    t_mem = float(np.median(cost_ms[:k]))

    lin = cost_ms > t_mem * 1.05
    if lin.sum() < 2:
        return CostModel(t_mem=t_mem, a=t_mem, b=0.0)

    slope, intercept = np.polyfit(n[lin], cost_ms[lin], 1)
    slope = max(float(slope), 0.0)
    intercept = float(intercept)
    return CostModel(t_mem=t_mem, a=intercept, b=slope)


def predict_table(model: CostModel, ns=(1, 2, 4, 8, 16, 64, 256, 1024, 4096)) -> str:
    rows = ["     n   cost_ms   regime"]
    for v in ns:
        c = float(model(v))
        regime = "mem" if model.a + model.b * v <= model.t_mem else "compute"
        rows.append(f"{v:6d}  {c:8.4f}   {regime}")
    return "\n".join(rows)


def fit_slope(n: np.ndarray, cost_ms: np.ndarray, t_mem: float, min_n: float = 64.0) -> CostModel:
    """Fit the compute slope through the origin, with a measured memory floor.

    A single-expert microbenchmark per launch includes ~50-100 us of launch
    overhead, which is paid once per *layer*, not once per *expert*. Using it as
    `t_mem` would overcharge decode by up to 32x. So the floor is measured
    separately (expert bytes / achieved bandwidth), and only the slope comes
    from the matmul sweep. `a = 0` because there is no per-expert launch cost in
    the fused kernel.
    """
    n = np.asarray(n, dtype=np.float64)
    cost_ms = np.asarray(cost_ms, dtype=np.float64)
    mask = n >= min_n
    if mask.sum() < 2:
        mask = n > n.min()
    if mask.sum() < 1:
        return CostModel(t_mem=t_mem, a=0.0, b=0.0)
    slope, _intercept = np.polyfit(n[mask], cost_ms[mask], 1)
    return CostModel(t_mem=float(t_mem), a=0.0, b=float(max(slope, 0.0)))
