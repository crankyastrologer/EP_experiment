#!/usr/bin/env python
"""Null-floor table for expert_skew. Writes results/null_floors.csv.

Analytic reference: for T tokens, mean T/32, sd/mean = sqrt(31/T), and the
expected max of 256 normals is ~2.88, so max/mean ~ 1 + 2.88*sqrt(31/T).
The simulation is the number that gets quoted.
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path

from moe_ep.nulls import expert_skew_floor


def analytic(t: int, experts: int = 256, k: int = 8) -> float:
    p = k / experts
    return 1.0 + 2.88 * math.sqrt((1 - p) / (t * p))


def main() -> None:
    out = Path("results/null_floors.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for t, trials in [(128, 200), (512, 200), (2048, 200), (8192, 200), (32768, 100), (100_000, 40)]:
        t0 = time.perf_counter()
        f = expert_skew_floor(t, trials=trials, seed=0)
        dt = time.perf_counter() - t0
        row = {
            "tokens": t,
            "trials": trials,
            "analytic": round(analytic(t), 4),
            "sim_mean": round(f["mean"], 4),
            "sim_p50": round(f["p50"], 4),
            "sim_p99": round(f["p99"], 4),
            "sim_max": round(f["max"], 4),
            "seconds": round(dt, 2),
        }
        rows.append(row)
        print(
            f"T={t:>7,}  analytic={row['analytic']:.3f}  "
            f"sim mean={row['sim_mean']:.3f} p99={row['sim_p99']:.3f}  "
            f"({dt:.1f}s)"
        )
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
