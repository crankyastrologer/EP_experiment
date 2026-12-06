"""E7b: simulate vLLM-style EPLB on a trace, on CPU.

The question is not "is EPLB good"; it is "given these per-step expert loads,
what would the frozen and live placements do, how much weight would move, and
does the balancedness gain survive the move cost?"

This is a **simulation**. The vLLM policy is approximated by capacity-constrained
LPT (longest-processing-time) assignment over the last `window` steps, with
optional replicas. The balancedness definition matches vLLM's log:
mean over ranks / max over ranks of token counts, summed over layers.

Input: a trace written by `moe_ep.capture_text` / `capture_vision`.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from .placement import linear


def step_loads(
    expert_ids: np.ndarray,
    tokens_per_step: int,
    num_experts: int | None = None,
) -> np.ndarray:
    """[N, L, K] -> [S, L, E] counts, S = floor(N / tokens_per_step)."""
    n, layers, _ = expert_ids.shape
    if tokens_per_step <= 0:
        raise ValueError("tokens_per_step must be positive")
    steps = n // tokens_per_step
    if steps == 0:
        raise ValueError(
            f"{n} tokens < one step of {tokens_per_step}; lower --tokens-per-step"
        )
    if num_experts is None:
        num_experts = int(expert_ids.max()) + 1
    out = np.zeros((steps, layers, num_experts), dtype=np.int64)
    for s in range(steps):
        chunk = expert_ids[s * tokens_per_step : (s + 1) * tokens_per_step]
        for layer in range(layers):
            out[s, layer] = np.bincount(
                chunk[:, layer, :].ravel(), minlength=num_experts
            )
    return out


def linear_copies(num_experts: int, gpus: int) -> list[list[int]]:
    """Initial logical->physical mapping: contiguous blocks, one copy each."""
    copies: list[list[int]] = [[] for _ in range(num_experts)]
    for g, experts in enumerate(linear(num_experts, gpus)):
        for e in experts:
            copies[e].append(g)
    return copies


def rank_counts(load_layer: np.ndarray, copies: list[list[int]], gpus: int) -> np.ndarray:
    """Split each expert's load evenly across its copies. [E] -> [G]."""
    out = np.zeros(gpus, dtype=np.float64)
    for e, ranks in enumerate(copies):
        if not ranks:
            continue
        share = float(load_layer[e]) / len(ranks)
        for g in ranks:
            out[g] += share
    return out


def step_rank_counts(
    load_step: np.ndarray,
    copies: list[list[int]] | list[list[list[int]]],
    gpus: int,
) -> np.ndarray:
    """[L, E] -> [G], summed over layers (vLLM's balancedness does this).

    `copies` may be either per-layer (`list[list[list[int]]]` of length L) or
    a single placement (`list[list[int]]` of length E) applied to every layer.
    """
    per_layer = bool(copies and copies[0] and isinstance(copies[0][0], list))
    out = np.zeros(gpus, dtype=np.float64)
    for layer in range(load_step.shape[0]):
        layer_copies = copies[layer] if per_layer else copies
        out += rank_counts(load_step[layer], layer_copies, gpus)
    return out


def balancedness(counts: np.ndarray) -> float:
    """mean/max. vLLM logs this; 1.0 is perfectly balanced."""
    total = float(counts.mean())
    peak = float(counts.max())
    return total / peak if peak > 0 else float("nan")


def assign_balanced(
    load_sum: np.ndarray, gpus: int, replicas: int = 0
) -> list[list[int]]:
    """Capacity-constrained LPT assignment, plus `replicas` extra copies.

    `load_sum[e]` is the window load for expert e. Each rank gets at most
    (E + R) / G slots, matching vLLM's divisibility constraint.
    """
    num_experts = len(load_sum)
    total = num_experts + replicas
    if total % gpus != 0:
        raise ValueError(
            f"(experts {num_experts} + replicas {replicas}) % gpus {gpus} != 0"
        )
    cap = total // gpus
    copies: list[list[int]] = [[] for _ in range(num_experts)]
    slots = [0] * gpus
    rank_load = np.zeros(gpus, dtype=np.float64)

    for e in np.argsort(load_sum)[::-1]:
        candidates = [g for g in range(gpus) if slots[g] < cap]
        g = min(candidates, key=lambda x: rank_load[x])
        copies[int(e)].append(g)
        slots[g] += 1
        rank_load[g] += float(load_sum[e])

    for _ in range(replicas):
        best = None  # (new_max, e, g, new_rank_load)
        open_gpus = [g for g in range(gpus) if slots[g] < cap]
        if not open_gpus:
            break
        g_max = int(np.argmax(rank_load))
        bottleneck_experts = [
            e for e in range(num_experts) if g_max in copies[e] and len(copies[e]) < gpus
        ]
        all_experts = [
            e for e in range(num_experts) if 0 < len(copies[e]) < gpus
        ]
        for pool in (bottleneck_experts, all_experts):
            for e in pool:
                c = len(copies[e])
                load_e = float(load_sum[e])
                delta_old = load_e / (c + 1) - load_e / c
                add_new = load_e / (c + 1)
                for g in open_gpus:
                    if g in copies[e]:
                        continue
                    new_load = rank_load.copy()
                    for h in copies[e]:
                        new_load[h] += delta_old
                    new_load[g] += add_new
                    m = float(new_load.max())
                    if best is None or m < best[0]:
                        best = (m, e, g, new_load)
            if best is not None:
                break
        if best is None:
            break
        _, e, g, new_load = best
        copies[e].append(g)
        slots[g] += 1
        rank_load = new_load

    return copies


def pair_changes(
    old: list[list[int]], new: list[list[int]]
) -> int:
    """Weight transfers between two placements.

    A move is one copy from one rank to another, so an expert that leaves one
    rank and joins another counts once, not twice. A net replica gain/loss also
    counts once per copy.
    """
    changes = 0
    for a, b in zip(old, new):
        sa, sb = set(a), set(b)
        changes += max(len(sa - sb), len(sb - sa))
    return changes


def simulate(
    loads: np.ndarray,
    gpus: int,
    *,
    window: int,
    interval: int,
    replicas: int = 0,
    expert_bytes: int = 3_150_000,
) -> list[dict]:
    """Replay [S, L, E] loads under independent per-layer placements."""
    if window <= 0:
        raise ValueError("window must be positive")
    steps, layers, num_experts = loads.shape
    copies_per_layer = [linear_copies(num_experts, gpus) for _ in range(layers)]
    history: deque[np.ndarray] = deque(maxlen=window)
    rows: list[dict] = []

    for s in range(steps):
        counts = step_rank_counts(loads[s], copies_per_layer, gpus)
        moved = 0
        moved_bytes = 0

        history.append(loads[s])

        live = interval > 0
        if live and len(history) == window and (s + 1) % interval == 0:
            target = np.sum(np.stack(list(history)), axis=0)  # [L, E]
            new_per_layer = []
            for layer in range(layers):
                new_c = assign_balanced(target[layer], gpus, replicas)
                moved += pair_changes(copies_per_layer[layer], new_c)
                new_per_layer.append(new_c)
            moved_bytes = moved * expert_bytes
            copies_per_layer = new_per_layer

        rows.append(
            {
                "step": s,
                "balancedness": balancedness(counts),
                "rebalanced": int(moved > 0),
                "moved_entries": moved,
                "moved_bytes": moved_bytes,
            }
        )
    return rows


def summarise(rows: list[dict]) -> dict:
    bal = np.array([r["balancedness"] for r in rows], dtype=np.float64)
    return {
        "steps": len(rows),
        "balancedness_mean": float(np.nanmean(bal)),
        "balancedness_median": float(np.nanmedian(bal)),
        "balancedness_p10": float(np.nanquantile(bal, 0.10)),
        "rebalances": int(sum(r["rebalanced"] for r in rows)),
        "moved_entries": int(sum(r["moved_entries"] for r in rows)),
        "moved_bytes": int(sum(r["moved_bytes"] for r in rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True, help="CSV path")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--tokens-per-step", type=int, default=128)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--interval", type=int, default=64)
    ap.add_argument("--replicas", type=int, default=0)
    ap.add_argument("--expert-bytes", type=int, default=3_150_000)
    ap.add_argument("--limit-steps", type=int, default=None)
    args = ap.parse_args()

    from .trace_io import load_trace

    trace = load_trace(args.trace)
    ids = trace["expert_ids"]
    meta_e = trace.get("meta", {}).get("capture", {}).get("num_experts")
    num_experts = int(meta_e) if meta_e else None
    loads = step_loads(ids, args.tokens_per_step, num_experts=num_experts)
    if args.limit_steps:
        loads = loads[: args.limit_steps]

    frozen = simulate(
        loads,
        args.gpus,
        window=args.window,
        interval=0,
        replicas=0,
        expert_bytes=args.expert_bytes,
    )
    live = simulate(
        loads,
        args.gpus,
        window=args.window,
        interval=args.interval,
        replicas=args.replicas,
        expert_bytes=args.expert_bytes,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        fh.write("step,frozen_balancedness,live_balancedness,moved_entries,moved_bytes\n")
        for f, l in zip(frozen, live):
            fh.write(
                f"{f['step']},{f['balancedness']:.6f},{l['balancedness']:.6f},"
                f"{l['moved_entries']},{l['moved_bytes']}\n"
            )

    summary = {
        "label": "simulated",
        "policy": "capacity-constrained LPT over the last window",
        "trace": args.trace,
        "gpus": args.gpus,
        "tokens_per_step": args.tokens_per_step,
        "window": args.window,
        "interval": args.interval,
        "replicas": args.replicas,
        "expert_bytes": args.expert_bytes,
        "frozen": summarise(frozen),
        "live": summarise(live),
    }
    summary["improvement"] = {
        "balancedness_mean": summary["live"]["balancedness_mean"]
        - summary["frozen"]["balancedness_mean"],
        "moved_bytes": summary["live"]["moved_bytes"],
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["improvement"], indent=2))
    print(f"wrote {out} and {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
