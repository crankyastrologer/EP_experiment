"""CPU analysis for E1/E2/E3/E4/E8/E9.

Input: trace directories written by `capture_text` / `capture_vision`, plus an
optional cost model. Output: one JSON summary and small CSVs under `--out`.

Everything here is CPU-only. Placement numbers are simulated unless the trace
came from a real serving run; the CLI labels them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics, nulls, placement
from .costs import CostModel
from .trace_io import load_trace


def num_experts_of(trace: dict) -> int:
    """Authoritative expert count for a trace, independent of any row mask."""
    meta = trace.get("meta") or {}
    cap = meta.get("capture") if isinstance(meta, dict) else None
    if isinstance(cap, dict) and cap.get("num_experts"):
        return int(cap["num_experts"])
    return int(trace["expert_ids"].max()) + 1


def loads_from_trace(
    trace: dict,
    *,
    mask: np.ndarray | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
) -> np.ndarray:
    """Trace -> [L, E] counts. `mask` selects rows of expert_ids."""
    ids = trace["expert_ids"]
    if num_experts is None:
        num_experts = num_experts_of(trace)
    if mask is not None:
        if mask.shape != (ids.shape[0],):
            raise ValueError(f"mask {mask.shape} vs {ids.shape[0]} tokens")
        ids = ids[mask]
    if ids.shape[0] == 0:
        raise ValueError("empty selection")
    if top_k is None:
        top_k = ids.shape[2]
    return metrics.expert_load(ids, num_experts=num_experts)


def split_halves(trace: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (half_a, half_b) split by sample_id when possible."""
    meta = trace["token_meta"]
    n = len(meta)
    if "sample_id" in meta:
        sids = sorted(meta["sample_id"].unique().tolist())
        if len(sids) >= 2:
            mid = len(sids) // 2
            first = set(sids[:mid])
            m = meta["sample_id"].isin(first).to_numpy(dtype=bool)
            if m.any() and (~m).any():
                return m, ~m
    mid = n // 2
    m = np.zeros(n, dtype=bool)
    m[:mid] = True
    return m, ~m


def _n_tokens(loads: np.ndarray, top_k: int) -> int:
    return int(round(float(loads.sum()) / (loads.shape[0] * top_k)))


_NULL_CACHE: dict[tuple[int, int, int, int], dict] = {}


def skew_vs_null(
    loads: np.ndarray,
    *,
    top_k: int = 8,
    trials: int = 50,
    max_null_tokens: int = 100_000,
    seed: int = 0,
    floor: dict | None = None,
) -> dict:
    """Per-layer max/mean skew against the same-T uniform floor."""
    skew = metrics.expert_skew(loads)
    n_tok = _n_tokens(loads, top_k)
    n_null = min(n_tok, max_null_tokens)
    if floor is None:
        key = (n_null, loads.shape[1], top_k, trials)
        if key not in _NULL_CACHE:
            _NULL_CACHE[key] = nulls.expert_skew_floor(
                n_null,
                num_experts=loads.shape[1],
                top_k=top_k,
                trials=trials,
                seed=seed,
            )
        floor = _NULL_CACHE[key]
    return {
        "tokens": n_tok,
        "layers": int(loads.shape[0]),
        "skew_median": float(np.nanmedian(skew)),
        "skew_p25": float(np.nanquantile(skew, 0.25)),
        "skew_p75": float(np.nanquantile(skew, 0.75)),
        "skew_p99": float(np.nanquantile(skew, 0.99)),
        "gini_median": float(np.nanmedian(metrics.gini(loads))),
        "top8_share_median": float(np.nanmedian(metrics.topk_share(loads, k=8))),
        "null_tokens": n_null,
        "null_mean": floor["mean"],
        "null_p99": floor["p99"],
        "above_null_p99": int(np.nansum(skew > floor["p99"])),
    }


def step_signature(
    trace: dict,
    *,
    tokens_per_step: int = 128,
    max_steps: int = 100,
    null_trials: int = 50,
    seed: int = 0,
    num_experts: int | None = None,
) -> dict:
    """P1c: per-step, per-layer skew, Gini, top-8/16 share, and active union."""
    ids = trace["expert_ids"]
    if num_experts is None:
        num_experts = num_experts_of(trace)
    top_k = ids.shape[2]
    n_steps = min(max_steps, ids.shape[0] // tokens_per_step)
    if n_steps == 0:
        return {"tokens_per_step": tokens_per_step, "steps": 0}
    skews, ginis, t8, t16, actives = [], [], [], [], []
    for s in range(n_steps):
        chunk = ids[s * tokens_per_step : (s + 1) * tokens_per_step]
        load = metrics.expert_load(chunk, num_experts=num_experts)
        skews.append(metrics.expert_skew(load))
        ginis.append(metrics.gini(load))
        t8.append(metrics.topk_share(load, k=8))
        t16.append(metrics.topk_share(load, k=16))
        actives.append(metrics.active_experts(load))
    floor = nulls.expert_skew_floor(
        tokens_per_step,
        num_experts=num_experts,
        top_k=top_k,
        trials=null_trials,
        seed=seed,
    )
    skew_arr = np.stack(skews)
    return {
        "tokens_per_step": int(tokens_per_step),
        "steps": int(n_steps),
        "hottest_over_mean": float(np.nanmean(skew_arr)),
        "hottest_over_mean_median": float(np.nanmedian(skew_arr)),
        "gini_mean": float(np.nanmean(np.stack(ginis))),
        "top8_share_mean": float(np.nanmean(np.stack(t8))),
        "top16_share_mean": float(np.nanmean(np.stack(t16))),
        "active_experts_mean": float(np.nanmean(np.stack(actives))),
        "null_mean": floor["mean"],
        "null_p99": floor["p99"],
    }


def bootstrap_skew_ci(
    trace: dict,
    *,
    mask: np.ndarray | None = None,
    num_experts: int | None = None,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """95% bootstrap CI over samples (not tokens) for median per-layer skew."""
    meta = trace["token_meta"]
    ids = trace["expert_ids"]
    if num_experts is None:
        num_experts = num_experts_of(trace)
    if mask is not None:
        meta = meta.loc[mask]
        ids = ids[mask]
    if "sample_id" not in meta or meta["sample_id"].nunique() < 2:
        load = metrics.expert_load(ids, num_experts=num_experts)
        pt = float(np.nanmedian(metrics.expert_skew(load)))
        return {"point": pt, "ci_lo": pt, "ci_hi": pt, "n_samples": 1}
    per_sample = []
    for _, idx in meta.reset_index(drop=True).groupby("sample_id").indices.items():
        per_sample.append(metrics.expert_load(ids[idx], num_experts=num_experts))
    stack = np.stack(per_sample)  # [S, L, E]
    pt, lo, hi = metrics.bootstrap_ci(
        stack,
        lambda x: float(np.nanmedian(metrics.expert_skew(x.sum(axis=0)))),
        n_boot=n_boot,
        seed=seed,
    )
    return {"point": pt, "ci_lo": lo, "ci_hi": hi, "n_samples": len(per_sample)}


def batch_stability(
    trace: dict,
    *,
    batch_sizes: tuple[int, ...] = (2000, 8000),
    max_pairs: int = 50,
    seed: int = 0,
    num_experts: int | None = None,
) -> list[dict]:
    """P2b: pairwise stability across contiguous fixed-token batches."""
    ids = trace["expert_ids"]
    if num_experts is None:
        num_experts = num_experts_of(trace)
    rows = []
    rng = np.random.default_rng(seed)
    for b in batch_sizes:
        n_batches = ids.shape[0] // b
        if n_batches < 2:
            continue
        loads = [
            metrics.expert_load(ids[i * b : (i + 1) * b], num_experts=num_experts)
            for i in range(n_batches)
        ]
        pairs = [(i, j) for i in range(n_batches) for j in range(i + 1, n_batches)]
        if len(pairs) > max_pairs:
            sel = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = [pairs[int(k)] for k in sel]
        sps, jacs = [], []
        for i, j in pairs:
            r = stability(loads[i], loads[j])
            sps.append(r["spearman_median"])
            jacs.append(r["jaccard32_median"])
        rows.append(
            {
                "batch_tokens": int(b),
                "n_batches": int(n_batches),
                "pairs": len(pairs),
                "spearman_median": float(np.nanmedian(sps)),
                "jaccard32_median": float(np.nanmedian(jacs)),
            }
        )
    return rows


def stability(loads_a: np.ndarray, loads_b: np.ndarray) -> dict:
    """Per-layer Spearman, top-32 Jaccard and JS divergence between two loads."""
    if loads_a.shape != loads_b.shape:
        raise ValueError(f"shape {loads_a.shape} vs {loads_b.shape}")
    sp = [metrics.spearman(a, b) for a, b in zip(loads_a, loads_b)]
    jac = [metrics.topk_jaccard(a, b, k=32) for a, b in zip(loads_a, loads_b)]
    js = [metrics.js_divergence(a, b) for a, b in zip(loads_a, loads_b)]
    return {
        "spearman_median": float(np.nanmedian(sp)),
        "spearman_min": float(np.nanmin(sp)),
        "jaccard32_median": float(np.nanmedian(jac)),
        "jaccard32_min": float(np.nanmin(jac)),
        "js_median": float(np.nanmedian(js)),
        "per_layer": [
            {"layer": i, "spearman": sp[i], "jaccard32": jac[i], "js": js[i]}
            for i in range(len(sp))
        ],
    }


def null_gpu_floor(
    num_layers: int,
    n_tokens: int,
    gpus: int,
    cost: CostModel,
    num_experts: int,
    *,
    top_k: int = 8,
    trials: int = 20,
    seed: int = 0,
) -> dict:
    """Uniform-routing floor for `gpu_imbalance`, same layers/G/cost/T."""
    n_tokens = max(1, int(n_tokens))
    vals = np.empty(trials)
    lin = [placement.linear(num_experts, gpus)] * num_layers
    rng = np.random.default_rng(seed)
    probs = np.full(num_experts, 1.0 / num_experts, dtype=np.float64)
    for t in range(trials):
        loads = np.zeros((num_layers, num_experts), dtype=np.int64)
        for layer in range(num_layers):
            if n_tokens <= 4096:
                routes = nulls.uniform_routes(
                    n_tokens, num_experts, top_k, seed=seed + t * num_layers + layer
                )
                loads[layer] = np.bincount(routes.ravel(), minlength=num_experts)
            else:
                loads[layer] = rng.multinomial(n_tokens * top_k, probs)
        vals[t] = metrics.gpu_imbalance_layered(loads, lin, cost)
    return {
        "tokens": n_tokens,
        "mean": float(vals.mean()),
        "p99": float(np.quantile(vals, 0.99)),
    }


def step_imbalances(
    expert_ids: np.ndarray,
    placements: list[list[list[int]]],
    cost: CostModel,
    *,
    tokens_per_step: int,
    num_experts: int,
) -> np.ndarray:
    """Per-step `gpu_imbalance_layered` over contiguous chunks of `tokens_per_step`."""
    n = expert_ids.shape[0]
    step_t = max(1, min(tokens_per_step, n))
    n_steps = n // step_t
    vals = np.empty(n_steps, dtype=np.float64)
    for s in range(n_steps):
        chunk = expert_ids[s * step_t : (s + 1) * step_t]
        load = metrics.expert_load(chunk, num_experts=num_experts)
        vals[s] = metrics.gpu_imbalance_layered(load, placements, cost)
    return vals


def fit_eval_steps(
    loads_fit: np.ndarray,
    eval_ids: np.ndarray,
    *,
    gpus: int,
    cost: CostModel,
    tokens_per_step: int = 2048,
    strategy: str = "greedy",
    replicas: int = 0,
    null_trials: int = 20,
    null: dict | None = None,
) -> dict:
    """Fit a placement on `loads_fit`, evaluate mean per-step imbalance on `eval_ids`."""
    num_layers, num_experts = loads_fit.shape
    top_k = eval_ids.shape[2]
    step_t = max(1, min(tokens_per_step, eval_ids.shape[0]))
    placements = placement.build(
        loads_fit, gpus, cost, strategy, n_replicas=replicas
    )
    linear_p = [placement.linear(num_experts, gpus)] * num_layers
    fitted_steps = step_imbalances(
        eval_ids, placements, cost, tokens_per_step=step_t, num_experts=num_experts
    )
    linear_steps = step_imbalances(
        eval_ids, linear_p, cost, tokens_per_step=step_t, num_experts=num_experts
    )
    fitted = float(np.nanmean(fitted_steps))
    linear = float(np.nanmean(linear_steps))
    if null is None:
        null = null_gpu_floor(
            num_layers,
            step_t,
            gpus,
            cost,
            num_experts,
            top_k=top_k,
            trials=null_trials,
        )
    return {
        "linear": linear,
        "fitted": fitted,
        "null_mean": null["mean"],
        "null_p99": null["p99"],
        "recovery_mean": metrics.recovery(linear, fitted, null["mean"]),
        "recovery_p99": metrics.recovery(linear, fitted, null["p99"]),
    }


def fit_eval(
    loads_fit: np.ndarray,
    loads_eval: np.ndarray,
    *,
    gpus: int,
    cost: CostModel,
    strategy: str = "greedy",
    replicas: int = 0,
    top_k: int = 8,
    null_trials: int = 10,
    null: dict | None = None,
) -> dict:
    """Fit a placement on A, evaluate max-GPU cost on B."""
    placements = placement.build(
        loads_fit, gpus, cost, strategy, n_replicas=replicas
    )
    fitted = metrics.gpu_imbalance_layered(loads_eval, placements, cost)
    linear_p = [placement.linear(loads_eval.shape[1], gpus)] * loads_eval.shape[0]
    linear = metrics.gpu_imbalance_layered(loads_eval, linear_p, cost)
    if null is None:
        null = null_gpu_floor(
            loads_eval.shape[0],
            _n_tokens(loads_eval, top_k),
            gpus,
            cost,
            loads_eval.shape[1],
            top_k=top_k,
            trials=null_trials,
        )
    return {
        "linear": float(linear),
        "fitted": float(fitted),
        "null_mean": null["mean"],
        "null_p99": null["p99"],
        "recovery_mean": metrics.recovery(linear, fitted, null["mean"]),
        "recovery_p99": metrics.recovery(linear, fitted, null["p99"]),
    }


def transfer_matrix(
    traces: dict[str, dict],
    *,
    gpus: int,
    cost: CostModel,
    strategy: str,
    replicas: int,
    tokens_per_step: int = 2048,
) -> pd.DataFrame:
    """Fit on half A of each domain, evaluate per-step on held-out half B."""
    num_experts = max(num_experts_of(t) for t in traces.values())
    halves = {name: split_halves(t) for name, t in traces.items()}
    fit_loads = {
        name: loads_from_trace(t, mask=halves[name][0], num_experts=num_experts)
        for name, t in traces.items()
    }
    eval_ids_by_name = {
        name: t["expert_ids"][halves[name][1]] for name, t in traces.items()
    }
    nulls_by_trace: dict[str, dict] = {}
    for name_b, eids in eval_ids_by_name.items():
        step_t = max(1, min(tokens_per_step, eids.shape[0]))
        nulls_by_trace[name_b] = null_gpu_floor(
            eids.shape[1],
            step_t,
            gpus,
            cost,
            num_experts,
            top_k=eids.shape[2],
        )
    rows = []
    for name_a in traces:
        for name_b in traces:
            r = fit_eval_steps(
                fit_loads[name_a],
                eval_ids_by_name[name_b],
                gpus=gpus,
                cost=cost,
                tokens_per_step=tokens_per_step,
                strategy=strategy,
                replicas=replicas,
                null=nulls_by_trace[name_b],
            )
            rows.append({"fit": name_a, "eval": name_b, **r})
    return pd.DataFrame(rows)


def mixed_trace(traces: dict[str, dict]) -> dict:
    """Build an equal-token mixed-domain stream from all available text traces."""
    min_len = min(t["expert_ids"].shape[0] for t in traces.values())
    num_experts = max(num_experts_of(t) for t in traces.values())
    id_parts = []
    meta_parts = []
    sid_offset = 0
    for name, t in traces.items():
        id_parts.append(t["expert_ids"][:min_len])
        m = t["token_meta"].iloc[:min_len].copy()
        if "sample_id" in m:
            m["sample_id"] = m["sample_id"].astype(int) + sid_offset
            sid_offset = int(m["sample_id"].max()) + 1
        m["domain"] = name
        meta_parts.append(m)
    return {
        "expert_ids": np.concatenate(id_parts, axis=0),
        "token_meta": pd.concat(meta_parts, ignore_index=True),
        "meta": {"capture": {"num_experts": num_experts}},
    }


def placement_sweep(
    traces: dict[str, dict],
    *,
    cost: CostModel,
    gpus_list: tuple[int, ...] = (2, 4, 8),
    strategies: tuple[str, ...] = ("linear", "round_robin", "greedy", "greedy_replicated"),
    tokens_per_step: int = 2048,
) -> pd.DataFrame:
    """E3 full sweep: EP2/4/8 x strategies on each domain + mixed stream (simulated)."""
    all_traces = dict(traces)
    if len(traces) >= 2:
        all_traces["mixed"] = mixed_trace(traces)
    num_experts = max(num_experts_of(t) for t in all_traces.values())
    rows = []
    for name, t in all_traces.items():
        half_a, half_b = split_halves(t)
        loads_fit = loads_from_trace(t, mask=half_a, num_experts=num_experts)
        eval_ids = t["expert_ids"][half_b]
        step_t = max(1, min(tokens_per_step, eval_ids.shape[0]))
        for gpus in gpus_list:
            if num_experts < gpus:
                continue
            null = null_gpu_floor(
                eval_ids.shape[1],
                step_t,
                gpus,
                cost,
                num_experts,
                top_k=eval_ids.shape[2],
            )
            for strat in strategies:
                reps = gpus if strat == "greedy_replicated" else 0
                r = fit_eval_steps(
                    loads_fit,
                    eval_ids,
                    gpus=gpus,
                    cost=cost,
                    tokens_per_step=step_t,
                    strategy=strat,
                    replicas=reps,
                    null=null,
                )
                rows.append(
                    {
                        "label": "simulated",
                        "domain": name,
                        "gpus": gpus,
                        "strategy": strat,
                        "replicas": reps,
                        "tokens_per_step": step_t,
                        **r,
                    }
                )
    return pd.DataFrame(rows)


def rebalance_breakeven(
    trace: dict,
    *,
    gpus: int = 8,
    cost: CostModel,
    tokens_per_step: int = 2048,
    strategy: str = "greedy",
    replicas: int = 0,
    expert_bytes: int = 3_150_000,
    link_gbps: tuple[tuple[str, float], ...] = (
        ("nvlink_400gbps", 400.0),
        ("nvlink_200gbps", 200.0),
        ("pcie5_64gbps", 64.0),
        ("pcie4_32gbps", 32.0),
    ),
) -> list[dict]:
    """E5 estimate: bytes/ms to move from linear to fitted placement and break-even steps."""
    from .eplb_sim import linear_copies, pair_changes

    num_experts = num_experts_of(trace)
    half_a, half_b = split_halves(trace)
    loads_fit = loads_from_trace(trace, mask=half_a, num_experts=num_experts)
    eval_ids = trace["expert_ids"][half_b]
    step_t = max(1, min(tokens_per_step, eval_ids.shape[0]))
    n_layers = loads_fit.shape[0]

    fitted_p = placement.build(loads_fit, gpus, cost, strategy, n_replicas=replicas)
    linear_p = [placement.linear(num_experts, gpus)] * n_layers

    # Count layer-expert moves between linear and fitted across all layers.
    moves = 0
    for layer in range(n_layers):
        old_c = linear_copies(num_experts, gpus)
        new_c: list[list[int]] = [[] for _ in range(num_experts)]
        for g, exps in enumerate(fitted_p[layer]):
            for e in exps:
                new_c[e].append(g)
        moves += pair_changes(old_c, new_c)

    # Measure mean per-step max-GPU cost saving in ms on held-out half B.
    n_steps = max(1, eval_ids.shape[0] // step_t)
    lin_ms, fit_ms = [], []
    for s in range(n_steps):
        chunk = eval_ids[s * step_t : (s + 1) * step_t]
        load = metrics.expert_load(chunk, num_experts=num_experts)
        lin_tot = np.zeros(gpus, dtype=np.float64)
        fit_tot = np.zeros(gpus, dtype=np.float64)
        for layer in range(n_layers):
            lin_tot += metrics.gpu_costs(load[layer], linear_p[layer], cost)
            fit_tot += metrics.gpu_costs(load[layer], fitted_p[layer], cost)
        lin_ms.append(float(lin_tot.max()))
        fit_ms.append(float(fit_tot.max()))

    saving_ms = float(np.mean(lin_ms) - np.mean(fit_ms))
    total_bytes = int(moves * expert_bytes)
    rows = []
    for link_name, gbps in link_gbps:
        transfer_ms = total_bytes / (gbps * 1e9) * 1000.0
        breakeven = (transfer_ms / saving_ms) if saving_ms > 1e-9 else float("inf")
        rows.append(
            {
                "label": "estimate",
                "gpus": gpus,
                "strategy": strategy,
                "replicas": replicas,
                "tokens_per_step": step_t,
                "moved_layer_experts": moves,
                "moved_bytes": total_bytes,
                "link": link_name,
                "link_gbps": gbps,
                "transfer_ms": transfer_ms,
                "saving_ms_per_step": saving_ms,
                "breakeven_steps": breakeven,
            }
        )
    return rows


def regime_sweep(
    trace: dict,
    *,
    gpus: int,
    cost: CostModel,
    batch_sizes: tuple[int, ...] = (1, 8, 32, 128, 256, 2048),
    strategy: str = "greedy",
    replicas: int = 0,
    max_steps: int = 200,
) -> pd.DataFrame:
    """E4: per-step gpu_imbalance across decode and prefill batch sizes."""
    num_experts = num_experts_of(trace)
    half_a, half_b = split_halves(trace)
    loads_fit = loads_from_trace(trace, mask=half_a, num_experts=num_experts)
    eval_ids = trace["expert_ids"][half_b]
    rows = []
    for b in batch_sizes:
        if eval_ids.shape[0] < b:
            continue
        cap_ids = eval_ids[: min(eval_ids.shape[0], b * max_steps)]
        r = fit_eval_steps(
            loads_fit,
            cap_ids,
            gpus=gpus,
            cost=cost,
            tokens_per_step=b,
            strategy=strategy,
            replicas=replicas,
        )
        rows.append({"tokens_per_step": b, **r})
    return pd.DataFrame(rows)


def text_subsets(trace: dict) -> dict[str, np.ndarray]:
    """All / prompt / generated / no-template masks."""
    meta = trace["token_meta"]
    n = len(meta)
    out = {"all": np.ones(n, dtype=bool)}
    if "is_generated" in meta:
        out["prompt"] = ~meta["is_generated"].to_numpy(dtype=bool)
        out["generated"] = meta["is_generated"].to_numpy(dtype=bool)
    if "is_template" in meta:
        out["no_template"] = ~meta["is_template"].to_numpy(dtype=bool)
    return out


def modality_summary(
    vision: dict,
    text_loads: np.ndarray,
    *,
    gpus: int,
    cost: CostModel,
    strategy: str,
    tokens_per_step: int = 256,
    max_pairs: int = 500,
    seed: int = 0,
) -> dict:
    meta = vision["token_meta"]
    num_experts = max(int(text_loads.shape[1]), num_experts_of(vision))
    img_mask = meta["modality"].to_numpy() == "image"
    txt_mask = meta["modality"].to_numpy() == "text"
    img_loads = loads_from_trace(vision, mask=img_mask, num_experts=num_experts)
    txt_in_img = loads_from_trace(vision, mask=txt_mask, num_experts=num_experts)

    within = []
    across = []
    within_by_type: dict[str, list[float]] = {}
    if "image_id" in meta:
        by_img: list[np.ndarray] = []
        for image_id in sorted(meta.loc[img_mask, "image_id"].unique()):
            m = (meta["image_id"].to_numpy() == image_id) & img_mask
            if m.sum() == 0:
                continue
            load = loads_from_trace(vision, mask=m, num_experts=num_experts)
            sk = float(np.nanmedian(metrics.expert_skew(load)))
            within.append(sk)
            if "chart_type" in meta:
                ct = str(meta.loc[m, "chart_type"].iloc[0])
                within_by_type.setdefault(ct, []).append(sk)
            by_img.append(load)
        # Across-image top-32 Jaccard computed per layer (median across layers),
        # never averaged across unrelated layers.
        n_img = len(by_img)
        all_pairs = [(i, j) for i in range(n_img) for j in range(i + 1, n_img)]
        if len(all_pairs) > max_pairs:
            rng = np.random.default_rng(seed)
            sel = rng.choice(len(all_pairs), size=max_pairs, replace=False)
            all_pairs = [all_pairs[int(k)] for k in sel]
        for i, j in all_pairs:
            per_l = [
                metrics.topk_jaccard(a, b, k=32) for a, b in zip(by_img[i], by_img[j])
            ]
            across.append(float(np.nanmedian(per_l)))

    if text_loads.shape[1] < num_experts:
        padded = np.zeros((text_loads.shape[0], num_experts), dtype=text_loads.dtype)
        padded[:, : text_loads.shape[1]] = text_loads
        text_loads = padded

    transfer = fit_eval_steps(
        text_loads,
        vision["expert_ids"][img_mask],
        gpus=gpus,
        cost=cost,
        tokens_per_step=tokens_per_step,
        strategy=strategy,
    )
    in_request = stability(txt_in_img, img_loads)
    by_type_summary = {}
    if "chart_type" in meta:
        for ct, vals in sorted(within_by_type.items()):
            m_ct = img_mask & (meta["chart_type"].to_numpy() == ct)
            ct_loads = loads_from_trace(vision, mask=m_ct, num_experts=num_experts)
            by_type_summary[ct] = {
                "images": len(vals),
                "image_tokens": int(m_ct.sum()),
                "image_skew_median": float(np.nanmedian(metrics.expert_skew(ct_loads))),
                "within_image_skew_median": float(np.nanmedian(vals)),
            }
    return {
        "image_tokens": int(img_mask.sum()),
        "text_tokens": int(txt_mask.sum()),
        "image_skew_median": float(np.nanmedian(metrics.expert_skew(img_loads))),
        "text_skew_median": float(np.nanmedian(metrics.expert_skew(txt_in_img))),
        "within_image_skew_median": float(np.nanmedian(within)) if within else None,
        "across_image_jaccard32": float(np.nanmean(across)) if across else None,
        "by_chart_type": by_type_summary,
        "text_to_image_transfer": transfer,
        "same_request_text_vs_image": in_request,
    }


def paraphrase_summary(trace: dict, *, seed: int = 0) -> dict:
    meta = trace["token_meta"]
    if "paraphrase_id" not in meta:
        raise ValueError("trace has no paraphrase_id")
    num_experts = num_experts_of(trace)
    groups: dict[tuple[int, int], np.ndarray] = {}
    for (sid, pid), idx in meta.groupby(["sample_id", "paraphrase_id"]).indices.items():
        mask = np.zeros(len(meta), dtype=bool)
        mask[idx] = True
        groups[(int(sid), int(pid))] = loads_from_trace(
            trace, mask=mask, num_experts=num_experts
        )

    pairs = []
    by_sample: dict[int, dict[int, np.ndarray]] = {}
    for (sid, pid), load in groups.items():
        by_sample.setdefault(sid, {})[pid] = load
    for sid, variants in by_sample.items():
        if 0 in variants:
            base = variants[0]
            for pid, load in variants.items():
                if pid != 0:
                    pairs.append((sid, pid, stability(base, load)))
        else:
            pids = sorted(variants)
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    pairs.append(
                        (sid, (pids[i], pids[j]), stability(variants[pids[i]], variants[pids[j]]))
                    )

    # Corpus-level comparison by style (low finite-sample noise) + same-phrasing 50/50 control.
    pids_present = sorted(int(x) for x in meta["paraphrase_id"].unique())
    style_loads = {
        pid: loads_from_trace(
            trace,
            mask=(meta["paraphrase_id"].to_numpy() == pid),
            num_experts=num_experts,
        )
        for pid in pids_present
    }
    corpus_by_style = {}
    if 0 in style_loads:
        base_skew = float(np.nanmedian(metrics.expert_skew(style_loads[0])))
        for pid in pids_present:
            if pid == 0:
                continue
            r = stability(style_loads[0], style_loads[pid])
            var_skew = float(np.nanmedian(metrics.expert_skew(style_loads[pid])))
            corpus_by_style[f"0_vs_{pid}"] = {
                "spearman_median": r["spearman_median"],
                "jaccard32_median": r["jaccard32_median"],
                "js_median": r["js_median"],
                "base_skew_median": base_skew,
                "variant_skew_median": var_skew,
            }
    elif len(pids_present) >= 2:
        for i, pa in enumerate(pids_present):
            for pb in pids_present[i + 1 :]:
                r = stability(style_loads[pa], style_loads[pb])
                corpus_by_style[f"{pa}_vs_{pb}"] = {
                    "spearman_median": r["spearman_median"],
                    "jaccard32_median": r["jaccard32_median"],
                    "js_median": r["js_median"],
                }

    same_phrasing_control = None
    ref_pid = 0 if 0 in style_loads else (pids_present[0] if pids_present else None)
    if ref_pid is not None:
        ref_mask = meta["paraphrase_id"].to_numpy() == ref_pid
        ref_sids = sorted(int(x) for x in meta.loc[ref_mask, "sample_id"].unique())
        if len(ref_sids) >= 2:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(ref_sids).tolist()
            half = set(perm[: len(perm) // 2])
            m1 = ref_mask & meta["sample_id"].isin(half).to_numpy(dtype=bool)
            m2 = ref_mask & (~meta["sample_id"].isin(half).to_numpy(dtype=bool))
            if m1.any() and m2.any():
                r_ctrl = stability(
                    loads_from_trace(trace, mask=m1, num_experts=num_experts),
                    loads_from_trace(trace, mask=m2, num_experts=num_experts),
                )
                same_phrasing_control = {
                    "paraphrase_id": ref_pid,
                    "n_samples": len(ref_sids),
                    "spearman_median": r_ctrl["spearman_median"],
                    "jaccard32_median": r_ctrl["jaccard32_median"],
                    "js_median": r_ctrl["js_median"],
                }

    if not pairs:
        return {
            "pairs": 0,
            "corpus_by_style": corpus_by_style,
            "same_phrasing_control": same_phrasing_control,
        }
    return {
        "pairs": len(pairs),
        "spearman_median": float(np.nanmedian([p[2]["spearman_median"] for p in pairs])),
        "jaccard32_median": float(
            np.nanmedian([p[2]["jaccard32_median"] for p in pairs])
        ),
        "spearman_min": float(np.nanmin([p[2]["spearman_min"] for p in pairs])),
        "jaccard32_min": float(np.nanmin([p[2]["jaccard32_min"] for p in pairs])),
        "corpus_by_style": corpus_by_style,
        "same_phrasing_control": same_phrasing_control,
        "per_pair": [
            {"sample_id": p[0], "variant": p[1], **{k: v for k, v in p[2].items() if k != "per_layer"}}
            for p in pairs
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--domains", nargs="+", default=["chat", "code", "math", "hindi"])
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--strategy", default="greedy", choices=["linear", "round_robin", "greedy", "greedy_replicated"])
    ap.add_argument("--replicas", type=int, default=0)
    ap.add_argument("--cost-model", default=None)
    args = ap.parse_args()

    root = Path(args.traces)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cost = CostModel.load(args.cost_model) if args.cost_model else CostModel(0.0, 0.0, 1.0)

    traces = {}
    for d in args.domains:
        p = root / f"text_{d}"
        if p.exists():
            traces[d] = load_trace(p)
    if not traces:
        raise SystemExit(f"no text traces under {root}")

    result: dict = {"gpus": args.gpus, "strategy": args.strategy, "replicas": args.replicas, "domains": {}}

    num_experts = max(num_experts_of(t) for t in traces.values())

    # E1 + E1c + E2 + E2b
    skew_rows = []
    sig_rows = []
    stab_rows = []
    batch_rows = []
    for name, trace in traces.items():
        for subset, mask in text_subsets(trace).items():
            if mask.sum() == 0:
                continue
            loads = loads_from_trace(trace, mask=mask, num_experts=num_experts)
            r = skew_vs_null(loads, top_k=trace["expert_ids"].shape[2])
            if subset == "all":
                ci = bootstrap_skew_ci(trace, mask=mask, num_experts=num_experts)
                r["skew_ci_lo"] = ci["ci_lo"]
                r["skew_ci_hi"] = ci["ci_hi"]
            skew_rows.append({"domain": name, "subset": subset, **r})
        for step_b in (64, 128):
            sig = step_signature(trace, tokens_per_step=step_b, num_experts=num_experts)
            if sig["steps"] > 0:
                sig_rows.append({"domain": name, **sig})
        for row in batch_stability(trace, num_experts=num_experts):
            batch_rows.append({"domain": name, **row})
        half_a, half_b = split_halves(trace)
        if half_a.any() and half_b.any():
            la = loads_from_trace(trace, mask=half_a, num_experts=num_experts)
            lb = loads_from_trace(trace, mask=half_b, num_experts=num_experts)
            r = stability(la, lb)
            stab_rows.append(
                {
                    "a": name,
                    "b": name,
                    "kind": "half_split",
                    "spearman": r["spearman_median"],
                    "jaccard32": r["jaccard32_median"],
                    "js": r["js_median"],
                }
            )
            result["domains"].setdefault(name, {})["half_split"] = r
    names = list(traces)
    for i, a in enumerate(names):
        la = loads_from_trace(traces[a], num_experts=num_experts)
        for b in names[i + 1 :]:
            lb = loads_from_trace(traces[b], num_experts=num_experts)
            r = stability(la, lb)
            stab_rows.append(
                {
                    "a": a,
                    "b": b,
                    "kind": "cross_domain",
                    "spearman": r["spearman_median"],
                    "jaccard32": r["jaccard32_median"],
                    "js": r["js_median"],
                }
            )
            result["domains"].setdefault(a, {})[f"vs_{b}"] = r
    pd.DataFrame(skew_rows).to_csv(out / "e1_skew.csv", index=False)
    if sig_rows:
        pd.DataFrame(sig_rows).to_csv(out / "e1c_step_signature.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(out / "e2_stability.csv", index=False)
    if batch_rows:
        pd.DataFrame(batch_rows).to_csv(out / "e2b_batch_stability.csv", index=False)
    result["e1"] = skew_rows
    result["e1c"] = sig_rows
    result["e2"] = stab_rows
    result["e2b"] = batch_rows

    # E3: transfer matrix + EP2/4/8 x strategy x mixed sweep
    transfer = transfer_matrix(
        traces, gpus=args.gpus, cost=cost, strategy=args.strategy, replicas=args.replicas
    )
    transfer.to_csv(out / "e3_transfer.csv", index=False)
    result["e3"] = transfer.to_dict(orient="records")

    e3_all = placement_sweep(traces, cost=cost)
    if not e3_all.empty:
        e3_all.to_csv(out / "e3_placement.csv", index=False)
        result["e3_placement"] = e3_all.to_dict(orient="records")

    # E4: prefill vs decode batch-size sweep on primary text domain
    primary_name = "chat" if "chat" in traces else names[0]
    e4 = regime_sweep(
        traces[primary_name],
        gpus=args.gpus,
        cost=cost,
        strategy=args.strategy,
        replicas=args.replicas,
    )
    e4.to_csv(out / "e4_regimes.csv", index=False)
    result["e4"] = e4.to_dict(orient="records")

    # E5: rebalancing cost & break-even estimates
    e5 = rebalance_breakeven(
        traces[primary_name],
        gpus=args.gpus,
        cost=cost,
        strategy=args.strategy,
        replicas=args.replicas,
    )
    pd.DataFrame(e5).to_csv(out / "e5_breakeven.csv", index=False)
    result["e5"] = e5

    # E8
    vision = root / "vision"
    if vision.exists():
        v = load_trace(vision)
        half_a, _ = split_halves(traces[primary_name])
        text_loads = loads_from_trace(
            traces[primary_name], mask=half_a, num_experts=num_experts
        )
        result["e8"] = modality_summary(
            v, text_loads, gpus=args.gpus, cost=cost, strategy=args.strategy
        )

    # E9
    para = root / "paraphrase"
    if para.exists():
        result["e9"] = paraphrase_summary(load_trace(para))

    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {out/'analysis.json'} and CSVs")
    if "e8" in result:
        print("E8 image skew:", result["e8"]["image_skew_median"])
    if "e9" in result:
        print("E9 paraphrase Jaccard:", result["e9"].get("jaccard32_median"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
