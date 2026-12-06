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


def loads_from_trace(
    trace: dict,
    *,
    mask: np.ndarray | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
) -> np.ndarray:
    """Trace -> [L, E] counts. `mask` selects rows of expert_ids."""
    ids = trace["expert_ids"]
    if mask is not None:
        if mask.shape != (ids.shape[0],):
            raise ValueError(f"mask {mask.shape} vs {ids.shape[0]} tokens")
        ids = ids[mask]
    if ids.shape[0] == 0:
        raise ValueError("empty selection")
    if num_experts is None:
        num_experts = int(ids.max()) + 1
    if top_k is None:
        top_k = ids.shape[2]
    return metrics.expert_load(ids, num_experts=num_experts)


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
        "null_tokens": n_null,
        "null_mean": floor["mean"],
        "null_p99": floor["p99"],
        "above_null_p99": int(np.nansum(skew > floor["p99"])),
    }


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
    """Uniform-routing floor for `gpu_imbalance`, same layers/G/cost."""
    n_tokens = max(1, min(n_tokens, 2048))  # conservative and fast
    vals = np.empty(trials)
    lin = [placement.linear(num_experts, gpus)] * num_layers
    for t in range(trials):
        loads = np.zeros((num_layers, num_experts), dtype=np.int64)
        for layer in range(num_layers):
            routes = nulls.uniform_routes(
                n_tokens, num_experts, top_k, seed=seed + t * num_layers + layer
            )
            loads[layer] = np.bincount(routes.ravel(), minlength=num_experts)
        vals[t] = metrics.gpu_imbalance_layered(loads, lin, cost)
    return {
        "tokens": n_tokens,
        "mean": float(vals.mean()),
        "p99": float(np.quantile(vals, 0.99)),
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
) -> pd.DataFrame:
    rows = []
    nulls_by_trace: dict[str, dict] = {}
    for name_b, trace_b in traces.items():
        loads_b = loads_from_trace(trace_b)
        nulls_by_trace[name_b] = null_gpu_floor(
            loads_b.shape[0],
            _n_tokens(loads_b, trace_b["expert_ids"].shape[2]),
            gpus,
            cost,
            loads_b.shape[1],
            top_k=trace_b["expert_ids"].shape[2],
        )
    for name_a, trace_a in traces.items():
        loads_a = loads_from_trace(trace_a)
        for name_b, trace_b in traces.items():
            loads_b = loads_from_trace(trace_b)
            r = fit_eval(
                loads_a,
                loads_b,
                gpus=gpus,
                cost=cost,
                strategy=strategy,
                replicas=replicas,
                top_k=trace_b["expert_ids"].shape[2],
                null=nulls_by_trace[name_b],
            )
            rows.append({"fit": name_a, "eval": name_b, **r})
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
) -> dict:
    meta = vision["token_meta"]
    ids = vision["expert_ids"]
    img_mask = meta["modality"].to_numpy() == "image"
    txt_mask = meta["modality"].to_numpy() == "text"
    img_loads = loads_from_trace(vision, mask=img_mask)
    txt_in_img = loads_from_trace(vision, mask=txt_mask)

    within = []
    across = []
    if "image_id" in meta:
        for image_id in sorted(meta.loc[img_mask, "image_id"].unique()):
            m = (meta["image_id"].to_numpy() == image_id) & img_mask
            if m.sum() == 0:
                continue
            load = loads_from_trace(vision, mask=m)
            within.append(float(np.nanmedian(metrics.expert_skew(load))))
    # Across-image Jaccard on the mean image load vector.
    if "image_id" in meta:
        by_img = []
        for image_id in sorted(meta.loc[img_mask, "image_id"].unique()):
            m = (meta["image_id"].to_numpy() == image_id) & img_mask
            if m.sum():
                by_img.append(loads_from_trace(vision, mask=m).mean(axis=0))
        for i in range(len(by_img)):
            for j in range(i + 1, len(by_img)):
                across.append(metrics.topk_jaccard(by_img[i], by_img[j], k=32))

    transfer = fit_eval(
        text_loads,
        img_loads,
        gpus=gpus,
        cost=cost,
        strategy=strategy,
    )
    in_request = stability(txt_in_img, img_loads)
    return {
        "image_tokens": int(img_mask.sum()),
        "text_tokens": int(txt_mask.sum()),
        "image_skew_median": float(np.nanmedian(metrics.expert_skew(img_loads))),
        "text_skew_median": float(np.nanmedian(metrics.expert_skew(txt_in_img))),
        "within_image_skew_median": float(np.nanmedian(within)) if within else None,
        "across_image_jaccard32": float(np.nanmean(across)) if across else None,
        "text_to_image_transfer": transfer,
        "same_request_text_vs_image": in_request,
    }


def paraphrase_summary(trace: dict) -> dict:
    meta = trace["token_meta"]
    if "paraphrase_id" not in meta:
        raise ValueError("trace has no paraphrase_id")
    groups: dict[tuple[int, int], np.ndarray] = {}
    ids = trace["expert_ids"]
    for (sid, pid), idx in meta.groupby(["sample_id", "paraphrase_id"]).indices.items():
        groups[(int(sid), int(pid))] = loads_from_trace(
            trace, mask=np.isin(np.arange(len(meta)), idx)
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
    if not pairs:
        return {"pairs": 0}
    return {
        "pairs": len(pairs),
        "spearman_median": float(np.nanmedian([p[2]["spearman_median"] for p in pairs])),
        "jaccard32_median": float(
            np.nanmedian([p[2]["jaccard32_median"] for p in pairs])
        ),
        "spearman_min": float(np.nanmin([p[2]["spearman_min"] for p in pairs])),
        "jaccard32_min": float(np.nanmin([p[2]["jaccard32_min"] for p in pairs])),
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

    # E1 + E2
    skew_rows = []
    stab_rows = []
    for name, trace in traces.items():
        for subset, mask in text_subsets(trace).items():
            if mask.sum() == 0:
                continue
            loads = loads_from_trace(trace, mask=mask)
            r = skew_vs_null(loads, top_k=trace["expert_ids"].shape[2])
            skew_rows.append({"domain": name, "subset": subset, **r})
    names = list(traces)
    for i, a in enumerate(names):
        la = loads_from_trace(traces[a])
        for b in names[i + 1 :]:
            lb = loads_from_trace(traces[b])
            r = stability(la, lb)
            stab_rows.append({"a": a, "b": b, "spearman": r["spearman_median"], "jaccard32": r["jaccard32_median"]})
            result["domains"].setdefault(a, {})[f"vs_{b}"] = r
    pd.DataFrame(skew_rows).to_csv(out / "e1_skew.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(out / "e2_stability.csv", index=False)
    result["e1"] = skew_rows
    result["e2"] = stab_rows

    # E3
    transfer = transfer_matrix(
        traces, gpus=args.gpus, cost=cost, strategy=args.strategy, replicas=args.replicas
    )
    transfer.to_csv(out / "e3_transfer.csv", index=False)
    result["e3"] = transfer.to_dict(orient="records")

    # E8
    vision = root / "vision"
    if vision.exists():
        v = load_trace(vision)
        text_name = "chat" if "chat" in traces else names[0]
        text_loads = loads_from_trace(traces[text_name])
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
