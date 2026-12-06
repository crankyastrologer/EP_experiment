"""E6: deterministic token-frequency hash-routing control (CPU only).

Maps each token_id deterministically to K distinct experts via a frozen
`tid2eid` lookup table (either loaded from a checkpoint tensor like
DeepSeek-V4-Flash's `tid2eid`, or generated deterministically with a fixed seed
as a synthetic hash-routing baseline), then runs the exact same skew-vs-null,
stability, and placement-recovery analysis used for learned routing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis
from .costs import CostModel
from .trace_io import load_trace


def build_hash_table(
    vocab_size: int,
    num_layers: int = 4,
    num_experts: int = 256,
    top_k: int = 8,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic [V, L, K] uint8 table mapping each token id to K distinct experts."""
    if num_experts > 256:
        raise ValueError("num_experts > 256 does not fit in uint8")
    if top_k > num_experts:
        raise ValueError(f"top_k {top_k} > num_experts {num_experts}")
    rng = np.random.default_rng(seed)
    out = np.empty((vocab_size, num_layers, top_k), dtype=np.uint8)
    for layer in range(num_layers):
        scores = rng.random((vocab_size, num_experts), dtype=np.float32)
        out[:, layer, :] = np.argpartition(scores, top_k - 1, axis=1)[:, :top_k].astype(
            np.uint8
        )
    return out


def load_table(path: str | Path, key: str | None = None) -> np.ndarray:
    """Load a frozen tid2eid table from .npy or .safetensors -> [V, L, K] uint8."""
    p = Path(path)
    if p.suffix == ".npy":
        arr = np.load(p)
    elif p.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(p), framework="numpy") as fh:
            keys = list(fh.keys())
            use_key = key or next((k for k in keys if "tid2eid" in k), keys[0])
            arr = fh.get_tensor(use_key)
    else:
        raise ValueError(f"unsupported table format: {p.suffix}")
    if arr.ndim == 2:
        arr = arr[:, None, :]
    if arr.ndim != 3:
        raise ValueError(f"expected 2D or 3D tid2eid table, got shape {arr.shape}")
    return arr.astype(np.uint8)


def route_tokens(
    tokens: np.ndarray,
    table: np.ndarray,
    token_meta: pd.DataFrame,
    *,
    num_experts: int = 256,
    table_source: str = "synthetic_tid2eid",
) -> dict:
    """Apply frozen tid2eid table to token ids -> standard trace dict."""
    tok = np.asarray(tokens, dtype=np.int64)
    vocab = table.shape[0]
    ids = table[tok % vocab]  # [N, L, K] uint8
    return {
        "tokens": tok.astype(np.int32),
        "expert_ids": ids,
        "token_meta": token_meta.reset_index(drop=True),
        "meta": {
            "capture": {
                "engine": "hash_control",
                "table_source": table_source,
                "layers": int(table.shape[1]),
                "top_k": int(table.shape[2]),
                "num_experts": int(num_experts),
            }
        },
    }


def evaluate_hash_traces(
    traces: dict[str, dict],
    *,
    gpus: int = 8,
    cost: CostModel | None = None,
    strategy: str = "greedy",
    tokens_per_step: int = 2048,
) -> dict:
    """Run E1 skew-vs-null, E2 half/cross-domain stability, and E3 transfer recovery."""
    if cost is None:
        cost = CostModel(0.0, 0.0, 1.0)
    num_experts = max(analysis.num_experts_of(t) for t in traces.values())

    skew_rows = []
    stab_rows = []
    for name, t in traces.items():
        loads = analysis.loads_from_trace(t, num_experts=num_experts)
        r = analysis.skew_vs_null(loads, top_k=t["expert_ids"].shape[2])
        skew_rows.append({"domain": name, **r})
        half_a, half_b = analysis.split_halves(t)
        if half_a.any() and half_b.any():
            la = analysis.loads_from_trace(t, mask=half_a, num_experts=num_experts)
            lb = analysis.loads_from_trace(t, mask=half_b, num_experts=num_experts)
            st = analysis.stability(la, lb)
            stab_rows.append(
                {
                    "a": name,
                    "b": name,
                    "kind": "half_split",
                    "spearman": st["spearman_median"],
                    "jaccard32": st["jaccard32_median"],
                }
            )
    names = list(traces)
    for i, a in enumerate(names):
        la = analysis.loads_from_trace(traces[a], num_experts=num_experts)
        for b in names[i + 1 :]:
            lb = analysis.loads_from_trace(traces[b], num_experts=num_experts)
            st = analysis.stability(la, lb)
            stab_rows.append(
                {
                    "a": a,
                    "b": b,
                    "kind": "cross_domain",
                    "spearman": st["spearman_median"],
                    "jaccard32": st["jaccard32_median"],
                }
            )
    transfer = analysis.transfer_matrix(
        traces,
        gpus=gpus,
        cost=cost,
        strategy=strategy,
        replicas=0,
        tokens_per_step=tokens_per_step,
    )
    return {
        "skew": skew_rows,
        "stability": stab_rows,
        "transfer": transfer.to_dict(orient="records"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="traces", help="dir containing text_<domain> traces")
    ap.add_argument("--domains", nargs="+", default=["chat", "code", "math", "hindi"])
    ap.add_argument("--table", default=None, help="optional .npy or .safetensors tid2eid table")
    ap.add_argument("--table-key", default=None)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--num-experts", type=int, default=256)
    ap.add_argument("--top-k", type=int, default=8)
    ap.add_argument("--gpus", type=int, default=8)
    ap.add_argument("--cost-model", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/e6_hash_vs_learned")
    args = ap.parse_args()

    root = Path(args.traces)
    src_traces: dict[str, dict] = {}
    for d in args.domains:
        p = root / f"text_{d}"
        if p.exists():
            src_traces[d] = load_trace(p)
    if not src_traces:
        raise SystemExit(f"no text traces found under {root}")

    if args.table:
        table = load_table(args.table, key=args.table_key)
        table_source = f"checkpoint_tid2eid:{args.table}"
        num_experts = max(args.num_experts, int(table.max()) + 1)
    else:
        max_tid = max(int(t["tokens"].max()) for t in src_traces.values())
        vocab_size = max(max_tid + 1, 152_064)
        table = build_hash_table(
            vocab_size=vocab_size,
            num_layers=args.layers,
            num_experts=args.num_experts,
            top_k=args.top_k,
            seed=args.seed,
        )
        table_source = f"synthetic_tid2eid_seed{args.seed}"
        num_experts = args.num_experts

    hash_traces = {
        d: route_tokens(
            t["tokens"],
            table,
            t["token_meta"],
            num_experts=num_experts,
            table_source=table_source,
        )
        for d, t in src_traces.items()
    }
    cost = CostModel.load(args.cost_model) if args.cost_model else CostModel(0.0, 0.0, 1.0)
    res = evaluate_hash_traces(hash_traces, gpus=args.gpus, cost=cost)
    res["table_source"] = table_source

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(res["skew"]).to_csv(out.with_suffix(".csv"), index=False)
    print(f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
