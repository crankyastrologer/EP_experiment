"""On-disk trace format: write, read, validate. See docs/trace-format.md."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def save_trace(
    run_dir: str | Path,
    *,
    tokens: np.ndarray,  # int32 [N]
    expert_ids: np.ndarray,  # uint8 [N, L, K]
    token_meta: pd.DataFrame,  # N rows
    meta: dict,
    gate_weights: np.ndarray | None = None,  # float16 [N, L, K]
    layers: list[int] | None = None,
) -> Path:
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)

    tokens = np.ascontiguousarray(tokens, dtype=np.int32)
    expert_ids = np.ascontiguousarray(expert_ids, dtype=np.uint8)
    n, l, k = expert_ids.shape

    if tokens.shape != (n,):
        raise ValueError(f"tokens {tokens.shape} vs expert_ids {expert_ids.shape}")
    if len(token_meta) != n:
        raise ValueError(f"token_meta has {len(token_meta)} rows, need {n}")
    if layers is None:
        layers = list(range(l))
    if len(layers) != l:
        raise ValueError(f"layers {len(layers)} vs L {l}")
    if gate_weights is not None:
        gate_weights = np.ascontiguousarray(gate_weights, dtype=np.float16)
        if gate_weights.shape != expert_ids.shape:
            raise ValueError(
                f"gate_weights {gate_weights.shape} vs expert_ids {expert_ids.shape}"
            )

    np.save(d / "tokens.npy", tokens)
    np.save(d / "expert_ids.npy", expert_ids)
    if gate_weights is not None:
        np.save(d / "gate_weights.npy", gate_weights)
    token_meta.reset_index(drop=True).to_parquet(d / "token_meta.parquet", index=False)
    (d / "layers.json").write_text(json.dumps(layers))
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def load_trace(run_dir: str | Path) -> dict:
    d = Path(run_dir)
    out = {
        "tokens": np.load(d / "tokens.npy"),
        "expert_ids": np.load(d / "expert_ids.npy"),
        "token_meta": pd.read_parquet(d / "token_meta.parquet"),
        "layers": json.loads((d / "layers.json").read_text()),
        "meta": json.loads((d / "meta.json").read_text()),
    }
    gw = d / "gate_weights.npy"
    out["gate_weights"] = np.load(gw) if gw.exists() else None
    return out


def validate_trace(run_dir: str | Path, exp_layers: int = 40, exp_k: int = 8) -> list[str]:
    """Return a list of problems; empty means valid."""
    t = load_trace(run_dir)
    problems: list[str] = []
    ids = t["expert_ids"]
    n, l, k = ids.shape

    if t["tokens"].shape != (n,):
        problems.append(f"tokens shape {t['tokens'].shape} != ({n},)")
    if len(t["token_meta"]) != n:
        problems.append(f"token_meta rows {len(t['token_meta'])} != {n}")
    if l != exp_layers:
        problems.append(f"L={l}, expected {exp_layers} (MTP layer leaked in?)")
    if k != exp_k:
        problems.append(f"K={k}, expected {exp_k}")
    if ids.dtype != np.uint8:
        problems.append(f"expert_ids dtype {ids.dtype}")
    if t["tokens"].dtype != np.int32:
        problems.append(f"tokens dtype {t['tokens'].dtype}")
    if len(t["layers"]) != l:
        problems.append(f"layers.json has {len(t['layers'])} != L={l}")
    for col in ("domain", "sample_id", "pos", "token_id", "is_generated", "is_template"):
        if col not in t["token_meta"]:
            problems.append(f"token_meta missing column {col}")
    gw = t["gate_weights"]
    if gw is not None:
        if gw.shape != ids.shape:
            problems.append(f"gate_weights shape {gw.shape} != {ids.shape}")
        else:
            err = np.abs(gw.astype(np.float32).sum(-1) - 1.0).max()
            if err > 2e-2:
                problems.append(f"gate weights sum err {err:.4f}")
    return problems


def _main() -> int:
    import sys

    if len(sys.argv) != 2:
        print("usage: python -m moe_ep.trace_io <trace_dir>")
        return 2
    problems = validate_trace(sys.argv[1])
    if not problems:
        print(f"OK {sys.argv[1]}")
        return 0
    print("PROBLEMS:")
    for p in problems:
        print(f"  {p}")
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
