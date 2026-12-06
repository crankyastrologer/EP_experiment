"""Measure the per-expert MLP cost curve on the target GPU.

One expert is gate_up [2*512, 2048] + down [2048, 512] = 3.15M params. We time a
single expert on n = 1..4096 tokens and fit

    cost(n) = max(t_mem, a + b*n)

The floor is what decode pays when an expert is active but has few tokens; the
slope is the prefill regime. Everything the simulator does with `cost(n)` comes
from this file, so it is fitted on the H100, never locally.

Backends, in order: vLLM's cutlass FP8 (the deployed path), torch._scaled_mm,
bf16. `--dtype auto` tries them in that order and records which one was used.

Run on the box:
    python -m moe_ep.bench_expert_mlp --out results/cost_model_h100
Local smoke (bf16 only, shorter):
    python -m moe_ep.bench_expert_mlp --dtype bf16 --quick --out results/cost_model_4060
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from .costs import CostModel, fit_slope, predict_table

HIDDEN = 2048
INTER = 512
EXPERT_BYTES_FP8 = 3_150_000
EXPERT_BYTES_BF16 = 6_300_000
NS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def measure_bandwidth(device, mb: int = 256, reps: int = 10) -> float:
    """Achieved read bandwidth in GB/s, from a buffer much larger than L2."""
    n = mb * 1024 * 1024 // 2
    x = torch.randn(n, device=device, dtype=torch.bfloat16)
    for _ in range(3):
        x.sum()
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        x.sum()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    secs = np.median(vals) / 1000.0
    return float(x.numel() * 2 / secs / 1e9)


def _weights(device, dtype):
    w1 = torch.randn(2 * INTER, HIDDEN, device=device, dtype=dtype)
    w2 = torch.randn(HIDDEN, INTER, device=device, dtype=dtype)
    return w1, w2


def _bf16_fn(w1, w2):
    def f(x):
        gu = x @ w1.t()
        g, u = gu.chunk(2, dim=-1)
        return (torch.nn.functional.silu(g) * u) @ w2.t()

    return f


def _fp8_weights(device):
    w1 = torch.randn(2 * INTER, HIDDEN, device=device).to(torch.float8_e4m3fn)
    w2 = torch.randn(HIDDEN, INTER, device=device).to(torch.float8_e4m3fn)
    return w1, w2


def _fp8_fn(backend, w1, w2):
    import torch.nn.functional as F

    scale = torch.tensor(1.0, device=w1.device, dtype=torch.float32)
    if backend == "vllm":
        from vllm import _custom_ops as ops

        def mm(a, b):
            return ops.cutlass_scaled_mm(a, b, scale, scale, out_dtype=torch.bfloat16)

    else:

        def mm(a, b):
            return torch._scaled_mm(
                a, b, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16
            )

    def f(x):
        x8 = x.to(torch.float8_e4m3fn)
        gu = mm(x8, w1.t())
        g, u = gu.chunk(2, dim=-1)
        return mm((F.silu(g) * u).to(torch.float8_e4m3fn), w2.t())

    return f


def _time(fn, x, reps: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    vals = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn(x)
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e))
    a = np.asarray(vals)
    return {
        "median_ms": float(np.median(a)),
        "min_ms": float(a.min()),
        "p90_ms": float(np.quantile(a, 0.9)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp8", "bf16"])
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--quick", action="store_true", help="fewer n, fewer reps")
    ap.add_argument("--out", default="results/cost_model")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no GPU")
        return 1
    device = torch.device("cuda:0")
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    ns = NS[:6] if args.quick else NS
    reps = 10 if args.quick else args.reps

    fn, backend = None, None
    if args.dtype in ("auto", "fp8"):
        w1, w2 = _fp8_weights(device)
        for cand in ("vllm", "torch"):
            try:
                f = _fp8_fn(cand, w1, w2)
                for probe_n in (1, 8):
                    x = torch.randn(probe_n, HIDDEN, device=device, dtype=torch.bfloat16)
                    f(x)
                torch.cuda.synchronize()
                fn, backend = f, f"fp8_{cand}"
                break
            except Exception as e:
                print(f"  fp8 via {cand} unavailable: {type(e).__name__}: {e}")
        if fn is None and args.dtype == "fp8":
            print("fp8 requested but unavailable; falling back to bf16")

    if fn is None:
        w1, w2 = _weights(device, torch.bfloat16)
        fn, backend = _bf16_fn(w1, w2), "bf16"

    print(f"backend: {backend}")
    bw = measure_bandwidth(device)
    nbytes = EXPERT_BYTES_FP8 if backend.startswith("fp8") else EXPERT_BYTES_BF16
    t_mem_ms = nbytes / (bw * 1e9) * 1000.0
    print(f"hbm read: {bw:.0f} GB/s -> expert floor t_mem={t_mem_ms*1000:.2f} us")

    rows = []
    for n in ns:
        x = torch.randn(n, HIDDEN, device=device, dtype=torch.bfloat16)
        t = _time(fn, x, reps, args.warmup)
        rows.append({"n": n, **t})
        print(f"  n={n:5d}  median={t['median_ms']*1000:8.2f} us  min={t['min_ms']*1000:8.2f} us")

    ns_arr = np.array([r["n"] for r in rows], dtype=float)
    med = np.array([r["median_ms"] for r in rows], dtype=float)
    model = fit_slope(ns_arr, med, t_mem_ms, min_n=64.0 if not args.quick else 16.0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out.with_suffix(".json"))
    with out.with_suffix(".csv").open("w", encoding="utf-8") as fh:
        fh.write("n,median_ms,min_ms,p90_ms\n")
        for r in rows:
            fh.write(f"{r['n']},{r['median_ms']:.6f},{r['min_ms']:.6f},{r['p90_ms']:.6f}\n")
    (out.with_suffix(".meta.json")).write_text(
        json.dumps(
            {
                "backend": backend,
                "gpu": torch.cuda.get_device_name(0),
                "hidden": HIDDEN,
                "intermediate": INTER,
                "reps": reps,
                "quick": args.quick,
                "bandwidth_gbps": bw,
                "expert_bytes": nbytes,
                "model": {k: getattr(model, k) for k in ("t_mem", "a", "b")},
            },
            indent=2,
            default=str,
        )
    )
    print("\n" + predict_table(model))
    print(f"\nfitted: t_mem={model.t_mem:.5f} ms  a={model.a:.5f}  b={model.b:.3e}  n_break={model.n_break:.0f}")
    print(f"wrote {out.with_suffix('.json')} and .csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
