"""Measure the per-expert MLP cost curve on the target GPU.

One expert is gate_up [2*512, 2048] + down [2048, 512] = 3.15M params
(6.291456 MFLOPs per token). We time an expert across n = 1..16384 tokens
using CUDA Graph replay (eliminating ~100 us Python launch overhead) and fit:

    cost(n) = max(t_mem, a + b*n)

Two modes:
  - `--mode single`: one expert via vLLM CUTLASS FP8 / torch._scaled_mm / bf16
    captured in a CUDA graph (50 back-to-back calls per timed replay).
  - `--mode fused`: vLLM's real fused grouped-MoE kernel across 32 local experts
    (EP8 layout, exact `n` tokens routed to each of the 32 experts; total time
    divided by 32 gives the true per-expert cost inside the deployed kernel).

Always prints implied TFLOPS (= 6.291456e-3 / b_ms) as a physics sanity check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .costs import CostModel, fit_slope, predict_table

HIDDEN = 2048
INTER = 512
EXPERT_PARAMS = 3 * HIDDEN * INTER  # 3,145,728
EXPERT_FLOPS_PER_TOK = 2 * EXPERT_PARAMS  # 6,291,456 FLOPs/token
EXPERT_BYTES_FP8 = EXPERT_PARAMS  # ~3.15 MB
EXPERT_BYTES_BF16 = 2 * EXPERT_PARAMS  # ~6.30 MB
NS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)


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


def _fused_moe_fn(device, dtype_mode: str, num_local_experts: int = 32):
    """Build a callable wrapping vLLM's fused_experts for E local experts.

    Every call receives `n * E` tokens routed 1-to-1 (top_k=1) so every local
    expert executes on exact `n` tokens in one fused grouped-MoE launch.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    use_fp8 = dtype_mode in ("auto", "fp8")
    if use_fp8:
        w1 = torch.randn(num_local_experts, 2 * INTER, HIDDEN, device=device).to(torch.float8_e4m3fn)
        w2 = torch.randn(num_local_experts, HIDDEN, INTER, device=device).to(torch.float8_e4m3fn)
        w1_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
        w2_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
        backend = "fused_moe_fp8"
    else:
        w1 = torch.randn(num_local_experts, 2 * INTER, HIDDEN, device=device, dtype=torch.bfloat16)
        w2 = torch.randn(num_local_experts, HIDDEN, INTER, device=device, dtype=torch.bfloat16)
        w1_scale = None
        w2_scale = None
        backend = "fused_moe_bf16"

    def make_call(n: int):
        total_t = n * num_local_experts
        x = torch.randn(total_t, HIDDEN, device=device, dtype=torch.bfloat16)
        topk_ids = torch.arange(num_local_experts, device=device, dtype=torch.int32).repeat_interleave(n)[:, None]
        topk_weights = torch.ones((total_t, 1), device=device, dtype=torch.float32)

        def f():
            return fused_experts(
                hidden_states=x,
                w1=w1,
                w2=w2,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                inplace=False,
                use_fp8_w8a8=use_fp8,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
            )

        return f

    return make_call, backend


def _time_graphed(
    call_zero_arg,
    reps: int,
    warmup: int,
    inner_iters: int = 40,
    use_graph: bool = True,
) -> dict:
    """Time `call_zero_arg()` using CUDA Graph replay (or batched events fallback).

    Running `inner_iters` back-to-back calls inside a single CUDA Graph removes
    Python dispatch overhead (~50-100 us) so true sub-10 us kernel time is visible.
    """
    for _ in range(warmup):
        call_zero_arg()
    torch.cuda.synchronize()

    replay = None
    used_graph = False
    if use_graph:
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(inner_iters):
                    call_zero_arg()
            torch.cuda.synchronize()
            replay = g.replay
            used_graph = True
        except Exception:
            replay = None

    vals = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        if replay is not None:
            replay()
        else:
            for _ in range(inner_iters):
                call_zero_arg()
        e.record()
        torch.cuda.synchronize()
        vals.append(s.elapsed_time(e) / inner_iters)

    a = np.asarray(vals)
    return {
        "median_ms": float(np.median(a)),
        "min_ms": float(a.min()),
        "p90_ms": float(np.quantile(a, 0.9)),
        "cuda_graph": used_graph,
    }


def _time(fn, x, reps: int, warmup: int, inner_iters: int = 40, use_graph: bool = True) -> dict:
    return _time_graphed(lambda: fn(x), reps=reps, warmup=warmup, inner_iters=inner_iters, use_graph=use_graph)


def _save_plot(ns_arr: np.ndarray, med_us: np.ndarray, model: CostModel, out_png: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    ax.plot(ns_arr, med_us, "o-", linewidth=2.0, markersize=5, label="Measured median (us / expert)")
    x_fit = np.geomspace(float(ns_arr.min()), float(ns_arr.max()), 200)
    y_fit = model(x_fit) * 1000.0
    ax.plot(x_fit, y_fit, "--", linewidth=1.6, label=f"Fit: t_mem={model.t_mem*1000:.2f} us, n_break={model.n_break:.0f}")
    if np.isfinite(model.n_break) and ns_arr.min() <= model.n_break <= ns_arr.max():
        ax.axvline(model.n_break, color="tab:red", linestyle=":", linewidth=1.4, label=f"knee n_break={model.n_break:.0f}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Tokens per expert (n)")
    ax.set_ylabel("Time per expert (us)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="single", choices=["single", "fused"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp8", "bf16"])
    ap.add_argument("--experts", type=int, default=32, help="local experts for --mode fused")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--inner-iters", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no-graph", action="store_true", help="disable CUDA graph capture")
    ap.add_argument("--quick", action="store_true", help="fewer n, fewer reps")
    ap.add_argument("--out", default="results/cost_model")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no GPU")
        return 1
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"gpu: {gpu_name}")
    ns = (1, 8, 32, 128, 512, 2048, 8192) if args.quick else NS
    reps = 10 if args.quick else args.reps
    inner = 10 if args.quick else args.inner_iters
    use_graph = not args.no_graph

    bw = measure_bandwidth(device)

    rows = []
    if args.mode == "fused":
        make_call, backend = _fused_moe_fn(device, args.dtype, num_local_experts=args.experts)
        nbytes = EXPERT_BYTES_FP8 if "fp8" in backend else EXPERT_BYTES_BF16
        t_mem_ms = nbytes / (bw * 1e9) * 1000.0
        print(f"mode: fused ({args.experts} experts)  backend: {backend}")
        print(f"hbm read: {bw:.0f} GB/s -> ideal floor t_mem={t_mem_ms*1000:.2f} us/expert")
        for n in ns:
            # Cap fused total tokens to avoid OOM at 32 * 16384 = 524k rows
            if n * args.experts > 131072:
                continue
            call = make_call(n)
            t = _time_graphed(call, reps=reps, warmup=args.warmup, inner_iters=max(5, inner // 4), use_graph=use_graph)
            per_exp = {
                "n": n,
                "median_ms": t["median_ms"] / args.experts,
                "min_ms": t["min_ms"] / args.experts,
                "p90_ms": t["p90_ms"] / args.experts,
                "layer_median_ms": t["median_ms"],
                "cuda_graph": t["cuda_graph"],
            }
            rows.append(per_exp)
            print(
                f"  n={n:5d}  per_exp={per_exp['median_ms']*1000:8.2f} us  "
                f"layer({args.experts}E)={t['median_ms']*1000:9.2f} us  graph={t['cuda_graph']}"
            )
    else:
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

        nbytes = EXPERT_BYTES_FP8 if backend.startswith("fp8") else EXPERT_BYTES_BF16
        t_mem_ms = nbytes / (bw * 1e9) * 1000.0
        print(f"mode: single  backend: {backend}")
        print(f"hbm read: {bw:.0f} GB/s -> ideal floor t_mem={t_mem_ms*1000:.2f} us")
        for n in ns:
            x = torch.randn(n, HIDDEN, device=device, dtype=torch.bfloat16)
            # Keep inner_iters modest for huge n so each point finishes in < 1s
            cur_inner = inner if n <= 2048 else max(5, inner // 4)
            t = _time(fn, x, reps, args.warmup, inner_iters=cur_inner, use_graph=use_graph)
            rows.append({"n": n, **t})
            print(
                f"  n={n:5d}  median={t['median_ms']*1000:8.2f} us  "
                f"min={t['min_ms']*1000:8.2f} us  graph={t['cuda_graph']}"
            )

    ns_arr = np.array([r["n"] for r in rows], dtype=float)
    med = np.array([r["median_ms"] for r in rows], dtype=float)

    # Fit compute slope only in the genuinely linear region (>= 1024 if available,
    # and at least 15% above the small-n measured floor) to avoid fitting launch noise.
    small_floor = float(np.median(med[: min(3, len(med))]))
    lin_mask = med > small_floor * 1.15
    if lin_mask.sum() >= 2:
        min_n_fit = float(ns_arr[lin_mask].min())
    else:
        min_n_fit = float(ns_arr[-min(3, len(ns_arr))])

    # Use measured small-n floor if fused (true per-expert floor in kernel), or ideal HBM floor
    floor_for_fit = small_floor if args.mode == "fused" else t_mem_ms
    model = fit_slope(ns_arr, med, floor_for_fit, min_n=min_n_fit)
    implied_tflops = (EXPERT_FLOPS_PER_TOK / (model.b * 1e-3) / 1e12) if model.b > 0 else 0.0

    # Empirical knee: smallest n where measured median exceeds 1.15x small-n floor
    knee_idx = np.where(med > small_floor * 1.15)[0]
    empirical_knee = int(ns_arr[knee_idx[0]]) if len(knee_idx) else None

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out.with_suffix(".json"))
    with out.with_suffix(".csv").open("w", encoding="utf-8") as fh:
        fh.write("n,median_ms,min_ms,p90_ms,cuda_graph\n")
        for r in rows:
            fh.write(
                f"{r['n']},{r['median_ms']:.6f},{r['min_ms']:.6f},{r['p90_ms']:.6f},{int(r.get('cuda_graph', False))}\n"
            )
    (out.with_suffix(".meta.json")).write_text(
        json.dumps(
            {
                "mode": args.mode,
                "backend": backend,
                "gpu": gpu_name,
                "hidden": HIDDEN,
                "intermediate": INTER,
                "reps": reps,
                "inner_iters": inner,
                "quick": args.quick,
                "bandwidth_gbps": bw,
                "expert_bytes": nbytes,
                "ideal_t_mem_ms": t_mem_ms,
                "measured_small_n_ms": small_floor,
                "min_n_fit": min_n_fit,
                "empirical_knee_n": empirical_knee,
                "implied_tflops": implied_tflops,
                "model": {k: getattr(model, k) for k in ("t_mem", "a", "b")},
            },
            indent=2,
            default=str,
        )
    )
    _save_plot(
        ns_arr,
        med * 1000.0,
        model,
        out.with_suffix(".png"),
        f"{gpu_name} ({backend}, {args.mode}) — knee={empirical_knee}, implied={implied_tflops:.0f} TFLOPS",
    )

    print("\n" + predict_table(model, ns=(1, 8, 32, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)))
    print(
        f"\nfitted: t_mem={model.t_mem*1000:.2f} us  b={model.b:.3e} ms/tok  "
        f"n_break={model.n_break:.0f}  empirical_knee={empirical_knee}  "
        f"implied_TFLOPS={implied_tflops:.1f}"
    )
    if implied_tflops > 2500:
        print("WARNING: implied TFLOPS > 2,500 — slope is likely still launch-overhead-dominated!")
    print(f"wrote {out.with_suffix('.json')}, .csv, .meta.json, .png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
