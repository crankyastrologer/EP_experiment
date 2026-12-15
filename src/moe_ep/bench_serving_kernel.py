"""Bulletproof serving-kernel benchmark suite for EP_experiment.

Closes all three roofline/serving gaps on a single GPU (no 35 GB model download):
  1. `--step roofline`: vLLM's real `fused_experts` grouped-MoE kernel (FP8 + bf16)
     across 32 local experts (EP8 layout) with CUDA-graph timing, n = 1..4096/expert.
  2. `--step replay`: Direct real-trace kernel replay. Feeds each GPU's exact 32
     local experts' real token counts (held-out Half B, with greedy fitted strictly
     on Half A) directly into vLLM's `fused_experts` kernel -> directly measured
     GPU wall-clock `max_g(ms) / mean_g(ms)` without any `cost(n)` proxy model!
  3. `--step layer_share`: Full Qwen3.6 layer component breakdown (QKV+O projections,
     SDPA attention, router gate, shared expert, routed `fused_experts` MoE) across
     T = 32..8192 -> exact Amdahl's Law share `alpha = routed_MoE / full_layer`
     (excluding inter-GPU all-to-all).

Usage:
    PYTHONPATH=src python -m moe_ep.bench_serving_kernel --step all --traces traces --out results/perfect_h100_sxm
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .bench_expert_mlp import (
    EXPERT_BYTES_BF16,
    EXPERT_BYTES_FP8,
    EXPERT_FLOPS_PER_TOK,
    HIDDEN,
    INTER,
    _save_plot,
    _time_graphed,
    measure_bandwidth,
)
from .costs import CostModel, fit_slope
from . import metrics, placement
from .analysis import loads_from_trace, num_experts_of, split_halves
from .trace_io import load_trace

# Qwen3.6-35B-A3B full-attention layer shapes (hidden=2048, 16 Q heads, 2 KV heads, head_dim=256)
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
SHARED_INTER = 512
NUM_EXPERTS = 256
TOP_K = 8


# --------------------------------------------------------------------------- vLLM fused_experts adapter
def build_fused_experts_runner(
    device: torch.device,
    *,
    use_fp8: bool = True,
    num_local_experts: int = 32,
):
    """Return `(run_fn, backend_name)` wrapping vLLM's real `fused_experts` kernel.

    `run_fn(x, topk_ids, topk_weights)` executes all `num_local_experts` in one
    fused grouped-MoE kernel launch. Automatically adapts to both newer vLLM
    (`quant_config=FusedMoEQuantConfig.make(...)`) and legacy kwargs.
    """
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    sig = inspect.signature(fused_experts)
    params = set(sig.parameters)

    if use_fp8:
        w1 = torch.randn(num_local_experts, 2 * INTER, HIDDEN, device=device).to(torch.float8_e4m3fn)
        w2 = torch.randn(num_local_experts, HIDDEN, INTER, device=device).to(torch.float8_e4m3fn)
        w1_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
        w2_scale = torch.ones(num_local_experts, device=device, dtype=torch.float32)
        backend = "vllm_fused_fp8"
    else:
        w1 = torch.randn(num_local_experts, 2 * INTER, HIDDEN, device=device, dtype=torch.bfloat16)
        w2 = torch.randn(num_local_experts, HIDDEN, INTER, device=device, dtype=torch.bfloat16)
        w1_scale = None
        w2_scale = None
        backend = "vllm_fused_bf16"

    # Build quant_config if this vLLM version uses FusedMoEQuantConfig
    quant_config = None
    if "quant_config" in params:
        try:
            from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

            if use_fp8:
                quant_config = FusedMoEQuantConfig.make(
                    quant_dtype=torch.float8_e4m3fn,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    per_act_token_quant=False,
                    per_out_ch_quant=False,
                )
            else:
                quant_config = FusedMoEQuantConfig.make(quant_dtype=None)
        except Exception:
            quant_config = None

    def run_fn(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
        kwargs = dict(
            hidden_states=x,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
        )
        if "inplace" in params:
            kwargs["inplace"] = False
        if "quant_config" in params and quant_config is not None:
            kwargs["quant_config"] = quant_config
        elif "use_fp8_w8a8" in params:
            kwargs["use_fp8_w8a8"] = use_fp8
            kwargs["w1_scale"] = w1_scale
            kwargs["w2_scale"] = w2_scale
        return fused_experts(**kwargs)

    # Probe once on 32 tokens to verify kernel compiles & runs on this GPU
    px = torch.randn(num_local_experts, HIDDEN, device=device, dtype=torch.bfloat16)
    pids = torch.arange(num_local_experts, device=device, dtype=torch.int32)[:, None]
    pw = torch.ones((num_local_experts, 1), device=device, dtype=torch.float32)
    run_fn(px, pids, pw)
    torch.cuda.synchronize()
    return run_fn, backend


def make_routing_tensors_from_counts(
    counts: np.ndarray,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(x, topk_ids, topk_weights)` so local expert `e` gets exact `counts[e]` tokens.

    Uses `top_k = 1` with `total_tokens = sum(counts)` so the fused grouped-MoE
    kernel executes the exact per-expert token distribution of one GPU rank!
    """
    counts_int = np.asarray(counts, dtype=np.int64)
    if counts_int.ndim != 1:
        raise ValueError(f"counts must be 1-D, got {counts_int.shape}")
    total = int(counts_int.sum())
    if total <= 0:
        # Degenerate zero-token GPU: return empty 0-row tensors
        return (
            torch.empty((0, HIDDEN), device=device, dtype=torch.bfloat16),
            torch.empty((0, 1), device=device, dtype=torch.int32),
            torch.empty((0, 1), device=device, dtype=torch.float32),
        )
    expert_ids = np.repeat(np.arange(len(counts_int), dtype=np.int32), counts_int)
    x = torch.randn((total, HIDDEN), device=device, dtype=torch.bfloat16)
    topk_ids = torch.from_numpy(expert_ids).to(device=device, dtype=torch.int32)[:, None]
    topk_weights = torch.ones((total, 1), device=device, dtype=torch.float32)
    return x, topk_ids, topk_weights


# --------------------------------------------------------------------------- Step 1: Fused Roofline
def run_fused_roofline(
    device: torch.device,
    out_dir: Path,
    *,
    use_fp8: bool,
    num_local_experts: int = 32,
    reps: int = 25,
    inner_iters: int = 12,
    quick: bool = False,
) -> dict:
    gpu_name = torch.cuda.get_device_name(0)
    bw = measure_bandwidth(device)
    run_fn, backend = build_fused_experts_runner(
        device, use_fp8=use_fp8, num_local_experts=num_local_experts
    )
    nbytes = EXPERT_BYTES_FP8 if use_fp8 else EXPERT_BYTES_BF16
    ideal_t_mem_ms = nbytes / (bw * 1e9) * 1000.0

    ns = (1, 8, 32, 128, 512, 1024, 2048) if quick else (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
    rows = []
    print(f"\n== Fused roofline: {backend} ({num_local_experts} local experts) on {gpu_name}")
    print(f"   HBM read: {bw:.0f} GB/s -> ideal floor t_mem={ideal_t_mem_ms*1000:.2f} us/expert")

    for n in ns:
        total_t = n * num_local_experts
        if total_t > 131072:
            continue
        counts = np.full(num_local_experts, n, dtype=np.int64)
        x, topk_ids, topk_w = make_routing_tensors_from_counts(counts, device=device)
        cur_inner = inner_iters if n <= 512 else max(4, inner_iters // 3)
        t = _time_graphed(
            lambda: run_fn(x, topk_ids, topk_w),
            reps=reps,
            warmup=5,
            inner_iters=cur_inner,
            use_graph=True,
        )
        per_exp_ms = t["median_ms"] / num_local_experts
        rows.append({
            "n": n,
            "total_tokens": total_t,
            "median_ms": per_exp_ms,
            "min_ms": t["min_ms"] / num_local_experts,
            "p90_ms": t["p90_ms"] / num_local_experts,
            "layer_median_ms": t["median_ms"],
            "cuda_graph": t["cuda_graph"],
        })
        print(
            f"   n={n:5d} (T={total_t:6d})  per_exp={per_exp_ms*1000:7.2f} us  "
            f"layer={t['median_ms']*1000:8.2f} us  graph={t['cuda_graph']}"
        )

    ns_arr = np.array([r["n"] for r in rows], dtype=float)
    med = np.array([r["median_ms"] for r in rows], dtype=float)
    small_floor = float(np.median(med[: min(3, len(med))]))
    lin_mask = med > small_floor * 1.15
    min_n_fit = float(ns_arr[lin_mask].min()) if lin_mask.sum() >= 2 else float(ns_arr[-min(3, len(ns_arr))])

    # Fit two curves: against measured fused small-n floor AND against ideal HBM floor
    model_measured = fit_slope(ns_arr, med, small_floor, min_n=min_n_fit)
    model_ideal = fit_slope(ns_arr, med, ideal_t_mem_ms, min_n=min_n_fit)
    implied_tflops = (EXPERT_FLOPS_PER_TOK / (model_measured.b * 1e-3) / 1e12) if model_measured.b > 0 else 0.0
    knee_idx = np.where(med > small_floor * 1.15)[0]
    empirical_knee = int(ns_arr[knee_idx[0]]) if len(knee_idx) else None

    stem = f"fused_{'fp8' if use_fp8 else 'bf16'}"
    out_base = out_dir / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    model_measured.save(out_base.with_suffix(".json"))
    with out_base.with_suffix(".csv").open("w", encoding="utf-8") as fh:
        fh.write("n,total_tokens,median_ms,min_ms,p90_ms,layer_median_ms,cuda_graph\n")
        for r in rows:
            fh.write(
                f"{r['n']},{r['total_tokens']},{r['median_ms']:.6f},{r['min_ms']:.6f},"
                f"{r['p90_ms']:.6f},{r['layer_median_ms']:.6f},{int(r['cuda_graph'])}\n"
            )
    meta = {
        "gpu": gpu_name,
        "backend": backend,
        "num_local_experts": num_local_experts,
        "bandwidth_gbps": bw,
        "ideal_t_mem_us": ideal_t_mem_ms * 1000.0,
        "measured_small_n_us": small_floor * 1000.0,
        "b_ms_per_tok": model_measured.b,
        "n_break_vs_measured_floor": model_measured.n_break,
        "n_break_vs_ideal_hbm": model_ideal.n_break,
        "empirical_knee_n": empirical_knee,
        "implied_tflops": implied_tflops,
        "min_n_fit": min_n_fit,
    }
    out_base.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    _save_plot(
        ns_arr,
        med * 1000.0,
        model_measured,
        out_base.with_suffix(".png"),
        f"{gpu_name} ({backend}, 32E) — knee={empirical_knee}, n_break={model_measured.n_break:.0f}, {implied_tflops:.0f} TFLOPS",
    )
    print(
        f"   => {stem}: floor={small_floor*1000:.2f} us (ideal {ideal_t_mem_ms*1000:.2f} us), "
        f"n_break(meas)={model_measured.n_break:.0f}, n_break(ideal)={model_ideal.n_break:.0f}, "
        f"knee={empirical_knee}, implied={implied_tflops:.1f} TFLOPS"
    )
    return meta


# --------------------------------------------------------------------------- Step 2: Direct Real-Trace Kernel Replay
def time_placement_on_real_kernel(
    run_fn,
    device: torch.device,
    layer_loads: np.ndarray,
    gpu_map: list[list[int]],
    *,
    reps: int = 15,
    inner_iters: int = 8,
) -> tuple[float, list[float]]:
    """Directly time vLLM `fused_experts` on each of the 8 GPUs' exact 32-expert counts.

    Returns `(max_g(ms) / mean_g(ms), per_gpu_ms_list)`.
    """
    gpu_ms: list[float] = []
    for exps in gpu_map:
        local_counts = layer_loads[exps]
        if int(local_counts.sum()) == 0:
            gpu_ms.append(0.0)
            continue
        x, topk_ids, topk_w = make_routing_tensors_from_counts(local_counts, device=device)
        t = _time_graphed(
            lambda: run_fn(x, topk_ids, topk_w),
            reps=reps,
            warmup=3,
            inner_iters=inner_iters,
            use_graph=True,
        )
        gpu_ms.append(t["median_ms"])
    arr = np.asarray(gpu_ms, dtype=float)
    mean_v = float(arr.mean())
    imb = float(arr.max() / mean_v) if mean_v > 0 else 1.0
    return imb, gpu_ms


def _bootstrap_median_ci(vals: list[float], n_boot: int = 500, seed: int = 0) -> tuple[float, float, float]:
    """Return `(median, ci_lo_95, ci_hi_95)` via bootstrap resampling."""
    arr = np.asarray(vals, dtype=float)
    med = float(np.median(arr))
    if len(arr) < 2:
        return med, med, med
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.median(arr[idx], axis=1)
    return med, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def _bootstrap_aggregate_recovery(
    lin_vals: list[float],
    grd_vals: list[float],
    null_vals: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
    min_denom: float = 1e-4,
) -> tuple[float, float, float]:
    """Bootstrap the aggregate ratio `mean(lin - grd) / mean(lin - null)` on paired samples.

    Avoids per-sample ratio blowups/NaNs when an individual sample sits near the null
    floor, and guarantees the point estimate and CI target the exact same estimator.
    """
    lin = np.asarray(lin_vals, dtype=float)
    grd = np.asarray(grd_vals, dtype=float)
    nul = np.asarray(null_vals, dtype=float)
    denom = float(lin.mean() - nul.mean())
    if denom <= min_denom:
        return float("nan"), float("nan"), float("nan")
    point = float((lin.mean() - grd.mean()) / denom)
    if len(lin) < 2:
        return point, point, point

    rng = np.random.default_rng(seed)
    idx_p = rng.integers(0, len(lin), size=(n_boot, len(lin)))
    idx_n = rng.integers(0, len(nul), size=(n_boot, len(nul)))
    num_b = (lin[idx_p] - grd[idx_p]).mean(axis=1)
    den_b = lin[idx_p].mean(axis=1) - nul[idx_n].mean(axis=1)
    valid = den_b > min_denom
    if valid.sum() < 10:
        return point, float("nan"), float("nan")
    ratios = num_b[valid] / den_b[valid]
    return point, float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))


def _bootstrap_paired_delta_us(
    lin_ms: list[float],
    grd_ms: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return `(mean_saved_us, ci_lo_95, ci_hi_95)` where positive = greedy faster."""
    delta_us = (np.asarray(lin_ms, dtype=float) - np.asarray(grd_ms, dtype=float)) * 1000.0
    point = float(delta_us.mean())
    if len(delta_us) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta_us), size=(n_boot, len(delta_us)))
    boots = delta_us[idx].mean(axis=1)
    return point, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def run_trace_replay(
    device: torch.device,
    traces_dir: Path,
    out_dir: Path,
    *,
    use_fp8: bool = True,
    batch_sizes: tuple[int, ...] = (32, 128, 512, 2048, 8192),
    layers: tuple[int, ...] = (4, 12, 20, 28, 36),
    steps_per_layer: int = 3,
    reps: int = 20,
    quick: bool = False,
) -> list[dict]:
    """Replay real held-out Half-B traces directly through vLLM's `fused_experts` kernel.

    Reports medians and 95% bootstrap CIs across `(layer, step)` samples and flushes
    `direct_kernel_replay.csv` after every batch size `T` so partial runs survive disconnects.
    """
    if quick:
        batch_sizes = (128, 2048)
        layers = (20,)
        steps_per_layer = 1
        reps = 10

    gpu_name = torch.cuda.get_device_name(0)
    run_fn, backend = build_fused_experts_runner(device, use_fp8=use_fp8, num_local_experts=32)
    linear_map = placement.linear(NUM_EXPERTS, 8)
    unit_cost = CostModel(0.0, 0.0, 1.0)
    rng = np.random.default_rng(0)

    loaded: dict[str, dict] = {}
    for d in ("chat", "code", "math", "hindi"):
        p = traces_dir / f"text_{d}"
        if p.exists():
            loaded[d] = load_trace(p)
    vp = traces_dir / "vision"
    if vp.exists():
        loaded["vision"] = load_trace(vp)

    if not loaded:
        print(f"no traces found under {traces_dir}; skipping direct kernel replay")
        return []

    # Fit greedy placements strictly on Half A (split by sample_id -> zero leakage!)
    greedy_maps: dict[str, list[list[list[int]]]] = {}
    eval_ids: dict[str, np.ndarray] = {}
    for name, tr in loaded.items():
        if name == "vision":
            mask = (tr["token_meta"]["modality"] == "image").to_numpy()
            eval_ids[name] = tr["expert_ids"][mask]
            continue
        ha, hb = split_halves(tr)
        loads_a = loads_from_trace(tr, mask=ha, num_experts=NUM_EXPERTS)
        greedy_maps[name] = placement.build(loads_a, 8, unit_cost, "greedy")
        eval_ids[name] = tr["expert_ids"][hb]

    # Pairs to evaluate directly on the real serving kernel:
    pairs: list[tuple[str, str]] = []
    for d in ("chat", "code", "math", "hindi"):
        if d in greedy_maps:
            pairs.append((d, d))
    if "chat" in greedy_maps:
        for tgt in ("code", "hindi", "vision"):
            if tgt in eval_ids:
                pairs.append(("chat", tgt))

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "direct_kernel_replay.csv"
    json_path = out_dir / "direct_kernel_replay.json"
    results: list[dict] = []
    results_json: list[dict] = []
    print(f"\n== Direct real-trace kernel replay ({backend} on {gpu_name}, reps={reps}, {len(layers)}L x {steps_per_layer}S)")

    for T in batch_sizes:
        # Uniform null floor directly timed on the real kernel at this T (10 draws for clean median)
        n_null_draws = 3 if quick else 10
        null_imbs = []
        for _ in range(n_null_draws):
            u_routes = rng.integers(0, NUM_EXPERTS, size=(T, TOP_K), dtype=np.int32)
            u_loads = np.bincount(u_routes.ravel(), minlength=NUM_EXPERTS).astype(np.int64)
            u_imb, _ = time_placement_on_real_kernel(run_fn, device, u_loads, linear_map, reps=reps)
            null_imbs.append(u_imb)
        null_med, null_lo, null_hi = _bootstrap_median_ci(null_imbs)

        for fit_dom, eval_dom in pairs:
            eids = eval_ids[eval_dom]
            if eids.shape[0] < T:
                continue
            n_steps = min(steps_per_layer, eids.shape[0] // T)
            lin_imbs, grd_imbs, lin_max_ms_list, grd_max_ms_list = [], [], [], []
            for l in layers:
                if l >= eids.shape[1]:
                    continue
                g_map = greedy_maps[fit_dom][l]
                for s in range(n_steps):
                    sl = eids[s * T : (s + 1) * T, l, :]
                    loads = np.bincount(sl.ravel(), minlength=NUM_EXPERTS).astype(np.int64)
                    li, l_ms = time_placement_on_real_kernel(run_fn, device, loads, linear_map, reps=reps)
                    gi, g_ms = time_placement_on_real_kernel(run_fn, device, loads, g_map, reps=reps)
                    lin_imbs.append(li)
                    grd_imbs.append(gi)
                    lin_max_ms_list.append(max(l_ms))
                    grd_max_ms_list.append(max(g_ms))

            lin_med, lin_lo, lin_hi = _bootstrap_median_ci(lin_imbs)
            grd_med, grd_lo, grd_hi = _bootstrap_median_ci(grd_imbs)
            rec_agg, rec_lo, rec_hi = _bootstrap_aggregate_recovery(lin_imbs, grd_imbs, null_imbs)
            saved_us, saved_lo, saved_hi = _bootstrap_paired_delta_us(lin_max_ms_list, grd_max_ms_list)
            row = {
                "gpu": gpu_name,
                "backend": backend,
                "tokens_per_step": T,
                "fit": fit_dom,
                "eval": eval_dom,
                "linear_imb_med": lin_med,
                "linear_imb_ci_lo": lin_lo,
                "linear_imb_ci_hi": lin_hi,
                "greedy_imb_med": grd_med,
                "greedy_imb_ci_lo": grd_lo,
                "greedy_imb_ci_hi": grd_hi,
                "null_imb_med": null_med,
                "null_imb_ci_lo": null_lo,
                "null_imb_ci_hi": null_hi,
                "recovery_agg": rec_agg,
                "recovery_ci_lo": rec_lo,
                "recovery_ci_hi": rec_hi,
                "saved_max_gpu_us": saved_us,
                "saved_us_ci_lo": saved_lo,
                "saved_us_ci_hi": saved_hi,
                "linear_max_gpu_ms": float(np.median(lin_max_ms_list)),
                "greedy_max_gpu_ms": float(np.median(grd_max_ms_list)),
                "n_samples": len(lin_imbs),
                "reps": reps,
            }
            # Keep raw samples in JSON (not CSV) so aggregates can always be re-checked offline
            row_json = {
                **row,
                "samples": {
                    "linear_imb": lin_imbs,
                    "greedy_imb": grd_imbs,
                    "null_imb": null_imbs,
                    "linear_max_gpu_ms": lin_max_ms_list,
                    "greedy_max_gpu_ms": grd_max_ms_list,
                },
            }
            results.append(row)
            results_json.append(row_json)
            print(
                f"   T={T:5d}  {fit_dom:4s}->{eval_dom:6s}  "
                f"lin={lin_med:.4f} [{lin_lo:.3f},{lin_hi:.3f}]  grd={grd_med:.4f}  "
                f"null={null_med:.4f}  rec={rec_agg*100:+6.1f}% [{rec_lo*100:+.0f}%,{rec_hi*100:+.0f}%]  "
                f"saved={saved_us:+.1f} [{saved_lo:+.1f},{saved_hi:+.1f}] us"
            )

        # Incremental flush after every batch size T so Colab disconnects never lose work!
        if results:
            cols = list(results[0].keys())
            with csv_path.open("w", encoding="utf-8") as fh:
                fh.write(",".join(cols) + "\n")
                for r in results:
                    fh.write(",".join(str(r[c]) for c in cols) + "\n")
            json_path.write_text(json.dumps(results_json, indent=2))

    print(f"   wrote {csv_path}")
    return results


# --------------------------------------------------------------------------- Step 3: Full-Layer Amdahl Share
def run_layer_share(
    device: torch.device,
    out_dir: Path,
    *,
    use_fp8: bool = True,
    batch_sizes: tuple[int, ...] = (32, 128, 512, 2048, 8192),
    quick: bool = False,
) -> list[dict]:
    """Measure exact per-component time of one Qwen3.6 full-attention MoE layer.

    Components timed on the same GPU (excluding inter-GPU all-to-all):
      - QKV + O projections (`2048 -> 5120`, `4096 -> 2048`, bf16)
      - SDPA attention (`16 Q heads, 2 KV heads, head_dim=256`, causal, single seq of length T)
      - Router gate (`2048 -> 256` + softmax + top-8)
      - Shared expert (`2048 -> 512 -> 2048`, bf16)
      - Routed MoE (`vllm` `fused_experts`, 32 local experts, EP8 uniform load = `T * 8 / 8 = T` tokens)
    """
    if quick:
        batch_sizes = (128, 2048)

    gpu_name = torch.cuda.get_device_name(0)
    run_fn, backend = build_fused_experts_runner(device, use_fp8=use_fp8, num_local_experts=32)

    q_dim = NUM_Q_HEADS * HEAD_DIM  # 4096
    kv_dim = NUM_KV_HEADS * HEAD_DIM  # 512
    w_qkv = torch.randn(q_dim + 2 * kv_dim, HIDDEN, device=device, dtype=torch.bfloat16)
    w_o = torch.randn(HIDDEN, q_dim, device=device, dtype=torch.bfloat16)
    w_gate = torch.randn(NUM_EXPERTS, HIDDEN, device=device, dtype=torch.bfloat16)
    w_sh1 = torch.randn(2 * SHARED_INTER, HIDDEN, device=device, dtype=torch.bfloat16)
    w_sh2 = torch.randn(HIDDEN, SHARED_INTER, device=device, dtype=torch.bfloat16)

    rows = []
    print(f"\n== Full-layer Amdahl breakdown ({backend} on {gpu_name}, excl. all-to-all)")
    for T in batch_sizes:
        x = torch.randn(T, HIDDEN, device=device, dtype=torch.bfloat16)
        q = torch.randn(1, NUM_Q_HEADS, T, HEAD_DIM, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, NUM_KV_HEADS, T, HEAD_DIM, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, NUM_KV_HEADS, T, HEAD_DIM, device=device, dtype=torch.bfloat16)
        # Repeat KV for GQA SDPA
        rep_factor = NUM_Q_HEADS // NUM_KV_HEADS

        def op_attn_proj():
            qkv = x @ w_qkv.t()
            return qkv[:, :q_dim] @ w_o.t()

        def op_sdpa():
            kr = k.repeat_interleave(rep_factor, dim=1)
            vr = v.repeat_interleave(rep_factor, dim=1)
            return F.scaled_dot_product_attention(q, kr, vr, is_causal=True)

        def op_router():
            logits = x @ w_gate.t()
            probs = torch.softmax(logits, dim=-1)
            return torch.topk(probs, k=TOP_K, dim=-1)

        def op_shared():
            gu = x @ w_sh1.t()
            g, u = gu.chunk(2, dim=-1)
            return (F.silu(g) * u) @ w_sh2.t()

        # Under EP8, each GPU processes `T * TOP_K / 8 = T` routed token-expert pairs across its 32 local experts
        local_counts = np.full(32, max(1, T // 32), dtype=np.int64)
        rx, rids, rw = make_routing_tensors_from_counts(local_counts, device=device)

        def op_routed():
            return run_fn(rx, rids, rw)

        iters = 12 if T <= 2048 else 4
        t_proj = _time_graphed(op_attn_proj, reps=20, warmup=4, inner_iters=iters)["median_ms"]
        t_sdpa = _time_graphed(op_sdpa, reps=20, warmup=4, inner_iters=iters)["median_ms"]
        t_rout_g = _time_graphed(op_router, reps=20, warmup=4, inner_iters=iters)["median_ms"]
        t_sh = _time_graphed(op_shared, reps=20, warmup=4, inner_iters=iters)["median_ms"]
        t_moe = _time_graphed(op_routed, reps=20, warmup=4, inner_iters=iters)["median_ms"]

        total = t_proj + t_sdpa + t_rout_g + t_sh + t_moe
        alpha = t_moe / total if total > 0 else 0.0
        row = {
            "gpu": gpu_name,
            "backend": backend,
            "tokens": T,
            "attn_proj_us": t_proj * 1000.0,
            "sdpa_us": t_sdpa * 1000.0,
            "router_us": t_rout_g * 1000.0,
            "shared_us": t_sh * 1000.0,
            "routed_moe_us": t_moe * 1000.0,
            "total_layer_us": total * 1000.0,
            "routed_moe_share": alpha,
        }
        rows.append(row)
        print(
            f"   T={T:5d}  proj={row['attn_proj_us']:6.1f}  sdpa={row['sdpa_us']:6.1f}  "
            f"gate={row['router_us']:5.1f}  shared={row['shared_us']:5.1f}  "
            f"routed_MoE={row['routed_moe_us']:6.1f} us  => MoE share = {alpha*100:4.1f}%"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "layer_share.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        cols = list(rows[0].keys())
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r[c]) for c in cols) + "\n")
    (out_dir / "layer_share.json").write_text(json.dumps(rows, indent=2))
    print(f"   wrote {csv_path}")
    return rows


# --------------------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="all", choices=["all", "roofline", "replay", "layer_share"])
    ap.add_argument("--traces", default="traces")
    ap.add_argument("--out", default="results/perfect_bench")
    ap.add_argument("--dtype", default="fp8", choices=["fp8", "bf16"])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--steps-per-layer", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")
    device = torch.device("cuda:0")
    out_dir = Path(args.out)
    use_fp8 = args.dtype == "fp8"

    if args.step in ("all", "roofline"):
        if use_fp8:
            try:
                run_fused_roofline(device, out_dir, use_fp8=True, reps=args.reps, quick=args.quick)
            except Exception as e:
                print(f"WARNING: fused FP8 roofline failed ({type(e).__name__}: {e})")
        run_fused_roofline(device, out_dir, use_fp8=False, reps=args.reps, quick=args.quick)

    if args.step in ("all", "replay"):
        run_trace_replay(
            device,
            Path(args.traces),
            out_dir,
            use_fp8=use_fp8,
            steps_per_layer=args.steps_per_layer,
            reps=args.reps,
            quick=args.quick,
        )

    if args.step in ("all", "layer_share"):
        run_layer_share(device, out_dir, use_fp8=use_fp8, quick=args.quick)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
