"""Concurrent real-prompt replay benchmark against an OpenAI-compatible vLLM server.

Used by `scripts/session2.sh` when `data/samples_chat.jsonl` exists, so Session 2
replays the same real prompts captured in Session 1 rather than uniform random
token IDs. Zero extra dependencies beyond the Python stdlib + numpy.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

import numpy as np


def load_prompts(path: str | Path, limit: int) -> list[str]:
    out: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            p = d.get("prompt")
            if isinstance(p, str) and p.strip():
                out.append(p)
            if len(out) >= limit:
                break
    if not out:
        raise ValueError(f"no prompts in {path}")
    return out


def send_one(
    url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int,
    seed: int,
    timeout: float = 180.0,
) -> dict:
    """Send one streaming chat completion request and measure TTFT / ITL / tokens."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    prev_t: float | None = None
    itls: list[float] = []
    chunks = 0
    completion_tokens = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                completion_tokens = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_t is not None:
                        itls.append((now - prev_t) * 1000.0)
                    prev_t = now
                    chunks += 1

    dt = time.perf_counter() - t0
    out_tokens = completion_tokens or chunks
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else dt * 1000.0
    tpot_ms = (
        ((dt * 1000.0 - ttft_ms) / max(1, out_tokens - 1))
        if out_tokens > 1
        else 0.0
    )
    return {
        "ok": True,
        "latency_s": dt,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itl_ms": float(np.mean(itls)) if itls else 0.0,
        "output_tokens": out_tokens,
    }


def run_replay(
    url: str,
    model: str,
    prompts: list[str],
    *,
    max_tokens: int = 128,
    max_concurrency: int = 32,
    seed: int = 0,
    timeout: float = 180.0,
) -> dict:
    t0 = time.perf_counter()
    results: list[dict] = []
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futs = [
            pool.submit(
                send_one,
                url,
                model,
                p,
                max_tokens=max_tokens,
                seed=seed,
                timeout=timeout,
            )
            for p in prompts
        ]
        for f in concurrent.futures.as_completed(futs):
            try:
                results.append(f.result())
            except Exception as e:
                errors += 1
                results.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
    wall = max(time.perf_counter() - t0, 1e-6)
    ok = [r for r in results if r.get("ok")]
    total_tok = sum(r["output_tokens"] for r in ok)
    return {
        "requests": len(prompts),
        "succeeded": len(ok),
        "errors": errors,
        "wall_s": wall,
        "request_throughput": len(ok) / wall,
        "output_token_throughput": total_tok / wall,
        "mean_ttft_ms": float(np.mean([r["ttft_ms"] for r in ok])) if ok else float("nan"),
        "mean_tpot_ms": float(np.mean([r["tpot_ms"] for r in ok])) if ok else float("nan"),
        "mean_itl_ms": float(np.mean([r["itl_ms"] for r in ok])) if ok else float("nan"),
    }


def format_report(stats: dict) -> str:
    return "\n".join(
        [
            f"Successful requests: {stats['succeeded']} / {stats['requests']} (errors: {stats['errors']})",
            f"Benchmark duration (s): {stats['wall_s']:.2f}",
            f"Request throughput (req/s): {stats['request_throughput']:.2f}",
            f"Output token throughput (tok/s): {stats['output_token_throughput']:.2f}",
            f"Mean TTFT (ms): {stats['mean_ttft_ms']:.2f}",
            f"Mean TPOT (ms): {stats['mean_tpot_ms']:.2f}",
            f"Mean ITL (ms): {stats['mean_itl_ms']:.2f}",
        ]
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="JSONL with prompt field")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", default="qwen36")
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-concurrency", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    prompts = load_prompts(args.samples, args.num_prompts)
    stats = run_replay(
        args.url,
        args.model,
        prompts,
        max_tokens=args.max_tokens,
        max_concurrency=args.max_concurrency,
        seed=args.seed,
    )
    print(format_report(stats))
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, indent=2))
    return 0 if stats["succeeded"] > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
