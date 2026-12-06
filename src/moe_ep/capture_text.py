"""Teacher-forced routing capture for text samples.

Input: a JSONL of samples with {domain, sample_id, prompt, response,
paraphrase_id?}. For each sample we render the chat template twice — once with
`add_generation_prompt=True` (the prompt) and once with the assistant turn
appended (prompt + response) — assert the first is a prefix of the second, run
one forward under RouterCapture, and record every token.

Generation happens elsewhere (vLLM). This module never samples.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .chatids import chat_ids
from .hooks import RouterCapture
from .trace_io import save_trace


@dataclass
class Sample:
    domain: str
    sample_id: int
    prompt: str
    response: str = ""
    paraphrase_id: int = 0
    prompt_ids: list[int] | None = None
    response_ids: list[int] | None = None


def read_samples(path: str | Path, limit: int | None = None) -> list[Sample]:
    out: list[Sample] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out.append(
                Sample(
                    domain=d["domain"],
                    sample_id=int(d["sample_id"]),
                    prompt=d["prompt"],
                    response=d.get("response", ""),
                    paraphrase_id=int(d.get("paraphrase_id", 0)),
                    prompt_ids=d.get("prompt_ids"),
                    response_ids=d.get("response_ids"),
                )
            )
            if limit and len(out) >= limit:
                break
    if not out:
        raise ValueError(f"no samples in {path}")
    return out


def encode(tokenizer, s: Sample) -> tuple[np.ndarray, np.ndarray]:
    if s.prompt_ids is not None and s.response_ids is not None:
        # Exact token sequence produced by generate.py (avoids re-templating
        # mismatches on <think> blocks truncated by max_tokens).
        p = np.asarray(s.prompt_ids, np.int32)
        full = np.asarray(list(s.prompt_ids) + list(s.response_ids), np.int32)
        return p, full
    msgs = [{"role": "user", "content": s.prompt}]
    prompt_ids = chat_ids(tokenizer, msgs, add_generation_prompt=True)
    if not s.response:
        # prompt-only capture (E9 paraphrases, E0b precision check)
        ids = np.asarray(prompt_ids, np.int32)
        return ids, ids
    full_ids = chat_ids(
        tokenizer, msgs + [{"role": "assistant", "content": s.response}],
        add_generation_prompt=False,
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError(
            f"template prefix mismatch for sample {s.sample_id}: "
            f"{len(prompt_ids)} prompt tokens, first difference at "
            f"{next((i for i, (a, b) in enumerate(zip(prompt_ids, full_ids)) if a != b), 'n/a')}"
        )
    return np.asarray(prompt_ids, np.int32), np.asarray(full_ids, np.int32)


def capture_samples(
    model,
    tokenizer,
    samples: list[Sample],
    *,
    max_len: int = 8192,
    keep_weights: bool = False,
    log=print,
) -> dict:
    """Run one forward per sample; return arrays ready for save_trace()."""
    device = next(model.parameters()).device
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    tok_parts, id_parts, w_parts, meta_parts = [], [], [], []
    skipped = 0
    t0 = time.perf_counter()

    for i, s in enumerate(samples):
        prompt_ids, full_ids = encode(tokenizer, s)
        if len(full_ids) > max_len:
            skipped += 1
            log(f"skip sample {s.sample_id}: {len(full_ids)} > {max_len} tokens")
            continue
        ids = torch.tensor(full_ids, device=device)[None]
        with torch.no_grad(), RouterCapture(model, keep_weights=keep_weights) as cap:
            model(input_ids=ids, use_cache=False)
        c = cap.take()

        n = len(full_ids)
        tok_parts.append(full_ids)
        id_parts.append(c.expert_ids.numpy())
        if keep_weights:
            w_parts.append(c.gate_weights.numpy())
        meta_parts.append(
            pd.DataFrame(
                {
                    "domain": s.domain,
                    "sample_id": s.sample_id,
                    "pos": np.arange(n, dtype=np.int32),
                    "token_id": full_ids,
                    "modality": "text",
                    "image_id": -1,
                    "paraphrase_id": s.paraphrase_id,
                    "is_generated": np.arange(n) >= len(prompt_ids),
                    "is_template": np.isin(full_ids, list(special)),
                    "is_first": np.arange(n) == 0,
                }
            )
        )
        if (i + 1) % 25 == 0:
            dt = time.perf_counter() - t0
            log(f"  {i+1}/{len(samples)} samples, {sum(map(len, tok_parts))} tokens, {dt:.0f}s")

    if not tok_parts:
        raise RuntimeError("every sample was skipped; raise max_len")

    tokens = np.concatenate(tok_parts)
    expert_ids = np.concatenate(id_parts, axis=0)
    weights = np.concatenate(w_parts, axis=0) if keep_weights else None
    meta = pd.concat(meta_parts, ignore_index=True)
    if expert_ids.shape[0] != len(tokens):
        raise RuntimeError(f"rows {expert_ids.shape[0]} vs tokens {len(tokens)}")

    return {
        "tokens": tokens,
        "expert_ids": expert_ids,
        "gate_weights": weights,
        "token_meta": meta,
        "layers": c.layers,
        "skipped": skipped,
    }


def build_meta(
    args,
    bundle: dict,
    model_cfg,
    *,
    samples_source: str | None = None,
    out_dir: str | None = None,
) -> dict:
    tm = bundle["token_meta"]
    out_name = Path(out_dir or args.out).name
    return {
        "run_id": out_name,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {
            "id": args.model,
            "revision": args.revision,
            "quant": "bf16"
            if args.weights_rung == "hf-bf16"
            else (getattr(model_cfg, "quantization_config", None) and "fp8" or "bf16"),
            "weights_rung": args.weights_rung,
        },
        "samples_source": samples_source or args.samples,
        "capture": {
            "engine": "transformers",
            "layers": len(bundle["layers"]),
            "top_k": int(getattr(model_cfg.text_config, "num_experts_per_tok", 0)),
            "num_experts": int(getattr(model_cfg.text_config, "num_experts", 0)),
            "max_len": args.max_len,
            "keep_weights": args.keep_weights,
        },
        "counts": {
            "tokens": int(len(bundle["tokens"])),
            "samples": int(tm["sample_id"].nunique()),
            "skipped": int(bundle["skipped"]),
            "generated_tokens": int(tm["is_generated"].sum()),
            "template_tokens": int(tm["is_template"].sum()),
        },
        "domains": sorted(tm["domain"].unique().tolist()),
        "notes": "text-only; generation done separately",
    }


def parse_jobs(samples: str | None, out: str | None, jobs: list[str] | None) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    if jobs:
        for spec in jobs:
            if ":" not in spec:
                raise ValueError(f"--job must be SAMPLES:OUT, got {spec!r}")
            src, dst = spec.rsplit(":", 1)
            parsed.append((src, dst))
    if samples or out:
        if not samples or not out:
            raise ValueError("--samples and --out must be provided together")
        parsed.append((samples, out))
    if not parsed:
        raise ValueError("provide --samples/--out or at least one --job SAMPLES:OUT")
    return parsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=None, help="JSONL with domain/sample_id/prompt/response")
    ap.add_argument("--out", default=None, help="trace directory")
    ap.add_argument(
        "--job",
        action="append",
        default=None,
        help="repeatable SAMPLES:OUT pair to capture in one HF model load",
    )
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--weights-rung", default="hf-fp8", choices=["hf-fp8", "hf-bf16", "dequant"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--keep-weights", action="store_true")
    args = ap.parse_args()

    job_specs = parse_jobs(args.samples, args.out, args.job)

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    load_dtype = torch.bfloat16 if args.weights_rung == "hf-bf16" else "auto"
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=load_dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()

    for samples_src, out_dst in job_specs:
        samples = read_samples(samples_src, args.limit)
        print(f"{len(samples)} samples from {samples_src}")
        bundle = capture_samples(
            model,
            tok,
            samples,
            max_len=args.max_len,
            keep_weights=args.keep_weights,
        )
        meta = build_meta(
            args,
            bundle,
            model.config,
            samples_source=samples_src,
            out_dir=out_dst,
        )
        save_trace(
            out_dst,
            tokens=bundle["tokens"],
            expert_ids=bundle["expert_ids"],
            gate_weights=bundle["gate_weights"],
            token_meta=bundle["token_meta"],
            meta=meta,
            layers=bundle["layers"],
        )
        print(json.dumps(meta["counts"], indent=2))
        print(f"wrote {out_dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
