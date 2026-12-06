"""Generate responses with vLLM offline, for later teacher-forced capture.

Input: JSONL from `python -m moe_ep.data --domain ... --out ...`, each row
{domain, sample_id, prompt, source, seed}.

Output: JSONL with the prompt, its token ids, the response, and the exact
sampling parameters. Appends as it goes and skips sample_ids already present, so
a dropped session can resume.

Generation is deliberately separate from capture: vLLM runs CUDA graphs and is
fast; capture runs HF eager with hooks. See docs/notes.md D6.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def read_samples(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    if not out:
        raise ValueError("no samples")
    return out


def done_ids(path: str | Path) -> set[int]:
    p = Path(path)
    if not p.exists():
        return set()
    ids = set()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                ids.add(int(json.loads(line)["sample_id"]))
            except Exception:
                continue
    return ids


def build_prompt_ids(tokenizer, prompt: str) -> list[int]:
    from .chatids import chat_ids

    return chat_ids(
        tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="tokenize and report, no vLLM")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    samples = read_samples(args.samples)
    done = done_ids(args.out)
    todo = [s for s in samples if int(s["sample_id"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(samples)} samples, {len(done)} already done, {len(todo)} to run")

    prompts = [build_prompt_ids(tok, s["prompt"]) for s in todo]
    if not prompts:
        print("nothing to do")
        return 0
    lens = sorted(len(p) for p in prompts)
    print(
        f"prompt tokens: min {lens[0]}, p50 {lens[len(lens)//2]}, "
        f"p95 {lens[int(len(lens)*0.95)]}, max {lens[-1]}"
    )
    if max(lens) + args.max_tokens > args.max_model_len:
        print(f"WARNING: longest prompt + max_tokens exceeds {args.max_model_len}")

    if args.dry_run:
        print("dry run: not loading vLLM")
        return 0

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        dtype="auto",
        seed=args.seed,
    )
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    t0 = time.perf_counter()
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        for s, prompt_ids, o in zip(todo, prompts, outs):
            rec = {
                "domain": s["domain"],
                "sample_id": int(s["sample_id"]),
                "source": s.get("source"),
                "prompt": s["prompt"],
                "prompt_ids": prompt_ids,
                "response": o.outputs[0].text,
                "response_ids": list(o.outputs[0].token_ids),
                "gen": {
                    "model": args.model,
                    "revision": args.revision,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "max_tokens": args.max_tokens,
                    "seed": args.seed,
                },
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    dt = time.perf_counter() - t0
    gen_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"wrote {len(outs)} records in {dt:.0f}s ({gen_tokens} tokens, {gen_tokens/dt:.1f} tok/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
