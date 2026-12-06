"""Generate paraphrases for E9 (Q8): is the hot set lexical or semantic?

Three rewrites per base question, one per style, at temperature 0 with a pinned
model and seed. The output JSONL is directly consumable by `capture_text`
(`response` is empty, so capture is prompt-only) and carries `paraphrase_id`.

Resumable: keys already present in the output are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def clean_rewrite(text: str) -> str:
    """Strip any stray <think>...</think> block and surrounding whitespace."""
    return _THINK_RE.sub("", text).strip()


def base_records(bases: list[dict], done: set[tuple[int, int]]) -> list[dict]:
    """Emit canonical paraphrase_id=0 rows not already present in output."""
    out = []
    for b in bases:
        sid = int(b["sample_id"])
        if (sid, 0) in done:
            continue
        out.append(
            {
                "domain": b.get("domain", "chat"),
                "sample_id": sid,
                "paraphrase_id": 0,
                "base_prompt": b["prompt"],
                "style": "original",
                "prompt": b["prompt"],
                "response": "",
            }
        )
    return out

# id -> (name, instruction). Distinct instructions, same temperature 0, give
# reproducible diversity without sampling randomness.
STYLES: dict[int, tuple[str, str]] = {
    1: (
        "formal",
        "Rewrite the question in formal, precise language. Keep the meaning "
        "identical. Output only the rewritten question.",
    ),
    2: (
        "casual",
        "Rewrite the question the way a person would ask a friend. Keep the "
        "meaning identical. Output only the rewritten question.",
    ),
    3: (
        "concise",
        "Rewrite the question as briefly as possible without losing meaning. "
        "Output only the rewritten question.",
    ),
}


def build_messages(question: str, paraphrase_id: int) -> list[dict]:
    if paraphrase_id not in STYLES:
        raise ValueError(f"unknown paraphrase_id {paraphrase_id}")
    _, instruction = STYLES[paraphrase_id]
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": question},
    ]


def read_bases(path: str | Path, n: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not d.get("prompt"):
                continue
            out.append(d)
            if n and len(out) >= n:
                break
    if not out:
        raise ValueError(f"no usable prompts in {path}")
    return out


def done_keys(path: str | Path) -> set[tuple[int, int]]:
    p = Path(path)
    if not p.exists():
        return set()
    keys: set[tuple[int, int]] = set()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
                keys.add((int(d["sample_id"]), int(d["paraphrase_id"])))
            except Exception:
                continue
    return keys


def plan(
    bases: list[dict], variants: int, done: set[tuple[int, int]]
) -> list[dict]:
    """Base samples -> one item per (sample, style) not already present."""
    items = []
    for b in bases:
        for pid in range(1, variants + 1):
            key = (int(b["sample_id"]), pid)
            if key in done:
                continue
            items.append(
                {
                    "domain": b.get("domain", "chat"),
                    "sample_id": int(b["sample_id"]),
                    "paraphrase_id": pid,
                    "base_prompt": b["prompt"],
                    "messages": build_messages(b["prompt"], pid),
                }
            )
    return items


def record(item: dict, text: str, args) -> dict:
    return {
        "domain": item["domain"],
        "sample_id": item["sample_id"],
        "paraphrase_id": item["paraphrase_id"],
        "base_prompt": item["base_prompt"],
        "style": STYLES[item["paraphrase_id"]][0],
        "prompt": clean_rewrite(text),
        "response": "",
        "gen": {
            "model": args.model,
            "revision": args.revision,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="base prompts JSONL")
    ap.add_argument("--out", required=True, help="paraphrase JSONL")
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--revision", default="c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
    ap.add_argument("--n", type=int, default=100, help="base prompts")
    ap.add_argument("--variants", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    bases = read_bases(args.samples, args.n)
    done = done_keys(args.out)
    base_todo = base_records(bases, done)
    items = plan(bases, args.variants, done)
    print(
        f"{len(bases)} bases, {len(bases) * args.variants} rewrites, "
        f"{len(done)} done, {len(base_todo)} bases + {len(items)} rewrites to run"
    )
    if not items and not base_todo:
        print("nothing to do")
        return 0

    from transformers import AutoTokenizer

    from .chatids import chat_ids

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    for it in items:
        it["prompt_ids"] = chat_ids(
            tok,
            it["messages"],
            add_generation_prompt=True,
            enable_thinking=False,
        )
    if items:
        lens = sorted(len(it["prompt_ids"]) for it in items)
        print(
            f"rewrite prompts: min {lens[0]}, p50 {lens[len(lens)//2]}, "
            f"max {lens[-1]}"
        )
    max_prompt = args.max_model_len - args.max_tokens
    kept = [it for it in items if len(it["prompt_ids"]) <= max_prompt]
    if len(kept) < len(items):
        print(
            f"WARNING: skipping {len(items) - len(kept)} rewrite prompts "
            f"exceeding max_model_len - max_tokens ({max_prompt})"
        )
    items = kept

    if args.dry_run:
        for it in items[: min(3, len(items))]:
            print(
                f"  sample {it['sample_id']} style {STYLES[it['paraphrase_id']][0]}: "
                f"{len(it['prompt_ids'])} tokens"
            )
        print("dry run: not loading vLLM")
        return 0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if base_todo:
        with out_path.open("a", encoding="utf-8") as fh:
            for rec in base_todo:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if not items:
        print(f"wrote {len(base_todo)} canonical base rows; no rewrites pending")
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
    written, empty = 0, 0
    bs = max(1, args.batch_size)
    with out_path.open("a", encoding="utf-8") as fh:
        for start in range(0, len(items), bs):
            chunk = items[start : start + bs]
            outs = llm.generate(
                [{"prompt_token_ids": it["prompt_ids"]} for it in chunk], sp
            )
            for it, o in zip(chunk, outs):
                rec = record(it, o.outputs[0].text, args)
                if not rec["prompt"]:
                    empty += 1
                    continue
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            fh.flush()
    dt = time.perf_counter() - t0
    if empty:
        print(f"WARNING: skipped {empty} empty rewrites")
    print(f"wrote {len(base_todo)} bases + {written} paraphrases in {dt:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
