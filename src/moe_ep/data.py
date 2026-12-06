"""Dataset registry, deterministic sampling, and prompt extraction.

Four text domains. Everything is selected by (seed, window, n), so the same
sample ids come out on any machine. Prompts are stored raw; the chat template is
applied at generation/capture time, not here.

Run `python -m moe_ep.data --inspect` on a new machine before trusting the
field names; dataset schemas drift.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Source:
    name: str
    dataset: str
    config: str | None
    split: str
    prompt: str  # field name, or "messages" for chat-style
    language: str | None = None  # filter value for multilingual sources
    template: str | None = None  # optional instruction wrapper, {text}
    max_chars: int | None = None  # truncate the prompt before templating


DOMAINS: dict[str, list[Source]] = {
    "chat": [
        Source("ultrachat", "HuggingFaceH4/ultrachat_200k", "default", "train_sft", "messages"),
    ],
    "code": [
        Source("humaneval", "openai/openai_humaneval", "openai_humaneval", "test", "prompt"),
        Source("mbpp", "google-research-datasets/mbpp", "full", "test", "text"),
    ],
    "math": [
        Source("gsm8k", "openai/gsm8k", "main", "test", "question"),
        Source("math500", "HuggingFaceH4/MATH-500", "default", "test", "problem"),
    ],
    "hindi": [
        # Aya is too sparse for Hindi in a bounded stream: 10 matches in the
        # first 2000 rows. Hindi Wikipedia is dense, clean and CC BY-SA.
        Source(
            "wiki_hi",
            "wikimedia/wikipedia",
            "20231101.hi",
            "train",
            "text",
            template="Summarize the following Hindi text in Hindi.\n\n{text}",
            max_chars=2000,
        ),
    ],
}


def _first_user_message(messages) -> str:
    for m in messages:
        if m.get("role") == "user" and m.get("content"):
            return str(m["content"])
    raise ValueError("no user message")


def extract_prompt(example: dict, src: Source) -> str:
    if src.prompt == "messages":
        text = _first_user_message(example["messages"])
    else:
        value = example.get(src.prompt)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{src.name}: empty field {src.prompt!r}")
        text = value.strip()
    if src.max_chars is not None:
        text = text[: src.max_chars]
    if src.template is not None:
        text = src.template.format(text=text)
    return text


def _matches(example: dict, src: Source) -> bool:
    if src.language is None:
        return True
    # aya-style: a language column, values like 'hin', 'hindi', 'Hindi'
    for key in ("language", "language_code", "lang"):
        if key in example:
            v = str(example[key]).lower()
            return v.startswith(src.language.lower()) or v.startswith("hindi")
    return True


def sample_domain(
    domain: str,
    n: int = 500,
    *,
    seed: int = 0,
    window: int = 5000,
) -> list[dict]:
    """Take `window` streamed examples, shuffle with `seed`, return up to `n`.

    Sampling from a bounded window rather than the whole split keeps memory flat
    and is reproducible. The window is logged in the trace meta.
    """
    from datasets import load_dataset

    out: list[dict] = []
    per_source = max(1, n // len(DOMAINS[domain]))
    for src in DOMAINS[domain]:
        ds = load_dataset(
            src.dataset,
            src.config,
            split=src.split,
            streaming=True,
        )
        taken = 0
        seen = 0
        rows: list[dict] = []
        for ex in ds:
            seen += 1
            if seen > window:
                break
            try:
                if not _matches(ex, src):
                    continue
                prompt = extract_prompt(ex, src)
            except Exception:
                continue
            rows.append({"prompt": prompt, "source": src.name})
            if len(rows) >= per_source * 4:
                break
        random.Random(seed).shuffle(rows)
        for row in rows[:per_source]:
            out.append(
                {
                    "domain": domain,
                    "sample_id": len(out),
                    "prompt": row["prompt"],
                    "source": row["source"],
                    "seed": seed,
                }
            )
            taken += 1
        print(f"  {src.name}: {seen} seen, {taken} kept")
    return out


def dump(domain: str, out_path: str | Path, n: int = 500, seed: int = 0, window: int = 5000) -> int:
    rows = sample_domain(domain, n, seed=seed, window=window)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} {domain} prompts to {p}")
    return len(rows)


def inspect() -> None:
    from datasets import load_dataset

    for domain, sources in DOMAINS.items():
        for src in sources:
            print(f"\n== {domain} / {src.name}: {src.dataset} [{src.config}] {src.split}")
            try:
                ds = load_dataset(src.dataset, src.config, split=src.split, streaming=True)
                ex = next(iter(ds))
                for k, v in ex.items():
                    s = repr(v)
                    print(f"   {k:18s} {type(v).__name__:10s} {s[:120]}")
                if src.language is not None:
                    from collections import Counter

                    langs, matched, seen = Counter(), 0, 0
                    for row in ds:
                        seen += 1
                        code = str(row.get("language_code", row.get("language", "?")))
                        langs[code] += 1
                        if _matches(row, src):
                            matched += 1
                        if seen >= 2000:
                            break
                    print(f"   language scan: {seen} rows, {matched} match {src.language!r}")
                    print(f"   top languages: {langs.most_common(8)}")
            except Exception as e:
                print(f"   FAILED: {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--domain", choices=sorted(DOMAINS), default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=5000)
    args = ap.parse_args()

    if args.inspect:
        inspect()
        return 0
    if not args.domain or not args.out:
        ap.error("--domain and --out are required unless --inspect")
    dump(args.domain, args.out, n=args.n, seed=args.seed, window=args.window)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
