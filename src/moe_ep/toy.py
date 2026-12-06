"""Local rehearsal: tiny Qwen3.5-MoE on the 4060, capture a trace, validate it."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .hooks import RouterCapture
from .trace_io import save_trace, validate_trace


def tiny_config():
    from transformers import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=128,
        layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_num_key_heads=2,
        linear_value_head_dim=16,
        linear_num_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        mlp_only_layers=[],
        tie_word_embeddings=False,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def main(out_root: str = "traces") -> int:
    torch.manual_seed(0)
    cfg = tiny_config()
    from transformers import Qwen3_5MoeForCausalLM

    model = Qwen3_5MoeForCausalLM(cfg).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    print(f"toy model on {dev}: {sum(p.numel() for p in model.parameters())/1e6:.2f}M params")

    ids = torch.randint(0, cfg.vocab_size, (2, 16), device=dev)
    t0 = time.perf_counter()
    with torch.no_grad(), RouterCapture(model, keep_weights=True) as cap:
        model(input_ids=ids)
    c = cap.take()
    dt = (time.perf_counter() - t0) * 1000

    n_tok = ids.numel()
    assert c.expert_ids.shape == (n_tok, 2, 2), c.expert_ids.shape
    print(f"captured {c.expert_ids.shape} in {dt:.1f} ms; layers={c.layers}")

    # same-token determinism: run again, sets must match exactly
    with torch.no_grad(), RouterCapture(model, keep_weights=True) as cap2:
        model(input_ids=ids)
    c2 = cap2.take()
    same = bool((c.expert_ids == c2.expert_ids).all())
    print(f"deterministic re-run: {same}")
    assert same

    run = Path(out_root) / f"toy-{int(time.time())}"
    tok_meta = pd.DataFrame(
        {
            "domain": "toy",
            "sample_id": np.repeat(np.arange(2), 16),
            "pos": np.tile(np.arange(16), 2),
            "token_id": ids.cpu().numpy().ravel(),
            "is_generated": False,
            "is_template": False,
        }
    )
    meta = {
        "run_id": run.name,
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"id": "toy-qwen3.5-moe", "revision": "random-init", "quant": "none"},
        "dataset": {"id": "random-ids", "n_samples": 2},
        "capture": {
            "engine": "transformers",
            "device": dev,
            "layers": 2,
            "top_k": 2,
            "num_experts": cfg.num_experts,
        },
        "counts": {"tokens": n_tok, "samples": 2},
        "notes": "rehearsal only; 2 layers, 8 experts, random weights",
    }
    save_trace(
        run,
        tokens=ids.cpu().numpy().ravel().astype(np.int32),
        expert_ids=c.expert_ids.numpy(),
        gate_weights=c.gate_weights.numpy(),
        token_meta=tok_meta,
        meta=meta,
        layers=c.layers,
    )
    print(f"wrote {run}")

    # structural validation (2 layers / 2 experts is expected for the toy)
    problems = validate_trace(run, exp_layers=2, exp_k=2)
    if problems:
        print("PROBLEMS:", *problems, sep="\n  ")
        return 1
    print("trace round-trip OK (toy: L=2, K=2)")
    print(json.dumps(json.loads((run / "meta.json").read_text())["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
