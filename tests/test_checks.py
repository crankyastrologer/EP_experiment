import torch

from moe_ep.checks import (
    capture_chunked,
    capture_full,
    chunked_invariance,
    determinism,
    no_hook_invariance,
)
from moe_ep.toy import tiny_config


def _toy_model():
    from transformers import Qwen3_5MoeForCausalLM

    torch.manual_seed(0)
    cfg = tiny_config()
    return cfg, Qwen3_5MoeForCausalLM(cfg).eval()


def test_toy_capture_shapes_and_determinism():
    cfg, model = _toy_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    full = capture_full(model, ids)
    assert full.shape == (24, cfg.num_hidden_layers, cfg.num_experts_per_tok)
    assert determinism(model, ids)["exact"]


def test_toy_chunked_matches_full():
    cfg, model = _toy_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 24))
    full = capture_full(model, ids)
    chunked = capture_chunked(model, ids, chunk_size=6)
    assert chunked.shape == full.shape
    assert (chunked == full).all()
    r = chunked_invariance(model, ids, chunk_size=6)
    assert r["exact_agreement"] == 1.0
    assert r["n_chunks"] == 4


def test_toy_no_hook_invariance():
    cfg, model = _toy_model()
    ids = torch.randint(0, cfg.vocab_size, (1, 16))
    r = no_hook_invariance(model, ids)
    assert r["exact"] is True
    assert r["max_abs_diff"] == 0.0
