import numpy as np
import pytest
import torch
from torch import nn

from moe_ep.capture_text import Sample, capture_samples, encode


class FakeGate(nn.Module):
    def __init__(self, layer: int, num_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.layer = layer

    def forward(self, hidden):
        # deterministic, layer- and token-dependent
        scale = torch.arange(1, self.num_experts + 1, device=hidden.device, dtype=hidden.dtype)
        logits = hidden[:, :1] * scale + self.layer
        vals, idx = torch.topk(logits, self.top_k, dim=1)
        return logits, torch.softmax(vals, dim=1), idx


class FakeMLP(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.gate = FakeGate(layer)


class FakeLayer(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.mlp = FakeMLP(layer)


class FakeInner(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.layers = nn.ModuleList([FakeLayer(i) for i in range(n)])


class FakeModel(nn.Module):
    """Named so gates match *.layers.<i>.mlp.gate."""

    def __init__(self, n_layers=2, vocab=256):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = FakeInner(n_layers)
        self.emb = nn.Embedding(vocab, 2)

    def forward(self, input_ids, use_cache=False):
        h = self.emb(input_ids)
        for layer in self.model.language_model.layers:
            layer.mlp.gate(h[0])
        return None


class FakeTokenizer:
    all_special_ids = [97, 98, 99]

    def _enc(self, text):
        return [1 + (ord(c) % 90) for c in text]

    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=False, **kwargs
    ):
        base = [97] + self._enc(messages[0]["content"]) + [98]
        if add_generation_prompt:
            return base + [99]
        return base + [99] + self._enc(messages[1]["content"]) + [98]


def test_encode_prefix_and_generated_boundary():
    tok = FakeTokenizer()
    s = Sample("chat", 0, "hello", "world")
    prompt_ids, full_ids = encode(tok, s)
    assert full_ids[: len(prompt_ids)].tolist() == prompt_ids.tolist()
    assert len(full_ids) == len(prompt_ids) + len("world") + 1  # + end token


def test_capture_shapes_and_flags():
    model, tok = FakeModel(), FakeTokenizer()
    samples = [Sample("chat", 0, "hello", "world"), Sample("math", 1, "1+1", "2")]
    b = capture_samples(model, tok, samples, keep_weights=True, log=lambda *_: None)

    n = len(b["tokens"])
    assert b["expert_ids"].shape == (n, 2, 2)
    assert b["gate_weights"].shape == (n, 2, 2)
    assert b["token_meta"].shape[0] == n
    assert b["layers"] == [0, 1]

    tm = b["token_meta"]
    assert tm["is_generated"].sum() == (5 + 1) + (1 + 1)
    assert tm["is_template"].any()
    assert (tm["modality"] == "text").all()
    assert tm["is_first"].sum() == 2
    # every generated token comes after the prompt in its sample
    for sid, g in tm.groupby("sample_id"):
        gen = g.loc[g["is_generated"], "pos"]
        if len(gen):
            assert gen.min() > g["pos"].min()


def test_all_skipped_raises():
    model, tok = FakeModel(), FakeTokenizer()
    with pytest.raises(RuntimeError):
        capture_samples(model, tok, [Sample("chat", 0, "x", "y")], max_len=1, log=lambda *_: None)


def test_prefix_mismatch_raises():
    class BadTok(FakeTokenizer):
        def apply_chat_template(
            self, messages, tokenize=True, add_generation_prompt=False, **kwargs
        ):
            return [1, 2, 3] if add_generation_prompt else [9, 9, 9]

    with pytest.raises(RuntimeError):
        encode(BadTok(), Sample("chat", 0, "hello", "world"))


def test_prompt_only_has_no_generated_tokens():
    model, tok = FakeModel(), FakeTokenizer()
    b = capture_samples(model, tok, [Sample("chat", 0, "hello", "")], log=lambda *_: None)
    assert b["token_meta"]["is_generated"].sum() == 0
    assert b["expert_ids"].shape[0] == len(b["tokens"])


def test_read_samples_allows_missing_response(tmp_path):
    import json
    from moe_ep.capture_text import read_samples

    p = tmp_path / "prompts.jsonl"
    p.write_text(json.dumps({"domain": "chat", "sample_id": 7, "prompt": "hi"}) + "\n")
    samples = read_samples(p)
    assert len(samples) == 1
    assert samples[0].response == ""
    assert samples[0].prompt_ids is None


def test_encode_uses_saved_prompt_and_response_ids():
    class ExplodingTok:
        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("should not re-template when ids are stored")

    s = Sample("chat", 0, "hi", "there", prompt_ids=[10, 11], response_ids=[20, 21, 22])
    p, full = encode(ExplodingTok(), s)
    assert p.tolist() == [10, 11]
    assert full.tolist() == [10, 11, 20, 21, 22]


def test_hooks_accept_bf16_rounding_and_exclude_mtp():
    from moe_ep.hooks import RouterCapture, find_gate_modules

    class Bf16Gate(nn.Module):
        def __init__(self, top_k=8, num_experts=256):
            super().__init__()
            self.top_k = top_k
            self.num_experts = num_experts

        def forward(self, hidden):
            torch.manual_seed(0)
            logits = torch.randn(hidden.shape[0], self.num_experts, dtype=torch.bfloat16)
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            vals, idx = torch.topk(probs, self.top_k, dim=-1)
            vals = (vals / vals.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
            return logits, vals, idx

    class MtpModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([nn.Module()])
            self.model.language_model.layers[0].mlp = nn.Module()
            self.model.language_model.layers[0].mlp.gate = Bf16Gate()
            # MTP layer that must be ignored
            self.mtp = nn.Module()
            self.mtp.layers = nn.ModuleList([nn.Module()])
            self.mtp.layers[0].mlp = nn.Module()
            self.mtp.layers[0].mlp.gate = Bf16Gate()

        def forward(self, x):
            self.model.language_model.layers[0].mlp.gate(x)
            self.mtp.layers[0].mlp.gate(x)

    m = MtpModel()
    assert list(find_gate_modules(m)) == [0]
    with RouterCapture(m, keep_weights=True) as cap:
        m(torch.zeros(200, 4))
    c = cap.take()
    assert c.expert_ids.shape == (200, 1, 8)


def test_hooks_reject_expert_id_overflow():
    from moe_ep.hooks import RouterCapture

    class BigIdGate(nn.Module):
        top_k = 2
        num_experts = 300

        def forward(self, hidden):
            idx = torch.tensor([[0, 260]], dtype=torch.long)
            w = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
            return w, w, idx

    m = nn.Module()
    m.layers = nn.ModuleList([nn.Module()])
    m.layers[0].mlp = nn.Module()
    m.layers[0].mlp.gate = BigIdGate()

    with RouterCapture(m, keep_weights=False) as cap:
        m.layers[0].mlp.gate(torch.zeros(1, 2))
        with pytest.raises(ValueError, match="uint8 range"):
            cap.take()
