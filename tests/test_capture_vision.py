import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from moe_ep.capture_vision import capture_images


class FakeGate(nn.Module):
    def __init__(self, layer, num_experts=8, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.layer = layer

    def forward(self, hidden):
        scale = torch.arange(1, self.num_experts + 1, dtype=hidden.dtype, device=hidden.device)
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
    def __init__(self, n_layers=2):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = FakeInner(n_layers)
        self.emb = nn.Embedding(64, 2)

    def forward(self, input_ids=None, **kwargs):
        h = self.emb(input_ids)
        for layer in self.model.language_model.layers:
            layer.mlp.gate(h[0])
        return None


class FakeTokenizer:
    all_special_ids = [1, 2]


class FakeImageProcessor:
    merge_size = 2


class FakeProcessor:
    tokenizer = FakeTokenizer()
    image_processor = FakeImageProcessor()

    def __init__(self, n_image_tokens=4, grid=(1, 4, 4)):
        self.n_image_tokens = n_image_tokens
        self.grid = grid

    def apply_chat_template(self, messages, **kwargs):
        n_img = self.n_image_tokens
        ids = [1, 1, 1] + [9] * n_img + [2, 2, 2]
        mm = [0, 0, 0] + [1] * n_img + [0, 0, 0]
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            "mm_token_type_ids": torch.tensor([mm]),
            "image_grid_thw": torch.tensor([self.grid]),
            "pixel_values": torch.zeros((16, 1536)),
        }


def _item(tmp_path, image_id=7):
    p = tmp_path / "x.png"
    Image.new("RGB", (32, 32), (120, 120, 120)).save(p)
    return {"image_id": str(image_id), "path": str(p), "chart_type": "line", "question": "q"}


def test_capture_images_roundtrip(tmp_path):
    model, proc = FakeModel(), FakeProcessor()
    b = capture_images(model, proc, [_item(tmp_path)], log=lambda *_: None)
    n = len(b["tokens"])
    assert b["expert_ids"].shape == (n, 2, 2)
    assert b["gate_weights"].shape == (n, 2, 2)
    tm = b["token_meta"]
    assert tm.shape[0] == n
    assert (tm["modality"] == "image").sum() == 4
    assert (tm["modality"] == "text").sum() == 6
    assert set(tm.loc[tm["modality"] == "image", "image_id"]) == {7}
    assert set(tm.loc[tm["modality"] == "text", "image_id"]) == {-1}


def test_image_token_mismatch_raises(tmp_path):
    model = FakeModel()
    proc = FakeProcessor(n_image_tokens=4, grid=(1, 8, 8))  # expects 16
    with pytest.raises(RuntimeError, match="image token count"):
        capture_images(model, proc, [_item(tmp_path)], log=lambda *_: None)
