"""Capture MoE router decisions from a HuggingFace model with forward hooks.

The gate module for Qwen3.5-MoE is `<...>.layers.<i>.mlp.gate`
(class Qwen3_5MoeTopKRouter). Its forward returns:

    (router_logits, router_scores, router_indices)

`router_scores` are the top-k softmax weights renormalised to sum to 1 per
token; `router_indices` are the chosen expert ids, shape [tokens, top_k].

We hook the module and keep `router_indices` (always) and `router_scores`
(optional). The hook never modifies the forward pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

_GATE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate$")


@dataclass
class Captured:
    """One forward pass worth of routing, layers aligned."""

    expert_ids: torch.Tensor  # [T, L, K] uint8, CPU
    gate_weights: torch.Tensor | None  # [T, L, K] float16, CPU, or None
    layers: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.expert_ids.shape[0])


def find_gate_modules(model: torch.nn.Module) -> dict[int, torch.nn.Module]:
    """Map layer index -> gate module, for any wrapper depth."""
    gates: dict[int, torch.nn.Module] = {}
    for name, mod in model.named_modules():
        if "mtp" in name.split("."):
            continue
        m = _GATE_RE.search(name)
        if m and hasattr(mod, "top_k") and hasattr(mod, "num_experts"):
            layer = int(m.group(1))
            if layer in gates:
                raise RuntimeError(f"duplicate gate for layer {layer}: {name}")
            gates[layer] = mod
    if not gates:
        raise RuntimeError(
            "no MoE gates found; expected modules matching *.layers.<i>.mlp.gate "
            "with top_k/num_experts attributes"
        )
    return dict(sorted(gates.items()))


class RouterCapture:
    """Context manager. Use one instance; call reset() between samples.

        with RouterCapture(model) as cap:
            for batch in loader:
                model(batch)              # hooks record
                c = cap.take()            # [T, L, K], then cleared
    """

    def __init__(self, model: torch.nn.Module, keep_weights: bool = False):
        self.model = model
        self.keep_weights = keep_weights
        self._gates = find_gate_modules(model)
        self.layers = list(self._gates)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._ids: dict[int, list[torch.Tensor]] = {}
        self._w: dict[int, list[torch.Tensor]] = {}

    # -- lifecycle ---------------------------------------------------------
    def __enter__(self) -> "RouterCapture":
        for layer, mod in self._gates.items():
            self._handles.append(mod.register_forward_hook(self._hook(layer)))
        self.reset()
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def reset(self) -> None:
        self._ids = {l: [] for l in self.layers}
        self._w = {l: [] for l in self.layers}

    # -- hook --------------------------------------------------------------
    def _hook(self, layer: int):
        def hook(module, args, output):
            if not isinstance(output, tuple) or len(output) < 3:
                raise RuntimeError(
                    f"gate layer {layer} returned {type(output)}; expected "
                    "(logits, scores, indices). Router API changed."
                )
            idx = output[-1]
            if idx.ndim != 2:
                raise RuntimeError(f"indices shape {tuple(idx.shape)}; expected [T, K]")
            # Stay on device: a blocking .cpu() here would drain the CUDA launch
            # queue once per layer (40x per sample). Keep int16 until take() so
            # out-of-range expert ids (>255) cannot silently wrap on uint8 cast.
            self._ids[layer].append(idx.detach().to(torch.int16))
            if self.keep_weights:
                self._w[layer].append(output[-2].detach())

        return hook

    # -- harvest -----------------------------------------------------------
    def take(self) -> Captured:
        per_layer = []
        per_layer_w = []
        counts = set()
        for layer in self.layers:
            parts = self._ids[layer]
            if not parts:
                raise RuntimeError(f"layer {layer} recorded no tokens")
            ids = torch.cat(parts, dim=0)
            counts.add(ids.shape[0])
            per_layer.append(ids)
            if self.keep_weights:
                per_layer_w.append(torch.cat(self._w[layer], dim=0))
        if len(counts) != 1:
            raise RuntimeError(f"layers disagree on token count: {sorted(counts)}")
        n = counts.pop()
        # [T, L, K] on device, then one host transfer for the whole sample.
        ids_raw = torch.stack(per_layer, dim=1).contiguous()
        weights = (
            torch.stack(per_layer_w, dim=1).to(torch.float16).contiguous()
            if self.keep_weights
            else None
        )
        if ids_raw.is_cuda:
            ids_raw = ids_raw.cpu()
        if weights is not None and weights.is_cuda:
            weights = weights.cpu()
        self.reset()
        if int(ids_raw.min()) < 0 or int(ids_raw.max()) > 255:
            raise ValueError(
                f"expert id out of uint8 range [0, 255]: "
                f"[{int(ids_raw.min())}, {int(ids_raw.max())}]"
            )
        ids = ids_raw.to(torch.uint8)
        out = Captured(expert_ids=ids, gate_weights=weights, layers=list(self.layers))
        validate(out)
        return out


def validate(c: Captured) -> None:
    if c.expert_ids.dtype != torch.uint8:
        raise ValueError(f"expert_ids dtype {c.expert_ids.dtype}")
    if c.expert_ids.ndim != 3:
        raise ValueError(f"expert_ids ndim {c.expert_ids.ndim}, want [T, L, K]")
    if c.gate_weights is not None:
        s = c.gate_weights.float().sum(dim=-1)
        # Qwen3.5/3.6 router casts top-k weights back to bf16 before returning,
        # where summing 8 values can deviate from 1.0 by up to ~0.005-0.015.
        bad = (s - 1.0).abs() > 2e-2
        if bool(bad.any()):
            raise ValueError(
                f"gate weights do not sum to 1: max err {float((s-1).abs().max()):.4f}"
            )
