#!/usr/bin/env python
"""What can this box actually run? Prints the local envelope, then tries the
toy configs used for rehearsal. No downloads, no big allocations.

Run: PYTHONPATH=src .venv/bin/python scripts/probe_local.py
"""

from __future__ import annotations

import platform
import sys

import torch


def gb(n: float) -> float:
    return n / 2**30


def main() -> None:
    print("== host")
    print(f"python      {sys.version.split()[0]}  ({platform.platform()})")
    print(f"torch       {torch.__version__}  cuda {torch.version.cuda}")
    print(f"cuda avail  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"gpu         {p.name}  {gb(p.total_memory):.1f} GiB  sm_{p.major}{p.minor}")
        free, total = torch.cuda.mem_get_info()
        print(f"vram free   {gb(free):.1f} / {gb(total):.1f} GiB")
    try:
        import psutil

        vm = psutil.virtual_memory()
        print(f"ram         {gb(vm.available):.1f} available / {gb(vm.total):.1f} GiB")
    except Exception:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith(("MemTotal", "MemAvailable")):
                    print(f"ram         {line.strip()}")

    print("\n== transformers classes")
    import transformers

    print(f"transformers {transformers.__version__}")
    names = [
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeTextConfig",
        "Qwen3_5MoeVisionConfig",
    ]
    for n in names:
        print(f"  {n:42s} {'yes' if hasattr(transformers, n) else 'NO'}")

    print("\n== toy text model")
    from moe_ep.toy import tiny_config

    cfg = tiny_config()
    from transformers import Qwen3_5MoeForCausalLM

    m = Qwen3_5MoeForCausalLM(cfg)
    n = sum(p.numel() for p in m.parameters())
    print(f"params      {n/1e6:.2f}M   bf16 ~{gb(n*2):.2f} GiB")
    del m

    print("\n== toy vision model (if the config exists)")
    try:
        import transformers as tf

        from transformers import Qwen3_5MoeForConditionalGeneration

        vcfg = tf.Qwen3_5MoeVisionConfig(
            depth=1,
            hidden_size=32,
            num_heads=2,
            intermediate_size=64,
            out_hidden_size=64,
            num_position_embeddings=64,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            in_channels=3,
        )
        top = tf.Qwen3_5MoeConfig(
            text_config=cfg.to_dict(),
            vision_config=vcfg.to_dict(),
            image_token_id=120,
            video_token_id=121,
            vision_start_token_id=122,
            vision_end_token_id=123,
        )
        m = Qwen3_5MoeForConditionalGeneration(top)
        n = sum(p.numel() for p in m.parameters())
        print(f"params      {n/1e6:.2f}M   bf16 ~{gb(n*2):.2f} GiB")
        print(f"top-level   {type(top).__name__}")
        del m
    except Exception as e:
        print(f"cannot build toy VLM: {type(e).__name__}: {e}")

    print("\n== fits?")
    print("real 3.6 FP8 (34.9 GB)   no")
    print("real 3.6 bf16 (70 GB)    no")
    print("OLMoE-1B-7B bf16 (14 GB) no; 4-bit (~4 GB) maybe, needs bitsandbytes")
    print("0.5-0.6B generator bf16  yes (~1.2 GB)")
    print("toy MoE                 yes")


if __name__ == "__main__":
    main()
