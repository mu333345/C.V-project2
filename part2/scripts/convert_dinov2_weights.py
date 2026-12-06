#!/usr/bin/env python3
"""Convert the HuggingFace `facebook/dinov2-small` checkpoint to the original
DINOv2 torch.hub state_dict so that `torch.hub.load(..., "dinov2_vits14")` can
find it locally.

Why this exists: the course GPU server cannot reach dl.fbaipublicfiles.com (the
URL the official hub entry downloads from), but hf-mirror.com works.  The HF
checkpoint is the same network with different parameter names, plus the attention
projections are split into query/key/value while the original code uses one fused
`attn.qkv` matrix.

    python convert_dinov2_weights.py --src dv2s.safetensors \
                                     --dst ~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch


def convert(hf_state: dict) -> dict:
    """HF Dinov2Model state_dict -> original DINOv2 ViT state_dict."""
    out: dict[str, torch.Tensor] = {}

    # stem
    out["cls_token"] = hf_state["embeddings.cls_token"]
    # this build of the model keeps mask_token as (1, C)
    out["mask_token"] = hf_state["embeddings.mask_token"].reshape(1, -1)
    out["pos_embed"] = hf_state["embeddings.position_embeddings"]
    out["patch_embed.proj.weight"] = hf_state["embeddings.patch_embeddings.projection.weight"]
    out["patch_embed.proj.bias"] = hf_state["embeddings.patch_embeddings.projection.bias"]

    # final norm
    out["norm.weight"] = hf_state["layernorm.weight"]
    out["norm.bias"] = hf_state["layernorm.bias"]

    layers = sorted({int(m.group(1)) for k in hf_state
                     if (m := re.match(r"encoder\.layer\.(\d+)\.", k))})
    for i in layers:
        p = f"encoder.layer.{i}."
        q = f"blocks.{i}."

        out[q + "norm1.weight"] = hf_state[p + "norm1.weight"]
        out[q + "norm1.bias"] = hf_state[p + "norm1.bias"]
        out[q + "norm2.weight"] = hf_state[p + "norm2.weight"]
        out[q + "norm2.bias"] = hf_state[p + "norm2.bias"]

        # fused qkv in the order the original forward expects: [q, k, v]
        qkv_w = torch.cat([hf_state[p + f"attention.attention.{n}.weight"]
                           for n in ("query", "key", "value")], dim=0)
        qkv_b = torch.cat([hf_state[p + f"attention.attention.{n}.bias"]
                           for n in ("query", "key", "value")], dim=0)
        out[q + "attn.qkv.weight"] = qkv_w
        out[q + "attn.qkv.bias"] = qkv_b
        out[q + "attn.proj.weight"] = hf_state[p + "attention.output.dense.weight"]
        out[q + "attn.proj.bias"] = hf_state[p + "attention.output.dense.bias"]

        # layer scale: HF stores it with a trailing unit dim
        out[q + "ls1.gamma"] = hf_state[p + "layer_scale1.lambda1"].reshape(-1)
        out[q + "ls2.gamma"] = hf_state[p + "layer_scale2.lambda1"].reshape(-1)

        out[q + "mlp.fc1.weight"] = hf_state[p + "mlp.fc1.weight"]
        out[q + "mlp.fc1.bias"] = hf_state[p + "mlp.fc1.bias"]
        out[q + "mlp.fc2.weight"] = hf_state[p + "mlp.fc2.weight"]
        out[q + "mlp.fc2.bias"] = hf_state[p + "mlp.fc2.bias"]

    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    args = ap.parse_args()

    suffix = args.src.suffix.lower()
    if suffix in (".safetensors",):
        from safetensors.torch import load_file
        sd = load_file(str(args.src))
    else:
        sd = torch.load(args.src, map_location="cpu", weights_only=True)

    out = convert(sd)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.dst)

    n_layers = len({k.split(".")[1] for k in out if k.startswith("blocks.")})
    print(f"converted {len(sd)} HF tensors -> {len(out)} DINOv2 tensors "
          f"({n_layers} blocks) -> {args.dst}")
    print(f"  pos_embed {tuple(out['pos_embed'].shape)}, "
          f"qkv {tuple(out['blocks.0.attn.qkv.weight'].shape)}")


if __name__ == "__main__":
    main()
