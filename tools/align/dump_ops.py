#!/usr/bin/env python3
"""Fixtures for the shared math primitives, from the same functions ComfyUI calls.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_ops.py

The eager implementations are imported directly rather than through the registry, so
no fused CUDA kernel can be picked instead of the plain ATen chain draw.cpp reproduces.
Sizes are deliberately small; the real sequence lengths come with the DiT fixture.
"""
import json
import math
import os
import sys

import torch
from safetensors.torch import load_file, save_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "ops.safetensors")
META = os.path.join(ROOT, "tests", "fixtures", "ops_meta.json")

N = 16
HEADS = 4
HEAD_DIM = 128
D_MODEL = 512


def main():
    sys.path.insert(0, os.getcwd())
    from comfy_kitchen.backends.eager.adaln import adaln
    from comfy_kitchen.backends.eager.rope import rms_rope as eager_rms_rope
    from comfy.ldm.flux.layers import EmbedND, timestep_embedding
    try:
        from comfy.ldm.qwen_image21.model import ZeroCenteredRMSNorm
    except ImportError:
        ZeroCenteredRMSNorm = None  # the live tree moved it; the keys ride the merge
    from comfy.ldm.wan.vae import RMS_norm as VaeRMSNorm

    torch.manual_seed(4321)
    # Merge base: the sections below re-dump from the same seeded draws (bit
    # stable); keys whose upstream module drifted out of the live ComfyUI tree
    # keep their previously minted values.
    out = {}
    if os.path.exists(OUT):
        out.update(load_file(OUT))
    meta = {"N": N, "heads": HEADS, "head_dim": HEAD_DIM, "d_model": D_MODEL}

    # timestep_embedding: flux layers.py:29-48, fed the sigma tensor directly.
    t = torch.tensor([1.0, 0.9795287847518921, 0.0], dtype=torch.float32)
    out["t"] = t.clone()
    out["timestep_emb"] = timestep_embedding(t, 256).clone()
    if torch.cuda.is_available():
        out["timestep_emb_cuda"] = timestep_embedding(t.cuda(), 256).cpu()
    if torch.cuda.is_available():
        out["timestep_emb_cuda"] = timestep_embedding(t.cuda(), 256).cpu()

    # EmbedND: flux layers.py:12-26 + math.py:17-29, the DiT's 3-axis rope.
    ids = torch.stack([
        torch.arange(N, dtype=torch.float32),
        torch.arange(N, dtype=torch.float32) - N // 2,
        (torch.arange(N, dtype=torch.float32) - N // 2) * 0.5,
    ], dim=-1).unsqueeze(0)
    out["ids"] = ids.clone()
    emb = EmbedND(dim=HEAD_DIM, theta=10000, axes_dim=[16, 56, 56])(ids)
    out["embed_nd"] = emb.clone()
    meta["embed_nd_shape"] = list(emb.shape)

    # rms_rope: comfy_kitchen eager rope, the DiT attention's fused q/k norm + rope.
    q = torch.randn(1, HEADS, N, HEAD_DIM, dtype=torch.bfloat16)
    k = torch.randn(1, HEADS, N, HEAD_DIM, dtype=torch.bfloat16)
    pe = torch.randn(1, 1, N, HEAD_DIM // 2, 2, 2, dtype=torch.float32)
    qs = torch.randn(HEAD_DIM, dtype=torch.bfloat16)
    ks = torch.randn(HEAD_DIM, dtype=torch.bfloat16)
    out["q"], out["k"], out["pe"], out["q_scale"], out["k_scale"] = q, k, pe, qs, ks
    q_out, k_out = eager_rms_rope(q, k, pe, qs, ks, 1e-6)
    out["rms_rope_q"], out["rms_rope_k"] = q_out, k_out


    # The same on CUDA, where the fp64 rope path and the bf16 kernels actually run.
    if torch.cuda.is_available():
        qc, kc, pec = q.cuda(), k.cuda(), pe.cuda()
        qoc, koc = eager_rms_rope(qc, kc, pec, qs.cuda(), ks.cuda(), 1e-6)
        out["rms_rope_q_cuda"], out["rms_rope_k_cuda"] = qoc.cpu(), koc.cpu()
        emb_c = EmbedND(dim=HEAD_DIM, theta=10000, axes_dim=[16, 56, 56])(ids.cuda())
        out["embed_nd_cuda"] = emb_c.cpu()
        meta["embed_nd_cpu_cuda_max_abs"] = float((emb - emb_c.cpu()).abs().max())

    # adaln: comfy_kitchen eager adaln.
    x = torch.randn(1, N, D_MODEL, dtype=torch.bfloat16)
    scale = torch.randn(1, 1, D_MODEL, dtype=torch.bfloat16)
    shift = torch.zeros(1, 1, D_MODEL, dtype=torch.bfloat16)
    out["adaln_x"], out["adaln_scale"], out["adaln_shift"] = x, scale, shift
    out["adaln"] = adaln(x, scale, shift, 1e-6)
    if torch.cuda.is_available():
        out["adaln_cuda"] = adaln(x.cuda(), scale.cuda(), shift.cuda(), 1e-6).cpu()
    if torch.cuda.is_available():
        out["adaln_cuda"] = adaln(x.cuda(), scale.cuda(), shift.cuda(), 1e-6).cpu()

    # ZeroCenteredRMSNorm: qwen_image21/model.py:18-25 (weight is stored as scale - 1).
    w = torch.randn(D_MODEL, dtype=torch.bfloat16)
    if ZeroCenteredRMSNorm is not None:
        zc = ZeroCenteredRMSNorm(D_MODEL, eps=1e-6)
        with torch.no_grad():
            zc.weight.copy_(w)
        out["zc_weight"] = w.clone()
        out["zc_x"] = x.clone()
        out["zc_out"] = zc(x)

    # VAE RMS_norm, both the images=True (4D) and images=False (5D) gamma shapes.
    xv = torch.randn(1, 64, 8, 8, dtype=torch.bfloat16)
    gamma4 = torch.randn(64, 1, 1, dtype=torch.bfloat16)
    rn4 = VaeRMSNorm(64, images=True)
    rn4.gamma = torch.nn.Parameter(gamma4)
    out["vae_x4"], out["vae_gamma4"], out["vae_out4"] = xv, gamma4, rn4(xv)

    xv5 = torch.randn(1, 64, 1, 8, 8, dtype=torch.bfloat16)
    gamma5 = torch.randn(64, 1, 1, 1, dtype=torch.bfloat16)
    rn5 = VaeRMSNorm(64, images=False)
    rn5.gamma = torch.nn.Parameter(gamma5)
    out["vae_x5"], out["vae_gamma5"], out["vae_out5"] = xv5, gamma5, rn5(xv5)
    meta["vae_scale"] = math.sqrt(64)

    for key, val in out.items():
        out[key] = val.contiguous()
    save_file(out, OUT, metadata={"format": "pt"})
    with open(META, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {OUT} ({len(out)} tensors)")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
