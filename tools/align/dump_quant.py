#!/usr/bin/env python3
"""Fixtures for the int8 convrot core, from comfy_kitchen's EAGER backend.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_quant.py

The eager backend is the reference on purpose: it is the plain ATen chain
(rotate -> row-quantize -> _int_mm -> rescale) that draw.cpp reproduces, with no
fused CUDA kernel in the way. Everything is generated on CPU with a fixed seed so
the fixture is bit-reproducible; the int8_linear case is also run on CUDA so the
padding path is covered.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "quant.safetensors")
META = os.path.join(ROOT, "tests", "fixtures", "quant_meta.json")

GROUP = 256
M, K, N = 100, 512, 256  # M is deliberately not a multiple of 32, to exercise padding


def main():
    sys.path.insert(0, os.getcwd())
    from comfy_kitchen.backends.eager import quantization as eq
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation, _rotate_weight

    torch.manual_seed(1234)

    out = {}
    meta = {"group": GROUP, "M": M, "K": K, "N": N}

    h = _build_hadamard(GROUP, device="cpu", dtype=torch.float32)
    out["hadamard_f32"] = h.clone()
    meta["hadamard_symmetric"] = bool(torch.equal(h, h.T))
    meta["hadamard_identity"] = bool(torch.equal(h @ h, torch.eye(GROUP)))

    x = torch.randn(M, K, dtype=torch.bfloat16)
    out["x_bf16"] = x.clone()
    x_rot = _rotate_activation(x, h.to(torch.bfloat16), GROUP)
    out["x_rot_bf16"] = x_rot.clone()

    q, s = eq.quantize_int8_rowwise(x_rot)
    out["q_int8"] = q.clone()
    out["row_scale_f32"] = s.clone()
    meta["q_min"] = int(q.min())
    meta["q_max"] = int(q.max())
    meta["scale_min"] = float(s.min())

    # A weight in the file's own layout: [N, K] int8 with a per-output-channel scale.
    w_orig = torch.randn(N, K, dtype=torch.bfloat16) / (K ** 0.5)
    w_q, w_scale = eq.quantize_int8_convrot_weight(w_orig, GROUP)
    out["w_int8"] = w_q.clone()
    out["w_scale_f32"] = w_scale.clone()
    out["w_orig_bf16"] = w_orig.clone()

    # dequantize_int8_convrot_weight: q*scale then rotate back with h.T, all fp32.
    w_deq = eq.dequantize_int8_convrot_weight(w_q, w_scale, GROUP)
    out["w_dequant_f32"] = w_deq.clone()
    meta["dequant_vs_orig_max_abs"] = float((w_deq - w_orig.float()).abs().max())

    # Embedding: gather rows, scale, un-rotate.
    vocab, dim = 64, 512
    e_q = torch.randint(-128, 127, (vocab, dim), dtype=torch.int8)
    e_scale = (e_q.float().abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-30)
    ids = torch.randint(0, vocab, (1, 12), dtype=torch.long)
    e_deq = eq.dequantize_int8_embedding(e_q, e_scale, ids, GROUP, 0)  # 0 = float32
    out["e_int8"] = e_q.clone()
    out["e_scale_f32"] = e_scale.clone()
    out["e_ids"] = ids.clone()
    out["e_dequant_f32"] = e_deq.clone()

    # int8_linear end to end, eager, on CPU and on CUDA.
    bias = None
    y_cpu = eq.int8_linear(x, w_q, w_scale, bias, out_dtype=torch.bfloat16,
                           convrot=True, convrot_groupsize=GROUP)
    out["y_cpu_bf16"] = y_cpu.clone()
    if torch.cuda.is_available():
        y_cuda = eq.int8_linear(x.cuda(), w_q.cuda(), w_scale.cuda(), bias,
                                out_dtype=torch.bfloat16, convrot=True,
                                convrot_groupsize=GROUP)
        out["y_cuda_bf16"] = y_cuda.cpu().clone()
        meta["cuda_cpu_max_abs"] = float((y_cpu.float() - y_cuda.cpu().float()).abs().max())

    # The swiglu-folded variant: input is [M, 2K] and the layer sees K columns.
    x2 = torch.randn(M, 2 * K, dtype=torch.bfloat16)
    out["x2_bf16"] = x2.clone()
    y_sw = eq.int8_linear(x2, w_q, w_scale, bias, out_dtype=torch.bfloat16,
                          convrot=True, convrot_groupsize=GROUP, input_act="swiglu")
    out["y_swiglu_bf16"] = y_sw.clone()

    # Padding rules, recorded straight from the reference helper.
    meta["pad_m"] = eq._round_up(max(M, 32), 32)
    meta["pad_k"] = ((K + 7) // 8) * 8
    meta["pad_n"] = eq._round_up(N, eq._int8_mm_n_alignment(torch.zeros(1)))
    meta["chunk_rows"] = max(1, min(M, 256 * 1024 * 1024 // (N * 4)))

    for k, v in out.items():
        out[k] = v.contiguous()
    save_file(out, OUT, metadata={"format": "pt"})
    with open(META, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {OUT} ({len(out)} tensors)")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
