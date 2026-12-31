#!/usr/bin/env python3
"""Bitwise layer-by-layer diff of the TE bisect dumps: comfy-ref (DRAW_TE_DEBUG,
probe_te_layers.py) vs the C++ port (DRAW_TE_BISECT, `draw dump te`). The FIRST
diverging stage names the layer whose op chain to dissect; a green table means the
six-anchor TE leg is bitwise.

    ./venv214/bin/python tools/align/compare_te_layers.py /tmp/te_py /tmp/te_cpp
"""
import sys

import torch
from safetensors.torch import load_file


def rel(a, b):
    d = (a.float() - b.float()).abs().max().item()
    s = b.float().abs().max().item()
    return d, (d / s if s > 0 else d)


def main():
    py, cpp = sys.argv[1], sys.argv[2]
    stages = ["input", "ln1", "q_rope", "k_rope", "v", "attn_raw", "attn_proj",
              "attn_residual", "ln2", "gate", "up", "act", "mlp_out", "out"]
    first = True
    for i in range(36):
        tag = f"te_L{i:02d}."
        for s in stages:
            p, c = py + "/" + tag + s + ".safetensors", cpp + "/" + tag + s + ".safetensors"
            try:
                a = load_file(p)[tag + s]
                b = load_file(c)[tag + s]
            except Exception:
                continue
            if a.shape != b.shape:
                # attn_raw: the comfy hook dumps the SDPA output after its
                # transpose(1,2).reshape(1, S, H*D) fold (token-major), the C++
                # probe dumps the raw (1, H, S, D). Same bytes, different probe
                # shapes - fold the C++ side the same way before comparing.
                if a.dim() == 3 and b.dim() == 4 and a.dtype == b.dtype:
                    b = b.transpose(1, 2).reshape(a.shape)
                else:
                    print(f"{tag}{s}: SHAPE/DTYPE {tuple(a.shape)}/{a.dtype} vs "
                          f"{tuple(b.shape)}/{b.dtype}")
                    first = False
                    continue
            if a.dtype != b.dtype:
                print(f"{tag}{s}: SHAPE/DTYPE {tuple(a.shape)}/{a.dtype} vs "
                      f"{tuple(b.shape)}/{b.dtype}")
                first = False
                continue
            eq = torch.equal(a.cpu(), b.cpu())
            if not eq:
                d, r = rel(a.cpu(), b.cpu())
                bad = (a.cpu() != b.cpu()).sum().item()
                line = f"{tag}{s}: MISMATCH rel {r:.3g} max_abs {d:.3g} elems {bad}/{a.numel()}"
                if first:
                    print(line)
                else:
                    print(line, flush=True)
                first = False
    for f in ["mask", "position_ids", "rope"]:
        try:
            a = load_file(f"{py}/te.{f}.safetensors")
            b = load_file(f"{cpp}/te.{f}.safetensors")
        except Exception:
            continue
        for k in a:
            if k in b:
                eq = torch.equal(a[k].cpu(), b[k].cpu())
                print(f"te.{f}.{k}: {'OK' if eq else 'MISMATCH'}")


if __name__ == "__main__":
    sys.exit(main())
