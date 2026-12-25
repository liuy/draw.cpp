#!/usr/bin/env python3
"""Alignment/acceptance comparison: rel err between safetensors, or PSNR/SSIM between PNGs.

    compare.py --ref tests/fixtures/large/baseline.png --got out.png --ssim 0.95
    compare.py --ref tests/fixtures/large/te.safetensors --got out/te.safetensors --rel 1e-3
    compare.py --ref a.safetensors --got b.safetensors --keys context_pos,context_neg

Exit code 0 = PASS. Run with the ComfyUI venv (needs torch, safetensors, PIL).
"""
import argparse
import sys

import numpy as np
import torch
from safetensors.torch import load_file


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over the RGB channels, 11x11 gaussian window sigma 1.5, L = 1."""
    x = torch.from_numpy(a).float().mean(dim=-1)[None, None]  # HW
    y = torch.from_numpy(b).float().mean(dim=-1)[None, None]
    coords = torch.arange(11, dtype=torch.float32) - 5
    g = torch.exp(-(coords**2) / (2 * 1.5**2))
    window = (g[:, None] @ g[None, :] / (g @ g)).clamp_min(1e-9)[None, None]

    def stats(v):
        mu = torch.nn.functional.conv2d(v, window)
        mu_sq = mu * mu
        var = torch.nn.functional.conv2d(v * v, window) - mu_sq
        return mu, var

    mux, varx = stats(x)
    muy, vary = stats(y)
    covar = torch.nn.functional.conv2d(x * y, window) - mux * muy
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2 * mux * muy + c1) * (2 * covar + c2)) / ((mux * mux + muy * muy + c1) * (varx + vary + c2))
    return ssim_map.mean().item()


def load_png(path):
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--got", required=True)
    ap.add_argument("--ssim", type=float, help="required SSIM lower bound")
    ap.add_argument("--psnr", type=float, help="required PSNR lower bound (dB)")
    ap.add_argument("--rel", type=float, help="required max rel err upper bound")
    ap.add_argument("--keys", help="comma list; default: the ref's common keys")
    args = ap.parse_args()

    if args.ref.endswith(".png") or args.got.endswith(".png"):
        ref, got = load_png(args.ref), load_png(args.got)
        if ref.shape != got.shape:
            print(f"FAIL: shape {ref.shape} vs {got.shape}")
            return 1
        mse = float(((ref - got) ** 2).mean())
        psnr = 100.0 if mse == 0 else 10 * np.log10(1.0 / mse)
        s = ssim(ref, got)
        print(f"PSNR {psnr:.2f} dB   SSIM {s:.4f}")
        ok = True
        if args.ssim is not None:
            ok &= s >= args.ssim
            print(f"SSIM >= {args.ssim}: {'PASS' if s >= args.ssim else 'FAIL'}")
        if args.psnr is not None:
            ok &= psnr >= args.psnr
            print(f"PSNR >= {args.psnr}: {'PASS' if psnr >= args.psnr else 'FAIL'}")
        return 0 if ok else 1

    ref = load_file(args.ref)
    got = load_file(args.got)
    keys = args.keys.split(",") if args.keys else [k for k in ref if k in got]
    ok = True
    for k in keys:
        if k not in ref or k not in got:
            print(f"SKIP {k} (missing on one side)")
            continue
        a, b = ref[k].float(), got[k].float()
        if a.shape != b.shape:
            print(f"FAIL {k}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            ok = False
            continue
        rel = ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()
        print(f"{k}: max rel err {rel:.3e}")
        if args.rel is not None:
            ok &= rel <= args.rel
    if args.rel is not None:
        print(f"rel err <= {args.rel}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
