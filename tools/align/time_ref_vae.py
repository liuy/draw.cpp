#!/usr/bin/env python3
"""Times the reference comfy VAE decode on this GPU (the honest baseline for
the P0 vae regression account): flux2-vae decoding the flux3 t2i latent
(1, 32, 64, 64) fp16 -> 1024x1024, in-process, cuda-event timed, 3 runs.

    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/time_ref_vae.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env
import comfy.sd
import comfy.utils

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    vae_path = os.path.join(os.getcwd(), "models", "vae", "flux2-vae.safetensors")
    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    latent = torch.randn(1, 128, 64, 64, dtype=torch.float16, device="cuda")  # patchified 2x2 -> 1024
    # warmup (cudnn plan builds, allocator growth)
    img = vae.decode(latent)
    torch.cuda.synchronize()
    print("decoded", tuple(img.shape), img.dtype)
    del img
    torch.cuda.empty_cache()
    for i in range(3):
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        img = vae.decode(latent)
        stop.record()
        torch.cuda.synchronize()
        print(f"decode run {i}: {start.elapsed_time(stop):.0f} ms")
        del img
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
