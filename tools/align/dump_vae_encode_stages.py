#!/usr/bin/env python3
"""Dump the Qwen-Image-2.1 VAE *encode* path stage by stage (task #1347 isolation
experiment). Mirrors dump_vision.py's image prep so the input matches the img2img
workflow, then records every encoder module output (fp32 safetensors) plus the raw
strides of each capture -- conv kernel selection follows the input memory format, so
the strides are part of the result, not decoration.

--contig encodes the same input after .contiguous(): if that reproduces the C++ port
bitwise, the divergence is layout/kernel selection, not porting.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && CUDA_VISIBLE_DEVICES=0 ./venv214/bin/python \
        <repo>/tools/align/dump_vae_encode_stages.py --out /tmp/vaeenc/py.safetensors
"""
import argparse
import json
import os
import sys
import math
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REF_IMAGE = os.path.join(os.path.expanduser("~/apps/ComfyUI"), "input", "grey1024.png")


def load_reference():
    # dump_vision.py's exact prep: LoadImage semantics [1,H,W,3] 0-1, lanczos resize
    # to multiples of 32 (identity at 1024).
    import comfy.utils
    from PIL import Image
    import numpy as np
    img = np.array(Image.open(REF_IMAGE).convert("RGB")).astype(np.float32) / 255.0
    image = torch.from_numpy(img).unsqueeze(0)
    samples = image[:1].movedim(-1, 1)
    ratio = samples.shape[3] / samples.shape[2]
    width = round(math.sqrt(1024 * 1024 * ratio) / 32) * 32
    height = round(math.sqrt(1024 * 1024 / ratio) / 32) * 32
    width, height = max(32, width), max(32, height)
    if (width, height) == (samples.shape[3], samples.shape[2]):
        return image[:1]
    return comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/vaeenc/py.safetensors")
    ap.add_argument("--contig", action="store_true",
                    help="encode input.contiguous() instead of the workflow's channels_last view")
    args = ap.parse_args()
    device = comfy_env.setup()
    import comfy.sd  # noqa
    import comfy.utils  # noqa
    s = load_reference()
    vae_sd = comfy.utils.load_torch_file(comfy_env.VAE_PATH)
    vae = comfy.sd.VAE(sd=vae_sd)
    vae.first_stage_model = vae.first_stage_model.to(device).eval()

    records = {}
    strides = {}

    def capture(name, t):
        # Chunk/movedim outputs are views; storage needs NCHW packing, but the strides
        # must be recorded from the live tensor first -- they are the evidence here.
        t = t.detach()
        strides[name] = {"shape": list(t.shape), "stride": list(t.stride())}
        records[name] = t.float().cpu().clone().contiguous()

    def hook(name, module, inputs, output):
        if name in records:
            return  # encode+decode share modules? encoder only runs once here
        capture(name, output)

    fsm = vae.first_stage_model
    handles = []
    # Coarse stage boundaries: encoder.conv1, the five Down_ResidualBlocks, the three
    # middle children, the head conv, the whole encoder and WanVAE.conv1.
    coarse = [fsm.encoder.conv1] + list(fsm.encoder.downsamples) + \
        list(fsm.encoder.middle) + [fsm.encoder.head[2], fsm.encoder, fsm.conv1]
    names = ["encoder.conv1"] + [f"downsamples.{i}" for i in range(len(fsm.encoder.downsamples))] + \
        [f"middle.{i}" for i in range(3)] + ["encoder.head.2", "encoder", "conv1"]
    for m, n in zip(coarse, names):
        handles.append(m.register_forward_hook(lambda mod, i, o, n=n: hook(n, mod, i, o)))

    # Per-op granularity: every non-container leaf in the encoder, so the first
    # diverging stage can be drilled into without a second python run.
    from torch.nn.modules.container import Sequential
    from comfy.ldm.wan.vae import RMS_norm, CausalConv3d, AttentionBlock
    from comfy.ldm.wan.vae2_2 import ResidualBlock, Resample, AvgDown3D, Down_ResidualBlock
    leaf_types = (RMS_norm, torch.nn.SiLU, CausalConv3d, torch.nn.Conv2d,
                  ResidualBlock, Resample, AvgDown3D, Down_ResidualBlock, AttentionBlock)
    for full_name, m in fsm.named_modules():
        if not full_name.startswith("encoder") or isinstance(m, Sequential):
            continue
        if isinstance(m, leaf_types):
            handles.append(m.register_forward_hook(
                lambda mod, i, o, n=full_name: hook("op:" + n, mod, i, o)))

    # The exact tensor WanVAE.encode receives (post process_input, bf16, device) and mu.
    orig_encode = fsm.encode

    def traced_encode(x):
        capture("input", x)
        inner = x.contiguous() if args.contig else x
        strides["contig_applied"] = {"shape": [], "stride": list(inner.stride())}
        mu = orig_encode(inner)
        capture("mu", mu)
        return mu

    fsm.encode = traced_encode
    with torch.no_grad():
        ref_latent = vae.encode(s).cpu().float()
    fsm.encode = orig_encode

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    records["ref_latent"] = ref_latent.contiguous()
    save_file(records, args.out)
    meta = {"strides": strides, "contig": args.contig}
    with open(args.out.replace(".safetensors", "_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.out} ({len(records)} tensors)"
          + (" [contig]" if args.contig else " [channels_last workflow view]"))


if __name__ == "__main__":
    main()
