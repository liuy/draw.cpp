#!/usr/bin/env python3
"""FLUX.2 VAE decode fixtures (Round B): the anchor latent decoded exactly the way the
klein workflow's VAEDecode node runs it, plus stage tensors for the C++ bisect. Run from
the ComfyUI-ref checkout with the venv214 python:

    cd ~/repos/ComfyUI-ref && CUDA_VISIBLE_DEVICES=0 \
        ~/apps/ComfyUI/venv214/bin/python /home/yliu/repos/draw.cpp/tools/align/dump_flux2_vae.py \
        [--trace-dir /tmp/flux2_vae_trace]

Exports, all under tests/fixtures/flux3/:
  vae_decode.safetensors  stage tensors: z16 (the fp16 latent comfy computes on), postq_in
                          (bn*unpatch z), postq (post_quant_conv out), conv_in, mid0, attn,
                          mid1, up.i.in/out per level, dec (fp16 decoder output), pixels
                          (fp32 CPU HWC), png_u8 (the exact uint8 array PIL encodes)
  vae_png_meta.json       the SaveImage tEXt prompt payload (json.dumps of the API graph)
Re-encodes the PNG through the exact nodes.py chain and checks md5 against the anchor, so
the fixture is only written when the reference reproduction is verified in-process.

An optional --trace-dir writes every strip-level op (F.conv2d, the kitchen group_norm
kernels, F.interpolate) as numbered .pt files: the C++ bisect drill-down.
"""
import argparse
import json
import os
import sys

import torch

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
OUT = os.path.join(ROOT, "tests", "fixtures", "flux3")
ANCHOR_PNG = "/home/yliu/repos/ComfyUI-ref/anchors/klein_ref_s7.png"
ANCHOR_LATENT = "/home/yliu/repos/ComfyUI-ref/anchors/klein_ref_s7.safetensors"
API = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anchor_api",
                   "klein_dev_t2i_api_s7.json")

import comfy.quant_ops  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402


def md5(data):
    import hashlib
    return hashlib.md5(data).hexdigest()


def main():
    global OUT, ANCHOR_PNG, ANCHOR_LATENT, API
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace-dir", default="")
    ap.add_argument("--trace-from", type=int, default=0,
                    help="only record strip ops from this index on; the full 1024^2 decode "
                         "trace is ~20 GB, bisecting only needs the tail")
    ap.add_argument("--trace-to", type=int, default=0,
                    help="stop recording at this index (0 = no limit)")
    ap.add_argument("--anchor-png", default=ANCHOR_PNG)
    ap.add_argument("--anchor-latent", default=ANCHOR_LATENT)
    ap.add_argument("--api", default=API,
                    help="the API graph json whose dumps is the anchor PNG's tEXt payload")
    ap.add_argument("--out", default=None,
                    help="fixture dir under tests/ (default: fixtures/flux3)")
    args = ap.parse_args()
    OUT = os.path.join(ROOT, "tests", args.out or "fixtures", "flux3")
    ANCHOR_PNG = os.path.expanduser(args.anchor_png)
    ANCHOR_LATENT = os.path.expanduser(args.anchor_latent)
    API = args.api

    device = torch.device("cuda:0")

    # The strip-level tracer: comfy's fused VAE path routes every conv through
    # F.conv2d and every norm through the kitchen kernels; wrapping them records the
    # exact per-strip bit-level yardsticks without touching comfy's source.
    trace = []
    if args.trace_dir:
        os.makedirs(args.trace_dir, exist_ok=True)
        ck = comfy.quant_ops.ck
        import torch.nn.functional as F
        orig_conv2d = F.conv2d
        orig_gn = ck.group_norm_silu_pad3d
        orig_stats = ck.group_norm_stats3d
        orig_interp = F.interpolate

        def dump(name, tensors):
            idx = len(trace)
            trace.append(name)
            if idx < args.trace_from or (args.trace_to and idx >= args.trace_to):
                return
            torch.save({k: v.detach() for k, v in tensors.items() if isinstance(v, torch.Tensor)},
                       os.path.join(args.trace_dir, f"{idx:03d}_{name}.pt"))

        def conv2d(*a, **kw):
            out = orig_conv2d(*a, **kw)
            dump("conv2d", {"in": a[0], "w": a[1], "out": out})
            return out

        def gn(x, weight=None, bias=None, num_groups=32, eps=1e-6, pad=(0, 0, 0, 0, 0),
               silu=True, zero_pad=False, out=None, stats=None):
            o = orig_gn(x, weight, bias, num_groups, eps, pad, silu, zero_pad, out, stats)
            dump("gn_pad3d", {"in": x, "w": weight, "stats": stats, "out": o})
            return o

        def stats3d(x, num_groups=32, eps=1e-6):
            o = orig_stats(x, num_groups, eps)
            dump("gn_stats", {"in": x, "out": o})
            return o

        def interpolate(x, size=None, scale_factor=None, mode=None, **kw):
            o = orig_interp(x, size=size, scale_factor=scale_factor, mode=mode, **kw)
            dump("interp", {"in": x, "out": o})
            return o

        F.conv2d = conv2d
        ck.group_norm_silu_pad3d = gn
        ck.group_norm_stats3d = stats3d
        F.interpolate = interpolate

    vae_path = os.path.join(os.getcwd(), "models", "vae", "flux2-vae.safetensors")
    sd, metadata = comfy.utils.load_torch_file(vae_path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    print("vae_dtype:", vae.vae_dtype, "upscale:", vae.upscale_ratio,
          "latent_channels:", vae.latent_channels)
    from comfy.ldm.modules.diffusionmodules.model import fused_norm_served
    print("fused_norm_served(fp16):", fused_norm_served(device, torch.float16))
    assert vae.vae_dtype == torch.float16, "the anchor ran fp16; a dtype change moves every bit"
    assert fused_norm_served(device, torch.float16), "fused path off; the C++ port follows the eager path instead"

    fsm = vae.first_stage_model
    stages = {}

    def pre_hook(name):
        def hook(module, *args):
            tensors = args[-1] if len(args) > 1 else args[0]
            if isinstance(tensors, (tuple, list)):
                tensors = tensors[0]
            stages[name] = tensors.detach().clone()
        return hook

    fsm.register_forward_pre_hook(pre_hook("z16"))              # AutoencoderKL input
    fsm.post_quant_conv.register_forward_pre_hook(pre_hook("postq_in"))   # bn+unpatch z
    fsm.decoder.register_forward_pre_hook(pre_hook("postq"))    # post_quant_conv output
    fsm.decoder.conv_in.register_forward_pre_hook(pre_hook("conv_in_in"))
    fsm.decoder.conv_in.register_forward_hook(pre_hook("conv_in"))
    fsm.decoder.mid.block_1.register_forward_hook(pre_hook("mid0"))
    fsm.decoder.mid.attn_1.register_forward_hook(pre_hook("attn"))
    fsm.decoder.mid.block_2.register_forward_hook(pre_hook("mid1"))
    for i_level, level in enumerate(fsm.decoder.up):
        # forward_fused never calls the level module itself: block.0's input is the
        # level input, the last upsample (or block.2 on level 0) output is the level output.
        level.block[0].register_forward_pre_hook(pre_hook(f"up{i_level}_in"))
        if getattr(level, "upsample", None) is not None:
            level.upsample.register_forward_hook(pre_hook(f"up{i_level}_out"))
        else:
            level.block[-1].register_forward_hook(pre_hook(f"up{i_level}_out"))
    fsm.decoder.register_forward_hook(pre_hook("dec"))

    latent = load_file(ANCHOR_LATENT)["latent_tensor"].float()
    # decode() is a plain method, not a module call, so its input needs manual capture:
    # this is exactly the cast sd.py:1442 feeds in.
    stages["z16"] = latent.to(device=device, dtype=vae.vae_dtype)
    print("latent:", tuple(latent.shape), latent.dtype)
    images = vae.decode(latent)
    print("images:", tuple(images.shape), images.dtype, images.device)

    # SaveImage (nodes.py:1710-1712), exactly: 255. * image, clip, truncate.
    import numpy as np
    from PIL import Image
    i = 255. * images[0].detach().cpu().numpy()
    u8 = np.clip(i, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8)
    import io
    buf = io.BytesIO()
    # The chunk rides the anchor PNG itself, not a re-serialized API graph: the
    # reduced-step anchors carry their own graph (steps + _fast2 prefixes) and the
    # gate is byte equality with the anchor file, so the anchor's own tEXt payload
    # is the only source that pairs with every anchor variant.
    prompt_meta = Image.open(ANCHOR_PNG).text["prompt"]
    from PIL import PngImagePlugin
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", prompt_meta)
    img.save(buf, format="PNG", pnginfo=meta, compress_level=4)
    png = buf.getvalue()
    got = md5(png)
    anchor_md5 = md5(open(ANCHOR_PNG, "rb").read())
    print("png md5:", got, "anchor:", anchor_md5, "match:", got == anchor_md5)
    if got != anchor_md5:
        print("first divergence: the reference itself moved; NOT writing fixtures")
        return 1

    stages["pixels"] = images.detach().cpu().contiguous()
    stages["png_u8"] = torch.from_numpy(u8)
    out_tensors = {}
    for k, v in stages.items():
        out_tensors[k] = v.cpu().contiguous().clone()
    save_file(out_tensors, os.path.join(OUT, "vae_decode.safetensors"),
              metadata={"format": "pt"})
    with open(os.path.join(OUT, "vae_png_meta.json"), "w") as f:
        json.dump({"prompt_text": prompt_meta, "anchor_md5": anchor_md5,
                   "png_bytes_len": len(png)}, f, indent=1)
    print("wrote", os.path.join(OUT, "vae_decode.safetensors"), len(stages), "stages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
