#!/usr/bin/env python3
"""FLUX.3 Klein i2i fixtures (Round B): the official i2i workflow's semantics with the
non-deterministic Prompt Upsampler bypassed (raw prompt, same bypass PHASE0 used for the
t2i anchor). Run from the ComfyUI-ref checkout with the venv214 python:

    cd ~/repos/ComfyUI-ref && CUDA_VISIBLE_DEVICES=0 \
        ~/apps/ComfyUI/venv214/bin/python /home/yliu/repos/draw.cpp/tools/align/dump_flux3_i2i.py

The reference chain (flux3_klein_int8_i2i.json, Image to image subgraph + Output size):
  LoadImage(toast 1776x1184) -> ImageScaleToTotalPixels("area", 4.0MP) [2508x1672]
  -> GetImageSize -> EmptyFlux2LatentImage(w, h) as the target
  -> ReferenceMultiLatent("resize", 1.0MP): lanczos to 1254x836, vae.encode -> reference_latents
  -> KSampler(seed 758781618552631, 16, cfg 1.0, euler, simple, denoise 1) -> VAEDecode.
Exports tests/fixtures/flux3/:
  i2i.safetensors   ref_area [1,2508,1672,3], ref_lanczos [1,1254,836,3], ref_latent_raw
                    (the vae.encode output), target latent dims, noise, latent_raw, pixels
  i2i_png.json      the anchor md5 + pixel count metadata
The anchor PNG (i2i_anchor.png) is frozen next to it; the C++ gate is byte equality.
"""
import json
import math
import os
import sys

import torch

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--steps", type=int, default=16,
                 help="anchor step count; a reduced count is a reduced-cost anchor (comfy "
                      "re-renders at the same seed/ref and the loop body is unchanged, so "
                      "the gate stays bit-level)")
_ap.add_argument("--out", default=None,
                 help="fixture dir name under tests/ (default: fixtures/flux3)")
_args = _ap.parse_args()
OUT = os.path.join(ROOT, "tests", _args.out or "fixtures", "flux3")
SEED = 758781618552631
STEPS = _args.steps
SHIFT = 2.772588722239781  # ln(16) = log(16.0) from the workflow's ComfyMathExpression
PROMPT = ("spread strawberry jam on the toast and add a few fresh blueberries on the plate")
NEG = ""
TOAST = "/home/yliu/.gbot/plugins/data/draw/models/workflows/klein_ref_toast.jpg"

import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.utils  # noqa: E402
import node_helpers  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from safetensors.torch import save_file  # noqa: E402


def save_png(image, path):
    """SaveImage's encoding (nodes.py:1710-1712): BCHW->HWC, 255*, clip, truncate."""
    import numpy as np
    from PIL import Image
    arr = 255.0 * image[0].detach().cpu().numpy()
    u8 = np.clip(arr, 0, 255).astype("uint8")
    Image.fromarray(u8).save(path, compress_level=4)
    return u8


def main():
    device = comfy.model_management.get_torch_device()
    root = "/home/yliu/.gbot/plugins/data/draw/models"
    te_path = os.path.join(root, "text_encoders/qwen3vl_4b_int8_convrot.safetensors")
    dit_path = os.path.join(root, "diffusion_models/flux3-image-klein-int8-convrot.safetensors")
    vae_path = os.path.join(root, "vae/flux2-vae.safetensors")

    # LoadImage's preprocessing: PIL RGB with EXIF transpose, [1, H, W, C] float 0-1.
    img = Image.open(TOAST)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    import numpy as np
    loadimage = torch.from_numpy(np.array(img).astype(np.float32) / 255.0).unsqueeze(0)
    print("loadimage:", tuple(loadimage.shape))

    # ImageScaleToTotalPixels (nodes_post_processing.py:251-257), upscale_method "area"
    # (the subgraph leaves it at the schema default), resolution_steps 1.
    samples = loadimage.movedim(-1, 1)
    total = 4.0 * 1024 * 1024
    scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
    width = round(samples.shape[3] * scale_by / 1) * 1
    height = round(samples.shape[2] * scale_by / 1) * 1
    print("target scaled:", width, height)
    ref_area = comfy.utils.common_upscale(samples, width, height, "area", "disabled")
    ref_area = ref_area.movedim(1, -1)  # [1, H, W, C]

    # ReferenceMultiLatent "resize" 1.0MP (nodes_edit_model.py:66-70): lanczos to
    # round(2508*0.5) x round(1672*0.5), then vae.encode (its exact entry).
    r_scale = math.sqrt(1.0 * 1024 * 1024 / (ref_area.shape[2] * ref_area.shape[1]))
    r_w = max(1, round(ref_area.shape[2] * r_scale))
    r_h = max(1, round(ref_area.shape[1] * r_scale))
    print("ref resized:", r_w, r_h)
    ref_lanczos = comfy.utils.common_upscale(ref_area.movedim(-1, 1), r_w, r_h, "lanczos",
                                             "disabled").movedim(1, -1)

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
    print("vae dtype:", vae.vae_dtype)
    # Encoder stage captures for the C++ bisect: forward hooks at the module boundaries.
    enc_stages = {}
    fsm = vae.first_stage_model
    enc = fsm.encoder

    def hook(name):
        def fn(module, *args):
            tensors = args[-1] if len(args) > 1 else args[0]
            if isinstance(tensors, (tuple, list)):
                tensors = tensors[0]
            enc_stages[name] = tensors.detach().clone()
        return fn

    enc.conv_in.register_forward_hook(hook("enc_conv_in"))
    for i, level in enumerate(enc.down):
        level.register_forward_hook(hook(f"enc_down{i}"))
        if getattr(level, "downsample", None) is not None:
            level.downsample.register_forward_hook(hook(f"enc_ds{i}"))
    enc.mid.block_1.register_forward_hook(hook("enc_mid0"))
    enc.mid.attn_1.register_forward_hook(hook("enc_attn"))
    enc.mid.block_2.register_forward_hook(hook("enc_mid1"))
    enc.register_forward_hook(hook("enc_out"))
    fsm.quant_conv.register_forward_hook(hook("quant_conv"))

    enc_stages["enc_in"] = (ref_lanczos.movedim(-1, 1) * 2.0 - 1.0).to(vae.vae_dtype)
    ref_latent_raw = vae.encode(ref_lanczos).detach().cpu().float()
    print("ref latent:", tuple(ref_latent_raw.shape))
    z, _ = fsm.regularization(enc_stages["quant_conv"])
    enc_stages["gauss"] = z
    b_, c_, ph_, pw_ = z.shape
    z = z.reshape(b_, c_, ph_ // 2, 2, pw_ // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b_, c_ * 4, ph_ // 2, pw_ // 2)
    enc_stages["patchify"] = z.contiguous()
    import torch.nn.functional as functional
    from comfy import model_management
    z = functional.batch_norm(z, model_management.cast_to(fsm.bn.running_mean, dtype=z.dtype, device=z.device),
                              model_management.cast_to(fsm.bn.running_var, dtype=z.dtype, device=z.device),
                              momentum=fsm.bn_momentum, eps=fsm.bn_eps)
    enc_stages["bn"] = z.contiguous()
    for k, v in enc_stages.items():
        enc_stages[k] = v.detach().cpu().contiguous()
    print("enc stages:", {k: tuple(v.shape) for k, v in enc_stages.items()})

    clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.FLUX3)
    tokens, conds = {}, {}
    for key, text in {"pos": PROMPT, "neg": NEG}.items():
        toks = clip.tokenize(text)
        conds[key] = clip.encode_from_tokens_scheduled(toks)
    pos_cond = node_helpers.conditioning_set_values(conds["pos"],
                                                    {"reference_latents": [ref_latent_raw.cuda()]},
                                                    append=True)
    neg_cond = conds["neg"]

    mp = comfy.sd.load_diffusion_model(dit_path)
    from comfy.model_sampling import CONST, ModelSamplingFlux

    class ModelSamplingAdvanced(ModelSamplingFlux, CONST):
        pass

    model_sampling = ModelSamplingAdvanced(mp.model.model_config)
    model_sampling.set_parameters(shift=SHIFT)
    mp.add_object_patch("model_sampling", model_sampling)
    sigmas = comfy.samplers.calculate_sigmas(model_sampling, "simple", STEPS).to(torch.float32)

    latent = torch.zeros([1, 128, height // 16, width // 16])
    noise = comfy.sample.prepare_noise(latent, SEED, None)
    forwards = []
    dm = mp.model.diffusion_model

    def wrapped(x, timestep, context=None, ref_latents=None, transformer_options={}, **kw):
        out = orig_forward(x, timestep, context=context, ref_latents=ref_latents,
                           transformer_options=transformer_options, **kw)
        forwards.append({"x": x.detach().float().cpu(),
                         "t": timestep.detach().cpu(),
                         "ctx": context.detach().cpu() if context is not None else None,
                         "ref": None if not ref_latents else ref_latents[0].detach().cpu().float(),
                         "out": out.detach().float().cpu()})
        return out

    orig_forward = dm.forward
    dm.forward = wrapped
    samples_out = comfy.sample.sample(mp, noise, STEPS, 1.0, "euler", "simple", pos_cond,
                                      neg_cond, latent, denoise=1.0, disable_pbar=True,
                                      seed=SEED)
    latent_raw = samples_out.detach().float().cpu()
    print("forwards:", len(forwards), "latent:", tuple(latent_raw.shape))

    # Pin the tiled decode explicitly (anchor-alignment methodology): the official
    # anchor's bytes are the OOM fallback's decode_tiled_ output, and whether untiled
    # happens to fit is a VRAM-state accident that a smaller step count changes. The
    # explicit wrapper (64, 64, overlap 16) is what sd.py's fallback ran, and being the
    # public entry it also forces the VAE onto the GPU the way decode() does.
    images = vae.decode_tiled(latent_raw, tile_x=64, tile_y=64, overlap=16)
    print("images:", tuple(images.shape))
    os.makedirs(OUT, exist_ok=True)
    u8 = save_png(images, os.path.join(OUT, "i2i_anchor.png"))
    import hashlib
    md5 = hashlib.md5(open(os.path.join(OUT, "i2i_anchor.png"), "rb").read()).hexdigest()
    print("anchor md5:", md5, "bytes:", os.path.getsize(os.path.join(OUT, "i2i_anchor.png")))

    tensors = {
        "loadimage": loadimage.contiguous().float(),
        **enc_stages,
        "ref_area": ref_area.detach().cpu().contiguous().float(),
        "ref_lanczos": ref_lanczos.detach().cpu().contiguous().float(),
        "ref_latent_raw": ref_latent_raw,
        "noise": noise.float().cpu(),
        "latent_raw": latent_raw,
        "png_u8": torch.from_numpy(u8),
    }
    for i, cap in enumerate(forwards):
        tensors[f"x{i}"] = cap["x"].contiguous()
        tensors[f"t{i}"] = cap["t"].contiguous()
        tensors[f"out{i}"] = cap["out"].contiguous()
        tensors[f"ref{i}"] = cap["ref"].contiguous()
        if i == 0 and cap["ctx"] is not None:
            tensors["ctx0"] = cap["ctx"].contiguous()
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    save_file(tensors, os.path.join(OUT, "i2i.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(OUT, "i2i_png.json"), "w") as f:
        json.dump({"anchor_md5": md5, "prompt": PROMPT, "neg": NEG, "seed": SEED,
                   "steps": STEPS, "shift": SHIFT, "sigmas": [float(s) for s in sigmas],
                   "width": width, "height": height}, f, indent=1)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
