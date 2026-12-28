#!/usr/bin/env python3
"""HiDream-O1-Image i2i fixtures: the seed=7 edit-mode anchor chain (ref = the t2i
anchor PNG, official edit subgraph) as bit-level yardsticks for the C++ port. Run
from the ComfyUI-ref checkout with the venv214 python:

    cd ~/repos/ComfyUI-ref && CUDA_VISIBLE_DEVICES=0 \
        ~/apps/ComfyUI/venv214/bin/python /home/yliu/repos/draw.cpp/tools/align/dump_o1_i2i.py

Edit subgraph (HiDream O1 Full template, ImageScaleToTotalPixels enabled):
LoadImage -> ImageScaleToTotalPixels(lanczos, 4MP, steps 1) -> GetImageSize ->
floor(a/32)*32 -> EmptyHiDreamO1LatentImage; LoadImage -> HiDreamO1ReferenceImages
(the RAW decoded image, not the scaled one). Sampler chain is the dev graph
(ModelNoiseScale 7.6, BasicScheduler normal 28, SamplerLCM 1/1/2.5, cfg 1, seed 7).

Exports, all in tests/fixtures/hidream_o1_i2i/:
  tokens.json              prompt ids, spliced input_ids stats, grids, ar_len, sigmas
  ref.safetensors          the reference-image chain: raw tensor, post-scale,
                           post-resize_tensor, ref_patches (32-patch stream), the
                           ViT-side lanczos image, pixel_values, grid_thw
  vit.safetensors          ViT tower stages: patch_embed out, interpolated pos
                           embeds, rope matrix, all 27 block outputs, merger
                           input/output, post-tower image_embeds (bf16, as fed)
  cond.safetensors         conditioning as the DiT forward consumes: input_ids
                           (spliced, no target/ref vision tokens), position_ids
                           (1,3,T), token_types, vinput_mask
  dit_steps.safetensors    noise, per-step x + timestep + velocity out (steps
                           0/1/2/27), terminal latent (validated vs anchor)
  kv.safetensors           the 36-layer AR-prefix K/V snapshot (cache_len = ar_len)
The terminal latent is checked bitwise against anchors_o1/o1_i2i_int8_s7.latent
in-script (the server-rendered anchor, two runs bit-identical).

Optional: DRAW_O1_DEBUG=<dir> triggers the first-forward bisect dump of
comfy/ldm/hidream_o1/model.py (stage tensors incl. the i2i scatter stages).
"""
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
OUT = os.path.join(ROOT, "tests", "fixtures", "hidream_o1_i2i")
ANCHOR_DIR = os.path.join(os.path.expanduser("~"), "repos/ComfyUI-ref/anchors_o1")
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--steps", type=int, default=28,
                 help="anchor step count; a reduced count is a reduced-cost anchor (the "
                      "sampler chain is unchanged, so the gate stays bit-level)")
_ap.add_argument("--anchor", default=None, help="anchor latent (default: the official one)")
_ap.add_argument("--anchor-png", default=None, help="anchor PNG (default: the official one)")
_ap.add_argument("--out", default=None,
                 help="fixture dir name under tests/ (default: fixtures/hidream_o1_i2i)")
_args = _ap.parse_args()
ANCHOR = os.path.expanduser(_args.anchor) if _args.anchor else os.path.join(ANCHOR_DIR, "o1_i2i_int8_s7.latent")
ANCHOR_PNG = (os.path.expanduser(_args.anchor_png) if _args.anchor_png
              else os.path.join(ANCHOR_DIR, "o1_i2i_int8_s7.png"))
# The edit chain's reference is the official 2048^2 t2i anchor in both lines: the
# 4MP ISTTP identity form is the only ref the C++ supports, so the reduced-cost anchor
# cuts steps, never the ref resolution.
REF_PNG = os.path.join(ANCHOR_DIR, "o1_int8_s7.png")
OUT = os.path.join(ROOT, "tests", _args.out or "fixtures", "hidream_o1_i2i")
SEED = 7
STEPS = _args.steps
NOISE_SCALE = 7.6
CLIP_STD = 2.5
SIZE = 2048          # target = floor32(scaled ref); the anchor ref is 2048^2 = 4MP
# 2-step anchors have no step 2; the last in-range step rides instead of the
# fixed 0/1/2 head (the hot-path/cold-path pair is what the C++ gate consumes).
DUMP_STEPS = sorted(s for s in {0, 1, 2, STEPS - 1} if s < STEPS)
PROMPT = ("a cute red fox sitting in a snowy pine forest, soft morning light, "
          "detailed fur, photorealistic")

import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.text_encoders.hidream_o1  # noqa: E402
from comfy.ldm.hidream_o1.utils import (  # noqa: E402
    calculate_dimensions, cond_image_size, ref_max_size, resize_tensor)
import comfy.text_encoders.qwen35 as qwen35  # noqa: E402


def tokenize(text):
    """CLIPTextEncode output for the tokenizer-only TE (dump_o1.py's shape)."""
    tok = comfy.text_encoders.hidream_o1.HiDreamO1Tokenizer()
    te = comfy.text_encoders.hidream_o1.HiDreamO1TE()
    tokens = tok.tokenize_with_weights(text)
    cross, pooled, extra = te.encode_token_weights(tokens)
    return [int(t[0]) for t in tokens["hidream_o1"][0]], [[cross, {"pooled_output": pooled, **extra}]]


def load_ref(path):
    """LoadImage (nodes.py:1775-1789): PIL -> RGB -> float/255 -> (1, H, W, C)."""
    img = Image.open(path)
    img = img.convert("RGB")
    arr = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None,]


def main():
    device = comfy.model_management.get_torch_device()

    ids, cond = tokenize(PROMPT)
    print("pos tokens:", len(ids))

    # ---- reference-image chain, mirrored op by op ----
    ref_raw = load_ref(REF_PNG)
    # ImageScaleToTotalPixels(lanczos, 4.0MP, resolution_steps=1) over GetImageSize.
    samples = ref_raw.movedim(-1, 1)
    total = 4.0 * 1024 * 1024
    scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
    width = round(samples.shape[3] * scale_by / 1) * 1
    height = round(samples.shape[2] * scale_by / 1) * 1
    scaled = comfy.utils.common_upscale(samples, int(width), int(height), "lanczos", "disabled")
    scaled = scaled.movedim(1, -1)
    print("ISTTP:", width, height, "identity:", torch.equal(scaled, ref_raw))
    assert height == SIZE and width == SIZE, "anchor ref must scale to 2048x2048"

    # HiDreamO1ReferenceImages rides the RAW decoded image (template link 362).
    ref_image = ref_raw

    # ---- model + ViT stage hooks (capture-only; no extra kernels) ----
    mp = comfy.sd.load_diffusion_model(os.path.expanduser(
        "~/.gbot/plugins/data/draw/models/diffusion_models/"
        "hidream_o1_image_dev_int8_convrot.safetensors"))
    dm = mp.model.diffusion_model
    original = mp.get_model_object("model_sampling")
    ms = type(original)(mp.model.model_config)
    ms.set_parameters(shift=original.shift, multiplier=original.multiplier)
    ms.set_noise_scale(NOISE_SCALE)
    mp.add_object_patch("model_sampling", ms)
    sigmas = comfy.samplers.calculate_sigmas(mp.get_model_object("model_sampling"), "normal", STEPS)

    caps = {}

    def hook(name):
        def f(mod, inp, out):
            if name not in caps:
                caps[name] = {
                    "in": [i.detach().clone() if torch.is_tensor(i) else i for i in inp],
                    "out": out.detach().clone() if torch.is_tensor(out) else out,
                }
        return f

    vis = dm.visual
    vis.patch_embed.register_forward_hook(hook("vit_patch_embed"))
    for i in range(27):
        vis.blocks[i].register_forward_hook(hook(f"vit_block{i}"))
    vis.merger.register_forward_hook(hook("vit_merger"))
    orig_inter = vis.fast_pos_embed_interpolate
    orig_rot = vis.rot_pos_emb
    orig_apply_rope = qwen35.apply_rope
    import comfy.text_encoders.llama as llama

    def wrapped_interpolate(grid_thw):
        out = orig_inter(grid_thw)
        if "vit_pos_embeds" not in caps:
            caps["vit_pos_embeds"] = out.detach().clone()
        return out

    def wrapped_rot(grid_thw):
        out = orig_rot(grid_thw)
        if "vit_rot" not in caps:
            caps["vit_rot"] = out.detach().clone()
        return out

    def wrapped_apply_rope(xq, xk, freqs_cis):
        matrix = llama.rope_matrix(freqs_cis)
        if matrix.ndim == 5:
            matrix = matrix.unsqueeze(0)
        if "vit_rope_q" not in caps:
            caps["vit_rope_q"] = xq.detach().clone()
            caps["vit_rope_k"] = xk.detach().clone()
            caps["vit_rope_m"] = matrix.detach().clone()
        out = orig_apply_rope(xq, xk, freqs_cis)
        if "vit_rope_q_post" not in caps:
            caps["vit_rope_q_post"] = out[0].detach().clone()
            caps["vit_rope_k_post"] = out[1].detach().clone()
        return out

    vis.fast_pos_embed_interpolate = wrapped_interpolate
    vis.rot_pos_emb = wrapped_rot
    qwen35.apply_rope = wrapped_apply_rope

    # ---- capture every DiT forward ----
    orig_forward = dm.forward
    forwards = []

    def wrapped(x, timestep, context=None, transformer_options={}, **kw):
        out = orig_forward(x, timestep, context=context, transformer_options=transformer_options, **kw)
        cap = {"x": x.detach().float().cpu(), "t": timestep.detach().cpu(),
               "out": out.detach().float().cpu()}
        if not forwards:
            for k in ("input_ids", "position_ids", "vinput_mask", "token_types",
                      "ref_pixel_values", "ref_patches", "ref_image_grid_thw"):
                v = kw.get(k)
                if v is not None:
                    cap[k] = v.detach().cpu()
            cap["ar_len"] = int(kw.get("ar_len"))
            cap["x_dtype"] = str(x.dtype)
        forwards.append(cap)
        return out

    dm.forward = wrapped

    latent_image = torch.zeros((1, 3, SIZE, SIZE),
                               device=comfy.model_management.intermediate_device())
    noise = comfy.sample.prepare_noise(latent_image, SEED, None)

    # The conds as HiDreamO1ReferenceImages produces them: reference_latents on
    # positive AND negative (node_helpers.conditioning_set_values, append=True).
    ref_pos = [[cond[0][0], dict(cond[0][1])]]
    ref_pos[0][1]["reference_latents"] = [ref_image]
    _, neg_base = tokenize("")
    ref_neg = [[neg_base[0][0], dict(neg_base[0][1])]]
    ref_neg[0][1]["reference_latents"] = [ref_image]

    sampler = comfy.samplers.ksampler(
        "lcm", {"s_noise": 1.0, "s_noise_end": 1.0, "noise_clip_std": CLIP_STD})
    guider = comfy.samplers.CFGGuider(mp)
    guider.set_conds(ref_pos, ref_neg)
    guider.set_cfg(1.0)

    step_x = []

    def callback(step, denoised, x, total_steps):
        if step in DUMP_STEPS:
            step_x.append((step, x.detach().float().cpu()))

    samples = guider.sample(noise, latent_image, sampler, sigmas.to(mp.load_device),
                            seed=SEED, callback=callback, disable_pbar=True)
    latent_raw = samples.detach().float().cpu()
    print("forwards captured:", len(forwards), "steps:", [s for s, _ in step_x])
    dm.forward = orig_forward
    vis.fast_pos_embed_interpolate = orig_inter
    vis.rot_pos_emb = orig_rot
    qwen35.apply_rope = orig_apply_rope

    entries = dm._kv_cache_entries
    print("kv cache entries:", len(entries), "cache_len:", entries[0]["cache_len"] if entries else None)

    anchor = load_file(ANCHOR)["latent_tensor"]
    same = latent_raw.equal(anchor)
    print("latent vs anchor bitwise:", same,
          "max_abs:", float((latent_raw - anchor).abs().max()))

    os.makedirs(OUT, exist_ok=True)
    # The tEXt "prompt" chunk bytes ride the anchor PNG (the api graph json.dumps);
    # the C++ --png-prompt-file gate needs exactly these bytes.
    with open(ANCHOR_PNG, "rb") as f:
        blob = f.read()
    pos, png_prompt = 8, None
    while pos + 12 <= len(blob):
        length = int.from_bytes(blob[pos:pos + 4], "big")
        ctype = blob[pos + 4:pos + 8]
        body = blob[pos + 8:pos + 8 + length]
        if ctype == b"tEXt" and body.split(b"\x00", 1)[0] == b"prompt":
            png_prompt = body.split(b"\x00", 1)[1]
            break
        if ctype == b"IEND":
            break
        pos += 12 + length
    if png_prompt is None:
        raise SystemExit("no tEXt prompt chunk in the anchor PNG")
    with open(os.path.join(OUT, "png_prompt.txt"), "wb") as f:
        f.write(png_prompt)

    cap0 = forwards[0]
    input_ids = cap0["input_ids"][0].tolist()
    vis_tokens = int((cap0["input_ids"] == 151655).sum())
    ref_patches_len = int(cap0["ref_patches"].shape[1])
    meta = {
        "seed": SEED, "steps": STEPS, "noise_scale": NOISE_SCALE, "clip_std": CLIP_STD,
        "size": SIZE, "sigmas": [float(s) for s in sigmas],
        "anchor_png": ANCHOR_PNG, "anchor_latent": ANCHOR,
        "pos_text": PROMPT, "neg_text": "",
        "pos_tokens": ids,
        "txt_len": int(cap0["input_ids"].shape[1]),
        "ar_len": int(cap0["ar_len"]),
        "total_len": int(cap0["position_ids"].shape[-1]),
        "vit_tokens": vis_tokens,
        "ref_patches_len": ref_patches_len,
        "tgt_image_len": (SIZE // 32) ** 2,
        "x_dtype": cap0["x_dtype"],
        "ref_grid": cap0["ref_image_grid_thw"][0].tolist() if cap0["ref_image_grid_thw"].dim() == 3
        else cap0["ref_image_grid_thw"].tolist(),
        "latent_bitwise_vs_anchor": bool(same),
        "tms_token_id": 151673, "vision_start_id": 151652, "vision_end_id": 151653,
        "image_token_id": 151655,
    }
    with open(os.path.join(OUT, "tokens.json"), "w") as f:
        json.dump(meta, f, indent=1)

    save_file({
        "input_ids": cap0["input_ids"].contiguous(),
        "position_ids": cap0["position_ids"].contiguous(),
        "vinput_mask": cap0["vinput_mask"].contiguous(),
        "token_types": cap0["token_types"].contiguous(),
        "ref_pixel_values": cap0["ref_pixel_values"].contiguous(),
        "ref_patches": cap0["ref_patches"].contiguous(),
        "ref_image_grid_thw": cap0["ref_image_grid_thw"].contiguous(),
    }, os.path.join(OUT, "cond.safetensors"), metadata={"format": "pt"})

    dit = {"noise": noise.float().cpu(), "latent_raw": latent_raw}
    for i, cap in enumerate(forwards):
        if i in DUMP_STEPS:
            dit[f"x{i}"] = cap["x"].contiguous()
            dit[f"t{i}"] = cap["t"].contiguous()
            dit[f"out{i}"] = cap["out"].contiguous()
    for step, x in step_x:
        dit[f"step_x{step}"] = x.contiguous()
    save_file(dit, os.path.join(OUT, "dit_steps.safetensors"), metadata={"format": "pt"})

    if entries:
        kv = {}
        for i, (k, v) in enumerate(entries[0]["kv"]):
            kv[f"k{i}"] = k.contiguous()
            kv[f"v{i}"] = v.contiguous()
        save_file(kv, os.path.join(OUT, "kv.safetensors"), metadata={"format": "pt"})

    # Reference-image preprocessing chain (CPU fp32 throughout).
    t_in = ref_image[0].clamp(0, 1).permute(2, 0, 1).unsqueeze(0).contiguous().float()
    t_resized = resize_tensor(t_in, ref_max_size(SIZE, 1), 32)
    cis = cond_image_size(1)
    cond_w, cond_h = calculate_dimensions(cis, t_in.shape[-1] / t_in.shape[-2])
    t_v = comfy.utils.common_upscale(t_in, max(cond_w, 32), max(cond_h, 32), "lanczos", "disabled")
    save_file({
        "ref_raw": ref_raw.float().cpu(),
        "scaled": scaled.float().cpu(),
        "t_in": t_in.float().cpu(),
        "t_resized": t_resized.float().cpu(),
        "t_v": t_v.float().cpu(),
    }, os.path.join(OUT, "ref.safetensors"), metadata={"format": "pt"})

    vit = {}
    for name in ("vit_patch_embed",):
        vit[name] = caps[name]["out"].float().cpu()
    for i in range(27):
        vit[f"vit_block{i}"] = caps[f"vit_block{i}"]["out"].float().cpu()
    vit["vit_merger_in"] = caps["vit_merger"]["in"][0].float().cpu()
    vit["vit_merger_out"] = caps["vit_merger"]["out"].float().cpu()
    for name in ("vit_pos_embeds", "vit_rot", "vit_rope_q", "vit_rope_k", "vit_rope_m",
                 "vit_rope_q_post", "vit_rope_k_post"):
        if name in caps:
            vit[name] = caps[name].float().cpu()
    vit["vit_pv"] = cap0["ref_pixel_values"].float().cpu()
    vit["vit_grid"] = cap0["ref_image_grid_thw"].long().cpu()
    save_file(vit, os.path.join(OUT, "vit.safetensors"), metadata={"format": "pt"})
    print("vit keys:", sorted(vit.keys()))

    print("wrote", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
