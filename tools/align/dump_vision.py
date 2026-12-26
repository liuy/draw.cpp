#!/usr/bin/env python3
"""The img2img reference-workflow fixtures: vision tower outputs, MRoPE position ids,
the image-augmented TE conditioning and the reference latent.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_vision.py

Mirrors comfy_extras/nodes_qwen.py TextEncodeQwenImage21.execute on the grey1024
workflow: resize (identity at 1024), vision tower over normalized patches, VAE encode
of the RGBA image, and one image-augmented encode per prompt polarity. The captures
hitch-hike on the transformer's own entry points so the numbers are the workflow's.
"""
import json
import math
import os
import sys
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")
OUT = os.path.join(OUTDIR, "vision.safetensors")
META = os.path.join(ROOT, "tests", "fixtures", "vision_meta.json")
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_reference.json")
REF_IMAGE = os.path.join(os.path.expanduser("~/apps/ComfyUI"), "input", "grey1024.png")


def main():
    with open(WORKFLOW) as f:
        wf = json.load(f)
    te_node = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")
    pos_text = te_node["inputs"]["prompt"]
    neg_text = te_node["inputs"]["negative_prompt"]

    import comfy.model_management
    import comfy.sd
    import comfy.utils
    from comfy.text_encoders import qwen_vl
    import nodes
    from PIL import Image
    import numpy as np

    device = comfy.model_management.get_torch_device()
    clip = comfy_env.load_clip()

    # LoadImage semantics: [1, H, W, 3] float 0-1.
    img = np.array(Image.open(REF_IMAGE).convert("RGB")).astype(np.float32) / 255.0
    image = torch.from_numpy(img).unsqueeze(0)

    # TextEncodeQwenImage21.execute resize: multiples of 32 around resolution^2, lanczos.
    samples = image[:1].movedim(-1, 1)
    ratio = samples.shape[3] / samples.shape[2]
    width = round(math.sqrt(1024 * 1024 * ratio) / 32) * 32
    height = round(math.sqrt(1024 * 1024 / ratio) / 32) * 32
    width, height = max(32, width), max(32, height)
    if (width, height) == (samples.shape[3], samples.shape[2]):
        s = image[:1]
    else:
        s = comfy.utils.common_upscale(samples, width, height, "lanczos", "disabled").movedim(1, -1)
    rgb = s[:, :, :, :3].clone()
    images_vl = [rgb]

    # VAE encode of the (RGB) reference: the node encodes the composited s.
    vae_sd = comfy.utils.load_torch_file(comfy_env.VAE_PATH)
    vae = comfy.sd.VAE(sd=vae_sd)
    ref_latent = vae.encode(s).cpu().float()

    # The exact tower input: qwen_vl.process_qwen2vl_images is a pure function, so the
    # C++ port compares its own preprocessing against this bitwise.
    patches_flat, grid = qwen_vl.process_qwen2vl_images(
        rgb, patch_size=16, image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5])

    # Hook the transformer's own entry points to capture the tower internals.
    inner = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
    transformer = inner.transformer
    cap = {}
    orig_pe = transformer.preprocess_embed

    def preprocess_embed(embed, device=None, **kw):
        merged, info = orig_pe(embed, device=device, **kw)
        cap["patches"] = embed["data"].detach().clone().cpu().float()
        cap["grid"] = info["grid"].detach().cpu()
        cap["merged"] = merged.detach().cpu().float()
        cap["deepstack"] = [d.detach().cpu().float() for d in info["deepstack"]]
        return merged, info

    transformer.preprocess_embed = preprocess_embed
    orig_bii = transformer.build_image_inputs

    def build_image_inputs(embeds, embeds_info):
        position_ids, visual_pos_masks, deepstack = orig_bii(embeds, embeds_info)
        cap["position_ids"] = position_ids.detach().cpu().float()
        cap["visual_pos_masks"] = visual_pos_masks.detach().cpu()
        return position_ids, visual_pos_masks, deepstack

    transformer.build_image_inputs = build_image_inputs

    out = {}
    slots = None
    for tag, text in (("pos", pos_text), ("neg", neg_text)):
        tokens = clip.tokenize(text, images=images_vl, prevent_empty_text=True)
        clip.load_model(tokens)
        with comfy.model_management.cuda_device_context(clip.patcher.load_device):
            # The OUTER model's encode_token_weights runs the Qwen-Image-2.1 slicing:
            # system turn dropped, vision rows dropped, image_slots recorded.
            o, pooled, extra = clip.cond_stage_model.encode_token_weights(tokens)
        out[f"context_{tag}"] = o.detach().cpu().float()
        out[f"seq_full_{tag}"] = torch.zeros(1)
        if extra.get("image_slots") is not None:
            slots = extra["image_slots"]
        if tag == "pos":
            cap["seq_pos"] = int(sum(1 for t in tokens["qwen3vl_8b"][0]))
        else:
            cap["seq_neg"] = int(sum(1 for t in tokens["qwen3vl_8b"][0]))
    transformer.preprocess_embed = orig_pe
    transformer.build_image_inputs = orig_bii

    out["image_vl"] = rgb[0].cpu().float()
    out["patches"] = cap["patches"]
    out["patches_flat"] = patches_flat.detach().clone().cpu().float()
    out["grid"] = cap["grid"]
    out["merged"] = cap["merged"]
    for i, d in enumerate(cap["deepstack"]):
        out[f"deepstack_{i}"] = d
    out["position_ids"] = cap["position_ids"]
    out["visual_pos_masks"] = cap["visual_pos_masks"].to(torch.float32)
    out["ref_latent"] = ref_latent

    os.makedirs(OUTDIR, exist_ok=True)
    save_file(out, OUT)
    meta = {
        "seq": int(out["position_ids"].shape[1]),
        "seq_pos": cap.get("seq_pos", 0),
        "seq_neg": cap.get("seq_neg", 0),
        "merged_tokens": int(cap["merged"].shape[0]),
        "grid": [int(v) for v in cap["grid"].flatten()],
        "context_pos_shape": [int(v) for v in out["context_pos"].shape],
        "context_neg_shape": [int(v) for v in out["context_neg"].shape],
        "image_slots": [int(v) for v in slots] if slots is not None else [],
        "ref_latent_shape": [int(v) for v in ref_latent.shape],
        "deepstack_indexes": [8, 16, 24],
    }
    with open(META, "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", OUT)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
