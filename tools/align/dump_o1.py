#!/usr/bin/env python3
"""HiDream-O1-Image fixtures (Round A): the seed=7 anchor chain as bit-level yardsticks
for the C++ port. Run from the ComfyUI-ref checkout with the venv214 python:

    cd ~/repos/ComfyUI-ref && CUDA_VISIBLE_DEVICES=0 \
        ~/apps/ComfyUI/venv214/bin/python /home/yliu/repos/draw.cpp/tools/align/dump_o1.py

Exports, all in tests/fixtures/hidream_o1/:
  tokens.json              prompt ids (chat template), ar_len/txt_len, sigmas, constants
  cond.safetensors         the conditioning tensors the DiT forward consumes:
                           input_ids (no vision tokens), position_ids (1,3,T) long,
                           token_types, vinput_mask
  dit_steps.safetensors    noise (prepare_noise seed 7), per-step sampler x + DiT output
                           for steps 0/1/2/27 (fp32 copies), terminal latent
  kv.safetensors           the 36-layer AR-prefix K/V snapshot comfy caches after step 1
The sampling path is the SamplerCustom chain (CFGGuider + ksampler("lcm", s_noise 1/1,
clip 2.5) + BasicScheduler(normal, 28)); the DiT capture wraps diffusion_model.forward,
so what the fixture records is what the reference computes. The terminal latent is
checked bitwise against anchors_o1/o1_int8_s7.latent in-script (the Phase 0 anchor).

Optional: DRAW_O1_DEBUG=<dir> additionally triggers the first-forward bisect dump of
comfy/ldm/hidream_o1/model.py (stage tensors for the C++ DRAW_O1_BISECT mirror).
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--steps", type=int, default=28,
                 help="anchor step count; a reduced count is a reduced-cost anchor")
_ap.add_argument("--size", type=int, default=2048,
                 help="square side (32-aligned); a reduced size is a reduced-cost anchor whose "
                      "shape coverage comes from the production-resolution i2i anchor")
_ap.add_argument("--anchor", default=None, help="anchor latent (default: the official one)")
_ap.add_argument("--anchor-png", default=None, help="anchor PNG (default: the official one)")
_ap.add_argument("--out", default=None,
                 help="fixture dir name under tests/ (default: fixtures/hidream_o1)")
_args = _ap.parse_args()
OUT = os.path.join(ROOT, "tests", _args.out or "fixtures", "hidream_o1")
ANCHOR = (os.path.expanduser(_args.anchor) if _args.anchor
          else os.path.join(os.path.expanduser("~"),
                            "repos/ComfyUI-ref/anchors_o1/o1_int8_s7.latent"))
ANCHOR_PNG = (os.path.expanduser(_args.anchor_png) if _args.anchor_png
              else os.path.join(os.path.expanduser("~"),
                                "repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png"))
SEED = 7
STEPS = _args.steps
SHIFT = 3.0          # supported_models.HiDreamO1.sampling_settings
NOISE_SCALE = 7.6    # ModelNoiseScale node in the anchor workflow
CLIP_STD = 2.5       # SamplerLCM node
SIZE = _args.size    # EmptyHiDreamO1LatentImage default
DIT_PATH = os.path.expanduser(
    "~/.gbot/plugins/data/draw/models/diffusion_models/hidream_o1_image_dev_int8_convrot.safetensors")
# Only the prompts are read here (the render itself is the in-process SamplerCustom
# chain below); the committed graph is the provenance record of the anchor workflow.
API = os.path.join(os.path.dirname(os.path.abspath(__file__)), "anchor_api",
                   "o1_t2i_api_s7.json")
# 2-step anchors have no step 2; the last in-range step rides instead of the
# fixed 0/1/2 head (the hot-path/cold-path pair is what the C++ gate consumes).
DUMP_STEPS = sorted(s for s in {0, 1, 2, STEPS - 1} if s < STEPS)

import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.samplers  # noqa: E402
import comfy.text_encoders.hidream_o1  # noqa: E402

PROMPTS = {}
with open(API) as f:
    api = json.load(f)
for node in api.values():
    if node["class_type"] == "CLIPTextEncode":
        PROMPTS[node["inputs"]["text"] != "" and "pos" or "neg"] = node["inputs"]["text"]
if "pos" not in PROMPTS:
    raise SystemExit("no positive prompt found in the api json")


def tokenize(text):
    """CLIPTextEncode's output shape for the tokenizer-only TE: [[cross_attn, cond dict]]
    with the input_ids riding in extra (hidream_o1.py:99-107)."""
    tok = comfy.text_encoders.hidream_o1.HiDreamO1Tokenizer()
    te = comfy.text_encoders.hidream_o1.HiDreamO1TE()
    tokens = tok.tokenize_with_weights(text)
    cross, pooled, extra = te.encode_token_weights(tokens)
    return [int(t[0]) for t in tokens["hidream_o1"][0]], [[cross, {"pooled_output": pooled, **extra}]]


def main():
    device = comfy.model_management.get_torch_device()

    ids = {}
    conds = {}
    for key, text in PROMPTS.items():
        ids[key], conds[key] = tokenize(text)
    print("pos tokens:", len(ids["pos"]), "neg tokens:", len(ids["neg"]))

    mp = comfy.sd.load_diffusion_model(DIT_PATH)
    # ModelNoiseScale node (nodes_model_advanced.py:332-352): a fresh model_sampling of
    # the same class, shift/multiplier kept, noise_scale replaced.
    original = mp.get_model_object("model_sampling")
    ms = type(original)(mp.model.model_config)
    ms.set_parameters(shift=original.shift, multiplier=original.multiplier)
    ms.set_noise_scale(NOISE_SCALE)
    mp.add_object_patch("model_sampling", ms)
    sigmas = comfy.samplers.calculate_sigmas(mp.get_model_object("model_sampling"), "normal", STEPS)
    print("sigmas:", [float(s) for s in sigmas])

    # Capture every DiT forward: sampler x, timestep, velocity output, and the cond
    # tensors as the model actually receives them (post process_cond).
    dm = mp.model.diffusion_model
    orig_forward = dm.forward
    forwards = []

    def wrapped(x, timestep, context=None, transformer_options={}, **kw):
        out = orig_forward(x, timestep, context=context, transformer_options=transformer_options, **kw)
        cap = {"x": x.detach().float().cpu(), "t": timestep.detach().cpu(),
               "out": out.detach().float().cpu()}
        if not forwards:
            for k in ("input_ids", "position_ids", "vinput_mask", "token_types"):
                v = kw.get(k)
                if v is not None:
                    cap[k] = v.detach().cpu()
            cap["ar_len"] = int(kw.get("ar_len"))
        forwards.append(cap)
        return out

    dm.forward = wrapped

    latent_image = torch.zeros((1, 3, SIZE, SIZE),
                               device=comfy.model_management.intermediate_device())
    noise = comfy.sample.prepare_noise(latent_image, SEED, None)

    # The SamplerCustom chain (nodes_custom_sampler.py:757-793 + comfy.samplers.sample):
    # SamplerLCM(s_noise 1, s_noise_end 1, noise_clip_std 2.5), BasicScheduler sigmas,
    # CFGGuider cfg=1.0 (the negative branch is dropped).
    sampler = comfy.samplers.ksampler(
        "lcm", {"s_noise": 1.0, "s_noise_end": 1.0, "noise_clip_std": CLIP_STD})
    guider = comfy.samplers.CFGGuider(mp)
    guider.set_conds(conds["pos"], conds["neg"])
    guider.set_cfg(1.0)

    step_x = []

    def callback(step, denoised, x, total_steps):
        if step in DUMP_STEPS:
            step_x.append((step, x.detach().float().cpu()))

    samples = guider.sample(noise, latent_image, sampler, sigmas.to(mp.load_device),
                            seed=SEED, callback=callback, disable_pbar=True)
    latent_raw = samples.detach().float().cpu()
    print("forwards captured:", len(forwards), "step_x:", [s for s, _ in step_x])

    entries = dm._kv_cache_entries
    print("kv cache entries:", len(entries), "cache_len:", entries[0]["cache_len"] if entries else None)

    anchor = load_file(ANCHOR)["latent_tensor"]
    same = latent_raw.equal(anchor)
    print("latent vs anchor bitwise:", same,
          "max_abs:", float((latent_raw - anchor).abs().max()))

    os.makedirs(OUT, exist_ok=True)
    # SaveImage embeds the API graph as the tEXt "prompt" chunk (nodes.py:1706-1710) and
    # the PNG md5 gate rides those exact bytes. The anchor PNG, not /tmp's api json, is
    # the source of truth: the json on disk was normalized after the render (its node 17
    # says SaveLatent where the rendered graph said VAESave).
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
    cond_cap = forwards[0]
    meta = {
        "seed": SEED, "steps": STEPS, "shift": SHIFT, "noise_scale": NOISE_SCALE,
        "clip_std": CLIP_STD, "size": SIZE,
        "anchor_png": ANCHOR_PNG, "anchor_latent": ANCHOR,
        "sigmas": [float(s) for s in sigmas],
        "pos_text": PROMPTS["pos"], "neg_text": PROMPTS["neg"],
        "pos_tokens": ids["pos"], "neg_tokens": ids["neg"],
        "txt_len": int(cond_cap["input_ids"].shape[1]),
        "ar_len": int(cond_cap["ar_len"]),
        "total_len": int(cond_cap["position_ids"].shape[-1]),
        "latent_bitwise_vs_anchor": bool(same),
        "tms_token_id": 151673, "vision_start_id": 151652, "image_token_id": 151655,
    }
    with open(os.path.join(OUT, "tokens.json"), "w") as f:
        json.dump(meta, f, indent=1)

    save_file({"input_ids": cond_cap["input_ids"].contiguous(),
               "position_ids": cond_cap["position_ids"].contiguous(),
               "vinput_mask": cond_cap["vinput_mask"].contiguous(),
               "token_types": cond_cap["token_types"].contiguous()},
              os.path.join(OUT, "cond.safetensors"), metadata={"format": "pt"})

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

    print("wrote", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
