#!/usr/bin/env python3
"""FLUX.3 Klein fixtures (Round A): seed=7 anchor chain, bit-level yardsticks for the
C++ port. Run from the ComfyUI-ref checkout with the venv214 python:

    cd ~/repos/ComfyUI-ref && CUDA_VISIBLE_DEVICES=0 \
        ~/apps/ComfyUI/venv214/bin/python /home/yliu/repos/draw.cpp/tools/align/dump_flux3.py

Exports, all in tests/fixtures/flux3/:
  tokens.json                TE input token ids (pos/neg), sigmas, workflow constants
  te.safetensors             TE contexts (1, S, 20480) fp32, the encode_token_weights output
  dit_steps.safetensors      per-step sampler x (fp32) + DiT xc/t/model_output (bf16/fp32)
  latent_raw.safetensors     the 16-step euler terminal latent, checked bitwise against
                             anchors/klein_ref_s7.safetensors (the PHASE 0 anchor)
The sampler path is comfy.sample.sample with our own callback - the exact entry the
KSampler node drives; the DiT capture wraps diffusion_model.forward, so what the fixture
records is what the reference computes, not a reimplementation of it.

--base switches to the Klein base variant (50 steps, cfg 4.0 real CFG, the base
checkpoint, anchors/klein_base_ref_s7.safetensors) and tests/fixtures/flux3_base/.
--keep 0,49 stores only those forward captures (the 100-capture base set is ~200MB;
the terminal-latent gate catches divergence anywhere, captures are for bisecting).
"""
import argparse
import json
import os
import struct
import sys

import torch
from safetensors.torch import load_file, save_file

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
SEED = 7
SHIFT = 2.772588722239781  # ln(16), max_shift = base_shift in the anchor workflow

ap = argparse.ArgumentParser()
ap.add_argument("--base", action="store_true", help="the Klein base variant: 50 steps, cfg 4.0")
ap.add_argument("--keep", default="", help="comma-separated forward indices to store (default all)")
args = ap.parse_args()

if args.base:
    STEPS = 50
    CFG = 4.0
    OUT = os.path.join(ROOT, "tests", "fixtures", "flux3_base")
    ANCHOR = os.path.join(os.path.expanduser("~"),
                          "repos/ComfyUI-ref/anchors/klein_base_ref_s7.safetensors")
    API = "/tmp/base_api_s7.json"
else:
    STEPS = 16
    CFG = 1.0
    OUT = os.path.join(ROOT, "tests", "fixtures", "flux3")
    ANCHOR = os.path.join(os.path.expanduser("~"),
                          "repos/ComfyUI-ref/anchors/klein_ref_s7.safetensors")
    API = "/tmp/klein_api_s7.json"
KEEP = {int(x) for x in args.keep.split(",") if x != ""}

import comfy.model_management  # noqa: E402
import comfy.sample  # noqa: E402
import comfy.sd  # noqa: E402

PROMPTS = {}
with open(API) as f:
    api = json.load(f)
for node in api.values():
    if node["class_type"] == "CLIPTextEncode":
        PROMPTS[node["inputs"]["text"] != "" and "pos" or "neg"] = node["inputs"]["text"]
if "pos" not in PROMPTS:
    raise SystemExit("no positive prompt found in the api json")


def _real_len(ids):
    """Real tokens before the pad-to-80 tail (flux.py:214 appends 151643 at the end)."""
    n = len(ids)
    while n > 0 and ids[n - 1] == 151643:
        n -= 1
    return n


def main():
    device = comfy.model_management.get_torch_device()
    te_path = os.path.join(os.getcwd(), "models", "text_encoders", "qwen3vl_4b_int8_convrot.safetensors")
    unet_name = ("flux3-image-klein-base-int8-convrot.safetensors" if args.base
                 else "flux3-image-klein-int8-convrot.safetensors")
    dit_path = os.path.join(os.getcwd(), "models", "diffusion_models", unet_name)

    clip = comfy.sd.load_clip([te_path], clip_type=comfy.sd.CLIPType.FLUX3)
    tokens, conds = {}, {}
    for key, text in PROMPTS.items():
        toks = clip.tokenize(text)
        name = next(iter(toks))
        batch = toks[name][0]
        tokens[key] = [int(t[0]) for t in batch]
        conds[key] = cond = clip.encode_from_tokens_scheduled(toks)
    print("pos tokens:", len(tokens["pos"]), "neg tokens:", len(tokens["neg"]))
    context = {k: conds[k][0][0].detach().float().cpu() for k in conds}
    print("context_pos:", tuple(context["pos"].shape), context["pos"].dtype)

    mp = comfy.sd.load_diffusion_model(dit_path)
    # The ModelSamplingFlux node patch (nodes_model_advanced.py:181-197): with
    # max_shift == base_shift the resolution lerp degenerates to base_shift exactly.
    x1, x2 = 256, 4096
    max_shift = base_shift = SHIFT
    mm = (max_shift - base_shift) / (x2 - x1)
    b = base_shift - mm * x1
    shift = (1024.0 * 1024.0 / (8 * 8 * 2 * 2)) * mm + b
    sampling_base = comfy.model_sampling.ModelSamplingFlux
    sampling_type = comfy.model_sampling.CONST

    class ModelSamplingAdvanced(sampling_base, sampling_type):
        pass

    model_sampling = ModelSamplingAdvanced(mp.model.model_config)
    model_sampling.set_parameters(shift=shift)
    mp.add_object_patch("model_sampling", model_sampling)
    sigmas = comfy.samplers.calculate_sigmas(model_sampling, "simple", STEPS).to(torch.float32)
    print("sigmas:", [float(s) for s in sigmas])

    # Capture every DiT forward: the sampler's x, the model input, timestep, context, output.
    dm = mp.model.diffusion_model
    orig_forward = dm.forward
    forwards = []

    def wrapped(x, timestep, context=None, ref_latents=None, transformer_options={}, **kw):
        out = orig_forward(x, timestep, context=context, ref_latents=ref_latents,
                           transformer_options=transformer_options, **kw)
        forwards.append({"x": x.detach().float().cpu(), "t": timestep.detach().cpu(),
                         "ctx": None if context is None else context.detach().cpu(),
                         "txt": kw.get("txt_states"),
                         "out": out.detach().float().cpu()})
        return out

    dm.forward = wrapped

    latent = torch.zeros([1, 128, 64, 64])
    noise = comfy.sample.prepare_noise(latent, SEED, None)
    step_x = []

    # samplers.py:1014 k_callback: callback(step, denoised, x, total_steps).
    def callback(step, denoised, x, total_steps):
        step_x.append(x.detach().float().cpu())

    # The server wraps prompt execution in torch.inference_mode (execution.py:822), which
    # gates the flow_map=false extra_conds branch (model_base.py:1153): the early text
    # stream is preprocessed once per cond and rides the conds as txt_states. Without the
    # wrapper the txt blocks run inside every forward and the bits diverge from the
    # anchor - the base fixture must reproduce the server semantics.
    ctx_mgr = torch.inference_mode if args.base else torch.enable_grad
    with ctx_mgr():
        samples = comfy.sample.sample(mp, noise, STEPS, CFG, "euler", "simple",
                                      conds["pos"], conds["neg"], latent,
                                      denoise=1.0, callback=callback, disable_pbar=True, seed=SEED)
    latent_raw = samples.detach().float().cpu()
    print("forwards captured:", len(forwards), "steps:", len(step_x))

    anchor = load_file(ANCHOR)["latent_tensor"]
    same = latent_raw.equal(anchor)
    print("latent vs anchor bitwise:", same,
          "max_abs:", float((latent_raw - anchor).abs().max()))

    if args.base:
        # The e2e gate embeds the anchor PNG's tEXt prompt chunk byte for byte
        # (SaveImage's payload); extract it from the anchor itself so a fixture
        # regeneration needs nothing outside this run.
        png_path = os.path.join(os.path.dirname(ANCHOR), "klein_base_ref_s7.png")
        with open(png_path, "rb") as f:
            blob = f.read()
        pos, prompt_text = 8, None
        while pos < len(blob):
            ln, typ = struct.unpack(">I", blob[pos:pos + 4])[0], blob[pos + 4:pos + 8]
            body = blob[pos + 8:pos + 8 + ln]
            if typ == b"tEXt" and body.startswith(b"prompt\x00"):
                prompt_text = body.split(b"\x00", 1)[1]
            pos += 12 + ln
            if typ == b"IEND":
                break
        if prompt_text is None:
            raise SystemExit("anchor PNG carries no tEXt prompt chunk")
        with open(os.path.join(OUT, "png_prompt.txt"), "wb") as f:
            f.write(prompt_text)
        print("png prompt chunk:", len(prompt_text), "bytes")

    os.makedirs(OUT, exist_ok=True)
    meta = {
        "seed": SEED, "steps": STEPS, "shift": shift,
        "sigmas": [float(s) for s in sigmas],
        "pos_text": PROMPTS["pos"], "neg_text": PROMPTS["neg"],
        "pos_real_len": _real_len(tokens["pos"]), "neg_real_len": _real_len(tokens["neg"]),
        "pos_tokens": tokens["pos"], "neg_tokens": tokens["neg"],
        "context_pos_shape": list(context["pos"].shape),
        "context_neg_shape": list(context["neg"].shape),
        "latent_bitwise_vs_anchor": bool(same),
    }
    if args.base:
        # New keys only for the new variant: a regenerated dev tokens.json must stay
        # byte-identical to the committed fixture.
        meta["cfg"] = CFG
        meta["forwards_captured"] = len(forwards)
    with open(os.path.join(OUT, "tokens.json"), "w") as f:
        json.dump(meta, f, indent=1)
    save_file({"context_pos": context["pos"].contiguous(),
               "context_neg": context["neg"].contiguous()},
              os.path.join(OUT, "te.safetensors"), metadata={"format": "pt"})
    dit = {"noise": noise.float().cpu(), "latent_raw": latent_raw}
    for i, cap in enumerate(forwards):
        if KEEP and i not in KEEP:
            continue
        dit[f"x{i}"] = cap["x"].contiguous()
        dit[f"t{i}"] = cap["t"].contiguous()
        dit[f"out{i}"] = cap["out"].contiguous()
        if cap["ctx"] is not None and "ctx0" not in dit:
            dit["ctx0"] = cap["ctx"].contiguous()
        if cap["txt"] is not None and "txt_states0" not in dit:
            dit["txt_states0"] = cap["txt"].contiguous()
    save_file(dit, os.path.join(OUT, "dit_steps.safetensors"), metadata={"format": "pt"})
    print("wrote", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
