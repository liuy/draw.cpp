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
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

ROOT = "/home/yliu/repos/draw.cpp"
OUT = os.path.join(ROOT, "tests", "fixtures", "flux3")
ANCHOR = os.path.join(os.path.expanduser("~"), "repos/ComfyUI-ref/anchors/klein_ref_s7.safetensors")
SEED = 7
STEPS = 16
SHIFT = 2.772588722239781  # ln(16), max_shift = base_shift in the anchor workflow
API = "/tmp/klein_api_s7.json"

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
    dit_path = os.path.join(os.getcwd(), "models", "diffusion_models", "flux3-image-klein-int8-convrot.safetensors")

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
                         "out": out.detach().float().cpu()})
        return out

    dm.forward = wrapped

    latent = torch.zeros([1, 128, 64, 64])
    noise = comfy.sample.prepare_noise(latent, SEED, None)
    step_x = []

    # samplers.py:1014 k_callback: callback(step, denoised, x, total_steps).
    def callback(step, denoised, x, total_steps):
        step_x.append(x.detach().float().cpu())

    samples = comfy.sample.sample(mp, noise, STEPS, 1.0, "euler", "simple",
                                  conds["pos"], conds["neg"], latent,
                                  denoise=1.0, callback=callback, disable_pbar=True, seed=SEED)
    latent_raw = samples.detach().float().cpu()
    print("forwards captured:", len(forwards), "steps:", len(step_x))

    anchor = load_file(ANCHOR)["latent_tensor"]
    same = latent_raw.equal(anchor)
    print("latent vs anchor bitwise:", same,
          "max_abs:", float((latent_raw - anchor).abs().max()))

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
    with open(os.path.join(OUT, "tokens.json"), "w") as f:
        json.dump(meta, f, indent=1)
    save_file({"context_pos": context["pos"].contiguous(),
               "context_neg": context["neg"].contiguous()},
              os.path.join(OUT, "te.safetensors"), metadata={"format": "pt"})
    dit = {"noise": noise.float().cpu(), "latent_raw": latent_raw}
    for i, cap in enumerate(forwards):
        dit[f"x{i}"] = cap["x"].contiguous()
        dit[f"t{i}"] = cap["t"].contiguous()
        dit[f"out{i}"] = cap["out"].contiguous()
        if cap["ctx"] is not None and "ctx0" not in dit:
            dit["ctx0"] = cap["ctx"].contiguous()
    save_file(dit, os.path.join(OUT, "dit_steps.safetensors"), metadata={"format": "pt"})
    print("wrote", OUT)
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
