#!/usr/bin/env python3
"""The full ComfyUI txt2img reference: final latent + decoded PNG + per-phase timings.

This is the acceptance fixture (SSIM / PSNR / latent comparisons) and the speed
baseline. Defaults reproduce the acceptance parameters: 1024x1024, 25 steps,
cfg 2.5, euler + simple, seed 42, the txt2img workflow's prompts — pure text, no
reference image (the drawn fixtures workflow already strips node 10).

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_sample.py
    ./venv214/bin/python .../dump_sample.py --steps 1 --tag s1     # 1-step sampler fixture

Outputs under tests/fixtures/large/ (gitignored, `make fixtures` regenerates):
    <tag>_latent.safetensors   the sampler output after process_latent_out (fp32)
    <tag>_meta.json            parameters, sigmas head, per-phase timings
    <tag>.png                  the decoded RGBA image (tag "full" only: baseline.png)
With --runs 2 the second run's latent is stored as <tag>_latent_run2.safetensors
and the run-to-run delta is printed: that delta is the reference's own noise floor.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")
REF_IMAGE = os.path.join(os.path.expanduser("~/apps/ComfyUI"), "input", "grey1024.png")


def latent_mean():
    """QwenImage21 latent_format constants (latent_formats.py:957-976)."""
    import comfy.latent_formats

    lf = comfy.latent_formats.QwenImage21()
    return lf.latents_mean.view(1, -1, 1, 1).float()


def latent_std():
    import comfy.latent_formats

    lf = comfy.latent_formats.QwenImage21()
    return lf.latents_std.view(1, -1, 1, 1).float()


def prompts_from_workflow(path=None):
    with open(path or WORKFLOW) as f:
        wf = json.load(f)
    te_node = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")
    sampler_node = next(v for v in wf.values() if v["class_type"] == "KSampler")
    s = sampler_node["inputs"]
    return (te_node["inputs"]["prompt"], te_node["inputs"]["negative_prompt"],
            s["seed"], s["steps"], s["cfg"])


def encode_with_ref(clip, pos_text, neg_text):
    """TextEncodeQwenImage21.execute's conditioning: the vision block in both prompts and
    the raw vae.encode mu as reference_latents (nodes_qwen.py:149-181)."""
    import math

    import comfy.utils
    from PIL import Image

    import nodes

    img = Image.open(REF_IMAGE).convert("RGB")
    import numpy as np

    image = torch.from_numpy(np.array(img).astype("float32") / 255.0).unsqueeze(0)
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
    vae_sd = comfy.utils.load_torch_file(comfy_env.VAE_PATH)
    vae = comfy.sd.VAE(sd=vae_sd)
    with torch.no_grad():
        ref_latent = vae.encode(s)
    del vae

    import node_helpers

    out = {}
    for tag, text in (("pos", pos_text), ("neg", neg_text)):
        tokens = clip.tokenize(text, images=images_vl, prevent_empty_text=True)
        cond = clip.encode_from_tokens_scheduled(tokens)
        cond = node_helpers.conditioning_set_values(cond, {"reference_latents": [ref_latent]},
                                                    append=True)
        out[tag] = cond
    return out["pos"], out["neg"]


def save_png(image, path):
    """SaveImage's encoding: BCHW float 0..1 -> HWC uint8."""
    import numpy as np
    from PIL import Image

    arr = (image[0].detach().cpu().numpy() * 255.0).round().clip(0, 255).astype("uint8")
    Image.fromarray(arr).save(path)


def run_sample(patcher, pos, neg, size, steps, cfg, seed, capture=None):
    import comfy.sample
    import comfy.model_base

    t0 = time.perf_counter()
    latent = torch.zeros([1, 64, size // 16, size // 16], dtype=torch.float32, device="cpu")
    noise = comfy.sample.prepare_noise(latent, seed)
    if capture is not None:
        # Two hooks: _apply_model sees the fp32 x and the denoised prediction; the
        # diffusion model sees the bf16 (x, t, context) it actually consumes and its raw
        # output. First call only = step 1 = sigma_max.
        cap = capture
        base_apply = comfy.model_base.BaseModel._apply_model

        def apply_model(self, x, t, *a, **kw):
            cap.setdefault("x_fp32", x.detach().float().cpu().clone())
            den = base_apply(self, x, t, *a, **kw)
            cap.setdefault("den_fp32", den.detach().float().cpu().clone())
            return den

        comfy.model_base.BaseModel._apply_model = apply_model
        diffusion = patcher.get_model_object("diffusion_model")
        cls = type(diffusion)
        orig_fwd = cls._forward  # plain function: class-level patch keeps self binding

        def fwd(self, x, timesteps, context, *a, **kw):
            out = orig_fwd(self, x, timesteps, context, *a, **kw)
            if "x_bf16" not in cap:
                cap["x_bf16"] = x.detach().clone().cpu()
                cap["t_bf16"] = timesteps.detach().clone().cpu()
                cap["ctx_bf16"] = context.detach().clone().cpu()
                cap["out_bf16"] = out.detach().clone().cpu()
            return out

        cls._forward = fwd
        try:
            samples = comfy.sample.sample(patcher, noise=noise, steps=steps, cfg=cfg,
                                          sampler_name="euler", scheduler="simple",
                                          positive=pos, negative=neg, latent_image=latent,
                                          denoise=1.0, seed=seed)
        finally:
            comfy.model_base.BaseModel._apply_model = base_apply
            cls._forward = orig_fwd
        # The sampling chain is x = noise at sigma_max = 1.0; if this ever stops holding
        # the C++ fixture comparison loses its anchor.
        assert torch.equal(noise.float().cpu(), cap["x_fp32"]), \
            "the first-step x is not the seed noise"
        assert (noise.float().cpu() - cap["den_fp32"] - cap["out_bf16"].float()).abs().max() < 1e-3, \
            "denoised != x - out*sigma"
    else:
        samples = comfy.sample.sample(patcher, noise=noise, steps=steps, cfg=cfg,
                                      sampler_name="euler", scheduler="simple",
                                      positive=pos, negative=neg, latent_image=latent,
                                      denoise=1.0, seed=seed)
    dt = time.perf_counter() - t0
    # inner_sample returns process_latent_out'd samples (samplers.py:1240). The raw
    # sampling space is what the C++ sampler works in, so recover it with the exact
    # inverse (error ~1 ulp) and store both.
    raw = (samples.detach().float().cpu() - latent_mean()) / latent_std()
    return raw, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=None, help="default: the workflow's steps")
    ap.add_argument("--cfg", type=float, default=None, help="default: the workflow's cfg")
    ap.add_argument("--seed", type=int, default=None, help="default: the workflow's seed")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--tag", default=None, help="default: full, or fullref with --ref")
    ap.add_argument("--out", default=None,
                    help="output dir override (default: tests/fixtures/large)")
    ap.add_argument("--runs", type=int, default=2, help="2 stores a run-to-run noise floor")
    ap.add_argument("--no-vae", action="store_true")
    ap.add_argument("--ref", action="store_true",
                    help="the reference-image workflow: grey1024 conditions both the TE and the DiT")
    args = ap.parse_args()
    if args.ref:
        if args.tag is None:
            args.tag = "fullref"

    device = comfy_env.setup()
    import comfy.sd  # noqa: E402

    wf_path = os.path.join(ROOT, "tests", "fixtures",
                           "workflow_reference.json" if args.ref else "workflow_txt2img.json")
    pos_text, neg_text, wf_seed, wf_steps, wf_cfg = prompts_from_workflow(wf_path)
    seed = wf_seed if args.seed is None else args.seed
    steps = wf_steps if args.steps is None else args.steps
    cfg = wf_cfg if args.cfg is None else args.cfg

    t_te = time.perf_counter()
    clip = comfy_env.load_clip()
    if args.ref:
        pos, neg = encode_with_ref(clip, pos_text, neg_text)
    else:
        pos = comfy_env.encode(clip, pos_text)
        neg = comfy_env.encode(clip, neg_text)
    te_ms = (time.perf_counter() - t_te) * 1000.0
    del clip  # 8-9 GB of TE weights; free before the diffusion model loads

    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)

    capture = {}
    latents, sample_ms = [], []
    for i in range(args.runs):
        lat, dt = run_sample(patcher, pos, neg, args.size, steps, cfg, seed,
                             capture=capture if i == 0 else None)
        latents.append(lat)
        sample_ms.append(dt * 1000.0)

    result = {}
    timings = {"te_ms": te_ms, "sample_ms": sample_ms}
    if args.tag is None:
        args.tag = "full"

    os.makedirs(args.out or OUTDIR, exist_ok=True)
    # "latent_raw" is the sampler's own space (the C++ sampler compares in it); "latent"
    # is the denormalized form the VAE consumes. The encoded contexts ride along because
    # the TE forward is deterministic within a process but not across runs: every
    # comparison that reuses this fixture must condition on THESE tensors, not on a
    # separately dumped context, or the bf16 boundary flips dominate the comparison.
    tensors = {"latent_raw": latents[0].contiguous(),
               "latent": (latents[0] * latent_std() + latent_mean()).contiguous(),
               "context_pos": pos[0][0].detach().float().cpu().contiguous(),
               "context_neg": neg[0][0].detach().float().cpu().contiguous()}
    if args.ref:
        tensors["ref_latent"] = pos[0][1]["reference_latents"][0].detach().float().cpu()
    for key in ("x_bf16", "t_bf16", "ctx_bf16", "out_bf16", "x_fp32", "den_fp32"):
        if key in capture:
            tensors[key] = capture[key].contiguous()
    if args.runs > 1:
        tensors["latent_run2_raw"] = latents[1].contiguous()
    latent_path = os.path.join(args.out or OUTDIR, f"{args.tag}_latent.safetensors")
    save_file(tensors, latent_path)
    result["latent_path"] = latent_path
    if args.runs > 1:
        result["run_to_run_max_abs"] = (latents[0] - latents[1]).abs().max().item()

    if not args.no_vae:
        import comfy.utils
        # The VAELoader node's exact construction path; VAE() takes the state dict, not a path.
        vae_sd, metadata = comfy.utils.load_torch_file(comfy_env.VAE_PATH, return_metadata=True)
        vae = comfy.sd.VAE(sd=vae_sd, metadata=metadata)
        vae.throw_exception_if_invalid()
        t_vae = time.perf_counter()
        with torch.no_grad():
            image = vae.decode((latents[0] * latent_std() + latent_mean()).to(device))
        timings["vae_ms"] = (time.perf_counter() - t_vae) * 1000.0
        # vae.decode returns (B,H,W,C) float in [0,1]; SaveImage stores HWC uint8.
        png_path = os.path.join(args.out or OUTDIR,
                                {"full": "baseline.png", "fullref": "baseline_ref.png"}.get(
            args.tag, f"{args.tag}.png"))
        save_png(image, png_path)
        result["png_path"] = png_path
        timings["image_shape"] = list(image.shape)

    meta = {
        "steps": steps, "cfg": cfg, "seed": seed, "size": args.size,
        "sampler": "euler", "scheduler": "simple", "denoise": 1.0,
        "prompt_source": "workflow_reference.json" if args.ref else "workflow_txt2img.json",
        "timings": timings,
        **result,
    }
    meta_path = os.path.join(args.out or OUTDIR, f"{args.tag}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
