#!/usr/bin/env python3
"""One real img2img DiT step at the sampler's shapes (M=8250), with per-stage captures.

Run from the ComfyUI directory with the venv:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_dit_ref.py

Writes tests/fixtures/large/dit_ref_step.safetensors for the test_dit bitwise case. Run it
TWICE (run 2 with --cond tests/fixtures/large/ref_cond.safetensors, written by run 1) and
compare the two outputs bitwise: the DiT stage is deterministic if and only if every tensor
matches. Run 2 conditions on the exact TE tensors run 1 saw — the TE is only
within-process deterministic. The default --out already holds the merged fixture.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/yliu/repos/draw.cpp/tools/align")
import comfy_env  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(OUTDIR, "dit_ref_step_full.safetensors"))
    ap.add_argument("--cond", default=None, help="conditioning safetensors from run 1")
    ap.add_argument("--steps", type=int, default=1)
    args = ap.parse_args()

    device = comfy_env.setup()
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    import comfy.quant_ops

    wf_path = os.path.join(ROOT, "tests", "fixtures", "workflow_reference.json")
    import dump_sample

    pos_text, neg_text, wf_seed, wf_steps, wf_cfg = dump_sample.prompts_from_workflow(wf_path)

    if args.cond:
        cond = load_file(args.cond)

        def rebuild(name, slots_name):
            ctx = cond[name]
            if ctx.dim() == 2:
                ctx = ctx.unsqueeze(0)
            ref = cond["ref_latent"]
            if ref.dim() == 3:
                ref = ref.unsqueeze(0)
            slots = cond[slots_name].tolist()
            extra = {"reference_latents": [ref.to(device=device, dtype=torch.float32)]}
            if slots and slots[0] >= 0:
                extra["image_slots"] = slots
            return [(ctx.to(device=device, dtype=torch.bfloat16), extra)]

        pos = rebuild("context_pos", "slots_pos")
        neg = rebuild("context_neg", "slots_neg")
    else:
        clip = comfy_env.load_clip()
        pos, neg = dump_sample.encode_with_ref(clip, pos_text, neg_text)
        del clip
        comfy.model_management.soft_empty_cache()
        save_file({
            "context_pos": pos[0][0].detach().float().cpu().contiguous(),
            "context_neg": neg[0][0].detach().float().cpu().contiguous(),
            "ref_latent": pos[0][1]["reference_latents"][0].detach().float().cpu(),
            "slots_pos": torch.tensor(pos[0][1].get("image_slots", [-1]), dtype=torch.int32),
            "slots_neg": torch.tensor(neg[0][1].get("image_slots", [-1]), dtype=torch.int32),
        }, os.path.join(OUTDIR, "ref_cond.safetensors"))

    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)

    import comfy.ldm.qwen_image21.model as qm

    cap = {}
    backend_log = []

    orig_build = qm.QwenImage21Transformer2DModel.build_sequence

    def build_sequence(self, x, ctx, refs, slots):
        hidden, pe, segments = orig_build(self, x, ctx, refs, slots)
        if "hidden" not in cap:
            cap["hidden"] = hidden.detach().clone().cpu()
            cap["pe"] = pe.detach().clone().cpu()
            cap["prefix_len"] = torch.tensor([segments[-1][0] if segments else 0])
        return hidden, pe, segments

    qm.QwenImage21Transformer2DModel.build_sequence = build_sequence

    orig_block = qm.QwenImage21TransformerBlock.forward

    def block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        if "block0_in" not in cap:
            cap["block0_in"] = x.detach().clone().cpu()
        return orig_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options)

    qm.QwenImage21TransformerBlock.forward = block_forward

    reg = type(comfy.quant_ops.ck.registry)
    orig_get = reg.get_implementation

    def get_implementation(self, func_name, backend=None, kwargs=None):
        impl = orig_get(self, func_name, backend, kwargs)
        if func_name == "rms_rope":
            backend_log.append(getattr(impl, "__module__", "?"))
        return impl

    reg.get_implementation = get_implementation

    import comfy_kitchen as ck

    orig_rms_rope = ck.rms_rope

    def rms_rope_probe(q, k, freqs_cis, q_scale, k_scale=None, epsilon=1e-6):
        out_q, out_k = orig_rms_rope(q, k, freqs_cis, q_scale, k_scale, epsilon)
        if "rms_q_in" not in cap:
            cap["rms_q_in"] = q.detach().clone().cpu()
            cap["rms_k_in"] = k.detach().clone().cpu()
            cap["rms_pe"] = freqs_cis.detach().clone().cpu()
            cap["rms_qs"] = q_scale.detach().clone().cpu()
            cap["rms_ks"] = (q_scale if k_scale is None else k_scale).detach().clone().cpu()
            cap["rms_q_out"] = out_q.detach().clone().cpu()
            cap["rms_k_out"] = out_k.detach().clone().cpu()
        return out_q, out_k

    ck.rms_rope = rms_rope_probe

    orig_fwd = qm.QwenImage21Transformer2DModel._forward
    fwd_n = [0]

    def fwd(self, x, timesteps, context, *a, **kw):
        out = orig_fwd(self, x, timesteps, context, *a, **kw)
        if fwd_n[0] < 50:
            i = fwd_n[0]
            cap[f"x{i}"] = x.detach().clone().cpu()
            cap[f"timesteps{i}"] = timesteps.detach().clone().cpu()
            cap[f"out{i}"] = out.detach().clone().cpu()
        fwd_n[0] += 1
        if "x" not in cap:
            cap["x"] = x.detach().clone().cpu()
            cap["timesteps"] = timesteps.detach().clone().cpu()
            cap["context"] = context.detach().clone().cpu()
            cap["out"] = out.detach().clone().cpu()
        return out

    qm.QwenImage21Transformer2DModel._forward = fwd

    latent = torch.zeros([1, 64, 64, 64], dtype=torch.float32, device="cpu")
    noise = comfy.sample.prepare_noise(latent, wf_seed)
    diffusion_model = patcher.get_model_object("diffusion_model")
    # The sampler's pre_run re-enables the prefix cache, but this fixture pins the
    # full-sequence forward (the no-cache semantics) - since 1d61dcc3 a cache-on run
    # would capture the split passes instead. Block the selection outright.
    orig_can = qm.QwenImage21Transformer2DModel.can_cache_prefix
    qm.QwenImage21Transformer2DModel.can_cache_prefix = lambda self, to: False
    print("prefix_cache_enabled:", getattr(diffusion_model, "prefix_cache_enabled", None))
    with torch.no_grad():
        comfy.sample.sample(patcher, noise=noise, steps=args.steps, cfg=wf_cfg,
                            sampler_name="euler", scheduler="simple",
                            positive=pos, negative=neg, latent_image=latent,
                            denoise=1.0, seed=wf_seed)
    qm.QwenImage21Transformer2DModel.can_cache_prefix = orig_can
    print("n_forwards:", fwd_n[0])
    print("prefix_cache after:", getattr(diffusion_model, "prefix_cache", None) is not None)

    tensors = {k: v.contiguous() for k, v in cap.items() if torch.is_tensor(v)}
    save_file(tensors, args.out)
    # The test consumes a trimmed key set; keep the full capture next to it for diffing.
    cond_path = os.path.join(OUTDIR, "ref_cond.safetensors")
    cond = load_file(cond_path) if os.path.exists(cond_path) else {}
    trimmed = {
        "x": tensors["x"], "timesteps": tensors["timesteps"], "context": tensors["context"],
        "hidden": tensors["hidden"], "pe": tensors["pe"], "out": tensors["out"],
        "rms_q_in": tensors["rms_q_in"], "rms_pe": tensors["rms_pe"], "rms_qs": tensors["rms_qs"],
        "rms_ks": tensors["rms_ks"], "rms_q_out": tensors["rms_q_out"],
        "rms_k_in": tensors["rms_k_in"], "rms_k_out": tensors["rms_k_out"],
        "ref_latent": cond["ref_latent"], "slots": cond["slots_pos"],
        "prefix_len": tensors["prefix_len"],
    }
    save_file(trimmed, os.path.join(OUTDIR, "dit_ref_step.safetensors"))
    print(json.dumps({
        "out": args.out,
        "keys": sorted(tensors.keys()),
        "x_shape": list(tensors["x"].shape),
        "hidden_shape": list(tensors["hidden"].shape),
        "rms_backend": backend_log[:2],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
