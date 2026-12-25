#!/usr/bin/env python3
"""One real DiT step: inputs, output, the rope table, the segment masks and block 0's input.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_dit.py
    DRAW_ALIGN_DEVICE=cpu ...   # if the GPU is busy

The diffusion model is called directly with the dtypes BaseModel._apply_model would give it
(xc bf16, t bf16, context bf16), so the fixture pins the DiT itself rather than the sampler
around it. sigma = 1.0 is the first step of the 25-step simple schedule.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")
OUT = os.path.join(OUTDIR, "dit_step.safetensors")
META = os.path.join(ROOT, "tests", "fixtures", "dit_meta.json")
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")

SIGMA = 1.0


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=None, help="latent side; default DRAW_DIT_SIDE or 64")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--meta", default=META)
    args = ap.parse_args()

    import comfy.ldm.qwen_image21.model as qm
    import comfy.model_management
    import comfy.sd

    with open(WORKFLOW) as f:
        wf = json.load(f)
    te_node = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")
    pos_text = te_node["inputs"]["prompt"]

    clip = comfy_env.load_clip()
    context = comfy_env.encode(clip, pos_text)[0][0]
    # The TE is 8-9 GB of weights; free it before the DiT is loaded.
    del clip
    comfy.model_management.soft_empty_cache()

    device = comfy.model_management.get_torch_device()
    dtype = torch.bfloat16

    captured = {}
    block_index = [0]

    orig_build = qm.QwenImage21Transformer2DModel.build_sequence

    def build_sequence(self, x, ctx, refs, slots):
        hidden, pe, segments = orig_build(self, x, ctx, refs, slots)
        captured["hidden"] = hidden.detach().clone().cpu()
        captured["pe"] = pe.detach().clone().cpu()
        captured["segments"] = [(int(s), int(e), m is None) for s, e, m in segments]
        masks = [m for _, _, m in segments if m is not None]
        if masks:
            captured["mask0"] = masks[0].detach().clone().cpu()
        return hidden, pe, segments

    orig_block = qm.QwenImage21TransformerBlock.forward

    def block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        first = block_index[0] == 0
        if first:
            captured["block0_in"] = x.detach().clone().cpu()
            # Bisect aids: the block's modulation split and each sub-layer's output, so a
            # mismatching block can be walked op by op on the C++ side. _split_rows gives
            # (p[-1:] for t=0, p[:-1] for t); unsplit puts the sampled-t row first, the way
            # modulation(temb).chunk(4) laid it out.
            scale1, gate1, scale2, gate2, zero = mod
            def unsplit(pair):
                t0, t = pair
                return torch.cat([t, t0], dim=0).squeeze(1)
            captured["mod"] = torch.cat([unsplit(scale1), unsplit(gate1), unsplit(scale2), unsplit(gate2)], dim=-1).detach().clone().cpu()
            def save_mod_input(mod_name, module, inp, out):
                captured[mod_name] = inp[0].detach().clone().cpu()
                captured[mod_name + "_out"] = out.detach().clone().cpu()
            self.attn.register_forward_hook(lambda m, i, o: save_mod_input("block0_attn_in", m, i, o))
            self.img_mlp.register_forward_hook(lambda m, i, o: save_mod_input("block0_mlp_in", m, i, o))
        out = orig_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        captured[f"block{block_index[0]}_out"] = out.detach().clone().cpu()
        if first:
            captured["block0_out"] = out.detach().clone().cpu()
        block_index[0] += 1
        return out

    orig_fwd = qm.QwenImage21Transformer2DModel._forward

    def fwd(self, x, timesteps, context, *a, **kw):
        captured["x"] = x.detach().clone().cpu()
        captured["timesteps"] = timesteps.detach().clone().cpu()
        captured["context"] = context.detach().clone().cpu()
        out = orig_fwd(self, x, timesteps, context, *a, **kw)
        captured["out"] = out.detach().clone().cpu()
        return out

    qm.QwenImage21Transformer2DModel.build_sequence = build_sequence
    qm.QwenImage21TransformerBlock.forward = block_forward
    qm.QwenImage21Transformer2DModel._forward = fwd

    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)
    diffusion = patcher.get_model_object("diffusion_model")

    # The tail layer: its output is the post-adaln hidden that proj_out consumes.
    diffusion.norm_out.register_forward_hook(
        lambda m, i, o: captured.__setitem__("norm_out_out", o.detach().clone().cpu()))

    # DRAW_DIT_SIDE lets an API check run in seconds instead of minutes.
    side = args.side or int(os.environ.get("DRAW_DIT_SIDE", "64"))
    torch.manual_seed(99)
    x = torch.randn([1, 64, side, side], device=device, dtype=torch.float32).to(dtype)
    t = torch.tensor([SIGMA], device=device, dtype=torch.float32).to(dtype)
    ctx = context.to(device=device, dtype=dtype)

    with torch.no_grad():
        out = diffusion(x, t, context=ctx)

    captured.setdefault("out", out.detach().clone().cpu())

    meta = {
        "sigma": SIGMA,
        "x_shape": list(captured["x"].shape),
        "context_shape": list(captured["context"].shape),
        "timesteps": captured["timesteps"].flatten().tolist(),
        "out_shape": list(captured["out"].shape),
        "pe_shape": list(captured["pe"].shape),
        "hidden_shape": list(captured["hidden"].shape),
        "block0_in_shape": list(captured["block0_in"].shape),
        "block0_out_shape": list(captured["block0_out"].shape),
        "segments": captured["segments"],
        "mask0_shape": list(captured["mask0"].shape) if "mask0" in captured else None,
        "n_blocks_seen": block_index[0],
        "device": str(device),
    }

    tensors = {k: v for k, v in captured.items() if torch.is_tensor(v)}
    for k in list(tensors):
        tensors[k] = tensors[k].contiguous()
    # The mask is bool; safetensors has no bool dtype, so store it as uint8.
    if "mask0" in tensors:
        tensors["mask0"] = tensors["mask0"].to(torch.uint8)

    os.makedirs(OUTDIR, exist_ok=True)
    save_file(tensors, args.out, metadata={"format": "pt"})
    with open(args.meta, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {args.out}")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
