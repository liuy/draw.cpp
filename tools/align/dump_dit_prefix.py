#!/usr/bin/env python3
"""The prefix-KV split DiT fixtures (new-stack semantics, 1d61dcc3+).

Runs the real sampler with the prefix cache on and captures, for the first
(cond) forward of step 1 (the split: prefix pass + target pass) and of step 2
(the cached target-only pass):

  x / timesteps / context (and ref latent + slots with --ref)  the exact inputs
  hidden / pe                                                  build_sequence output
  prefix_b{i}_in/_out                                          the prefix pass, per block
  kv{i}_k / _v                                                 the cached K/V, per block
  target_b{i}_in/_out                                          the target pass, per block
  out / out2                                                   the forward outputs

Per-block captures ride a call counter keyed on the forward ordinal: step 1's
cond forward calls each block twice (prefix pass, then target pass), step 2's
once. img2img (--ref) trims the per-block set (the tensors are 34-68 MB each).

    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_dit_prefix.py [--ref]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/yliu/repos/draw.cpp/tools/align")
import comfy_env  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", action="store_true", help="img2img conditioning (grey1024)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tag = "ref" if args.ref else "t2i"
    out_path = args.out or os.path.join(OUTDIR, f"dit_prefix_{tag}.safetensors")

    device = comfy_env.setup()
    import comfy.model_management
    import comfy.sample
    import comfy.sd

    import dump_sample

    wf = os.path.join(ROOT, "tests", "fixtures",
                      "workflow_reference.json" if args.ref else "workflow_txt2img.json")
    pos_text, neg_text, wf_seed, wf_steps, wf_cfg = dump_sample.prompts_from_workflow(wf)

    clip = comfy_env.load_clip()
    if args.ref:
        pos, neg = dump_sample.encode_with_ref(clip, pos_text, neg_text)
    else:
        pos = comfy_env.encode(clip, pos_text)
        neg = comfy_env.encode(clip, neg_text)
    del clip
    comfy.model_management.soft_empty_cache()

    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)

    import comfy.ldm.qwen_image21.model as qm
    from comfy.ldm.wan import model_animate2

    cap = {}
    fwd_n = [0]
    # The prefix rows are tiny for txt2img (52 x 4096) so every block gets the prefix
    # capture; the target rows are 4096 x 4096 per tensor, so only three blocks.
    prefix_blocks = set(range(32)) if not args.ref else {0, 16, 31}
    target_blocks = {0, 16, 31}

    orig_fwd = qm.QwenImage21Transformer2DModel._forward

    def fwd(self, x, timesteps, context, *a, **kw):
        i = fwd_n[0]
        fwd_n[0] += 1
        if i == 0:
            cap["x"] = x.detach().clone().cpu()
            cap["timesteps"] = timesteps.detach().clone().cpu()
            cap["context"] = context.detach().clone().cpu()
        if i == 2:  # step 2's cond forward: the cached target-only pass
            cap["x2"] = x.detach().clone().cpu()
            cap["timesteps2"] = timesteps.detach().clone().cpu()
        out = orig_fwd(self, x, timesteps, context, *a, **kw)
        if i == 0:
            cap["out"] = out.detach().clone().cpu()
        if i == 2:
            cap["out2"] = out.detach().clone().cpu()
        return out

    qm.QwenImage21Transformer2DModel._forward = fwd

    orig_build = qm.QwenImage21Transformer2DModel.build_sequence

    def build_sequence(self, x, ctx, refs, slots):
        hidden, pe, segments = orig_build(self, x, ctx, refs, slots)
        if "hidden" not in cap:
            cap["hidden"] = hidden.detach().clone().cpu()
            cap["pe"] = pe.detach().clone().cpu()
            cap["prefix_len"] = torch.tensor([hidden.shape[1] - x.shape[-2] * x.shape[-1]])
            cap["segments"] = [(int(s), int(e), m is None) for s, e, m in segments]
        return hidden, pe, segments

    qm.QwenImage21Transformer2DModel.build_sequence = build_sequence

    orig_block = qm.QwenImage21TransformerBlock.forward
    call_ctr = {}

    def block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        i = transformer_options.get("block_index", -1)
        f = fwd_n[0] - 1
        n = call_ctr.get((f, i), 0)
        call_ctr[(f, i)] = n + 1
        out = orig_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        if f == 0 and i in prefix_blocks and n == 0:
            cap[f"prefix_b{i}_in"] = x.detach().clone().cpu()
            cap[f"prefix_b{i}_out"] = out.detach().clone().cpu()
        if f == 0 and i in target_blocks and n == 1:
            cap[f"target_b{i}_in"] = x.detach().clone().cpu()
            cap[f"target_b{i}_out"] = out.detach().clone().cpu()
        if f == 2 and i == 0:
            cap["target2_b0_in"] = x.detach().clone().cpu()
        return out

    qm.QwenImage21TransformerBlock.forward = block_forward

    # The cached K/V: PoseBranchCache.put receives stack([k, v]) per block during the
    # prefix pass of forward 0.
    orig_put = model_animate2.PoseBranchCache.put

    def put(self, i, t):
        if fwd_n[0] - 1 == 0 and i in prefix_blocks:
            cap[f"kv{i}_k"] = t[:, 0].detach().clone().cpu()
            cap[f"kv{i}_v"] = t[:, 1].detach().clone().cpu()
        return orig_put(self, i, t)

    model_animate2.PoseBranchCache.put = put

    latent = torch.zeros([1, 64, 64, 64], dtype=torch.float32, device="cpu")
    noise = comfy.sample.prepare_noise(latent, wf_seed)
    diffusion = patcher.get_model_object("diffusion_model")
    print("prefix_cache_enabled:", diffusion.prefix_cache_enabled)
    with torch.no_grad():
        comfy.sample.sample(patcher, noise=noise, steps=2, cfg=wf_cfg,
                            sampler_name="euler", scheduler="simple",
                            positive=pos, negative=neg, latent_image=latent,
                            denoise=1.0, seed=wf_seed)
    print("n_forwards:", fwd_n[0])
    print("store:", diffusion.prefix_cache.store_device if diffusion.prefix_cache else None)

    if args.ref:
        cap["ref_latent"] = pos[0][1]["reference_latents"][0].detach().float().cpu()
        slots = pos[0][1].get("image_slots", [-1])
        cap["slots"] = torch.tensor(slots if isinstance(slots, list) else [slots],
                                    dtype=torch.int32)

    tensors = {k: v.contiguous() for k, v in cap.items() if torch.is_tensor(v)}
    save_file(tensors, out_path)
    print(json.dumps({
        "out": out_path, "n_keys": len(tensors), "prefix_len": cap["prefix_len"].item(),
        "segments": cap["segments"], "n_forwards": fwd_n[0],
    }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
