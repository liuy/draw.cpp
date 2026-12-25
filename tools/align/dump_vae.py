#!/usr/bin/env python3
"""Dump the Qwen-Image-2.1 VAE decode path for tests/test_vae.cpp.

Loads the checkpoint through ComfyUI's own VAE detection so the module graph and the
latent pre/post-processing are the real ones, then records the decoder stage outputs.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

VAE_PATH = os.path.expanduser(
    "~/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "..", "tests", "fixtures", "large", "vae.safetensors"))
    ap.add_argument("--latent", type=int, default=16, help="latent side length")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = comfy_env.setup()
    import comfy.sd  # noqa: E402
    import comfy.utils  # noqa: E402

    # The VAELoader node's construction path; VAE() takes the state dict, not a path.
    vae_sd, metadata = comfy.utils.load_torch_file(VAE_PATH, return_metadata=True)
    vae = comfy.sd.VAE(sd=vae_sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    vae.first_stage_model = vae.first_stage_model.to(device).eval()

    torch.manual_seed(args.seed)
    latent = torch.randn([1, 64, args.latent, args.latent], dtype=torch.float32,
                         device="cpu").to(device)

    records = {}

    def hook(name, module, inputs, output):
        records[name] = output.detach().float().cpu().clone()

    fsm = vae.first_stage_model
    handles = [fsm.decoder.conv1.register_forward_hook(lambda m, i, o: hook("conv1", m, i, o))]
    handles.append(fsm.decoder.middle.register_forward_hook(lambda m, i, o: hook("middle", m, i, o)))
    for i, blk in enumerate(fsm.decoder.upsamples):
        handles.append(blk.register_forward_hook(
            (lambda i: (lambda m, inp, o: hook(f"up{i}", m, inp, o)))(i)))
    handles.append(fsm.decoder.head.register_forward_hook(lambda m, i, o: hook("head", m, i, o)))

    processed = vae.process_latent_in(latent)
    with torch.no_grad():
        raw = fsm.decode(processed)
    for h in handles:
        h.remove()

    out = vae.process_latent_out(raw)
    out = torch.clamp(out, min=-1.0, max=1.0)

    tensors = {"latent": latent.float().cpu().contiguous(),
               "processed": processed.float().cpu().contiguous(),
               "image": out.float().cpu().contiguous()}
    for k, v in records.items():
        tensors["stage_" + k] = v.contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_file(tensors, args.out)

    meta = {
        "latent_shape": list(latent.shape),
        "image_shape": list(out.shape),
        "image_min": float(out.min()), "image_max": float(out.max()),
        "image_mean": float(out.mean()),
        "stages": {k: list(v.shape) for k, v in records.items()},
        "device": str(device),
    }
    meta_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "..", "vae_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
