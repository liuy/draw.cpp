#!/usr/bin/env python3
"""Dump the Qwen-Image-2.1 VAE *decode* path stage by stage (the counterpart of
dump_vae_encode_stages.py for task #1365). The input is the frozen final latent from a
sampler fixture (the exact fp32 tensor dump_sample.py fed vae.decode), so the decode
chain is reproducible without rerunning the sampler.

Records every decoder module's input AND output (original dtype, bf16 for weights-side
activations) plus the raw strides of each capture -- the decode runs strip_apply
(vae2_2.py:121-143) whenever a block's numel*scale^2 crosses 2^24, so identical module
names fire multiple times with windowed shapes; repeated firings get "#k" suffixes and
their shapes are the strip structure evidence.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && CUDA_VISIBLE_DEVICES=0 ./venv214/bin/python \
        <repo>/tools/align/dump_vae_decode_stages.py --stages-out /tmp/vaedec/py.safetensors
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=os.path.join(ROOT, "tests/fixtures/large/fullref_latent.safetensors"))
    ap.add_argument("--key", default="latent", help="fixture key holding the fp32 VAE input")
    ap.add_argument("--fixture-out", default=os.path.join(ROOT, "tests/fixtures/large/vae_decode.safetensors"),
                    help="the bitwise test fixture: latent input + raw WanVAE.decode output")
    ap.add_argument("--stages-out", default=None, help="optional full per-op stage dump")
    args = ap.parse_args()

    device = comfy_env.setup()
    import comfy.sd  # noqa
    import comfy.utils  # noqa

    z = load_file(args.fixture)[args.key]
    # dump_sample.py:254-256: the VAELoader node's construction path (metadata rides along
    # so comfy_cast_weights sees the same checkpoint format).
    vae_sd, metadata = comfy.utils.load_torch_file(comfy_env.VAE_PATH, return_metadata=True)
    vae = comfy.sd.VAE(sd=vae_sd, metadata=metadata)
    vae.throw_exception_if_invalid()

    records = {}
    strides = {}
    counts = {}

    def key_in(name):
        # The firing index is per module and advanced by the OUTPUT capture only, so the
        # "in:" view and its module's output share one suffix.
        k = counts.get(name, 0)
        return "in:" + (name if k == 0 else f"{name}#{k}")

    def key_out(name):
        k = counts.get(name, 0)
        counts[name] = k + 1
        return name if k == 0 else f"{name}#{k}"

    def capture_input(name, module, inputs):
        t = inputs[0].detach()
        key = key_in(name)
        strides[key] = {"shape": list(t.shape), "stride": list(t.stride())}
        records[key] = t.cpu().clone().contiguous()

    def capture_output(name, module, inputs, output):
        t = output.detach()
        key = key_out(name)
        strides[key] = {"shape": list(t.shape), "stride": list(t.stride())}
        records[key] = t.cpu().clone().contiguous()

    fsm = vae.first_stage_model  # WanVAE
    handles = []
    for full_name, m in fsm.named_modules():
        if full_name == "" or full_name.startswith("encoder"):
            continue
        handles.append(m.register_forward_hook(
            lambda mod, i, o, n=full_name: capture_output(n, mod, i, o)))
        handles.append(m.register_forward_pre_hook(
            lambda mod, i, n=full_name: capture_input(n, mod, i)))

    # The exact tensors crossing WanVAE.decode: bf16 z (4D, the VAE wrapper's cast output)
    # and the raw bf16 image before sd.py's fp32 copy + process_output.
    orig_decode = fsm.decode

    def traced_decode(z_in):
        z_in = z_in.to(device=device, dtype=torch.bfloat16)
        key = key_out("z")
        strides[key] = {"shape": list(z_in.shape), "stride": list(z_in.stride())}
        records[key] = z_in.cpu().clone().contiguous()
        out = orig_decode(z_in)
        key = key_out("out")
        strides[key] = {"shape": list(out.shape), "stride": list(out.stride())}
        records[key] = out.cpu().clone().contiguous()
        return out

    fsm.decode = traced_decode
    with torch.no_grad():
        final = vae.decode(z.to(device))
    fsm.decode = orig_decode
    for h in handles:
        h.remove()
    records["final"] = final.contiguous()

    os.makedirs(os.path.dirname(os.path.abspath(args.fixture_out)), exist_ok=True)
    save_file({"latent": z.contiguous(), "out": records["out"], "final": records["final"]},
              args.fixture_out)
    print(f"wrote {args.fixture_out}")
    if args.stages_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.stages_out)), exist_ok=True)
        save_file(records, args.stages_out)
        with open(args.stages_out.replace(".safetensors", "_meta.json"), "w") as f:
            json.dump({"strides": strides, "fixture": args.fixture, "key": args.key}, f, indent=1)
        print(f"wrote {args.stages_out} ({len(records)} tensors)")


if __name__ == "__main__":
    main()
