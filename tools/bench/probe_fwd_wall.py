#!/usr/bin/env python3
"""One-off probe (round 28): per-forward wall time of comfy's _apply_model under the
full-native patch, sync-bracketed like draw.cpp's DRAW_PROFILE phase timing. Answers
where the 5% machine-level gap lives: inside the forwards, or in the per-sample
overhead around them (model load / glue). Run from the ComfyUI directory:
    cd ~/apps/ComfyUI && CK_FULL_NATIVE=1 venv214/bin/python \
        <repo>/tools/bench/probe_fwd_wall.py --runs 2
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "align"))

sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "bench"))
import full_native_patch  # noqa: E402

full_native_patch.apply()

import comfy_env  # noqa: E402  # puts the ComfyUI cwd on sys.path before comfy imports

import torch  # noqa: E402

import comfy.sample  # noqa: E402
import comfy.model_base  # noqa: E402

comfy_env.setup()

calls = {"n": 0, "ms": 0.0, "shapes": []}
base_apply = comfy.model_base.BaseModel._apply_model


def apply_model(self, x, t, *a, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    den = base_apply(self, x, t, *a, **kw)
    torch.cuda.synchronize()
    calls["ms"] += (time.perf_counter() - t0) * 1000.0
    calls["n"] += 1
    if len(calls["shapes"]) < 4:
        calls["shapes"].append(tuple(x.shape))
    return den


comfy.model_base.BaseModel._apply_model = apply_model


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=25)
    args = ap.parse_args()

    t_te = time.perf_counter()
    clip = comfy_env.load_clip()
    pos = comfy_env.encode(clip, "动漫风格猫女头像特写，fluffy 银白色猫耳，琥珀色大眼睛，银白色长发，温柔微笑，精致脸庞，纯白色背景，高质量动漫插画")
    neg = comfy_env.encode(clip, "复杂背景，阴影，渐变，多个主体，文字，水印，低质量")
    te_ms = (time.perf_counter() - t_te) * 1000.0
    del clip

    import comfy.sd
    t_load = time.perf_counter()
    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)
    load_ms = (time.perf_counter() - t_load) * 1000.0

    for run in range(args.runs):
        calls["n"] = 0
        calls["ms"] = 0.0
        calls["shapes"].clear()
        latent = torch.zeros([1, 64, 64, 64], dtype=torch.float32, device="cpu")
        noise = comfy.sample.prepare_noise(latent, 42)
        t0 = time.perf_counter()
        comfy.sample.sample(patcher, noise=noise, steps=args.steps, cfg=2.5,
                            sampler_name="euler", scheduler="simple",
                            positive=pos, negative=neg, latent_image=latent,
                            denoise=1.0, seed=42)
        dt = (time.perf_counter() - t0) * 1000.0
        fw = calls["ms"]
        n = calls["n"]
        print(f"run{run + 1}: sample {dt:.0f} ms ({dt / 1000.0 / args.steps:.2f} s/it) | "
              f"{n} forwards, {fw:.0f} ms total, {fw / max(n, 1):.1f} ms/forward | "
              f"around-forwards {dt - fw:.0f} ms | shapes {calls['shapes'][:2]}")
    print(f"te {te_ms:.0f} ms, dit patcher build {load_ms:.0f} ms")


if __name__ == "__main__":
    main()
