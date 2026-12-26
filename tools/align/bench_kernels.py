#!/usr/bin/env python3
"""Op-level microbench: comfy_kitchen eager / triton / native(_C.so) fused kernels at the
real Qwen-Image-2.1 DiT shapes, CUDA-event timed. Our C++ side is measured by the
`bench_ops` tool with the identical methodology; pass its JSON via --ours-json to merge
into one table with per-sample impact.

Shapes from tests/fixtures/large/dit_ref_step.safetensors (M=8250) and the txt2img
variant (M=4148): rms_rope q/k (1, M, 32, 128) bf16 + pe (1, M, 1, 64, 2, 2) fp32,
adaln (1, M, 4096) bf16, swiglu chain (M, 24576) -> (M, 12288) bf16.

Reachability notes (round 12 probe): in a fresh process all three backends register
(native _EXT_AVAILABLE=True; triton 3.8.0 present). ComfyUI's runtime disables cuda
(comfy/quant_ops.py: cu126 < cu130) and triton (opt-in --enable-triton-backend), so the
served path today is eager with dispatch overhead — that state is replicated for the
"eager(dispatch)" rows.

Run:
    cd ~/apps/ComfyUI && CUDA_VISIBLE_DEVICES=0 ./venv214/bin/python \
        ~/repos/draw.cpp/tools/align/bench_kernels.py [--ours-json /tmp/bench_ops.json]
"""
import argparse
import importlib
import json
import statistics

import torch

WARMUP = 10
ITERS = 50

M_TXT = 4148   # txt2img: 52 text + 4096 target
M_IMG = 8250   # img2img: 58 text + 4096 ref + 4096 target
HEADS = 32
HEAD_DIM = 128
DIM = 4096
MLP_RAW = 24576  # [gate | up] fused gate_up projection
GROUP = 256


def cuda_time_us(fn):
    """Median per-call time in µs over ITERS launches, one event pair per call,
    stream synced between calls so each launch is measured in isolation."""
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(ITERS):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    return statistics.median(times)


def bench(op, shape, impl, fn, rows):
    us = cuda_time_us(fn)
    rows.append({"op": op, "shape": shape, "impl": impl, "us": round(us, 2)})
    print(f"{op:10s} {shape:12s} {impl:18s} {us:9.2f} µs", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours-json", default=None, help="bench_ops JSON to merge into the table")
    ap.add_argument("--out", default="/tmp/bench_kernels.json")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    torch.manual_seed(0)
    rows = []

    import comfy_kitchen as ck
    from comfy_kitchen.backends import cuda as cuda_backend
    from comfy_kitchen.backends._activations import apply_input_act
    from comfy_kitchen.backends.eager.quantization import quantize_and_rotate_rowwise
    # importlib: eager/__init__ re-exports the adaln *function*, shadowing the submodule
    eager_rope = importlib.import_module("comfy_kitchen.backends.eager.rope")
    eager_adaln = importlib.import_module("comfy_kitchen.backends.eager.adaln")
    from comfy_kitchen.backends.triton.quantization import triton_quantize_and_rotate_rowwise
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    from comfy_kitchen.registry import registry

    print("backends:", json.dumps(
        {name: {"available": s["available"], "disabled": s["disabled"]}
         for name, s in ck.list_backends().items()}), flush=True)

    def adaln_inputs(M):
        x = torch.randn(1, M, DIM, dtype=torch.bfloat16, device=device)
        scale = torch.randn(1, 1, DIM, dtype=torch.bfloat16, device=device)
        shift = torch.randn(1, 1, DIM, dtype=torch.bfloat16, device=device)
        return x, scale, shift

    # The served configuration (what a real ComfyUI run pays): cuda disabled by
    # comfy/quant_ops.py under cu126, triton opt-in off — the public ops dispatch to
    # eager with registry validation on every call.
    ck.disable_backend("cuda")
    ck.disable_backend("triton")
    for M in (M_TXT, M_IMG):
        q = torch.randn(1, M, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
        k = torch.randn_like(q)
        pe = torch.randn(1, M, 1, HEAD_DIM // 2, 2, 2, dtype=torch.float32, device=device)
        qs = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
        x, scale, shift = adaln_inputs(M)
        bench("rms_rope", f"M={M}", "eager(dispatch)",
              lambda: ck.rms_rope(q, k, pe, qs, qs, 1e-6), rows)
        bench("adaln", f"M={M}", "eager(dispatch)",
              lambda: ck.adaln(x, scale, shift, 1e-6), rows)
    ck.enable_backend("cuda")
    ck.enable_backend("triton")

    native_rms_rope = registry.get_implementation("rms_rope", backend="cuda")
    native_adaln = registry.get_implementation("adaln", backend="cuda")
    triton_rms_rope = registry.get_implementation("rms_rope", backend="triton")
    triton_adaln = registry.get_implementation("adaln", backend="triton")

    for M in (M_TXT, M_IMG):
        q = torch.randn(1, M, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
        k = torch.randn_like(q)
        pe = torch.randn(1, M, 1, HEAD_DIM // 2, 2, 2, dtype=torch.float32, device=device)
        qs = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=device)
        shape = f"M={M}"
        bench("rms_rope", shape, "eager(direct)",
              lambda: eager_rope.rms_rope(q, k, pe, qs, qs, 1e-6), rows)
        bench("rms_rope", shape, "triton",
              lambda: triton_rms_rope(q, k, pe, qs, qs, 1e-6), rows)
        bench("rms_rope", shape, "native",
              lambda: native_rms_rope(q, k, pe, qs, qs, 1e-6), rows)

        x, scale, shift = adaln_inputs(M)
        bench("adaln", shape, "eager(direct)",
              lambda: eager_adaln.adaln(x, scale, shift, 1e-6), rows)
        bench("adaln", shape, "triton",
              lambda: triton_adaln(x, scale, shift, 1e-6), rows)
        bench("adaln", shape, "native",
              lambda: native_adaln(x, scale, shift, 1e-6), rows)

        xu = torch.randn(M, MLP_RAW, dtype=torch.bfloat16, device=device)
        h = _build_hadamard(GROUP, device=device, dtype=torch.bfloat16)
        bench("swiglu_q", shape, "eager",
              lambda: quantize_and_rotate_rowwise(apply_input_act(xu, "swiglu"), h, GROUP), rows)
        bench("swiglu_q", shape, "triton",
              lambda: triton_quantize_and_rotate_rowwise(apply_input_act(xu, "swiglu"), h, GROUP),
              rows)
        bench("swiglu_q", shape, "native",
              lambda: cuda_backend.quantize_int8_rowwise_convrot64(
                  xu, GROUP, 0, "swiglu", None, 0.0), rows)

    # The prefix-row adaln re-run over text+reference rows (model.py:121): img2img pays
    # 4154 rows twice per block, txt2img only 52.
    for P in (4154, 52):
        x, scale, shift = adaln_inputs(P)
        shape = f"prefix={P}"
        bench("adaln", shape, "eager(direct)",
              lambda: eager_adaln.adaln(x, scale, shift, 1e-6), rows)
        bench("adaln", shape, "triton",
              lambda: triton_adaln(x, scale, shift, 1e-6), rows)
        bench("adaln", shape, "native",
              lambda: native_adaln(x, scale, shift, 1e-6), rows)

    with open(args.out, "w") as f:
        json.dump(rows, f, indent=1)

    if args.ours_json:
        with open(args.ours_json) as f:
            # the {} sentinel absorbs bench_ops' last-row trailing comma
            rows = rows + [r for r in json.load(f) if r]

    # Per 25-step sample: 50 forwards (cond+uncond) x 32 blocks. rms_rope and swiglu run
    # once per block; adaln runs on full M twice per block plus once per forward for the
    # tail (model.py:351), and the prefix rows are redone twice per block (model.py:121).
    # DiT total per sample: 44.3 s / 50 forwards ≈ 884 ms/forward (round-8 measurement).
    BLOCKS, FORWARDS, SAMPLE_DIT_MS = 32, 50, 44_300.0
    img2img = [r for r in rows if r["shape"] in ("M=8250", "prefix=4154")]
    print(f"\n{'op':10s} {'shape':12s} {'impl':18s} {'µs':>9s} {'ms/sample':>10s} {'%DiT':>7s}")
    for r in img2img:
        if r["op"] == "adaln":
            calls = (2 * BLOCKS + 1 if r["shape"] == "M=8250" else 2 * BLOCKS) * FORWARDS
        else:
            calls = BLOCKS * FORWARDS
        ms = r["us"] * calls / 1000.0
        print(f"{r['op']:10s} {r['shape']:12s} {r['impl']:18s} {r['us']:9.2f} {ms:10.2f} "
              f"{100 * ms / SAMPLE_DIT_MS:6.2f}%")


if __name__ == "__main__":
    main()
