#!/usr/bin/env python3
"""Round-18 Phase 0 probe: (a) native _C.so vs eager bitwise relation for the three ops
ComfyUI serves in eager mode, (b) differential confirmation of the ATen v2.14.0
vectorized layer_norm/rms_norm kernel (layer_norm_kernel.cu) reduction order by
emulating its exact thread/reduce geometry in fp32 torch ops and comparing bitwise
against at::rms_norm / at::layer_norm on the same GPU.

Conclusion of (a) decides the fused-kernel route: native == eager bitwise means the
served values are reproducible by any implementation of that value sequence, so a
single-pass fused kernel is value-safe by construction.
Conclusion of (b) is the spec the C++ fused kernels must implement.

Run (GPU must be free):
    CUDA_VISIBLE_DEVICES=0 ~/apps/ComfyUI/venv214/bin/python \
        ~/repos/draw.cpp/tools/bench/probe_native_eager.py > /tmp/probe.log 2>&1
"""
import importlib
import torch

dev = torch.device("cuda:0")
HEADS, HEAD_DIM, DIM, GROUP = 32, 128, 4096, 256
M = 8250
NT = 128  # ATen num_threads(): C10_WARP_SIZE(32) * 4; block = (32x, 4y)
VEC = 4   # layer_norm_kernel.cu vec_size


def bitwise_neq(a, b):
    if a.dtype == torch.bfloat16:
        return a.view(torch.int16) != b.view(torch.int16)
    if a.dtype == torch.float32:
        return a.view(torch.int32) != b.view(torch.int32)
    return a != b


def diff_report(name, a, b):
    neq = bitwise_neq(a, b)
    n = int(neq.sum())
    if n == 0:
        print(f"{name}: BITWISE EQUAL ({a.numel()} elems)")
        return True
    idx = int(neq.float().argmax())
    print(f"{name}: MISMATCH {n}/{a.numel()} elems, first flat {idx}: "
          f"a={a.flatten()[idx].item()} b={b.flatten()[idx].item()}")
    return False


# ---------------------------------------------------------------- Phase 0 (a)
import comfy_kitchen as ck
from comfy_kitchen.backends import cuda as cuda_backend
from comfy_kitchen.backends._activations import apply_input_act
from comfy_kitchen.backends.eager.quantization import quantize_and_rotate_rowwise
eager_rope = importlib.import_module("comfy_kitchen.backends.eager.rope")
eager_adaln = importlib.import_module("comfy_kitchen.backends.eager.adaln")
from comfy_kitchen.tensor.int8_utils import _build_hadamard
from comfy_kitchen.registry import registry

print("backends:", {k: s["available"] for k, s in ck.list_backends().items()})
native_rms = registry.get_implementation("rms_rope", backend="cuda")
native_adaln = registry.get_implementation("adaln", backend="cuda")

h = _build_hadamard(GROUP, device=dev, dtype=torch.bfloat16)
for seed in (0, 1):
    torch.manual_seed(seed)
    q = torch.randn(1, M, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    k = torch.randn_like(q)
    pe = torch.randn(1, M, 1, HEAD_DIM // 2, 2, 2, dtype=torch.float32, device=dev)
    qs = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=dev)
    xu = torch.randn(M, 2 * DIM, dtype=torch.bfloat16, device=dev)
    x = torch.randn(1, M, DIM, dtype=torch.bfloat16, device=dev)
    scale = torch.randn(1, 1, DIM, dtype=torch.bfloat16, device=dev)
    shift = torch.randn(1, 1, DIM, dtype=torch.bfloat16, device=dev)

    nq, nk = native_rms(q, k, pe, qs, qs, 1e-6)
    eq, ek = eager_rope.rms_rope(q, k, pe, qs, qs, 1e-6)
    diff_report(f"[seed {seed}] rms_rope native-vs-eager q", nq, eq)
    diff_report(f"[seed {seed}] rms_rope native-vs-eager k", nk, ek)

    na = native_adaln(x, scale, shift, 1e-6)
    ea = eager_adaln.adaln(x, scale, shift, 1e-6)
    diff_report(f"[seed {seed}] adaln native-vs-eager", na, ea)

    nq_i, nq_s = cuda_backend.quantize_int8_rowwise_convrot64(xu, GROUP, 0, "swiglu", None, 0.0)
    eq_i, eq_s = quantize_and_rotate_rowwise(apply_input_act(xu, "swiglu"), h, GROUP)
    diff_report(f"[seed {seed}] swiglu-chain native-vs-eager int8", nq_i, eq_i)
    diff_report(f"[seed {seed}] swiglu-chain native-vs-eager scale", nq_s, eq_s)

# ---------------------------------------------------------------- Phase 0 (b)
# Per-thread state as [rows, NT] tensors; dim1 = thread (warp = t//32, lane = t%32).

def welford_online(m, s2, c, v):
    # cuWelfordOnlineSum(rms_norm=false), fp32 ops in source order
    delta = v - m
    c = c + 1.0
    m = m + delta * (1.0 / c)
    s2 = s2 + delta * (v - m)
    return m, s2, c


def welford_combine(dataB, dataA):
    # cuWelfordCombine(rms_norm=false)(dataB, dataA), fp32 ops in source order
    mB, s2B, cB = dataB
    mA, s2A, cA = dataA
    delta = mB - mA
    count = cA + cB
    coef = 1.0 / count
    nA = cA * coef
    nB = cB * coef
    mean = nA * mA + nB * mB
    sigma2 = s2A + s2B + delta * delta * cA * nB
    return mean, sigma2, count


def warp_tree(data, combine, rms):
    # intra-warp shuffle-down: lane t combines with lane t+off; out-of-range keeps own
    # (garbage lanes never feed lane 0, verified from the tree structure).
    # Kernel calls cuWelfordCombine(wd, wdB): dataB = self, dataA = partner.
    for off in (16, 8, 4, 2, 1):
        t = torch.arange(NT, device=dev)
        lane = t % 32
        valid = (lane + off) < 32
        src = torch.where(valid, t + off, t)
        partner = tuple(torch.where(valid[None, :], x[:, src], x) for x in data)
        data = combine(data, partner)
    return data


def inter_warp(data, combine, nwarps):
    # after the intra-warp tree, lane 0 of each warp holds its warp total; the
    # inter-warp loop operates only on those threads (threadIdx.x == 0)
    wt = [tuple(x[:, 32 * w] for x in data) for w in range(nwarps)]
    for off in (nwarps // 2, nwarps // 4, nwarps // 8, nwarps // 16):
        if off == 0:
            break
        for w in range(off):
            wt[w] = combine(wt[w], wt[w + off])
    return wt[0]


def emulate_ln(x_bf16, n):
    # nvcc's default -fmad contracts every mul+add in the Welford chain into a
    # single-rounding FMA; torch.addcmul is the same single-rounding FMA on CUDA fp32.
    # (Contraction is value-neutral for the rms branch only because bf16*v has an
    # exact fp32 product; LN's delta*(1/c) etc. are arbitrary fp32 products.)
    rows = x_bf16.shape[0]
    xf = x_bf16.float()
    nvec = n // VEC
    m = torch.zeros(rows, NT, device=dev)
    s2 = torch.zeros(rows, NT, device=dev)
    c = torch.zeros(rows, NT, device=dev)
    vv = xf.view(rows, nvec, VEC)

    def online(m, s2, c, v):
        delta = v - m
        c = c + 1.0
        m = torch.addcmul(m, delta, 1.0 / c)
        s2 = torch.addcmul(s2, delta, v - m)
        return m, s2, c

    def combine(dataB, dataA):
        mB, s2B, cB = dataB
        mA, s2A, cA = dataA
        delta = mB - mA
        count = cA + cB
        coef = 1.0 / count
        nA = cA * coef
        nB = cB * coef
        # mean = nA*mA + nB*mB -> fma(nB, mB, nA*mA)
        mean = torch.addcmul(nA * mA, nB, mB)
        # sigma2 = s2A + s2B + delta*delta*cA*nB -> fma((delta*delta)*cA, nB, s2A+s2B)
        sigma2 = torch.addcmul(s2A + s2B, delta * delta * cA, nB)
        return mean, sigma2, count

    for k in range(nvec // NT):
        for j in range(VEC):
            v = vv[:, NT * k + torch.arange(NT, device=dev), j]
            m, s2, c = online(m, s2, c, v)
    mean, sigma2, _ = inter_warp(warp_tree((m, s2, c), combine, False), combine, NT // 32)
    sigma2 = sigma2 / float(n)
    rstd = torch.rsqrt(sigma2 + 1e-6)
    emu = (rstd[:, None] * (xf - mean[:, None])).to(torch.bfloat16)
    return emu, rstd, mean, sigma2


def emulate_rms(x_bf16, n, gamma_bf16):
    rows = x_bf16.shape[0]
    xf = x_bf16.float()
    nvec = n // VEC
    vv = xf.view(rows, nvec, VEC)
    sq = vv * vv
    s2 = sq[..., 0] + sq[..., 1]
    s2 = s2 + sq[..., 2]
    s2 = s2 + sq[..., 3]
    # threads beyond nvec never loaded: sigma2 = 0 there
    full = torch.zeros(rows, NT, device=dev)
    full[:, :nvec] = s2
    rms_add = lambda a, b: (torch.zeros_like(a[0]), a[1] + b[1], torch.zeros_like(a[0]))
    total = inter_warp(warp_tree((full, full, full), rms_add, True), rms_add, NT // 32)[1]
    sigma2 = total / float(n)
    rstd = torch.rsqrt(sigma2 + 1e-6)
    emu = (gamma_bf16.float()[None, :] * (rstd[:, None] * xf)).to(torch.bfloat16)
    return emu, rstd


print("\n=== differential: ATen vs emulated vectorized-kernel order ===")
rows = 4096
for seed in (100, 101):
    torch.manual_seed(seed)
    x = torch.randn(rows, HEAD_DIM, dtype=torch.bfloat16, device=dev)
    g = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=dev)
    emu, _ = emulate_rms(x, HEAD_DIM, g)
    aten = torch.nn.functional.rms_norm(x, (HEAD_DIM,), g, 1e-6)
    diff_report(f"[seed {seed}] rms_norm(128) emulated-vs-ATen", emu, aten)

for seed in (200, 201):
    torch.manual_seed(seed)
    x = torch.randn(rows, DIM, dtype=torch.bfloat16, device=dev)
    emu, erstd, emean, esigma = emulate_ln(x, DIM)
    y, mean, rstd = torch.native_layer_norm(x, (DIM,), None, None, 1e-6)
    diff_report(f"[seed {seed}] LN mean emulated-vs-ATen", emean, mean.flatten())
    diff_report(f"[seed {seed}] LN rstd emulated-vs-ATen", erstd, rstd.flatten())
    diff_report(f"[seed {seed}] layer_norm(4096) emulated-vs-ATen", emu, y)
    # rows whose ATen stats differ from the emulation, if any
    bad = ((mean.flatten().view(torch.int32) != emean.view(torch.int32)) |
           (rstd.flatten().view(torch.int32) != erstd.view(torch.int32)))
    print(f"[seed {seed}] rows with differing stats: {int(bad.sum())}/{rows}")

# extra: rms at the real q shape (1, M, 32, 128) for one seed
torch.manual_seed(300)
x = torch.randn(64, HEAD_DIM, dtype=torch.bfloat16, device=dev)
g = torch.randn(HEAD_DIM, dtype=torch.bfloat16, device=dev)
emu, _ = emulate_rms(x, HEAD_DIM, g)
aten = torch.nn.functional.rms_norm(x, (HEAD_DIM,), g, 1e-6)
diff_report("[seed 300 small] rms_norm(128) emulated-vs-ATen", emu, aten)

print("\nprobe done")
