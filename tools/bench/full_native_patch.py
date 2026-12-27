#!/usr/bin/env python3
"""Round-21 experiment: route the whole ComfyUI op surface through comfy_kitchen's
native CUDA kernels and measure the s/it delta (see docs/bench.md ComfyUI section).

Import this BEFORE comfy — order-independent, because quant_ops.py disables the cuda
backend at comfy import time and the disable-guard installed here survives that.

Semantics extend custom_nodes/ck_int8_gpu_fix (the same captured-kwargs shim):

  default (no env)   the production set {int8_linear, dequantize_int8_simple,
                     dequantize_int8_simple_dtype} with the production shim's exact
                     behavior — in-process reproduction of what 8188 runs today
  CK_FULL_NATIVE=1   every func in the cuda backend's capability list, plus
                     registry.enable("cuda") so the registry state matches the
                     dispatch an official cu130 build would have

The extended set keeps the default dispatch whenever any tensor arg lives on the
CPU: load-time quantize/dequantize calls are identical across arms, so output
deltas attribute cleanly to the DiT-forward ops. A native call that raises falls
back to the eager backend for that one call; routing and fallbacks are counted
and summarized at exit.
"""
import atexit
import os
from collections import Counter

PRODUCTION_SET = {"int8_linear", "dequantize_int8_simple", "dequantize_int8_simple_dtype"}

_routed = Counter()
_fell_back = Counter()
_applied = False


def apply():
    global _applied
    if _applied:
        return
    _applied = True
    full = os.environ.get("CK_FULL_NATIVE") == "1"

    import torch
    from comfy_kitchen.registry import registry as reg
    from comfy_kitchen.backends import cuda as ck_cuda

    orig_get = reg.get_implementation
    handled = PRODUCTION_SET
    if full:
        handled = set(reg.list_backends()["cuda"]["capabilities"])
        orig_disable = reg.disable

        def _disable_guard(name):
            # quant_ops.py:27 disables cuda whenever torch is a cu1xx build; the
            # experiment measures the cu130 dispatch state, so keep cuda enabled.
            if name != "cuda":
                orig_disable(name)

        reg.disable = _disable_guard
        reg.enable("cuda")

    logged = Counter()

    def _patched(name, kwargs=None, **rest):
        if name in handled and kwargs:
            if full and name not in PRODUCTION_SET:
                tensors = [v for v in kwargs.values() if isinstance(v, torch.Tensor)]
                if any(not t.is_cuda for t in tensors):
                    return orig_get(name, kwargs=kwargs, **rest)
            if logged[name] < 2:
                logged[name] += 1
                devs = {k: (tuple(v.shape), str(v.device), str(v.dtype))
                        for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
                print(f"[full_native] {name}: {devs}", flush=True)

            def _run(*_a, **_k):
                _routed[name] += 1
                args = [v.to("cuda") if isinstance(v, torch.Tensor) and not v.is_cuda else v
                        for v in kwargs.values()]
                try:
                    return getattr(ck_cuda, name)(*args)
                except Exception:
                    if name in PRODUCTION_SET:
                        raise  # the production shim has no fallback; keep its contract
                    _fell_back[name] += 1
                    with reg.use_backend("eager"):
                        impl = orig_get(name, kwargs=kwargs)
                    return impl(**kwargs)
            return _run
        return orig_get(name, kwargs=kwargs, **rest)

    reg.get_implementation = _patched

    def _summary():
        print(f"[full_native] routed: {dict(sorted(_routed.items()))}", flush=True)
        if _fell_back:
            print(f"[full_native] EAGER FALLBACKS: {dict(sorted(_fell_back.items()))}", flush=True)

    atexit.register(_summary)
    mode = f"FULL ({len(handled)} funcs)" if full else "production-3"
    print(f"[full_native] applied: {mode}", flush=True)
