#!/usr/bin/env python3
"""Round-21 harness: apply the full-native patch, then run tools/align/dump_sample.main().

Run from the ComfyUI directory with its venv (same invocation contract as dump_sample.py):
    cd ~/apps/ComfyUI && ~/apps/ComfyUI/venv214/bin/python \
        <repo>/tools/bench/bench_comfy_native.py --tag c21_nat_t2i --runs 2
CK_FULL_NATIVE=1 switches the patch from the production 3-func set to every
cuda-capable func. Never use --tag full/fullref here: those names are the frozen
anchors dump_sample writes baseline.png/baseline_ref.png to.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "align"))

# Enforced in code rather than trusted to the docstring above: tag full/fullref - and
# the no-tag default, which resolves to them - overwrite the frozen anchors.
_tag = None
for _i, _a in enumerate(sys.argv[1:], 1):
    if _a == "--tag" and _i + 1 < len(sys.argv):
        _tag = sys.argv[_i + 1]
    elif _a.startswith("--tag="):
        _tag = _a.split("=", 1)[1]
if _tag in (None, "full", "fullref"):
    sys.exit("refusing to run: --tag is required and must not be full/fullref "
             "(those write the frozen anchors baseline.png/baseline_ref.png)")

import full_native_patch  # noqa: E402

full_native_patch.apply()

import dump_sample  # noqa: E402

sys.exit(dump_sample.main())
