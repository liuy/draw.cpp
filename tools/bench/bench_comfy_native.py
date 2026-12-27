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

import full_native_patch  # noqa: E402

full_native_patch.apply()

import dump_sample  # noqa: E402

sys.exit(dump_sample.main())
