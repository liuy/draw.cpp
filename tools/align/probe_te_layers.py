#!/usr/bin/env python3
"""One clean forward of the qwen21 TE (the acceptance pos prompt) with the
DRAW_TE_DEBUG layer dumps (comfy/text_encoders/llama.py). The driver itself runs no
SDPA before the forward - clean-process discipline (AGENTS.md 对拍纪律).

Run from the ComfyUI directory with the ComfyUI venv:
    cd ~/apps/ComfyUI && DRAW_TE_DEBUG=/tmp/te_py ./venv214/bin/python \
        <repo>/tools/align/probe_te_layers.py
Add DRAW_TE_BACKENDS=1 for the layer-0 pinned-backend variants (perturbed run).
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")


def main():
    outdir = os.environ.get("DRAW_TE_DEBUG")
    if not outdir:
        print("DRAW_TE_DEBUG=<dir> required")
        return 2
    os.makedirs(outdir, exist_ok=True)
    with open(WORKFLOW) as f:
        wf = json.load(f)
    te_node = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")
    pos_text = te_node["inputs"]["prompt"]

    clip = comfy_env.load_clip()
    out = comfy_env.encode(clip, pos_text)[0][0]
    from safetensors.torch import save_file
    path = os.path.join(outdir, "te_context_pos.safetensors")
    save_file({"context_pos": out.detach().cpu().contiguous()}, path, metadata={"format": "pt"})
    print("context shape", tuple(out.shape), "dtype", out.dtype)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
