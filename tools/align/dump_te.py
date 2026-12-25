#!/usr/bin/env python3
"""The real TE conditioning for the acceptance prompts, plus pre-layer tensors for bisecting.

Run with the ComfyUI venv from the ComfyUI directory:
    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/dump_te.py

The pre-layer tensors follow llama.py:972-974: with `layer` given as a list,
intermediate_output appends at the TOP of each block loop, so the tensor stored for
block N is that block's INPUT (block 0's is the embedding output). The post-loop append
at llama.py:1021-1023 only fires for `(i + 1) in only_layers`, and block 35 is the last,
so 36 is never requested and exactly three tensors come back.
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import comfy_env

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "tests", "fixtures", "large")
OUT = os.path.join(OUTDIR, "te.safetensors")
META = os.path.join(ROOT, "tests", "fixtures", "te_meta.json")
WORKFLOW = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")

BLOCKS = [0, 18, 35]


def main():
    with open(WORKFLOW) as f:
        wf = json.load(f)
    te_node = next(v for v in wf.values() if v["class_type"] == "TextEncodeQwenImage21")
    pos_text = te_node["inputs"]["prompt"]
    neg_text = te_node["inputs"]["negative_prompt"]

    clip = comfy_env.load_clip()
    out = {}

    pos = comfy_env.encode(clip, pos_text)
    neg = comfy_env.encode(clip, neg_text)
    # encode_from_tokens_scheduled returns [[cond, extra], ...]; one entry per batch.
    pos = pos[0][0]
    neg = neg[0][0]
    out["context_pos"] = pos.detach().cpu()
    out["context_neg"] = neg.detach().cpu()

    blocks = comfy_env.encode_layers(clip, pos_text, BLOCKS)
    out["prelayer_pos"] = blocks.detach().cpu()

    meta = {
        "context_pos_shape": list(out["context_pos"].shape),
        "context_neg_shape": list(out["context_neg"].shape),
        "prelayer_pos_shape": list(out["prelayer_pos"].shape),
        "blocks": BLOCKS,
        "dtype": str(out["context_pos"].dtype),
    }

    for key in list(out):
        out[key] = out[key].contiguous()
    os.makedirs(OUTDIR, exist_ok=True)
    save_file(out, OUT, metadata={"format": "pt"})
    with open(META, "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {OUT}")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
