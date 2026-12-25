#!/usr/bin/env python3
"""Derive the pure txt2img acceptance workflow from the reference (reference-image) workflow.

The baseline workflow captured from ComfyUI conditions on a reference image
(node 10 LoadImage grey1024.png -> node 4 "images.image_1"). Same seed, different
condition -> an SSIM comparison against our text-only path would be meaningless, so
every dump/e2e run uses this stripped copy instead.

Only the reference-image conditioning is removed. TextEncodeQwenImage21 emits its
empty-latent output (index 2) unconditionally at `resolution`, so node 7's
latent_image link stays valid and the graph needs no EmptyLatentImage.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = [
    os.path.join(ROOT, "tests", "fixtures", "workflow_reference.json"),
    "/tmp/comfyui_api_workflow.json",
]
OUT = os.path.join(ROOT, "tests", "fixtures", "workflow_txt2img.json")


def load_source():
    for path in SOURCES:
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f), path
    raise SystemExit("no reference workflow found in: " + ", ".join(SOURCES))


def main():
    wf, src = load_source()
    wf = json.loads(json.dumps(wf))  # deep copy; never mutate the reference

    for node in [k for k, v in wf.items() if v.get("class_type") == "LoadImage"]:
        del wf[node]

    for node in wf.values():
        if node.get("class_type") == "TextEncodeQwenImage21":
            node["inputs"].pop("images.image_1", None)

    # Self-checks the plan requires: no reference image anywhere in the graph.
    assert all(v.get("class_type") != "LoadImage" for v in wf.values()), "LoadImage survived"
    assert "image_1" not in json.dumps(wf), "image_1 survived"

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(wf, f, indent=2, ensure_ascii=False)
    print(f"{src} -> {OUT} (nodes: {sorted(wf, key=int)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
