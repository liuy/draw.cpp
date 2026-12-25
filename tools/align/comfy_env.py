#!/usr/bin/env python3
"""Shared helper: load ComfyUI's Qwen-Image-2.1 text encoder and encode a prompt.

Used by dump_te.py and dump_dit.py so both see the same conditioning. Run from the
ComfyUI directory with the ComfyUI venv.
"""
import os
import sys

# The dump scripts run from the ComfyUI directory; make sure that is importable no matter
# which directory the script itself lives in.
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

# DRAW_ALIGN_DEVICE=cpu runs the reference on the CPU. It has to be a command-line flag
# because comfy.cli_args parses argv at import time and picks the device from it; setting
# the torch device afterwards leaves ComfyUI's intermediate/cast buffers on CUDA.
if os.environ.get("DRAW_ALIGN_DEVICE", "").lower() == "cpu":
    import comfy.options

    comfy.options.args_parsing = True
    sys.argv = [sys.argv[0], "--cpu"]

MODELS = os.path.expanduser("~/apps/ComfyUI/models")
TE_PATH = os.path.join(MODELS, "text_encoders", "qwen3vl_8b_int8_convrot.safetensors")
DIT_PATH = os.path.join(MODELS, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors")
VAE_PATH = os.path.join(MODELS, "vae", "qwen_image_2.1_vae_bf16.safetensors")


def pick_device():
    import comfy.model_management

    return comfy.model_management.get_torch_device()


def setup():
    """Import ComfyUI, resolve the device from its own management layer."""
    return pick_device()


def load_clip():
    import comfy.sd

    pick_device()
    return comfy.sd.load_clip([TE_PATH], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)


def encode(clip, text):
    """The conditioning a txt2img prompt produces: no images, no reference latents.
    encode_from_tokens_scheduled hands back the conditioning tensor directly; the pooled
    output and extra dict are folded away for this TE."""
    tokens = clip.tokenize(text, images=[], keep_vision=True, prevent_empty_text=True)
    return clip.encode_from_tokens_scheduled(tokens)


def encode_layers(clip, text, layers):
    """The pre-layer tensors over the FULL token sequence: `layer` as a list makes
    intermediate_output append at the top of each block loop, so entry N is the INPUT of
    block N (llama.py:972-974).

    This goes through the inner clip model's forward rather than encode_token_weights:
    QwenImage21TEModel.encode_token_weights slices dim 1 with a per-token keep mask, and
    with the list-layer path dim 1 is the number of requested layers, not the tokens.
    The result is therefore pre-`encode_token_weights`: the system turn is still there.
    """
    import comfy.model_management

    tokens = clip.tokenize(text, images=[], keep_vision=True, prevent_empty_text=True)
    clip.load_model(tokens)
    # SD1ClipModel stores its inner model under an attribute whose *name* is self.clip.
    inner = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
    inner.set_clip_options({"layer": list(layers)})
    try:
        with comfy.model_management.cuda_device_context(clip.patcher.load_device):
            out = inner.encode_token_weights(tokens[clip.cond_stage_model.clip_name])
    finally:
        inner.reset_clip_options()
    return out[0].float()
