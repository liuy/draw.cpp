#!/usr/bin/env python3
"""One HiDream-O1 forward under a microscope: the bisect companion of the C++ side's
DRAW_O1_BISECT (src/o1_dit.cpp dbg()). Loads the int8 DiT, runs the fixture's step-0
forward once with comfy-ref's DRAW_O1_DEBUG hook active, and exports the layer-0
sub-tensors (q/k pre+post rope, v, the merged attention output at o_proj's input,
attention/MLP module outputs) next to the C++ dumps for one-to-one comparison.

    cd ~/repos/ComfyUI-ref && mkdir -p /tmp/o1_ref && CUDA_VISIBLE_DEVICES=0 \
        DRAW_O1_DEBUG=/tmp/o1_ref \
        ~/apps/ComfyUI/venv214/bin/python \
        /home/yliu/repos/draw.cpp/tools/align/probe_o1_fwd.py

The forward is replayed a second time only as a cache-hit sanity check (the first
forward fills the prefix-KV cache, so the second takes the hot path); only fwd1's
captures are exported. DRAW_O1_PROBE_MANUAL=1 additionally recomputes the two-pass
halves by hand before the real call - diagnostic only, prior SDPA calls perturb what
the in-forward attention computes (AGENTS.md 对拍纪律), so keep it off for references.
"""
import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file

if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())

import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.text_encoders.llama import apply_rope  # noqa: E402

OUT = "/home/yliu/repos/draw.cpp/tests/fixtures/hidream_o1"
DIT = os.path.expanduser(
    "~/.gbot/plugins/data/draw/models/diffusion_models/hidream_o1_image_dev_int8_convrot.safetensors")
MANUAL = os.environ.get("DRAW_O1_PROBE_MANUAL") == "1"

meta = json.load(open(os.path.join(OUT, "tokens.json")))
cond = load_file(os.path.join(OUT, "cond.safetensors"))
steps = load_file(os.path.join(OUT, "dit_steps.safetensors"))

mp = comfy.sd.load_diffusion_model(DIT)
dm = mp.model.diffusion_model
layer0 = dm.language_model.layers[0]
captured = {}


def module_out(name, mod):
    def hook(module, inp, out):
        captured[name] = (out[0] if isinstance(out, tuple) else out).detach()
        return None
    mod.register_forward_hook(hook)


module_out("dbg_attn_out0", layer0.self_attn)
module_out("dbg_mlp_out0", layer0.mlp)


def o_proj_pre_hook(module, args):
    # o_proj's input is exactly the merged (cat + transpose + reshape) two-pass result.
    captured["dbg_attn_real0"] = args[0].detach()
    return None


layer0.self_attn.o_proj.register_forward_pre_hook(o_proj_pre_hook)

_orig_attn_fwd = type(layer0.self_attn).forward


def attn_fwd(self, hidden_states, attention_mask=None, freqs_cis=None, optimized_attention=None,
             past_key_value=None, sliding_window=None):
    if self is not layer0.self_attn:
        return _orig_attn_fwd(self, hidden_states, attention_mask=attention_mask,
                              freqs_cis=freqs_cis, optimized_attention=optimized_attention,
                              past_key_value=past_key_value, sliding_window=sliding_window)
    # Recompute the projections the way Attention.forward runs them: module hooks only
    # see module boundaries, the rope'd q/k live between them.
    B, S, _ = hidden_states.shape
    qkv = self.combined_qkv.forward(hidden_states)
    if qkv is NotImplemented:
        xq, xk, xv = (self.q_proj(hidden_states), self.k_proj(hidden_states),
                      self.v_proj(hidden_states))
    else:
        xq, xk, xv = qkv.split((self.inner_size, self.kv_size, self.kv_size), dim=-1)
    xq = xq.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
    xk = xk.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
    xv = xv.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
    q = self.q_norm(xq) if self.q_norm is not None else xq
    k = self.k_norm(xk) if self.k_norm is not None else xk
    captured["dbg_q_rms0"] = q.detach()
    captured["dbg_k_rms0"] = k.detach()
    captured["dbg_v0"] = xv.detach()
    q, k = apply_rope(q, k, freqs_cis=freqs_cis)
    captured["dbg_q_rope0"] = q.detach()
    captured["dbg_k_rope0"] = k.detach()
    if MANUAL:
        from comfy.ldm.modules.attention import (AttentionTensorContainer,  # noqa: E402
                                                 optimized_attention)
        import comfy.ops
        with torch.no_grad():
            past = meta["ar_len"]
            captured["dbg_attn_ar0"] = comfy.ops.scaled_dot_product_attention(
                q[:, :, :past], k[:, :, :past], xv[:, :, :past],
                attn_mask=None, dropout_p=0.0, is_causal=True, enable_gqa=True)
            captured["dbg_attn_gen0"] = optimized_attention(
                AttentionTensorContainer(q[:, :, past:]), AttentionTensorContainer(k),
                AttentionTensorContainer(xv), self.num_heads,
                mask=None, skip_reshape=True, skip_output_reshape=True,
                transformer_options={}, preferred_attention=self.comfy_attention,
                enable_gqa=True)
    return _orig_attn_fwd(self, hidden_states, attention_mask=attention_mask,
                          freqs_cis=freqs_cis, optimized_attention=optimized_attention,
                          past_key_value=past_key_value, sliding_window=sliding_window)


type(layer0.self_attn).forward = attn_fwd

ids = cond["input_ids"].to("cuda")
pos = cond["position_ids"].to("cuda")
vinput_mask = cond["vinput_mask"].to("cuda")
token_types = cond["token_types"].to("cuda")
x = steps["x0"].to("cuda").to(torch.bfloat16)
t = torch.tensor([meta["sigmas"][0] * 1000.0], device="cuda", dtype=torch.float32)

with torch.no_grad():
    out = dm.forward(x, t, context=None, input_ids=ids, position_ids=pos,
                     vinput_mask=vinput_mask, token_types=token_types,
                     ar_len=meta["ar_len"])
print("velocity bitwise vs fixture:", out.float().cpu().equal(steps["out0"]),
      "max_abs:", float((out.float().cpu() - steps["out0"]).abs().max()))

real_first = {k: v.clone() for k, v in captured.items()}
with torch.no_grad():
    out2 = dm.forward(x, t, context=None, input_ids=ids, position_ids=pos,
                      vinput_mask=vinput_mask, token_types=token_types,
                      ar_len=meta["ar_len"])
print("cache-hit forward == fixture out1:", out2.float().cpu().equal(steps["out1"]))

dst = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DRAW_O1_DEBUG", "/tmp/o1_ref")
os.makedirs(dst, exist_ok=True)
for name, t in real_first.items():
    save_file({name: t.cpu().contiguous()}, os.path.join(dst, name + ".safetensors"),
              metadata={"format": "pt"})
print("saved fwd1 tensors:", sorted(real_first.keys()))
