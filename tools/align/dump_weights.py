#!/usr/bin/env python3
"""Sample the three weight files' headers and a few tensor values into a small fixture.

Reads the safetensors header directly (no torch), so it is independent of whatever the
C++ reader does: the counts, shapes and dtypes it records are what the file says, and
test_safetensors.cpp checks our mmap parser against them.
"""
import json
import os
import struct
import sys

MODELS = os.path.expanduser("~/apps/ComfyUI/models")
FILES = {
    "dit": os.path.join(MODELS, "diffusion_models", "qwen_image_2.1_int8_convrot.safetensors"),
    "te": os.path.join(MODELS, "text_encoders", "qwen3vl_8b_int8_convrot.safetensors"),
    "vae": os.path.join(MODELS, "vae", "qwen_image_2.1_vae_bf16.safetensors"),
}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "fixtures", "weights.json")

DTYPE_SIZE = {"F32": 4, "BF16": 2, "I8": 1, "U8": 1, "F16": 2}


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100 * 1024 * 1024:
            raise SystemExit(f"{path}: header length {n} is implausible")
        header = json.loads(f.read(n))
    return header, n


def raw(path, header, key, count, header_len, offset=0):
    """Read `count` elements of `key` starting at element `offset`, as little-endian values.

    data_offsets are relative to the end of the header, not to the start of the file.
    """
    e = header[key]
    esz = DTYPE_SIZE[e["dtype"]]
    s, _ = e["data_offsets"]
    with open(path, "rb") as f:
        f.seek(8 + header_len + s + offset * esz)
        blob = f.read(count * esz)
    if e["dtype"] == "I8":
        return list(struct.unpack(f"<{count}b", blob))
    if e["dtype"] == "U8":
        return list(struct.unpack(f"<{count}B", blob))
    if e["dtype"] == "F32":
        return list(struct.unpack(f"<{count}f", blob))
    if e["dtype"] == "BF16":
        # bfloat16 = top 16 bits of a float32
        out = []
        for (u,) in struct.iter_unpack("<H", blob):
            out.append(struct.unpack("<f", struct.pack("<I", u << 16))[0])
        return out
    raise SystemExit("unhandled dtype " + e["dtype"])


def main():
    out = {}
    for name, path in FILES.items():
        header, _ = read_header(path)
        entries = {k: v for k, v in header.items() if k != "__metadata__"}
        out[name] = {
            "path": path,
            "n_keys": len(entries),
            "keys": sorted(entries),
        }

    dit, dit_len = read_header(FILES["dit"])
    te, te_len = read_header(FILES["te"])
    vae, vae_len = read_header(FILES["vae"])

    def shape(header, key):
        return {"shape": header[key]["shape"], "dtype": header[key]["dtype"]}

    out["sample"] = {
        "dit.transformer_blocks.0.attn.to_k.weight": shape(dit, "transformer_blocks.0.attn.to_k.weight"),
        "dit.transformer_blocks.0.attn.to_k.weight_scale": shape(dit, "transformer_blocks.0.attn.to_k.weight_scale"),
        "dit.transformer_blocks.0.attn.to_q.weight": shape(dit, "transformer_blocks.0.attn.to_q.weight"),
        "dit.transformer_blocks.0.img_mlp.gate_up.weight": shape(dit, "transformer_blocks.0.img_mlp.gate_up.weight"),
        "dit.modulation.1.weight": shape(dit, "modulation.1.weight"),
        "dit.img_in.weight": shape(dit, "img_in.weight"),
        "dit.txt_in.in_layer.weight": shape(dit, "txt_in.in_layer.weight"),
        "dit.txt_in.out_layer.weight": shape(dit, "txt_in.out_layer.weight"),
        "dit.txt_in.text_norm.weight": shape(dit, "txt_in.text_norm.weight"),
        "dit.time_text_embed.timestep_embedder.linear_1.weight": shape(dit, "time_text_embed.timestep_embedder.linear_1.weight"),
        "dit.time_text_embed.timestep_embedder.linear_2.weight": shape(dit, "time_text_embed.timestep_embedder.linear_2.weight"),
        "dit.norm_out.linear.weight": shape(dit, "norm_out.linear.weight"),
        "dit.proj_out.weight": shape(dit, "proj_out.weight"),
        "dit.transformer_blocks.0.attn.norm_q.weight": shape(dit, "transformer_blocks.0.attn.norm_q.weight"),
        "dit.transformer_blocks.0.attn.norm_k.weight": shape(dit, "transformer_blocks.0.attn.norm_k.weight"),
        "te.model.embed_tokens.weight": shape(te, "model.embed_tokens.weight"),
        "te.model.layers.0.self_attn.q_proj.weight": shape(te, "model.layers.0.self_attn.q_proj.weight"),
        "te.model.layers.0.self_attn.q_norm.weight": shape(te, "model.layers.0.self_attn.q_norm.weight"),
        "te.model.layers.0.self_attn.k_norm.weight": shape(te, "model.layers.0.self_attn.k_norm.weight"),
        "te.model.layers.35.mlp.down_proj.weight": shape(te, "model.layers.35.mlp.down_proj.weight"),
        "te.model.norm.weight": shape(te, "model.norm.weight"),
        "vae.conv2.weight": shape(vae, "conv2.weight"),
        "vae.decoder.conv1.weight": shape(vae, "decoder.conv1.weight"),
        "vae.decoder.head.0.gamma": shape(vae, "decoder.head.0.gamma"),
        "vae.decoder.head.2.weight": shape(vae, "decoder.head.2.weight"),
        "vae.decoder.middle.1.to_qkv.weight": shape(vae, "decoder.middle.1.to_qkv.weight"),
    }

    # VAE structural facts test_vae.cpp asserts against (upsample group dims, time_conv
    # presence). Up_ResidualBlock holds its own `upsamples` Sequential, so the group
    # prefix is "decoder.upsamples.{g}.upsamples.{i}".
    ups = {}
    for g in range(5):
        pref = f"decoder.upsamples.{g}.upsamples."
        keys = sorted(k for k in vae if k.startswith(pref))
        first = pref + "0.residual.2.weight"
        last_res = max(int(k[len(pref):].split(".")[0]) for k in keys)
        ups[str(g)] = {
            "keys": keys,
            "n_inner": last_res + 1,
            "has_time_conv": any("time_conv" in k for k in keys),
            "has_resample": any(".resample." in k for k in keys),
            "has_shortcut": any(".shortcut." in k for k in keys),
            "resample_conv_shape": vae[pref + "3.resample.1.weight"]["shape"] if pref + "3.resample.1.weight" in vae else None,
            "in_dim": vae[first]["shape"][1] if first in vae else None,
            "out_dim": vae[first]["shape"][0] if first in vae else None,
            "shortcut_shape": vae[pref + "0.shortcut.weight"]["shape"] if pref + "0.shortcut.weight" in vae else None,
        }
    out["vae_upsamples"] = ups

    # TE non-visual bf16 tensor census (test_te.cpp asserts the 145 count and the q/k_norm groups).
    te_bf16 = [k for k, v in te.items() if k != "__metadata__" and not k.startswith("model.visual.") and v["dtype"] == "BF16"]
    out["te_bf16_nonvisual"] = {
        "n": len(te_bf16),
        "q_norm": len([k for k in te_bf16 if ".q_norm.weight" in k]),
        "k_norm": len([k for k in te_bf16 if ".k_norm.weight" in k]),
        "input_layernorm": len([k for k in te_bf16 if "input_layernorm" in k]),
        "post_attention_layernorm": len([k for k in te_bf16 if "post_attention_layernorm" in k]),
    }
    out["te_quant_layers"] = len([k for k in te if k.endswith(".weight") and te[k]["dtype"] == "I8"])
    out["dit_quant_layers"] = len([k for k in dit if k.endswith(".weight") and dit[k]["dtype"] == "I8"])

    out["values"] = {
        "dit.transformer_blocks.0.attn.to_k.weight_head8": raw(FILES["dit"], dit, "transformer_blocks.0.attn.to_k.weight", 8, dit_len),
        "dit.transformer_blocks.0.attn.to_k.weight_scale_head4": raw(FILES["dit"], dit, "transformer_blocks.0.attn.to_k.weight_scale", 4, dit_len),
        "dit.img_in.weight_head4": raw(FILES["dit"], dit, "img_in.weight", 4, dit_len),
        "vae.conv2.weight_head4": raw(FILES["vae"], vae, "conv2.weight", 4, vae_len),
        "vae.decoder.conv1.weight_head4": raw(FILES["vae"], vae, "decoder.conv1.weight", 4, vae_len),
        "te.model.embed_tokens.weight_head8": raw(FILES["te"], te, "model.embed_tokens.weight", 8, te_len),
        "te.model.embed_tokens.weight_scale_head4": raw(FILES["te"], te, "model.embed_tokens.weight_scale", 4, te_len),
        "te.model.layers.0.self_attn.q_norm.weight_head4": raw(FILES["te"], te, "model.layers.0.self_attn.q_norm.weight", 4, te_len),
    }

    blob = dit["transformer_blocks.0.attn.to_k.comfy_quant"]
    out["comfy_quant"] = {
        "key": "transformer_blocks.0.attn.to_k.comfy_quant",
        "dtype": blob["dtype"],
        "shape": blob["shape"],
        "json": json.loads(bytes(raw(FILES["dit"], dit, "transformer_blocks.0.attn.to_k.comfy_quant", blob["shape"][0], dit_len))),
    }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {OUT}")
    print(f"  dit keys={out['dit']['n_keys']} te keys={out['te']['n_keys']} vae keys={out['vae']['n_keys']}")
    print(f"  dit quant layers={out['dit_quant_layers']} te quant layers={out['te_quant_layers']} te bf16 non-visual={out['te_bf16_nonvisual']['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
