#!/usr/bin/env python3
"""Prefix-KV split divergence probe (round 23).

In ONE process: encode the txt2img prompts once, then run one sampler step
with the prefix cache on (new-stack semantics: split prefix/target passes) and
once with it off (full-sequence forward, the 0.36.0 semantics). The TE is only
within-process deterministic, so conditioning both arms on the same captured
contexts isolates the DiT-side split exactly.

Captures per _forward call: block in/out, the attention sub-layer in/out, and
the q/k/v entering the attention closure (post rms_rope). The first diverging
capture localises the op.

    cd ~/apps/ComfyUI && ./venv214/bin/python <repo>/tools/align/probe_prefix_split.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, "/home/yliu/repos/draw.cpp/tools/align")
import comfy_env  # noqa: E402

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", action="store_true", help="img2img conditioning (grey1024 reference)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    OUT = args.out or ("/tmp/prefix_split_probe_ref.json" if args.ref
                       else "/tmp/prefix_split_probe.json")

    device = comfy_env.setup()
    import comfy.model_management
    import comfy.sample
    import comfy.sd

    import dump_sample

    wf = os.path.join(ROOT, "tests", "fixtures",
                     "workflow_reference.json" if args.ref else "workflow_txt2img.json")
    pos_text, neg_text, wf_seed, wf_steps, wf_cfg = dump_sample.prompts_from_workflow(wf)

    clip = comfy_env.load_clip()
    if args.ref:
        pos, neg = dump_sample.encode_with_ref(clip, pos_text, neg_text)
    else:
        pos = comfy_env.encode(clip, pos_text)
        neg = comfy_env.encode(clip, neg_text)
    del clip
    comfy.model_management.soft_empty_cache()

    patcher = comfy.sd.load_diffusion_model(comfy_env.DIT_PATH)
    diffusion = patcher.get_model_object("diffusion_model")

    import comfy.ldm.qwen_image21.model as qm

    calls = {}      # tag -> list of recs, each rec tagged with the forward ordinal
    fwd_n = [0]
    fwd_cap = []

    orig_fwd = qm.QwenImage21Transformer2DModel._forward

    def fwd(self, x, timesteps, context, *a, **kw):
        fwd_cap.append({"n": fwd_n[0], "x": x.detach().cpu().clone(), "t": timesteps.detach().cpu().clone(),
                        "ctx_len": int(context.shape[1]), "out": None})
        i = fwd_n[0]
        fwd_n[0] += 1
        out = orig_fwd(self, x, timesteps, context, *a, **kw)
        fwd_cap[-1]["out"] = out.detach().cpu().clone()
        return out

    qm.QwenImage21Transformer2DModel._forward = fwd

    def rec(tag, **kv):
        kv["fwd"] = fwd_n[0] - 1
        calls.setdefault(tag, []).append(kv)

    orig_block = qm.QwenImage21TransformerBlock.forward

    def block_forward(self, x, mod, pe, attn_fn, prefix_len, transformer_options={}):
        i = transformer_options.get("block_index", -1)
        tag = f"b{i}"
        first = not any(r["fwd"] == fwd_n[0] - 1 for r in calls.get(tag, []))
        rec(tag, n=x.shape[1], prefix=int(prefix_len), first=first, x_in=x.detach().cpu().clone())
        out = orig_block(self, x, mod, pe, attn_fn, prefix_len, transformer_options)
        calls[tag][-1]["out"] = out.detach().cpu().clone()
        return out

    qm.QwenImage21TransformerBlock.forward = block_forward

    orig_attn = qm.Attention.forward

    def attn_forward(self, x, pe, attn_fn, prefix_len, transformer_options={}):
        i = transformer_options.get("block_index", -1)
        rec(f"b{i}attn", n=x.shape[1], x_in=x.detach().cpu().clone())
        out = orig_attn(self, x, pe, attn_fn, prefix_len, transformer_options)
        calls[f"b{i}attn"][-1]["out"] = out.detach().cpu().clone()
        return out

    qm.Attention.forward = attn_forward

    # The attention closures receive q/k/v after rms_rope - the boundary that splits
    # [qkv GEMM + rms_rope] from [SDPA + to_out]. qm.block_causal_attention and
    # qm.prefix_cached_attention are looked up inside _forward at call time, so
    # module-level replacement reaches the running code.
    orig_bca = qm.block_causal_attention

    def bca(segments, transformer_options={}, cache=None, block_index=0, prefix_len=0):
        fn = orig_bca(segments, transformer_options, cache, block_index, prefix_len)

        def attn(q, k, v, heads, preferred_attention=None):
            qt = (q.peek() if hasattr(q, "peek") else q)
            kt = (k.peek() if hasattr(k, "peek") else k)
            vt = (v.peek() if hasattr(v, "peek") else v)
            rec(f"b{block_index}kv", n=qt.shape[1], kind="bca", k_in=kt.detach().cpu().clone(),
                v_in=vt.detach().cpu().clone())
            out = fn(q, k, v, heads, preferred_attention=preferred_attention)
            calls[f"b{block_index}kv"][-1]["out"] = out.detach().cpu().clone()
            return out

        return attn

    qm.block_causal_attention = bca

    orig_pca = qm.prefix_cached_attention

    def pca(prefix_k, prefix_v, transformer_options={}):
        fn = orig_pca(prefix_k, prefix_v, transformer_options)

        def attn(q, k, v, heads, preferred_attention=None):
            qt = (q.peek() if hasattr(q, "peek") else q)
            kt = (k.peek() if hasattr(k, "peek") else k)
            vt = (v.peek() if hasattr(v, "peek") else v)
            rec(f"kv", n=qt.shape[1], kind="pca", k_in=kt.detach().cpu().clone(),
                v_in=vt.detach().cpu().clone(), pk=prefix_k.detach().cpu().clone(),
                pv=prefix_v.detach().cpu().clone())
            out = fn(q, k, v, heads, preferred_attention=preferred_attention)
            calls[f"kv"][-1]["out"] = out.detach().cpu().clone()
            return out

        return attn

    qm.prefix_cached_attention = pca

    latent = torch.zeros([1, 64, 64, 64], dtype=torch.float32, device="cpu")

    def run_arm():
        for k in list(calls):
            del calls[k]
        noise = comfy.sample.prepare_noise(latent, wf_seed)
        with torch.no_grad():
            comfy.sample.sample(patcher, noise=noise, steps=1, cfg=wf_cfg,
                                sampler_name="euler", scheduler="simple",
                                positive=pos, negative=neg, latent_image=latent,
                                denoise=1.0, seed=wf_seed)

    def snapshot():
        out = {}
        for tag, recs in calls.items():
            out[tag] = [{"fwd": r["fwd"], "n": r["n"], "first": r.get("first"),
                         "prefix": r.get("prefix"), "kind": r.get("kind"),
                         **({"x_in": r["x_in"].clone()} if "x_in" in r else {}),
                         "out": r["out"].clone(),
                         **({"k_in": r["k_in"].clone(), "v_in": r["v_in"].clone(),
                             **({"pk": r["pk"].clone(), "pv": r["pv"].clone()} if "pk" in r else {})}
                            if "k_in" in r else {})}
                        for r in recs]
        return out

    print("=== arm A: cache ON (new-stack split) ===")
    run_arm()
    a_blocks = snapshot()
    n_fwd_a = fwd_n[0]
    cache_info = None
    if diffusion.prefix_cache is not None:
        cache_info = {"store": str(diffusion.prefix_cache.store_device),
                      "slots": len(diffusion.prefix_cache.slots),
                      "dtype": diffusion.prefix_cache.dtype}
    print("forwards:", n_fwd_a, "cache:", cache_info)

    fwd_n[0] = 0
    print("=== arm B: cache OFF (full forward) ===")
    # The sampler re-enables the prefix cache through the current_patcher setter on
    # pre_run, so resetting it here is futile; gate can_cache_prefix instead.
    orig_can = qm.QwenImage21Transformer2DModel.can_cache_prefix
    qm.QwenImage21Transformer2DModel.can_cache_prefix = lambda self, to: False
    run_arm()
    qm.QwenImage21Transformer2DModel.can_cache_prefix = orig_can
    b_blocks = snapshot()
    n_fwd_b = fwd_n[0]
    print("forwards:", n_fwd_b)

    report = {"cache": cache_info, "n_fwd": [n_fwd_a, n_fwd_b], "forwards": [], "blocks": {},
              "a_block0_calls": [r["n"] for r in a_blocks.get("b0", [])],
              "b_block0_calls": [r["n"] for r in b_blocks.get("b0", [])]}

    # _forward-level: A's first n_fwd_a captures vs B's.
    for i in range(min(n_fwd_a, n_fwd_b)):
        fa, fb = fwd_cap[i], fwd_cap[i + n_fwd_a]
        d = (fa["out"].float() - fb["out"].float()).abs()
        report["forwards"].append({
            "ctx_len": [fa["ctx_len"], fb["ctx_len"]],
            "x_equal": torch.equal(fa["x"], fb["x"]),
            "out_equal": torch.equal(fa["out"], fb["out"]),
            "out_max_abs": d.max().item(),
        })

    # Block-level: arm A runs (prefix pass, target pass) per block per forward; arm B
    # one full pass. Pair by forward ordinal and compare the target rows and prefix
    # rows of B's full pass against A's split passes.
    def find(tag, fwd, which):
        rs = [r for r in a_blocks.get(tag, []) if r["fwd"] == fwd]
        return rs[which] if which < len(rs) else None

    for tag in sorted(a_blocks.keys(), key=lambda t: (t.startswith("kv") and 99 or int(t[1:].replace("attn", "").replace("kv", "") or 0), t)):
        base = tag.lstrip("b").rstrip("attnkv") or tag
        arecs = a_blocks.get(tag, [])
        brecs = b_blocks.get(tag, [])
        if not brecs:
            continue
        for f in range(n_fwd_b):
            # A's calls for forward f: [prefix, target] for b-tags and bXXattn;
            # for the kv capture: one bca rec (prefix pass) + one pca rec (target).
            bfull = next((r for r in brecs if r["fwd"] == f), None)
            if bfull is None or "x_in" not in bfull:
                continue
            apass = [r for r in arecs if r["fwd"] == f]
            if not apass:
                continue
            prefix, target = apass[0], apass[-1]
            entry = report["blocks"].setdefault(f"{tag}/f{f}", {})
            if prefix["n"] > 0 and bfull["n"] != prefix["n"]:
                pin_eq = torch.equal(bfull["x_in"][:, :prefix["n"]], prefix["x_in"])
                pout_eq = torch.equal(bfull["out"][:, :prefix["n"]], prefix["out"])
                entry["prefix_rows"] = {"in": pin_eq, "out": pout_eq}
                if not pout_eq:
                    entry["prefix_rows"]["max_abs"] = (bfull["out"][:, :prefix["n"]].float() - prefix["out"].float()).abs().max().item()
            if bfull["n"] - prefix["n"] == target["n"]:
                tin_eq = torch.equal(bfull["x_in"][:, bfull["n"] - target["n"]:], target["x_in"])
                tout_eq = torch.equal(bfull["out"][:, bfull["n"] - target["n"]:], target["out"])
                entry["target_rows"] = {"in": tin_eq, "out": tout_eq}
                if not tout_eq:
                    entry["target_rows"]["max_abs"] = (bfull["out"][:, bfull["n"] - target["n"]:].float() - target["out"].float()).abs().max().item()

    # kv boundary: arm A's pca closure sees (prefix_k cached, target k); arm B's bca
    # closure sees the full-sequence k. If cat(A.pk, A.k) == B.k the split is
    # bit-exact up to SDPA; if the outputs then differ, SDPA itself rounds
    # differently at the split shapes.
    kv_detail = {}
    for f in range(n_fwd_b):
        for i in range(32):
            a_pca = [r for r in a_blocks.get("kv", []) if r["fwd"] == f and r.get("kind") == "pca"]
            b_bca = [r for r in b_blocks.get(f"b{i}kv", []) if r["fwd"] == f and r.get("kind") == "bca"]
            a_bca = [r for r in a_blocks.get(f"b{i}kv", []) if r["fwd"] == f and r.get("kind") == "bca"]
            if not a_pca or not b_bca or not a_bca:
                continue
            pk, ak, bout = a_pca[i]["pk"], a_pca[i]["k_in"], b_bca[0]["out"]
            bk, aout = b_bca[0]["k_in"], a_pca[i]["out"]
            entry = kv_detail.setdefault(f"b{i}/f{f}", {})
            entry["pk_eq"] = torch.equal(pk, bk[:, :pk.shape[1]])
            entry["cat_k_eq"] = torch.equal(torch.cat([pk, ak], dim=1), bk)
            entry["cat_v_eq"] = torch.equal(torch.cat([a_pca[i]["pv"], a_pca[i]["v_in"]], dim=1),
                                            b_bca[0]["v_in"])
            entry["prefix_k_eq"] = torch.equal(a_bca[0]["k_in"], bk[:, :a_bca[0]["n"]])
            entry["target_k_eq"] = torch.equal(ak, bk[:, a_bca[0]["n"]:])
            entry["attn_out_target_eq"] = torch.equal(aout, bout[:, bout.shape[1] - aout.shape[1]:])
            if not entry["attn_out_target_eq"]:
                entry["attn_out_max_abs"] = (bout[:, bout.shape[1] - aout.shape[1]:].float() - aout.float()).abs().max().item()
    report["kv_detail"] = kv_detail

    with open(OUT, "w") as f:
        json.dump(report, f, indent=1)
    # Compact stdout: forward table + only the diverging block entries.
    print("forwards:", json.dumps(report["forwards"], indent=1))
    diverged = {k: v for k, v in report["blocks"].items()
                if any((("out" in s) and (not s["out"])) or (("in" in s) and (not s["in"])) for s in v.values())}
    first = {}
    for k, v in report["blocks"].items():
        for sub, s in v.items():
            if "out" in s and not s["out"]:
                first.setdefault(sub, []).append(k)
    print("diverged count:", len(diverged), "of", len(report["blocks"]))
    print(json.dumps(diverged, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
