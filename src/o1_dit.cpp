// Ported from ComfyUI comfy/ldm/hidream_o1/model.py (GPL-3.0). Line references in the
// body point at that file unless noted. The LM-as-DiT backbone reuses the Qwen3-VL
// decoder math that te.cpp already carries for the Klein text encoder - here in bf16
// (the diffusion compute dtype) with the two-pass attention and the cross-step prefix
// K/V cache instead of a causal full-sequence pass.
#include "o1_dit.h"

#include "compat.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>

#include "elt.h"
#include "create.h"
#include "norm.h"
#include "ops.h"
#include "sdpa_flash.h"
#include "te.h"

namespace draw {
namespace {

// DRAW_O1_BISECT=<dir>: save the FIRST forward's stage tensors next to the comfy-ref
// probe (DRAW_O1_DEBUG, comfy/ldm/hidream_o1/model.py, also first-forward only) so a
// divergence is located stage by stage. Off in normal runs.
const char *bisect_dir() {
  static const char *d = std::getenv("DRAW_O1_BISECT");
  return d;
}

void dbg(const std::string &name, const at::Tensor &t) {
  static int forwards = -1;
  if (bisect_dir() == nullptr) return;
  if (name == "dbg_forward_start") forwards++;
  if (forwards != 0) return;
  static const bool dir_ok = [] {
    std::filesystem::create_directories(bisect_dir());
    return true;
  }();
  (void)dir_ok;
  std::map<std::string, Tensor> dbg_out;
  dbg_out.emplace(name, compat::from_aten(t.cpu().contiguous()));
  save_safetensors(std::string(bisect_dir()) + "/" + name + ".safetensors", dbg_out);
}

at::Tensor load_bf16(const SafeFile &file, const std::string &key, at::Device device) {
  return compat::to_aten(file.load(key)).to(at::kBFloat16).contiguous().to(device);
}

// comfy.ldm.modules.diffusionmodules.util.timestep_embedding: the mmdit flavor, no
// time_factor (the O1 forward pre-multiplies by 1000 itself, model.py:192).
at::Tensor mmdit_timestep_embedding(const at::Tensor &t, int dim, double max_period) {
  const int64_t half = dim / 2;
  at::Tensor freqs = at::exp(-std::log(max_period) *
                             draw::create_arange(0, half, at::TensorOptions().dtype(at::kFloat)
                                                              .device(t.device())) /
                             half);
  at::Tensor args = t.unsqueeze(1) * freqs.unsqueeze(0);
  at::Tensor embedding = draw::create_cat({at::cos(args), at::sin(args)}, -1);
  if (dim % 2) embedding = draw::create_cat({embedding, draw::create_zeros_like(embedding.slice(-1, 0, 1))}, -1);
  return embedding;
}

}  // namespace

HiDreamO1DiT::HiDreamO1DiT(const O1Config &config, at::Device device, const SafeFile &weights)
    : config_(config), device_(device),
      visual_([] {
        // QWEN3VL_VISION_DEFAULTS (model.py:75-87) with out_hidden 4096 and the
        // deepstack mergers dropped (their weights are absent from the O1 file).
        VisionConfig v;
        v.deepstack_indexes = {};
        return v;
      }(),
              device, weights, VisionLoad::NativeBf16, config.mode) {
  const std::string lm = "model.language_model.";
  embed_q_ = compat::to_aten(weights.load(lm + "embed_tokens.weight")).to(device_);
  embed_scale_ =
      compat::to_aten(weights.load(lm + "embed_tokens.weight_scale")).to(at::kFloat).to(device_);
  final_norm_ = load_bf16(weights, lm + "norm.weight", device_);
  t_in1_ = load_quant_linear(weights, "model.t_embedder1.mlp.0", compat::from_aten_device(device_), config_.mode);
  t_in2_ = load_quant_linear(weights, "model.t_embedder1.mlp.2", compat::from_aten_device(device_), config_.mode);
  x_proj1_ = load_quant_linear(weights, "model.x_embedder.proj1", compat::from_aten_device(device_), config_.mode);
  x_proj2_ = load_quant_linear(weights, "model.x_embedder.proj2", compat::from_aten_device(device_), config_.mode);
  final_ = load_quant_linear(weights, "model.final_layer2.linear", compat::from_aten_device(device_), config_.mode);

  // llama.py's layer weight order: q, k, v, o, then the MLP trio.
  static constexpr const char *kLayerWeights[7] = {
      "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
      "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
  layers_.reserve(config_.layers);
  for (int i = 0; i < config_.layers; i++) {
    const std::string p = lm + "layers." + std::to_string(i) + ".";
    Layer l;
    l.q = load_quant_linear(weights, p + kLayerWeights[0], compat::from_aten_device(device_), config_.mode);
    l.k = load_quant_linear(weights, p + kLayerWeights[1], compat::from_aten_device(device_), config_.mode);
    l.v = load_quant_linear(weights, p + kLayerWeights[2], compat::from_aten_device(device_), config_.mode);
    l.o = load_quant_linear(weights, p + kLayerWeights[3], compat::from_aten_device(device_), config_.mode);
    l.gate = load_quant_linear(weights, p + kLayerWeights[4], compat::from_aten_device(device_), config_.mode);
    l.up = load_quant_linear(weights, p + kLayerWeights[5], compat::from_aten_device(device_), config_.mode);
    l.down = load_quant_linear(weights, p + kLayerWeights[6], compat::from_aten_device(device_), config_.mode);
    l.ln1 = load_bf16(weights, p + "input_layernorm.weight", device_);
    l.ln2 = load_bf16(weights, p + "post_attention_layernorm.weight", device_);
    l.qn = load_bf16(weights, p + "self_attn.q_norm.weight", device_);
    l.kn = load_bf16(weights, p + "self_attn.k_norm.weight", device_);
    layers_.push_back(std::move(l));
  }
}

at::Tensor HiDreamO1DiT::vision_embeds(const at::Tensor &pixel_values,
                                       const at::Tensor &grid) const {
  // model.py:206: image_embeds = self.visual(ref_pv, ref_grid).to(inputs_embeds.dtype)
  // - the tower output cast into the bf16 embed stream.
  return visual_.forward(pixel_values, grid).merged.to(at::kBFloat16);
}

at::Tensor HiDreamO1DiT::two_pass_attention(const at::Tensor &q, const at::Tensor &k,
                                            const at::Tensor &v, int64_t ar_len, int64_t q_len,
                                            int64_t total) const {
  // attention.py:18-42, up to the head-merge the caller does. Both halves are
  // comfy.ops.scaled_dot_product_attention calls, so the 128K-element bypass
  // (ops.py:94: small calls keep ATen's global backend order) and the comfy
  // priority above it live inside sdpa_flash - the census's flash family, the
  // AR pass as the causal <128,64,64,4> variant and the gen/hot pass as
  // <128,128,32,4>.
  const auto ops_sdpa = [](const at::Tensor &qs, const at::Tensor &ks, const at::Tensor &vs,
                           bool causal) {
    return draw::sdpa_flash(qs, ks, vs, 0.0, causal, std::nullopt, true);
  };

  if (q_len < total) {
    // Hot path: every fresh row sits in the gen region, one full-attention call.
    return ops_sdpa(q, k, v, false);
  }
  if (ar_len >= q_len) return ops_sdpa(q, k, v, true);
  if (ar_len <= 0) return ops_sdpa(q, k, v, false);
  at::Tensor out_ar =
      ops_sdpa(q.slice(2, 0, ar_len), k.slice(2, 0, ar_len), v.slice(2, 0, ar_len), true);
  return draw::create_cat({out_ar, ops_sdpa(q.slice(2, ar_len), k, v, false)}, 2);
}

at::Tensor HiDreamO1DiT::forward(const at::Tensor &x, const at::Tensor &timestep,
                                 const std::vector<int32_t> &tokens,
                                 const at::Tensor &position_ids, int64_t ar_len, O1Cache *cache,
                                 const at::Tensor &ref_patches,
                                 const at::Tensor &image_embeds) const {
  const int64_t B = x.size(0), H = x.size(-2), W = x.size(-1);
  const int64_t h_p = H / config_.patch, w_p = W / config_.patch;
  const int64_t tgt = h_p * w_p;
  const int64_t txt_len = static_cast<int64_t>(tokens.size());
  dbg("dbg_forward_start", draw::create_zeros({1}, x.options()));

  if (cache != nullptr && cache->valid && cache->cache_len != ar_len) {
    throw std::runtime_error("O1 cache length " + std::to_string(cache->cache_len) +
                             " does not match ar_len " + std::to_string(ar_len));
  }
  const bool hot = cache != nullptr && cache->valid;
  const int64_t offset = hot ? ar_len : 0;

  // model.py:157-161: pixel patches -> (B, tgt, 3*32*32); i2i appends the ref's
  // 32-patch stream after the noised target (vinputs = cat([z, ref_patches])).
  at::Tensor z = x.view({B, config_.in_channels, h_p, config_.patch, w_p, config_.patch})
                     .permute({0, 2, 4, 1, 3, 5})
                     .reshape({B, tgt, config_.patch_ch()});
  at::Tensor vinputs =
      ref_patches.defined() ? draw::create_cat({z, ref_patches.to(z.scalar_type())}, 1) : z;

  at::Tensor ids = draw::create_tensor(tokens, at::TensorOptions().dtype(at::kLong)).to(device_);
  // The embedding keeps the checkpoint granularity like every int8 table: dequant in fp32,
  // then the stream's bf16 cast (model.py:163 .to(x.dtype)).
  at::Tensor inputs_embeds =
      compat::to_aten(dequant_embedding(compat::from_aten(embed_q_),
                                        compat::from_aten(embed_scale_),
                                        compat::from_aten(ids), 256))
          .to(at::kBFloat16)
          .unsqueeze(0);
  dbg("dbg_embed", inputs_embeds);

  if (image_embeds.defined()) {
    // model.py:208-215: the ViT rows land on the <|image_pad|> positions of the text
    // segment (identical across batch for the shared cond).
    dbg("dbg_image_embeds", image_embeds);
    at::Tensor image_idx = (ids == 151655).nonzero().flatten();
    if (image_idx.numel() != image_embeds.size(0)) {
      throw std::runtime_error("image token count " + std::to_string(image_idx.numel()) +
                               " != ViT output rows " + std::to_string(image_embeds.size(0)));
    }
    inputs_embeds.select(0, 0).index_put_({image_idx}, image_embeds.to(inputs_embeds.scalar_type()));
    dbg("dbg_embed_scatter", inputs_embeds);
  }

  // model.py:190-194: t = 1 - sigma through the TimestepEmbedder, written over the
  // <|tms|> rows only (torch.where token-level injection).
  at::Tensor sigma = timestep.to(at::kFloat) / 1000.0;
  dbg("dbg_sigma", sigma);
  at::Tensor t_emb = [&] {
    at::Tensor t_freq =
        mmdit_timestep_embedding(at::rsub(sigma, 1.0).mul(1000.0), 256, 10000.0)
            .to(inputs_embeds.scalar_type());
    at::Tensor t = compat::to_aten(t_in1_.forward(compat::from_aten(t_freq)));
    return compat::to_aten(t_in2_.forward(compat::from_aten(draw::elt_silu(t))));
  }();
  dbg("dbg_t_emb", t_emb);
  at::Tensor tms_mask = (ids == 151673).unsqueeze(-1);
  inputs_embeds = draw::elt_where(tms_mask, t_emb.unsqueeze(1), inputs_embeds);
  dbg("dbg_embed_tms", inputs_embeds);

  at::Tensor vinputs_embedded =
      compat::to_aten(x_proj2_.forward(compat::from_aten(
          compat::to_aten(x_proj1_.forward(compat::from_aten(vinputs))))));
  dbg("dbg_vemb", vinputs_embedded);
  inputs_embeds = draw::create_cat({inputs_embeds, vinputs_embedded}, 1);
  dbg("dbg_seq", inputs_embeds);

  // model.py:200-201: freqs from the (3, T) ids, then the bf16 cast the layers run in.
  // te_freqs_cis speaks TEConfig; the rope fields it reads are the same table.
  TEConfig rope_cfg;
  rope_cfg.head_dim = config_.head_dim;
  rope_cfg.rope_theta = config_.rope_theta;
  rope_cfg.rope_dims = config_.rope_dims;
  auto freqs = te_freqs_cis(compat::from_aten(position_ids.to(at::kFloat)), rope_cfg);
  at::Tensor cos = compat::to_aten(std::get<0>(freqs)).to(at::kBFloat16);
  at::Tensor sin = compat::to_aten(std::get<1>(freqs)).to(at::kBFloat16);
  at::Tensor neg_sin = compat::to_aten(std::get<2>(freqs)).to(at::kBFloat16);
  dbg("dbg_cos", cos);
  if (hot) {
    cos = cos.slice(1, offset, cos.size(1));
    sin = sin.slice(1, offset, sin.size(1));
    neg_sin = neg_sin.slice(1, offset, neg_sin.size(1));
  }
  at::Tensor matrix =
      compat::to_aten(te_rope_matrix(compat::from_aten(cos), compat::from_aten(sin),
                                     compat::from_aten(neg_sin)));

  at::Tensor hidden = hot ? inputs_embeds.slice(1, offset) : inputs_embeds;
  const int64_t seq = hidden.size(1);
  if (!hot && cache != nullptr) cache->kv.assign(config_.layers, {});

  for (int i = 0; i < config_.layers; i++) {
    const Layer &l = layers_[i];
    at::Tensor h = norm_rms_norm(hidden, {hidden.size(-1)}, l.ln1, config_.norm_eps);
    at::Tensor q = compat::to_aten(l.q.forward(compat::from_aten(h)))
                       .view({B, seq, config_.heads, config_.head_dim})
                       .transpose(1, 2);
    at::Tensor k =
        compat::to_aten(l.k.forward(compat::from_aten(h)))
            .view({B, seq, config_.kv_heads, config_.head_dim})
            .transpose(1, 2);
    at::Tensor v =
        compat::to_aten(l.v.forward(compat::from_aten(h)))
            .view({B, seq, config_.kv_heads, config_.head_dim})
            .transpose(1, 2);
    q = norm_rms_norm(q, {config_.head_dim}, l.qn, config_.norm_eps);
    k = norm_rms_norm(k, {config_.head_dim}, l.kn, config_.norm_eps);
    q = compat::to_aten(te_apply_rope_split_half1(compat::from_aten(q),
                                                  compat::from_aten(matrix)));
    k = compat::to_aten(te_apply_rope_split_half1(compat::from_aten(k),
                                                  compat::from_aten(matrix)));

    // llama.py:941-955 via model.py's (K_i, V_i, cache_len) tuple: the prefix is cat'ed
    // ahead of the fresh rows (a new tensor each layer, like the reference).
    int64_t kv_len = seq;
    if (hot) {
      k = draw::create_cat({cache->kv[i].first, k}, 2);
      v = draw::create_cat({cache->kv[i].second, v}, 2);
      kv_len = ar_len + seq;
    } else if (cache != nullptr) {
      cache->kv[i] = {k.slice(2, 0, ar_len).contiguous(), v.slice(2, 0, ar_len).contiguous()};
    }

    at::Tensor o_raw = two_pass_attention(q, k, v, ar_len, seq, kv_len);
    if (i == 0) {
      dbg("dbg_q_rope0", q);
      dbg("dbg_k_rope0", k);
      dbg("dbg_attn0", o_raw);
    }
    at::Tensor o = o_raw.transpose(1, 2).reshape({B, seq, int64_t{config_.heads} * config_.head_dim});
    at::Tensor attn_out = compat::to_aten(l.o.forward(compat::from_aten(o)));
    if (i == 0) dbg("dbg_attn_out0", attn_out);
    hidden = draw::elt_add(hidden, attn_out);

    h = norm_rms_norm(hidden, {hidden.size(-1)}, l.ln2, config_.norm_eps);
    // llama.py:987-1001 with the separate-projection fallback (the O1 forward calls the
    // block without a prefetch queue, so the CombinedLinear stays unprepared): silu(gate)
    // * up in bf16, then down as a plain int8 linear - the fused-swiglu and split-gate/up
    // paths compute the same value chain, and this shape runs the split one.
    at::Tensor act = draw::elt_silu_mul(
        compat::to_aten(l.gate.forward(compat::from_aten(h))),
        compat::to_aten(l.up.forward(compat::from_aten(h))));
    at::Tensor mlp_out = compat::to_aten(l.down.forward(compat::from_aten(act)));
    if (i == 0) {
      dbg("dbg_mlp_act0", act);
      dbg("dbg_mlp_out0", mlp_out);
    }
    draw::elt_add_into(hidden, mlp_out);
    if (i == 0) dbg("dbg_l0", hidden);
  }
  if (!hot && cache != nullptr) {
    cache->cache_len = ar_len;
    cache->valid = true;
  }

  hidden = norm_rms_norm(hidden, {hidden.size(-1)}, final_norm_, config_.norm_eps);
  dbg("dbg_norm", hidden);
  // model.py:299-302: the target rows sit after the text segment; the hot path shifts by
  // the cached prefix.
  at::Tensor target_hidden = hidden.slice(1, txt_len - offset, txt_len - offset + tgt);
  dbg("dbg_target", target_hidden);
  at::Tensor x_pred_tgt =
      compat::to_aten(final_.forward(compat::from_aten(target_hidden)));
  dbg("dbg_pred", x_pred_tgt);

  // model.py:306-310: unpatchify in bf16, then the fp32 velocity subtraction.
  at::Tensor x_pred_img = x_pred_tgt.view({B, h_p, w_p, config_.in_channels, config_.patch,
                                           config_.patch})
                             .permute({0, 3, 1, 4, 2, 5})
                             .reshape({B, config_.in_channels, H, W});
  at::Tensor out = draw::elt_div_f32(
      draw::elt_sub_f32(x.to(at::kFloat), x_pred_img.to(at::kFloat)),
      sigma.view({B, 1, 1, 1}).clamp_min(1e-3));
  dbg("dbg_out", out);
  return out;
}
}  // namespace draw
