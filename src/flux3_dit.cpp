// Ported from ComfyUI comfy/ldm/flux3/model.py (GPL-3.0). Line references in the body
// point at that file unless noted.
#include "flux3_dit.h"

#include <cmath>
#include <optional>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include <stdexcept>
#include <string>

#include "kitchen_attn.h"
#include "sdpa_flash.h"
// The ATen TORCH_CHECK spelling the reference code paths keep: same message
// text, a plain throw (the compat link is gone).
#define TORCH_CHECK(cond, ...) \
  do { \
    if (!(cond)) throw std::runtime_error(std::string(__VA_ARGS__)); \
  } while (0)

namespace draw {
namespace {

// DRAW_FLUX3_BISECT=<dir>: save the FIRST forward's stage tensors (fp32 copies) next to
// the comfy-ref probe (DRAW_FLUX3_DEBUG, comfy/ldm/flux3/model.py, also first-forward
// only) so a divergence is located stage by stage. Off in normal runs.
const char *bisect_dir() {
  static const char *d = std::getenv("DRAW_FLUX3_BISECT");
  return d;
}

void dbg(const std::string &name, const Tensor &t) {
  static int forwards = -1;
  if (bisect_dir() == nullptr) return;
  if (name == "dbg_forward_start") forwards++;
  if (forwards > 0) return;
  // bf16 stays bf16: the values are bf16 already, the python probe compares in fp32.
  save_safetensors(std::string(bisect_dir()) + "/" + name + ".safetensors",
                   {{name, t.cpu().contiguous()}});
}

// The checkpoint's comfy_quant blob is JSON; only int8_tensorwise + convrot exists here,
// which is what every quantized layer of this model carries.
int convrot_group(const SafeFile &file, const std::string &layer) {
  const std::optional<std::string> blob = file.comfy_quant(layer);
  if (!blob) throw std::runtime_error(layer + ": expected an int8 convrot layer, found none");
  const nlohmann::json conf = nlohmann::json::parse(*blob);
  if (conf.value("format", "") != "int8_tensorwise") {
    throw std::runtime_error(layer + ": unsupported quant format " + conf.value("format", "?"));
  }
  if (!conf.value("convrot", false)) {
    throw std::runtime_error(layer + ": int8 weights without convrot are not supported");
  }
  return conf.value("convrot_groupsize", 256);
}

Tensor load_bf16(const SafeFile &file, const std::string &key, Device device) {
  return file.load(key).to(DType::BFloat16).contiguous().to(device);
}

QuantLinear load_quant(const SafeFile &file, const std::string &layer, Device device,
                       QuantMode mode) {
  const int group = convrot_group(file, layer);
  Tensor w = file.load(layer + ".weight");
  Tensor s = file.load(layer + ".weight_scale").to(DType::Float);
  QuantLinear out;
  out.group = group;
  out.mode = mode;
  if (mode == QuantMode::INT8_MM) {
    out.w = w.contiguous().to(device);
    out.w_scale = s.to(device);
  } else {
    out.w_deq = dequant_convrot_weight(w, s, group, DType::BFloat16).to(device);
  }
  return out;
}

}  // namespace

Flux3DiT::Flux3DiT(const Flux3Config &config, Device device, const SafeFile &weights)
    : config_(config), device_(device) {
  // model_detection.py:273: flow_map is keyed off the ref_time_in weights - the distilled
  // klein has them, the base variant doesn't (and must not touch them).
  flow_map_ = weights.has("ref_time_in.in_layer.weight");
  emb_in_image_ = load_bf16(weights, "emb_in.image.weight", device);
  emb_in_cond_ = load_bf16(weights, "emb_in.image_cond.weight", device);
  txt_in_w_ = load_bf16(weights, "txt_in.weight", device);
  time_in_1_ = load_bf16(weights, "time_in.in_layer.weight", device);
  time_in_2_ = load_bf16(weights, "time_in.out_layer.weight", device);
  if (flow_map_) {
    ref_time_in_1_ = load_bf16(weights, "ref_time_in.in_layer.weight", device);
    ref_time_in_2_ = load_bf16(weights, "ref_time_in.out_layer.weight", device);
  }
  early_image_ = load_bf16(weights, "early_stream_modulations.image.lin.weight", device);
  early_cond_ = load_bf16(weights, "early_stream_modulations.image_cond.lin.weight", device);
  early_txt_ = load_bf16(weights, "early_stream_modulations.txt.lin.weight", device);
  single_image_ = load_bf16(weights, "single_stream_modulations.image.lin.weight", device);
  single_cond_ = load_bf16(weights, "single_stream_modulations.image_cond.lin.weight", device);
  single_txt_ = load_bf16(weights, "single_stream_modulations.txt.lin.weight", device);
  final_ada_ = load_bf16(weights, "final_layer.image.adaLN_modulation.1.weight", device);
  final_lin_ = load_bf16(weights, "final_layer.image.linear.weight", device);

  const auto load_block = [&](const std::string &p) {
    Block b;
    b.qkv = load_quant(weights, p + ".qkv", device, config.mode);
    b.attn_out = load_quant(weights, p + ".attn_out", device, config.mode);
    b.mlp_in = load_quant(weights, p + ".mlp_in", device, config.mode);
    b.mlp_out = load_quant(weights, p + ".mlp_out", device, config.mode);
    // QKNorm stores its scales under ".scale", not ".weight" (model.py:19-20).
    b.norm_q = load_bf16(weights, p + ".norm.query_norm.scale", device);
    b.norm_k = load_bf16(weights, p + ".norm.key_norm.scale", device);
    // attention.py:90-102: a comfy_attention.config blob selects the attention function;
    // comfy_kitchen_int8 lands on the SAGE kernel when it is available on this device.
    // An unknown value must not silently fall back to SDPA: the int8 kernel and any
    // SDPA are not bit-compatible, so the render would just be wrong (same philosophy
    // as hidream-o1's i2i rejection).
    if (weights.has(p + ".comfy_attention.config")) {
      const Tensor blob = weights.load(p + ".comfy_attention.config").cpu();
      const std::string conf(static_cast<const char *>(blob.const_data_ptr()),
                             static_cast<const char *>(blob.const_data_ptr()) + blob.numel());
      const nlohmann::json j = nlohmann::json::parse(conf);
      if (j.value("attention", "") == "comfy_kitchen_int8") {
        TORCH_CHECK(kitchen_int8_attention_is_available(),
                    "checkpoint wants comfy_kitchen_int8 attention but it is unavailable");
        b.kitchen_attention = true;
      } else {
        throw std::runtime_error(p + ": unsupported attention config '" + conf + "'");
      }
    }
    return b;
  };
  for (int i = 0; i < config.depth; i++) {
    image_blocks_.push_back(load_block("content_mode_blocks.image." + std::to_string(i)));
    cond_blocks_.push_back(load_block("content_mode_blocks.image_cond." + std::to_string(i)));
    txt_blocks_.push_back(load_block("txt_mode_blocks." + std::to_string(i)));
  }
  for (int i = 0; i < config.single_blocks; i++) {
    single_blocks_.push_back(load_block("single_blocks." + std::to_string(i)));
  }
}

Tensor Flux3DiT::image_ids(int64_t h, int64_t w, int64_t index) const {
  // model.py:107-113: (t, row * 0.5, col * 0.5, l); references share the l axis.
  const TensorOptions f32 = TensorOptions().dtype_(kFloat).device_(device_);
  Tensor ids = zeros({h, w, 4}, f32);
  ids.select(-1, 1).copy_(arange(h, f32).unsqueeze(1) * config_.image_rope_scale);
  ids.select(-1, 2).copy_(arange(w, f32).unsqueeze(0) * config_.image_rope_scale);
  ids.select(-1, 3).add_(static_cast<double>(index));
  return ids.flatten(0, 1);
}

Tensor Flux3DiT::text_ids(int64_t length) const {
  // model.py:118-121: only the l axis moves, 0..length-1.
  const TensorOptions f32 = TensorOptions().dtype_(kFloat).device_(device_);
  Tensor ids = zeros({length, 4}, f32);
  ids.select(-1, 3).copy_(arange(length, f32));
  return ids;
}

Tensor Flux3DiT::rope(const Tensor &ids) const {
  // EmbedND (flux/layers.py:25-39) with 4 axes of 32; embed_nd cats the per-axis rope
  // tables along -3 and unsqueezes the head dim, then model.py:124 transposes to
  // (1, N, 1, 64, 2, 2) for the packed-qkv chunk layout.
  return embed_nd(ids.unsqueeze(0), {32, 32, 32, 32}, 10000).transpose(1, 2).contiguous();
}

std::tuple<Tensor, Tensor, Tensor> Flux3DiT::mod3(const Tensor &lin, const Tensor &vec) const {
  Tensor v = vec.dim() == 2 ? vec.unsqueeze(1) : vec;
  auto parts = linear(v.silu(), lin).chunk(3, -1);
  // ModulationOut(*out[:3]): shift | scale | gate.
  return {parts[0], parts[1], parts[2]};
}

Tensor Flux3DiT::mlp_embed(const Tensor &in_w, const Tensor &out_w, const Tensor &x) const {
  return linear(linear(x, in_w).silu(), out_w);
}

Tensor Flux3DiT::block_forward(
    const Block &block, const Tensor &x, const Tensor &pe,
    const std::vector<std::tuple<int64_t, int64_t, Tensor, Tensor, Tensor>> &spans,
    const std::string &label) const {
  const int64_t B = x.size(0), N = x.size(1);
  const int heads = config_.heads, hd = config_.head_dim;

  // model.py:58-60: the first span's shift/scale normalize every row, later spans redo
  // their rows against the same pre_norm.
  const auto &first = spans[0];
  Tensor x_mod = adaln(x, std::get<3>(first), std::get<2>(first), config_.eps);
  for (size_t i = 1; i < spans.size(); i++) {
    const auto &span = spans[i];
    x_mod.slice(1, std::get<0>(span), std::get<1>(span))
        .copy_(adaln(x.slice(1, std::get<0>(span), std::get<1>(span)), std::get<3>(span),
                     std::get<2>(span), config_.eps));
  }

  Tensor qkv = block.qkv.forward(x_mod);
  auto parts = qkv.chunk(3, -1);
  Tensor q = parts[0].reshape({B, N, heads, hd});
  Tensor k = parts[1].reshape({B, N, heads, hd});
  Tensor v = parts[2].reshape({B, N, heads, hd});
  Tensor mlp = block.mlp_in.forward(x_mod);
  if (label.find("txt_b0") != std::string::npos || label == "dbg_image_b0") {
    dbg(label + ".x_mod", x_mod);
    dbg(label + ".qkv", qkv);
    dbg(label + ".mlp", mlp);
  }

  std::tie(q, k) = rms_rope(q, k, pe, block.norm_q, block.norm_k, config_.eps);
  if (label.find("txt_b0") != std::string::npos)
    save_safetensors("/tmp/f3_probe_" + std::string("ours") + "/q_rope.safetensors",
                     {{"q", q.cpu().contiguous()}});
  if (label.find("txt_b0") != std::string::npos || label == "dbg_image_b0") {
    dbg(label + ".q_rope", q);
    dbg(label + ".k_rope", k);
  }

  Tensor merged;
  if (block.kitchen_attention) {
    // attention.py:671-686 attention_comfy_kitchen_int8: (B, N, H, Dh) views transpose
    // to (B, H, N, Dh) and go through the SAGE kernel; no SdpPriority - the reference
    // never reaches torch SDPA on this path.
    Tensor o = kitchen_int8_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2));
    merged = o.transpose(1, 2).reshape({B, N, int64_t{heads} * hd});
  } else {
    // model.py:70: optimized_attention over the whole joint sequence, comfy.ops backend
    // order since these calls are far above the 128K small-input branch. The census's
    // flash family: the vendored kernels claim it (the wrapper owns the SdpPriority
    // this call site used to hold).
    Tensor qs = q.permute({0, 2, 1, 3});
    Tensor ks = k.permute({0, 2, 1, 3});
    Tensor vs = v.permute({0, 2, 1, 3});
    Tensor o = sdpa_flash(qs, ks, vs, 0.0, false, std::nullopt, false);
    merged = o.permute({0, 2, 1, 3}).reshape({B, N, int64_t{heads} * hd});
  }
  Tensor out = block.attn_out.forward(merged);
  if (label.find("txt_b0") != std::string::npos || label == "dbg_image_b0") {
    dbg(label + ".attn", merged);
    dbg(label + ".attn_out", out);
  }

  // model.py:72: linear_input_act(mlp_out, mlp, "swiglu", residual=out, ones) -
  // addcmul(attn_out, swiglu_out, 1) in bf16, one rounding on the product.
  Tensor mlp_act = block.mlp_out.forward_swiglu(mlp);
  out = addcmul(out, mlp_act, ones_like(out.slice(-1, 0, 1)));
  if (label.find("txt_b0") != std::string::npos || label == "dbg_image_b0") {
    dbg(label + ".mlp_act", mlp_act);
    dbg(label + ".out_total", out);
  }

  // model.py:75-76: each span's gate lands in place over its rows.
  for (const auto &span : spans) {
    Tensor span_x = x.slice(1, std::get<0>(span), std::get<1>(span));
    span_x.addcmul_(out.slice(1, std::get<0>(span), std::get<1>(span)), std::get<4>(span));
  }
  dbg(label, x);
  return x;
}

Tensor Flux3DiT::preprocess_txt(const Tensor &context) const {
  // model_base.py:1158 preprocess_conds for the text stream only (t2i): the t=0
  // modulation without a flow-map target - the base checkpoint has no ref_time_in, so
  // comfy's extra_conds runs this once per conditioning and deletes c_crossattn.
  const TensorOptions bf16 = TensorOptions().dtype_(kBFloat16).device_(context.device());
  Tensor te0 = timestep_embedding(zeros({1}, bf16), 256);
  Tensor vec0 = mlp_embed(time_in_1_, time_in_2_, te0);
  return txt_stream(context, vec0);
}

Tensor Flux3DiT::txt_stream(const Tensor &context, const Tensor &vec0) const {
  // model.py:187-202: txt_in GEMM then the 5 txt blocks under the stream's modulation.
  Tensor txt = linear(context, txt_in_w_);
  save_safetensors("/tmp/f3_probe/txt_in.safetensors", {{"x", txt.cpu().contiguous()}});
  const auto [t_shift, t_scale, t_gate] = mod3(early_txt_, vec0);
  save_safetensors("/tmp/f3_probe/mod3.safetensors",
                   {{"s", t_scale.cpu().contiguous()}, {"g", t_gate.cpu().contiguous()}});
  Tensor ids = text_ids(txt.size(1));
  Tensor pe = rope(ids);
  save_safetensors("/tmp/f3_probe/pe.safetensors", {{"pe", pe.cpu().contiguous()}});
  const std::vector<std::tuple<int64_t, int64_t, Tensor, Tensor, Tensor>> spans{
      {0, txt.size(1), t_shift, t_scale, t_gate}};
  for (size_t bi = 0; bi < txt_blocks_.size(); bi++) {
    txt = block_forward(txt_blocks_[bi], txt, pe, spans,
                        "dbg_txt_b" + std::to_string(bi));
    if (bi == 0) save_safetensors("/tmp/f3_probe/b0.safetensors", {{"b0", txt.cpu().contiguous()}});
  }
  return txt;
}

std::pair<Tensor, Tensor> Flux3DiT::ref_stream(const std::vector<Tensor> &ref_latents,
                                               const Tensor &vec0) const {
  // model.py:190-193: emb_in.image_cond GEMM then the 5 image_cond blocks under the
  // stream's modulation; reference i takes l = -1 - i on the rope's 4th axis. The ids
  // ride along because the joint sequence needs them again for the image_cond span.
  std::vector<Tensor> flat;
  flat.reserve(ref_latents.size());
  for (const Tensor &ref : ref_latents) {
    flat.push_back(ref.flatten(2).transpose(1, 2));
  }
  Tensor refs = linear(cat(flat, 1), emb_in_cond_);
  std::vector<Tensor> rids;
  rids.reserve(ref_latents.size());
  for (size_t i = 0; i < ref_latents.size(); i++) {
    rids.push_back(image_ids(ref_latents[i].size(-2), ref_latents[i].size(-1),
                             -1 - static_cast<int64_t>(i)));
  }
  Tensor ids = cat(rids, 0);
  dbg("dbg_ref_ids", ids);
  const auto [c_shift, c_scale, c_gate] = mod3(early_cond_, vec0);
  Tensor pe = rope(ids);
  const std::vector<std::tuple<int64_t, int64_t, Tensor, Tensor, Tensor>> spans{
      {0, refs.size(1), c_shift, c_scale, c_gate}};
  for (size_t bi = 0; bi < cond_blocks_.size(); bi++) {
    refs = block_forward(cond_blocks_[bi], refs, pe, spans,
                         "dbg_image_cond_b" + std::to_string(bi));
  }
  return {refs, ids};
}

Tensor Flux3DiT::preprocess_ref(const std::vector<Tensor> &ref_latents) const {
  // model_base.py:1158 preprocess_conds' reference half: the image_cond stream at t=0,
  // cached beside txt_states by the base variant's extra_conds. The stream is a pure
  // function of the ref latents, so the once-computed states stand in for the per-cond
  // recomputation comfy does - bitwise, because the kernels see identical inputs.
  const TensorOptions bf16 = TensorOptions().dtype_(kBFloat16).device_(ref_latents[0].device());
  Tensor te0 = timestep_embedding(zeros({1}, bf16), 256);
  Tensor vec0 = mlp_embed(time_in_1_, time_in_2_, te0);
  return ref_stream(ref_latents, vec0).first;
}

Tensor Flux3DiT::forward(const Tensor &x, const Tensor &t, const Tensor &context,
                         const std::vector<double> &sigmas,
                         const std::vector<Tensor> &ref_latents, const Tensor &txt_states,
                         const Tensor &ref_states,
                         const std::vector<std::array<int64_t, 2>> &ref_shapes) const {
  const int64_t B = x.size(0), H = x.size(-2), W = x.size(-1);
  const TensorOptions bf16 = TensorOptions().dtype_(kBFloat16).device_(x.device());
  dbg("dbg_forward_start", zeros({1}, bf16));

  // model.py:164-169: the flow map embeds the sigma this step jumps to; the schedule
  // indexes are read off the sampler's own sigmas tensor. The base variant has no
  // flow map (and no ref_time_in weights): its modulation carries the t=0 term only.
  Tensor vec_target;
  if (flow_map_ && !sigmas.empty()) {
    std::vector<float> f(sigmas.begin(), sigmas.end());
    Tensor sample_sigmas =
        tensor(f, TensorOptions().dtype_(kFloat).device_(x.device()));
    const int64_t i = sub(sample_sigmas, t[0]).abs().argmin().item<int64_t>();
    Tensor target =
        sample_sigmas[std::min(i + 1, sample_sigmas.size(0) - 1)].reshape({1});
    Tensor tet = timestep_embedding(target.to(bf16), 256);
    dbg("dbg_tet", tet);
    vec_target = mlp_embed(ref_time_in_1_, ref_time_in_2_, tet);
    dbg("dbg_ref_t", vec_target);
  }

  // model.py:126-151 via the flow_map path of extra_conds: the distilled early blocks
  // re-run every step, with the whole vec (time 0 + vec_target) instead of just
  // vec_target. The base variant rides the precomputed txt_states/ref_states through
  // the conds (model_base.py:1160), batched over the branches by cond_cat.
  Tensor txt;
  Tensor te0 = timestep_embedding(zeros({1}, bf16), 256);
  dbg("dbg_te0", te0);
  Tensor vec0 = mlp_embed(time_in_1_, time_in_2_, te0);
  dbg("dbg_time0", vec0);
  if (vec_target.defined()) vec0 = vec0 + vec_target;
  dbg("dbg_vec0", vec0);
  TORCH_CHECK(txt_states.defined() || context.defined(),
              "forward needs the raw context or precomputed txt_states");
  if (txt_states.defined()) {
    txt = txt_states;
  } else {
    txt = txt_stream(context, vec0);
  }

  Tensor refs;
  Tensor ref_pe_ids;
  if (ref_states.defined()) {
    // Precomputed by preprocess_ref (the base i2i chain): only the rope ids are still
    // needed, from the ref_shapes constant that rides the conds beside the states.
    TORCH_CHECK(!ref_shapes.empty(), "ref_states without ref_shapes");
    refs = ref_states;
    std::vector<Tensor> rids;
    rids.reserve(ref_shapes.size());
    for (size_t i = 0; i < ref_shapes.size(); i++) {
      rids.push_back(image_ids(ref_shapes[i][0], ref_shapes[i][1],
                               -1 - static_cast<int64_t>(i)));
    }
    ref_pe_ids = cat(rids, 0);
  } else if (!ref_latents.empty()) {
    auto [refs_out, ids] = ref_stream(ref_latents, vec0);
    refs = refs_out;
    ref_pe_ids = ids;
  }

  // model.py:177-182: the image stream embeds t in the compute dtype; text and
  // references sit at t = 0. The cat is [timestep(B,), 0]: vec_img is one row per
  // sample, vec_zero the single t=0 row (model.py:237).
  Tensor vec = mlp_embed(time_in_1_, time_in_2_,
                         timestep_embedding(cat({t, zeros({1}, t.options())}).to(DType::BFloat16),
                                            256));
  if (vec_target.defined()) vec = vec + vec_target;
  Tensor vec_img = vec.slice(0, 0, B), vec_zero = vec.slice(0, B, B + 1);
  dbg("dbg_vec", vec);
  const auto [i_shift, i_scale, i_gate] = mod3(early_image_, vec_img);
  dbg("dbg_early_shift", i_shift);
  dbg("dbg_early_scale", i_scale);
  dbg("dbg_early_gate", i_gate);

  Tensor img = linear(x.flatten(2).transpose(1, 2), emb_in_image_);
  dbg("dbg_img_in", img);
  {
    Tensor pe = rope(image_ids(H, W, 0));
    const std::vector<std::tuple<int64_t, int64_t, Tensor, Tensor, Tensor>> spans{
        {0, H * W, i_shift, i_scale, i_gate}};
    for (size_t bi = 0; bi < image_blocks_.size(); bi++) {
      img = block_forward(image_blocks_[bi], img, pe, spans,
                          "dbg_image_b" + std::to_string(bi));
    }
  }

  // model.py:184-194: the joint sequence is [image, image_cond, text], one span per part,
  // the image span modulated by vec_img and the rest by vec_zero.
  std::vector<std::tuple<int64_t, int64_t, Tensor, Tensor, Tensor>> spans;
  std::vector<Tensor> id_parts = {image_ids(H, W, 0)};
  std::vector<Tensor> joint_parts = {img};
  int64_t start = H * W;
  {
    const auto [s, sc, g] = mod3(single_image_, vec_img);
    spans.emplace_back(0, H * W, s, sc, g);
  }
  if (refs.defined()) {
    const auto [s, sc, g] = mod3(single_cond_, vec_zero);
    spans.emplace_back(start, start + refs.size(1), s, sc, g);
    id_parts.push_back(ref_pe_ids);
    joint_parts.push_back(refs);
    start += refs.size(1);
  }
  {
    const auto [s, sc, g] = mod3(single_txt_, vec_zero);
    spans.emplace_back(start, start + txt.size(1), s, sc, g);
  }
  id_parts.push_back(text_ids(txt.size(1)));
  joint_parts.push_back(txt);
  Tensor ids_joint = cat(id_parts, 0);
  dbg("dbg_joint_ids", ids_joint);
  Tensor pe = rope(ids_joint);
  dbg("dbg_span0_shift", std::get<2>(spans[0]));
  dbg("dbg_span0_scale", std::get<3>(spans[0]));
  dbg("dbg_span0_gate", std::get<4>(spans[0]));
  dbg("dbg_span_last_shift", std::get<2>(spans.back()));
  dbg("dbg_span_last_scale", std::get<3>(spans.back()));
  dbg("dbg_span_last_gate", std::get<4>(spans.back()));

  // model.py:210: torch.cat([img, refs, txt], dim=1).
  Tensor joint = cat(joint_parts, 1);
  for (size_t bi = 0; bi < single_blocks_.size(); bi++) {
    joint = block_forward(single_blocks_[bi], joint, pe, spans,
                          "dbg_joint_b" + std::to_string(bi));
  }

  // LastLayer (flux/layers.py:446-460): adaLN_modulation is Sequential(SiLU, Linear);
  // shift is the first chunk, scale the second. The head dim comes back here (B,1,C) -
  // a (B,C) target right-aligns against (B,N,C) and would collide with N at B>1.
  Tensor vec_final = vec_img.dim() == 2 ? vec_img.unsqueeze(1) : vec_img;
  auto target = linear(vec_final.silu(), final_ada_).chunk(2, -1);
  Tensor out = adaln(joint.slice(1, 0, H * W), target[1], target[0], config_.eps);
  out = linear(out, final_lin_);
  return out.transpose(1, 2).reshape({B, config_.in_channels, H, W});
}

}  // namespace draw
