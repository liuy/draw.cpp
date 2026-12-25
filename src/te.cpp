// Ported from ComfyUI comfy/text_encoders/llama.py (GPL-3.0). Line references in the
// body point at that file unless noted otherwise.
#include "te.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "ops.h"
#include "quant.h"
#include "text_encode.h"

namespace draw {
namespace {

// comfy_kitchen eager/rope.py:40-53: x pairs (x[..., i], x[..., i + half]) rotate by the
// per-frequency 2x2 matrix m; the diagonal gets the even terms, the off-diagonals the
// cross terms. TE runs fp32 end to end, so freqs_cis.dtype == x.dtype and no upcast.
at::Tensor apply_rope_split_half1(const at::Tensor &x, const at::Tensor &m) {
  const int64_t half = x.size(-1) / 2;
  // ATen's C++ diagonal takes (offset, dim1, dim2) - offset first, unlike its name order.
  at::Tensor diagonal = m.diagonal(/*offset=*/0, /*dim1=*/-2, /*dim2=*/-1).movedim(-1, -2);  // (..., 2, half)
  at::Tensor out = x.unflatten(-1, {2, half}) * diagonal;
  // out[..., 0, :] += x[..., half:] * m[..., 0, 1];  out[..., 1, :] += x[..., :half] * m[..., 1, 0]
  out.select(-2, 0).addcmul_(x.slice(-1, half, x.size(-1)), m.select(-2, 0).select(-1, 1));
  out.select(-2, 1).addcmul_(x.slice(-1, 0, half), m.select(-2, 1).select(-1, 0));
  return out.reshape(x.sizes());
}

/** comfy.ldm.common_dit.rms_norm: F.rms_norm over the last dim with the weight. */
at::Tensor rms(const at::Tensor &x, const at::Tensor &w, double eps) {
  return at::rms_norm(x, {x.size(-1)}, w, eps);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(int64_t seq_len, at::Device device,
                                                            const TEConfig &cfg) {
  at::Tensor numerator =
      at::arange(0, cfg.head_dim, 2, at::TensorOptions().device(device)).to(at::kFloat);
  at::Tensor inv_freq =
      1.0 / at::pow(at::scalar_tensor(cfg.rope_theta, at::TensorOptions().dtype(at::kFloat).device(device)),
                    numerator / cfg.head_dim);
  at::Tensor pos = at::arange(seq_len, at::TensorOptions().device(device)).to(at::kFloat);
  // inv_freq (1, 64, 1) @ pos (1, 1, S) -> (1, 64, S) -> (1, S, 64)
  at::Tensor freqs = at::matmul(inv_freq.unsqueeze(0).unsqueeze(2), pos.unsqueeze(0).unsqueeze(1))
                         .transpose(1, 2);
  at::Tensor emb = at::cat({freqs, freqs}, -1);  // (1, S, 128)
  at::Tensor cos = emb.cos().unsqueeze(1);       // (1, 1, S, 128)
  at::Tensor sin = emb.sin().unsqueeze(1);       // (1, 1, S, 128)
  const int64_t split = sin.size(-1) / 2;
  return {cos, sin.slice(-1, 0, split), -sin.slice(-1, split, sin.size(-1))};
}

at::Tensor te_rope_matrix(const at::Tensor &cos, const at::Tensor &sin,
                          const at::Tensor &neg_sin) {
  const int64_t half = sin.size(-1);
  at::Tensor matrix =
      at::stack({cos.slice(-1, 0, half), neg_sin, sin, cos.slice(-1, half, cos.size(-1))}, -1);
  std::vector<int64_t> shape = cos.sizes().vec();
  shape.back() = half;
  shape.push_back(2);
  shape.push_back(2);
  return matrix.reshape(shape);  // (1, 1, S, 64, 2, 2)
}

at::Tensor te_slice_context(const at::Tensor &hidden, const std::vector<int32_t> &tokens) {
  int seen = 0;
  size_t keep_from = 0;
  for (size_t i = 0; i < tokens.size(); i++) {
    if (tokens[i] == kImStart && ++seen == 2) {
      keep_from = i;
      break;
    }
  }
  return hidden.slice(1, keep_from, hidden.size(1));
}

Qwen3VL8B::Qwen3VL8B(const TEConfig &cfg, at::Device device, SafeFile &weights)
    : cfg_(cfg), device_(device), weights_(weights) {
  // resident: a 622 MB int8 gather table keeps the embedding a cheap row gather instead
  // of a full-table upload per encode
  embed_q_ = weights_.load("model.embed_tokens.weight").to(device_);
  embed_scale_ = weights_.load("model.embed_tokens.weight_scale").to(device_);
  norms_.reserve(cfg_.layers);
  for (int i = 0; i < cfg_.layers; i++) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    Norms n;
    // resident, tiny; the checkpoint bf16 values are exact in fp32
    n.ln1 = weights_.load(p + "input_layernorm.weight").to(device_).to(at::kFloat);
    n.ln2 = weights_.load(p + "post_attention_layernorm.weight").to(device_).to(at::kFloat);
    n.qn = weights_.load(p + "self_attn.q_norm.weight").to(device_).to(at::kFloat);
    n.kn = weights_.load(p + "self_attn.k_norm.weight").to(device_).to(at::kFloat);
    norms_.push_back(std::move(n));
  }
}

at::Tensor Qwen3VL8B::layer_weight(const std::string &name) const {
  at::Tensor w8 = weights_.load(name + ".weight").to(device_);
  at::Tensor s = weights_.load(name + ".weight_scale").to(at::kFloat).to(device_);
  return dequant_convrot_weight(w8, s, cfg_.group, at::kFloat);
}

TEOutput Qwen3VL8B::encode(const std::vector<int32_t> &tokens,
                           const std::vector<int> &prelayer_blocks) const {
  const int64_t S = static_cast<int64_t>(tokens.size());
  if (S == 0) throw std::runtime_error("TE encode: empty token sequence");
  at::Tensor ids =
      at::tensor(tokens, at::TensorOptions().dtype(at::kLong)).to(device_);  // (S,)
  at::Tensor x = dequant_embedding(embed_q_, embed_scale_, ids, cfg_.group);  // (S, hidden) fp32
  x = x.unsqueeze(0);

  auto [cos, sin, neg_sin] = te_freqs_cis(S, device_, cfg_);
  const at::Tensor matrix = te_rope_matrix(cos, sin, neg_sin);
  // llama.py:937: the causal mask is a float bias at finfo.min / 4 above the diagonal.
  const float bias = std::numeric_limits<float>::lowest() / 4.0f;
  const at::Tensor mask =
      at::full({S, S}, bias, at::TensorOptions().dtype(at::kFloat).device(device_)).triu(1);

  TEOutput out;
  std::vector<at::Tensor> pres;
  auto want = [&](int i) {
    return std::find(prelayer_blocks.begin(), prelayer_blocks.end(), i) != prelayer_blocks.end();
  };

  for (int i = 0; i < cfg_.layers; i++) {
    if (want(i)) pres.push_back(x.clone());  // llama.py:972-974: the layer's INPUT
    const std::string p = "model.layers." + std::to_string(i) + ".";
    const Norms &n = norms_[i];

    at::Tensor h = rms(x, n.ln1, cfg_.norm_eps);
    at::Tensor q = layer_weight(p + "self_attn.q_proj");
    at::Tensor k = layer_weight(p + "self_attn.k_proj");
    at::Tensor v = layer_weight(p + "self_attn.v_proj");
    q = at::linear(h, q).view({1, S, cfg_.heads, cfg_.head_dim}).transpose(1, 2);
    k = at::linear(h, k).view({1, S, cfg_.kv_heads, cfg_.head_dim}).transpose(1, 2);
    v = at::linear(h, v).view({1, S, cfg_.kv_heads, cfg_.head_dim}).transpose(1, 2);
    q = rms(q, n.qn, cfg_.norm_eps);
    k = rms(k, n.kn, cfg_.norm_eps);
    q = apply_rope_split_half1(q, matrix);
    k = apply_rope_split_half1(k, matrix);
    at::Tensor o = at::scaled_dot_product_attention(q, k, v, mask, 0.0, false, std::nullopt, true);
    o = o.transpose(1, 2).reshape({1, S, cfg_.heads * cfg_.head_dim});
    x = x + at::linear(o, layer_weight(p + "self_attn.o_proj"));

    h = rms(x, n.ln2, cfg_.norm_eps);
    at::Tensor gate = at::linear(h, layer_weight(p + "mlp.gate_proj"));
    at::Tensor up = at::linear(h, layer_weight(p + "mlp.up_proj"));
    x = x + at::linear(at::silu(gate) * up, layer_weight(p + "mlp.down_proj"));
  }

  out.hidden = x;
  if (!pres.empty()) out.prelayers = at::stack(pres, 1);  // (1, n, S, hidden)
  return out;
}

}  // namespace draw
