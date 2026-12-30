// Ported from ComfyUI comfy/text_encoders/llama.py (GPL-3.0). Line references in the
// body point at that file unless noted otherwise.
#include "te.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <array>
#include <string>
#include <utility>

#include "quant.h"
#include "sdpa_memeff.h"
#include "text_encode.h"
#include "vision.h"

namespace draw {
namespace {

// DRAW_TE_BISECT=<dir>: save the FIRST prompt's per-layer stage tensors next to the
// comfy-ref probe (DRAW_TE_DEBUG, comfy/text_encoders/llama.py, also first-forward
// only) so a divergence is located layer by layer, then op by op. Off in normal runs.
const char *te_bisect_dir() {
  static const char *d = std::getenv("DRAW_TE_BISECT");
  return d;
}
void te_dbg(const std::string &name, const Tensor &t) {
  if (te_bisect_dir() == nullptr) return;
  static const bool dir_ok = [] {
    std::filesystem::create_directories(te_bisect_dir());
    return true;
  }();
  (void)dir_ok;
  save_safetensors(std::string(te_bisect_dir()) + "/" + name + ".safetensors",
                   {{name, t.cpu().contiguous()}});
}

// comfy.ldm.common_dit.rms_norm: F.rms_norm over the last dim with the weight.
Tensor rms(const Tensor &x, const Tensor &w, double eps) {
  return rms_norm(x, IntArrayRef(std::vector<int64_t>{x.size(-1)}), w, eps);
}

}  // namespace

Tensor te_apply_rope_split_half1(const Tensor &x, const Tensor &m) {
  const int64_t half = x.size(-1) / 2;
  // ATen's C++ diagonal takes (offset, dim1, dim2) - offset first, unlike its name order.
  Tensor diagonal = m.diagonal(/*offset=*/0, /*dim1=*/-2, /*dim2=*/-1).movedim(-1, -2);  // (..., 2, half)
  Tensor out = x.unflatten(-1, {2, half}) * diagonal;
  // out[..., 0, :] += x[..., half:] * m[..., 0, 1];  out[..., 1, :] += x[..., :half] * m[..., 1, 0]
  if (const char *bd = std::getenv("DRAW_TE_BISECT")) {
    static int dumped = 0;
    if (dumped < 2) {
      const std::string dir = bd;
      draw::save_safetensors(dir + "/te_x.safetensors", {{"x", x.cpu().contiguous()}});
      draw::save_safetensors(dir + "/te_mul.safetensors", {{"mul", out.cpu().contiguous()}});
      draw::save_safetensors(dir + "/te_m.safetensors", {{"m", m.cpu().contiguous()}});
      dumped++;
    }
  }
  out.select(-2, 0).addcmul_(x.slice(-1, half, x.size(-1)), m.select(-2, 0).select(-1, 1));
  out.select(-2, 1).addcmul_(x.slice(-1, 0, half), m.select(-2, 1).select(-1, 0));
  return out.reshape(x.sizes());
}

std::tuple<Tensor, Tensor, Tensor> te_freqs_cis(int64_t seq_len, Device device,
                                                const TEConfig &cfg) {
  return te_freqs_cis(
      arange(seq_len, TensorOptions().device_(device)).to(DType::Float).unsqueeze(0), cfg);
}

std::tuple<Tensor, Tensor, Tensor> te_freqs_cis(const Tensor &position_ids, const TEConfig &cfg) {
  // llama.py:750-795, branching on the position axes the way precompute_freqs_cis does:
  // one row is the plain branch (the FLUX.3 padded prompts, cos/sin at (1, 1, S, 128)),
  // three rows with interleaved_mrope take the T/H/W interleave (llama.py:529-541,
  // rope_dims [24, 20, 20]: T fills all dims, H overwrites 1::3 of the first 60, W 2::3;
  // dims 60..63 keep T).
  const int64_t axes = position_ids.size(0);
  Tensor numerator =
      arange(0, cfg.head_dim, 2, TensorOptions().device_(position_ids.device())).to(DType::Float);
  Tensor inv_freq =
      1.0 / pow(scalar_tensor(cfg.rope_theta, TensorOptions().dtype_(kFloat)
                                                   .device_(position_ids.device())),
                numerator / cfg.head_dim);  // (head_dim/2,)
  Tensor freqs =
      matmul(inv_freq.expand({axes, -1}).unsqueeze(2), position_ids.unsqueeze(1))
          .transpose(1, 2);  // (axes, S, head_dim/2)
  Tensor emb, cos, sin;
  if (axes == 1) {
    emb = cat({freqs.select(0, 0), freqs.select(0, 0)}, -1);  // (S, head_dim)
    cos = emb.cos().unsqueeze(0).unsqueeze(1);                // (1, 1, S, head_dim)
    sin = emb.sin().unsqueeze(0).unsqueeze(1);
  } else {
    Tensor inter = freqs.select(0, 0).clone();
    for (const auto &[axis, offset] : {std::pair<int, int>{1, 1}, std::pair<int, int>{2, 2}}) {
      const int64_t length = cfg.rope_dims[static_cast<size_t>(axis)] * int64_t{3};
      inter.slice(-1, offset, length, /*step=*/3)
          .copy_(freqs.select(0, axis).slice(-1, offset, length, 3));
    }
    emb = cat({inter, inter}, -1);  // (S, head_dim)
    cos = emb.cos().unsqueeze(0);   // (1, S, head_dim)
    sin = emb.sin().unsqueeze(0);
  }
  const int64_t split = sin.size(-1) / 2;
  return {cos, sin.slice(-1, 0, split), -sin.slice(-1, split, sin.size(-1))};
}
/** qwen3vl.py:70-92 for one image: (position_ids (3, S) fp32, mask (S) bool over the
 *  merged span). S is the expanded prompt length; merged_tokens = (gh/m)*(gw/m). */
std::pair<Tensor, Tensor> te_image_inputs(int64_t seq, int64_t start, int64_t merged_tokens,
                                          const Tensor &grid, Device device) {
  // qwen_vl.py:91-114 via the shared mrope builder, plus the span mask of qwen3vl.py:81-86.
  Tensor position_ids = vision_mrope_position_ids(seq, start, merged_tokens, grid, device);
  Tensor mask = zeros({seq}, TensorOptions().dtype_(kBool).device_(device));
  mask.slice(0, start, start + merged_tokens).fill_(true);
  return {position_ids, mask};
}

Tensor te_rope_matrix(const Tensor &cos, const Tensor &sin, const Tensor &neg_sin) {
  const int64_t half = sin.size(-1);
  Tensor matrix =
      stack({cos.slice(-1, 0, half), neg_sin, sin, cos.slice(-1, half, cos.size(-1))}, -1);
  std::vector<int64_t> shape = cos.sizes().vec();
  shape.back() = half;
  shape.push_back(2);
  shape.push_back(2);
  return matrix.reshape(shape);  // (1, 1, S, 64, 2, 2)
}

Tensor te_slice_context(const Tensor &hidden, const std::vector<int32_t> &tokens) {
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

TEContext te_slice_context_with_images(const Tensor &hidden,
                                       const std::vector<int32_t> &tokens,
                                       const std::vector<std::pair<int64_t, int64_t>> &spans) {
  // qwen_image21.py:52-71: drop the system turn, then each vision span; every image's slot
  // is the number of kept tokens ahead of it.
  int seen = 0;
  int64_t keep_from = static_cast<int64_t>(tokens.size());
  for (size_t i = 0; i < tokens.size(); i++) {
    if (tokens[i] == kImStart && ++seen == 2) {
      keep_from = static_cast<int64_t>(i);
      break;
    }
  }
  const int64_t total = hidden.size(1);
  Tensor keep = ones({total}, TensorOptions().dtype_(kBool).device_(hidden.device()));
  if (keep_from < total) keep.slice(0, 0, keep_from).fill_(false);
  TEContext out;
  for (const auto &[start, size] : spans) {
    keep.slice(0, start, start + size).fill_(false);
    out.slots.push_back(static_cast<int>(keep.slice(0, 0, start).sum().item<int64_t>()));
  }
  out.context = index_select(hidden, 1, nonzero(keep).flatten());
  return out;
}

Qwen3VL8B::Qwen3VL8B(TEConfig cfg, Device device, SafeFile& weights)
    : cfg_(std::move(cfg)), device_(device), weights_(weights) {
  // resident: an int8 gather table keeps the embedding a cheap row gather instead
  // of a full-table upload per encode
  embed_q_ = weights_.load(prefix() + "embed_tokens.weight").to(device_);
  embed_scale_ = weights_.load(prefix() + "embed_tokens.weight_scale").to(device_);
  norms_.reserve(static_cast<size_t>(cfg_.layers));
  for (int i = 0; i < cfg_.layers; i++) {
    const std::string p = prefix() + "layers." + std::to_string(i) + ".";
    Norms n;
    // resident, tiny; the checkpoint bf16 values are exact in fp32
    n.ln1 = weights_.load(p + "input_layernorm.weight").to(device_).to(DType::Float);
    n.ln2 = weights_.load(p + "post_attention_layernorm.weight").to(device_).to(DType::Float);
    n.qn = weights_.load(p + "self_attn.q_norm.weight").to(device_).to(DType::Float);
    n.kn = weights_.load(p + "self_attn.k_norm.weight").to(device_).to(DType::Float);
    norms_.push_back(std::move(n));
  }
}

Tensor Qwen3VL8B::layer_weight(const std::string &name) const {
  Tensor w8 = weights_.load(name + ".weight").to(device_);
  Tensor s = weights_.load(name + ".weight_scale").to(DType::Float).to(device_);
  return dequant_convrot_weight(w8, s, cfg_.group, DType::Float);
}

namespace {

// llama.py's layer weight order: q, k, v, o, then the MLP trio.
constexpr const char *kLayerWeights[7] = {"self_attn.q_proj", "self_attn.k_proj",
                                          "self_attn.v_proj", "self_attn.o_proj",
                                          "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};

}  // namespace

TEOutput Qwen3VL8B::encode(const std::vector<int32_t> &tokens,
                           const std::vector<int> &prelayer_blocks,
                           const TEImageInput *image,
                           const std::vector<int8_t> *attention_mask) const {
  TEPromptRun run = prepare_prompt(tokens, prelayer_blocks, image, attention_mask);
  for (int i = 0; i < cfg_.layers; i++) {
    const std::string p = prefix() + "layers." + std::to_string(i) + ".";
    Tensor w[7];
    for (int j = 0; j < 7; j++) w[j] = layer_weight(p + kLayerWeights[j]);
    run_layer(run, w, i);
  }
  return finish_prompt(run);
}

std::pair<TEOutput, TEOutput> Qwen3VL8B::encode_pair(
    const std::vector<int32_t> &pos_tokens, const std::vector<int32_t> &neg_tokens,
    const std::vector<int> &pos_prelayers, const std::vector<int> &neg_prelayers,
    const TEImageInput *pos_image, const TEImageInput *neg_image,
    const std::vector<int8_t> *pos_mask, const std::vector<int8_t> *neg_mask) const {
  TEPromptRun pos = prepare_prompt(pos_tokens, pos_prelayers, pos_image, pos_mask);
  TEPromptRun neg = prepare_prompt(neg_tokens, neg_prelayers, neg_image, neg_mask);

  // Both prompts share every layer weight, so the int8 upload (PCIe, the long
  // pole: ~34 ms per layer at the ~5.7 GB/s this link sustains) happens once
  // per layer and rides a side stream one layer ahead: layer N's dequant and
  // GEMMs proceed while layer N+1's bytes are in flight. Two buffers rotate;
  // s2 never rewrites a buffer until s1's dequant of it has completed (the
  // consumed events), and s1 never reads one before its uploaded event fires.
  const cudaStream_t s1 = static_cast<cudaStream_t>(current_stream());
  static const cudaStream_t s2 = [] {
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
      throw std::runtime_error("cudaStreamCreate for the TE weight prefetch failed");
    }
    return s;
  }();
  cudaEvent_t uploaded[2], consumed[2];
  for (auto &ev : uploaded) cudaEventCreate(&ev);
  for (auto &ev : consumed) cudaEventCreate(&ev);

  // The buffer shapes follow the layer weight geometry (q = heads*head_dim wide,
  // kv = kv_heads*head_dim, o_proj maps heads*head_dim back to hidden). The 8B's
  // hidden happens to equal heads*head_dim, which hid a wrong o_proj shape here
  // until the 2560-wide 4B fell over on it.
  const std::array<std::pair<int64_t, int64_t>, 7> kWeightShapes = {
      std::make_pair(static_cast<int64_t>(cfg_.heads * cfg_.head_dim), cfg_.hidden),
      std::make_pair(static_cast<int64_t>(cfg_.kv_heads * cfg_.head_dim), cfg_.hidden),
      std::make_pair(static_cast<int64_t>(cfg_.kv_heads * cfg_.head_dim), cfg_.hidden),
      std::make_pair(cfg_.hidden, static_cast<int64_t>(cfg_.heads * cfg_.head_dim)),
      std::make_pair(cfg_.intermediate, cfg_.hidden),
      std::make_pair(cfg_.intermediate, cfg_.hidden),
      std::make_pair(cfg_.hidden, cfg_.intermediate)};
  // Allocated once, outside the layer loop: a per-layer at::empty would free
  // and immediately re-serve the same blocks through the caching allocator,
  // and the interleaving with the side stream's raw memcpy writes - which the
  // allocator knows nothing about - is exactly the kind of aliasing that
  // corrupts in-flight bytes (observed as NaN rows two prompts wide).
  Tensor w8[2][7], scale[2][7];
  for (int b = 0; b < 2; b++) {
    for (int j = 0; j < 7; j++) {
      w8[b][j] = empty({kWeightShapes[static_cast<size_t>(j)].first,
                        kWeightShapes[static_cast<size_t>(j)].second},
                       TensorOptions().dtype_(kChar).device_(device_));
      scale[b][j] = empty({kWeightShapes[static_cast<size_t>(j)].first, 1},
                          TensorOptions().dtype_(kFloat).device_(device_));
    }
  }
  const auto start_upload = [&](int layer, int buf) {
    cudaStreamWaitEvent(s2, consumed[buf]);
    const std::string p = prefix() + "layers." + std::to_string(layer) + ".";
    for (int j = 0; j < 7; j++) {
      Tensor w_cpu = weights_.load(p + kLayerWeights[j] + ".weight");
      Tensor s_cpu = weights_.load(p + kLayerWeights[j] + ".weight_scale");
      if (cudaMemcpyAsync(w8[buf][j].data_ptr(), w_cpu.const_data_ptr(),
                          w_cpu.numel() * w_cpu.element_size(), cudaMemcpyHostToDevice,
                          s2) != cudaSuccess ||
          cudaMemcpyAsync(scale[buf][j].data_ptr(), s_cpu.const_data_ptr(),
                          s_cpu.numel() * s_cpu.element_size(), cudaMemcpyHostToDevice,
                          s2) != cudaSuccess) {
        throw std::runtime_error("TE weight prefetch memcpy failed");
      }
    }
    cudaEventRecord(uploaded[buf], s2);
  };
  // The buffers start fresh; recording the consumed events on s1 now lets the
  // first two uploads pass their wait without special cases.
  cudaEventRecord(consumed[0], s1);
  cudaEventRecord(consumed[1], s1);
  start_upload(0, 0);

  for (int i = 0; i < cfg_.layers; i++) {
    cudaStreamWaitEvent(s1, uploaded[i & 1]);
    Tensor w[7];
    for (int j = 0; j < 7; j++) {
      w[j] = dequant_convrot_weight(w8[static_cast<size_t>(i & 1)][static_cast<size_t>(j)],
                                    scale[static_cast<size_t>(i & 1)][static_cast<size_t>(j)],
                                    cfg_.group, DType::Float);
    }
    // The event covers the dequant kernels above (s1 records before the
    // layer's GEMMs), which is what gates s2's rewrite of this buffer.
    cudaEventRecord(consumed[i & 1], s1);
    if (i + 1 < cfg_.layers) start_upload(i + 1, (i + 1) & 1);

    run_layer(pos, w, i);
    run_layer(neg, w, i);
  }
  // Join the side stream before the buffers go out of scope.
  cudaStreamWaitEvent(s1, uploaded[(cfg_.layers - 1) & 1]);
  for (auto ev : uploaded) cudaEventDestroy(ev);
  for (auto ev : consumed) cudaEventDestroy(ev);
  return {finish_prompt(pos), finish_prompt(neg)};
}

TEPromptRun Qwen3VL8B::prepare_prompt(const std::vector<int32_t> &tokens,
                                      const std::vector<int> &prelayer_blocks,
                                      const TEImageInput *image,
                                      const std::vector<int8_t> *attention_mask) const {
  const int64_t S = static_cast<int64_t>(tokens.size());
  if (S == 0) throw std::runtime_error("TE encode: empty token sequence");
  if (attention_mask != nullptr && std::cmp_not_equal(attention_mask->size(), S)) {
    throw std::runtime_error("TE encode: attention mask size != token count");
  }
  if (attention_mask != nullptr && image != nullptr) {
    throw std::runtime_error("TE encode: padded prompts and image spans are not combined");
  }
  Tensor ids = tensor(tokens, TensorOptions().dtype_(kLong)).to(device_);  // (S,)
  // The embedding module keeps the checkpoint's bf16 dtype (ops.py:903-908: a bf16 weight
  // disables the fp32 out_dtype), so the reference's text rows are bf16-grained and only
  // the spliced fp32 vision rows promote the stream to fp32.
  Tensor x = dequant_embedding(embed_q_, embed_scale_, ids, cfg_.group)
                 .to(DType::BFloat16)
                 .to(DType::Float);  // (S, hidden)

  Tensor mask;
  if (image) {
    // sd1_clip.py:216-219: the merged vision rows REPLACE the <|image_pad|> token - the
    // dict entry never reaches tokens_temp, so the pad's own embedding row is skipped.
    const int64_t n = image->merged.size(0);
    x = cat({x.slice(0, 0, image->start), image->merged.to(device_),
             x.slice(0, image->start + 1, S)},
            0);
    mask = zeros({S - 1 + n}, TensorOptions().dtype_(kBool).device_(device_));
    mask.slice(0, image->start, image->start + n).fill_(true);
    x = x.unsqueeze(0);
  } else {
    x = x.unsqueeze(0);
  }
  const int64_t total = x.size(1);

  std::tuple<Tensor, Tensor, Tensor> freqs =
      image ? te_freqs_cis(te_image_inputs(total, image->start, image->merged.size(0), image->grid,
                                         device_)
                             .first,
                         cfg_)
            : [&] {
                if (attention_mask == nullptr) return te_freqs_cis(total, device_, cfg_);
                // transformers 4.57 padding (flux.py:223): rope positions compact over the
                // attended tokens; every pad row sits at 1. The mask itself is the causal
                // bias plus the pad columns of llama.py:1206-1217.
                std::vector<float> posv(static_cast<size_t>(total));
                int64_t run = 0;
                for (int64_t i = 0; i < total; i++) {
                  if ((*attention_mask)[static_cast<size_t>(i)]) {
                    posv[static_cast<size_t>(i)] = static_cast<float>(run++);
                  } else {
                    posv[static_cast<size_t>(i)] = 1.0f;
                  }
                }
                return te_freqs_cis(
                    tensor(posv, TensorOptions().device_(device_)).unsqueeze(0), cfg_);
              }();
  auto [cos, sin, neg_sin] = freqs;
  TEPromptRun run;
  run.x = x;
  run.matrix = te_rope_matrix(cos, sin, neg_sin);
  // encode_pair interleaves pos/neg run_layer calls per layer, so the DRAW_TE_BISECT
  // probe stream is a property of the run: the first prepare_prompt of the process wins.
  static bool probe_claimed = false;
  run.probe = !probe_claimed;
  probe_claimed = true;
  // llama.py:937: the causal mask is a float bias at finfo.min / 4 above the diagonal.
  const float bias = std::numeric_limits<float>::lowest() / 4.0f;
  run.attn_mask =
      triu(full({total, total}, bias, TensorOptions().dtype_(kFloat).device_(device_)), 1);
  if (attention_mask != nullptr) {
    // Pad keys are biased for every query (llama.py:1206-1209), then the causal triu
    // adds on top - the reference builds (1 - mask) first and adds the causal term.
    std::vector<float> padv(static_cast<size_t>(total), 0.0f);
    for (int64_t i = 0; i < total; i++) {
      if (!(*attention_mask)[static_cast<size_t>(i)]) padv[static_cast<size_t>(i)] = bias;
    }
    run.attn_mask.add_(tensor(padv, TensorOptions().device_(device_)).unsqueeze(0));
  }
  run.total = total;
  run.prelayer_blocks = &prelayer_blocks;
  run.image = image;
  // The deepstack features land on the vision rows after the first decoder layers
  // (llama.py:1006-1008); index_add_ is the masked add x[visual_pos_masks] += d.
  if (image && !image->deepstack.empty()) {
    run.vision_rows = nonzero(mask).flatten();
  }
  return run;
}

void Qwen3VL8B::run_layer(TEPromptRun &run, const Tensor (&w)[7], int i) const {
  const auto want = [blocks = run.prelayer_blocks](int i) {
    return std::ranges::find(*blocks, i) != blocks->end();
  };
  if (want(i)) run.pres.push_back(run.x.clone());  // llama.py:972-974: the layer's INPUT
  const Norms &n = norms_[static_cast<size_t>(i)];
  const std::string tag = "te_L" + (i < 10 ? std::string("0") : std::string()) + std::to_string(i);
  const auto dbg = [probe = run.probe, &tag](const std::string &stage, const Tensor &t) {
    if (probe) te_dbg(tag + stage, t);
  };
  dbg(".input", run.x);

  Tensor h = rms(run.x, n.ln1, cfg_.norm_eps);
  dbg(".ln1", h);
  Tensor q = linear(h, w[0]).view({1, run.total, cfg_.heads, cfg_.head_dim}).transpose(1, 2);
  Tensor k =
      linear(h, w[1]).view({1, run.total, cfg_.kv_heads, cfg_.head_dim}).transpose(1, 2);
  Tensor v =
      linear(h, w[2]).view({1, run.total, cfg_.kv_heads, cfg_.head_dim}).transpose(1, 2);
  dbg(".v", v);
  q = rms(q, n.qn, cfg_.norm_eps);
  k = rms(k, n.kn, cfg_.norm_eps);
  q = te_apply_rope_split_half1(q, run.matrix);
  k = te_apply_rope_split_half1(k, run.matrix);
  dbg(".q_rope", q);
  dbg(".k_rope", k);
  // The census's mem_efficient family: fp32 GQA + the float bias mask is the
  // f32 rf kernel's regime (the wrapper owns the comfy.ops branch and the
  // ATen fallback for shapes outside the vendored set).
  Tensor o = sdpa_memeff(q, k, v, std::optional<Tensor>(run.attn_mask), 0.0, false, std::nullopt,
                         true);
  dbg(".attn_raw", o);
  o = o.transpose(1, 2).reshape({1, run.total, int64_t{cfg_.heads} * cfg_.head_dim});
  Tensor attn_proj = linear(o, w[3]);
  dbg(".attn_proj", attn_proj);
  run.x = add(run.x, attn_proj);
  dbg(".attn_residual", run.x);

  h = rms(run.x, n.ln2, cfg_.norm_eps);
  dbg(".ln2", h);
  Tensor gate = linear(h, w[4]);
  Tensor up = linear(h, w[5]);
  dbg(".gate", gate);
  dbg(".up", up);
  Tensor act = silu_mul(gate, up);
  dbg(".act", act);
  run.x = add(run.x, linear(act, w[6]));
  dbg(".out", run.x);

  if (run.image && std::cmp_less(i, run.image->deepstack.size())) {
    run.x.index_add_(1, run.vision_rows,
                     run.image->deepstack[static_cast<size_t>(i)].to(device_).unsqueeze(0));
  }
}

TEOutput Qwen3VL8B::finish_prompt(TEPromptRun &run) const {
  TEOutput out;
  out.hidden = run.x;
  if (!run.pres.empty()) out.prelayers = stack(run.pres, 1);  // (1, n, S, hidden)
  return out;
}

}  // namespace draw
