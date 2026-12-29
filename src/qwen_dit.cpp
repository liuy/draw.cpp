// Ported from ComfyUI comfy/ldm/qwen_image21/model.py (GPL-3.0). Line references in the
// body point at that file.
#include "qwen_dit.h"

#include "compat.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>

#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAContext.h>

#include <nlohmann/json.hpp>

#include "cudnn_sdpa.h"
#include "elt.h"
#include "create.h"
#include "lt.h"
#include "ops.h"
#include "sdpa_flash.h"
#include "sdpa_memeff.h"


namespace draw {
namespace {

// The captured target forward lives in DiTGraph (draw-scope, defined below this block so
// the name matches dit.h's forward declaration). Its static I/O buffers stay in the
// regular allocator - replay overwrites them every step, and the CFG combine needs both
// branches' outputs alive while the other branch replays, so the output must not sit in a
// pool the other graph recycles. Every intermediate the capture allocates comes from one
// shared private pool (capture order cond -> uncond equals the replay order, the
// allocator's cross-graph reuse condition), which keeps the pool at one forward's
// high-water mark instead of two.
// CUDA graphs trade 1.2-1.4 GB of pool memory for a measured-zero speedup (round 28
// nsys: our launch queue is already tighter than comfy's), so the default is off and
// `--cuda-graph` (gen/serve) or the env legacy knob opts in.
std::atomic<bool> &cli_graph_enabled() {
  static std::atomic<bool> on{false};
  return on;
}

bool graph_wanted() {
  static const bool wanted = [] {
    const char *e = std::getenv("DRAW_CUDA_GRAPH");
    return (e != nullptr && e[0] != '0') || cli_graph_enabled().load();
  }();
  return wanted;
}

// A capture failure latches the mechanism off for the rest of the process: every call
// after the first carries identical shapes, so a retry would only repeat the failure.
std::atomic<bool> &graph_dead() {
  static std::atomic<bool> dead{false};
  return dead;
}

// ATen/SDPBackend.h values, in comfy.ops's SDPA_BACKEND_PRIORITY order (ops.py:70):
// flash first, cudnn second. ATen's built-in default puts cudnn fourth, so for any call
// that flash refuses the reference lands on cudnn attention while a default-order
// dispatch picks mem-efficient - different kernels, different bits. comfy.ops also
// bypasses the priority wrapper entirely for small inputs (ops.py:74: < 128K elements
// runs on the plain global order), which matters for the short text segments of the
// reference-image path - mirror both branches. The guard restores the library default.
// (The class itself lives in ops.h since the flux3 DiT shares it.)

double ms_since_(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}


// The checkpoint's comfy_quant blob is JSON; only int8_tensorwise + convrot is implemented,
// which is what every layer of this model uses.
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

at::Tensor load_bf16(const SafeFile &file, const std::string &key) {
  if (!file.has(key)) throw std::runtime_error(file.path() + ": missing weight " + key);
  return compat::to_aten(file.load(key)).to(at::kBFloat16).contiguous();
}

QuantLinear load_quant(const SafeFile &file, const std::string &layer, at::Device device,
                       QuantMode mode) {
  const int group = convrot_group(file, layer);
  at::Tensor w = compat::to_aten(file.load(layer + ".weight"));  // [N, K] int8, the mmap view
  at::Tensor s = compat::to_aten(file.load(layer + ".weight_scale")).to(at::kFloat);
  QuantLinear out;
  out.group = group;
  out.mode = mode;
  if (mode == QuantMode::INT8_MM) {
    // int8_gemm_lt consumes the stored [N, K] layout directly, so no transposed copy is
    // ever built - unlike the Python reference, which transposes inside every forward.
    out.w = compat::from_aten(w.contiguous().to(device));
    out.w_scale = compat::from_aten(s.to(device));
  } else {
    out.w_deq = compat::from_aten(
        compat::to_aten(dequant_convrot_weight(compat::from_aten(w), compat::from_aten(s),
                                               group, DType::BFloat16))
            .to(device));
  }
  return out;
}

}  // namespace

void set_cuda_graph_enabled(bool on) { cli_graph_enabled().store(on); }

// One conditioning branch's captured target forward (PrefixKV::graph).
struct DiTGraph {
  enum Phase { Warm, Live };
  Phase phase = Warm;
  at::cuda::CUDAGraph cuda_graph;
  at::Tensor x, t, ctx, out;
  std::vector<at::Tensor> refs;
  int replays = 0;

  bool matches(const at::Tensor &x_, const at::Tensor &t_, const at::Tensor &ctx_,
               const std::vector<at::Tensor> &refs_) const {
    const auto same = [](const at::Tensor &a, const at::Tensor &b) {
      return a.sizes().equals(b.sizes());
    };
    if (!same(x, x_) || !same(t, t_) || !same(ctx, ctx_) || refs.size() != refs_.size()) {
      return false;
    }
    for (size_t i = 0; i < refs.size(); i++) {
      if (!same(refs[i], refs_[i])) return false;
    }
    return true;
  }
};

at::Tensor text_ids(int64_t pos, int64_t n, at::Device device) {
  return draw::create_arange(pos, pos + n, at::TensorOptions().dtype(at::kFloat).device(device))
      .unsqueeze(1)
      .expand({n, 3});
}

at::Tensor image_ids(int64_t pos, int64_t h, int64_t w, int64_t target_h, int64_t target_w,
                     at::Device device) {
  const at::TensorOptions f32 = at::TensorOptions().dtype(at::kFloat).device(device);
  // model.py:284-285, copied verbatim. The parity term centres a reference grid whose side
  // has the other parity on the target, at half a token.
  // h - h/2 is python's h - h//2: integer division is the upstream semantic.
  at::Tensor hh = draw::create_arange(h, f32) - static_cast<double>(h - h / 2) +  // NOLINT(bugprone-integer-division)
                  0.5 * static_cast<double>((h % 2) - (target_h % 2));
  at::Tensor ww = draw::create_arange(w, f32) - static_cast<double>(w - w / 2) +  // NOLINT(bugprone-integer-division)
                  0.5 * static_cast<double>((w % 2) - (target_w % 2));
  return draw::create_stack({draw::create_full({h, w}, static_cast<double>(pos), f32), hh.unsqueeze(1).expand({h, w}),
                    ww.unsqueeze(0).expand({h, w})},
                   -1)
      .flatten(0, 1);
}


DiT::DiT(const DiTConfig &config, at::Device device, const SafeFile &weights)
    : config_(config), device_(device) {
  img_in_w_ = load_bf16(weights, "img_in.weight").to(device);
  txt_norm_w_ = load_bf16(weights, "txt_in.text_norm.weight").to(device);
  txt_in_w_ = load_bf16(weights, "txt_in.in_layer.weight").to(device);
  txt_out_w_ = load_bf16(weights, "txt_in.out_layer.weight").to(device);
  time_lin1_w_ = load_bf16(weights, "time_text_embed.timestep_embedder.linear_1.weight").to(device);
  time_lin2_w_ = load_bf16(weights, "time_text_embed.timestep_embedder.linear_2.weight").to(device);
  modulation_w_ = load_bf16(weights, "modulation.1.weight").to(device);
  norm_out_w_ = load_bf16(weights, "norm_out.linear.weight").to(device);
  proj_out_w_ = load_bf16(weights, "proj_out.weight").to(device);

  blocks_.reserve(config.layers);
  for (int i = 0; i < config.layers; i++) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    Block b;
    b.to_q = load_quant(weights, p + "attn.to_q", device, config.mode);
    b.to_k = load_quant(weights, p + "attn.to_k", device, config.mode);
    b.to_v = load_quant(weights, p + "attn.to_v", device, config.mode);
    // The packed projection spends one rotation/quantization on the shared attention
    // input where three separate linears would repeat it, bitwise-identically.
    if (config.mode == QuantMode::INT8_MM) {
      b.to_qkv = pack_qkv(b.to_q, b.to_k, b.to_v);
      b.to_q = QuantLinear{};
      b.to_k = QuantLinear{};
      b.to_v = QuantLinear{};
    }
    b.to_out = load_quant(weights, p + "attn.to_out.0", device, config.mode);
    b.gate_up = load_quant(weights, p + "img_mlp.gate_up", device, config.mode);
    b.out = load_quant(weights, p + "img_mlp.out", device, config.mode);
    b.norm_q = load_bf16(weights, p + "attn.norm_q.weight").to(device);
    b.norm_k = load_bf16(weights, p + "attn.norm_k.weight").to(device);
    blocks_.push_back(std::move(b));
  }
}

at::Tensor segment_mask(int64_t start, int64_t end, at::Device device) {
  return draw::create_tril(draw::create_ones({end - start, end},
                                           at::TensorOptions().dtype(at::kBool).device(device)),
                           start);
}

DiT::Sequence DiT::build_sequence(const at::Tensor &x, const at::Tensor &context,
                                  const std::vector<at::Tensor> &ref_latents,
                                  const std::vector<int> &image_slots) const {
  const at::Tensor txt = [&] {
    // TextProjection.forward (model.py:37-38).
    at::Tensor c = context.to(x.options());
    at::Tensor normed = zero_centered_rms(c, txt_norm_w_, config_.eps);
    return lt_linear(draw::elt_gelu_tanh(lt_linear(normed, txt_in_w_)), txt_out_w_);
  }();

  // model.py:268-269: slots past the end of the text fall off the end of the sequence.
  std::vector<int64_t> slots;
  slots.reserve(ref_latents.size());
  for (size_t i = 0; i < ref_latents.size(); i++) {
    slots.push_back(i < image_slots.size() ? image_slots[i] : static_cast<int64_t>(txt.size(1)));
  }
  std::vector<int64_t> bounds;
  bounds.push_back(0);
  for (int64_t s : slots) bounds.push_back(s);
  bounds.push_back(txt.size(1));

  std::vector<at::Tensor> parts, ids;
  std::vector<Segment> segments;
  int64_t pos = 0, length = 0;

  for (size_t i = 0; i < ref_latents.size() + 1; i++) {
    const at::Tensor &img = i < ref_latents.size() ? ref_latents[i] : x;
    const int64_t start = bounds[i], end = bounds[i + 1];
    const int64_t n = end - start;
    if (n > 0) {
      parts.push_back(txt.slice(1, start, end));
      // model.py:277: every axis carries the same running position for text rows.
      ids.push_back(text_ids(pos, n, x.device()));
      // model.py:278: causal within the segment, full over everything already in the sequence.
      segments.push_back({length, length + n, segment_mask(length, length + n, x.device())});
      pos += n;
      length += n;
    }
    const int64_t h = img.size(-2), w = img.size(-1);
    parts.push_back(lt_linear(img.flatten(2).transpose(1, 2), img_in_w_));
    ids.push_back(image_ids(pos, h, w, x.size(-2), x.size(-1), x.device()));
    segments.push_back({length, length + h * w, at::Tensor()});
    // model.py:288-289: the position advances by the longer side, the length by the area.
    // Mixing the two shifts every later segment's rope ids.
    pos += std::max(h, w);
    length += h * w;
  }

  Sequence seq;
  seq.hidden = draw::create_cat(parts, 1);
  seq.pe = embed_nd(draw::create_cat(ids, 0).unsqueeze(0), {config_.axes_dim[0], config_.axes_dim[1],
                                                  config_.axes_dim[2]},
                    config_.rope_theta)
               .transpose(1, 2)
               .contiguous();
  seq.segments = std::move(segments);
  seq.prefix_len = seq.hidden.size(1) - x.size(-2) * x.size(-1);
  return seq;
}

at::Tensor DiT::attention(const Block &block, const at::Tensor &x, const at::Tensor &pe,
                          const std::vector<Segment> &segments, at::Tensor *kv_out) const {
  const int64_t B = x.size(0), N = x.size(1);
  const int heads = config_.heads, hd = config_.head_dim;

  at::Tensor qkv = block.qkv(x);
  auto parts = draw::create_chunk(qkv, 3, -1);
  at::Tensor q = parts[0].reshape({B, N, heads, hd});
  at::Tensor k = parts[1].reshape({B, N, heads, hd});
  at::Tensor v = parts[2].reshape({B, N, heads, hd});

  std::tie(q, k) = rms_rope(q, k, pe, block.norm_q, block.norm_k, config_.eps);

  if (kv_out != nullptr) {
    // model.py:226: the cache payload is stack([k, v], 1) - batch first, so the unbound
    // views keep per-(token, head) rows.
    *kv_out = draw::create_stack({k, v}, 1);
  }

  // block_causal_attention (model.py:170-172): one SDPA per segment, K/V cut at the
  // segment's own end so no segment can see a later token. The backend order follows
  // comfy.ops per call, and the small-input branch is per segment too.
  std::vector<at::Tensor> outs;
  outs.reserve(segments.size());
  for (const Segment &seg : segments) {
    at::Tensor qs = q.slice(1, seg.start, seg.end).permute({0, 2, 1, 3});
    at::Tensor ks = k.slice(1, 0, seg.end).permute({0, 2, 1, 3});
    at::Tensor vs = v.slice(1, 0, seg.end).permute({0, 2, 1, 3});
    std::optional<at::Tensor> mask;
    if (seg.mask.defined()) {
      mask = seg.mask.reshape({1, 1, seg.mask.size(0), seg.mask.size(1)});
    }
    // The census's one cudnn-backend family: the masked (txt) segments at >=128K
    // elements ride the direct cudnn-frontend call; the short masked segments
    // (<128K, the global-order branch) ride the vendored mem-efficient
    // kernels; the img segments (no mask) ride the vendored flash kernels.
    // Each wrapper owns its comfy.ops branch (SdpPriority) internally.
    at::Tensor o = mask.has_value()
                       ? (qs.numel() < int64_t{1024} * 128
                              ? draw::sdpa_memeff(qs, ks, vs, mask, 0.0, false, std::nullopt,
                                                  false)
                              : draw::sdpa_cudnn(qs, ks, vs, mask, 0.0, false, std::nullopt,
                                                 false))
                       : draw::sdpa_flash(qs, ks, vs, 0.0, false, std::nullopt, false);
    outs.push_back(o.permute({0, 2, 1, 3}).reshape({B, seg.end - seg.start, int64_t{heads} * hd}));
  }
  at::Tensor merged = outs.size() == 1 ? outs[0] : draw::create_cat(outs, 1);
  return compat::to_aten(block.to_out.forward(compat::from_aten(merged)));
}

at::Tensor DiT::attention_cached(const Block &block, const at::Tensor &x, const at::Tensor &pe,
                                 const at::Tensor &prefix_kv) const {
  const int64_t B = x.size(0), N = x.size(1);
  const int heads = config_.heads, hd = config_.head_dim;

  at::Tensor qkv = block.qkv(x);
  auto parts = draw::create_chunk(qkv, 3, -1);
  at::Tensor q = parts[0].reshape({B, N, heads, hd});
  at::Tensor k = parts[1].reshape({B, N, heads, hd});
  at::Tensor v = parts[2].reshape({B, N, heads, hd});

  std::tie(q, k) = rms_rope(q, k, pe, block.norm_q, block.norm_k, config_.eps);

  // prefix_cached_attention (model.py:239-246): target-only queries, so block-causal
  // collapses to one full SDPA over [cached prefix K/V, target K/V]. cat materialises
  // the (B, N, H, D) rows so the transposed SDPA view has the reference's strides.
  // The census's flash family: the vendored kernels claim it (the wrapper owns the
  // comfy.ops branch, i.e. the SdpPriority the call site used to hold).
  at::Tensor ks = draw::create_cat({prefix_kv.select(1, 0), k}, 1).permute({0, 2, 1, 3});
  at::Tensor vs = draw::create_cat({prefix_kv.select(1, 1), v}, 1).permute({0, 2, 1, 3});
  at::Tensor qs = q.permute({0, 2, 1, 3});
  at::Tensor o = draw::sdpa_flash(qs, ks, vs, 0.0, false, std::nullopt, false);
  at::Tensor merged = o.permute({0, 2, 1, 3}).reshape({B, N, int64_t{heads} * hd});
  return compat::to_aten(block.to_out.forward(compat::from_aten(merged)));
}

at::Tensor DiT::modulated_norm(const at::Tensor &x, const std::pair<at::Tensor, at::Tensor> &scale,
                               int64_t prefix_len, const at::Tensor &zero) const {
  // _modulated_norm (model.py:113-122): one adaln over every row with the sampled-t scale,
  // then the prefix rows redone with the t = 0 scale.
  at::Tensor out = adaln(x, scale.second, zero, config_.eps);
  if (prefix_len > 0) {
    out.slice(1, 0, prefix_len) = adaln(x.slice(1, 0, prefix_len), scale.first, zero, config_.eps);
  }
  return out;
}

at::Tensor DiT::gated_residual(const at::Tensor &x, const at::Tensor &y,
                               const std::pair<at::Tensor, at::Tensor> &gate, int64_t prefix_len) {
  // _gated_residual (model.py:125-130). The elementwise kernel replaces ATen's
  // addcmul (bitwise, the explicit-FMA branch).
  at::Tensor out = draw::elt_addcmul(x, y, gate.second);
  if (prefix_len > 0) {
    out.slice(1, 0, prefix_len) =
        draw::elt_addcmul(x.slice(1, 0, prefix_len), y.slice(1, 0, prefix_len), gate.first);
  }
  return out;
}

at::Tensor DiT::forward(const at::Tensor &x, const at::Tensor &t, const at::Tensor &context,
                        const std::vector<at::Tensor> &ref_latents,
                        const std::vector<int> &image_slots, PrefixKV *cache) const {
  static const bool prof = std::getenv("DRAW_PROFILE") != nullptr;

  // Steady state: stage the step's inputs into the captured buffers and replay. The
  // output buffer is pool-resident and consumed by the caller before this branch's next
  // replay (the denoise callback folds it into a fresh eager tensor), so reuse across
  // replays is invisible.
  const bool graph_live =
      cache != nullptr && cache->graph != nullptr && cache->graph->phase == DiTGraph::Live &&
      x.is_cuda() && graph_wanted() && !graph_dead().load(std::memory_order_relaxed);
  if (graph_live) {
    DiTGraph &g = *cache->graph;
    if (!g.matches(x, t, context, ref_latents)) {
      // Shapes moved under this slot: drop the capture and fall through, the re-arm
      // below rebuilds it from the new shapes.
      cache->graph.reset();
    } else {
      g.x.copy_(x);
      g.t.copy_(t);
      g.ctx.copy_(context);
      for (size_t i = 0; i < g.refs.size(); i++) g.refs[i].copy_(ref_latents[i]);
      g.cuda_graph.replay();
      if (prof) std::fprintf(stderr, "[dit] graph replay #%d\n", ++g.replays);
      return g.out;
    }
  }

  at::Tensor out = forward_impl(x, t, context, ref_latents, image_slots, cache, prof);

  // Arm AND capture on the first cached forward: its eager run (prefix fill + one target
  // pass) doubles as the capture warmup - cuBLASLt heuristics, the CUTLASS autotune and
  // cudnn plans all materialize outside capture. The capture records without executing,
  // so the eager `out` above is still this step's result.
  if (cache != nullptr && cache->valid && x.is_cuda() && graph_wanted() &&
      !graph_dead().load(std::memory_order_relaxed)) {
    if (cache->graph == nullptr) {
      cache->graph = std::make_shared<DiTGraph>();
      DiTGraph &g = *cache->graph;
      g.x = draw::create_empty_like(x);
      g.t = draw::create_empty_like(t);
      g.ctx = draw::create_empty_like(context);
      g.refs.reserve(ref_latents.size());
      for (const at::Tensor &r : ref_latents) g.refs.push_back(draw::create_empty_like(r));
    }
    if (cache->graph->phase == DiTGraph::Warm) {
      DiTGraph &g = *cache->graph;
      g.x.copy_(x);
      g.t.copy_(t);
      g.ctx.copy_(context);
      for (size_t i = 0; i < g.refs.size(); i++) g.refs[i].copy_(ref_latents[i]);
      bool began = false;
      try {
        // Capture mode makes any later device_synchronize fatal, so impl runs with
        // prof=false; drain the eager work before opening the capture. ATen refuses to
        // capture the default stream, and a capture's kernels must launch on the stream
        // capture was opened with - hence the pooled side stream; replaying on the
        // default stream afterwards is explicitly supported.
        at::cuda::device_synchronize();
        size_t free_before = 0, total = 0;
        if (prof) cudaMemGetInfo(&free_before, &total);
        // Fresh pool per DiT generation (both branches share it): a released pool id
        // must never be captured into again - the allocator asserts on the zero
        // reference count, and generations are sequential so sharing beyond one DiT
        // buys nothing.
        if (graph_pool_.first == 0 && graph_pool_.second == 0) {
          graph_pool_ = at::cuda::graph_pool_handle();
        }
        const at::cuda::CUDAStreamGuard side(at::cuda::getStreamFromPool(false, x.device().index()));
        g.cuda_graph.capture_begin(graph_pool_);
        began = true;
        g.out = forward_impl(g.x, g.t, g.ctx, g.refs, image_slots, cache, false);
        g.cuda_graph.capture_end();
        g.phase = DiTGraph::Live;
        if (prof) {
          size_t free_after = 0;
          cudaMemGetInfo(&free_after, &total);
          std::fprintf(stderr, "[dit] graph captured: pool +%.0f MiB, free now %.0f MiB\n",
                       static_cast<double>(free_before - free_after) / 1048576.0,
                       static_cast<double>(free_after) / 1048576.0);
        }
      } catch (const std::exception &e) {
        // Unwind the half-open capture first - cudaStreamEndCapture is the only way to
        // release the stream, and calling it on a stream that never began capturing is
        // what poisons it - then latch the mechanism off and keep the eager result.
        if (began) {
          try {
            g.cuda_graph.capture_end();
          } catch (const std::exception &) {  // NOLINT(bugprone-empty-catch): the eager
            // result is already computed; a failed unwind only confirms the latch-off.
          }
        }
        cache->graph.reset();
        graph_dead().store(true);
        std::fprintf(stderr, "[dit] cuda graph capture failed (%s); staying eager\n", e.what());
      }
    }
  }
  return out;
}

at::Tensor DiT::forward_impl(const at::Tensor &x, const at::Tensor &t, const at::Tensor &context,
                             const std::vector<at::Tensor> &ref_latents,
                             const std::vector<int> &image_slots, PrefixKV *cache,
                             bool prof) const {
  const int64_t B = x.size(0), H = x.size(-2), W = x.size(-1);
  const at::ScalarType dtype = x.scalar_type();
  Sequence seq = build_sequence(x, context, ref_latents, image_slots);
  const int64_t prefix_len = seq.prefix_len;

  // model.py:316: the pipeline rounds t*1000 into the compute dtype before dividing back.
  at::Tensor tt = ((t.to(at::kFloat) * 1000.0).to(dtype) / 1000.0).to(dtype);
  // model.py:317: a second row at t = 0 carries the modulation for the text and reference rows.
  at::Tensor temb_in = timestep_embedding(draw::create_cat({tt, draw::create_zeros({1}, tt.options())}).to(at::kFloat),
                                          256)
                           .to(dtype);
  at::Tensor temb = lt_linear(draw::elt_silu(lt_linear(temb_in, time_lin1_w_)), time_lin2_w_);

  const auto mods = lt_linear(draw::elt_silu(temb), modulation_w_).chunk(4, -1);
  const auto split_rows = [](const at::Tensor &p) {
    // model.py:108-110: the last row is the t = 0 modulation, the rest the sampled t.
    return std::make_pair(p.slice(0, p.size(0) - 1, p.size(0)).unsqueeze(1),
                          p.slice(0, 0, p.size(0) - 1).unsqueeze(1));
  };
  const std::pair<at::Tensor, at::Tensor> scale1 = split_rows(mods[0]);
  const std::pair<at::Tensor, at::Tensor> gate1 = split_rows(draw::elt_tanh(mods[1]));
  const std::pair<at::Tensor, at::Tensor> scale2 = split_rows(mods[2]);
  const std::pair<at::Tensor, at::Tensor> gate2 = split_rows(draw::elt_tanh(mods[3]));
  const at::Tensor zero = draw::create_zeros_like(mods[0].slice(0, 0, 1).unsqueeze(1));

  const auto sync = [prof] { if (prof) at::cuda::device_synchronize(); };
  const auto tick = [] { return std::chrono::steady_clock::now(); };
  auto t0 = tick();
  sync();
  const double bs_ms = ms_since_(t0);
  double attn_ms = 0, mlp_ms = 0;

  // The MLP half of one block, shared by all three forward modes.
  const auto mlp_residual = [&](const Block &block, const at::Tensor &h, int64_t plen) {
    // SwiGLUFeedForward.forward (model.py:62-64): the SiLU gate is folded into the down
    // projection's input quantizer.
    return gated_residual(h, compat::to_aten(block.out.forward_swiglu(block.gate_up.forward(
                                  compat::from_aten(modulated_norm(h, scale2, plen, zero))))),
                          gate2, plen);
  };

  at::Tensor hidden = seq.hidden;
  int64_t out_prefix = prefix_len;  // rows the tail drops (none once the prefix is split off)
  const bool split = cache != nullptr && prefix_len > 0;
  if (split) {
    // model.py:489-507: the cache holds one slot per conditioning; a hit runs the target
    // rows only. The prefix K/V are step-independent (t = 0 modulation), so the fill on
    // the first call of a run serves every later step.
    TORCH_CHECK(!cache->valid || (cache->prefix_len == prefix_len &&
                                  cache->layers.size() == blocks_.size() &&
                                  (cache->layers.empty() || cache->layers.front().size(0) == B)),
                "prefix KV cache does not match this forward's sequence");
    if (!cache->valid) {
      at::Tensor pstates = seq.hidden.slice(1, 0, prefix_len);
      at::Tensor ppe = seq.pe.slice(1, 0, prefix_len);
      // model.py:520: the prefix pass sees every segment except the target's own.
      std::vector<Segment> psegments(seq.segments.begin(), seq.segments.end() - 1);
      cache->layers.assign(blocks_.size(), at::Tensor());
      for (size_t i = 0; i < blocks_.size(); i++) {
        const Block &block = blocks_[i];
        const int64_t plen = pstates.size(1);
        sync();
        auto ta = tick();
        pstates = gated_residual(
            pstates,
            attention(block, modulated_norm(pstates, scale1, plen, zero), ppe, psegments,
                      &cache->layers[i]),
            gate1, plen);
        sync();
        attn_ms += ms_since_(ta);
        auto tm = tick();
        pstates = mlp_residual(block, pstates, plen);
        sync();
        mlp_ms += ms_since_(tm);
      }
      cache->prefix_len = prefix_len;
      cache->valid = true;
    }
    hidden = seq.hidden.slice(1, prefix_len);
    at::Tensor pe = seq.pe.slice(1, prefix_len);
    for (size_t i = 0; i < blocks_.size(); i++) {
      const Block &block = blocks_[i];
      sync();
      auto ta = tick();
      hidden = gated_residual(
          hidden,
          attention_cached(block, modulated_norm(hidden, scale1, 0, zero), pe,
                           cache->layers[i]),
          gate1, 0);
      sync();
      attn_ms += ms_since_(ta);
      auto tm = tick();
      hidden = mlp_residual(block, hidden, 0);
      sync();
      mlp_ms += ms_since_(tm);
    }
    out_prefix = 0;
  } else {
    for (const Block &block : blocks_) {
      sync();
      auto ta = tick();
      hidden = gated_residual(
          hidden,
          attention(block, modulated_norm(hidden, scale1, prefix_len, zero), seq.pe,
                    seq.segments),
          gate1, prefix_len);
      sync();
      attn_ms += ms_since_(ta);
      auto tm = tick();
      hidden = mlp_residual(block, hidden, prefix_len);
      sync();
      mlp_ms += ms_since_(tm);
    }
  }
  auto t_tail = tick();
  // LastLayer.forward (model.py:157-161): scale only, and only for the target rows; the
  // shift is zeros_like(scale[:1]) there — [1, 1, D], same rank as x, never a 4-D broadcast.
  at::Tensor scale = lt_linear(draw::elt_silu(temb.slice(0, 0, temb.size(0) - 1)), norm_out_w_)
                         .unsqueeze(1);
  hidden = adaln(hidden.slice(1, out_prefix, hidden.size(1)), scale, draw::create_zeros_like(scale),
                 config_.eps);
  hidden = lt_linear(hidden, proj_out_w_);
  sync();
  if (prof) {
    std::fprintf(stderr, "[dit] build_seq %.0f ms | 32 blocks: attn %.0f + mlp %.0f = %.0f ms | tail %.0f ms\n",
                 bs_ms, attn_ms, mlp_ms, attn_ms + mlp_ms, ms_since_(t_tail));
  }
  return hidden.transpose(1, 2).reshape({B, config_.out_ch, H, W});
}

}  // namespace draw
