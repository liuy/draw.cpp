// Ported from ComfyUI comfy/text_encoders/qwen35.py:460-694, qwen_vl.py:9-114 and
// qwen3vl.py:25-67 (GPL-3.0). Line references point at those files unless noted.
#include "vision.h"
#include "sdpa_memeff.h"
#include "conv.h"
#include "sdpa_flash.h"
#include "upsample.h"

#include "elt.h"
#include "copy.h"

#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace draw {
namespace {

// DRAW_O1_BISECT=<dir>: dump the FIRST tower forward's stage tensors, named after the
// hooks tools/align/dump_o1_i2i.py registers on the comfy side (vit_patch_embed,
// vit_pos_embeds, vit_block{i}, vit_merger_in/out) so a divergence bisects stage by
// stage offline. Off in normal runs; shared with o1_dit.cpp's probe env.
const char *vision_bisect_dir() {
  static const char *d = std::getenv("DRAW_O1_BISECT");
  return d;
}

void vision_dbg(const std::string &name, const Tensor &t) {
  static int forwards = -1;
  if (vision_bisect_dir() == nullptr) return;
  if (name == "vision_forward_start") forwards++;
  if (forwards != 0) return;
  static const bool dir_ok = [] {
    std::filesystem::create_directories(vision_bisect_dir());
    return true;
  }();
  (void)dir_ok;
  std::map<std::string, Tensor> out;
  out.emplace(name, t.cpu().contiguous());
  save_safetensors(std::string(vision_bisect_dir()) + "/" + name + ".safetensors", out);
}

// qwen35.py:486-492 builds inv_freq at module init with no device on the arange, i.e.
// on the CPU - CUDA's pow kernel rounds the last ulp differently, and the error grows
// through the freq table into every block's rope (3.8e-6 on the matrix, 2e-5 by mid).
Tensor powf_table(float base, const Tensor &exponent) {
  const Tensor p = pow(base, exponent);
  if (std::getenv("DRAW_O1_BISECT") != nullptr) {
    static int dumped = 0;
    if (dumped < 1) {
      vision_dbg("powprobe_base_result", p);
      dumped++;
    }
  }
  return 1.0 / p;
}

}  // namespace

std::pair<Tensor, Tensor> vision_preprocess(const Tensor &image,
                                                    const VisionConfig &cfg) {
  return vision_preprocess(image, cfg, 3136, 12845056);
}

std::pair<Tensor, Tensor> vision_preprocess(const Tensor &image,
                                                    const VisionConfig &cfg, int64_t min_pixels,
                                                    int64_t max_pixels) {
  // qwen_vl.py:25: batch, height, width, channels.
  const int64_t height = image.size(1), width = image.size(2);
  const int64_t factor = static_cast<int64_t>(cfg.patch_size) * cfg.spatial_merge;
  const float mean = 0.5f, std = 0.5f;  // qwen3vl.py:65: Qwen3-VL normalizes to [-1, 1]

  // :36-46: round each side to the nearest multiple of 32 (banker's rounding), then
  // clamp the pixel budget. nearbyint, not llround: python's round() breaks .5 ties to
  // even while llround goes away from zero (976px: python 960, llround 992).
  int64_t h_bar =
      static_cast<int64_t>(std::nearbyint(static_cast<double>(height) / static_cast<double>(factor))) * factor;
  int64_t w_bar =
      static_cast<int64_t>(std::nearbyint(static_cast<double>(width) / static_cast<double>(factor))) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta =
        std::sqrt(static_cast<double>(height) * static_cast<double>(width) / static_cast<double>(max_pixels));
    h_bar = std::max(factor, static_cast<int64_t>(std::floor(
                                 static_cast<double>(height) / beta / static_cast<double>(factor))) * factor);
    w_bar = std::max(factor, static_cast<int64_t>(std::floor(
                                 static_cast<double>(width) / beta / static_cast<double>(factor))) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                  (static_cast<double>(height) * static_cast<double>(width)));
    h_bar = std::max(factor, static_cast<int64_t>(std::ceil(
                                 static_cast<double>(height) * beta / static_cast<double>(factor))) * factor);
    w_bar = std::max(factor, static_cast<int64_t>(std::ceil(
                                 static_cast<double>(width) * beta / static_cast<double>(factor))) * factor);
  }

  Tensor img = image.slice(0, 0, 1).permute({0, 3, 1, 2}).squeeze(0);  // (3, H, W)
  if (h_bar != height || w_bar != width) {
    // :48-53: bilinear, align_corners=False.
    img = famups::up_bilinear2d(img.unsqueeze(0), {h_bar, w_bar}).squeeze(0);
  }
  Tensor normalized = (img - mean) / std;  // :54-56, broadcast over H, W
  const int64_t grid_h = h_bar / cfg.patch_size, grid_w = w_bar / cfg.patch_size;
  // qwen_vl.py:58-60: image_grid_thw is (n_images, 3); a single image is row (1, gh, gw).
  Tensor grid = tensor(std::vector<int64_t>{1, grid_h, grid_w},
                               TensorOptions().dtype_(DType::Long).device_(kCPU))
                        .unsqueeze(0)
                        .to(image.device());

  // :66-86: duplicate the frame (temporal patch 2), then interleave the patch layout to
  // (grid block row, block col, intra row, intra col, channels, t, ps, ps).
  Tensor pixel = repeat_tile(normalized.unsqueeze(0), IntArrayRef(std::vector<int64_t>{cfg.temporal_patch_size, 1, 1, 1}));
  const int64_t ps = cfg.patch_size, tps = cfg.temporal_patch_size, ch = cfg.in_channels;
  pixel = pixel.reshape({1, tps, ch, grid_h / cfg.spatial_merge, cfg.spatial_merge, ps,
                         grid_w / cfg.spatial_merge, cfg.spatial_merge, ps});
  pixel = pixel.permute({0, 3, 6, 4, 7, 2, 1, 5, 8});
  return {pixel.reshape({grid_h * grid_w, ch * tps * ps * ps}), grid};
}

Tensor vision_mrope_position_ids(int64_t seq, int64_t start, int64_t size, const Tensor &grid,
                                     Device device) {
  // qwen_vl.py:91-114 for exactly one image span; grid is the (t, gh, gw) patch grid and
  // size the merged token count embeds_info carries.
  const auto f32 = TensorOptions().dtype_(DType::Float).device_(device);
  // qwen_vl.py:97-113: len_max = grid.max()//2, per-axis spans tile arange(grid//2).
  const int64_t gh = grid[0][1].item<int64_t>(), gw = grid[0][2].item<int64_t>();
  const int64_t end = start + size;
  const int64_t len_max =
      std::max(grid[0][1].item<int64_t>(), grid[0][2].item<int64_t>()) / 2;
  const int64_t start_next = len_max + start;
  Tensor ids = zeros({3, seq}, f32);
  ids.slice(1, 0, start) = arange(start, f32);
  ids.slice(1, end, seq) =
      arange(start_next, start_next + (seq - end), f32);
  // :108: T axis is constant across the span.
  ids.slice(0, 0, 1).slice(1, start, end).fill_(static_cast<double>(start));
  // :109-110: H counts up the merged grid's rows, tiled over the rows of the grid.
  const int64_t max_dh = gh / 2;
  Tensor rows = repeat_tile(arange(start, start + max_dh, f32).unsqueeze(1),
                            IntArrayRef(std::vector<int64_t>{1, (size + max_dh - 1) / max_dh}))
                    .flatten(0);
  ids.slice(0, 1, 2).slice(1, start, end) = rows.slice(0, 0, size);
  // :111-112: W counts up the merged grid's columns, repeated per row.
  const int64_t max_dw = gw / 2;
  Tensor cols = repeat_tile(arange(start, start + max_dw, f32).unsqueeze(0),
                            IntArrayRef(std::vector<int64_t>{(size + max_dw - 1) / max_dw, 1}))
                    .flatten(0);
  ids.slice(0, 2, 3).slice(1, start, end) = cols.slice(0, 0, size);
  return ids;
}

Qwen3VLVisionModel::Qwen3VLVisionModel(VisionConfig cfg, Device device, const SafeFile &weights,
                                       VisionLoad load, QuantMode qmode)
    : cfg_(std::move(cfg)), device_(device) {
  const std::string v = "model.visual.";
  // The plain tower weights: fp32-cast for the TE stream (CastWeightBiasOp follows the
  // input dtype) or the checkpoint's own bf16 for the O1 ref path, where the pixel
  // values arrive already bf16 and every layer keeps that dtype.
  const auto plain = [&](const std::string &key) {
    Tensor t = weights.load(key).to(device_);
    return load == VisionLoad::FP32Cast ? t.to(DType::Float) : t;
  };
  patch_w_ = plain(v + "patch_embed.proj.weight");
  patch_b_ = plain(v + "patch_embed.proj.bias");
  // bf16 on purpose: the interpolated position table takes the module weight's dtype
  // (qwen35.py:652), unlike every other tower weight, which the reference casts to the
  // input dtype before use.
  pos_embed_ = weights.load(v + "pos_embed.weight").to(device_);
  blocks_.reserve(cfg_.depth);
  for (int i = 0; i < cfg_.depth; i++) {
    const std::string p = v + "blocks." + std::to_string(i) + ".";
    Block b;
    b.norm1_w = plain(p + "norm1.weight");
    b.norm1_b = plain(p + "norm1.bias");
    b.norm2_w = plain(p + "norm2.weight");
    b.norm2_b = plain(p + "norm2.bias");
    b.qkv_w = plain(p + "attn.qkv.weight");
    b.qkv_b = plain(p + "attn.qkv.bias");
    b.proj_w = plain(p + "attn.proj.weight");
    b.proj_b = plain(p + "attn.proj.bias");
    b.fc1_w = plain(p + "mlp.linear_fc1.weight");
    b.fc1_b = plain(p + "mlp.linear_fc1.bias");
    b.fc2_w = plain(p + "mlp.linear_fc2.weight");
    b.fc2_b = plain(p + "mlp.linear_fc2.bias");
    blocks_.push_back(std::move(b));
  }
  merger_.norm_w = plain(v + "merger.norm.weight");
  merger_.norm_b = plain(v + "merger.norm.bias");
  if (load == VisionLoad::NativeBf16) {
    // The O1 checkpoint stores the merger pair as int8 convrot (the only quantized
    // tower layers); with bf16 inputs the reference's cast gate keeps them quantized,
    // so they run the int8 linear instead of a dequantized F.linear.
    merger_fc1_ = load_quant_linear(weights, v + "merger.linear_fc1", device_, qmode);
    merger_fc2_ = load_quant_linear(weights, v + "merger.linear_fc2", device_, qmode);
  } else {
    merger_.fc1_w = plain(v + "merger.linear_fc1.weight");
    merger_.fc1_b = plain(v + "merger.linear_fc1.bias");
    merger_.fc2_w = plain(v + "merger.linear_fc2.weight");
    merger_.fc2_b = plain(v + "merger.linear_fc2.bias");
  }
  for (size_t i = 0; i < cfg_.deepstack_indexes.size(); i++) {
    const std::string p = v + "deepstack_merger_list." + std::to_string(i) + ".";
    Merger m;
    m.norm_w = plain(p + "norm.weight");
    m.norm_b = plain(p + "norm.bias");
    m.fc1_w = plain(p + "linear_fc1.weight");
    m.fc1_b = plain(p + "linear_fc1.bias");
    m.fc2_w = plain(p + "linear_fc2.weight");
    m.fc2_b = plain(p + "linear_fc2.bias");
    deepstack_mergers_.push_back(std::move(m));
  }
}

Tensor Qwen3VLVisionModel::deepstack_merger(int i, const Tensor &x) const {
  // Qwen3VLDeepstackMerger (qwen3vl.py:34-36): LayerNorm AFTER the 2x2 reshape.
  // F.gelu's default is erf - unlike the block MLPs, which pass approximate="tanh".
  (void)i;
  const Merger &m = deepstack_mergers_[i];
  const int64_t merge_dim =
      static_cast<int64_t>(cfg_.hidden) * cfg_.spatial_merge * cfg_.spatial_merge;
  Tensor h = layer_norm(x.view({-1, merge_dim}), {merge_dim}, m.norm_w, m.norm_b, 1e-6);
  return linear(linear(h, m.fc1_w, m.fc1_b).gelu_erf(), m.fc2_w, m.fc2_b);
}

VisionOutput Qwen3VLVisionModel::forward(const Tensor &patches, const Tensor &grid) const {
  const int64_t ps = cfg_.patch_size, tps = cfg_.temporal_patch_size, ch = cfg_.in_channels;
  vision_dbg("vision_forward_start", patches);
  // PatchEmbed (qwen35.py:470-472): strided conv3d, then the patch axis is flat.
  Tensor x = conv3d(patches.view({-1, ch, tps, ps, ps}), patch_w_, patch_b_,
                    IntArrayRef{tps, ps, ps});
  x = x.view({-1, cfg_.hidden});
  vision_dbg("vit_patch_embed", x);

  // fast_pos_embed_interpolate (qwen35.py:616-666): bilinear resample of the learned
  // 48x48 grid onto the patch grid. The lookup and the four-corner sum run in the
  // checkpoint's bf16 (the module weight's own dtype drives :652's weight_tensor), so
  // the interpolated table stays bf16 until it promotes against the fp32 hidden state.
  const int64_t gh = grid[0][1].item<int64_t>(), gw = grid[0][2].item<int64_t>();
  const int64_t side = cfg_.grid_per_side();
  const auto f32 = TensorOptions().dtype_(DType::Float).device_(x.device());
  const Tensor h_idxs = linspace(0.0, static_cast<double>(side - 1), gh, f32);
  const Tensor w_idxs = linspace(0.0, static_cast<double>(side - 1), gw, f32);
  const Tensor hf = h_idxs.to(DType::Int).to(DType::Float);
  const Tensor wf = w_idxs.to(DType::Int).to(DType::Float);
  const Tensor hc = (h_idxs.to(DType::Int) + 1).clamp_max(static_cast<double>(side - 1));
  const Tensor wc = (w_idxs.to(DType::Int) + 1).clamp_max(static_cast<double>(side - 1));
  const Tensor dh = h_idxs - hf, dw = w_idxs - wf;
  const Tensor base_h = hf * static_cast<double>(side),
               base_hc = hc.to(DType::Float) * static_cast<double>(side);
  const auto corner = [&](const Tensor &h_idx, const Tensor &w_idx) {
    // :637-641: base_h[None].T + w[None] -> (gh, gw) raster.
    return (h_idx.unsqueeze(1) + w_idx.unsqueeze(0)).flatten().to(DType::Long);
  };
  const auto weight = [&](const Tensor &dhv, const Tensor &dwv) {
    return (dhv.unsqueeze(1) * dwv.unsqueeze(0)).flatten().to(DType::BFloat16);
  };
  Tensor pe = index_select(pos_embed_, 0, corner(base_h, wf)) *
                      weight(1 - dh, 1 - dw).unsqueeze(1) +
                  index_select(pos_embed_, 0, corner(base_h, wc)) *
                      weight(1 - dh, dw).unsqueeze(1) +
                  index_select(pos_embed_, 0, corner(base_hc, wf)) *
                      weight(dh, 1 - dw).unsqueeze(1) +
                  index_select(pos_embed_, 0, corner(base_hc, wc)) *
                      weight(dh, dw).unsqueeze(1);
  // :658-664: raster (h, w) -> patch order (block row, block col, intra row, intra col).
  pe = pe.view({1, gh / cfg_.spatial_merge, cfg_.spatial_merge, gw / cfg_.spatial_merge,
                cfg_.spatial_merge, -1})
           .permute({0, 1, 3, 2, 4, 5})
           .flatten(0, 4);
  vision_dbg("vit_pos_embeds", pe);
  x = x + pe;

  // rot_pos_emb (qwen35.py:586-614): the same patch order over (row, col) coordinates,
  // then a per-axis rope table of head_dim/2 = 36 frequencies.
  const int64_t mh = gh / cfg_.spatial_merge, mw = gw / cfg_.spatial_merge, ms = cfg_.spatial_merge;
  // :598-605 verbatim: row_idx (mh, 1, ms, 1), col_idx (1, mw, 1, ms) - the expand pads
  // dims on the left, so the intra axes must sit exactly where the reference puts them.
  const Tensor rows =
      (arange(static_cast<int64_t>(mh), f32).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) *
           static_cast<double>(ms) +
       arange(static_cast<int64_t>(ms), f32).unsqueeze(0).unsqueeze(0).unsqueeze(-1))
                              .expand({mh, mw, ms, ms})
                              .reshape(-1);
  const Tensor cols =
      (arange(static_cast<int64_t>(mw), f32).unsqueeze(0).unsqueeze(-1).unsqueeze(-1) *
           static_cast<double>(ms) +
       arange(static_cast<int64_t>(ms), f32).unsqueeze(0).unsqueeze(0).unsqueeze(0))
                              .expand({mh, mw, ms, ms})
                              .reshape(-1);
  const int64_t max_hw = std::max(gh, gw);
  const int64_t rope_dim = cfg_.head_dim() / 2;
  Tensor inv_freq =
      powf_table(10000.0f, arange(0, static_cast<int64_t>(rope_dim), 2,
                                  TensorOptions().dtype_(DType::Float)) /
                               static_cast<double>(rope_dim));
  Tensor arange_probe = arange(static_cast<int64_t>(max_hw), f32);
  vision_dbg("vit_probe_arange24", arange_probe);
  vision_dbg("vit_probe_invfreq", inv_freq);
  vision_dbg("vit_probe_powexp", arange(0, static_cast<int64_t>(rope_dim), 2,
                                  TensorOptions().dtype_(DType::Float)) /
                               static_cast<double>(rope_dim));
  vision_dbg("vit_probe_powbase", pow(10000.0, arange(0, static_cast<int64_t>(rope_dim), 2,
                                  TensorOptions().dtype_(DType::Float)) /
                               static_cast<double>(rope_dim)));
  Tensor freqs = fam::mul_outer(arange_probe, inv_freq.to(x.device()));  // (max_hw, rope_dim/2)
  // freq_table[pos_ids] with pos_ids (tokens, 2) = (row, col): (tokens, 2, 18), then the
  // per-axis halves are concatenated by flatten(1).
  Tensor embeds =
      stack({index_select(freqs, 0, rows.to(DType::Long)), index_select(freqs, 0, cols.to(DType::Long))}, 1)
          .flatten(1);  // (tokens, rope_dim)
  Tensor emb = cat({embeds, embeds}, -1);      // (tokens, head_dim)
  Tensor cos = emb.cos().unsqueeze(-2);            // (tokens, 1, head_dim)
  Tensor sin = emb.sin().unsqueeze(-2);
  const int64_t sin_half = sin.size(-1) / 2;
  // llama.py:561-567 rope_matrix over the (cos, sin, -sin) triple; the head axis broadcasts.
  Tensor matrix =
      stack({cos.slice(-1, 0, sin_half), -sin.slice(-1, sin_half, sin.size(-1)),
             sin.slice(-1, 0, sin_half), cos.slice(-1, sin_half, cos.size(-1))}, -1)
          .reshape({cos.size(0), 1, sin_half, 2, 2});

  const int64_t total = x.size(0);
  // cu_seqlens (:681-684): one attention window per image; a single image is the whole run.
  VisionOutput out;
  for (int i = 0; i < cfg_.depth; i++) {
    const Block &b = blocks_[i];
    Tensor h = layer_norm(x, {cfg_.hidden}, b.norm1_w, b.norm1_b, 1e-6);
    Tensor qkv = linear(h, b.qkv_w, b.qkv_b)
                         .reshape({total, 3, cfg_.heads, cfg_.head_dim()})
                         .permute({1, 0, 2, 3});
    Tensor q = qkv.select(0, 0), k = qkv.select(0, 1), v = qkv.select(0, 2);
    // apply_rope_split_half (llama.py:570-586 via comfy_kitchen's eager rope.py): the
    // mixed-dtype contract is `type_as(x)` - the math promotes to the fp32 table, then
    // the result rounds back to the q/k dtype. The TE tower runs all-fp32 so the cast is
    // a no-op there; the O1 tower runs bf16 q/k against the fp32 table.
    auto split_half = [&](const Tensor &t) {
      Tensor tt = t.unflatten(-1, {2, sin_half});                       // (T, H, 2, D/2)
      Tensor diag = matrix.diagonal(0, -2, -1).movedim(-1, -2);        // (T, 1, D/2, 2)
      Tensor o2 = tt * diag;
      if (i == 0) {
        vision_dbg("vit_probe_matrix", matrix);
        vision_dbg("vit_probe_cos", cos);
        vision_dbg("vit_probe_embeds", embeds);
        vision_dbg("vit_probe_freqs", freqs);
        vision_dbg("vit_probe_o2", o2);
        vision_dbg("vit_probe_diag", diag);
        vision_dbg("vit_probe_mcol", matrix.select(-2, 0).select(-1, 1));
        vision_dbg("vit_probe_t1", t.slice(-1, sin_half, t.size(-1)));
      }
      o2.select(-2, 0).addcmul_(t.slice(-1, sin_half, t.size(-1)),
                                matrix.select(-2, 0).select(-1, 1));
      if (i == 0) vision_dbg("vit_probe_o2_a", o2);
      o2.select(-2, 1).addcmul_(t.slice(-1, 0, sin_half),
                                matrix.select(-2, 1).select(-1, 0));
      if (i == 0) vision_dbg("vit_probe_o2_b", o2);
      return o2.reshape(t.sizes()).to(t.scalar_type());
    };
    if (i == 0) vision_dbg("vit_probe_b0_q_pre", q);
    q = split_half(q);
    if (i == 0) vision_dbg("vit_probe_b0_q_rope", q);
    k = split_half(k);
    if (i == 0) vision_dbg("vit_probe_b0_k_rope", k);
    // VisionAttention (:516-531): SDPA per cu_seqlens window, heads first, no mask.
    // (cu_seqlens counts are small; the int truncation below is a lint-noise cast.)
    // SDPA hands back (1, heads, tokens, dim); the heads axis comes back before the
    // token-major reshape, exactly like the reference's optimized_attention contract.
    // The O1 tower's bf16 calls are the census's flash family (the vendored kernels
    // claim them, head_dim 72 riding the hdim96 file); the TE tower's fp32 calls are
    // the mem_efficient family (the f32 rf kernel; both wrappers own their
    // comfy.ops branch and stand down for anything outside their claim).
    if (i == 0) {
      vision_dbg("vit_probe_b0_norm0", x);
      vision_dbg("vit_probe_b0_h", h);
      vision_dbg("vit_probe_b0_qkv", qkv);
    }

    Tensor qs = q.transpose(0, 1).unsqueeze(0);
    Tensor ks = k.transpose(0, 1).unsqueeze(0);
    Tensor vs = v.transpose(0, 1).unsqueeze(0);
    vision_dbg("vit_probe_qs", qs);
    Tensor o = q.scalar_type() == DType::Float
                       ? sdpa_memeff(qs, ks, vs, std::nullopt, 0.0, false, std::nullopt, false)
                       : sdpa_flash(qs, ks, vs, 0.0, false, std::nullopt, false);
    o = o.transpose(1, 2).reshape({total, int64_t{cfg_.heads} * cfg_.head_dim()});
    x = x + linear(o, b.proj_w, b.proj_b);

    h = layer_norm(x, {cfg_.hidden}, b.norm2_w, b.norm2_b, 1e-6);
    h = linear(linear(h, b.fc1_w, b.fc1_b).gelu_tanh(), b.fc2_w, b.fc2_b);
    x = x + h;
    vision_dbg("vit_block" + std::to_string(i), x);

    // qwen35.py:689-690: deepstack taps after blocks 8/16/24 (Qwen3-VL indexes).
    for (size_t d = 0; d < cfg_.deepstack_indexes.size(); d++) {
      if (cfg_.deepstack_indexes[d] == i) {
        out.deepstack.push_back(deepstack_merger(static_cast<int>(d), x));
      }
    }
  }
  // Main merger (qwen35.py:548-560): LayerNorm over hidden BEFORE the 2x2 reshape, so the
  // norm sees single-patch rows; the deepstack mergers norm the reshaped 4608 instead.
  // F.gelu default (erf) here too - only the block MLPs opt into tanh (qwen35.py:479).
  // NativeBf16: the pair runs the int8 convrot linear (the O1 checkpoint's own storage).
  Tensor normed = layer_norm(x, {cfg_.hidden}, merger_.norm_w, merger_.norm_b, 1e-6)
                          .view({-1, cfg_.hidden * ms * ms});
  vision_dbg("vit_merger_in", x);
  if (merger_fc1_) {
    // fc2 is always present when fc1 is (the convrot pair stores both halves); the
    // pair-level check above covers it.
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    out.merged = merger_fc2_->forward(merger_fc1_->forward(normed).gelu_erf());
  } else {
    out.merged = linear(linear(normed, merger_.fc1_w, merger_.fc1_b).gelu_erf(),
                            merger_.fc2_w, merger_.fc2_b);
  }
  vision_dbg("vit_merger_out", out.merged);
  return out;
}

}  // namespace draw
