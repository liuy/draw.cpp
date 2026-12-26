// Ported from ComfyUI comfy/text_encoders/qwen35.py:460-694, qwen_vl.py:9-114 and
// qwen3vl.py:25-67 (GPL-3.0). Line references point at those files unless noted.
#include "vision.h"

#include <array>
#include <cmath>
#include <stdexcept>

namespace draw {
namespace {

at::Tensor fp32(const SafeFile &f, const std::string &key) {
  if (!f.has(key)) throw std::runtime_error(f.path() + ": missing vision weight " + key);
  return f.load(key).to(at::kFloat);
}

}  // namespace

std::pair<at::Tensor, at::Tensor> vision_preprocess(const at::Tensor &image,
                                                    const VisionConfig &cfg) {
  // qwen_vl.py:25: batch, height, width, channels.
  const int64_t height = image.size(1), width = image.size(2);
  const int64_t factor = static_cast<int64_t>(cfg.patch_size) * cfg.spatial_merge;
  const int64_t min_pixels = 3136, max_pixels = 12845056;
  const float mean = 0.5f, std = 0.5f;  // qwen3vl.py:65: Qwen3-VL normalizes to [-1, 1]

  // :36-46: round each side to the nearest multiple of 32 (banker's rounding), then
  // clamp the pixel budget. nearbyint, not llround: python's round() breaks .5 ties to
  // even while llround goes away from zero (976px: python 960, llround 992).
  int64_t h_bar = static_cast<int64_t>(std::nearbyint(static_cast<double>(height) / factor)) * factor;
  int64_t w_bar = static_cast<int64_t>(std::nearbyint(static_cast<double>(width) / factor)) * factor;
  if (h_bar * w_bar > max_pixels) {
    const double beta = std::sqrt(static_cast<double>(height * width) / max_pixels);
    h_bar = std::max(factor, static_cast<int64_t>(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int64_t>(std::floor(width / beta / factor)) * factor);
  } else if (h_bar * w_bar < min_pixels) {
    const double beta = std::sqrt(static_cast<double>(min_pixels) / (height * width));
    h_bar = std::max(factor, static_cast<int64_t>(std::ceil(height * beta / factor)) * factor);
    w_bar = std::max(factor, static_cast<int64_t>(std::ceil(width * beta / factor)) * factor);
  }

  at::Tensor img = image.slice(0, 0, 1).permute({0, 3, 1, 2}).squeeze(0);  // (3, H, W)
  if (h_bar != height || w_bar != width) {
    // :48-53: bilinear, align_corners=False.
    img = at::upsample_bilinear2d(img.unsqueeze(0), {h_bar, w_bar}, false, std::nullopt,
                                  std::nullopt)
              .squeeze(0);
  }
  at::Tensor normalized = (img - mean) / std;  // :54-56, broadcast over H, W
  const int64_t grid_h = h_bar / cfg.patch_size, grid_w = w_bar / cfg.patch_size;
  // qwen_vl.py:58-60: image_grid_thw is (n_images, 3); a single image is row (1, gh, gw).
  at::Tensor grid = at::tensor(std::vector<int64_t>{1, grid_h, grid_w},
                               at::TensorOptions().dtype(at::kLong).device(at::kCPU))
                        .unsqueeze(0)
                        .to(image.device());

  // :66-86: duplicate the frame (temporal patch 2), then interleave the patch layout to
  // (grid block row, block col, intra row, intra col, channels, t, ps, ps).
  at::Tensor pixel = normalized.unsqueeze(0).repeat({cfg.temporal_patch_size, 1, 1, 1});
  const int64_t ps = cfg.patch_size, tps = cfg.temporal_patch_size, ch = cfg.in_channels;
  pixel = pixel.reshape({1, tps, ch, grid_h / cfg.spatial_merge, cfg.spatial_merge, ps,
                         grid_w / cfg.spatial_merge, cfg.spatial_merge, ps});
  pixel = pixel.permute({0, 3, 6, 4, 7, 2, 1, 5, 8});
  return {pixel.reshape({grid_h * grid_w, ch * tps * ps * ps}), grid};
}

at::Tensor vision_mrope_position_ids(int64_t seq, int64_t start, int64_t size, const at::Tensor &grid,
                                     at::Device device) {
  // qwen_vl.py:91-114 for exactly one image span; grid is the (t, gh, gw) patch grid and
  // size the merged token count embeds_info carries.
  const auto f32 = at::TensorOptions().dtype(at::kFloat).device(device);
  // qwen_vl.py:97-113: len_max = grid.max()//2, per-axis spans tile arange(grid//2).
  const int64_t gh = grid[0][1].item<int64_t>(), gw = grid[0][2].item<int64_t>();
  const int64_t end = start + size;
  const int64_t len_max = grid.max().item<int64_t>() / 2;
  const int64_t start_next = len_max + start;
  at::Tensor ids = at::zeros({3, seq}, f32);
  ids.slice(1, 0, start) = at::arange(start, f32);
  ids.slice(1, end, seq) =
      at::arange(start_next, start_next + (seq - end), f32);
  // :108: T axis is constant across the span.
  ids.slice(0, 0, 1).slice(1, start, end).fill_(static_cast<double>(start));
  // :109-110: H counts up the merged grid's rows, tiled over the rows of the grid.
  const int64_t max_dh = gh / 2;
  at::Tensor rows = at::arange(start, start + max_dh, f32)
                        .unsqueeze(1)
                        .repeat({1, (size + max_dh - 1) / max_dh})
                        .flatten(0);
  ids.slice(0, 1, 2).slice(1, start, end) = rows.slice(0, 0, size);
  // :111-112: W counts up the merged grid's columns, repeated per row.
  const int64_t max_dw = gw / 2;
  at::Tensor cols = at::arange(start, start + max_dw, f32)
                        .unsqueeze(0)
                        .repeat({(size + max_dw - 1) / max_dw, 1})
                        .flatten(0);
  ids.slice(0, 2, 3).slice(1, start, end) = cols.slice(0, 0, size);
  return ids;
}

Qwen3VLVisionModel::Qwen3VLVisionModel(const VisionConfig &cfg, at::Device device,
                                       const SafeFile &weights)
    : cfg_(cfg), device_(device) {
  const std::string v = "model.visual.";
  patch_w_ = fp32(weights, v + "patch_embed.proj.weight").to(device_);
  patch_b_ = fp32(weights, v + "patch_embed.proj.bias").to(device_);
  // bf16 on purpose: the interpolated position table takes the module weight's dtype
  // (qwen35.py:652), unlike every other tower weight, which the reference casts to the
  // fp32 input before use.
  pos_embed_ = weights.load(v + "pos_embed.weight").to(device_);
  blocks_.reserve(cfg_.depth);
  for (int i = 0; i < cfg_.depth; i++) {
    const std::string p = v + "blocks." + std::to_string(i) + ".";
    Block b;
    b.norm1_w = fp32(weights, p + "norm1.weight").to(device_);
    b.norm1_b = fp32(weights, p + "norm1.bias").to(device_);
    b.norm2_w = fp32(weights, p + "norm2.weight").to(device_);
    b.norm2_b = fp32(weights, p + "norm2.bias").to(device_);
    b.qkv_w = fp32(weights, p + "attn.qkv.weight").to(device_);
    b.qkv_b = fp32(weights, p + "attn.qkv.bias").to(device_);
    b.proj_w = fp32(weights, p + "attn.proj.weight").to(device_);
    b.proj_b = fp32(weights, p + "attn.proj.bias").to(device_);
    b.fc1_w = fp32(weights, p + "mlp.linear_fc1.weight").to(device_);
    b.fc1_b = fp32(weights, p + "mlp.linear_fc1.bias").to(device_);
    b.fc2_w = fp32(weights, p + "mlp.linear_fc2.weight").to(device_);
    b.fc2_b = fp32(weights, p + "mlp.linear_fc2.bias").to(device_);
    blocks_.push_back(std::move(b));
  }
  merger_.norm_w = fp32(weights, v + "merger.norm.weight").to(device_);
  merger_.norm_b = fp32(weights, v + "merger.norm.bias").to(device_);
  merger_.fc1_w = fp32(weights, v + "merger.linear_fc1.weight").to(device_);
  merger_.fc1_b = fp32(weights, v + "merger.linear_fc1.bias").to(device_);
  merger_.fc2_w = fp32(weights, v + "merger.linear_fc2.weight").to(device_);
  merger_.fc2_b = fp32(weights, v + "merger.linear_fc2.bias").to(device_);
  for (size_t i = 0; i < cfg_.deepstack_indexes.size(); i++) {
    const std::string p = v + "deepstack_merger_list." + std::to_string(i) + ".";
    Merger m;
    m.norm_w = fp32(weights, p + "norm.weight").to(device_);
    m.norm_b = fp32(weights, p + "norm.bias").to(device_);
    m.fc1_w = fp32(weights, p + "linear_fc1.weight").to(device_);
    m.fc1_b = fp32(weights, p + "linear_fc1.bias").to(device_);
    m.fc2_w = fp32(weights, p + "linear_fc2.weight").to(device_);
    m.fc2_b = fp32(weights, p + "linear_fc2.bias").to(device_);
    deepstack_mergers_.push_back(std::move(m));
  }
}

at::Tensor Qwen3VLVisionModel::deepstack_merger(int i, const at::Tensor &x) const {
  // Qwen3VLDeepstackMerger (qwen3vl.py:34-36): LayerNorm AFTER the 2x2 reshape.
  // F.gelu's default is erf - unlike the block MLPs, which pass approximate="tanh".
  (void)i;
  const Merger &m = deepstack_mergers_[i];
  const int64_t merge_dim =
      static_cast<int64_t>(cfg_.hidden) * cfg_.spatial_merge * cfg_.spatial_merge;
  at::Tensor h = at::layer_norm(x.view({-1, merge_dim}), {merge_dim}, m.norm_w, m.norm_b, 1e-6);
  return at::linear(at::gelu(at::linear(h, m.fc1_w, m.fc1_b)), m.fc2_w, m.fc2_b);
}

VisionOutput Qwen3VLVisionModel::forward(const at::Tensor &patches, const at::Tensor &grid) const {
  const int64_t ps = cfg_.patch_size, tps = cfg_.temporal_patch_size, ch = cfg_.in_channels;
  // PatchEmbed (qwen35.py:470-472): strided conv3d, then the patch axis is flat.
  at::Tensor x = at::conv3d(patches.view({-1, ch, tps, ps, ps}), patch_w_, patch_b_,
                            /*stride=*/{tps, ps, ps});
  x = x.view({-1, cfg_.hidden});

  // fast_pos_embed_interpolate (qwen35.py:616-666): bilinear resample of the learned
  // 48x48 grid onto the patch grid. The lookup and the four-corner sum run in the
  // checkpoint's bf16 (the module weight's own dtype drives :652's weight_tensor), so
  // the interpolated table stays bf16 until it promotes against the fp32 hidden state.
  const int64_t gh = grid[0][1].item<int64_t>(), gw = grid[0][2].item<int64_t>();
  const int64_t side = cfg_.grid_per_side();
  const auto f32 = at::TensorOptions().dtype(at::kFloat).device(x.device());
  const auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(x.device());
  const at::Tensor h_idxs = at::linspace(0, side - 1, gh, f32);
  const at::Tensor w_idxs = at::linspace(0, side - 1, gw, f32);
  const at::Tensor hf = h_idxs.to(at::kInt).to(at::kFloat);
  const at::Tensor wf = w_idxs.to(at::kInt).to(at::kFloat);
  const at::Tensor hc = (h_idxs.to(at::kInt) + 1).clamp_max(side - 1);
  const at::Tensor wc = (w_idxs.to(at::kInt) + 1).clamp_max(side - 1);
  const at::Tensor dh = h_idxs - hf, dw = w_idxs - wf;
  const at::Tensor base_h = hf * side, base_hc = hc.to(at::kFloat) * side;
  const auto corner = [&](const at::Tensor &h_idx, const at::Tensor &w_idx) {
    // :637-641: base_h[None].T + w[None] -> (gh, gw) raster.
    return (h_idx.unsqueeze(1) + w_idx.unsqueeze(0)).flatten().to(at::kLong);
  };
  const auto weight = [&](const at::Tensor &dhv, const at::Tensor &dwv) {
    return (dhv.unsqueeze(1) * dwv.unsqueeze(0)).flatten().to(at::kBFloat16);
  };
  at::Tensor pe = pos_embed_.index_select(0, corner(base_h, wf)).to(bf16) *
                      weight(1 - dh, 1 - dw).unsqueeze(1) +
                  pos_embed_.index_select(0, corner(base_h, wc)).to(bf16) *
                      weight(1 - dh, dw).unsqueeze(1) +
                  pos_embed_.index_select(0, corner(base_hc, wf)).to(bf16) *
                      weight(dh, 1 - dw).unsqueeze(1) +
                  pos_embed_.index_select(0, corner(base_hc, wc)).to(bf16) *
                      weight(dh, dw).unsqueeze(1);
  // :658-664: raster (h, w) -> patch order (block row, block col, intra row, intra col).
  pe = pe.view({1, gh / cfg_.spatial_merge, cfg_.spatial_merge, gw / cfg_.spatial_merge,
                cfg_.spatial_merge, -1})
           .permute({0, 1, 3, 2, 4, 5})
           .flatten(0, 4);
  x = x + pe;

  // rot_pos_emb (qwen35.py:586-614): the same patch order over (row, col) coordinates,
  // then a per-axis rope table of head_dim/2 = 36 frequencies.
  const int64_t mh = gh / cfg_.spatial_merge, mw = gw / cfg_.spatial_merge, ms = cfg_.spatial_merge;
  // :598-605 verbatim: row_idx (mh, 1, ms, 1), col_idx (1, mw, 1, ms) - the expand pads
  // dims on the left, so the intra axes must sit exactly where the reference puts them.
  const at::Tensor rows = (at::arange(mh, f32).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * ms +
                           at::arange(ms, f32).unsqueeze(0).unsqueeze(0).unsqueeze(-1))
                              .expand({mh, mw, ms, ms})
                              .reshape(-1);
  const at::Tensor cols = (at::arange(mw, f32).unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * ms +
                           at::arange(ms, f32).unsqueeze(0).unsqueeze(0).unsqueeze(0))
                              .expand({mh, mw, ms, ms})
                              .reshape(-1);
  const int64_t max_hw = std::max(gh, gw);
  const int64_t rope_dim = cfg_.head_dim() / 2;
  // qwen35.py:486-492 builds inv_freq at module init with no device on the arange, i.e.
  // on the CPU - CUDA's pow kernel rounds the last ulp differently, and the error grows
  // through the freq table into every block's rope (3.8e-6 on the matrix, 2e-5 by mid).
  at::Tensor inv_freq =
      1.0 / at::pow(10000.0, at::arange(0, rope_dim, 2, at::TensorOptions().dtype(at::kFloat)) /
                                    static_cast<double>(rope_dim));
  at::Tensor freqs = at::outer(at::arange(max_hw, f32), inv_freq.to(f32.device()));  // (max_hw, rope_dim/2)
  // freq_table[pos_ids] with pos_ids (tokens, 2) = (row, col): (tokens, 2, 18), then the
  // per-axis halves are concatenated by flatten(1).
  at::Tensor embeds =
      at::stack({freqs.index_select(0, rows.to(at::kLong)), freqs.index_select(0, cols.to(at::kLong))}, 1)
          .flatten(1);  // (tokens, rope_dim)
  at::Tensor emb = at::cat({embeds, embeds}, -1);      // (tokens, head_dim)
  at::Tensor cos = emb.cos().unsqueeze(-2);            // (tokens, 1, head_dim)
  at::Tensor sin = emb.sin().unsqueeze(-2);
  const int64_t sin_half = sin.size(-1) / 2;
  // llama.py:561-567 rope_matrix over the (cos, sin, -sin) triple; the head axis broadcasts.
  at::Tensor matrix =
      at::stack({cos.slice(-1, 0, sin_half), -sin.slice(-1, sin_half, sin.size(-1)),
                 sin.slice(-1, 0, sin_half), cos.slice(-1, sin_half, cos.size(-1))}, -1)
          .reshape({cos.size(0), 1, sin_half, 2, 2});

  const int64_t total = x.size(0);
  // cu_seqlens (:681-684): one attention window per image; a single image is the whole run.
  VisionOutput out;
  for (int i = 0; i < cfg_.depth; i++) {
    const Block &b = blocks_[i];
    at::Tensor h = at::layer_norm(x, {cfg_.hidden}, b.norm1_w, b.norm1_b, 1e-6);
    at::Tensor qkv = at::linear(h, b.qkv_w, b.qkv_b)
                         .reshape({total, 3, cfg_.heads, cfg_.head_dim()})
                         .permute({1, 0, 2, 3});
    at::Tensor q = qkv.select(0, 0), k = qkv.select(0, 1), v = qkv.select(0, 2);
    // apply_rope_split_half (llama.py:570-586) with the head axis broadcast by the (T,1,D/2,2,2) matrix.
    auto split_half = [&](const at::Tensor &t) {
      at::Tensor tt = t.unflatten(-1, {2, sin_half});                       // (T, H, 2, D/2)
      at::Tensor diag = matrix.diagonal(0, -2, -1).movedim(-1, -2);        // (T, 1, D/2, 2)
      at::Tensor o2 = tt * diag;
      o2.select(-2, 0).addcmul_(t.slice(-1, sin_half, t.size(-1)),
                                matrix.select(-2, 0).select(-1, 1));
      o2.select(-2, 1).addcmul_(t.slice(-1, 0, sin_half),
                                matrix.select(-2, 1).select(-1, 0));
      return o2.reshape(t.sizes());
    };
    q = split_half(q);
    k = split_half(k);
    // VisionAttention (:516-531): SDPA per cu_seqlens window, heads first, no mask.
    // SDPA hands back (1, heads, tokens, dim); the heads axis comes back before the
    // token-major reshape, exactly like the reference's optimized_attention contract.
    at::Tensor qs = q.transpose(0, 1).unsqueeze(0);
    at::Tensor ks = k.transpose(0, 1).unsqueeze(0);
    at::Tensor vs = v.transpose(0, 1).unsqueeze(0);
    at::Tensor o = at::scaled_dot_product_attention(qs, ks, vs);
    o = o.transpose(1, 2).reshape({total, cfg_.heads * cfg_.head_dim()});
    x = x + at::linear(o, b.proj_w, b.proj_b);

    h = at::layer_norm(x, {cfg_.hidden}, b.norm2_w, b.norm2_b, 1e-6);
    h = at::linear(at::gelu(at::linear(h, b.fc1_w, b.fc1_b), "tanh"), b.fc2_w, b.fc2_b);
    x = x + h;

    // qwen35.py:689-690: deepstack taps after blocks 8/16/24 (Qwen3-VL indexes).
    for (size_t d = 0; d < cfg_.deepstack_indexes.size(); d++) {
      if (cfg_.deepstack_indexes[d] == i) out.deepstack.push_back(deepstack_merger(d, x));
    }
  }
  // Main merger (qwen35.py:548-560): LayerNorm over hidden BEFORE the 2x2 reshape, so the
  // norm sees single-patch rows; the deepstack mergers norm the reshaped 4608 instead.
  // F.gelu default (erf) here too - only the block MLPs opt into tanh (qwen35.py:479).
  out.merged = at::linear(
      at::gelu(at::linear(at::layer_norm(x, {cfg_.hidden}, merger_.norm_w, merger_.norm_b, 1e-6)
                              .view({-1, cfg_.hidden * ms * ms}),
                          merger_.fc1_w, merger_.fc1_b)),
      merger_.fc2_w, merger_.fc2_b);
  return out;
}

}  // namespace draw
