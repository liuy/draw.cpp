// Ported from ComfyUI comfy/ldm/wan/vae2_2.py + comfy/ldm/wan/vae.py (GPL-3.0).
#include "vae.h"

#include <stdexcept>

#include "ops.h"

namespace draw {
namespace {

at::Tensor param(SafeFile &file, const std::string &key, at::Device device, at::ScalarType dtype) {
  if (!file.has(key)) throw std::runtime_error("VAE checkpoint is missing " + key);
  return file.load(key).to(device).to(dtype);
}

/** (C_out, C_in, 1, kh, kw) -> (C_out, C_in, kh, kw); see the header for why this is safe. */
at::Tensor drop_time(const at::Tensor &w) {
  if (w.dim() != 5 || w.size(2) != 1) {
    throw std::runtime_error("VAE conv has a temporal kernel > 1; the image path assumes 1");
  }
  return w.squeeze(2);
}

at::Tensor optional_param(SafeFile &file, const std::string &key, at::Device device,
                          at::ScalarType dtype) {
  return file.has(key) ? param(file, key, device, dtype) : at::Tensor();
}

Conv load_conv(SafeFile &file, const std::string &prefix, at::Device device,
                 at::ScalarType dtype, bool drop_t) {
  Conv c;
  if (!file.has(prefix + ".weight")) return c;  // identity
  c.w = drop_t ? drop_time(param(file, prefix + ".weight", device, dtype))
               : param(file, prefix + ".weight", device, dtype);
  c.b = optional_param(file, prefix + ".bias", device, dtype);
  return c;
}

}  // namespace

/** RMS_norm gammas are stored (C,1,1[,1]) for the 5-D tensor; folding the t axis away
 *  moves the channel dim to 1, so the broadcastable 4-D shape is (1,C,1,1). */
at::Tensor load_gamma(SafeFile &file, const std::string &key, at::Device device,
                      at::ScalarType dtype) {
  return param(file, key, device, dtype).reshape({1, -1, 1, 1});
}

at::Tensor dup_up_shortcut(const at::Tensor &x, int64_t out_dim, int64_t factor_t) {
  constexpr int64_t fs = 2;
  const int64_t repeats = out_dim * factor_t * fs * fs / x.size(1);
  at::Tensor r = x.repeat_interleave(repeats, 1);
  at::Tensor v = r.reshape({x.size(0), out_dim, factor_t, fs, fs, x.size(2), x.size(3)});
  at::Tensor sel = v.select(2, factor_t - 1);  // first_chunk: keep the last frame only
  return sel.permute({0, 1, 4, 2, 5, 3}).reshape({x.size(0), out_dim, x.size(2) * fs, x.size(3) * fs});
}

VAE::VAE(const VAEConfig &config, at::Device device, SafeFile &weights)
    : config_(config), device_(device), dtype_(at::kBFloat16) {
  dims_.clear();
  dims_.push_back(config.dec_dim * config.dim_mult.back());
  for (auto it = config.dim_mult.rbegin(); it != config.dim_mult.rend(); ++it) {
    dims_.push_back(config.dec_dim * *it);
  }

  conv2_ = load_conv(weights, "conv2", device_, dtype_, /*drop_t=*/true);
  conv1_ = load_conv(weights, "decoder.conv1", device_, dtype_, /*drop_t=*/true);
  head_conv_ = load_conv(weights, "decoder.head.2", device_, dtype_, /*drop_t=*/true);
  head_gamma_ = load_gamma(weights, "decoder.head.0.gamma", device_, dtype_);
  // AttentionBlock uses plain Conv2d 1x1 layers (vae.py:184-212): 4-D weights, nothing
  // to drop. Everything else in the decoder is CausalConv3d with kt=1 (5-D).
  attn_gamma_ = load_gamma(weights, "decoder.middle.1.norm.gamma", device_, dtype_);
  attn_qkv_ = load_conv(weights, "decoder.middle.1.to_qkv", device_, dtype_, /*drop_t=*/false);
  attn_proj_ = load_conv(weights, "decoder.middle.1.proj", device_, dtype_, /*drop_t=*/false);

  const int top = dims_[0];
  for (int i = 0; i < 2; i++) {
    const std::string p = "decoder.middle." + std::to_string(i * 2);
    middle_[i].g0 = load_gamma(weights, p + ".residual.0.gamma", device_, dtype_);
    middle_[i].g3 = load_gamma(weights, p + ".residual.3.gamma", device_, dtype_);
    middle_[i].c2 = load_conv(weights, p + ".residual.2", device_, dtype_, true);
    middle_[i].c6 = load_conv(weights, p + ".residual.6", device_, dtype_, true);
    middle_[i].shortcut = load_conv(weights, p + ".shortcut", device_, dtype_, true);
  }

  const size_t groups = config.dim_mult.size();
  up_.resize(groups);
  for (size_t i = 0; i < groups; i++) {
    const int in_dim = dims_[i], out_dim = dims_[i + 1];
    UpGroup &g = up_[i];
    g.in_dim = in_dim;
    g.out_dim = out_dim;
    g.up = i + 1 < groups;
    g.factor_t = (g.up && i < config.temporal_upsample.size() && config.temporal_upsample[i]) ? 2 : 1;

    for (int j = 0; j < config.num_res_blocks + 1; j++) {
      const std::string p = "decoder.upsamples." + std::to_string(i) + ".upsamples." +
                            std::to_string(j);
      ResBlock rb;
      rb.g0 = load_gamma(weights, p + ".residual.0.gamma", device_, dtype_);
      rb.g3 = load_gamma(weights, p + ".residual.3.gamma", device_, dtype_);
      rb.c2 = load_conv(weights, p + ".residual.2", device_, dtype_, true);
      rb.c6 = load_conv(weights, p + ".residual.6", device_, dtype_, true);
      rb.shortcut = load_conv(weights, p + ".shortcut", device_, dtype_, true);
      g.blocks.push_back(std::move(rb));
    }
    if (g.up) g.resample = load_conv(weights, "decoder.upsamples." + std::to_string(i) +
                                           ".upsamples." + std::to_string(config.num_res_blocks + 1) +
                                           ".resample.1", device_, dtype_, /*drop_t=*/false);
  }
}

at::Tensor VAE::conv(const Conv &c, const at::Tensor &x, int pad) const {
  if (!c.w.defined()) return x;
  const std::optional<at::Tensor> bias = c.b.defined() ? std::optional<at::Tensor>(c.b) : std::nullopt;
  return at::conv2d(x, c.w, bias, /*stride=*/1, pad);
}

at::Tensor VAE::res_block(const ResBlock &b, const at::Tensor &x) const {
  // residual = RMS_norm, SiLU, conv3x3, RMS_norm, SiLU, Dropout(0), conv3x3
  at::Tensor h = vae_rms_norm(x, b.g0, static_cast<double>(b.g0.numel()));
  h = at::silu(h);
  h = conv(b.c2, h, 1);
  h = vae_rms_norm(h, b.g3, static_cast<double>(b.g3.numel()));
  h = at::silu(h);
  h = conv(b.c6, h, 1);
  return h + conv(b.shortcut, x, 0);
}

at::Tensor VAE::attention(const at::Tensor &x) const {
  const int64_t b = x.size(0), c = x.size(1), h = x.size(2), w = x.size(3);
  at::Tensor n = vae_rms_norm(x, attn_gamma_, static_cast<double>(attn_gamma_.numel()));
  at::Tensor qkv = conv(attn_qkv_, n, 0);
  // pytorch_attention (model.py:306-319): one head over the whole channel dim.
  auto head = [&](int64_t off) {
    return qkv.narrow(1, off, c).reshape({b, 1, c, h * w}).transpose(2, 3);
  };
  at::Tensor out = at::scaled_dot_product_attention(head(0), head(c), head(2 * c),
                                                    std::nullopt, 0.0, false);
  out = out.transpose(2, 3).reshape({b, c, h, w});
  return conv(attn_proj_, out, 0) + x;
}

at::Tensor VAE::decode(const at::Tensor &z) const {
  at::Tensor x = z.to(device_).to(dtype_);
  x = conv(conv2_, x, 0);
  x = conv(conv1_, x, 1);
  x = res_block(middle_[0], x);
  x = attention(x);
  x = res_block(middle_[1], x);

  for (const UpGroup &g : up_) {
    at::Tensor main = x;
    for (const ResBlock &rb : g.blocks) main = res_block(rb, main);

    if (g.up) {
      // Resample's main path under feat_cache=None (vae2_2.py:101): nearest-exact 2x by
      // OUTPUT SIZE (the third slot is scale_factors, not the output grid), then the 3x3.
      main = at::_upsample_nearest_exact2d(main, at::IntArrayRef{main.size(2) * 2, main.size(3) * 2},
                                           std::nullopt);
      main = conv(g.resample, main, 1);
    }

    // DupUp3D's shortcut (vae2_2.py:288-327). factor = factor_t * factor_s^2 channels are
    // scattered into the upsampled grid; first_chunk keeps the last temporal frame.
    if (g.up) main = main + dup_up_shortcut(x, g.out_dim, g.factor_t);
    x = main;
  }

  x = vae_rms_norm(x, head_gamma_, static_cast<double>(head_gamma_.numel()));
  x = at::silu(x);
  return conv(head_conv_, x, 1);
}

}  // namespace draw
