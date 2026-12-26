// Ported from ComfyUI comfy/ldm/wan/vae2_2.py + comfy/ldm/wan/vae.py (GPL-3.0).
#include "vae.h"

#include <algorithm>
#include <stdexcept>

#include "ops.h"

namespace draw {
namespace {

at::Tensor param(SafeFile &file, const std::string &key, at::Device device, at::ScalarType dtype) {
  if (!file.has(key)) throw std::runtime_error("VAE checkpoint is missing " + key);
  return file.load(key).to(device).to(dtype);
}

at::Tensor optional_param(SafeFile &file, const std::string &key, at::Device device,
                          at::ScalarType dtype) {
  return file.has(key) ? param(file, key, device, dtype) : at::Tensor();
}

Conv load_conv(SafeFile &file, const std::string &prefix, at::Device device,
               at::ScalarType dtype) {
  Conv c;
  if (!file.has(prefix + ".weight")) return c;  // identity
  c.w = param(file, prefix + ".weight", device, dtype);
  c.b = optional_param(file, prefix + ".bias", device, dtype);
  return c;
}

// strip_apply's block budget (vae2_2.py:121): blocks whose activations cross it are
// computed in row strips, which changes the cudnn conv problems and therefore the bits.
constexpr int64_t kStripElems = int64_t{1} << 24;

int64_t strip_count(int64_t numel, int64_t scale) {
  return (numel * scale * scale + kStripElems - 1) / kStripElems;
}

void emit(const StageSink &sink, const std::string &name, const at::Tensor &t) {
  if (sink) sink(name, t);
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

  // The decoder's CausalConv3d ops run 5-D with the checkpoint's kt=1 weights (the
  // causal_zero fast path slices nothing); only the AttentionBlock/Resample Conv2d
  // layers are 4-D in python too.
  conv2_ = load_conv(weights, "conv2", device_, dtype_);
  conv1_ = load_conv(weights, "decoder.conv1", device_, dtype_);
  head_conv_ = load_conv(weights, "decoder.head.2", device_, dtype_);
  head_gamma_ = load_gamma(weights, "decoder.head.0.gamma", device_, dtype_);
  // AttentionBlock uses plain Conv2d 1x1 layers (vae.py:184-212): 4-D weights, nothing
  // to drop. Everything else in the decoder is CausalConv3d with kt=1 (5-D).
  attn_gamma_ = load_gamma(weights, "decoder.middle.1.norm.gamma", device_, dtype_);
  attn_qkv_ = load_conv(weights, "decoder.middle.1.to_qkv", device_, dtype_);
  attn_proj_ = load_conv(weights, "decoder.middle.1.proj", device_, dtype_);

  const int top = dims_[0];
  for (int i = 0; i < 2; i++) {
    const std::string p = "decoder.middle." + std::to_string(i * 2);
    middle_[i].g0 = load_gamma(weights, p + ".residual.0.gamma", device_, dtype_);
    middle_[i].g3 = load_gamma(weights, p + ".residual.3.gamma", device_, dtype_);
    middle_[i].c2 = load_conv(weights, p + ".residual.2", device_, dtype_);
    middle_[i].c6 = load_conv(weights, p + ".residual.6", device_, dtype_);
    middle_[i].shortcut = load_conv(weights, p + ".shortcut", device_, dtype_);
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
      rb.c2 = load_conv(weights, p + ".residual.2", device_, dtype_);
      rb.c6 = load_conv(weights, p + ".residual.6", device_, dtype_);
      rb.shortcut = load_conv(weights, p + ".shortcut", device_, dtype_);
      g.blocks.push_back(std::move(rb));
    }
    if (g.up) g.resample = load_conv(weights, "decoder.upsamples." + std::to_string(i) +
                                           ".upsamples." + std::to_string(config.num_res_blocks + 1) +
                                           ".resample.1", device_, dtype_);
  }

  // Encoder3d (vae2_2.py:422-478): conv1 -> dim_mult groups of Down_ResidualBlock ->
  // middle (ResBlock, AttentionBlock, ResBlock) -> head. Group i downsamples spatially
  // unless it is the last (vae2_2.py:464) and temporally per temperal_downsample.
  enc_conv1_ = load_conv(weights, "encoder.conv1", device_, dtype_);
  mu_conv_ = load_conv(weights, "conv1", device_, dtype_);
  enc_head_conv_ = load_conv(weights, "encoder.head.2", device_, dtype_);
  enc_head_gamma_ = load_gamma(weights, "encoder.head.0.gamma", device_, dtype_);
  enc_attn_gamma_ = load_gamma(weights, "encoder.middle.1.norm.gamma", device_, dtype_);
  enc_attn_qkv_ = load_conv(weights, "encoder.middle.1.to_qkv", device_, dtype_);
  enc_attn_proj_ = load_conv(weights, "encoder.middle.1.proj", device_, dtype_);
  for (int i = 0; i < 2; i++) {
    const std::string p = "encoder.middle." + std::to_string(i * 2);
    enc_middle_[i].g0 = load_gamma(weights, p + ".residual.0.gamma", device_, dtype_);
    enc_middle_[i].g3 = load_gamma(weights, p + ".residual.3.gamma", device_, dtype_);
    enc_middle_[i].c2 = load_conv(weights, p + ".residual.2", device_, dtype_);
    enc_middle_[i].c6 = load_conv(weights, p + ".residual.6", device_, dtype_);
    enc_middle_[i].shortcut = load_conv(weights, p + ".shortcut", device_, dtype_);
  }
  // dims = [dim*u for u in [1] + dim_mult] (vae2_2.py:445): 96, 96, 192, 384, 768, 768.
  std::vector<int> enc_dims;
  enc_dims.push_back(config.enc_dim);
  for (int m : config.dim_mult) enc_dims.push_back(config.enc_dim * m);
  down_.resize(groups);
  for (size_t i = 0; i < groups; i++) {
    DownGroup &g = down_[i];
    g.in_dim = enc_dims[i];
    g.out_dim = enc_dims[i + 1];
    const bool down_flag = i + 1 < groups;  // down_flag = i != len(dim_mult) - 1
    g.factor_t = (i < config.temporal_downsample.size() && config.temporal_downsample[i]) ? 2 : 1;
    for (int j = 0; j < config.num_res_blocks; j++) {
      const std::string p = "encoder.downsamples." + std::to_string(i) + ".downsamples." +
                            std::to_string(j);
      ResBlock rb;
      rb.g0 = load_gamma(weights, p + ".residual.0.gamma", device_, dtype_);
      rb.g3 = load_gamma(weights, p + ".residual.3.gamma", device_, dtype_);
      rb.c2 = load_conv(weights, p + ".residual.2", device_, dtype_);
      rb.c6 = load_conv(weights, p + ".residual.6", device_, dtype_);
      rb.shortcut = load_conv(weights, p + ".shortcut", device_, dtype_);
      g.blocks.push_back(std::move(rb));
    }
    if (down_flag) {
      g.resample = load_conv(weights, "encoder.downsamples." + std::to_string(i) +
                                        ".downsamples." + std::to_string(config.num_res_blocks) +
                                        ".resample.1", device_, dtype_);
    }
  }
}

at::Tensor VAE::conv(const Conv &c, const at::Tensor &x, int pad) const {
  if (!c.w.defined()) return x;
  const std::optional<at::Tensor> bias = c.b.defined() ? std::optional<at::Tensor>(c.b) : std::nullopt;
  return at::conv2d(x, c.w, bias, /*stride=*/1, pad);
}

at::Tensor VAE::dec_conv(const Conv &c, const at::Tensor &x, int64_t pad) const {
  // CausalConv3d's causal_zero fast path (ops.py:613-622, vae.py:31-34): the weight is
  // sliced to the input's temporal size (kt=1 already here), temporal pad is 0, and the
  // call is F.conv3d with only the spatial padding.
  if (!c.w.defined()) return x;
  const std::optional<at::Tensor> bias = c.b.defined() ? std::optional<at::Tensor>(c.b) : std::nullopt;
  return at::conv3d(x, c.w, bias, /*stride=*/1, {0, pad, pad});
}

at::Tensor VAE::dec_res_chain(const ResBlock &b, const at::Tensor &x, const std::string &p,
                              const StageSink &sink) const {
  // ResidualBlock.forward's fn (vae2_2.py:174): self.residual(s).add_(self.shortcut(s)),
  // with the residual Sequential and the shortcut both hooked around the strip window.
  const auto g5 = [](const at::Tensor &g) { return g.reshape({1, g.numel(), 1, 1, 1}); };
  emit(sink, "in:" + p + ".residual", x);
  at::Tensor h = x;
  emit(sink, "in:" + p + ".residual.0", h);
  h = vae_rms_norm(h, g5(b.g0), static_cast<double>(b.g0.numel()));
  emit(sink, p + ".residual.0", h);
  emit(sink, "in:" + p + ".residual.1", h);
  h = at::silu(h);
  emit(sink, p + ".residual.1", h);
  emit(sink, "in:" + p + ".residual.2", h);
  h = dec_conv(b.c2, h, 1);
  emit(sink, p + ".residual.2", h);
  emit(sink, "in:" + p + ".residual.3", h);
  h = vae_rms_norm(h, g5(b.g3), static_cast<double>(b.g3.numel()));
  emit(sink, p + ".residual.3", h);
  emit(sink, "in:" + p + ".residual.4", h);
  h = at::silu(h);
  emit(sink, p + ".residual.4", h);
  // residual.5 is Dropout(0): eval-mode identity, hooked like any module.
  emit(sink, "in:" + p + ".residual.5", h);
  emit(sink, p + ".residual.5", h);
  emit(sink, "in:" + p + ".residual.6", h);
  h = dec_conv(b.c6, h, 1);
  emit(sink, p + ".residual.6", h);
  emit(sink, p + ".residual", h);
  emit(sink, "in:" + p + ".shortcut", x);
  at::Tensor sc = x;
  if (b.shortcut.w.defined()) {
    sc = dec_conv(b.shortcut, x, 0);
  }
  emit(sink, p + ".shortcut", sc);
  h.add_(sc);
  return h;
}

at::Tensor VAE::dec_res_block(const ResBlock &b, const at::Tensor &x, const std::string &p,
                              const StageSink &sink) const {
  // strip_apply(fn, x, halo=2) (vae2_2.py:174): n>1 computes the block in row strips whose
  // 2 halo rows keep both 3x3 convs exact; the strip outputs are reassembled into the
  // fresh `out` tensor via copy_.
  emit(sink, "in:" + p, x);
  const int64_t n = strip_count(x.numel(), 1);
  at::Tensor out;
  if (n <= 1) {
    out = dec_res_chain(b, x, p, sink);
  } else {
    const int64_t size = x.size(3);
    const int64_t step = (size + n - 1) / n;
    for (int64_t a = 0; a < size; a += step) {
      const int64_t e = std::min(size, a + step);
      const int64_t lo = std::max<int64_t>(0, a - 2);
      at::Tensor y = dec_res_chain(b, x.narrow(3, lo, std::min(size, e + 2) - lo), p, sink);
      y = y.narrow(3, a - lo, e - a);
      if (!out.defined()) {
        out = y.new_empty({y.size(0), y.size(1), y.size(2), size, y.size(4)});
      }
      out.narrow(3, a, e - a).copy_(y);
    }
  }
  emit(sink, p, out);
  return out;
}

at::Tensor VAE::dec_resample_chain(const UpGroup &g, const at::Tensor &r4, const std::string &p,
                                   const StageSink &sink) const {
  // p is the resample Sequential's name (e.g. …upsamples.3.resample); children are .0/.1:
  // nearest-exact 2x by OUTPUT SIZE, then 3x3 pad 1.
  emit(sink, "in:" + p + ".0", r4);
  at::Tensor u = at::_upsample_nearest_exact2d(r4, at::IntArrayRef{r4.size(2) * 2, r4.size(3) * 2},
                                               std::nullopt);
  emit(sink, p + ".0", u);
  emit(sink, "in:" + p + ".1", u);
  at::Tensor y = conv(g.resample, u, 1);
  emit(sink, p + ".1", y);
  return y;
}

at::Tensor VAE::dec_resample(const UpGroup &g, const at::Tensor &x, const std::string &p,
                             const StageSink &sink) const {
  // Resample.forward under feat_cache=None (vae2_2.py:98-104): fold t into the batch and
  // strip_apply(self.resample, x, scale=2) with a 1-row halo.
  emit(sink, "in:" + p, x);
  const int64_t t = x.size(2);
  at::Tensor r = x.reshape({x.size(0) * t, x.size(1), x.size(3), x.size(4)});
  const std::string sq = p + ".resample";
  const int64_t n = strip_count(r.numel(), 2);
  at::Tensor out;
  if (n <= 1) {
    emit(sink, "in:" + sq, r);
    out = dec_resample_chain(g, r, sq, sink);
    emit(sink, sq, out);
  } else {
    const int64_t size = r.size(2);
    const int64_t step = (size + n - 1) / n;
    for (int64_t a = 0; a < size; a += step) {
      const int64_t e = std::min(size, a + step);
      const int64_t lo = std::max<int64_t>(0, a - 1);
      at::Tensor win = r.narrow(2, lo, std::min(size, e + 1) - lo);
      emit(sink, "in:" + sq, win);
      at::Tensor y = dec_resample_chain(g, win, sq, sink);
      emit(sink, sq, y);
      y = y.narrow(2, (a - lo) * 2, (e - a) * 2);
      if (!out.defined()) {
        out = y.new_empty({y.size(0), y.size(1), size * 2, y.size(3)});
      }
      out.narrow(2, a * 2, (e - a) * 2).copy_(y);
    }
  }
  at::Tensor x5 = out.reshape({x.size(0), x.size(1), t, out.size(2), out.size(3)});
  emit(sink, p, x5);
  return x5;
}

void VAE::dec_dup_up(const UpGroup &g, const at::Tensor &x, const at::Tensor &main,
                     const std::string &p, const StageSink &sink) const {
  // The shortcut half of Up_ResidualBlock.forward (vae2_2.py:413-415): strip_apply over
  // the GROUP INPUT (halo=0, scale = factor_s) added in place into the upsampled main.
  // out=x_main makes the loop always run, even at n <= 1.
  const int64_t n = strip_count(x.numel(), 2);
  const int64_t size = x.size(3);
  const int64_t step = (size + n - 1) / n;
  for (int64_t a = 0; a < size; a += step) {
    const int64_t e = std::min(size, a + step);
    at::Tensor win = x.narrow(3, a, e - a);
    emit(sink, "in:" + p, win);
    at::Tensor y = dup_up_shortcut(win.squeeze(2), g.out_dim, g.factor_t).unsqueeze(2);
    emit(sink, p, y);
    main.narrow(3, a * 2, (e - a) * 2).add_(y);
  }
}

at::Tensor VAE::dec_attention(const at::Tensor &x5, const std::string &p,
                              const StageSink &sink) const {
  // AttentionBlock.forward (vae.py:199-212): fold t into the batch, RMS_norm, conv2d qkv,
  // the single-head SDPA (pytorch_attention forces contiguous q/k/v, vae.py:207 via
  // model.py:306-310), conv2d proj, add the identity.
  emit(sink, "in:" + p, x5);
  const int64_t t = x5.size(2);
  at::Tensor x = x5.reshape({x5.size(0) * t, x5.size(1), x5.size(3), x5.size(4)});
  const at::Tensor identity = x;
  emit(sink, "in:" + p + ".norm", x);
  x = vae_rms_norm(x, attn_gamma_, static_cast<double>(attn_gamma_.numel()));
  emit(sink, p + ".norm", x);
  emit(sink, "in:" + p + ".to_qkv", x);
  at::Tensor qkv = conv(attn_qkv_, x, 0);
  emit(sink, p + ".to_qkv", qkv);
  const int64_t b = x.size(0), c = x.size(1), hh = x.size(2), w = x.size(3);
  auto head = [&](int64_t off) {
    return qkv.narrow(1, off, c).reshape({b, 1, c, hh * w}).transpose(2, 3).contiguous();
  };
  at::Tensor out = at::scaled_dot_product_attention(head(0), head(c), head(2 * c),
                                                    std::nullopt, 0.0, false);
  out = out.transpose(2, 3).reshape({b, c, hh, w});
  emit(sink, "in:" + p + ".proj", out);
  out = conv(attn_proj_, out, 0);
  emit(sink, p + ".proj", out);
  out = (out + identity).reshape({x5.size(0), x5.size(1), t, hh, w});
  emit(sink, p, out);
  return out;
}

at::Tensor VAE::dec_up_group(const UpGroup &g, const at::Tensor &x, const std::string &p,
                             const StageSink &sink) const {
  // Up_ResidualBlock.forward (vae2_2.py:409-419): main path through the child blocks and
  // resample, then the DupUp shortcut strip-added into the main result.
  emit(sink, "in:" + p, x);
  at::Tensor main = x;
  for (size_t j = 0; j < g.blocks.size(); j++) {
    main = dec_res_block(g.blocks[j], main, p + ".upsamples." + std::to_string(j), sink);
  }
  if (g.up) {
    main = dec_resample(g, main, p + ".upsamples." + std::to_string(g.blocks.size()), sink);
    dec_dup_up(g, x, main, p + ".avg_shortcut", sink);
  }
  emit(sink, p, main);
  return main;
}

at::Tensor VAE::decode(const at::Tensor &z) const { return decode(z, {}); }

at::Tensor VAE::decode(const at::Tensor &z, const StageSink &sink) const {
  at::Tensor x = z.to(device_).to(dtype_);
  emit(sink, "z", x);
  x = x.unsqueeze(2);  // (B, z_dim, 1, h, w)
  emit(sink, "in:conv2", x);
  x = dec_conv(conv2_, x, 0);
  emit(sink, "conv2", x);
  emit(sink, "in:decoder", x);
  emit(sink, "in:decoder.conv1", x);
  x = dec_conv(conv1_, x, 1);
  emit(sink, "decoder.conv1", x);
  x = dec_res_block(middle_[0], x, "decoder.middle.0", sink);
  x = dec_attention(x, "decoder.middle.1", sink);
  x = dec_res_block(middle_[1], x, "decoder.middle.2", sink);
  for (size_t i = 0; i < up_.size(); i++) {
    x = dec_up_group(up_[i], x, "decoder.upsamples." + std::to_string(i), sink);
  }
  emit(sink, "in:decoder.head.0", x);
  // head_gamma_ is stored (1, C, 1, 1) for the 4-D attention path; the 5-D broadcast must
  // keep C on dim 1 or the right-aligned (1, 1, C, 1, 1) form silently expands the result
  // to (1, C, C, H, W).
  x = vae_rms_norm(x, head_gamma_.reshape({1, head_gamma_.numel(), 1, 1, 1}),
                   static_cast<double>(head_gamma_.numel()));
  emit(sink, "decoder.head.0", x);
  emit(sink, "in:decoder.head.1", x);
  x = at::silu(x);
  emit(sink, "decoder.head.1", x);
  emit(sink, "in:decoder.head.2", x);
  x = dec_conv(head_conv_, x, 1);
  emit(sink, "decoder.head.2", x);
  emit(sink, "decoder", x);
  return x.squeeze(2);
}

at::Tensor VAE::avg_down(const at::Tensor &x, int64_t out_dim, int64_t factor_t,
                         int64_t factor_s) const {
  // AvgDown3D.forward (vae2_2.py:253-274): zero-pad the temporal axis in FRONT, then the
  // channel-pooled block mean. With in_dim*factor == out_dim*group_size the channel count
  // never actually changes: factor_t*factor_s^2 blocks of in_dim channels average out.
  const int64_t pad_t = (factor_t - x.size(2) % factor_t) % factor_t;
  at::Tensor p = at::constant_pad_nd(x, {0, 0, 0, 0, pad_t, 0}, 0.0);
  const int64_t b = p.size(0), c = p.size(1), t = p.size(2), h = p.size(3), w = p.size(4);
  p = p.view({b, c, t / factor_t, factor_t, h / factor_s, factor_s, w / factor_s, factor_s});
  p = p.permute({0, 1, 3, 5, 7, 2, 4, 6}).contiguous();
  p = p.view({b, c * factor_t * factor_s * factor_s, t / factor_t, h / factor_s, w / factor_s});
  p = p.view({b, out_dim, -1, t / factor_t, h / factor_s, w / factor_s});
  return p.mean(2);
}

at::Tensor VAE::enc_res_block(const ResBlock &b, const at::Tensor &x) const {
  // The decoder's ResidualBlock with the temporal axis in play: every conv is conv3d
  // (kt = 1, causal pad 0), gammas broadcast (1, C, 1, 1, 1).
  const auto g5 = [](const at::Tensor &g) { return g.reshape({1, g.numel(), 1, 1, 1}); };
  at::Tensor h = vae_rms_norm(x, g5(b.g0), static_cast<double>(b.g0.numel()));
  h = at::silu(h);
  h = at::conv3d(h, b.c2.w, b.c2.b.defined() ? std::optional<at::Tensor>(b.c2.b) : std::nullopt,
                 /*stride=*/1, /*padding=*/{0, 1, 1});
  h = vae_rms_norm(h, g5(b.g3), static_cast<double>(b.g3.numel()));
  h = at::silu(h);
  h = at::conv3d(h, b.c6.w, b.c6.b.defined() ? std::optional<at::Tensor>(b.c6.b) : std::nullopt,
                 1, {0, 1, 1});
  at::Tensor sc = x;
  if (b.shortcut.w.defined()) {
    sc = at::conv3d(x, b.shortcut.w,
                    b.shortcut.b.defined() ? std::optional<at::Tensor>(b.shortcut.b) : std::nullopt,
                    1, {0, 0, 0});
  }
  return h + sc;
}

at::Tensor VAE::enc_attention(const at::Tensor &x) const {
  // AttentionBlock (vae.py:191-210) with the temporal axis at 1: fold it into the batch,
  // then the same single-head SDPA the decoder runs.
  const int64_t t = x.size(2);
  at::Tensor h = x.reshape({x.size(0) * t, x.size(1), x.size(3), x.size(4)});
  const int64_t b = h.size(0), c = h.size(1), hh = h.size(2), w = h.size(3);
  h = vae_rms_norm(h, enc_attn_gamma_, static_cast<double>(enc_attn_gamma_.numel()));
  at::Tensor qkv = at::conv2d(h, enc_attn_qkv_.w,
                              enc_attn_qkv_.b.defined() ? std::optional<at::Tensor>(enc_attn_qkv_.b)
                                                        : std::nullopt,
                              1, at::IntArrayRef{0});
  auto head = [&](int64_t off) {
    // pytorch_attention (model.py:306-310) maps q/k/v to (B,1,C,hw).transpose(2,3)
    // then .contiguous(); the SDPA math kernel (the only one for head_dim 768) picks
    // its reduction order from the input strides, so the view form silences different
    // bits than ComfyUI.
    return qkv.narrow(1, off, c).reshape({b, 1, c, hh * w}).transpose(2, 3).contiguous();
  };
  at::Tensor out = at::scaled_dot_product_attention(head(0), head(c), head(2 * c), std::nullopt,
                                                    0.0, false);
  out = out.transpose(2, 3).reshape({b, c, hh, w});
  out = at::conv2d(out, enc_attn_proj_.w,
                   enc_attn_proj_.b.defined() ? std::optional<at::Tensor>(enc_attn_proj_.b)
                                              : std::nullopt,
                   1, at::IntArrayRef{0});
  return out.view({x.size(0), c, t, hh, w}) + x;
}

at::Tensor VAE::encode(const at::Tensor &image) const {
  // WanVAE.encode's z.ndim == 4 branch (vae2_2.py:713-716) with patch_size 1: the image
  // grows a temporal axis, encoder -> conv1, then the mean half of the 2*z_dim split.
  at::Tensor x = image.to(device_).to(dtype_);
  x = x.unsqueeze(2);  // (B, C, 1, H, W)
  const auto conv3 = [&](const Conv &c, const at::Tensor &t, int64_t pt, int64_t ph) {
    return at::conv3d(t, c.w, c.b.defined() ? std::optional<at::Tensor>(c.b) : std::nullopt, 1,
                      {0, pt, ph});
  };
  x = conv3(enc_conv1_, x, 1, 1);  // causal conv3x3 pad (0,1,1)

  for (const DownGroup &g : down_) {
    // Down_ResidualBlock.forward (vae2_2.py:369-374): main path, then the averaged shortcut.
    at::Tensor main = x;
    for (const ResBlock &rb : g.blocks) main = enc_res_block(rb, main);
    if (g.resample.w.defined()) {
      // Resample downsample2d/3d (vae2_2.py:29-37): ZeroPad2d((0,1,0,1)) + Conv2d stride 2
      // over the folded (b t) batch; downsample3d's time_conv only runs with a feat cache.
      const int64_t t = main.size(2);
      at::Tensor r = main.reshape({main.size(0) * t, main.size(1), main.size(3), main.size(4)});
      r = at::constant_pad_nd(r, {0, 1, 0, 1}, 0.0);
      r = at::conv2d(r, g.resample.w,
                     g.resample.b.defined() ? std::optional<at::Tensor>(g.resample.b) : std::nullopt,
                     /*stride=*/2, at::IntArrayRef{0});
      main = r.view({main.size(0), main.size(1), t, r.size(2), r.size(3)});
    }
    x = main + avg_down(x, g.out_dim, g.factor_t, g.resample.w.defined() ? 2 : 1);
  }

  x = enc_res_block(enc_middle_[0], x);
  x = enc_attention(x);
  x = enc_res_block(enc_middle_[1], x);

  const auto g5 = [](const at::Tensor &g) { return g.reshape({1, g.numel(), 1, 1, 1}); };
  x = vae_rms_norm(x, g5(enc_head_gamma_), static_cast<double>(enc_head_gamma_.numel()));
  x = at::silu(x);
  x = conv3(enc_head_conv_, x, 1, 1);
  x = conv3(mu_conv_, x, 0, 0);           // WanVAE.conv1 (vae2_2.py:702)
  x = x.chunk(2, 1)[0].squeeze(2);        // the mean half
  return x;
}

}  // namespace draw
