// Ported from ComfyUI comfy/ldm/modules/diffusionmodules/model.py + comfy/ldm/models/
// autoencoder.py (GPL-3.0). Every call form follows the reference's fused fp16 path
// (forward_fused): channels_last tensors, the kitchen fused group-norm kernels, and the
// strip_rows row decomposition - each strip hands cudnn a smaller conv than the full
// image, which changes the reduction order and the bits. See AGENTS.md "FLUX.2 VAE".
#include "flux2_vae.h"

#include <algorithm>
#include <stdexcept>

#include "kitchen_gn.h"
#include "conv.h"
#include "upsample.h"
#include "norm.h"
#include "ops.h"
#include "sdpa_memeff.h"
#include "create.h"

namespace draw {
namespace {

constexpr int64_t kStripElems = int64_t{1} << 24;  // model.py:58 STRIP_ELEMS

struct Conv {  // NCHW fp16; an undefined weight means identity/absent
  at::Tensor w, b;
  int64_t out_channels() const { return w.size(0); }
};

struct Resnet {
  at::Tensor norm1_w, norm1_b, norm2_w, norm2_b;  // GroupNorm affine, fp16 [C]
  Conv conv1, conv2, nin_shortcut;                // nin_shortcut only when in != out
};

struct Attn {
  at::Tensor norm_w, norm_b;
  Conv q, k, v, proj;
};

struct UpLevel {
  std::vector<Resnet> blocks;  // num_res_blocks + 1
  Conv upsample;               // undefined on level 0
};

struct DownLevel {
  std::vector<Resnet> blocks;  // num_res_blocks
  Conv downsample;             // undefined on the last level
};

Conv load_conv(SafeFile &f, const std::string &prefix, at::Device device) {
  Conv c;
  if (!f.has(prefix + ".weight")) return c;
  c.w = f.load(prefix + ".weight").to(device).to(at::kHalf);
  if (f.has(prefix + ".bias")) c.b = f.load(prefix + ".bias").to(device).to(at::kHalf);
  return c;
}

Resnet load_resnet(SafeFile &f, const std::string &prefix, at::Device device) {
  Resnet r;
  r.norm1_w = f.load(prefix + ".norm1.weight").to(device).to(at::kHalf);
  r.norm1_b = f.load(prefix + ".norm1.bias").to(device).to(at::kHalf);
  r.norm2_w = f.load(prefix + ".norm2.weight").to(device).to(at::kHalf);
  r.norm2_b = f.load(prefix + ".norm2.bias").to(device).to(at::kHalf);
  r.conv1 = load_conv(f, prefix + ".conv1", device);
  r.conv2 = load_conv(f, prefix + ".conv2", device);
  r.nin_shortcut = load_conv(f, prefix + ".nin_shortcut", device);
  return r;
}

at::Tensor conv2d(const Conv &c, const at::Tensor &x, int64_t pad) {
  const std::optional<at::Tensor> bias =
      c.b.defined() ? std::optional<at::Tensor>(c.b) : std::nullopt;
  return draw::conv2d(x, c.w, bias, /*stride=*/1, at::IntArrayRef{pad, pad});
}

}  // namespace

class Flux2VAE::Impl {
 public:
  Impl(at::Device device, SafeFile &f) : device_(device) {
    // Decoder (model.py:838-937) with ddconfig from sd.py's default branch plus the
    // bn.running_mean overrides: ch 128, ch_mult [1, 2, 4, 4], num_res_blocks 2, z 32,
    // GroupNorm 32 @ eps 1e-6 (model.py:54).
    // The file keeps the SD checkpoint names; sd.py prefix-replaces decoder.post_quant_conv.
    post_quant_ = load_conv(f, "decoder.post_quant_conv", device);
    bn_mean_ = f.load("bn.running_mean").to(device);
    bn_var_ = f.load("bn.running_var").to(device);
    conv_in_ = load_conv(f, "decoder.conv_in", device);
    mid_[0] = load_resnet(f, "decoder.mid.block_1", device);
    attn_.norm_w = f.load("decoder.mid.attn_1.norm.weight").to(device).to(at::kHalf);
    attn_.norm_b = f.load("decoder.mid.attn_1.norm.bias").to(device).to(at::kHalf);
    attn_.q = load_conv(f, "decoder.mid.attn_1.q", device);
    attn_.k = load_conv(f, "decoder.mid.attn_1.k", device);
    attn_.v = load_conv(f, "decoder.mid.attn_1.v", device);
    attn_.proj = load_conv(f, "decoder.mid.attn_1.proj_out", device);
    mid_[1] = load_resnet(f, "decoder.mid.block_2", device);
    // up levels are built reversed(range(num_resolutions)) then insert(0) - up[0] is the
    // finest level, and only i_level != 0 carries an Upsample.
    for (int i = 3; i >= 0; i--) {
      UpLevel level;
      const std::string base = "decoder.up." + std::to_string(i);
      for (int j = 0; j <= 2; j++) {
        level.blocks.push_back(load_resnet(f, base + ".block." + std::to_string(j), device));
      }
      if (i != 0) level.upsample = load_conv(f, base + ".upsample.conv", device);
      up_.push_back(std::move(level));
    }
    norm_out_w_ = f.load("decoder.norm_out.weight").to(device).to(at::kHalf);
    norm_out_b_ = f.load("decoder.norm_out.bias").to(device).to(at::kHalf);
    conv_out_ = load_conv(f, "decoder.conv_out", device);
    // Encoder (model.py:686-781): the same block family, 2 resnets per level, an
    // area-free Downsample on every level but the last, and a 2*z conv_out.
    quant_conv_ = load_conv(f, "encoder.quant_conv", device);
    enc_conv_in_ = load_conv(f, "encoder.conv_in", device);
    for (int i = 0; i < 4; i++) {
      DownLevel level;
      const std::string base = "encoder.down." + std::to_string(i);
      for (int j = 0; j < 2; j++) {
        level.blocks.push_back(load_resnet(f, base + ".block." + std::to_string(j), device));
      }
      if (i != 3) level.downsample = load_conv(f, base + ".downsample.conv", device);
      down_.push_back(std::move(level));
    }
    enc_mid_[0] = load_resnet(f, "encoder.mid.block_1", device);
    enc_attn_.norm_w = f.load("encoder.mid.attn_1.norm.weight").to(device).to(at::kHalf);
    enc_attn_.norm_b = f.load("encoder.mid.attn_1.norm.bias").to(device).to(at::kHalf);
    enc_attn_.q = load_conv(f, "encoder.mid.attn_1.q", device);
    enc_attn_.k = load_conv(f, "encoder.mid.attn_1.k", device);
    enc_attn_.v = load_conv(f, "encoder.mid.attn_1.v", device);
    enc_attn_.proj = load_conv(f, "encoder.mid.attn_1.proj_out", device);
    enc_mid_[1] = load_resnet(f, "encoder.mid.block_2", device);
    enc_norm_out_w_ = f.load("encoder.norm_out.weight").to(device).to(at::kHalf);
    enc_norm_out_b_ = f.load("encoder.norm_out.bias").to(device).to(at::kHalf);
    enc_conv_out_ = load_conv(f, "encoder.conv_out", device);
  }

  at::Tensor decode(const at::Tensor &latent, const Flux2StageSink &sink = nullptr) const {
    TORCH_CHECK(latent.dim() == 4 && latent.size(1) == 128, "flux2 latent is [B, 128, h, w]");
    TORCH_CHECK(latent.size(0) == 1, "forward_fused runs per-image (model.py:971)");
    // VAE.decode (sd.py:1442): samples .to(device, vae_dtype) - the whole decode is fp16.
    at::Tensor z = latent.to(device_, at::kHalf);
    const auto emit = [&sink](const std::string &name, const at::Tensor &t) {
      if (sink) sink(name, t);
    };
    emit("z16", z);
    // AutoencoderKL.decode's bn half (autoencoder.py:225-229): sqrt(var + eps), then the
    // two fp16 elementwise kernels z * s + m.
    at::Tensor s = at::sqrt(bn_var_.view({1, -1, 1, 1}).to(at::kHalf) + bn_eps_);
    at::Tensor m = bn_mean_.view({1, -1, 1, 1}).to(at::kHalf);
    z = z * s + m;
    // ... (c pi pj) i j -> ... c (i pi) (j pj) (autoencoder.py:230-235): the 2x2 unpatchify.
    const int64_t h = z.size(2), w = z.size(3);
    z = z.view({1, 32, 2, 2, h, w})
            .permute({0, 1, 4, 2, 5, 3})
            .contiguous()
            .view({1, 32, h * 2, w * 2});
    emit("postq_in", z);
    z = conv2d(post_quant_, z, 0);
    emit("postq", z);
    at::Tensor img = decoder_fused(z, emit).to(at::Device(at::kCPU)).to(at::kFloat);
    emit("pixels_bchw", img);
    return img;
  }

 private:
  /** strip_rows' fn body (model.py:127-132): (nearest 2x) -> fused GN+SiLU+pad -> conv
   *  over the padded strip window; zero_pad means the conv needs no padding of its own. */
  at::Tensor strip_fn(const Conv &conv, const at::Tensor &norm_w, const at::Tensor &norm_b,
                      int64_t groups, double eps, int64_t scale, const at::Tensor &stats,
                      const at::Tensor &rows, int64_t top, int64_t bottom) const {
    at::Tensor r = rows;
    if (scale > 1) {
      r = draw::up_nearest2d(r, at::IntArrayRef{r.size(2) * 2, r.size(3) * 2});
    }
    at::Tensor padded = kitchen_group_norm_silu_pad3d(
        r.unsqueeze(2), norm_w, norm_b, groups, eps, {1, 1, top, bottom, 0}, norm_w.defined(),
        /*zero_pad=*/true, stats);
    return conv2d(conv, padded.squeeze(2), 0);
  }

  /** strip_conv (model.py:119-132): whole-frame stats once, then strip_rows over the
   *  conv; `out`/`accumulate` is the reference's in-place write pattern. */
  at::Tensor strip_conv(const Conv &conv, const at::Tensor &x, const at::Tensor &norm_w,
                        const at::Tensor &norm_b, int64_t groups, double eps, int64_t scale,
                        at::Tensor *out, bool accumulate) const {
    at::Tensor stats;
    if (norm_w.defined()) {
      stats = kitchen_group_norm_stats3d(x.unsqueeze(2), groups, eps);
    }
    const int64_t size = x.size(2);
    const int64_t out_elems = x.size(0) * conv.out_channels() * x.size(2) * x.size(3) * scale * scale;
    const int64_t n_strips = (std::max(x.numel(), out_elems) + kStripElems - 1) / kStripElems;
    const int64_t step = (size + n_strips - 1) / n_strips;
    at::Tensor result = out ? *out : at::Tensor();
    for (int64_t a = 0; a < size; a += step) {
      const int64_t b = std::min(size, a + step);
      const int64_t lo = std::max<int64_t>(0, a - 1);
      const int64_t hi = std::min(size, b + 1);
      const int64_t top = lo == 0 ? 1 : 0;
      at::Tensor rows = strip_fn(conv, norm_w, norm_b, groups, eps, scale, stats,
                                 x.narrow(2, lo, hi - lo), top, hi == size ? 1 : 0);
      rows = rows.narrow(2, scale * (a - lo) + top - 1, scale * (b - a));
      if (!result.defined()) {
        result = draw::create_empty({rows.size(0), rows.size(1), size * scale, rows.size(3)},
                           rows.options(), at::MemoryFormat::ChannelsLast);
      }
      at::Tensor dst = result.narrow(2, scale * a, scale * (b - a));
      if (accumulate) {
        dst.add_(rows);
      } else {
        dst.copy_(rows);
      }
    }
    if (out) *out = result;
    return result;
  }

  /** ResnetBlock.forward's fused branch (model.py:349-356) for in == out: conv1's chain
   *  lands in the level's hidden buffer, conv2's chain accumulates onto x in place. The
   *  reference aliases the buffers inside x's own storage (interleaved_view / the shared
   *  buf); separate channels_last tensors hold the same values at the same strides, so
   *  every conv sees identical input. */
  at::Tensor res_block(const Resnet &r, const at::Tensor &x_in, at::Tensor *hidden) const {
    at::Tensor x = x_in.stride(1) == 1 ? x_in : x_in.contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor own;
    at::Tensor *dst = hidden ? hidden : &own;
    at::Tensor h = strip_conv(r.conv1, x, r.norm1_w, r.norm1_b, groups_, eps_, /*scale=*/1, dst,
                              /*accumulate=*/false);
    at::Tensor y = x;
    strip_conv(r.conv2, h, r.norm2_w, r.norm2_b, groups_, eps_, /*scale=*/1, &y,
               /*accumulate=*/true);
    return y;
  }

  /** halve_in_place (model.py:320-346) for in == 2*out: conv1's chain and the
   *  nin_shortcut land in separate buffers (the reference interleaves them inside x -
   *  same values, same strides); the held-row dance only orders writes around that
   *  aliasing, so each strip here writes its rows eagerly. */
  at::Tensor halve_in_place(const Resnet &r, const at::Tensor &x) const {
    const int64_t out_ch = r.conv1.out_channels();
    at::Tensor h = draw::create_empty({x.size(0), out_ch, x.size(2), x.size(3)}, x.options(),
                             at::MemoryFormat::ChannelsLast);
    at::Tensor out = draw::create_empty_like(h, at::MemoryFormat::ChannelsLast);
    const at::Tensor stats = kitchen_group_norm_stats3d(x.unsqueeze(2), groups_, eps_);
    const int64_t rows = x.size(2);
    const int64_t n_strips = (x.numel() + kStripElems - 1) / kStripElems;
    const int64_t step = (rows + n_strips - 1) / n_strips;
    for (int64_t a = 0; a < rows; a += step) {
      const int64_t b = std::min(rows, a + step);
      const int64_t lo = std::max<int64_t>(0, a - 1);
      const int64_t hi = std::min(rows, b + 1);
      at::Tensor padded = kitchen_group_norm_silu_pad3d(
          x.narrow(2, lo, hi - lo).unsqueeze(2), r.norm1_w, r.norm1_b, groups_, eps_,
          {1, 1, lo == 0 ? 1 : 0, hi == rows ? 1 : 0, 0}, /*silu=*/true, /*zero_pad=*/true, stats);
      at::Tensor h_rows = conv2d(r.conv1, padded.squeeze(2), 0);
      // nin_shortcut runs on the raw rows (1x1, no norm, no pad).
      at::Tensor out_rows = conv2d(r.nin_shortcut, x.narrow(2, a, b - a), 0);
      h.narrow(2, a, b - a).copy_(h_rows);
      out.narrow(2, a, b - a).copy_(out_rows);
    }
    strip_conv(r.conv2, h, r.norm2_w, r.norm2_b, groups_, eps_, /*scale=*/1, &out,
               /*accumulate=*/true);
    return out;
  }

  /** AttnBlock.forward (model.py:515-528) with the pytorch attention backend
   *  (model.py:452-460): the fused path reaches it with channels_last q/k/v, and the
   *  head views force contiguous (B,1,hw,C) tensors before the SDPA. */
  at::Tensor attn_block(const at::Tensor &x) const {
    at::Tensor h = norm_group_norm(x, groups_, attn_.norm_w, attn_.norm_b, eps_);
    at::Tensor q = conv2d(attn_.q, h, 0);
    at::Tensor k = conv2d(attn_.k, h, 0);
    at::Tensor v = conv2d(attn_.v, h, 0);
    const int64_t b = x.size(0), c = x.size(1), hh = x.size(2), ww = x.size(3);
    auto head = [&](const at::Tensor &t) {
      return t.view({b, 1, c, -1}).transpose(2, 3).contiguous();
    };
    // The census's mem_efficient gmem family (fp16, head_dim 512); the wrapper
    // owns the comfy.ops branch the local SdpPriority used to hold.
    at::Tensor o =
        draw::sdpa_memeff(head(q), head(k), head(v), std::nullopt, 0.0, false, std::nullopt,
                          false);
    o = o.transpose(2, 3).reshape({b, c, hh, ww});
    o = conv2d(attn_.proj, o, 0);
    return x + o;
  }

  /** forward_fused (model.py:941-967): conv_in, mid, the up levels, then the final
   *  strip_conv through norm_out + conv_out. */
  at::Tensor decoder_fused(const at::Tensor &z, const Flux2StageSink &sink) const {
    const auto emit = [&sink](const std::string &name, const at::Tensor &t) {
      if (sink) sink(name, t);
    };
    at::Tensor h = conv2d(conv_in_, z.contiguous(at::MemoryFormat::ChannelsLast), 1);
    emit("conv_in", h);
    h = res_block(mid_[0], h, nullptr);
    emit("mid0", h);
    h = attn_block(h);
    emit("attn", h);
    h = res_block(mid_[1], h, nullptr);
    emit("mid1", h);
    int level_index = 3;
    for (auto &level : up_) {
      at::Tensor hidden;
      at::Tensor x = h;
      emit("up" + std::to_string(level_index) + "_in", x);
      for (auto &block : level.blocks) {
        if (!hidden.defined()) {
          hidden = draw::create_empty({x.size(0), block.conv1.out_channels(), x.size(2), x.size(3)},
                             x.options(), at::MemoryFormat::ChannelsLast);
        }
        if (block.nin_shortcut.w.defined()) {
          TORCH_CHECK(x.size(0) == 1 && x.size(1) == 2 * block.conv1.out_channels() &&
                          x.is_contiguous(at::MemoryFormat::ChannelsLast),
                      "halve_in_place's precondition moved");
          x = halve_in_place(block, x);
        } else {
          x = res_block(block, x, &hidden);
        }
      }
      if (level.upsample.w.defined()) {
        at::Tensor up = draw::create_empty({x.size(0), x.size(1), x.size(2) * 2, x.size(3) * 2},
                                  x.options(), at::MemoryFormat::ChannelsLast);
        // Upsample.forward's fused branch (model.py:201-203): pad-only strips, no norm,
        // no SiLU - groups/eps fall back to (1, 0.0).
        x = strip_conv(level.upsample, x, at::Tensor(), at::Tensor(), 1, 0.0, /*scale=*/2, &up,
                       /*accumulate=*/false);
      }
      emit("up" + std::to_string(level_index) + "_out", x);
      level_index--;
      h = x;
    }
    h = strip_conv(conv_out_, h, norm_out_w_, norm_out_b_, groups_, eps_, /*scale=*/1, nullptr,
                   /*accumulate=*/false);
    emit("dec", h);
    return h;
  }

  /** ResnetBlock.forward's fused branch, third case (model.py:357-359) for in != out when
   *  the halves shortcut does not apply (the encoder's channel-growing blocks): conv1's
   *  chain in a fresh buffer, conv2's chain accumulated onto nin_shortcut(x). */
  at::Tensor res_block_shortcut(const Resnet &r, const at::Tensor &x_in) const {
    at::Tensor x = x_in.stride(1) == 1 ? x_in : x_in.contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor h = strip_conv(r.conv1, x, r.norm1_w, r.norm1_b, groups_, eps_, /*scale=*/1,
                              nullptr, /*accumulate=*/false);
    at::Tensor out = conv2d(r.nin_shortcut, x, 0);
    strip_conv(r.conv2, h, r.norm2_w, r.norm2_b, groups_, eps_, /*scale=*/1, &out,
               /*accumulate=*/true);
    return out;
  }

  /** Downsample.forward's fused branch (model.py:256-258) through strip_down
   *  (model.py:225-241): the stride-2 conv with its (0, 1, 0, 1) pad, in row strips whose
   *  fused pad-only kernel carries the bottom edge. Odd row tails truncate exactly like
   *  the reference (rows = H // 2). */
  at::Tensor strip_down(const Conv &conv, const at::Tensor &x) const {
    const int64_t rows = x.size(2) / 2;
    const int64_t n_strips = (x.numel() + kStripElems - 1) / kStripElems;
    const int64_t step = (rows + n_strips - 1) / n_strips;
    at::Tensor out;
    for (int64_t a = 0; a < rows; a += step) {
      const int64_t b = std::min(rows, a + step);
      const int64_t hi = std::min(x.size(2), 2 * b + 1);
      at::Tensor padded = kitchen_group_norm_silu_pad3d(
          x.narrow(2, 2 * a, hi - 2 * a).unsqueeze(2), at::Tensor(), at::Tensor(), 1, 0.0,
          {0, 1, 0, hi == x.size(2) ? 1 : 0, 0}, /*silu=*/false, /*zero_pad=*/true);
      at::Tensor y = draw::conv2d(padded.squeeze(2), conv.w,
                                  conv.b.defined() ? std::optional<at::Tensor>(conv.b) : std::nullopt,
                                  /*stride=*/2, at::IntArrayRef{0, 0});
      if (!out.defined()) {
        out = draw::create_empty({x.size(0), y.size(1), rows, y.size(3)}, y.options(),
                        at::MemoryFormat::ChannelsLast);
      }
      out.narrow(2, a, b - a).copy_(y);
    }
    return out;
  }

  /** Encoder.forward's fused path (model.py:783-837) for a single 2-D image. */
  at::Tensor encoder_fused(const at::Tensor &x) const {
    at::Tensor h = conv2d(enc_conv_in_, x.contiguous(at::MemoryFormat::ChannelsLast), 1);
    for (const auto &li : down_) {
      for (auto &block : li.blocks) {
        const int64_t in_ch = block.conv1.w.size(1), out_ch = block.conv1.out_channels();
        if (in_ch == out_ch) {
          h = res_block(block, h, nullptr);
        } else if (in_ch == 2 * out_ch) {
          TORCH_CHECK(h.size(0) == 1 && h.is_contiguous(at::MemoryFormat::ChannelsLast),
                      "halve_in_place's precondition moved");
          h = halve_in_place(block, h);
        } else {
          h = res_block_shortcut(block, h);
        }
      }
      if (li.downsample.w.defined()) {
        h = strip_down(li.downsample, h);
      }
    }
    h = res_block(enc_mid_[0], h, nullptr);
    h = attn_block2(h);
    h = res_block(enc_mid_[1], h, nullptr);
    return strip_conv(enc_conv_out_, h, enc_norm_out_w_, enc_norm_out_b_, groups_, eps_,
                      /*scale=*/1, nullptr, /*accumulate=*/false);
  }

  /** The encoder mid's AttentionBlock - identical to the decoder's, only the weights
   *  differ (model.py:515-528 dispatches both through the same class). */
  at::Tensor attn_block2(const at::Tensor &x) const {
    const Attn &attn = enc_attn_;
    at::Tensor h = norm_group_norm(x, groups_, attn.norm_w, attn.norm_b, eps_);
    at::Tensor q = conv2d(attn.q, h, 0);
    at::Tensor k = conv2d(attn.k, h, 0);
    at::Tensor v = conv2d(attn.v, h, 0);
    const int64_t b = x.size(0), c = x.size(1), hh = x.size(2), ww = x.size(3);
    auto head = [&](const at::Tensor &t) {
      return t.view({b, 1, c, -1}).transpose(2, 3).contiguous();
    };
    // The census's mem_efficient gmem family (fp16, head_dim 512); the wrapper
    // owns the comfy.ops branch the local SdpPriority used to hold.
    at::Tensor o =
        draw::sdpa_memeff(head(q), head(k), head(v), std::nullopt, 0.0, false, std::nullopt,
                          false);
    o = o.transpose(2, 3).reshape({b, c, hh, ww});
    o = conv2d(attn.proj, o, 0);
    return x + o;
  }

 public:
  at::Tensor encode(const at::Tensor &image) const {
    TORCH_CHECK(image.dim() == 4 && image.size(0) == 1 && image.size(3) == 3,
                "flux2 encode needs [1, H, W, 3] in [0, 1] on the CPU");
    // VAE.encode (sd.py:1564-1565): crop_input keeps the class default true for this
    // family (sd.py:549, never cleared by the flux2 dispatch), so vae_encode_crop_pixels
    // narrows H, W to /16 multiples around the center (offset = remainder / 2); then
    // HWC->CHW, process_input (*2 - 1, the SD branch default sd.py:539), and
    // .to(vae_dtype).to(device).
    at::Tensor px = image;
    const int64_t h0 = px.size(1), w0 = px.size(2);
    const int64_t h1 = h0 / 16 * 16, w1 = w0 / 16 * 16;
    if (h1 != h0) px = px.narrow(1, (h0 % 16) / 2, h1);
    if (w1 != w0) px = px.narrow(2, (w0 % 16) / 2, w1);
    at::Tensor x = (px.movedim(-1, 1) * 2.0 - 1.0).to(device_, at::kHalf);
    x = encoder_fused(x);
    // AutoencoderKL.encode (autoencoder.py:183-184): quant_conv, the gaussian mean half.
    x = conv2d(quant_conv_, x, 0);
    x = x.slice(1, 0, x.size(1) / 2);
    // ... c (i pi) (j pj) -> ... (c pi pj) i j (autoencoder.py:206-210): 2x2 patchify.
    const int64_t ph = x.size(2), pw = x.size(3);
    TORCH_CHECK(ph % 2 == 0 && pw % 2 == 0, "encode needs even spatial dims before patchify");
    x = x.view({1, 32, ph / 2, 2, pw / 2, 2})
            .permute({0, 1, 3, 5, 2, 4})
            .contiguous()
            .view({1, 128, ph / 2, pw / 2});
    // autoencoder.py:211-215: eval batch norm over the running stats, cast to z's dtype
    // (affine=false -> no weight/bias).
    x = norm_batch_norm_eval(x, bn_mean_.to(at::kHalf), bn_var_.to(at::kHalf), bn_eps_);
    return x.to(at::kFloat);
  }

  /** tiled_scale_multidim (comfy/utils.py:1197-1306) for the 2-D decode: 16x upscale,
   *  feather = 16 * overlap rows of linear ramp per edge, weighted accumulation and a
   *  final divide by the mask sum. All arithmetic on the CPU in fp32. */
  at::Tensor tiled_scale(const at::Tensor &samples, int64_t tile_h, int64_t tile_w,
                         int64_t overlap) const {
    at::Tensor s = samples.to(at::kCPU).to(at::kFloat);
    const int64_t sh = s.size(2), sw = s.size(3);
    at::Tensor output = draw::create_empty({1, 3, sh * 16, sw * 16}, s.options());
    auto decode_tile = [&](const at::Tensor &tile_in) {
      // decode_fn (sd.py:1329): the raw AutoencoderKL decode, fp32 on the CPU.
      return decode(tile_in);
    };
    if (sh <= tile_h && sw <= tile_w) {
      output.copy_(decode_tile(s));
      return output;
    }
    at::Tensor out = output.zero_();
    at::Tensor out_div = draw::create_zeros({1, 1, sh * 16, sw * 16}, s.options());
    std::vector<int64_t> ys, xs;
    for (int64_t v = 0; v < sh - overlap; v += tile_h - overlap) ys.push_back(v);
    for (int64_t v = 0; v < sw - overlap; v += tile_w - overlap) xs.push_back(v);
    const int64_t feather = 16 * overlap;  // round(get_scale(dim, overlap))
    for (int64_t y : ys) {
      for (int64_t x : xs) {
        const int64_t pos_y = std::max<int64_t>(0, std::min<int64_t>(sh - overlap, y));
        const int64_t pos_x = std::max<int64_t>(0, std::min<int64_t>(sw - overlap, x));
        const int64_t l_h = std::min(tile_h, sh - pos_y);
        const int64_t l_w = std::min(tile_w, sw - pos_x);
        at::Tensor ps = decode_tile(s.narrow(2, pos_y, l_h).narrow(3, pos_x, l_w));
        at::Tensor mask = draw::create_ones({1, 1, ps.size(2), ps.size(3)}, s.options());
        for (int64_t d = 2; d <= 3; d++) {
          if (feather >= mask.size(d)) continue;
          for (int64_t t = 0; t < feather; t++) {
            const double a = static_cast<double>(t + 1) / static_cast<double>(feather);
            mask.narrow(d, t, 1).mul_(a);
            mask.narrow(d, mask.size(d) - 1 - t, 1).mul_(a);
          }
        }
        const int64_t up_y = 16 * pos_y, up_x = 16 * pos_x;
        const int64_t l_o_h = std::min<int64_t>(ps.size(2), out.size(2) - up_y);
        const int64_t l_o_w = std::min<int64_t>(ps.size(3), out.size(3) - up_x);
        out.narrow(2, up_y, l_o_h).narrow(3, up_x, l_o_w).add_(ps * mask);
        out_div.narrow(2, up_y, l_o_h).narrow(3, up_x, l_o_w).add_(mask);
      }
    }
    out.div_(out_div);
    return out;
  }

  at::Tensor decode_tiled(const at::Tensor &latent) const {
    // decode_tiled_ (sd.py:1332-1338): the three pass shapes summed left to right and
    // divided by 3.0; process_output happens in the caller's chain.
    at::Tensor x = latent.to(device_, at::kHalf);
    at::Tensor out = tiled_scale(x, 128, 32, 16) + tiled_scale(x, 32, 128, 16) +
                     tiled_scale(x, 64, 64, 16);
    return out.div(3.0);
  }

  at::Device device_;
  Conv conv_in_, post_quant_, conv_out_;
  at::Tensor bn_mean_, bn_var_;  // fp32 checkpoint values, cast at use like cast_to
  Resnet mid_[2];
  Attn attn_;
  at::Tensor norm_out_w_, norm_out_b_;
  std::vector<UpLevel> up_;
  Conv quant_conv_, enc_conv_in_, enc_conv_out_;
  Resnet enc_mid_[2];
  Attn enc_attn_;
  at::Tensor enc_norm_out_w_, enc_norm_out_b_;
  std::vector<DownLevel> down_;
  double eps_ = 1e-6;     // Normalize's GroupNorm eps (model.py:54)
  double bn_eps_ = 1e-4;  // autoencoder.py:172
  int64_t groups_ = 32;
};

Flux2VAE::Flux2VAE(at::Device device, SafeFile &weights)
    : impl_(std::make_unique<Impl>(device, weights)) {}
Flux2VAE::~Flux2VAE() = default;
at::Tensor Flux2VAE::decode(const at::Tensor &latent) const { return impl_->decode(latent); }
at::Tensor Flux2VAE::decode(const at::Tensor &latent, const Flux2StageSink &sink) const {
  return impl_->decode(latent, sink);
}
at::Tensor Flux2VAE::encode(const at::Tensor &image) const { return impl_->encode(image); }
at::Tensor Flux2VAE::decode_tiled(const at::Tensor &latent) const {
  return impl_->decode_tiled(latent);
}

}  // namespace draw
