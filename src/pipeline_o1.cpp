// HiDream-O1's pipeline family, split out of pipeline.cpp (pure move, no symbol
// changes): o1_pixels/o1_prepare_ref/generate_o1 carry the pixel-space conditioning
// chain, the LCM sampling loop and the identity decode.
#include "pipeline.h"
#include "compat.h"

#include "text_encode.h"

#include "upsample.h"
#include "pool.h"
#include "create.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace draw {
namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

at::Tensor o1_pixels(const at::Tensor &latent_raw) {
  // VAE.decode (sd.py:1424-1466) on the identity PixelspaceConversionVAE: per-batch
  // .to(vae_dtype) on the vae_device, identity decode, .to(output_device, fp32, copy),
  // then sd.py:540's process_output. The bf16 leg is the load-bearing rounding.
  at::Tensor img = latent_raw.cpu().to(at::kBFloat16).to(at::kFloat);
  return img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);
}

namespace {

// python round(): banker's rounding at the .5 boundary.
int64_t py_round(double v) { return static_cast<int64_t>(std::nearbyint(v)); }

// utils.py resize_tensor:17-51 - fit to image_size^2 area at m-aligned dims. The
// pre-halving loop, the four round/floor candidates, the bicubic leg, and the
// center-crop mirror the reference one for one; at the anchor's exactly-4MP ref it all
// degenerates to the identity (torch proved same-size bicubic bit-exact).
at::Tensor o1_resize_tensor(const at::Tensor &img_t, int64_t image_size, int64_t m) {
  at::Tensor t = img_t;
  while (std::min(t.size(-2), t.size(-1)) >= 2 * image_size) {
    t = draw::pool_avg2d(t, {2, 2}, {2, 2});
  }
  const int64_t height = t.size(-2), width = t.size(-1);
  const double s_max = static_cast<double>(image_size) * static_cast<double>(image_size);
  const double scale = std::sqrt(s_max / (static_cast<double>(width) * static_cast<double>(height)));
  struct Dim { int64_t w, h; };
  std::vector<Dim> cands = {
      {py_round(static_cast<double>(width) * scale) / m * m,
       py_round(static_cast<double>(height) * scale) / m * m},
      {py_round(static_cast<double>(width) * scale) / m * m,
       static_cast<int64_t>(std::floor(static_cast<double>(height) * scale)) / m * m},
      {static_cast<int64_t>(std::floor(static_cast<double>(width) * scale)) / m * m,
       py_round(static_cast<double>(height) * scale) / m * m},
      {static_cast<int64_t>(std::floor(static_cast<double>(width) * scale)) / m * m,
       static_cast<int64_t>(std::floor(static_cast<double>(height) * scale)) / m * m},
  };
  // sorted(..., key=area, reverse=True) is stable; stable_sort with > keeps ties in
  // the original order the same way.
  std::ranges::stable_sort(cands, [](const Dim &a, const Dim &b) { return a.w * a.h > b.w * b.h; });
  Dim new_size = cands.back();
  for (const Dim &c : cands) {
    if (static_cast<double>(c.w) * static_cast<double>(c.h) <= s_max) {
      new_size = c;
      break;
    }
  }
  const int64_t new_w = new_size.w, new_h = new_size.h;
  const double s1 = static_cast<double>(width) / static_cast<double>(new_w);
  const double s2 = static_cast<double>(height) / static_cast<double>(new_h);
  int64_t resize_w, resize_h;
  if (s1 < s2) {
    resize_w = new_w;
    resize_h = py_round(static_cast<double>(height) / s1);
  } else {
    resize_w = py_round(static_cast<double>(width) / s2);
    resize_h = new_h;
  }
  t = draw::up_bicubic2d_identity(t, {resize_h, resize_w});
  const int64_t top = (resize_h - new_h) / 2, left = (resize_w - new_w) / 2;
  return t.slice(-2, top, top + new_h).slice(-1, left, left + new_w);
}

// utils.py calculate_dimensions: 32-aligned aspect fit inside max_size^2.
std::pair<int64_t, int64_t> o1_cond_dims(int64_t max_size, double ratio) {
  double width = std::sqrt(static_cast<double>(max_size) * static_cast<double>(max_size) * ratio);
  double height = width / ratio;
  return {static_cast<int64_t>(width / 32) * 32, static_cast<int64_t>(height / 32) * 32};
}

}  // namespace

O1Ref o1_prepare_ref(const at::Tensor &ref_image, at::Device device) {
  // The official edit subgraph: ImageScaleToTotalPixels(lanczos, 4.0MP, steps 1) feeds
  // GetImageSize -> floor(a/32)*32 -> EmptyHiDreamO1LatentImage, while
  // HiDreamO1ReferenceImages rides the RAW decoded image - so only the scale MATH
  // matters here (nodes_post_processing.py:254-263), never the resampled pixels.
  const int64_t w0 = ref_image.size(2), h0 = ref_image.size(1);
  const double scale_by =
      std::sqrt(4.0 * 1024 * 1024 / (static_cast<double>(w0) * static_cast<double>(h0)));
  const int64_t sw = py_round(static_cast<double>(w0) * scale_by);
  const int64_t sh = py_round(static_cast<double>(h0) * scale_by);
  // The guard rides the ISTTP scale math before any tensor work: only the identity form
  // is implemented (the anchors are exactly-4MP refs), so a ref the node would actually
  // resample is rejected instead of silently pinning scale math as the whole semantic.
  if (sw != w0 || sh != h0) {
    throw std::runtime_error(
        "ideogram/lanczos semantics unimplemented: provide a 4MP (2048^2) reference "
        "image or the identity form");
  }
  O1Ref out;
  out.target_w = static_cast<int64_t>(std::floor(static_cast<double>(sw) / 32)) * 32;
  out.target_h = static_cast<int64_t>(std::floor(static_cast<double>(sh) / 32)) * 32;
  if (out.target_w < 32 || out.target_h < 32) {
    throw std::runtime_error("reference image too small: the 4MP scale floors below one 32px patch");
  }

  // prepare_ref_images (conditioning.py:42-58): clamp -> CHW fp32, the 32-patch stream
  // through resize_tensor at ref_max_size(max target dim, 1).
  at::Tensor t = ref_image.select(0, 0).clamp(0.0, 1.0).permute({2, 0, 1}).unsqueeze(0)
                    .contiguous()
                    .to(at::kFloat);
  const int64_t max_size = std::max(out.target_w, out.target_h);
  t = o1_resize_tensor(t, max_size, 32);
  at::Tensor t_norm = (t.squeeze(0) - 0.5) / 0.5;
  out.ref_hp = t_norm.size(-2) / 32;
  out.ref_wp = t_norm.size(-1) / 32;
  at::Tensor patches =
      t_norm.reshape({3, out.ref_hp, 32, out.ref_wp, 32})
          .permute({1, 3, 0, 2, 4})
          .reshape({out.ref_hp * out.ref_wp, int64_t{3} * 32 * 32});
  // The conds' cast to the inference dtype rounds both ref streams through bf16 before
  // the model boundary (calc_cond's dtype conversion), so that single cast is what the
  // tower and the x_embedder see.
  out.patches = patches.unsqueeze(0).to(device).to(at::kBFloat16);

  // The ViT leg (conditioning.py:60-82): 384px aspect fit, lanczos, then the Qwen2-VL
  // preprocessing (which for an already 32-aligned input skips its own bilinear leg).
  VisionConfig vcfg;
  vcfg.deepstack_indexes = {};
  auto [cond_w, cond_h] = o1_cond_dims(
      384, static_cast<double>(t.size(-1)) / static_cast<double>(t.size(-2)));
  at::Tensor t_v = flux3_lanczos(t, std::max<int64_t>(cond_w, 32), std::max<int64_t>(cond_h, 32));
  auto [pv, grid] = vision_preprocess(t_v.permute({0, 2, 3, 1}), vcfg, 0, 1000000000000LL);
  out.pixel_values = pv.to(device).to(at::kBFloat16);
  out.grid = grid.to(device);
  out.vit_gh = grid[0][1].item<int64_t>() / 2;
  out.vit_gw = grid[0][2].item<int64_t>() / 2;
  out.vit_tokens = out.vit_gh * out.vit_gw;
  return out;
}

GenResult Pipeline::generate_o1(const SampleParams &params) {
  const bool has_ref = params.ref_image.defined() && params.ref_image.numel() > 0;
  // EmptyHiDreamO1LatentImage's grid sits on the 32 patch (i2i derives its dims from
  // the ref, already floored to 32); cfg rides SamplerCustom=1.0 in the official dev
  // graph and sample_lcm is the single-branch sampler, so anything else is rejected
  // rather than silently ignored.
  if (!has_ref && (params.width % 32 != 0 || params.height % 32 != 0)) {
    throw std::runtime_error("hidream-o1 width and height must be multiples of 32 (patch size)");
  }
  if (params.steps < 1) throw std::runtime_error("steps must be positive");
  if (!isclose_one(params.cfg)) {
    throw std::runtime_error("hidream-o1 runs the official dev graph at cfg=1.0 (SamplerCustom, no negative branch)");
  }
  if (params.vae_decode == VaeDecodeMode::Tiled) {
    throw std::runtime_error("--vae-decode tiled has no meaning for hidream-o1: the pixel-space decode has a single leg");
  }
  GenResult res;
  res.seed = params.seed;
  // Conditioning phase: the TE is a tokenizer-only stub (no text-encoder weights in the
  // checkpoint) - chat-template ids plus the MRoPE position ids, both fixture-gated in
  // test_o1_dit. The i2i edit subgraph adds the dual ref paths: the 32-patch pixel
  // stream and the ViT tokens spliced into the ids (o1_prepare_ref, CPU), then the
  // tower forward once the DiT stage is loaded (its output is constant across steps).
  auto t0 = std::chrono::steady_clock::now();
  O1Ref ref;
  if (has_ref) ref = o1_prepare_ref(compat::to_aten(params.ref_image), device_);
  std::vector<int32_t> tokens = has_ref ? o1_tokenize_ref(tok_, params.prompt, ref.vit_tokens)
                                        : o1_tokenize(tok_, params.prompt);
  const int64_t txt_len = static_cast<int64_t>(tokens.size());
  const int64_t W = has_ref ? ref.target_w : params.width;
  const int64_t H = has_ref ? ref.target_h : params.height;
  // DiT + sampling phase: 28-step LCM over the dev template's pinned constants
  // (ModelSamplingDiscreteFlow shift 3.0 / ModelNoiseScale 7.6 / SamplerLCM clip 2.5),
  // the prefix-KV cache riding one cold + 27 hot forwards.
  enter(Stage::DIT);
  at::Tensor position_ids = compat::to_aten(
      has_ref ? o1_position_ids_ref(txt_len, ref.vit_gh, ref.vit_gw, H / 32, W / 32,
                                    ref.ref_hp, ref.ref_wp, compat::from_aten_device(device_))
              : o1_position_ids(txt_len, H / 32, W / 32, compat::from_aten_device(device_)));
  at::Tensor image_embeds;
  if (has_ref) image_embeds = o1_dit_->vision_embeds(ref.pixel_values, ref.grid);
  // t2i's conditioning is a tokenizer-only stub (no phase to time); i2i's carries the
  // ref chain plus the ViT tower, worth a line of its own.
  if (has_ref) res.te_ms = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  at::Tensor noise =
      compat::to_aten(make_noise(params.seed, IntArrayRef(std::vector<int64_t>{1, 3, H, W})))
          .to(device_);
  const std::vector<double> sigmas = normal_sigmas(3.0, params.steps);
  O1Cache cache;
  const auto denoise = [&](const Tensor &x, double sigma) {
    // _apply_model feeds the timestep sigma*1000 (a CUDA mul.Scalar) while
    // calculate_denoised rescales by sigma itself; the two conversions stay separate -
    // tensor({sigma*1000}) would round differently.
    at::Tensor ts = draw::create_tensor(
        {sigma}, at::TensorOptions().dtype(compat::to_aten_dtype(x.scalar_type()))
                     .device(compat::to_aten_device(x.device())));
    at::Tensor t = ts.mul(1000.0);
    at::Tensor out = o1_dit_->forward(compat::to_aten(x).to(at::kBFloat16), t, tokens,
                                      position_ids, txt_len - 1, &cache, ref.patches,
                                      image_embeds);
    return compat::from_aten(compat::to_aten(x) - out.to(at::kFloat) * ts.view({1, 1, 1, 1}));
  };
  res.latent_raw = sample_lcm(denoise, compat::from_aten(noise), sigmas, params.seed, 7.6, 2.5,
                              compat::from_aten_device(device_));
  // HiDreamO1Pixel.process_out is identity: the sampler state IS the [-1,1] pixel latent.
  res.latent = res.latent_raw;
  res.sample_ms = ms_since(t0);
  release_all();
  // The decode phase is the CPU-only bf16->fp32 detour plus [0,1] mapping; PNG encode
  // happens after it, outside the timing, like every family.
  auto t1 = std::chrono::steady_clock::now();
  at::Tensor img = o1_pixels(compat::to_aten(res.latent_raw));
  res.vae_ms = ms_since(t1);
  res.png = encode_png(img, 4, /*truncate=*/true, params.png_text);
  return res;
}
}  // namespace draw
