#include "pipeline.h"

#include "latent.h"
#include "safetensors.h"
#include "text_encode.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <utility>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>
#include <zlib.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace draw {
namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

/** SaveImage's PNG bytes (nodes.py:1698-1699 + PIL PngImagePlugin/ZipEncode.c): the
 *  (255*v).round().clip().uint8 conversion, then adaptive row filtering and zlib level 6
 *  / Z_FILTERED / memLevel 9 fed row by row, split into 64 KiB IDAT chunks. Byte-equality
 *  with PIL is the whole point: the acceptance gate is md5 equality against the python
 *  fixtures, so no stb writer here. */
std::vector<uint8_t> encode_png(const at::Tensor &img01) {
  return encode_png(img01, 6, /*truncate=*/false, {});
}

std::vector<uint8_t> encode_png(const at::Tensor &img01, int compress_level, bool truncate,
                                const std::vector<std::pair<std::string, std::string>> &text) {
  TORCH_CHECK(img01.is_cpu() && img01.scalar_type() == at::kFloat,
              "encode_png reads host memory; move the image to CPU first");
  const int64_t h = img01.size(2), w = img01.size(3), c = img01.size(1);
  // numpy round is half-to-even and so is torch.round; astype(uint8) truncates but the
  // values are integers already. The current SaveImage (nodes.py:1710-1712) skips the
  // round entirely: 255*image, clip, astype - a floor for non-negative floats.
  at::Tensor shaped = truncate ? img01.mul(255.0).clamp(0.0, 255.0).floor().to(at::kByte)
                               : img01.mul(255.0).round().clamp(0.0, 255.0).to(at::kByte);
  const at::Tensor hwc = shaped.squeeze(0).permute({1, 2, 0}).contiguous();
  const uint8_t *pixels = hwc.const_data_ptr<uint8_t>();
  const size_t row = static_cast<size_t>(w * c);
  const int bpp = static_cast<int>(c);  // ZipEncode.c's (state->bits + 7) / 8

  std::vector<uint8_t> raw;
  raw.reserve((row + 1) * static_cast<size_t>(h));
  std::vector<uint8_t> cur(row), prev(row, 0), up(row), sub(row), paeth(row);
  const auto signed_sum = [](const std::vector<uint8_t> &v) {
    int64_t s = 0;
    for (uint8_t b : v) s += b < 128 ? b : 256 - b;
    return s;
  };
  for (int64_t y = 0; y < h; y++) {
    std::memcpy(cur.data(), pixels + static_cast<size_t>(y) * row, row);
    // The filter order and strict < are ZipEncode.c's (96-12-30): None, Up, Sub, Paeth --
    // Average only enters with optimize=True, which SaveImage never sets.
    int64_t sum = signed_sum(cur);
    const uint8_t *output = cur.data();
    uint8_t type = 0;
    if (sum > 0) {
      for (size_t i = 0; i < row; i++) up[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      const int64_t s = signed_sum(up);
      if (s < sum) { output = up.data(); sum = s; type = 2; }
    }
    if (sum > 0) {
      for (int i = 0; i < bpp; i++) sub[i] = cur[i];
      for (size_t i = static_cast<size_t>(bpp); i < row; i++)
        sub[i] = static_cast<uint8_t>(cur[i] - cur[i - bpp]);
      const int64_t s = signed_sum(sub);
      if (s < sum) { output = sub.data(); sum = s; type = 1; }
    }
    if (sum > 0) {
      for (int i = 0; i < bpp; i++) paeth[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      for (size_t i = static_cast<size_t>(bpp); i < row; i++) {
        const int a = cur[i - bpp], b = prev[i], cc = prev[i - bpp];
        const int pa = std::abs(b - cc), pb = std::abs(a - cc), pc = std::abs(a + b - 2 * cc);
        const int pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : cc);
        paeth[i] = static_cast<uint8_t>(cur[i] - pred);
      }
      const int64_t s = signed_sum(paeth);
      if (s < sum) { output = paeth.data(); sum = s; type = 4; }
    }
    raw.push_back(type);
    raw.insert(raw.end(), output, output + row);
    std::swap(cur, prev);
  }

  // deflateInit2 exactly as ZipEncode.c (windowBits 15, memLevel 9, strategy Z_FILTERED
  // for PNG); SaveImage passes compress_level=4, PIL's default is 6.
  z_stream zs{};
  if (deflateInit2(&zs, compress_level, Z_DEFLATED, 15, 9, Z_FILTERED) != Z_OK) {
    throw std::runtime_error("deflateInit2 failed");
  }
  std::vector<uint8_t> idat;
  idat.reserve(raw.size() / 4 + 64);
  std::vector<uint8_t> out_buf(deflateBound(&zs, static_cast<uLong>(raw.size())));
  size_t fed = 0;
  // The codec feeds one scanline per deflate(Z_NO_FLUSH) call; zlib output is
  // chunking-independent, but mirror it anyway.
  while (fed < raw.size()) {
    const size_t n = std::min<size_t>(row + 1, raw.size() - fed);
    zs.next_in = raw.data() + fed;
    zs.avail_in = static_cast<uInt>(n);
    fed += n;
    while (zs.avail_in > 0) {
      zs.next_out = out_buf.data();
      zs.avail_out = static_cast<uInt>(out_buf.size());
      if (deflate(&zs, Z_NO_FLUSH) < 0) {
        deflateEnd(&zs);
        throw std::runtime_error("deflate failed");
      }
      idat.insert(idat.end(), out_buf.data(), out_buf.data() + out_buf.size() - zs.avail_out);
    }
  }
  zs.next_in = nullptr;
  zs.avail_in = 0;
  int err = Z_OK;
  do {
    zs.next_out = out_buf.data();
    zs.avail_out = static_cast<uInt>(out_buf.size());
    err = deflate(&zs, Z_FINISH);
    idat.insert(idat.end(), out_buf.data(), out_buf.data() + out_buf.size() - zs.avail_out);
  } while (err != Z_STREAM_END);
  deflateEnd(&zs);

  const auto append_chunk = [](std::vector<uint8_t> &dst, const char *type,
                               const uint8_t *body, size_t len) {
    const auto be32 = [](uint32_t v) {
      return std::vector<uint8_t>{static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16),
                                  static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v)};
    };
    const auto type32 = static_cast<uint32_t>(
        static_cast<uint8_t>(type[0]) | (static_cast<uint8_t>(type[1]) << 8) |
        (static_cast<uint8_t>(type[2]) << 16) | (static_cast<uint8_t>(type[3]) << 24));
    const auto len_b = be32(static_cast<uint32_t>(len));
    dst.insert(dst.end(), len_b.begin(), len_b.end());
    const uint8_t *t = reinterpret_cast<const uint8_t *>(&type32);
    dst.insert(dst.end(), t, t + 4);
    dst.insert(dst.end(), body, body + len);
    // crc32 with a NULL buf restarts the checksum instead of continuing it, so empty
    // bodies (IEND) must skip the second call.
    uint32_t crc = crc32(0, t, 4);
    if (len > 0) crc = crc32(crc, body, static_cast<uInt>(len));
    const auto crc_b = be32(crc);
    dst.insert(dst.end(), crc_b.begin(), crc_b.end());
  };

  std::vector<uint8_t> png;
  const uint8_t magic[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  png.insert(png.end(), magic, magic + 8);
  uint8_t ihdr[13];
  const auto be32_bytes = [](uint32_t v, uint8_t *out) {
    out[0] = static_cast<uint8_t>(v >> 24);
    out[1] = static_cast<uint8_t>(v >> 16);
    out[2] = static_cast<uint8_t>(v >> 8);
    out[3] = static_cast<uint8_t>(v);
  };
  be32_bytes(static_cast<uint32_t>(w), ihdr);
  be32_bytes(static_cast<uint32_t>(h), ihdr + 4);
  ihdr[8] = 8;                   // bit depth
  ihdr[9] = c == 4 ? 6 : 2;      // color type: RGBA, RGB
  ihdr[10] = 0;                  // deflate
  ihdr[11] = 0;                  // adaptive filtering per row
  ihdr[12] = 0;                  // no interlace
  append_chunk(png, "IHDR", ihdr, 13);
  // PngInfo text chunks sit between IHDR and IDAT (PngImagePlugin._save).
  for (const auto &[key, value] : text) {
    std::vector<uint8_t> body(key.begin(), key.end());
    body.push_back(0);
    body.insert(body.end(), value.begin(), value.end());
    append_chunk(png, "tEXt", body.data(), body.size());
  }
  for (size_t i = 0; i < idat.size(); i += 65536) {
    append_chunk(png, "IDAT", idat.data() + i, std::min<size_t>(65536, idat.size() - i));
  }
  append_chunk(png, "IEND", nullptr, 0);
  return png;
}

/** comfy/utils.py:1131-1146's torch>=2.12 branch for 3-channel, no-alpha images: lanczos
 *  resampling runs on the CPU in float32 (aten's _upsample_lanczos2d_aa, the kernel
 *  torch.nn.functional.interpolate(mode="lanczos") dispatches to) and clamps to [0, 1]. */
at::Tensor flux3_lanczos(const at::Tensor &samples, int64_t width, int64_t height) {
  at::Tensor images = samples.dim() == 3 ? samples.unsqueeze(1) : samples;
  images = images.to(at::kCPU).to(at::kFloat);
  at::Tensor result = at::_upsample_lanczos2d_aa(images, at::IntArrayRef{height, width},
                                                 /*align_corners=*/false, std::nullopt);
  return result.clamp(0.0, 1.0).to(samples.device()).to(samples.scalar_type());
}

GenResult Pipeline::generate_flux3(const SampleParams &params) {
  const bool has_ref = params.ref_image.defined() && params.ref_image.numel() > 0;
  // The base family's i2i is the official base t2i graph plus the ref nodes: the target
  // stays at the request size (EmptyFlux2LatentImage), only the reference chain is
  // added - unlike the distilled family, whose Output-size subgraph derives the target
  // from the scaled reference.
  const bool base_i2i = has_ref && model_ == "flux3-klein-base";
  // The i2i target dims come from the scaled reference (the Output size subgraph feeds
  // GetImageSize into EmptyFlux2LatentImage), not from the request, so only t2i and the
  // base i2i validate width/height - but both of them, or a 16-aligned height would ride
  // through unchecked behind a checked width.
  if ((!has_ref || base_i2i) && (params.width % 16 != 0 || params.height % 16 != 0)) {
    throw std::runtime_error("width and height must be multiples of 16 (latent /16)");
  }
  GenResult res;
  res.seed = params.seed;
  int64_t req_w = params.width, req_h = params.height;
  // TE phase: the Qwen3-VL-4B chat template, pad-to-80, tap [4,8,12,16,20,24,28,32]
  // layer inputs, movedim(1,2).flatten(2) contexts (flux.py:205-247).
  auto t0 = std::chrono::steady_clock::now();
  enter(Stage::TE);
  const draw::Flux3Prompt pos = flux3_tokenize(tok_, params.prompt);
  const draw::Flux3Prompt neg = flux3_tokenize(tok_, params.negative);
  const auto real_mask = [](const Flux3Prompt &p) {
    std::vector<int8_t> m(p.ids.size(), 0);
    for (int64_t i = 0; i < p.real_len && std::cmp_less(i, m.size()); i++) {
      m[static_cast<size_t>(i)] = 1;
    }
    return m;
  };
  const std::vector<int8_t> pos_mask = real_mask(pos), neg_mask = real_mask(neg);
  const std::vector<int> taps = {4, 8, 12, 16, 20, 24, 28, 32};
  auto [pos_out, neg_out] =
      te_->encode_pair(pos.ids, neg.ids, taps, taps, nullptr, nullptr, &pos_mask, &neg_mask);
  // model_base casts the cond to the DiT dtype before forward; the fixture gate runs on
  // the same bf16 cast.
  at::Tensor ctx_pos = flux3_context(pos_out).to(at::kBFloat16);
  at::Tensor ctx_neg = flux3_context(neg_out).to(at::kBFloat16);
  // The reference chain of the Image to image subgraph, inside the TE phase (a transient
  // Flux2VAE keeps the phase peak at one component): ImageScaleToTotalPixels("area",
  // 4.0MP) sizes the target and feeds ReferenceMultiLatent, which lanczos-resizes to 1.0
  // MP and vae.encode()s the result (nodes_edit_model.py:66-73).
  at::Tensor ref_latent;
  if (has_ref) {
    at::Tensor img = params.ref_image;
    const int64_t w0 = img.size(2), h0 = img.size(1);
    // python round() is banker's rounding; nearbyint matches it at the .5 boundary.
    const auto py_round = [](double v) { return static_cast<int64_t>(std::nearbyint(v)); };
    const double scale_by =
      std::sqrt(4.0 * 1024.0 * 1024.0 / (static_cast<double>(w0) * static_cast<double>(h0)));
    const int64_t tw = py_round(static_cast<double>(w0) * scale_by);
    const int64_t th = py_round(static_cast<double>(h0) * scale_by);
    // F.interpolate(mode="area") dispatches to _adaptive_avg_pool2d for explicit sizes.
    at::Tensor area = at::_adaptive_avg_pool2d(img.permute({0, 3, 1, 2}), {th, tw})
                          .permute({0, 2, 3, 1});
    const double r_scale =
      std::sqrt(1.0 * 1024.0 * 1024.0 / (static_cast<double>(tw) * static_cast<double>(th)));
    const int64_t r_w = std::max<int64_t>(1, py_round(static_cast<double>(tw) * r_scale));
    const int64_t r_h = std::max<int64_t>(1, py_round(static_cast<double>(th) * r_scale));
    // The distilled family's target rides the scaled reference; the base family keeps
    // the request size (its graph sizes EmptyFlux2LatentImage directly).
    if (!base_i2i) {
      req_w = tw;
      req_h = th;
    }
    // common_upscale/lanczos work channel-first; nodes_edit_model moves HWC->CHW and back.
    at::Tensor ref = flux3_lanczos(area.movedim(-1, 1), r_w, r_h).movedim(1, -1);
    Flux2VAE enc_vae(device_, *vae_file_);
    ref_latent = enc_vae.encode(ref).to(at::kBFloat16);
  }
  const int64_t lh = req_h / 16, lw = req_w / 16;
  res.te_ms = ms_since(t0);
  // DiT + sampling phase. The klein workflow pins ModelSamplingFlux max_shift =
  // base_shift = ln(16), whose resolution lerp then degenerates to ln16 at any size.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::DIT);
  at::Tensor noise = make_noise(params.seed, {1, 128, lh, lw}).to(device_);
  const std::vector<double> sigmas = simple_sigmas(2.772588722239781, params.steps);
  // _apply_model (model_base.py:240-252) casts every list cond entry to the inference
  // dtype and device before the forward.
  std::vector<at::Tensor> ref_latents;
  if (has_ref) ref_latents.push_back(ref_latent);
  // model_base.py:1153-1164: without the flow map, the early text stream is preprocessed
  // once per conditioning (the server runs sampling under torch.inference_mode,
  // execution.py:822) and rides the conds; the distilled variant re-runs it inside every
  // forward with the step's target time folded in. The reference stream of the same
  // preprocess_conds call is a pure function of the ref latents - comfy recomputes it
  // per cond, we run it once and let cond_cat repeat the row over the batch.
  const bool flow_map = flux3_dit_->flow_map();
  at::Tensor ts_pos, ts_neg, ref_states;
  std::vector<std::array<int64_t, 2>> ref_shapes;
  if (!flow_map) {
    ts_pos = flux3_dit_->preprocess_txt(ctx_pos);
    ts_neg = flux3_dit_->preprocess_txt(ctx_neg);
    if (has_ref) {
      ref_states = flux3_dit_->preprocess_ref({ref_latent});
      ref_shapes.push_back({ref_latent.size(-2), ref_latent.size(-1)});
    }
  }
  if (flow_map) {
    auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ctx) {
      at::Tensor t = at::tensor({sigma}, x.options());
      at::Tensor out =
          flux3_dit_->forward(x.to(at::kBFloat16), t, ctx.to(at::kBFloat16), sigmas, ref_latents);
      return x - out.to(at::kFloat) * sigma;  // CONST.calculate_denoised
    };
    res.latent_raw = sample(denoise, ctx_pos, ctx_neg, noise, sigmas, params.cfg);
  } else if (isclose_one(params.cfg)) {
    // sampling_function drops the uncond branch at cfg 1.0 (samplers.py:621), so the
    // surviving cond runs batch 1 through the same euler loop.
    auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ts) {
      at::Tensor t = at::tensor({sigma}, x.options());
      at::Tensor out = flux3_dit_->forward(x.to(at::kBFloat16), t, at::Tensor(), sigmas,
                                           ref_latents, ts, ref_states, ref_shapes);
      return x - out.to(at::kFloat) * sigma;
    };
    res.latent_raw = sample(denoise, ts_pos, ts_neg, noise, sigmas, params.cfg);
  } else {
    // calc_cond_batch concatenates cond and uncond into ONE forward when the memory fit
    // allows it, and the base anchor renders at exactly that shape - the doubled batch
    // is not a bitwise-neutral transform of two separate forwards (kernel reductions
    // differ), so the batched shape is the only one that can hit the anchor.
    //
    // The row order is uncond first: hooked_to_run collects [cond, uncond] but the
    // concat candidates get reversed before the batch is popped (samplers.py:270-304),
    // so row 0 carries the negative conditioning. The reference rides BOTH rows: the
    // official i2i graph wires ReferenceMultiLatent over positive and negative, so
    // cond_cat sees two identical ref_states entries and stacks them as-is.
    auto denoise_pair = [&](const at::Tensor &x, double sigma) {
      at::Tensor x2 = at::cat({x, x});
      at::Tensor t2 = at::tensor({sigma, sigma}, x.options());
      at::Tensor ts2 = at::cat({ts_neg, ts_pos});
      at::Tensor rs2 = ref_states.defined() ? at::cat({ref_states, ref_states}) : ref_states;
      at::Tensor out = flux3_dit_->forward(x2.to(at::kBFloat16), t2, at::Tensor(), sigmas,
                                           {}, ts2, rs2, ref_shapes);
      // apply_model folds CONST.calculate_denoised over the whole batch before the
      // chunk split (model_base.py:271,335).
      at::Tensor den2 = x2 - out.to(at::kFloat) * sigma;
      return std::make_pair(den2.slice(0, 1, 2), den2.slice(0, 0, 1));
    };
    res.latent_raw = sample_batched(denoise_pair, noise, sigmas, params.cfg);
  }
  // Flux2's latent format is pass-through (latent_formats.py:243-244).
  res.latent = res.latent_raw;
  res.sample_ms = ms_since(t0);
  // VAE phase: decode already leaves the image on the CPU in fp32. The mode is an
  // explicit statement, not a family property: Auto keeps comfy's sd.py:1424-1466
  // contract (untiled, decode_tiled_ on a real OOM), whose bytes change when the
  // fallback fires - an environment outcome, declared non-deterministic in AGENTS.md.
  // The anchor lines pin Untiled so no anchor depends on which leg a tight VRAM state
  // happened to take.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::VAE);
  at::Tensor img;
  switch (params.vae_decode) {
    case VaeDecodeMode::Untiled:
      img = flux2_vae_->decode(res.latent_raw);
      break;
    case VaeDecodeMode::Tiled:
      img = flux2_vae_->decode_tiled(res.latent_raw);
      break;
    case VaeDecodeMode::Auto:
      try {
        img = flux2_vae_->decode(res.latent_raw);
      } catch (const c10::OutOfMemoryError &) {
        c10::cuda::CUDACachingAllocator::emptyCache();
        img = flux2_vae_->decode_tiled(res.latent_raw);
      }
      break;
  }
  res.vae_ms = ms_since(t0);
  release_all();
  img = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);  // sd.py:540 process_output, in place
  // SaveImage passes compress_level 4 and the current nodes.py truncates 255*image.
  res.png = encode_png(img, 4, /*truncate=*/true, params.png_text);
  return res;
}

at::Tensor o1_pixels(const at::Tensor &latent_raw) {
  // VAE.decode (sd.py:1424-1466) on the identity PixelspaceConversionVAE: per-batch
  // .to(vae_dtype) on the vae_device, identity decode, .to(output_device, fp32, copy),
  // then sd.py:540's process_output. The bf16 leg is the load-bearing rounding.
  at::Tensor img = latent_raw.cpu().to(at::kBFloat16).to(at::kFloat);
  return img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);
}

VaeDecodeMode parse_vae_decode(const std::string &mode) {
  if (mode == "untiled") return VaeDecodeMode::Untiled;
  if (mode == "tiled") return VaeDecodeMode::Tiled;
  if (mode == "auto") return VaeDecodeMode::Auto;
  throw std::runtime_error("unknown --vae-decode mode " + mode + " (untiled|tiled|auto)");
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
    t = at::avg_pool2d(t, 2, 2);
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
  t = at::upsample_bicubic2d(t, {resize_h, resize_w}, false, std::nullopt, std::nullopt);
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
  if (has_ref) ref = o1_prepare_ref(params.ref_image, device_);
  std::vector<int32_t> tokens = has_ref ? o1_tokenize_ref(tok_, params.prompt, ref.vit_tokens)
                                        : o1_tokenize(tok_, params.prompt);
  const int64_t txt_len = static_cast<int64_t>(tokens.size());
  const int64_t W = has_ref ? ref.target_w : params.width;
  const int64_t H = has_ref ? ref.target_h : params.height;
  // DiT + sampling phase: 28-step LCM over the dev template's pinned constants
  // (ModelSamplingDiscreteFlow shift 3.0 / ModelNoiseScale 7.6 / SamplerLCM clip 2.5),
  // the prefix-KV cache riding one cold + 27 hot forwards.
  enter(Stage::DIT);
  at::Tensor position_ids =
      has_ref ? o1_position_ids_ref(txt_len, ref.vit_gh, ref.vit_gw, H / 32, W / 32,
                                    ref.ref_hp, ref.ref_wp, device_)
              : o1_position_ids(txt_len, H / 32, W / 32, device_);
  at::Tensor image_embeds;
  if (has_ref) image_embeds = o1_dit_->vision_embeds(ref.pixel_values, ref.grid);
  // t2i's conditioning is a tokenizer-only stub (no phase to time); i2i's carries the
  // ref chain plus the ViT tower, worth a line of its own.
  if (has_ref) res.te_ms = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  at::Tensor noise = make_noise(params.seed, {1, 3, H, W}).to(device_);
  const std::vector<double> sigmas = normal_sigmas(3.0, params.steps);
  O1Cache cache;
  const auto denoise = [&](const at::Tensor &x, double sigma) {
    // _apply_model feeds the timestep sigma*1000 (a CUDA mul.Scalar) while
    // calculate_denoised rescales by sigma itself; the two conversions stay separate -
    // tensor({sigma*1000}) would round differently.
    at::Tensor ts = at::tensor({sigma}, x.options());
    at::Tensor t = ts.mul(1000.0);
    at::Tensor out = o1_dit_->forward(x.to(at::kBFloat16), t, tokens, position_ids,
                                      txt_len - 1, &cache, ref.patches, image_embeds);
    return x - out.to(at::kFloat) * ts.view({1, 1, 1, 1});
  };
  res.latent_raw = sample_lcm(denoise, noise, sigmas, params.seed, 7.6, 2.5, device_);
  // HiDreamO1Pixel.process_out is identity: the sampler state IS the [-1,1] pixel latent.
  res.latent = res.latent_raw;
  res.sample_ms = ms_since(t0);
  release_all();
  // The decode phase is the CPU-only bf16->fp32 detour plus [0,1] mapping; PNG encode
  // happens after it, outside the timing, like every family.
  auto t1 = std::chrono::steady_clock::now();
  at::Tensor img = o1_pixels(res.latent_raw);
  res.vae_ms = ms_since(t1);
  res.png = encode_png(img, 4, /*truncate=*/true, params.png_text);
  return res;
}

std::string weights_root(const std::string &models_dir) {
  struct stat st = {};
  if (::stat((models_dir + "/diffusion_models").c_str(), &st) == 0 && S_ISDIR(st.st_mode))
    return models_dir;
  return models_dir + "/models";
}

std::pair<int64_t, int64_t> ref_target_size(const int64_t width, const int64_t height) {
  // nearbyint, not llround: nodes_qwen.py rounds with python's banker's rounding and the
  // two differ at exact .5 (976px: python 960, llround 992).
  const auto round32 = [](double v) {
    return static_cast<int64_t>(std::nearbyint(v / 32.0)) * 32;
  };
  return {
      std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(width) /
                                              static_cast<double>(height)))),
      std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(height) /
                                              static_cast<double>(width))))};
}

Pipeline::Pipeline(std::string models_dir, const std::string &tokenizer_dir, at::Device device,
                   std::string model)
    : models_dir_(std::move(models_dir)), model_(std::move(model)), device_(device),
      tok_(tokenizer_dir) {
  const std::string root = weights_root(models_dir_);
  if (model_ == "qwen21") {
    te_file_ = std::make_unique<SafeFile>(root + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
    dit_file_ = std::make_unique<SafeFile>(root + "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");
    vae_file_ = std::make_unique<SafeFile>(root + "/vae/qwen_image_2.1_vae_bf16.safetensors");
  } else if (model_ == "flux3-klein" || model_ == "flux3-klein-base") {
    // The base variant shares the TE and the VAE byte for byte (Phase 0); only the
    // diffusion checkpoint differs, and with it the sampling shape (50 steps, cfg 4.0).
    const std::string dit = model_ == "flux3-klein-base"
                                ? "flux3-image-klein-base-int8-convrot.safetensors"
                                : "flux3-image-klein-int8-convrot.safetensors";
    te_file_ = std::make_unique<SafeFile>(root + "/text_encoders/qwen3vl_4b_int8_convrot.safetensors");
    dit_file_ = std::make_unique<SafeFile>(root + "/diffusion_models/" + dit);
    vae_file_ = std::make_unique<SafeFile>(root + "/vae/flux2-vae.safetensors");
  } else if (model_ == "hidream-o1") {
    // LM-as-DiT: the diffusion checkpoint is the whole model (no TE, no VAE weights).
    dit_file_ = std::make_unique<SafeFile>(
        root + "/diffusion_models/hidream_o1_image_dev_int8_convrot.safetensors");
  } else {
    throw std::runtime_error("unknown model family " + model_ +
                             " (qwen21, flux3-klein, flux3-klein-base or hidream-o1)");
  }
}

void Pipeline::enter(Stage stage) {
  // The phasing discipline (D4): drop everything before building the next component, so
  // the peak is one component plus transient activations.
  te_.reset();
  dit_.reset();
  vae_.reset();
  flux3_dit_.reset();
  flux2_vae_.reset();
  o1_dit_.reset();
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
  const bool flux3 = model_ == "flux3-klein" || model_ == "flux3-klein-base";
  switch (stage) {
    case Stage::TE:
      if (flux3) {
        // llama.py Qwen3VL_4BConfig: the 8B's attention geometry over a 2560-wide body,
        // stored under model.language_model.*.
        TEConfig cfg;
        cfg.hidden = 2560;
        cfg.intermediate = 9728;
        cfg.key_prefix = "model.language_model.";
        te_ = std::make_unique<Qwen3VL8B>(cfg, device_, *te_file_);
      } else {
        te_ = std::make_unique<Qwen3VL8B>(TEConfig{}, device_, *te_file_);
      }
      break;
    case Stage::DIT:
      if (flux3) {
        flux3_dit_ = std::make_unique<Flux3DiT>(Flux3Config{}, device_, *dit_file_);
      } else if (model_ == "hidream-o1") {
        o1_dit_ = std::make_unique<HiDreamO1DiT>(O1Config{}, device_, *dit_file_);
      } else {
        dit_ = std::make_unique<DiT>(DiTConfig{}, device_, *dit_file_);
      }
      break;
    case Stage::VAE:
      if (flux3) {
        flux2_vae_ = std::make_unique<Flux2VAE>(device_, *vae_file_);
      } else {
        vae_ = std::make_unique<VAE>(VAEConfig{}, device_, *vae_file_);
      }
      break;
  }
}

void Pipeline::release_all() {
  te_.reset();
  dit_.reset();
  vae_.reset();
  flux3_dit_.reset();
  flux2_vae_.reset();
  o1_dit_.reset();
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
}

GenResult Pipeline::generate(const SampleParams &params) {
  if (model_ == "flux3-klein" || model_ == "flux3-klein-base") return generate_flux3(params);
  if (model_ == "hidream-o1") return generate_o1(params);
  if (params.width % 16 != 0 || params.height % 16 != 0) {
    throw std::runtime_error("width and height must be multiples of 16 (latent /16)");
  }
  if (params.vae_decode == VaeDecodeMode::Tiled) {
    throw std::runtime_error("--vae-decode tiled has no meaning for qwen21: the VAE has a single decode leg");
  }
  const bool has_ref = params.ref_image.defined() && params.ref_image.numel() > 0;
  GenResult res;
  res.seed = params.seed;
  const int64_t lh = params.height / 16, lw = params.width / 16;
  // TE phase: both prompts, streaming int8 -> fp32 layers (D4), context after the slice.
  // With a reference image the vision tower (bf16 weights, fp32 compute) and one VAE
  // encode join the phase; both drop before the DiT lands (D4's peak = one component).
  auto t0 = std::chrono::steady_clock::now();
  enter(Stage::TE);
  // The reference side of TextEncodeQwenImage21.execute (nodes_qwen.py:149-173): the
  // image is resized to resolution^2 at 32-multiples - the identity for the 1024 fixture,
  // and every other size is rejected until a lanczos resize exists here.
  std::vector<int32_t> pos_ids, neg_ids;
  std::vector<int> slots;
  at::Tensor ctx_pos, ctx_neg, ref_latent_raw, grid;
  // DRAW_DUMP_STEPS=<dir> captures the reference conditioning (pixels, raw VAE mu,
  // contexts) and every sampler forward's (x, sigma, context, out) for cross-run
  // alignment against the python sampler's own captures.
  const char *dump_steps = std::getenv("DRAW_DUMP_STEPS");
  int forward_index = 0;
  if (has_ref) {
    at::Tensor ref_rgb = params.ref_image;
    const int64_t h = ref_rgb.size(1), w = ref_rgb.size(2);
    const auto [rw, rh] = ref_target_size(w, h);
    if (rw != w || rh != h) {
      throw std::runtime_error("reference image must already be " + std::to_string(rw) + "x" +
                               std::to_string(rh) + " (the lanczos resize is not implemented; the " +
                               "1024x1024 acceptance path needs none)");
    }
    // process_qwen2vl_images + the tower: the merged rows and deepstack features.
    auto [patches, g] = vision_preprocess(ref_rgb, VisionConfig{});
    grid = g.to(device_);
    {
      Qwen3VLVisionModel vision(VisionConfig{}, device_, *te_file_);
      VisionOutput vout = vision.forward(patches.to(device_), grid);
      pos_ids = tokenize_prompt_with_image(tok_, params.prompt);
      neg_ids = tokenize_prompt_with_image(tok_, params.negative);
      const auto span = [](const std::vector<int32_t> &ids) {
        for (size_t i = 0; i < ids.size(); i++) {
          if (ids[i] == kImagePad) return static_cast<int64_t>(i);
        }
        throw std::runtime_error("no image pad in the tokenized prompt");
      };
      TEImageInput in;
      in.start = span(pos_ids);
      in.grid = std::move(grid);
      in.merged = vout.merged;
      in.deepstack = vout.deepstack;
      const int64_t merged = vout.merged.size(0);
      auto [pos_out, neg_out] = te_->encode_pair(pos_ids, neg_ids, {}, {}, &in, &in);
      TEContext p = te_slice_context_with_images(pos_out.hidden, pos_ids, {{in.start, merged}});
      TEContext n = te_slice_context_with_images(neg_out.hidden, neg_ids, {{span(neg_ids), merged}});
      if (p.slots != n.slots) throw std::runtime_error("pos/neg image slots diverged");
      slots = p.slots;
      ctx_pos = p.context;
      ctx_neg = n.context;
    }
    // vae.encode(s) on the same resized pixels (nodes_qwen.py:173): RGB grows an opaque
    // alpha channel inside encode; process_latent_in lands right before the DiT sees it.
    at::Tensor pixels = ref_rgb.permute({0, 3, 1, 2}).to(device_);
    pixels = at::constant_pad_nd(pixels, {0, 0, 0, 0, 0, static_cast<int64_t>(4) - pixels.size(1)}, 1.0);
    pixels = pixels * 2.0 - 1.0;
    VAE enc_vae(VAEConfig{}, device_, *vae_file_);
    // sd.py:1418 upcasts the encoder's output to vae_output_dtype (fp32) before it can
    // reach process_latent_in; keeping the encoder's bf16 would drag the norm tables and
    // every intermediate through bf16 rounding and move each processed element by an ulp.
    ref_latent_raw = enc_vae.encode(pixels).to(at::kFloat);
    if (dump_steps != nullptr) {
      save_safetensors(std::string(dump_steps) + "/ref_stage.safetensors",
                       {{"pixels", pixels.cpu()}, {"mu", ref_latent_raw.cpu()},
                        {"ctx_pos", ctx_pos.cpu()}, {"ctx_neg", ctx_neg.cpu()}});
    }
  } else {
    pos_ids = tokenize_prompt(tok_, params.prompt);
    neg_ids = tokenize_prompt(tok_, params.negative);
    auto [pos_out, neg_out] = te_->encode_pair(pos_ids, neg_ids);
    ctx_pos = te_slice_context(pos_out.hidden, pos_ids);
    ctx_neg = te_slice_context(neg_out.hidden, neg_ids);
  }
  res.te_ms = ms_since(t0);
  // DiT + sampling phase. The DiT build (6.9 GB copy + WT transpose) is part of this
  // phase's timing: it happens once per image, per plan D4.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::DIT);  // builds the DiT: the 6.9 GB copy + WT transpose happen here
  // denoise=1 starts at sigma_max=1.0 with the raw noise (samplers.py:1223 skips the
  // empty-latent shift), so sampling runs in the VAE's own latent space (D1).
  at::Tensor noise = make_noise(params.seed, {1, 64, lh, lw}).to(device_);
  const std::vector<double> sigmas = simple_sigmas(0.69, params.steps);
  // model_base.py:2633-2637: extra_conds runs process_latent_in on each reference; the
  // diffusion model consumes it cast like everything else.
  std::vector<at::Tensor> ref_latents;
  if (has_ref) ref_latents.push_back(QwenImage21Latent::process_in(ref_latent_raw).to(at::kBFloat16));
  // One prefix-KV slot per CFG branch (model_base.py's current_patcher keeps one PoseBranchCache
  // slot per distinct conditioning for the sampling run): the contexts are distinct
  // allocations that live through generate(), so the data pointer tells the branches
  // apart inside the sampler's uniform denoise callback.
  PrefixKV pos_cache, neg_cache;
  auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ctx) {
    at::Tensor t = at::tensor({sigma}, x.options());
    PrefixKV &cache = ctx.const_data_ptr() == ctx_pos.const_data_ptr() ? pos_cache : neg_cache;
    at::Tensor out = dit_->forward(x.to(at::kBFloat16), t, ctx.to(at::kBFloat16), ref_latents,
                                   slots, &cache);
    if (dump_steps != nullptr) {
      const std::string tag = std::to_string(forward_index);
      std::map<std::string, at::Tensor> tensors{{"x", x.cpu()}, {"t", t.cpu()},
                                                {"ctx", ctx.cpu()}, {"out", out.cpu()}};
      if (!ref_latents.empty()) tensors["ref"] = ref_latents[0].cpu();
      tensors["slots"] = at::tensor(slots, at::TensorOptions().dtype(at::kInt));
      save_safetensors(std::string(dump_steps) + "/fwd_" + tag + ".safetensors", tensors);
    }
    forward_index++;
    return x - out.to(at::kFloat) * sigma;  // CONST.calculate_denoised
  };
  res.latent_raw = sample(denoise, ctx_pos, ctx_neg, noise, sigmas, params.cfg);
  if (dump_steps != nullptr) {
    save_safetensors(std::string(dump_steps) + "/latent_raw.safetensors",
                     {{"latent_raw", res.latent_raw.cpu()}});
  }
  res.latent = QwenImage21Latent::process_out(res.latent_raw);
  res.sample_ms = ms_since(t0);
  // VAE phase.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::VAE);
  at::Tensor img = vae_->decode(res.latent).to(at::kFloat).cpu();
  res.vae_ms = ms_since(t0);
  release_all();
  img = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);  // sd.py:513 process_output, in place
  res.png = encode_png(img);
  return res;
}

}  // namespace draw
