// FLUX.3 Klein's pipeline family, split out of pipeline.cpp (pure move, no symbol
// changes): generate_flux3 carries the TE phase, the flow-map (distilled) and
// batched-CFG (base) sampling legs, and the FLUX.2 VAE decode.
#include "pipeline.h"
#include "create.h"
#include "tensor.h"

#include "text_encode.h"

#include "pool.h"

#include <array>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>

namespace draw {
namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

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
    at::Tensor area = draw::pool_adaptive_avg2d(img.permute({0, 3, 1, 2}), {th, tw})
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
      at::Tensor t = draw::create_tensor({sigma}, x.options());
      at::Tensor out =
          flux3_dit_->forward(x.to(at::kBFloat16), t, ctx.to(at::kBFloat16), sigmas, ref_latents);
      return x - out.to(at::kFloat) * sigma;  // CONST.calculate_denoised
    };
    res.latent_raw = sample(denoise, ctx_pos, ctx_neg, noise, sigmas, params.cfg);
  } else if (isclose_one(params.cfg)) {
    // sampling_function drops the uncond branch at cfg 1.0 (samplers.py:621), so the
    // surviving cond runs batch 1 through the same euler loop.
    auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ts) {
      at::Tensor t = draw::create_tensor({sigma}, x.options());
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
      at::Tensor x2 = draw::create_cat({x, x});
      at::Tensor t2 = draw::create_tensor({sigma, sigma}, x.options());
      at::Tensor ts2 = draw::create_cat({ts_neg, ts_pos});
      at::Tensor rs2 = ref_states.defined() ? draw::create_cat({ref_states, ref_states}) : ref_states;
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
        draw::allocator_empty_cache();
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
}  // namespace draw
