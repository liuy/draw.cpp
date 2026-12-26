#include "pipeline.h"

#include "latent.h"
#include "safetensors.h"
#include "text_encode.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include <c10/cuda/CUDACachingAllocator.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace draw {
namespace {

double ms_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/** SaveImage's alpha semantics: rgb = rgb * alpha + white * (1 - alpha); for this VAE
 *  alpha is ~1 so the composite is the identity, but the formula is kept exact. */
std::vector<uint8_t> encode_png(const at::Tensor &img01) {
  TORCH_CHECK(img01.is_cpu() && img01.scalar_type() == at::kFloat,
              "encode_png reads host memory; move the image to CPU first");
  const int64_t h = img01.size(2), w = img01.size(3);
  const at::Tensor chw = img01.squeeze(0).contiguous();  // (4, H, W): channel PLANES
  const float *p = chw.const_data_ptr<float>();
  std::vector<uint8_t> pixels(static_cast<size_t>(h * w) * 3);
  for (int64_t y = 0; y < h; y++) {
    for (int64_t x = 0; x < w; x++) {
      const size_t plane = static_cast<size_t>(y * w + x);
      const float a = p[3 * h * w + plane];
      for (int c = 0; c < 3; c++) {
        const float v = (p[c * h * w + plane] * a + 1.0f * (1.0f - a)) * 255.0f;
        pixels[plane * 3 + c] =
            static_cast<uint8_t>(std::lround(std::clamp(v, 0.0f, 255.0f)));
      }
    }
  }
  std::vector<uint8_t> png;
  const auto append = [](void *ctx, void *data, int size) {
    auto *v = static_cast<std::vector<uint8_t> *>(ctx);
    const auto *first = static_cast<const uint8_t *>(data);
    v->insert(v->end(), first, first + size);
  };
  if (!stbi_write_png_to_func(append, &png, static_cast<int>(w), static_cast<int>(h), 3,
                              pixels.data(), static_cast<int>(w) * 3)) {
    throw std::runtime_error("PNG encoding failed");
  }
  return png;
}

}  // namespace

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
  return {std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(width) / height))),
          std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(height) / width)))};
}

Pipeline::Pipeline(const std::string &models_dir, const std::string &tokenizer_dir,
                   at::Device device)
    : models_dir_(models_dir), device_(device), tok_(tokenizer_dir) {
  const std::string root = weights_root(models_dir_);
  te_file_ = std::make_unique<SafeFile>(root + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
  dit_file_ = std::make_unique<SafeFile>(root + "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");
  vae_file_ = std::make_unique<SafeFile>(root + "/vae/qwen_image_2.1_vae_bf16.safetensors");
}

void Pipeline::enter(Stage stage) {
  // The phasing discipline (D4): drop everything before building the next component, so
  // the peak is one component plus transient activations.
  te_.reset();
  dit_.reset();
  vae_.reset();
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
  switch (stage) {
    case Stage::TE:
      te_ = std::make_unique<Qwen3VL8B>(TEConfig{}, device_, *te_file_);
      break;
    case Stage::DIT:
      dit_ = std::make_unique<DiT>(DiTConfig{}, device_, *dit_file_);
      break;
    case Stage::VAE:
      vae_ = std::make_unique<VAE>(VAEConfig{}, device_, *vae_file_);
      break;
  }
}

void Pipeline::release_all() {
  te_.reset();
  dit_.reset();
  vae_.reset();
  if (device_.is_cuda()) c10::cuda::CUDACachingAllocator::emptyCache();
}

GenResult Pipeline::generate(const SampleParams &params) {
  if (params.width % 16 != 0 || params.height % 16 != 0) {
    throw std::runtime_error("width and height must be multiples of 16 (latent /16)");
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
      in.grid = grid;
      in.merged = vout.merged;
      in.deepstack = vout.deepstack;
      const int64_t merged = vout.merged.size(0);
      TEContext p = te_slice_context_with_images(te_->encode(pos_ids, {}, &in).hidden, pos_ids,
                                                 {{in.start, merged}});
      TEContext n = te_slice_context_with_images(te_->encode(neg_ids, {}, &in).hidden, neg_ids,
                                                 {{span(neg_ids), merged}});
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
    ctx_pos = te_slice_context(te_->encode(pos_ids).hidden, pos_ids);
    ctx_neg = te_slice_context(te_->encode(neg_ids).hidden, neg_ids);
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
  auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ctx) {
    at::Tensor t = at::tensor({sigma}, x.options());
    at::Tensor out = dit_->forward(x.to(at::kBFloat16), t, ctx.to(at::kBFloat16), ref_latents, slots);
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
  img = (img + 1.0) / 2.0;  // sd.py:513 process_output, clamped at the PNG encode
  res.png = encode_png(img);
  return res;
}

}  // namespace draw
