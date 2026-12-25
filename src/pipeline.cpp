#include "pipeline.h"

#include "latent.h"
#include "text_encode.h"

#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>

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

Pipeline::Pipeline(const std::string &models_dir, const std::string &tokenizer_dir,
                   at::Device device)
    : models_dir_(models_dir), device_(device), tok_(tokenizer_dir) {
  // The weights root is either the directory that directly holds the three kinds or a
  // ComfyUI tree that has them under models/.
  struct stat st = {};
  std::string root = models_dir_;
  if (::stat((models_dir_ + "/diffusion_models").c_str(), &st) != 0) root = models_dir_ + "/models";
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
  GenResult res;
  res.seed = params.seed;
  const int64_t lh = params.height / 16, lw = params.width / 16;

  // TE phase: both prompts, streaming int8 -> fp32 layers (D4), context after the slice.
  auto t0 = std::chrono::steady_clock::now();
  enter(Stage::TE);
  const std::vector<int32_t> pos_ids = tokenize_prompt(tok_, params.prompt);
  const std::vector<int32_t> neg_ids = tokenize_prompt(tok_, params.negative);
  const at::Tensor ctx_pos = te_slice_context(te_->encode(pos_ids).hidden, pos_ids);
  const at::Tensor ctx_neg = te_slice_context(te_->encode(neg_ids).hidden, neg_ids);
  res.te_ms = ms_since(t0);

  // DiT + sampling phase. The DiT build (6.9 GB copy + WT transpose) is part of this
  // phase's timing: it happens once per image, per plan D4.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::DIT);  // builds the DiT: the 6.9 GB copy + WT transpose happen here
  // denoise=1 starts at sigma_max=1.0 with the raw noise (samplers.py:1223 skips the
  // empty-latent shift), so sampling runs in the VAE's own latent space (D1).
  at::Tensor noise = make_noise(params.seed, {1, 64, lh, lw}).to(device_);
  const std::vector<double> sigmas = simple_sigmas(0.69, params.steps);
  auto denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &ctx) {
    at::Tensor t = at::tensor({sigma}, x.options());
    at::Tensor out = dit_->forward(x.to(at::kBFloat16), t, ctx.to(at::kBFloat16));
    return x - out.to(at::kFloat) * sigma;  // CONST.calculate_denoised
  };
  res.latent_raw = sample(denoise, ctx_pos, ctx_neg, noise, sigmas, params.cfg);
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
