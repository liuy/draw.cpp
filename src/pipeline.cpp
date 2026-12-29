#include "pipeline.h"
#include "compat.h"
#include "create.h"
#include "tensor.h"
#include "upsample.h"

#include "qwen_latent.h"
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
  return core::encode_png(compat::from_aten(img01), compress_level, truncate, text);
}

at::Tensor flux3_lanczos(const at::Tensor &samples, int64_t width, int64_t height) {
  return compat::to_aten(core::flux3_lanczos(compat::from_aten(samples), width, height));
}

std::string weights_root(const std::string &models_dir) {
  struct stat st = {};
  if (::stat((models_dir + "/diffusion_models").c_str(), &st) == 0 && S_ISDIR(st.st_mode))
    return models_dir;
  return models_dir + "/models";
}

Pipeline::Pipeline(std::string models_dir, const std::string &tokenizer_dir, at::Device device,
                   std::string model)
    : models_dir_(std::move(models_dir)), tokenizer_dir_(tokenizer_dir),
      model_(std::move(model)), device_(device), tok_(tokenizer_dir) {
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
  // Both pools (the vendored one and ATen's) hold free blocks at a phase
  // boundary; dropping the components' tensors only feeds the caches.
  if (device_.is_cuda()) {
    draw::allocator_empty_cache();
    c10::cuda::CUDACachingAllocator::emptyCache();
  }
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
        te_ = std::make_unique<Qwen3VL8B>(cfg, compat::from_aten_device(device_), *te_file_);
      } else {
        te_ = std::make_unique<Qwen3VL8B>(TEConfig{}, compat::from_aten_device(device_), *te_file_);
      }
      break;
    case Stage::DIT:
      if (flux3) {
        flux3_dit_ = std::make_unique<Flux3DiT>(Flux3Config{}, compat::from_aten_device(device_), *dit_file_);
      } else if (model_ == "hidream-o1") {
        o1_dit_ = std::make_unique<HiDreamO1DiT>(O1Config{}, device_, *dit_file_);
      } else {
        dit_ = std::make_unique<DiT>(DiTConfig{}, device_, *dit_file_);
      }
      break;
    case Stage::VAE:
      if (flux3) {
        flux2_vae_ = std::make_unique<Flux2VAE>(compat::from_aten_device(device_), *vae_file_);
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
  // Both pools (the vendored one and ATen's) hold free blocks at a phase
  // boundary; dropping the components' tensors only feeds the caches.
  if (device_.is_cuda()) {
    draw::allocator_empty_cache();
    c10::cuda::CUDACachingAllocator::emptyCache();
  }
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
    at::Tensor ref_rgb = compat::to_aten(params.ref_image);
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
      in.grid = compat::from_aten(grid);
      in.merged = compat::from_aten(vout.merged);
      for (auto &d : vout.deepstack) in.deepstack.push_back(compat::from_aten(d));
      const int64_t merged = vout.merged.size(0);
      auto [pos_out, neg_out] = te_->encode_pair(pos_ids, neg_ids, {}, {}, &in, &in);
      TEContext p = te_slice_context_with_images(pos_out.hidden, pos_ids, {{in.start, merged}});
      TEContext n = te_slice_context_with_images(neg_out.hidden, neg_ids, {{span(neg_ids), merged}});
      if (p.slots != n.slots) throw std::runtime_error("pos/neg image slots diverged");
      slots = p.slots;
      ctx_pos = compat::to_aten(p.context);
      ctx_neg = compat::to_aten(n.context);
    }
    // vae.encode(s) on the same resized pixels (nodes_qwen.py:173): RGB grows an opaque
    // alpha channel inside encode; process_latent_in lands right before the DiT sees it.
    at::Tensor pixels = ref_rgb.permute({0, 3, 1, 2}).to(device_);
    pixels = draw::create_pad(pixels, {0, 0, 0, 0, 0, static_cast<int64_t>(4) - pixels.size(1)}, 1.0);
    pixels = pixels * 2.0 - 1.0;
    VAE enc_vae(VAEConfig{}, device_, *vae_file_);
    // sd.py:1418 upcasts the encoder's output to vae_output_dtype (fp32) before it can
    // reach process_latent_in; keeping the encoder's bf16 would drag the norm tables and
    // every intermediate through bf16 rounding and move each processed element by an ulp.
    ref_latent_raw = enc_vae.encode(pixels).to(at::kFloat);
    if (dump_steps != nullptr) {
      std::map<std::string, Tensor> ref_dump;
      ref_dump.emplace("pixels", compat::from_aten(pixels.cpu()));
      ref_dump.emplace("mu", compat::from_aten(ref_latent_raw.cpu()));
      ref_dump.emplace("ctx_pos", compat::from_aten(ctx_pos.cpu()));
      ref_dump.emplace("ctx_neg", compat::from_aten(ctx_neg.cpu()));
      save_safetensors(std::string(dump_steps) + "/ref_stage.safetensors", ref_dump);
    }
  } else {
    pos_ids = tokenize_prompt(tok_, params.prompt);
    neg_ids = tokenize_prompt(tok_, params.negative);
    auto [pos_out, neg_out] = te_->encode_pair(pos_ids, neg_ids);
    ctx_pos = compat::to_aten(te_slice_context(pos_out.hidden, pos_ids));
    ctx_neg = compat::to_aten(te_slice_context(neg_out.hidden, neg_ids));
  }
  res.te_ms = ms_since(t0);
  // DiT + sampling phase. The DiT build (6.9 GB copy + WT transpose) is part of this
  // phase's timing: it happens once per image, per plan D4.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::DIT);  // builds the DiT: the 6.9 GB copy + WT transpose happen here
  // denoise=1 starts at sigma_max=1.0 with the raw noise (samplers.py:1223 skips the
  // empty-latent shift), so sampling runs in the VAE's own latent space (D1).
  at::Tensor noise =
      compat::to_aten(make_noise(params.seed, IntArrayRef(std::vector<int64_t>{1, 64, lh, lw})))
          .to(device_);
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
  // The sampler's denoise closure is draw::-typed; the qwen DiT stays on the ATen
  // types until the family moves, so the boundary borrows zero-copy both ways.
  auto denoise = [&](const Tensor &x, double sigma, const Tensor &ctx) {
    at::Tensor t = draw::create_tensor(
        {sigma}, at::TensorOptions().dtype(compat::to_aten_dtype(x.scalar_type()))
                     .device(compat::to_aten_device(x.device())));
    at::Tensor xa = compat::to_aten(x);
    at::Tensor ca = compat::to_aten(ctx);
    PrefixKV &cache =
        ca.const_data_ptr() == ctx_pos.const_data_ptr() ? pos_cache : neg_cache;
    at::Tensor out = dit_->forward(xa.to(at::kBFloat16), t,
                                   ca.to(at::kBFloat16), ref_latents,
                                   slots, &cache);
    if (dump_steps != nullptr) {
      const std::string tag = std::to_string(forward_index);
      std::map<std::string, Tensor> tensors;
      tensors.emplace("x", compat::from_aten(xa.cpu()));
      tensors.emplace("t", compat::from_aten(t.cpu()));
      tensors.emplace("ctx", compat::from_aten(compat::to_aten(ctx).cpu()));
      tensors.emplace("out", compat::from_aten(out.cpu()));
      if (!ref_latents.empty()) tensors.emplace("ref", compat::from_aten(ref_latents[0].cpu()));
      tensors.emplace("slots",
                      tensor(slots, TensorOptions().dtype_(DType::Int)));
      save_safetensors(std::string(dump_steps) + "/fwd_" + tag + ".safetensors", tensors);
    }
    forward_index++;
    return compat::from_aten(xa - out.to(at::kFloat) * sigma);  // CONST.calculate_denoised
  };
  res.latent_raw = sample(denoise,
                          compat::from_aten(ctx_pos), compat::from_aten(ctx_neg),
                          compat::from_aten(noise), sigmas, params.cfg);
  // The creation-family profile must print while the CUDA context is alive; the
  // process-exit destructor runs after ATen teardown and loses the event times.
  if (std::getenv("DRAW_PROFILE") != nullptr) draw::create_profile_dump();
  if (dump_steps != nullptr) {
    std::map<std::string, Tensor> latent_dump;
    latent_dump.emplace("latent_raw", compat::from_aten(compat::to_aten(res.latent_raw).cpu()));
    save_safetensors(std::string(dump_steps) + "/latent_raw.safetensors", latent_dump);
  }
  res.latent =
      compat::from_aten(QwenImage21Latent::process_out(compat::to_aten(res.latent_raw)));
  res.sample_ms = ms_since(t0);
  // VAE phase.
  t0 = std::chrono::steady_clock::now();
  enter(Stage::VAE);
  at::Tensor img =
      vae_->decode(compat::to_aten(res.latent)).to(at::kFloat).cpu();
  res.vae_ms = ms_since(t0);
  release_all();
  img = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);  // sd.py:513 process_output, in place
  res.png = encode_png(img);
  return res;
}
}  // namespace draw
