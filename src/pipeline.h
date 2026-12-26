// The txt2img pipeline (plan D1) with component-phased VRAM residency (plan D4).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "dit.h"
#include "sampler.h"
#include "safetensors.h"
#include "te.h"
#include "tokenizer.h"
#include "vae.h"
#include "vision.h"

namespace draw {

/** Either a directory that directly holds diffusion_models/text_encoders/vae or a ComfyUI
 *  tree that has them under models/. Every consumer of the weight files resolves through
 *  this, so the dump subcommands get the same fallback the Pipeline has. */
std::string weights_root(const std::string &models_dir);

/** TextEncodeQwenImage21's resize target for a reference image (nodes_qwen.py:171-176):
 *  aspect-preserving at resolution^2 (1024 here), on 32-multiples, floor 32. The empty
 *  latent is sized from this target, so the server derives request dimensions from it;
 *  generate() only accepts references already at it (the lanczos resize is unported). */
std::pair<int64_t, int64_t> ref_target_size(int64_t width, int64_t height);

/** SaveImage's PNG bytes: (1, 4, H, W) fp32 in [0, 1] -> an RGBA 8-bit PNG identical to
 *  PIL's (nodes.py:1698-1699 rounding + PngImagePlugin/ZipEncode.c compression). Exported
 *  so the fixture tests can gate on md5 equality, not just SSIM. */
std::vector<uint8_t> encode_png(const at::Tensor &img01);

struct GenResult {
  std::vector<uint8_t> png;  // RGBA 8-bit PNG, the SaveImage encoding
  int64_t seed = 0;
  double te_ms = 0;       // both prompt encodings
  double sample_ms = 0;   // the DiT build (weight copy + WT transpose) plus the euler loop
  double vae_ms = 0;
  at::Tensor latent_raw;  // (1, 64, H/16, W/16) fp32, the sampler's own space
  at::Tensor latent;      // the same latent after process_out, the VAE's input
};

/**
 * Entering a stage drops every other component's GPU tensors and empty_cache()s first,
 * so the peak footprint is one component; generate() ends with release_all(), which is
 * what the server's memory_allocated baseline assertion leans on.
 */
class Pipeline {
 public:
  Pipeline(const std::string &models_dir, const std::string &tokenizer_dir, at::Device device);

  GenResult generate(const SampleParams &params);

 private:
  enum class Stage { TE, DIT, VAE };
  void enter(Stage stage);
  void release_all();

  std::string models_dir_;
  at::Device device_;
  Qwen2Tokenizer tok_;
  // The mmaps stay for the page cache across generations; only the GPU components cycle.
  std::unique_ptr<SafeFile> te_file_, dit_file_, vae_file_;
  std::unique_ptr<Qwen3VL8B> te_;
  std::unique_ptr<DiT> dit_;
  std::unique_ptr<VAE> vae_;
};

}  // namespace draw
