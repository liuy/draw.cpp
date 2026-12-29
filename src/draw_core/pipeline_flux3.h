// FLUX.3 Klein's pipeline family on the fat-Tensor stack: the TE phase, the
// flow-map (distilled) and batched-CFG (base) sampling legs, and the FLUX.2
// VAE decode - the draw_core vertical slice. Compile units here see only the
// platform-agnostic Tensor API (tensor.h) and the family model headers whose
// surfaces moved to it; the CMake include audit enforces that.
#pragma once

#include <memory>
#include <string>

#include "draw_core/png.h"
#include "draw_core/sampler.h"
#include "flux2_vae.h"
#include "flux3_dit.h"
#include "text_encode.h"
#include "safetensors.h"
#include "te.h"
#include "tokenizer.h"

namespace draw::core {

/** comfy/utils.py:1131-1146's torch>=2.12 branch for 3-channel, no-alpha images: lanczos
 *  resampling runs on the CPU in float32 (up_lanczos2d_aa) and clamps to [0, 1]. Shared
 *  by the flux3 reference chain (and, after the families move, the O1 edit-mode leg). */
Tensor flux3_lanczos(const Tensor &samples, int64_t width, int64_t height);

/** The klein pipeline over one model directory: "flux3-klein" (distilled flow map) or
 *  "flux3-klein-base" (50-step CFG batch-2). Component-phased VRAM residency like the
 *  skeleton Pipeline: entering a stage drops the previous one and drains the pool, so
 *  the peak footprint is one component. */
class Flux3Pipeline {
 public:
  Flux3Pipeline(std::string models_dir, const std::string &tokenizer_dir, Device device,
                std::string model);

  GenResult generate(const SampleParams &params);

 private:
  enum class Stage { TE, DIT, VAE };
  void enter(Stage stage);
  void release_all();

  std::string models_dir_;
  std::string model_;
  Device device_;
  Qwen2Tokenizer tok_;
  // The mmaps stay for the page cache across generations; only the GPU components cycle.
  std::unique_ptr<SafeFile> te_file_, dit_file_, vae_file_;
  std::unique_ptr<Qwen3VL8B> te_;
  std::unique_ptr<Flux3DiT> flux3_dit_;
  std::unique_ptr<Flux2VAE> flux2_vae_;
};

}  // namespace draw::core
