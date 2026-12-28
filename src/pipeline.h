// The txt2img pipeline (plan D1) with component-phased VRAM residency (plan D4).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

#include "qwen_dit.h"
#include "flux2_vae.h"
#include "flux3_dit.h"
#include "o1_dit.h"
#include "sampler.h"
#include "safetensors.h"
#include "te.h"
#include "tokenizer.h"
#include "qwen_vae.h"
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

/** SaveImage's PNG bytes: (1, C in {3, 4}, H, W) fp32 in [0, 1] -> an RGB(A) 8-bit PNG
 *  identical to PIL's (nodes.py rounding + PngImagePlugin/ZipEncode.c compression).
 *  Exported so the fixture tests can gate on md5 equality, not just SSIM. */
std::vector<uint8_t> encode_png(const at::Tensor &img01);

/** The full SaveImage form: compress_level (SaveImage passes 4), truncate (the current
 *  nodes.py does 255*image -> clip -> astype(uint8), no round), and tEXt chunks (the
 *  prompt metadata PngInfo). The 1-arg call is the qwen21 fixture form (level 6, round,
 *  no text). */
std::vector<uint8_t> encode_png(const at::Tensor &img01, int compress_level, bool truncate,
                                const std::vector<std::pair<std::string, std::string>> &text = {});

/** comfy/utils.py:1131-1146's torch>=2.12 branch for 3-channel, no-alpha images: lanczos
 *  resampling runs on the CPU in float32 (aten's _upsample_lanczos2d_aa, the kernel
 *  torch.nn.functional.interpolate(mode="lanczos") dispatches to) and clamps to [0, 1].
 *  Shared by the flux3 reference chain and the O1 edit-mode ViT leg. */
at::Tensor flux3_lanczos(const at::Tensor &samples, int64_t width, int64_t height);

/** HiDream-O1's VAEDecode on the pixel-space checkpoint: the latent IS RGB in [-1,1]
 *  (HiDreamO1Pixel process_out is identity) and the "VAE" is the identity
 *  PixelspaceConversionVAE - but the pixel_space_vae branch leaves working_dtypes at
 *  the [bf16, fp32] default, so vae_dtype picks bf16 on Ada and the pixels round
 *  through bf16 before landing back in fp32 for sd.py:540's (x+1)/2 clamp. Exported
 *  because that bf16 detour is load-bearing for the PNG md5 gate. */
at::Tensor o1_pixels(const at::Tensor &latent_raw);

/** sampler.h's VaeDecodeMode from the --vae-decode word; throws listing the vocabulary. */
VaeDecodeMode parse_vae_decode(const std::string &mode);

/** The HiDream-O1 edit-mode reference chain (conditioning.py prepare_ref_images over the
 *  official edit subgraph): the raw decoded ref (1, H, W, 3) fp32 0-1 plus the
 *  ImageScaleToTotalPixels target dims decide everything below. The 32-patch stream and
 *  the ViT-side tensors land in the dtypes the model boundary sees (the conds' cast to
 *  the inference dtype rounds both through bf16). One reference image, like the
 *  subgraph's single LoadImage slot the anchor renders. */
struct O1Ref {
  int64_t target_w = 0, target_h = 0;  // floor32 of the scaled ref (EmptyHiDreamO1LatentImage)
  at::Tensor patches;                  // (1, N, 3*32*32) bf16 CUDA, the ref pixel stream
  at::Tensor pixel_values;             // (grid_h*grid_w, 1536) bf16 CUDA, the ViT input
  at::Tensor grid;                     // (1, 3) long CUDA, row = (t, gh, gw) patch grid
  int64_t vit_gh = 0, vit_gw = 0;      // merged grid = grid / 2
  int64_t vit_tokens = 0;              // vit_gh * vit_gw image_pad rows per ref
  int64_t ref_hp = 0, ref_wp = 0;      // the 32-patch grid of the patch stream
};
O1Ref o1_prepare_ref(const at::Tensor &ref_image, at::Device device);

struct GenResult {
  std::vector<uint8_t> png;  // RGBA 8-bit PNG, the SaveImage encoding
  int64_t seed = 0;
  double te_ms = 0;       // both prompt encodings (0 for hidream-o1: tokenizer-only)
  double sample_ms = 0;   // the DiT build (weight copy + WT transpose) plus the euler loop
  double vae_ms = 0;
  at::Tensor latent_raw;  // fp32 sampler state: (1, 64, H/16, W/16), or (1, 3, H, W)
                          // pixel-space [-1,1] for hidream-o1
  at::Tensor latent;      // the same latent after process_out, the VAE's input
};

/**
 * Entering a stage drops every other component's GPU tensors and empty_cache()s first,
 * so the peak footprint is one component; generate() ends with release_all(), which is
 * what the server's memory_allocated baseline assertion leans on.
 *
 * model "flux3-klein" switches the component family: the Qwen3-VL-4B TE (chat template
 * padded to 80), the Flux3 DiT and the FLUX.2 VAE. "hidream-o1" is LM-as-DiT over raw
 * pixels: no TE weights (tokenizer-only conditioning), no VAE weights (identity decode),
 * LCM sampling over the dev template's constants with the prefix-KV cache. The files
 * keep the diffusion_models/text_encoders/vae layout under --models-dir; the klein names
 * are fixed in this build (see AGENTS.md). */
class Pipeline {
 public:
     Pipeline(std::string models_dir, const std::string &tokenizer_dir, at::Device device,
            std::string model = "qwen21");

     GenResult generate(const SampleParams &params);

 private:
  enum class Stage { TE, DIT, VAE };
  void enter(Stage stage);
  void release_all();
  GenResult generate_flux3(const SampleParams &params);
  GenResult generate_o1(const SampleParams &params);

  std::string models_dir_;
  std::string model_;
  at::Device device_;
  Qwen2Tokenizer tok_;
  // The mmaps stay for the page cache across generations; only the GPU components cycle.
  std::unique_ptr<SafeFile> te_file_, dit_file_, vae_file_;
  std::unique_ptr<Qwen3VL8B> te_;
  std::unique_ptr<DiT> dit_;
  std::unique_ptr<VAE> vae_;
  std::unique_ptr<Flux3DiT> flux3_dit_;
  std::unique_ptr<Flux2VAE> flux2_vae_;
  std::unique_ptr<HiDreamO1DiT> o1_dit_;
};

}  // namespace draw
