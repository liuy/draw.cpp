// Ported from ComfyUI comfy/ldm/modules/diffusionmodules/model.py (Decoder fused path +
// ResnetBlock/Upsample strip kernels, GPL-3.0) and comfy/ldm/models/autoencoder.py
// (AutoencoderKL with batch_norm_latent, GPL-3.0): the FLUX.2 VAE that FLUX.3 Klein ships.
// The reference decode runs at fp16 through forward_fused, whose strip_conv / strip_rows /
// halve_in_place row strips and kitchen fused group-norm kernels decide the cudnn conv
// problems and therefore the bits - the strips are load-bearing, not an optimization.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include <torch/torch.h>

#include "safetensors.h"

namespace draw {

/** Stage capture sink over the decode chain; names follow the reference module
 *  boundaries (dump_flux2_vae.py's hook set). */
using Flux2StageSink = std::function<void(const std::string &, const at::Tensor &)>;

/** The checkpoint's dispatch key (comfy/sd.py:731-737): "bn.running_mean" selects
 *  AutoencoderKL(batch_norm_latent, fused_norm) and doubles the ratios to /16. */
class Flux2VAE {
 public:
  Flux2VAE(at::Device device, SafeFile &weights);
  ~Flux2VAE();

  /** [1, 128, h, w] fp32 latent -> (1, 3, 16h, 16w) fp32 image in [-1, 1] on the CPU, the
   *  exact VAEDecode chain: fp16 cast, bn denorm, 2x2 unpatchify, post_quant_conv, the
   *  fused fp16 Decoder, then the fp32 CPU cast (sd.py:1442-1446). */
  at::Tensor decode(const at::Tensor &latent) const;
  /** decode() with the stage sink wired at the reference hook boundaries. */
  at::Tensor decode(const at::Tensor &latent, const Flux2StageSink &sink) const;

  /** [1, H, W, 3] fp32 in [0, 1] on the CPU -> [1, 128, H/16, W/16] fp32 on the GPU, the
   *  ReferenceMultiLatent entry (nodes_edit_model.py:73 vae.encode): the /16 center crop
   *  (crop_input default, sd.py:549), process_input (*2-1, the SD branch default), fp16
   *  cast, the fused Encoder, quant_conv, the gaussian mean, 2x2 patchify, then the
   *  batch-norm pass (autoencoder.py:203-216). */
  at::Tensor encode(const at::Tensor &image) const;

  /** VAE.decode's tiled fallback (sd.py:1459-1466 -> decode_tiled_ sd.py:1322-1340): the
   *  (32,128) / (128,32) / (64,64) latent-tile passes at overlap 16, averaged in fp32.
   *  ComfyUI takes this path when the untiled decode OOMs - which is exactly what
   *  happened for the klein i2i anchor render. Returns the raw [-1, 1] fp32 CPU image. */
  at::Tensor decode_tiled(const at::Tensor &latent) const;

  int upscale() const { return 16; }

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace draw
