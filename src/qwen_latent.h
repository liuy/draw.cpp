// Ported from ComfyUI comfy/latent_formats.py:931-982 (QwenImage21, GPL-3.0).
#pragma once

#include "tensor.h"

namespace draw {

/** Qwen-Image-2.1's latent space: 64 channels, /16 spatially, per-channel mean and std. */
struct QwenImage21Latent {
  static constexpr int channels = 64;
  static constexpr int spatial_downscale = 16;

  static Tensor mean(Device device, DType dtype);
  static Tensor std(Device device, DType dtype);

  static Tensor process_in(const Tensor &latent);
  static Tensor process_out(const Tensor &latent);
};

}  // namespace draw
