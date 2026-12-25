// Ported from ComfyUI comfy/latent_formats.py:931-982 (QwenImage21, GPL-3.0).
#pragma once

#include <torch/torch.h>

namespace draw {

/** Qwen-Image-2.1's latent space: 64 channels, /16 spatially, per-channel mean and std. */
struct QwenImage21Latent {
  static constexpr int channels = 64;
  static constexpr int spatial_downscale = 16;

  static at::Tensor mean(at::Device device, at::ScalarType dtype);
  static at::Tensor std(at::Device device, at::ScalarType dtype);

  static at::Tensor process_in(const at::Tensor &latent);
  static at::Tensor process_out(const at::Tensor &latent);
};

}  // namespace draw
