// Ported from ComfyUI comfy/model_sampling.py, comfy/samplers.py, comfy/k_diffusion/
// sampling.py and comfy/sample.py (GPL-3.0).
#pragma once

#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

namespace draw {

struct SampleParams {
  std::string prompt, negative;
  // Sentinels only: the real defaults are set by the CLI / HTTP layer before this is
  // built, because cfg 1.0 silently takes the single-forward path and seed 0 is valid.
  int width = 1024, height = 1024, steps = 25;
  double cfg = 1.0;
  int64_t seed = 0;
  // Reference image, [1, H, W, 3] fp32 0-1 on the CPU (LoadImage's layout). Undefined
  // means txt2img; the pipeline resizes to the node's 1024-resolution grid, runs it
  // through the vision tower and the VAE, and splices both into the sequence.
  at::Tensor ref_image;
  // tEXt chunks for the output PNG (SaveImage's PngInfo prompt metadata).
  std::vector<std::pair<std::string, std::string>> png_text;
};

/**
 * samplers.py:645-652 over ModelSamplingFlux's 10000-entry sigma table
 * (model_sampling.py:413-437): sigma(t) = e^mu / (e^mu + (1/t - 1)), then
 * simple_scheduler's strided subsample plus a trailing 0.
 *
 * The table is float32 in ComfyUI, so the values are computed in float32 here too — the
 * fixture compares bit for bit.
 */
std::vector<double> simple_sigmas(double shift, int steps, int timesteps = 10000);

/** sample.py:9-30: the CPU global generator, fp32, same shape as the latent. */
at::Tensor make_noise(int64_t seed, at::IntArrayRef shape);

/** samplers.py:610: math.isclose(cfg, 1.0) with the default rel_tol=1e-9. */
bool isclose_one(double cfg);

using DenoiseFn = std::function<at::Tensor(const at::Tensor &x, double sigma,
                                           const at::Tensor &context)>;

/**
 * k_diffusion's sample_euler (sampling.py:190-214) with ComfyUI's CONST sampling and
 * cfg_function: each step runs the DiT once per conditioning (twice unless cfg == 1.0),
 * combines the denoised predictions, and steps in fp32.
 */
at::Tensor sample(const DenoiseFn &denoise, const at::Tensor &context_pos,
                  const at::Tensor &context_neg, const at::Tensor &noise,
                  const std::vector<double> &sigmas, double cfg);

}  // namespace draw
