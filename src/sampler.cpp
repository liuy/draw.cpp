// Ported from ComfyUI comfy/model_sampling.py, comfy/samplers.py, comfy/k_diffusion/
// sampling.py and comfy/sample.py (GPL-3.0).
#include "sampler.h"

#include <cmath>
#include <stdexcept>

namespace draw {

std::vector<double> simple_sigmas(double shift, int steps, int timesteps) {
  if (steps <= 0) throw std::runtime_error("steps must be positive");
  // model_sampling.py:413-414 with sigma=1.0. ComfyUI keeps the 10000-entry table in
  // float32, so the arithmetic here is float32 as well: the fixture is compared bit for
  // bit and a double table would differ in the last few bits.
  const float emu = static_cast<float>(std::exp(shift));
  // ATen evaluates `python_scalar / tensor` as rdiv, i.e. reciprocal(tensor) * scalar, not
  // as a division. Writing `emu / den` here lands a ulp off the reference on ~10 of the
  // 25 entries; `emu * (1.0f / den)` is what torch actually does.
  const auto sigma = [emu](float t) { return emu * (1.0f / (emu + (1.0f / t - 1.0f))); };

  // samplers.py:645-652: stride through the table from the top end, then append 0.
  const double ss = static_cast<double>(timesteps) / static_cast<double>(steps);
  std::vector<double> sigs;
  sigs.reserve(static_cast<size_t>(steps) + 1);
  for (int x = 0; x < steps; x++) {
    const int idx = timesteps - 1 - static_cast<int>(static_cast<double>(x) * ss);
    const float t = static_cast<float>(idx + 1) / static_cast<float>(timesteps);
    sigs.push_back(static_cast<double>(sigma(t)));
  }
  sigs.push_back(0.0);
  return sigs;
}

at::Tensor make_noise(int64_t seed, at::IntArrayRef shape) {
  // sample.py:22-27: torch.manual_seed(seed) then randn on the CPU. ATen's global CPU
  // generator is the same MT19937, so this reproduces ComfyUI's noise bit for bit.
  at::manual_seed(static_cast<uint64_t>(seed));
  return at::randn(shape, at::TensorOptions().dtype(at::kFloat));
}

bool isclose_one(double cfg) {
  // math.isclose defaults: rel_tol=1e-9, abs_tol=0.0.
  return std::fabs(cfg - 1.0) <= 1e-9 * std::max(std::fabs(cfg), std::fabs(1.0));
}

at::Tensor sample(const DenoiseFn &denoise, const at::Tensor &context_pos,
                  const at::Tensor &context_neg, const at::Tensor &noise,
                  const std::vector<double> &sigmas, double cfg) {
  at::Tensor x = noise.to(at::kFloat);
  // samplers.py:610-613: at cfg 1.0 the negative branch is dropped entirely.
  const bool single_forward = isclose_one(cfg);

  for (size_t i = 0; i + 1 < sigmas.size(); i++) {
    const double sigma_hat = sigmas[i];
    const at::Tensor cond_pred = denoise(x, sigma_hat, context_pos);
    at::Tensor denoised;
    if (single_forward) {
      denoised = cond_pred;
    } else {
      const at::Tensor uncond_pred = denoise(x, sigma_hat, context_neg);
      // cfg_function (samplers.py:598): uncond + (cond - uncond) * scale, on the denoised
      // predictions rather than the raw model outputs.
      denoised = uncond_pred + (cond_pred - uncond_pred) * cfg;
    }
    // to_d (sampling.py:63-64): python divides by append_dims(sigma) - a broadcast CUDA
    // tensor - so each element takes a true fp32 division. Feeding a C++ double scalar
    // instead goes through ATen's div-by-CPU-scalar fold into a reciprocal multiply,
    // which rounds 1 ulp differently from step 4 onward (sigma 1.0 hides it; 1/x is
    // exact there), so the divisor is materialized as the same broadcast tensor.
    const at::Tensor d = (x - denoised) /
                         at::tensor({sigma_hat}, x.options()).view({1, 1, 1, 1});
    x = x + d * (sigmas[i + 1] - sigma_hat);
  }
  return x;
}

}  // namespace draw
