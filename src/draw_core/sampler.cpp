// Ported from ComfyUI comfy/model_sampling.py, comfy/samplers.py, comfy/k_diffusion/
// sampling.py and comfy/sample.py (GPL-3.0). The draw_core sampler over the
// platform-agnostic Tensor: same operand kinds, same schedules, same generator
// discipline as the ATen-era sampler.cpp this moved out of.
#include "draw_core/sampler.h"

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

Tensor make_noise(int64_t seed, IntArrayRef shape) {
  // sample.py:22-27: torch.manual_seed(seed) then randn on the CPU. ATen's global CPU
  // generator is the same MT19937, so this reproduces ComfyUI's noise bit for bit.
  manual_seed(static_cast<uint64_t>(seed));
  return randn_cpu(shape);
}

bool isclose_one(double cfg) {
  // math.isclose defaults: rel_tol=1e-9, abs_tol=0.0.
  return std::fabs(cfg - 1.0) <= 1e-9 * std::max(std::fabs(cfg), std::fabs(1.0));
}

Tensor sample(const DenoiseFn &denoise, const Tensor &context_pos, const Tensor &context_neg,
              const Tensor &noise, const std::vector<double> &sigmas, double cfg) {
  Tensor x = noise.to(DType::Float);
  // samplers.py:610-613: at cfg 1.0 the negative branch is dropped entirely.
  const bool single_forward = isclose_one(cfg);

  for (size_t i = 0; i + 1 < sigmas.size(); i++) {
    const double sigma_hat = sigmas[i];
    const Tensor cond_pred = denoise(x, sigma_hat, context_pos);
    Tensor denoised;
    if (single_forward) {
      denoised = cond_pred;
    } else {
      const Tensor uncond_pred = denoise(x, sigma_hat, context_neg);
      // cfg_function (samplers.py:598): uncond + (cond - uncond) * scale, on the denoised
      // predictions rather than the raw model outputs.
      denoised = add(uncond_pred, mul_s(sub(cond_pred, uncond_pred), cfg));
    }
    // to_d (sampling.py:63-64): python divides by append_dims(sigma) - a broadcast CUDA
    // tensor - so each element takes a true fp32 division. Feeding a C++ double scalar
    // instead goes through ATen's div-by-CPU-scalar fold into a reciprocal multiply,
    // which rounds 1 ulp differently from step 4 onward (sigma 1.0 hides it; 1/x is
    // exact there), so the divisor is materialized as the same broadcast tensor.
    const Tensor d =
        div(sub(x, denoised),
            tensor(std::vector<double>{sigma_hat}, x.options()).view({1, 1, 1, 1}));
    x = add(x, mul_s(d, sigmas[i + 1] - sigma_hat));
  }
  return x;
}

Tensor sample_batched(const PairDenoiseFn &denoise, const Tensor &noise,
                      const std::vector<double> &sigmas, double cfg) {
  // comfy's cfg1 optimization (samplers.py:621) switches to the batch-1 path at cfg≈1,
  // where this two-pass function's bits are wrong by construction - gate the misuse with
  // the same predicate the router uses (isclose_one), not a different tolerance band.
  if (isclose_one(cfg)) {
    throw std::runtime_error("sample_batched is the CFG batch-2 path; cfg≈1 must use sample()");
  }
  Tensor x = noise.to(DType::Float);
  for (size_t i = 0; i + 1 < sigmas.size(); i++) {
    const double sigma_hat = sigmas[i];
    const auto [cond_pred, uncond_pred] = denoise(x, sigma_hat);
    // cfg_function (samplers.py:609), on the denoised predictions - apply_model already
    // folded CONST.calculate_denoised before the chunk split (model_base.py:271,335).
    const Tensor denoised = add(uncond_pred, mul_s(sub(cond_pred, uncond_pred), cfg));
    // to_d's divisor is a broadcast CUDA tensor, not a C++ double scalar: the fold into a
    // reciprocal multiply rounds 1 ulp off from step 4 onward (see sample()).
    const Tensor d =
        div(sub(x, denoised),
            tensor(std::vector<double>{sigma_hat}, x.options()).view({1, 1, 1, 1}));
    x = add(x, mul_s(d, sigmas[i + 1] - sigma_hat));
  }
  return x;
}

// ModelSamplingDiscreteFlow.sigma (model_sampling.py:339-340): time_snr_shift(shift,
// timestep / multiplier). The scalar fold matches the reference operand kinds: div by
// the python int multiplier rides ATen's scalar path, the final division is
// tensor-by-tensor (correctly rounded on any device).
static Tensor discrete_flow_sigma(const Tensor &timestep, double shift, double multiplier) {
  Tensor t = div_s(timestep, multiplier);
  return mul_s(t, shift) / (add_s(mul_s(t, shift - 1.0), 1.0));
}

std::vector<double> normal_sigmas(double shift, int steps) {
  // set_parameters (model_sampling.py:319-323) builds the 1000-entry table on CPU, and
  // the BasicScheduler path reads it before any device move - the whole schedule stays
  // CPU (the CUDA fold of div-by-scalar is a reciprocal multiply and differs in the last
  // ulp, which is exactly what the fixture pins).
  Tensor ts = arange(1, 1001, TensorOptions().dtype_(DType::Float));
  Tensor buffer = discrete_flow_sigma(ts, shift, 1000.0);
  const Tensor start = buffer[buffer.size(0) - 1] * 1000.0;
  const Tensor end = buffer[0] * 1000.0;
  // append_zero drops out only when sigma(sigma_min) sits inside math.isclose's
  // 1e-5 band (samplers.py:691-693).
  const double sigma_end = discrete_flow_sigma(end, shift, 1000.0).item<double>();
  bool append_zero = true;
  int n = steps;
  if (std::fabs(sigma_end) <= std::max(1e-9 * std::fabs(sigma_end), 1e-5)) {
    n += 1;
    append_zero = false;
  }
  const Tensor timesteps = linspace(start, end, n, TensorOptions().dtype_(DType::Float));
  std::vector<double> sigs;
  sigs.reserve(static_cast<size_t>(n) + 1);
  for (int i = 0; i < n; i++) {
    sigs.push_back(discrete_flow_sigma(timesteps[static_cast<int64_t>(i)], shift, 1000.0)
                       .item<double>());
  }
  if (append_zero) sigs.push_back(0.0);
  return sigs;
}

Tensor sample_lcm(const std::function<Tensor(const Tensor &x, double sigma)> &denoise,
                  const Tensor &noise, const std::vector<double> &sigmas, uint64_t seed,
                  double noise_scale, double clip_std, Device device) {
  // outer_sample (samplers.py:1272-1273) casts both to device fp32; the empty latent
  // skips process_latent_in and CONST.noise_scaling does the sigma blending (the
  // max_denoise flag is dead for CONST).
  const Tensor latent = zeros(noise.sizes(), TensorOptions().dtype_(DType::Float).device_(device));
  const auto noise_scaling = [noise_scale](const Tensor &sigma, const Tensor &n,
                                           const Tensor &base) {
    return add(mul(sigma, mul_s(n, noise_scale)),
               mul(rsub(sigma, 1.0), base));
  };
  // default_noise_sampler (k_diffusion/sampling.py:78-88): one device generator, seeded
  // once, drawing every step's tensor in sequence.
  Generator generator = make_generator(device.index >= 0 ? device.index : 0);
  seed_generator(generator, seed);

  const int64_t n_steps = static_cast<int64_t>(sigmas.size()) - 1;
  Tensor sigmas_t =
      tensor(std::vector<float>(sigmas.begin(), sigmas.end()),
             TensorOptions().dtype_(DType::Float))
          .to(device);
  // KSAMPLER.sample (samplers.py:1004): the run starts from sigma0-noised noise, before
  // the loop ever sees it.
  Tensor x = noise_scaling(sigmas_t[0], noise.to(DType::Float).to(device), latent);
  for (int64_t i = 0; i < n_steps; i++) {
    x = denoise(x, sigmas[static_cast<size_t>(i)]);
    if (sigmas[static_cast<size_t>(i) + 1] > 0.0) {
      Tensor step_noise = randn_cuda(x.sizes(), generator, device);
      if (clip_std > 0.0) {
        const Tensor clip_val = scalar_tensor(clip_std, x.options()) * step_noise.std();
        step_noise = clamp_t(step_noise, -clip_val, clip_val);
      }
      // s_noise == s_noise_end == 1.0 in the anchor workflow: the per-step lerp never
      // leaves the no-multiply branch (sampling.py:1147-1149).
      x = noise_scaling(sigmas_t[i + 1], step_noise, x);
    }
  }
  return x;
}

VaeDecodeMode parse_vae_decode(const std::string &mode) {
  if (mode == "untiled") return VaeDecodeMode::Untiled;
  if (mode == "tiled") return VaeDecodeMode::Tiled;
  if (mode == "auto") return VaeDecodeMode::Auto;
  throw std::runtime_error("unknown --vae-decode mode " + mode + " (untiled|tiled|auto)");
}

}  // namespace draw
