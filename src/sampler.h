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

/** Which decode leg produces the klein VAE's bytes (sd.py:1417-1474). Auto mirrors
 *  comfy's runtime contract - untiled first, decode_tiled_ only on a real OOM - so its
 *  bytes are environment-dependent whenever the fallback fires; the anchor lines pin
 *  Untiled explicitly instead of freezing one environment's accident. */
enum class VaeDecodeMode { Untiled, Tiled, Auto };

/** The --vae-decode value grammar: the three mode words, nothing else. */
VaeDecodeMode parse_vae_decode(const std::string &mode);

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
  // The klein VAE's decode leg (qwen21/o1 have a single leg and reject Tiled).
  VaeDecodeMode vae_decode = VaeDecodeMode::Auto;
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

/** Both branch predictions from ONE model call: (cond, uncond) in the pair, regardless of
 *  the rows' order inside the caller's batch (comfy's calc_cond_batch runs row 0 as the
 *  uncond - see the flux3 pipeline closure). */
using PairDenoiseFn = std::function<std::pair<at::Tensor, at::Tensor>(
    const at::Tensor &x, double sigma)>;

/** The same euler + cfg_function chain, with each step's two conditionings evaluated in
 *  one batched forward. Not a bitwise-neutral transform of sample(): the doubled GEMM/SDPA
 *  shapes change kernel reductions, so this is only for chains anchored against the
 *  reference's batched path (the flow_map=false flux3 base). */
at::Tensor sample_batched(const PairDenoiseFn &denoise, const at::Tensor &noise,
                          const std::vector<double> &sigmas, double cfg);

/** normal_scheduler (samplers.py:682-704) over ModelSamplingDiscreteFlow: everything
 *  runs on CPU (the BasicScheduler object is fresh and never device-moved, so its sigma
 *  buffer and the linspace stay there), every value passes through python's float(), and
 *  the trailing 0 only shows when sigma(sigma_min) escapes math.isclose's 1e-5 band. */
std::vector<double> normal_sigmas(double shift, int steps);

/** sample_lcm (k_diffusion/sampling.py:1121-1152) with CONST.noise_scaling: each step
 *  takes the denoised prediction as the new x, redraws seed-streamed CUDA noise (one
 *  generator for the whole run, default_noise_sampler), optionally clamps it to
 *  +/- clip_std * noise.std(), and re-noises sigma_next * (noise_scale * noise) +
 *  (1 - sigma_next) * x. The per-call denoise closure folds CONST.calculate_denoised and
 *  owns the model's timestep convention (the O1 forward takes sigma*1000 and rescales
 *  the denoise by sigma itself). */
at::Tensor sample_lcm(const std::function<at::Tensor(const at::Tensor &x, double sigma)> &denoise,
                      const at::Tensor &noise, const std::vector<double> &sigmas, uint64_t seed,
                      double noise_scale, double clip_std, at::Device device);

}  // namespace draw
