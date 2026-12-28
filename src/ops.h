// Ported from ComfyUI comfy/ldm/flux/{layers,math}.py, comfy/ldm/qwen_image21/model.py,
// comfy/ldm/wan/vae.py and comfy_kitchen (Apache-2.0) backends/eager/{adaln,rope}.py.
#pragma once

#include <utility>
#include <vector>

#include <torch/torch.h>

namespace draw {

/** ATen/SDPBackend.h values in comfy.ops's SDPA_BACKEND_PRIORITY order (ops.py:70):
 *  flash first, cudnn second. ATen's built-in default puts cudnn fourth, so for any call
 *  that flash refuses the reference lands on cudnn attention while a default-order
 *  dispatch picks mem-efficient - different kernels, different bits. comfy.ops also
 *  bypasses the priority wrapper entirely for small inputs (ops.py:74: < 128K elements
 *  runs on the plain global order), which matters for the short text segments of the
 *  reference-image path - mirror both branches. The guard restores the library default. */
class SdpPriority {
 public:
  explicit SdpPriority(int64_t nelements) {
    small_ = nelements < int64_t{1024} * 128;
    if (!small_) at::globalContext().setSDPPriorityOrder({1, 3, 2, 0});
  }
  ~SdpPriority() {
    if (!small_) at::globalContext().setSDPPriorityOrder({1, 2, 0, 3, 4});
  }
  SdpPriority(const SdpPriority &) = delete;
  SdpPriority &operator=(const SdpPriority &) = delete;

 private:
  bool small_ = false;
};

/** flux/layers.py:29-48: sinusoidal timestep embedding, scaled by time_factor=1000. */
at::Tensor timestep_embedding(const at::Tensor &t, int dim, double max_period = 10000.0,
                              double time_factor = 1000.0);

/**
 * flux/math.py:17-29: the 2x2 rotation matrix for one rope axis.
 * `pos` [..., ] -> [..., dim/2, 2, 2] float32, computed in float64 like the reference.
 */
at::Tensor rope_pos(const at::Tensor &pos, int dim, int theta);

/**
 * flux/layers.py:12-26: rope over the three position axes, concatenated along the pair
 * axis and given the leading head dimension the attention broadcasts against.
 * ids [B, N, n_axes] -> [B, 1, N, sum(axes_dim)/2, 2, 2].
 */
at::Tensor embed_nd(const at::Tensor &ids, const std::vector<int> &axes_dim, int theta);

/** eager/rope.py:7-13: rotate `x` by the interleaved-pair matrix `pe`, back to x's dtype. */
at::Tensor apply_rope1(const at::Tensor &x, const at::Tensor &pe);

/** eager/rope.py:110-118: F.rms_norm in x's dtype, then apply_rope1. */
std::pair<at::Tensor, at::Tensor> rms_rope(const at::Tensor &q, const at::Tensor &k,
                                           const at::Tensor &pe, const at::Tensor &q_scale,
                                           const at::Tensor &k_scale, double eps);

/** eager/adaln.py:7-10: layer_norm(x, eps) * (1 + scale) + shift. */
at::Tensor adaln(const at::Tensor &x, const at::Tensor &scale, const at::Tensor &shift, double eps);

/** qwen_image21/model.py:18-25: the stored weight is (scale - 1); the norm runs in fp32. */
at::Tensor zero_centered_rms(const at::Tensor &x, const at::Tensor &w, double eps);

/** F.rms_norm with the weight cast to x's dtype (comfy/rmsnorm.py:6-11). */
at::Tensor rms_norm_fp32(const at::Tensor &x, const at::Tensor &w, double eps);

/**
 * wan/vae.py:50-61: F.normalize(x, dim=1) * sqrt(dim) * gamma. ATen has no l2_normalize,
 * so this is div by clamp_min(l2 norm, 1e-12) — F.normalize's own epsilon.
 */
at::Tensor vae_rms_norm(const at::Tensor &x, const at::Tensor &gamma, double dim);

}  // namespace draw
