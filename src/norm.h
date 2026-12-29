// The norm C family (de-libtorch round 7): the at::rms_norm / at::layer_norm /
// at::group_norm / at::batch_norm(eval) call sites, executed by the raw-ptr
// kernels in kernels.cu instead of the ATen dispatches. Every function is
// bitwise the ATen call it replaces inside the claimed regime (documented per
// function) and falls back to that exact ATen call outside it.
// DRAW_OPS_NORM=0 routes everything to ATen (production escape hatch, read per
// call like the other DRAW_* flags).
#pragma once

#include <torch/torch.h>

namespace draw {

/** at::rms_norm(x, normalized_shape, weight, eps) for bf16/fp32 CUDA x with the
 *  last-dim normalized shape: ATen's vectorized_layer_norm_kernel contract
 *  (rms branch) replicated on the (32,4)-thread geometry. Claims only the
 *  surveyed forms (N % 4 == 0, N <= 2^24, 4-element-aligned pointers, defined
 *  same-dtype weight, contiguous memory format); everything else - including
 *  the channels-last composite and the dtype-mismatch composite ATen itself
 *  routes differently - returns at::rms_norm verbatim. */
at::Tensor norm_rms_norm(const at::Tensor &x, at::IntArrayRef normalized_shape,
                         const at::Tensor &weight, double eps);

/** at::layer_norm(x, normalized_shape, weight, bias, eps) for bf16/fp32 CUDA x
 *  with a last-dim normalized shape; weight/bias either both defined (the
 *  vision tower's affine form, applied as one fma like ATen's -fmad build) or
 *  both undefined (the adaln form). */
at::Tensor norm_layer_norm(const at::Tensor &x, at::IntArrayRef normalized_shape,
                           const at::Tensor &weight, const at::Tensor &bias, double eps);

/** at::group_norm(x, groups, weight, bias, eps) for fp16 CUDA 4-D x with
 *  fp16 affine weights: ATen's fp16 two-kernel chain (WelfordOps moments with
 *  the eps pre-rounded to fp16, then the fused a/b params and the fma apply).
 *  The output is NCHW contiguous, exactly like ATen's empty_like(Contiguous). */
at::Tensor norm_group_norm(const at::Tensor &x, int64_t groups, const at::Tensor &weight,
                           const at::Tensor &bias, double eps);

/** at::batch_norm(x, nullopt, nullopt, running_mean, running_var, false,
 *  momentum, eps, true) for fp16 CUDA contiguous NCHW x with fp16 running
 *  stats: the native eval chain (weight/bias undefined kills the cudnn backend
 *  in ATen's own selector), out = fp16(fma(x - mean, rsqrtf(var + eps), 0)). */
at::Tensor norm_batch_norm_eval(const at::Tensor &x, const at::Tensor &running_mean,
                                const at::Tensor &running_var, double eps);

/** Routing counters so tests can pin that the kernels are actually taken (a
 *  silent ATen fallback would pass every bitwise comparison). */
struct NormRouteStats {
  long rms = 0;
  long layer_norm = 0;
  long group_norm = 0;
  long batch_norm = 0;
  long fallback = 0;  // any ATen route, including DRAW_OPS_NORM=0
};
const NormRouteStats &norm_route_stats();
}  // namespace draw
