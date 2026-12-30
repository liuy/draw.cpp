// The norm C family (de-libtorch round 7): the rms_norm / layer_norm /
// group_norm / batch_norm(eval) call sites, executed by the raw-ptr kernels
// replicating ATen's vectorized_layer_norm_kernel contracts (block geometry,
// Welford FMA chain, the rsqrtf rounding) - see docs/de-libtorch.md section 14
// and the header comment there for the bit-level receipts. The closing round
// moved the face to the fat Tensor; unclaimed forms throw (production shapes
// are pinned by the route counters and the anchors).
#pragma once

#include "tensor.h"

namespace draw {

/** rms_norm(x, normalized_shape, weight, eps) for bf16/fp32 CUDA x with the
 *  single-entry normalized shape and the affine weight. */
Tensor norm_rms_norm(const Tensor &x, const IntArrayRef &normalized_shape,
                     const Tensor &weight, double eps);

/** layer_norm(x, normalized_shape, weight, bias, eps) for bf16/fp32 CUDA x
 *  with the single-entry normalized shape (weight/bias optional). */
Tensor norm_layer_norm(const Tensor &x, const IntArrayRef &normalized_shape,
                       const Tensor &weight, const Tensor &bias, double eps);

/** group_norm(x, groups, weight, bias, eps) for fp16 CUDA 4-D x with fp16
 *  affine - the flux2 attention norm form (the kitchen_gn 3-D path lives in
 *  kitchen_gn.cpp). */
Tensor norm_group_norm(const Tensor &x, int64_t groups, const Tensor &weight,
                       const Tensor &bias, double eps);

/** batch_norm(x, nullopt, nullopt, running_mean, running_var, false, ...) -
 *  the eval-mode walk ATen routes to the Native backend (invstd =
 *  rsqrtf(var + eps) fp32) - for fp16 CUDA 4-D. */
Tensor norm_batch_norm_eval(const Tensor &x, const Tensor &running_mean,
                            const Tensor &running_var, double eps);

struct NormRouteStats {
  long rms = 0;
  long layer_norm = 0;
  long group_norm = 0;
  long batch_norm = 0;
};
const NormRouteStats &norm_route_stats();

}  // namespace draw
