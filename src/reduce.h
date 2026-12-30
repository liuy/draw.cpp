// The reduction host family (closing round): the ported ATen gpu_reduce_kernel
// machinery (reduce_kernels.cu) behind draw::Tensor claims. Claims cover
// exactly the production forms; anything else throws - the closing round has
// no ATen fallback to hand unverifiable shapes to.
#pragma once

#include "tensor.h"

#include <utility>

namespace draw {

/** at::std() over all dims: CUDA fp32 contiguous, numel > 0. */
Tensor reduce_std(const Tensor &x);

/** at::var_mean(x, {-1}, unbiased=false, keepdim=false): CUDA fp32 contiguous,
 *  reduction over the last (contiguous) dim. Returns {var, mean}. */
std::pair<Tensor, Tensor> reduce_var_mean_lastdim(const Tensor &x);

/** at::x.norm(2, 1, keepdim=true) for the vae_rms_norm form: CUDA bf16/fp32
 *  contiguous [1, C, T, H, W]. */
Tensor reduce_norm2_channels(const Tensor &x);

/** at::mean over dim 0 of a [C, M] strided bf16 CUDA view (the avg_down block
 *  mean): contiguous within a row, rows strided by row_stride_elems. */
Tensor reduce_mean_strided(const Tensor &x, int64_t C, int64_t M, int64_t row_stride,
                           int64_t rows);

/** Order-free exact reductions: CPU integral / CUDA bool sums, and fp32
 *  first-min argmin (the TE slot counts and the flux3 flow_map lookup). */
Tensor reduce_sum(const Tensor &x);
Tensor reduce_argmin(const Tensor &x);
/** aminmax over the last dim: CUDA fp32/bf16 contiguous, keepdim shapes, fp32
 *  outputs (the values are order-free, one sequential per-row walk). */
std::pair<Tensor, Tensor> reduce_aminmax_lastdim(const Tensor &x);

}  // namespace draw
