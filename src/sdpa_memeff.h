// The de-libtorch mem-efficient SDPA round: ATen's
// _scaled_dot_product_efficient_attention branch, vendored cutlassF kernels +
// transcribed host dispatch (see docs/de-libtorch.md sections 5/9/12). The
// kernels are third_party/mem-eff-attn (pytorch v2.14.0's aten
// mem_eff_attention subtree, unmodified, compiled with the wheel's exact nvcc
// flags - SASS-identical to libtorch_cuda.so's sm_86 cubins); the host side
// lives in sdpa_memeff.cpp (the backend chooser's walk and the mask handling)
// and sdpa_memeff_kernels.cu (attention.cu's launchKernel + dispatch_cutlassF,
// narrowed to the vendored instantiations).

#pragma once

#include <optional>

#include "tensor.h"

namespace draw {
namespace memeff {

/** The transcribed _efficient_attention_forward launch (attention.cu), dense
 *  forward only. q/k/v arrive in SDPA layout (B, H, S, D) - the caller owns
 *  the walk-level mask handling, so bias is already the expanded
 *  query-dtype additive tensor the reference feeds the kernel. Defined in
 *  sdpa_memeff_kernels.cu (the <<<>>> launch needs nvcc). Returns an
 *  undefined tensor when no vendored kernel matched the shape - with the ATen
 *  fallback deleted that is a transcription mismatch, and the caller turns it
 *  into a throw rather than a silent stand-down. */
Tensor launch_efficient_forward(const Tensor &query, const Tensor &key,
                                const Tensor &value,
                                const std::optional<Tensor> &bias, double dropout_p,
                                int64_t custom_mask_type, bool compute_logsumexp,
                                std::optional<double> scale);
}  // namespace memeff

/** comfy.ops.scaled_dot_product_attention (ops.py:66-118) with the
 *  mem-efficient branch executed by the vendored kernel launch: below 128K
 *  query elements the plain global backend order runs, at or above it the
 *  comfy priority {flash, cudnn, efficient, math}. The chooser transcription
 *  (sdpa_claims.h) asks the same question in the same order the reference's
 *  backend walk asks it; an efficient verdict runs the transcribed launch
 *  (bitwise: same kernel, same Params packing, same grid and smem), a flash/
 *  cudnn/math verdict throws - the census's mem_eff call sites all land
 *  efficient, so those verdicts are unreachable from production. */
Tensor sdpa_memeff(const Tensor &query, const Tensor &key, const Tensor &value,
                   const std::optional<Tensor> &attn_mask, double dropout_p,
                   bool is_causal, std::optional<double> scale, bool enable_gqa);

/** Routing counters: the vendored cutlassF launch is the only route. */
struct SdpaMemeffRouteStats {
  long direct = 0;  // the vendored cutlassF kernel launched
};
const SdpaMemeffRouteStats &sdpa_memeff_route_stats();

}  // namespace draw
