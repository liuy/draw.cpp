// The de-libtorch mem-efficient SDPA round: ATen's
// _scaled_dot_product_efficient_attention branch, vendored cutlassF kernels +
// transcribed host dispatch (see docs/de-libtorch.md sections 5/9/12). The
// kernels are third_party/mem-eff-attn (pytorch v2.14.0's aten
// mem_eff_attention subtree, unmodified, compiled with the wheel's exact nvcc
// flags - SASS-identical to libtorch_cuda.so's sm_86 cubins); the host side
// lives in sdpa_memeff.cpp (the walk's mask handling and backend choice) and
// sdpa_memeff_kernels.cu (attention.cu's launchKernel + dispatch_cutlassF,
// narrowed to the vendored instantiations).

#pragma once

#include <optional>

#include <torch/torch.h>

namespace draw {
namespace memeff {

/** The transcribed _efficient_attention_forward launch (attention.cu), dense
 *  forward only. q/k/v arrive in SDPA layout (B, H, S, D) - the caller owns
 *  the walk-level mask handling, so bias is already the expanded
 *  query-dtype additive tensor the reference feeds the kernel. Defined in
 *  sdpa_memeff_kernels.cu (the <<<>>> launch needs nvcc). Returns an
 *  undefined tensor when no vendored kernel matched the shape (the caller
 *  stands down to at::scaled_dot_product_attention, which reproduces
 *  whatever the reference would have done - including its errors). */
at::Tensor launch_efficient_forward(const at::Tensor &query, const at::Tensor &key,
                                    const at::Tensor &value,
                                    const std::optional<at::Tensor> &bias, double dropout_p,
                                    int64_t custom_mask_type, bool compute_logsumexp,
                                    std::optional<double> scale);
}  // namespace memeff

/** comfy.ops.scaled_dot_product_attention (ops.py:66-118) with the
 *  mem-efficient branch replaced by the vendored kernel launch: below 128K
 *  query elements the plain global backend order runs, at or above it the
 *  comfy priority {flash, cudnn, efficient, math}. The claim asks ATen's own
 *  backend chooser (at::_fused_sdp_choice, the same call attention.cpp:814
 *  makes under the same priority state) whether the walk lands on
 *  efficient_attention, and only then runs the transcribed launch (bitwise:
 *  same kernel, same Params packing, same grid and smem). Everything else
 *  routes to at::scaled_dot_product_attention unchanged. DROPout or
 *  is_causal inputs stand down (the census's mem_eff segments are all
 *  dropout-free, mask-bias or unmasked). DRAW_SDPA_MEMEFF=0 forces the ATen
 *  path (read per call). */
at::Tensor sdpa_memeff(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                       const std::optional<at::Tensor> &attn_mask, double dropout_p,
                       bool is_causal, std::optional<double> scale, bool enable_gqa);

/** Routing counters (the lt_route_stats pattern): a silent ATen fallback would
 *  pass every bitwise gate while exercising none of the vendored path. */
struct SdpaMemeffRouteStats {
  long direct = 0;    // the vendored cutlassF kernel launched
  long fallback = 0;  // at::scaled_dot_product_attention (any reason, incl. env off)
};
const SdpaMemeffRouteStats &sdpa_memeff_route_stats();

}  // namespace draw
