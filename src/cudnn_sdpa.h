// The de-libtorch SDPA slice: comfy.ops.scaled_dot_product_attention's backend walk
// (the >=128K-element priority branch), with the cudnn-attention branch replaced by
// a direct cudnn-frontend graph API call (see docs/de-libtorch.md sections 8-10 for
// the segment census that decided which segments land here). The comfy branch is
// owned by this call: below 128K query elements the plain global backend order runs,
// at or above it the comfy priority {flash, cudnn, efficient, math} wraps the whole
// call - callers pass their per-segment q/k/v views and bool/float attn_mask exactly
// as the reference model code does, with no surrounding SdpPriority of their own.

#pragma once

#include <optional>

#include <torch/torch.h>

namespace draw {

/** comfy.ops.scaled_dot_product_attention (ops.py:66-118): below 128K query elements
 *  the plain global backend order runs; at or above it the comfy priority
 *  {flash, cudnn, efficient, math} decides. In the claimed regime - an attn_mask
 *  present (flash rejects any mask, sdp_utils.cpp check_for_attn_mask), bf16/fp16
 *  CUDA tensors, and the cudnn eligibility gates of can_use_cudnn_attention - the
 *  walk lands on cudnn and this call builds the ATen cudnn-attention graph itself
 *  (bitwise: same libcudnn, same descriptors, same heuristic). Everything else
 *  routes to at::scaled_dot_product_attention unchanged. DRAW_CUDNN_SDPA=0 forces
 *  the ATen path (read per call). */
at::Tensor sdpa_cudnn(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                      const std::optional<at::Tensor> &attn_mask, double dropout_p, bool is_causal,
                      std::optional<double> scale, bool enable_gqa);

/** Routing counters (the lt_route_stats pattern): a silent ATen fallback would pass
 *  every bitwise gate while exercising none of the direct path. */
struct SdpaCudnnRouteStats {
  long direct = 0;    // the cudnn-frontend graph executed
  long fallback = 0;  // at::scaled_dot_product_attention (any reason, incl. env off)
};
const SdpaCudnnRouteStats &sdpa_cudnn_route_stats();

}  // namespace draw
