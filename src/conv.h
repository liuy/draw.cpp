// The conv family A-direct connection (de-libtorch round 8): the at::conv2d /
// at::conv3d call sites, executed by the cuDNN v8/9 backend-API plan ATen's own
// cudnn_convolution would have picked. The claim gate mirrors
// _select_conv_backend's ConvBackend::Cudnn outcome (Convolution.cpp), the plan
// selection replicates Conv_v8.cpp's benchmark=false walk (heuristic-A top
// config, then all heuristic configs, then the fallback list, errata filters
// included), and the cache key is ATen's CacheKeyWrapper (ConvolutionParams +
// x/y/w alignments + operation). Everything outside the claim - grouped convs,
// benchmark mode, non-CUDA, exotic dtypes - returns the exact at:: call so the
// observable behavior never leaves the reference.
// DRAW_OPS_CONV=0 routes everything to ATen (production escape hatch, read per
// call like the other DRAW_* flags).
#pragma once

#include <torch/torch.h>

namespace draw {

/** at::conv2d(input, weight, bias, stride, padding, dilation, groups) for CUDA
 *  groups==1 4-D bf16/fp16/fp32 problems whose ATen walk lands on the cudnn v8
 *  path. Bit-level fidelity comes from feeding the frontend heuristic the same
 *  operation graph ATen would build (same descriptors, same filters, same
 *  errata rules) - one engine library, one heuristic, one kernel. The bias is
 *  the reference's post-conv broadcast add (cuDNN convs carry no bias). */
at::Tensor conv2d(const at::Tensor &input, const at::Tensor &weight,
                  const std::optional<at::Tensor> &bias,
                  at::IntArrayRef stride = at::IntArrayRef{1},
                  at::IntArrayRef padding = at::IntArrayRef{0},
                  at::IntArrayRef dilation = at::IntArrayRef{1}, int64_t groups = 1);

/** at::conv3d(...), the 5-D form of the same walk (channels-last-3d included
 *  through the same memory-format suggestion ATen applies). */
at::Tensor conv3d(const at::Tensor &input, const at::Tensor &weight,
                  const std::optional<at::Tensor> &bias,
                  at::IntArrayRef stride = at::IntArrayRef{1},
                  at::IntArrayRef padding = at::IntArrayRef{0},
                  at::IntArrayRef dilation = at::IntArrayRef{1}, int64_t groups = 1);

/** Routing counters so tests can pin that the direct plans are actually taken
 *  (a silent ATen fallback would pass every bitwise comparison). */
struct ConvRouteStats {
  long fwd_2d = 0;
  long fwd_3d = 0;
  long fallback = 0;  // any ATen route, including DRAW_OPS_CONV=0
};
const ConvRouteStats &conv_route_stats();

}  // namespace draw
