// The conv family A-direct connection (de-libtorch round 8): the conv2d /
// conv3d call sites, executed by the cuDNN v8/9 backend-API plan ATen's own
// walk builds (the CacheKeyWrapper plan cache, heuristic-A INSTANT top-1 ->
// all heuristic -> fallback list, filterEngineConfigs, the hardcoded errata
// rules - see docs/de-libtorch.md section 15). The closing round moved the
// face to the fat Tensor; the claim gate mirrors the cudnn conclusions of
// _select_conv_backend and anything else throws (production convs are the
// VAE stack and the vision PatchEmbed, all group=1 undilated).
#pragma once

#include <optional>

#include "tensor.h"

namespace draw {

/** conv2d(input, weight, bias, stride, padding, dilation, groups) for CUDA
 *  fp32/fp16/bf16 4-D inputs, groups == 1, dilation 1, the memory-format
 *  suggestion and the post-conv broadcast bias add included. */
Tensor conv2d(const Tensor &input, const Tensor &weight,
              const std::optional<Tensor> &bias,
              const IntArrayRef &stride = IntArrayRef(std::vector<int64_t>{1}),
              const IntArrayRef &padding = IntArrayRef(std::vector<int64_t>{0}),
              const IntArrayRef &dilation = IntArrayRef(std::vector<int64_t>{1}),
              int64_t groups = 1);

/** conv3d(...), the 5-D form of the same walk (channels-last-3d included). */
Tensor conv3d(const Tensor &input, const Tensor &weight,
              const std::optional<Tensor> &bias,
              const IntArrayRef &stride = IntArrayRef(std::vector<int64_t>{1}),
              const IntArrayRef &padding = IntArrayRef(std::vector<int64_t>{0}),
              const IntArrayRef &dilation = IntArrayRef(std::vector<int64_t>{1}),
              int64_t groups = 1);

struct ConvRouteStats {
  long fwd_2d = 0;
  long fwd_3d = 0;
};
const ConvRouteStats &conv_route_stats();

}  // namespace draw
