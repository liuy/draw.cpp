// Line-by-line port of comfy_kitchen/backends/eager/group_norm_pad3d.py (Apache-2.0),
// the backend the anchor decode actually dispatches to (see kitchen_gn.h). The
// normalize step keeps the reference's exact rounding choreography: per-(frame, channel)
// fp32 scale/shift folded into one addcmul, rounded once to fp16 like group_norm's output.
// The closing round moved every ATen piece onto the own families: the stats walk rides
// the ported var_mean reduction (reduce.cpp), the fold rides the broadcast-FMA kernel
// (ATen's addcmul value=1 = one std::fma, PointwiseOpsKernel.cu), and rsqrt/silu/pad
// ride their own elementwise and creation families.
#pragma once

#include "tensor.h"

#include <array>

namespace draw {

Tensor kitchen_group_norm_stats3d(const Tensor &x, int64_t num_groups, double eps);
Tensor kitchen_group_norm_silu_pad3d(const Tensor &x_in, const Tensor &weight_in,
                                     const Tensor &bias_in, int64_t num_groups, double eps,
                                     std::array<int64_t, 5> pad, bool silu, bool zero_pad,
                                     const Tensor &stats_in);

}  // namespace draw
