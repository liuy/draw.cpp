// comfy_kitchen's group_norm ops as ComfyUI actually runs them on this stack: with torch
// cu126, comfy/quant_ops.py:23 calls ck.registry.disable("cuda"), so every group_norm
// dispatch lands in the EAGER backend (backends/eager/group_norm_pad3d.py) - pure ATen,
// no fused kernel. The trace of the anchor decode confirms it (the CUDA kernel's fp32
// statistics differ by 1 ulp; the eager ATen chain is bitwise-exact, and this port calls
// the same ATen). Same rationale as rms_rope: registry-disabled cuda backend, see
// AGENTS.md "comfy_kitchen 后端可达性".
#pragma once

#include <array>

#include <torch/torch.h>

namespace draw {

/** comfy_kitchen.group_norm_stats3d's eager body: per-frame GroupNorm (mean, rstd) of x
 *  [B, C, T, H, W] as float32 [B*T, num_groups, 2]. */
at::Tensor kitchen_group_norm_stats3d(const at::Tensor &x, int64_t num_groups, double eps);

/** comfy_kitchen.group_norm_silu_pad3d's eager body: x [B, C, T, H, W], pad (left, right,
 *  top, bottom, front); the spatial border is zero when zero_pad (reflect is not ported -
 *  the fused VAE path is zero_pad only). weight undefined skips the norm; stats (from
 *  kitchen_group_norm_stats3d) normalizes with whole-frame statistics so a row strip may
 *  be normalized. Returns channels_last_3d. */
at::Tensor kitchen_group_norm_silu_pad3d(const at::Tensor &x, const at::Tensor &weight,
                                         const at::Tensor &bias, int64_t num_groups, double eps,
                                         std::array<int64_t, 5> pad, bool silu, bool zero_pad,
                                         const at::Tensor &stats = {});

}  // namespace draw
