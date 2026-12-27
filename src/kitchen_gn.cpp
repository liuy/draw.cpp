// Line-by-line port of comfy_kitchen/backends/eager/group_norm_pad3d.py (Apache-2.0),
// the backend the anchor decode actually dispatches to (see kitchen_gn.h). The normalize
// step keeps the reference's exact rounding choreography: per-(frame, channel) fp32
// scale/shift folded into one addcmul, rounded once to fp16 like group_norm's output.
#include "kitchen_gn.h"

#include <algorithm>
#include <stdexcept>

namespace draw {
namespace {

constexpr int64_t kFrontMax = 0;  // the fused VAE path never pads frames

}  // namespace

at::Tensor kitchen_group_norm_stats3d(const at::Tensor &x, int64_t num_groups, double eps) {
  TORCH_CHECK(x.dim() == 5, "kitchen_group_norm_stats3d needs a 5-D input");
  // group_norm_pad3d.py:14-16
  at::Tensor frames = x.permute({0, 2, 1, 3, 4})
                          .reshape({x.size(0) * x.size(2), num_groups, -1})
                          .to(at::kFloat);
  auto var_mean = at::var_mean(frames, at::IntArrayRef{-1}, /*unbiased=*/false, /*keepdim=*/false);
  return at::stack({std::get<1>(var_mean),
                    at::rsqrt(std::get<0>(var_mean) + eps)},
                   /*dim=*/-1);
}

at::Tensor kitchen_group_norm_silu_pad3d(const at::Tensor &x_in, const at::Tensor &weight_in,
                                         const at::Tensor &bias_in, int64_t num_groups, double eps,
                                         std::array<int64_t, 5> pad, bool silu, bool zero_pad,
                                         const at::Tensor &stats_in) {
  TORCH_CHECK(x_in.dim() == 5, "kitchen_group_norm_silu_pad3d needs a 5-D input");
  const auto [left, right, top, bottom, front] = pad;
  const int64_t b = x_in.size(0), c = x_in.size(1), t = x_in.size(2), h = x_in.size(3),
                w = x_in.size(4);
  TORCH_CHECK(std::min({left, right, top, bottom, front}) >= 0, "negative padding");
  TORCH_CHECK(front == kFrontMax, "front frame padding is not ported (the fused VAE path "
                                  "never pads frames)");
  const bool has_norm = weight_in.defined();
  TORCH_CHECK(zero_pad, "reflect padding is not ported (the fused VAE path is zero_pad)");
  at::Tensor x = x_in;
  if (has_norm) {
    // group_norm_pad3d.py:39-55: the affine params may be fp32; the scale/shift fold runs
    // in fp32 and rounds once to x's dtype.
    at::Tensor weight = weight_in.to(x.dtype());
    at::Tensor bias = bias_in.defined() ? bias_in.to(x.dtype()) : at::Tensor();
    at::Tensor y = x.permute({0, 2, 1, 3, 4}).reshape({b * t, c, h, w});
    const bool given_stats = stats_in.defined();
    TORCH_CHECK(given_stats, "the fused VAE strips always carry whole-frame stats");
    TORCH_CHECK(stats_in.sizes() == (at::IntArrayRef{b * t, num_groups, 2}),
                "stats must be [B*T, num_groups, 2]");
    const int64_t cpg = c / num_groups;
    at::Tensor scale = stats_in.index({"...", 1}).repeat_interleave(cpg, /*dim=*/1) *
                       weight.to(at::kFloat);
    at::Tensor shift = -stats_in.index({"...", 0}).repeat_interleave(cpg, /*dim=*/1) * scale;
    if (bias.defined()) {
      shift = shift + bias.to(at::kFloat);
    }
    y = at::addcmul(shift.unsqueeze(2).unsqueeze(2), y.to(at::kFloat),
                    scale.unsqueeze(2).unsqueeze(2))
            .to(x.dtype());
    x = y.view({b, t, c, h, w}).permute({0, 2, 1, 3, 4});
  }
  if (silu) {
    x = at::silu(x);
  }
  if (left || right || top || bottom) {
    x = at::constant_pad_nd(x, {left, right, top, bottom, 0, 0}, 0.0);
  }
  return x.contiguous(at::MemoryFormat::ChannelsLast3d);
}

}  // namespace draw
