#include "kitchen_gn.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <tuple>

#include <cuda_runtime.h>

#include "elt.h"
#include "kernels.h"
#include "reduce.h"

namespace draw {
namespace {

constexpr int64_t kFrontMax = 0;  // the fused VAE path never pads frames

cudaStream_t stream() { return static_cast<cudaStream_t>(current_stream()); }

Tensor require_cuda(const Tensor &t, const char *what) {
  if (!t.is_cuda()) throw std::runtime_error(std::string(what) + ": CUDA tensor required");
  return t;
}

// The repeat_interleave index set is (num_groups, cpg)-constant; caching the
// device copy keeps the per-call CPU arange + blocking H2D (one stream drain
// per group-norm call - 130+ serialized stalls per decode) out of the strip
// loop. Values are the cached tensor's own, built by the same walk.
Tensor repeat_idx(int64_t num_groups, int64_t cpg, Device dev) {
  static std::map<std::tuple<int64_t, int64_t, int>, Tensor> cache;
  const auto key = std::make_tuple(num_groups, cpg, dev.index);
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  Tensor idx = arange(0, num_groups, 1, TensorOptions().dtype_(DType::Long).device_(kCPU))
                   .unsqueeze(1)
                   .expand({num_groups, cpg})
                   .reshape({num_groups * cpg})
                   .to(dev);
  cache.emplace(key, idx);
  return idx;
}

// The fused strip arms claim exactly the flux2 decode geometry: fp16 CUDA in
// the CL3d storage order (the strip windows are H-narrows of CL tensors, which
// c10 counts CL3d-contiguous - the size-1 batch/frame dims skip their stride
// check). Everything else (tests, future layouts) takes the generic walk below.
bool strip_claim(const Tensor &x) {
  return x.dim() == 5 && x.is_cuda() && x.scalar_type() == DType::Half &&
         x.numel() > 0 && x.is_contiguous(MemoryFormat::ChannelsLast3d);
}

}  // namespace

Tensor kitchen_group_norm_stats3d(const Tensor &x_in, int64_t num_groups, double eps) {
  if (x_in.dim() != 5) {
    throw std::runtime_error("kitchen_group_norm_stats3d needs a 5-D input");
  }
  require_cuda(x_in, "stats3d");
  // group_norm_pad3d.py:14-16: reshape materializes the permuted view
  // contiguously, then the fp32 cast; var_mean over the last dim rides the
  // ported Welford reduction (fp32, correction 0, no sqrt).
  if (strip_claim(x_in) && x_in.size(1) / num_groups <= 32) {
    const int64_t b = x_in.size(0), c = x_in.size(1), t = x_in.size(2), h = x_in.size(3),
                  w = x_in.size(4);
    Tensor frames = empty({b * t, num_groups, (c / num_groups) * h * w},
                          TensorOptions().dtype_(DType::Float).device_(x_in.device()));
    draw_stats_cast_f16(x_in.const_data_ptr(), frames.data_ptr(), b, t, c, num_groups, h, w,
                        frames.numel(), stream());
    auto [var, mean] = reduce_var_mean_lastdim(frames);
    Tensor rstd = fam::unary(var + eps, fam::UOp::Rsqrt);
    return stack({mean, rstd}, -1);
  }
  Tensor frames = x_in.permute(IntArrayRef({0, 2, 1, 3, 4}))
                      .reshape({x_in.size(0) * x_in.size(2), num_groups, -1})
                      .to(DType::Float);
  auto [var, mean] = reduce_var_mean_lastdim(frames);
  Tensor rstd = fam::unary(var + eps, fam::UOp::Rsqrt);
  return stack({mean, rstd}, -1);
}

Tensor kitchen_group_norm_silu_pad3d(const Tensor &x_in, const Tensor &weight_in,
                                     const Tensor &bias_in, int64_t num_groups, double eps,
                                     std::array<int64_t, 5> pad, bool silu, bool zero_pad,
                                     const Tensor &stats_in) {
  if (x_in.dim() != 5) {
    throw std::runtime_error("kitchen_group_norm_silu_pad3d needs a 5-D input");
  }
  require_cuda(x_in, "silu_pad3d");
  const auto [left, right, top, bottom, front] = pad;
  const int64_t b = x_in.size(0), c = x_in.size(1), t = x_in.size(2), h = x_in.size(3),
                w = x_in.size(4);
  if (std::min({left, right, top, bottom, front}) < 0) {
    throw std::runtime_error("negative padding");
  }
  if (front != kFrontMax) {
    throw std::runtime_error("front frame padding is not ported (the fused VAE path "
                             "never pads frames)");
  }
  if (!zero_pad) {
    throw std::runtime_error("reflect padding is not ported (the fused VAE path is zero_pad)");
  }
  // The fused arm: one pass from the CL3d window to the padded CL3d window.
  // scale/shift keep the reference construction bit for bit (mul_col_bc /
  // neg / add on the tiny (BT, C) fp32 tables); the folded+silu+pad body moves
  // into draw_gn_f16_silu_pad with the ATen value sequence (fma -> fp16 store
  // -> silu -> fp16 store).
  if (strip_claim(x_in)) {
    const int64_t hp = h + top + bottom, wp = w + left + right;
    Tensor out = empty({b, c, t, hp, wp}, TensorOptions().dtype_(DType::Half).device_(x_in.device()),
                       MemoryFormat::ChannelsLast3d);
    if (!weight_in.defined()) {
      draw_silu_pad_f16(x_in.const_data_ptr(), out.data_ptr(), b, c, t, h, w, hp, wp, left, top,
                        silu ? 1 : 0, out.numel(), stream());
      return out;
    }
    if (!stats_in.defined() || stats_in.dim() != 3 || stats_in.size(0) != b * t ||
        stats_in.size(1) != num_groups || stats_in.size(2) != 2) {
      throw std::runtime_error("stats must be [B*T, num_groups, 2]");
    }
    require_cuda(stats_in, "silu_pad3d");
    const int64_t cpg = c / num_groups;
    // group_norm_pad3d.py:50-57: [..., 1] and [..., 0] columns, each channel index
    // repeated cpg times along dim 1 (the repeat_interleave walk = an index_select
    // over the expanded arange, both pure byte moves). The device index rides the
    // (num_groups, cpg) cache - see repeat_idx.
    Tensor idx = repeat_idx(num_groups, cpg, x_in.device());
    Tensor weight = weight_in.to(x_in.scalar_type());
    Tensor bias = bias_in.defined() ? bias_in.to(x_in.scalar_type()) : Tensor();
    Tensor weight_f32 = weight.to(DType::Float).contiguous();
    // The select columns ride the channels-last-3d stats layout: a strided view
    // the gather claim can't take directly, so the columns materialize first -
    // a value-neutral byte move (gather semantics don't read the source layout).
    Tensor rep_mean = index_select(stats_in.select(-1, 0).contiguous(), 1, idx);
    Tensor rep_rstd = index_select(stats_in.select(-1, 1).contiguous(), 1, idx);
    // group_norm_pad3d.py:52-53: scale = rstd.broadcast * weight; shift =
    // -mean.broadcast * SCALE (not weight - the scale factor carries the rstd).
    Tensor scale = fam::mul_col_bc(rep_rstd, weight_f32);
    Tensor shift = fam::mul_col_bc(fam::unary(rep_mean, fam::UOp::Neg), scale);
    if (bias.defined()) {
      shift = fam::add(shift, bias.to(DType::Float).contiguous());
    }
    draw_gn_f16_silu_pad(x_in.const_data_ptr(), scale.const_data_ptr(), shift.const_data_ptr(),
                         out.data_ptr(), b, c, t, h, w, hp, wp, left, top, out.numel(), stream());
    return out;
  }
  Tensor x = x_in;
  if (!weight_in.defined()) {
    // normless strips only need silu + pad.
    if (silu) {
      x = fam::silu(x.contiguous());
    }
    if (left || right || top || bottom) {
      x = constant_pad_nd(x, IntArrayRef(std::vector<int64_t>{left, right, top, bottom, 0, 0}),
                          0.0);
    }
    return x.contiguous(MemoryFormat::ChannelsLast3d);
  }
  // group_norm_pad3d.py:39-55: the affine params may be fp32; the scale/shift fold runs
  // in fp32 and rounds once to x's dtype.
  Tensor weight = weight_in.to(x.scalar_type());
  Tensor bias = bias_in.defined() ? bias_in.to(x.scalar_type()) : Tensor();
  Tensor y = x.permute(IntArrayRef({0, 2, 1, 3, 4}))
                 .reshape({b * t, c, h, w});
  if (!stats_in.defined() || stats_in.dim() != 3 || stats_in.size(0) != b * t ||
      stats_in.size(1) != num_groups || stats_in.size(2) != 2) {
    throw std::runtime_error("stats must be [B*T, num_groups, 2]");
  }
  require_cuda(stats_in, "silu_pad3d");
  const int64_t cpg = c / num_groups;
  // group_norm_pad3d.py:50-57: [..., 1] and [..., 0] columns, each channel index
  // repeated cpg times along dim 1 (the repeat_interleave walk = an index_select
  // over the expanded arange, both pure byte moves). The device index rides the
  // (num_groups, cpg) cache - see repeat_idx.
  Tensor idx = repeat_idx(num_groups, cpg, x.device());
  Tensor weight_f32 = weight.to(DType::Float).contiguous();
  // The select columns ride the channels-last-3d stats layout: a strided view
  // the gather claim can't take directly, so the columns materialize first -
  // a value-neutral byte move (gather semantics don't read the source layout).
  Tensor rep_mean = index_select(stats_in.select(-1, 0).contiguous(), 1, idx);
  Tensor rep_rstd = index_select(stats_in.select(-1, 1).contiguous(), 1, idx);
  // group_norm_pad3d.py:52-53: scale = rstd.broadcast * weight; shift =
  // -mean.broadcast * SCALE (not weight - the scale factor carries the rstd).
  Tensor scale = fam::mul_col_bc(rep_rstd, weight_f32);
  Tensor shift = fam::mul_col_bc(fam::unary(rep_mean, fam::UOp::Neg), scale);
  if (bias.defined()) {
    shift = fam::add(shift, bias.to(DType::Float).contiguous());
  }
  // group_norm_pad3d.py:60-62: shift + y * scale in ONE rounding - ATen's addcmul
  // value=1 branch (std::fma(tensor1, tensor2, self)) with the (BT,C,1,1) addend
  // and scale broadcasts over the dense (BT,C,H,W) frames.
  const Tensor yf = y.to(DType::Float).contiguous();
  const int64_t chw = c * h * w;
  Tensor folded = empty(yf.sizes(), yf.options());
  Tensor shift_bc = shift.unsqueeze(2).unsqueeze(2).contiguous();
  Tensor scale_bc = scale.unsqueeze(2).unsqueeze(2).contiguous();
  draw_addcmul_bc_f32(shift_bc.const_data_ptr(), yf.const_data_ptr(), scale_bc.const_data_ptr(),
                      folded.data_ptr(), yf.numel(), chw, h * w, stream());
  x = folded.to(x_in.scalar_type())
          .view({b, t, c, h, w})
          .permute(IntArrayRef({0, 2, 1, 3, 4}));
  if (silu) {
    // The reference silus the strided view; the per-element values are layout
    // free, and the final ChannelsLast3d materialization below normalizes the
    // layout the conv family dispatches on.
    x = fam::silu(x.contiguous());
  }
  if (left || right || top || bottom) {
    x = constant_pad_nd(x, IntArrayRef(std::vector<int64_t>{left, right, top, bottom, 0, 0}),
                        0.0);
  }
  return x.contiguous(MemoryFormat::ChannelsLast3d);
}

}  // namespace draw
