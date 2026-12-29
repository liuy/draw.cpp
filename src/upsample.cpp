// Host side of the upsample gather family: guards, the escape hatch, routing
// counters, and the ATen fallbacks. The walk below mirrors
// upsample_nearest2d_out_cuda_template (UpSampleNearest2d.cu v2.14.0) line for
// line - scale computation in float, the same-size shortcut, the
// suggest_memory_format output allocation and the NHWC/NCHW path split - because
// the values are pure gathers and only the layout and the index map carry bits.
#include "upsample.h"
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdlib>
#include "kernels.h"
namespace draw {
namespace {
bool up_enabled() {
  // Per-call read (the DRAW_* convention): the escape hatch must be flippable
  // mid-process, which is how the A/B tests exercise both routes.
  const char *flag = std::getenv("DRAW_OPS_UPSAMPLE");
  return !(flag && *flag == '0');
}
UpsampleRouteStats &stats() {
  static UpsampleRouteStats s;
  return s;
}
cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }
bool up_dtype(const at::Tensor &x) {
  const auto t = x.scalar_type();
  return t == at::kBFloat16 || t == at::kHalf || t == at::kFloat;
}
int elem_size(const at::Tensor &x) {
  return x.scalar_type() == at::kFloat ? 4 : 2;
}
at::Tensor nearest_fallback(const at::Tensor &input, at::IntArrayRef out_size, bool exact) {
  return exact ? at::_upsample_nearest_exact2d(input, out_size, std::nullopt)
               : at::upsample_nearest2d(input, out_size, std::nullopt);
}
at::Tensor nearest_impl(const at::Tensor &input, at::IntArrayRef out_size, bool exact) {
  if (!up_enabled()) {
    stats().fallback++;
    return nearest_fallback(input, out_size, exact);
  }
  // The claim mirrors ATen's own preconditions (upsample_2d_common_check plus
  // the int-safe dims the CUDA kernel indexes with); anything else hands the
  // call to ATen, which raises the exact same errors it always did.
  if (out_size.size() != 2 || !input.is_cuda() || !up_dtype(input) || input.dim() != 4 ||
      input.numel() == 0 || out_size[0] <= 0 || out_size[1] <= 0 ||
      input.size(2) > INT32_MAX || input.size(3) > INT32_MAX || out_size[0] > INT32_MAX ||
      out_size[1] > INT32_MAX || input.size(0) * input.size(1) > INT32_MAX ||
      out_size[0] * out_size[1] > INT32_MAX) {
    stats().fallback++;
    return nearest_fallback(input, out_size, exact);
  }
  (exact ? stats().nearest_exact : stats().nearest2d)++;
  const int64_t n = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  // compute_scales_value<float> with no explicit scales.
  const float hscale = static_cast<float>(ih) / static_cast<float>(oh);
  const float wscale = static_cast<float>(iw) / static_cast<float>(ow);
  const auto mf = input.suggest_memory_format();
  const at::Tensor output =
      at::empty({n, c, oh, ow}, input.options().memory_format(mf));
  if (input.sizes() == output.sizes()) {
    output.copy_(input);
    return output;
  }
  if (mf == at::MemoryFormat::ChannelsLast && c >= 4 &&
      output.is_contiguous(at::MemoryFormat::ChannelsLast)) {
    const at::Tensor in = input.contiguous(at::MemoryFormat::ChannelsLast);
    draw_upsample_nearest2d(in.const_data_ptr(), output.mutable_data_ptr(), c, ih, iw, oh, ow,
                            hscale, wscale, exact ? 1 : 0, 1, elem_size(input), stream());
  } else {
    at::Tensor output_c = output.is_contiguous() ? output
                                                 : at::empty(output.sizes(), output.options());
    const at::Tensor in = input.contiguous();
    draw_upsample_nearest2d(in.const_data_ptr(), output_c.mutable_data_ptr(), c, ih, iw, oh, ow,
                            hscale, wscale, exact ? 1 : 0, 0, elem_size(input), stream());
    if (!output.is_contiguous()) {
      output.copy_(output_c);
    }
  }
  return output;
}
}  // namespace
at::Tensor up_nearest_exact2d(const at::Tensor &input, at::IntArrayRef out_size) {
  return nearest_impl(input, out_size, /*exact=*/true);
}
at::Tensor up_nearest2d(const at::Tensor &input, at::IntArrayRef out_size) {
  return nearest_impl(input, out_size, /*exact=*/false);
}
at::Tensor up_bicubic2d_identity(const at::Tensor &input, at::IntArrayRef out_size) {
  const bool claim = up_enabled() && !input.is_cuda() && input.dim() == 4 &&
                     input.scalar_type() == at::kFloat && out_size.size() == 2 &&
                     input.sizes() == at::IntArrayRef{out_size[0], out_size[1]};
  if (!claim) {
    stats().fallback++;
    return at::upsample_bicubic2d(input, out_size, /*align_corners=*/false, std::nullopt,
                                  std::nullopt);
  }
  // ATen's meta allocates empty(sizes, memory_format(suggest)) before the kernel
  // degenerates to identity taps; the copy lands the same bytes in the same
  // layout.
  const at::Tensor output = at::empty(input.sizes(), input.options().memory_format(
                                                         input.suggest_memory_format()));
  output.copy_(input);
  stats().bicubic++;
  return output;
}
const UpsampleRouteStats &upsample_route_stats() { return stats(); }
}  // namespace draw
