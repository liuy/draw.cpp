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
#include <vector>
#include <numbers>
#include <utility>
#include "create.h"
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
      draw::create_empty({n, c, oh, ow}, input.options().memory_format(mf));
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
    at::Tensor output_c = output.is_contiguous()
                              ? output
                              : draw::create_empty(output.sizes(), output.options());
    const at::Tensor in = input.contiguous();
    draw_upsample_nearest2d(in.const_data_ptr(), output_c.mutable_data_ptr(), c, ih, iw, oh, ow,
                            hscale, wscale, exact ? 1 : 0, 0, elem_size(input), stream());
    if (!output.is_contiguous()) {
      output.copy_(output_c);
    }
  }
  return output;
}

/** One 1-D axis of the aa weight tables (HelperInterpBase::
 *  _compute_indices_min_size_weights_aa + _compute_index_ranges_weights, float
 *  instantiation): center/invscale go through double literals and round once on
 *  assignment, the tap argument rounds once at the filter call. */
struct LanczosAxis {
  std::vector<int64_t> xmin;
  std::vector<int64_t> xsize;
  std::vector<float> wts;  // out_size * maxn, row-major per output index
  int64_t maxn = 0;
};
LanczosAxis lanczos_axis(int64_t in_size, int64_t out_size, float scale) {
  LanczosAxis ax;
  ax.xmin.resize(static_cast<size_t>(out_size));
  ax.xsize.resize(static_cast<size_t>(out_size));
  // (interp_size * 0.5) * scale vs interp_size * 0.5 - the double literal
  // 0.5 rounds through exactly like the source's scalar_t promotion.
  const float support =
      (scale >= 1.0f) ? static_cast<float>(3.0 * static_cast<double>(scale)) : 3.0f;
  ax.maxn = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
  ax.wts.assign(static_cast<size_t>(out_size * ax.maxn), 0.0f);
  const float invscale =
      (scale >= 1.0f) ? static_cast<float>(1.0 / static_cast<double>(scale)) : 1.0f;
  // aa_filter's two sinc calls have DIFFERENT instantiations: sinc_filter(x)
  // is float, but sinc_filter(x / 3.0) deduces double from the double literal -
  // the product runs in double and rounds once on the float return (the
  // wheel's compiled aa_filter<float> calls sinf AND sin, disassembly-verified).
  const auto sinc_f = [](float x) {
    if (x == 0.0f) return 1.0f;
    x *= std::numbers::pi_v<float>;
    return std::sin(x) / x;
  };
  const auto sinc_d = [](double x) {
    if (x == 0.0) return 1.0;
    x *= std::numbers::pi;
    return std::sin(x) / x;
  };
  const auto filter = [&sinc_f, &sinc_d](float x) {
    x = std::abs(x);
    if (x < 3.0) return static_cast<float>(sinc_f(x) * sinc_d(x / 3.0));
    return 0.0f;
  };
  for (int64_t i = 0; i < out_size; i++) {
    // scale * (i + 0.5): the (i + 0.5) sum and the product run in double, one
    // round on the float assignment.
    const float center =
        static_cast<float>(static_cast<double>(scale) * (static_cast<double>(i) + 0.5));
    // (center - support) rounds in float FIRST - the +0.5 then promotes the
    // rounded float to double. Skipping that intermediate rounding drifts the
    // windows.
    const float lo_base = center - support;
    // NOLINTNEXTLINE(bugprone-incorrect-roundings)  // ATen truncates x+0.5; lround would shift the tap windows
    int64_t lo = static_cast<int64_t>(static_cast<double>(lo_base) + 0.5);
    ax.xmin[static_cast<size_t>(i)] = std::max(lo, static_cast<int64_t>(0));
    const float hi_base = center + support;
    // NOLINTNEXTLINE(bugprone-incorrect-roundings)  // ATen truncates x+0.5; lround would shift the tap windows
    int64_t hi = static_cast<int64_t>(static_cast<double>(hi_base) + 0.5);
    int64_t size = std::min(hi, in_size) - ax.xmin[static_cast<size_t>(i)];
    ax.xsize[static_cast<size_t>(i)] =
        std::clamp(size, static_cast<int64_t>(0), ax.maxn);
    float *wt = ax.wts.data() + static_cast<size_t>(i * ax.maxn);
    float total_w = 0.0f;
    int64_t j = 0;
    for (; j < ax.xsize[static_cast<size_t>(i)]; j++) {
      // (j + xmin - center + 0.5) * invscale: float through the - center, the
      // +0.5 promotes to double, one round at the float parameter.
      const float base =
          static_cast<float>(static_cast<float>(j + ax.xmin[static_cast<size_t>(i)]) - center);
      const float arg = static_cast<float>((static_cast<double>(base) + 0.5) *
                                           static_cast<double>(invscale));
      const float w = filter(arg);
      wt[j] = w;
      total_w += w;
    }
    if (total_w != 0.0f) {
      for (j = 0; j < ax.xsize[static_cast<size_t>(i)]; j++) wt[j] /= total_w;
    }
    for (; j < ax.maxn; j++) wt[j] = 0.0f;
  }
  return ax;
}

at::Tensor lanczos_fallback(const at::Tensor &input, at::IntArrayRef out_size) {
  return at::_upsample_lanczos2d_aa(input, out_size, /*align_corners=*/false, std::nullopt);
}

/** One output pixel's tap sum, replicating the wheel's gcc-13 AVX2 loop
 *  shape bit for bit: the first product is a plain multiply, taps 1..K ride
 *  4-wide vector blocks whose products keep separate mul and add roundings
 *  (K = 4*floor((n-1)/4)), and the <4 remaining tail taps contract into
 *  scalar FMA. Disassembly + numeric fit against 28 captured windows. */
float window_sum(const float *s, const float *wt, int64_t n) {
  float acc = s[0] * wt[0];
  const int64_t blk = 4 * ((n - 1) / 4);
  for (int64_t j = 1; j < n; j++) {
    if (j <= blk) {
      acc = acc + s[j] * wt[j];
    } else {
      acc = std::fma(s[j], wt[j], acc);
    }
  }
  return acc;
}
/** One separable pass over `in` -> `out`, interp along `dim` (UpSampleKernel.cpp
 *  interpolate_separable_1d / _zero_strides): per output index i a tap run of
 *  xsize weights from the precomputed tables, fp32 accumulate in tap order. */
void lanczos_pass(const at::Tensor &in, const at::Tensor &out, int64_t in_d, int64_t out_d,
                  int64_t dim, const LanczosAxis &ax) {
  // in_d/out_d are the interp axis sizes; the planes keep the UNCHANGED dim
  // (ih for the horizontal pass, ow for the vertical one) on both sides.
  const int64_t b = out.size(0), c = out.size(1);
  const bool horizontal = dim == 3;
  const int64_t rows = horizontal ? in.size(2) : in.size(3);
  const int64_t in_w = in.size(3), out_w = out.size(3);
  const float *src = static_cast<const float *>(in.const_data_ptr());
  float *dst = static_cast<float *>(out.mutable_data_ptr());
  for (int64_t bc = 0; bc < b * c; bc++) {
    for (int64_t r = 0; r < rows; r++) {
      const float *line = horizontal ? src + (bc * in_d + r) * in_w
                                     : src + bc * in_d * in_w + r;
      if (horizontal) {
        float *dline = dst + (bc * in_d + r) * out_w;
        for (int64_t i = 0; i < out_d; i++) {
          const int64_t x0 = ax.xmin[static_cast<size_t>(i)];
          const int64_t xn = ax.xsize[static_cast<size_t>(i)];
          const float *wt = ax.wts.data() + static_cast<size_t>(i * ax.maxn);
          const float *s = line + x0;
          dline[i] = window_sum(s, wt, xn);
        }
      } else {
        float *dcol = dst + bc * out_d * out_w + r;
        for (int64_t i = 0; i < out_d; i++) {
          const int64_t y0 = ax.xmin[static_cast<size_t>(i)];
          const int64_t xn = ax.xsize[static_cast<size_t>(i)];
          const float *wt = ax.wts.data() + static_cast<size_t>(i * ax.maxn);
          const float *s = line + y0 * in_w;
          float acc = s[0] * wt[0];
          const int64_t blk = 4 * ((xn - 1) / 4);
          for (int64_t j = 1; j < xn; j++) {
            const float prod = s[j * in_w] * wt[j];
            if (j <= blk) {
              acc = acc + prod;
            } else {
              acc = std::fma(s[j * in_w], wt[j], acc);
            }
          }
          dcol[i * out_w] = acc;
        }
      }
    }
  }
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
  const at::Tensor output = draw::create_empty(input.sizes(),
                                      input.options().memory_format(
                                          input.suggest_memory_format()));
  output.copy_(input);
  stats().bicubic++;
  return output;
}
at::Tensor up_bilinear2d(const at::Tensor &input, at::IntArrayRef out_size) {
  if (!up_enabled() || out_size.size() != 2 || !input.is_cuda() || input.dim() != 4 ||
      input.scalar_type() != at::kFloat || input.numel() == 0 || out_size[0] <= 0 ||
      out_size[1] <= 0 || input.size(2) > INT32_MAX || input.size(3) > INT32_MAX ||
      out_size[0] > INT32_MAX || out_size[1] > INT32_MAX ||
      input.size(2) * input.size(3) > INT32_MAX || out_size[0] * out_size[1] > INT32_MAX ||
      input.suggest_memory_format() != at::MemoryFormat::Contiguous) {
    stats().fallback++;
    return at::upsample_bilinear2d(input, out_size, /*align_corners=*/false, std::nullopt,
                                   std::nullopt);
  }
  const int64_t b = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  const at::Tensor output = draw::create_empty({b, c, oh, ow}, input.options());
  if (input.sizes() == output.sizes()) {
    output.copy_(input);
    return output;
  }
  stats().bilinear++;
  // compute_scales_value<float> with no explicit scales.
  const float rheight = static_cast<float>(ih) / static_cast<float>(oh);
  const float rwidth = static_cast<float>(iw) / static_cast<float>(ow);
  draw_upsample_bilinear2d_f32(input.const_data_ptr(), output.mutable_data_ptr(), b, c, ih, iw,
                               oh, ow, rheight, rwidth, stream());
  return output;
}

at::Tensor up_lanczos2d_aa(const at::Tensor &input, at::IntArrayRef out_size) {
  if (!up_enabled() || out_size.size() != 2 || input.dim() != 4 || !input.is_cpu() ||
      input.scalar_type() != at::kFloat || !input.is_contiguous() || input.numel() == 0 ||
      out_size[0] <= 0 || out_size[1] <= 0) {
    stats().fallback++;
    return lanczos_fallback(input, out_size);
  }
  const int64_t b = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  const at::Tensor output = draw::create_empty({b, c, oh, ow}, input.options());
  if (output.numel() == 0) return output;
  if (input.sizes() == output.sizes()) {
    // upsample_separable_Nd_kernel_impl's same-size shortcut.
    output.copy_(input);
    stats().lanczos++;
    return output;
  }
  stats().lanczos++;
  // area_pixel_compute_scale<float> per axis (no explicit scales).
  const float hscale = static_cast<float>(ih) / static_cast<float>(oh);
  const float wscale = static_cast<float>(iw) / static_cast<float>(ow);
  at::Tensor temp_in = input;
  const int64_t changed = (ow != iw) + (oh != ih);
  int64_t remaining = changed;
  // Horizontal (W) first, then vertical (H); a pass that is not the last one
  // lands in a contiguous temp exactly like the ATen walk.
  if (ow != iw) {
    remaining -= 1;
    const LanczosAxis ax = lanczos_axis(iw, ow, wscale);
    if (remaining > 0) {
      at::Tensor temp = draw::create_empty({b, c, ih, ow}, input.options());
      lanczos_pass(temp_in, temp, ih, ow, /*dim=*/3, ax);
      temp_in = std::move(temp);
    } else {
      lanczos_pass(temp_in, output, ih, ow, /*dim=*/3, ax);
    }
  }
  if (oh != ih) {
    const LanczosAxis ax = lanczos_axis(ih, oh, hscale);
    // The vertical pass reads the temp whose height is still ih when the
    // horizontal pass ran first (temp_in.size(2)); its output plane rides oh.
    lanczos_pass(temp_in, output, temp_in.size(2), oh, /*dim=*/2, ax);
  }
  return output;
}

const UpsampleRouteStats &upsample_route_stats() { return stats(); }
}  // namespace draw
