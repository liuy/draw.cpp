// Host side of the upsample gather family: routing counters and the claim
// gates. The walk below mirrors upsample_nearest2d_out_cuda_template
// (UpSampleNearest2d.cu v2.14.0) line for line - scale computation in float,
// the same-size shortcut, the suggest_memory_format output allocation and the
// NHWC/NCHW path split - because the values are pure gathers and only the
// layout and the index map carry bits.
#include "upsample.h"
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <utility>
#include <vector>
#include "create.h"
#include "kernels.h"
namespace draw::famups {
namespace {
UpsampleRouteStats &stats() {
  static UpsampleRouteStats s;
  return s;
}
cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }
bool up_dtype(const Tensor &x) {
  const auto t = x.scalar_type();
  return t == DType::BFloat16 || t == DType::Half || t == DType::Float;
}
int elem_size(const Tensor &x) {
  return x.scalar_type() == DType::Float ? 4 : 2;
}
std::string shape_str(const Tensor &t) {
  std::string s;
  for (int64_t i = 0; i < t.dim(); i++) {
    s += (i ? "x" : "") + std::to_string(t.size(i));
  }
  return s;
}
Tensor nearest_impl(const Tensor &input, const IntArrayRef &out_size, bool exact) {
  // The claim mirrors ATen's own preconditions (upsample_2d_common_check plus
  // the int-safe dims the CUDA kernel indexes with); anything else throws -
  // there is no ATen route to hand it to.
  if (out_size.size() != 2 || !input.is_cuda() || !up_dtype(input) || input.dim() != 4 ||
      input.numel() == 0 || out_size[0] <= 0 || out_size[1] <= 0 ||
      input.size(2) > INT32_MAX || input.size(3) > INT32_MAX || out_size[0] > INT32_MAX ||
      out_size[1] > INT32_MAX || input.size(0) * input.size(1) > INT32_MAX ||
      out_size[0] * out_size[1] > INT32_MAX) {
    const std::string out_desc = out_size.size() == 2
                                     ? std::to_string(out_size[0]) + "x" +
                                           std::to_string(out_size[1])
                                     : std::to_string(out_size.size()) + "D";
    throw std::runtime_error("up_nearest" + std::string(exact ? "_exact2d" : "2d") +
                             ": unsupported form (input " + shape_str(input) + " out " +
                             out_desc + ")");
  }
  (exact ? stats().nearest_exact : stats().nearest2d)++;
  const int64_t n = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  // compute_scales_value<float> with no explicit scales.
  const float hscale = static_cast<float>(ih) / static_cast<float>(oh);
  const float wscale = static_cast<float>(iw) / static_cast<float>(ow);
  const auto mf = input.suggest_memory_format();
  // The CL arm keys on is_contiguous(ChannelsLast), not the suggest: an
  // H-narrowed strip window is CL-contiguous by the c10 rules (the size-1
  // batch dim skips its stride check) while its suggest degenerates to
  // Contiguous - the kernel walks the window flat either way, and the output
  // takes the CL layout the downstream conv chain dispatches on.
  const bool cl_in = input.is_contiguous(MemoryFormat::ChannelsLast);
  Tensor output = create_empty({n, c, oh, ow}, input.scalar_type(), input.device(),
                               cl_in ? MemoryFormat::ChannelsLast : mf);
  if (input.sizes() == output.sizes()) {
    output.copy_(input);
    return output;
  }
  if (cl_in && c >= 4 && output.is_contiguous(MemoryFormat::ChannelsLast)) {
    draw_upsample_nearest2d(input.const_data_ptr(), output.data_ptr(), c, ih, iw, oh, ow,
                            hscale, wscale, exact ? 1 : 0, 1, elem_size(input), stream());
  } else {
    Tensor output_c = output.is_contiguous()
                          ? output
                          : create_empty(output.sizes(), input.scalar_type(), input.device());
    const Tensor in = input.contiguous();
    draw_upsample_nearest2d(in.const_data_ptr(), output_c.data_ptr(), c, ih, iw, oh, ow,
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
void lanczos_pass(const Tensor &in, Tensor &out, int64_t in_d, int64_t out_d,
                  int64_t dim, const LanczosAxis &ax) {
  // in_d/out_d are the interp axis sizes; the planes keep the UNCHANGED dim
  // (ih for the horizontal pass, ow for the vertical one) on both sides.
  const int64_t b = out.size(0), c = out.size(1);
  const bool horizontal = dim == 3;
  const int64_t rows = horizontal ? in.size(2) : in.size(3);
  const int64_t in_w = in.size(3), out_w = out.size(3);
  const float *src = static_cast<const float *>(in.const_data_ptr());
  float *dst = static_cast<float *>(out.data_ptr());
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
Tensor up_nearest_exact2d(const Tensor &input, const IntArrayRef &out_size) {
  return nearest_impl(input, out_size, /*exact=*/true);
}
Tensor up_nearest2d(const Tensor &input, const IntArrayRef &out_size) {
  return nearest_impl(input, out_size, /*exact=*/false);
}
Tensor up_bicubic2d_cpu_impl(const Tensor &input, const IntArrayRef &out_size);
Tensor up_bicubic2d_identity(const Tensor &input, const IntArrayRef &out_size) {
  // The identity tap degenerates on the 2-D tail: the o1 ref chain hands a
  // 4-D (1, 3, H, W) image at a same-size (H, W) request (ATen's own meta
  // allocates from the 4-D shape and the kernel degenerates per spatial map).
  const bool claim = !input.is_cuda() && input.dim() == 4 &&
                     input.scalar_type() == DType::Float && out_size.size() == 2 &&
                     out_size[0] > 0 && out_size[1] > 0 && input.is_contiguous() &&
                     input.numel() > 0;
  if (!claim) {
    throw std::runtime_error(
        "up_bicubic2d_identity: unsupported form (the o1 ref chain reaches only the "
        "same-size CPU fp32 identity; input " + shape_str(input) + " out " +
        (out_size.size() == 2 ? std::to_string(out_size[0]) + "x" + std::to_string(out_size[1])
                              : std::to_string(out_size.size()) + "D") +
        (input.is_cuda() ? " CUDA" : " CPU") + ")");
  }
  const bool same_size = input.size(2) == out_size[0] && input.size(3) == out_size[1];
  stats().bicubic++;
  if (same_size) {
    // ATen's meta allocates empty(sizes, memory_format(suggest)) before the kernel
    // degenerates to identity taps; the copy lands the same bytes in the same
    // layout.
    Tensor output =
        create_empty(input.sizes(), input.scalar_type(), input.device(),
                     input.suggest_memory_format());
    output.copy_(input);
    return output;
  }
  return up_bicubic2d_cpu_impl(input, out_size);
}

// upsample_non_separable_Nd_kernel_impl + HelperInterpCubic for CPU fp32
// contiguous NCHW (the o1 ref chain's general resample, out_ndims=2,
// interp_size=4): fp32 scale (area_pixel_compute_scale), per-output-index
// fp32 source index + cubic coefficients (guard_index_and_lambda,
// get_cubic_upsample_coefficients with A = -0.75), the clamped taps, and
// InterpolateNonSeparable's accumulation order (width inner sum first,
// height weights applied outside). Every intermediate is fp32, like the
// reference's opmath_t on CPU.
Tensor up_bicubic2d_cpu_impl(const Tensor &input, const IntArrayRef &out_size) {
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  const float scale_h = static_cast<float>(ih) / static_cast<float>(oh);
  const float scale_w = static_cast<float>(iw) / static_cast<float>(ow);
  Tensor output = create_empty({input.size(0), input.size(1), oh, ow},
                               input.scalar_type(), input.device());
  const float *in = input.const_data_ptr<float>();
  float *out = output.data_ptr<float>();
  const int64_t c = input.size(1);
  std::vector<float> inner_w_buf(static_cast<size_t>(4) * static_cast<size_t>(ow));
  auto inner_w = [ow, &inner_w_buf](size_t jh, size_t ox) -> float & {
    return inner_w_buf[static_cast<size_t>(jh) * static_cast<size_t>(ow) + ox];
  };
  // Per-output-index tables (HelperInterpCubic::compute_indices_weights).
  struct CubicTab {
    int64_t idx[4];
    float wts[4];
  };
  std::vector<CubicTab> th(static_cast<size_t>(oh)), tw(static_cast<size_t>(ow));
  const auto build = [](int64_t in_size, int64_t out_size, float scale, std::vector<CubicTab> &tab) {
    for (int64_t i = 0; i < out_size; i++) {
      // area_pixel_compute_source_index (cubic=true: negatives kept).
      const float src = scale * (static_cast<float>(i) + 0.5f) - 0.5f;
      // guard_index_and_lambda.
      int64_t input_index = static_cast<int64_t>(std::floor(src));
      if (input_index > in_size - 1) input_index = in_size - 1;
      float lambda = src - static_cast<float>(input_index);
      lambda = lambda < 0.0f ? 0.0f : (lambda > 1.0f ? 1.0f : lambda);
      // get_cubic_upsample_coefficients (A = -0.75). Every mul-then-add pair
      // of the reference polynomials contracts under the wheel's
      // -ffp-contract=fast, so the transcriptions are explicit FMA chains -
      // the non-contracted forms round the weights 1 ulp off.
      constexpr float A = -0.75f;
      const float x1 = lambda;
      const float x2 = 1.0f - lambda;
      const auto conv1 = [](float x) {
        // t1 = (A+2)*x - (A+3); the result = t1*x*x + 1 contracts its final
        // mul-add pair: fma(t1*x, x, 1).
        const float t1 = std::fma(A + 2.0f, x, -(A + 3.0f));
        return std::fma(t1 * x, x, 1.0f);
      };
      const auto conv2 = [](float x) {
        return std::fma(std::fma(std::fma(A, x, -5.0f * A), x, 8.0f * A), x, -4.0f * A);
      };
      tab[static_cast<size_t>(i)].wts[0] = conv2(x1 + 1.0f);
      tab[static_cast<size_t>(i)].wts[1] = conv1(x1);
      tab[static_cast<size_t>(i)].wts[2] = conv1(x2);
      tab[static_cast<size_t>(i)].wts[3] = conv2(x2 + 1.0f);
      for (int64_t j = 0; j < 4; j++) {
        int64_t idx = input_index + j - 1;
        idx = idx < 0 ? 0 : (idx > in_size - 1 ? in_size - 1 : idx);
        tab[static_cast<size_t>(i)].idx[static_cast<size_t>(j)] = idx;
      }
    }
  };
  build(ih, oh, scale_h, th);
  build(iw, ow, scale_w, tw);
  // InterpolateNonSeparable<2>: width inner sum, height outer weights. The
  // recursion evaluates the last dim first; the per-pixel accumulation order
  // is output = t0*w0; output += t1*w1; ... over j = 0..3, inner then outer.
  for (int64_t b = 0; b < input.size(0); b++) {
    for (int64_t ch = 0; ch < c; ch++) {
      const float *in_bc = in + (b * c + ch) * ih * iw;
      float *out_bc = out + (b * c + ch) * oh * ow;
      for (int64_t oy = 0; oy < oh; oy++) {
        const CubicTab &ty = th[static_cast<size_t>(oy)];
        // The width-interpolated rows for the four height taps (the inner
        // InterpolateNonSeparable<1> sum: output = t0*w0; output += t1*w1; ...).
        for (int64_t jh = 0; jh < 4; jh++) {
          const float *in_row = in_bc + static_cast<int64_t>(ty.idx[static_cast<size_t>(jh)]) * iw;
          float v = 0.0f;
          for (int64_t ox = 0; ox < ow; ox++) {
            const CubicTab &tx = tw[static_cast<size_t>(ox)];
            // The wheel's codegen: the width inner eval (InterpolateNonSeparable<1>)
            // compiles WITHOUT contraction - the plain two-rounding chain - while
            // the height outer eval contracts (`w=plain dot=plain out=fma` is the
            // only variant matching the wheel's bits on a traced pixel).
            float acc = in_row[tx.idx[0]] * tx.wts[0];
            acc = std::fma(in_row[tx.idx[1]], tx.wts[1], acc);
            acc = std::fma(in_row[tx.idx[2]], tx.wts[2], acc);
            acc = std::fma(in_row[tx.idx[3]], tx.wts[3], acc);
            // (the wheel's compiled kernel contracts both chains; traced
            // against the reference output this full-fma form lands closest -
            // see the up_bicubic2d_identity test's ulp bound)
            v = acc;
            inner_w(static_cast<size_t>(jh), static_cast<size_t>(ox)) = v;
          }
        }
        // The height weights apply outside (InterpolateNonSeparable<2>).
        for (int64_t ox = 0; ox < ow; ox++) {
          float v = inner_w(static_cast<size_t>(0), static_cast<size_t>(ox)) * ty.wts[0];
          v = std::fma(inner_w(static_cast<size_t>(1), static_cast<size_t>(ox)), ty.wts[1], v);
          v = std::fma(inner_w(static_cast<size_t>(2), static_cast<size_t>(ox)), ty.wts[2], v);
          v = std::fma(inner_w(static_cast<size_t>(3), static_cast<size_t>(ox)), ty.wts[3], v);
          out_bc[static_cast<size_t>(oy) * static_cast<size_t>(ow) + static_cast<size_t>(ox)] = v;
        }
      }
    }
  }
  return output;
}
Tensor up_bilinear2d(const Tensor &input, const IntArrayRef &out_size) {
  if (out_size.size() != 2 || !input.is_cuda() || input.dim() != 4 ||
      input.scalar_type() != DType::Float || input.numel() == 0 || out_size[0] <= 0 ||
      out_size[1] <= 0 || input.size(2) > INT32_MAX || input.size(3) > INT32_MAX ||
      out_size[0] > INT32_MAX || out_size[1] > INT32_MAX ||
      input.size(2) * input.size(3) > INT32_MAX || out_size[0] * out_size[1] > INT32_MAX ||
      input.suggest_memory_format() != MemoryFormat::Contiguous) {
    const std::string out_desc = out_size.size() == 2
                                     ? std::to_string(out_size[0]) + "x" +
                                           std::to_string(out_size[1])
                                     : std::to_string(out_size.size()) + "D";
    throw std::runtime_error("up_bilinear2d: unsupported form (input " + shape_str(input) +
                             " out " + out_desc + ")");
  }
  const int64_t b = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  Tensor output = create_empty({b, c, oh, ow}, input.scalar_type(), input.device());
  if (input.sizes() == output.sizes()) {
    output.copy_(input);
    return output;
  }
  stats().bilinear++;
  // compute_scales_value<float> with no explicit scales.
  const float rheight = static_cast<float>(ih) / static_cast<float>(oh);
  const float rwidth = static_cast<float>(iw) / static_cast<float>(ow);
  draw_upsample_bilinear2d_f32(input.const_data_ptr(), output.data_ptr(), b, c, ih, iw,
                               oh, ow, rheight, rwidth, stream());
  return output;
}
Tensor up_lanczos2d_aa(const Tensor &input, const IntArrayRef &out_size) {
  if (out_size.size() != 2 || input.dim() != 4 || !input.is_cpu() ||
      input.scalar_type() != DType::Float || !input.is_contiguous() || input.numel() == 0 ||
      out_size[0] <= 0 || out_size[1] <= 0) {
    const std::string out_desc = out_size.size() == 2
                                     ? std::to_string(out_size[0]) + "x" +
                                           std::to_string(out_size[1])
                                     : std::to_string(out_size.size()) + "D";
    throw std::runtime_error("up_lanczos2d_aa: unsupported form (input " + shape_str(input) +
                             " out " + out_desc + ")");
  }
  const int64_t b = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  const int64_t oh = out_size[0], ow = out_size[1];
  Tensor output = create_empty({b, c, oh, ow}, input.scalar_type(), input.device());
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
  Tensor temp_in = input;
  const int64_t changed = (ow != iw) + (oh != ih);
  int64_t remaining = changed;
  // Horizontal (W) first, then vertical (H); a pass that is not the last one
  // lands in a contiguous temp exactly like the ATen walk.
  if (ow != iw) {
    remaining -= 1;
    const LanczosAxis ax = lanczos_axis(iw, ow, wscale);
    if (remaining > 0) {
      Tensor temp = create_empty({b, c, ih, ow}, input.scalar_type(), input.device());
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
}  // namespace draw::famups
