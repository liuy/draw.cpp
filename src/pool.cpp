// Host side of the pooling C family: routing counters and the claim gates.
// The kernels are verbatim transcriptions of cpu_adaptive_avg_pool2d{,_channels_last}
// and cpu_avg_pool2d (cpu/AdaptiveAvgPoolKernel.cpp, cpu/AvgPoolKernel.cpp v2.14.0)
// including their at::parallel_for grain, so the only possible bit divergence would
// come from an arithmetic shortcut this file does not take. Parallelism cannot move
// a bit: every output cell is an independent sum over its own window.
#include "pool.h"
#include "create.h"
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>
namespace draw::fampool {
namespace {
PoolRouteStats &stats() {
  static PoolRouteStats s;
  return s;
}
// at::parallel_for's grain shape (grain 0 = ATen's internal default): one worker
// per hardware thread, ranges split round-robin, serial below the grain floor.
void parallel_for(int64_t begin, int64_t end, int64_t /*grain*/,
                  const std::function<void(int64_t, int64_t)> &f) {
  const int64_t n = end - begin;
  const int64_t workers =
      std::min<int64_t>(std::max<int64_t>(1, static_cast<int64_t>(
                                                   std::thread::hardware_concurrency())),
                        n);
  if (workers <= 1) {
    f(begin, end);
    return;
  }
  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(workers - 1));
  const int64_t chunk = (n + workers - 1) / workers;
  for (int64_t w = 1; w < workers; w++) {
    const int64_t lo = begin + w * chunk;
    const int64_t hi = std::min(end, lo + chunk);
    if (lo >= hi) break;
    ts.emplace_back([&f, lo, hi] { f(lo, hi); });
  }
  f(begin, std::min(end, begin + chunk));
  for (auto &t : ts) t.join();
}
// AdaptivePooling.h start_index/end_index - integer-only, no float rounding.
inline int64_t pool_start_index(int64_t a, int64_t b, int64_t c) {
  return (a / b) * c + ((a % b) * c) / b;
}
inline int64_t pool_end_index(int64_t a, int64_t b, int64_t c) {
  return 1 + ((a + 1) * c - 1) / b;
}
bool pool_dtype(const Tensor &x) {
  return x.scalar_type() == DType::Float && x.device().is_cpu();
}
/** cpu_adaptive_avg_pool2d (contiguous path): parallel over the merged batch*
 *  channels dim like ATen, fp32 sums, store = sum / kh / kw - two roundings. */
void adaptive_avg_nchw(const float *in, float *out, int64_t nc, int64_t ih, int64_t iw,
                       int64_t oh, int64_t ow) {
  parallel_for(0, nc, 0, [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; c++) {
      const float *in_ptr = in + c * ih * iw;
      float *out_ptr = out + c * oh * ow;
      for (int64_t r = 0; r < oh; r++) {
        const int64_t ih0 = pool_start_index(r, oh, ih), ih1 = pool_end_index(r, oh, ih);
        const int64_t kh = ih1 - ih0;
        for (int64_t q = 0; q < ow; q++) {
          const int64_t iw0 = pool_start_index(q, ow, iw), iw1 = pool_end_index(q, ow, iw);
          const int64_t kw = iw1 - iw0;
          float sum = 0;
          for (int64_t y = ih0; y < ih1; y++) {
            for (int64_t x = iw0; x < iw1; x++) {
              sum += in_ptr[y * iw + x];
            }
          }
          out_ptr[r * ow + q] =
              static_cast<float>(sum / static_cast<float>(kh) / static_cast<float>(kw));
        }
      }
    }
  });
}
/** cpu_adaptive_avg_pool2d_channels_last: parallel over n*oh*ow output pixels;
 *  the zero/sum passes are plain fp32 adds (vector lanes add the same values in
 *  the same order as scalars), but pass III divides the first channels%8==0
 *  lanes by kh*kw ONCE and the tail lanes /kh/kw TWICE - the vec/scalar split of
 *  the ATen kernel with its two different roundings. */
void adaptive_avg_cl(const float *in, float *out, int64_t nbatch, int64_t channels, int64_t ih,
                     int64_t iw, int64_t oh, int64_t ow) {
  constexpr int64_t kVec = 8;  // Vectorized<float>::size() on the AVX2 builds
  const int64_t vec_end = channels - channels % kVec;
  parallel_for(0, nbatch * oh * ow, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      int64_t t = i;
      const int64_t q = t % ow;
      t /= ow;
      const int64_t r = t % oh;
      const int64_t n = t / oh;
      const int64_t ih0 = pool_start_index(r, oh, ih), ih1 = pool_end_index(r, oh, ih);
      const int64_t iw0 = pool_start_index(q, ow, iw), iw1 = pool_end_index(q, ow, iw);
      const int64_t kh = ih1 - ih0, kw = iw1 - iw0;
      float *out_lane = out + i * channels;
      for (int64_t d = 0; d < channels; d++) {
        out_lane[d] = 0.0f;
      }
      for (int64_t y = ih0; y < ih1; y++) {
        for (int64_t x = iw0; x < iw1; x++) {
          const float *in_lane = in + ((n * ih + y) * iw + x) * channels;
          for (int64_t d = 0; d < channels; d++) {
            out_lane[d] += in_lane[d];
          }
        }
      }
      const float kpk = static_cast<float>(kh * kw);
      for (int64_t d = 0; d < vec_end; d++) {
        out_lane[d] = out_lane[d] / kpk;
      }
      for (int64_t d = vec_end; d < channels; d++) {
        out_lane[d] = out_lane[d] / static_cast<float>(kh) / static_cast<float>(kw);
      }
    }
  });
}
}  // namespace
Tensor pool_adaptive_avg2d(const Tensor &input, const IntArrayRef &out_size) {
  // The claim mirrors _adaptive_avg_pool2d's CPU preconditions; anything else
  // (dtypes, 3D input, CUDA) throws - there is no ATen route to hand it to.
  const bool claim = out_size.size() == 2 && input.dim() == 4 && pool_dtype(input) &&
                     input.numel() > 0 && out_size[0] > 0 && out_size[1] > 0;
  if (!claim) {
    std::string shape = std::to_string(input.dim()) + "D";
    if (input.dim() == 4) {
      shape += " " + std::to_string(input.size(0)) + "x" + std::to_string(input.size(1)) + "x" +
               std::to_string(input.size(2)) + "x" + std::to_string(input.size(3));
    }
    throw std::runtime_error("pool_adaptive_avg2d: unsupported form (input " + shape +
                             (input.is_cuda() ? " CUDA, " : " CPU, ") + "out " +
                             std::to_string(out_size.size()) + "D)");
  }
  const int64_t n = input.size(0), c = input.size(-3);
  const int64_t ih = input.size(-2), iw = input.size(-1);
  const int64_t oh = out_size[0], ow = out_size[1];
  const auto mf = input.suggest_memory_format();
  if (mf != MemoryFormat::Contiguous && mf != MemoryFormat::ChannelsLast) {
    throw std::runtime_error("pool_adaptive_avg2d: unsupported memory format");
  }
  // adaptive_avg_pool2d_out_cpu_template: resize_ with the input's suggested
  // format; the kernel then contiguous(mf)s both sides (no-ops on fresh tensors
  // allocated in mf).
  Tensor output = create_empty({n, c, oh, ow}, input.scalar_type(), input.device(), mf);
  const Tensor in = input.contiguous(mf);
  if (mf == MemoryFormat::ChannelsLast) {
    adaptive_avg_cl(in.const_data_ptr<float>(), output.data_ptr<float>(), n, c, ih, iw,
                    oh, ow);
  } else {
    adaptive_avg_nchw(in.const_data_ptr<float>(), output.data_ptr<float>(), n * c, ih,
                      iw, oh, ow);
  }
  stats().adaptive++;
  return output;
}
Tensor pool_avg2d(const Tensor &input, const IntArrayRef &kernel_size,
                  const IntArrayRef &stride) {
  const bool claim = kernel_size.size() == 2 && stride.size() == 2 && input.dim() == 4 &&
                     pool_dtype(input) && input.numel() > 0 &&
                     input.suggest_memory_format() == MemoryFormat::Contiguous &&
                     kernel_size[0] == 2 && kernel_size[1] == 2 && stride[0] == 2 &&
                     stride[1] == 2 && input.size(-1) >= 2 && input.size(-2) >= 2;
  if (!claim) {
    throw std::runtime_error("pool_avg2d: unsupported form (kernel/stride/dtype/layout claim)");
  }
  const int64_t n = input.size(0), c = input.size(1);
  const int64_t ih = input.size(2), iw = input.size(3);
  // pooling_output_shape<int64_t>(in, k=2, pad=0, d=2, dilation=1, ceil=false):
  // floor((in + 2*0 - dilation*(2-1) - 1)/2) + 1.
  const int64_t oh = (ih - 2) / 2 + 1, ow = (iw - 2) / 2 + 1;
  Tensor output = create_empty({n, c, oh, ow}, input.scalar_type(), input.device());
  const Tensor in = input.contiguous();
  const float *in_data = in.const_data_ptr<float>();
  float *out_data = output.data_ptr<float>();
  const int64_t total = n * c * oh * ow;
  parallel_for(0, total, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; i++) {
      int64_t t = i / ow;
      const int64_t q = i - t * ow;
      const int64_t r = t % oh;
      const int64_t nc = t / oh;
      const int64_t ih0 = r * 2, iw0 = q * 2;
      // The window bounds pre-clamping set pool_size = the divisor
      // (count_include_pad), exactly as AvgPoolKernel.cpp lines 56-64.
      const int64_t ih1 = std::min(ih0 + 2, ih), iw1 = std::min(iw0 + 2, iw);
      const int64_t pool_size = (ih1 - ih0) * (iw1 - iw0);
      const int64_t y0 = std::max<int64_t>(ih0, 0), x0 = std::max<int64_t>(iw0, 0);
      const int64_t y1 = std::min<int64_t>(ih1, ih), x1 = std::min<int64_t>(iw1, iw);
      float sum = 0;
      for (int64_t y = y0; y < y1; y++) {
        const float *row = in_data + (nc * ih + y) * iw;
        for (int64_t x = x0; x < x1; x++) {
          sum += row[x];
        }
      }
      out_data[i] = 0.0f + static_cast<float>(sum / static_cast<float>(pool_size));
    }
  });
  stats().avg++;
  return output;
}
const PoolRouteStats &pool_route_stats() { return stats(); }
}  // namespace draw::fampool
