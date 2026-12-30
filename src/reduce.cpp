// Host side of the reduction family: the claims mirror the ATen walks the
// ported kernels replicate (see reduce_kernels.cu for the machinery receipts).
// The output_vec_size guards exist because ATen's get_output_vec_size picks 4
// only when the base address, the shape and the strides are all divisible -
// a failing guard would change the config, hence the accumulation order.
#include "reduce.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

#include "kernels.h"

namespace draw {
namespace {

cudaStream_t stream() { return static_cast<cudaStream_t>(current_stream()); }

bool row_aligned(const void *p, size_t bytes) {
  return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

}  // namespace

Tensor reduce_std(const Tensor &x) {
  if (!x.is_cuda() || x.scalar_type() != DType::Float || x.numel() == 0 ||
      !x.is_contiguous()) {
    throw std::runtime_error("reduce_std: unsupported form (claimed: CUDA fp32 contiguous)");
  }
  const int64_t n = x.numel();
  if (n > (int64_t{1} << 31)) throw std::runtime_error("reduce_std: 64-bit indexing unsupported");
  Tensor out = empty({}, TensorOptions().dtype_(DType::Float).device_(x.device()));
  draw_reduce_std_f32(x.const_data_ptr(), out.data_ptr(), 1, n, 1.0, 1, stream());
  return out;
}

std::pair<Tensor, Tensor> reduce_var_mean_lastdim(const Tensor &x) {
  if (!x.is_cuda() || x.scalar_type() != DType::Float || x.numel() == 0 || !x.is_contiguous() ||
      x.dim() < 1) {
    throw std::runtime_error(
        "reduce_var_mean: unsupported form (claimed: CUDA fp32 contiguous, last dim)");
  }
  const int64_t M = x.size(-1);
  int64_t num_outputs = 1;
  for (int64_t i = 0; i < x.dim() - 1; i++) num_outputs *= x.size(i);
  if (M < 1 || num_outputs * M > int64_t{1} << 31) {
    throw std::runtime_error("reduce_var_mean: unsupported shape");
  }
  std::vector<int64_t> out_sizes(x.sizes().begin(), x.sizes().end() - 1);
  const TensorOptions opts = TensorOptions().dtype_(DType::Float).device_(x.device());
  Tensor var = empty(out_sizes, opts);
  Tensor mean = empty(out_sizes, opts);
  draw_reduce_varmean_f32(x.const_data_ptr(), var.data_ptr(), mean.data_ptr(), num_outputs, M,
                          0.0, stream());
  return {var, mean};
}

Tensor reduce_norm2_channels(const Tensor &x) {
  // Three production layouts: the contiguous 5-D [1, C, T, H, W] backbone
  // frame, the contiguous 4-D [1, C, H, W] attention-block fold, and the
  // narrowed encoder strip window - 5-D with the original H pitch kept in
  // stride(1) (a narrow on dim 3/4 of a contiguous frame; the [C, M'] view's
  // rows ride that pitch, so the same per-output accumulation runs unchanged).
  bool strip = false;
  if (!x.is_cuda() || x.numel() == 0 || (x.dim() != 5 && x.dim() != 4)) {
    throw std::runtime_error(
        "reduce_norm2: unsupported form (claimed: CUDA contiguous or narrowed-strip 4/5-D)");
  }
  int64_t row_pitch = 0;
  if (x.is_contiguous()) {
    row_pitch = x.dim() == 5 ? x.size(2) * x.size(3) * x.size(4) : x.size(2) * x.size(3);
  } else if (x.dim() == 5) {
    const int64_t w = x.size(4), hw = x.size(3) * w, thw = x.size(2) * hw;
    if (!(x.stride(4) == 1 && x.stride(3) == w && x.stride(2) == hw &&
          x.stride(1) % thw == 0)) {
      throw std::runtime_error(
          "reduce_norm2: unsupported form (strip layout must keep the row-major inner frame)");
    }
    strip = true;
    row_pitch = x.stride(1) / thw * thw;
    if (row_pitch != x.stride(1)) throw std::runtime_error("reduce_norm2: strip pitch");
  } else {
    throw std::runtime_error(
        "reduce_norm2: unsupported form (4-D must be contiguous)");
  }
  const bool bf16 = x.scalar_type() == DType::BFloat16;
  if (!bf16 && x.scalar_type() != DType::Float) {
    throw std::runtime_error("reduce_norm2: unsupported dtype");
  }
  const int64_t c = x.size(1);
  const int64_t M = x.dim() == 5 ? x.size(2) * x.size(3) * x.size(4) : x.size(2) * x.size(3);
  if (x.dim() == 4 && x.size(0) != 1) {
    // The [C, M] view needs batch 1; folding bt into M is wrong (the reduction
    // is over C per bt). Only batch-1 is claimed.
    throw std::runtime_error("reduce_norm2: batch > 1 4-D unsupported");
  }
  if (M == 0 || M % 4 != 0 || (c * M) % 4 != 0 || c * M > int64_t{1} << 31) {
    throw std::runtime_error("reduce_norm2: unsupported shape (output-vec guards)");
  }
  const int elem = bf16 ? 2 : 4;
  if (!row_aligned(x.const_data_ptr(), static_cast<size_t>(elem) * 4)) {
    throw std::runtime_error("reduce_norm2: input alignment under the vec4 gate");
  }
  Tensor out = x.dim() == 5
                   ? empty({1, 1, x.size(2), x.size(3), x.size(4)},
                           TensorOptions().dtype_(x.scalar_type()).device_(x.device()))
                   : empty({1, 1, x.size(2), x.size(3)},
                           TensorOptions().dtype_(x.scalar_type()).device_(x.device()));
  if (!row_aligned(out.data_ptr(), static_cast<size_t>(elem) * 4)) {
    throw std::runtime_error("reduce_norm2: output alignment under the vec4 gate");
  }
  draw_reduce_norm2(x.const_data_ptr(), out.data_ptr(), elem, c, M, row_pitch, stream());
  (void)strip;
  return out;
}

Tensor reduce_mean_strided(const Tensor &x, int64_t C, int64_t M, int64_t row_stride,
                           int64_t rows) {
  if (!x.is_cuda() || x.scalar_type() != DType::BFloat16 || !x.is_contiguous() || x.numel() == 0 ||
      M % 4 != 0 || rows <= 0 || x.numel() != rows * C * M ||
      (x.const_data_ptr() != nullptr && !row_aligned(x.const_data_ptr(), 16))) {
    throw std::runtime_error("reduce_mean: unsupported form (claimed: bf16 CUDA [rows, C, M] strided)");
  }
  Tensor out = empty({rows * M}, TensorOptions().dtype_(DType::BFloat16).device_(x.device()));
  if (!row_aligned(out.data_ptr(), 16)) {
    throw std::runtime_error("reduce_mean: output alignment under the vec4 gate");
  }
  draw_reduce_mean_strided(x.const_data_ptr(), out.data_ptr(), C, M, row_stride, rows, stream());
  return out;
}

// Integral sums are exact in any reduction order (int64 counts, no overflow at
// tensor sizes); ATen's argmin is documented first-min-wins over exact
// comparisons, which a sequential walk reproduces for any order. Production
// sizes: the TE slot counts (~2k bools) and the flux3 sigma table (17).
Tensor reduce_sum(const Tensor &x) {
  if (x.is_cuda() && x.scalar_type() == DType::Bool) {
    Tensor out = tensor(std::vector<int64_t>{0}, TensorOptions().dtype_(DType::Long).device_(kCUDA));
    draw_reduce_sum_bool(x.const_data_ptr(), out.data_ptr(), x.numel(), stream());
    return out;
  }
  if (!x.is_cpu() || (x.scalar_type() != DType::Bool && x.scalar_type() != DType::Long &&
                      x.scalar_type() != DType::Int)) {
    throw std::runtime_error("reduce_sum: unsupported form (claimed: CPU integral / CUDA bool)");
  }
  int64_t total = 0;
  const int64_t n = x.numel();
  if (x.scalar_type() == DType::Bool) {
    const bool *p = x.const_data_ptr<bool>();
    for (int64_t i = 0; i < n; i++) total += p[i] ? 1 : 0;
  } else if (x.scalar_type() == DType::Long) {
    const int64_t *p = x.const_data_ptr<int64_t>();
    for (int64_t i = 0; i < n; i++) total += p[i];
  } else {
    const int32_t *p = x.const_data_ptr<int32_t>();
    for (int64_t i = 0; i < n; i++) total += p[i];
  }
  return tensor(std::vector<int64_t>{total}, TensorOptions().dtype_(DType::Long));
}

// ATen's argmin walks first-index-wins on exact comparisons; the
// production call sites reduce fp32 sigma tables where the order is
// irrelevant to the value (ties return the smaller index either way).
Tensor reduce_argmin(const Tensor &x) {
  if (x.is_cuda() && x.scalar_type() == DType::Float && x.is_contiguous()) {
    Tensor out = tensor(std::vector<int64_t>{0}, TensorOptions().dtype_(DType::Long).device_(kCUDA));
    draw_reduce_argmin_f32(x.const_data_ptr(), out.data_ptr(), x.numel(), stream());
    return out;
  }
  if (!x.is_cpu() || x.numel() == 0 ||
      (x.scalar_type() != DType::Float && x.scalar_type() != DType::Double)) {
    throw std::runtime_error("reduce_argmin: unsupported form (claimed: fp32 CUDA/CPU)");
  }
  const int64_t n = x.numel();
  int64_t best = 0;
  double best_v = 0;
  if (x.scalar_type() == DType::Float) {
    const float *p = x.const_data_ptr<float>();
    best_v = p[0];
    for (int64_t i = 1; i < n; i++) {
      if (p[i] < best_v) {
        best_v = p[i];
        best = i;
      }
    }
  } else {
    const double *p = x.const_data_ptr<double>();
    best_v = p[0];
    for (int64_t i = 1; i < n; i++) {
      if (p[i] < best_v) {
        best_v = p[i];
        best = i;
      }
    }
  }
  return tensor(std::vector<int64_t>{best}, TensorOptions().dtype_(DType::Long));
}


std::pair<Tensor, Tensor> reduce_aminmax_lastdim(const Tensor &x_in) {
  // A strided input stages contiguous first: aminmax is exact and order-free,
  // so the staged walk is bitwise the ATen walk on the original strides.
  const Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  if (!x.is_cuda() || x.numel() == 0 || x.dim() < 1 ||
      (x.scalar_type() != DType::Float && x.scalar_type() != DType::BFloat16)) {
    throw std::runtime_error(
        "reduce_aminmax: unsupported form (claimed: CUDA fp32/bf16 contiguous last dim)");
  }
  const int64_t m = x.size(-1);
  int64_t rows = 1;
  for (int64_t i = 0; i < x.dim() - 1; i++) rows *= x.size(i);
  std::vector<int64_t> out_sizes = x.sizes().vec();
  out_sizes.back() = 1;
  const TensorOptions opts = TensorOptions().dtype_(DType::Float).device_(x.device());
  Tensor mn = empty(IntArrayRef(out_sizes), opts);
  Tensor mx = empty(IntArrayRef(out_sizes), opts);
  draw_reduce_aminmax_lastdim(x.const_data_ptr(), mn.data_ptr(), mx.data_ptr(), rows, m,
                              x.scalar_type() == DType::Float ? 4 : 2, stream());
  return {mn, mx};
}
}  // namespace draw