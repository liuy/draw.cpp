// Host side of the creation/layout C family: guards, the escape hatch, routing
// counters, the layout walk, and the ATen fallbacks. The walk mirrors the ATen
// v2.14.0 sources listed in create.h line for line - the output layout
// (cat_compute_output_memory_format), the legacy skip/wrap rules, the arange/
// linspace generation formulas, the PadNd empty+fill+narrow-copy composite and
// the index_select row gather - because every kernel arm on the ATen side is a
// deterministic byte move, so layout + gather order carry all the bits.
#include "create.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

#include "kernels.h"
#include "tensor.h"

namespace draw {
namespace {

bool create_enabled() {
  // Per-call read (the DRAW_* convention): the escape hatch must be flippable
  // mid-process, which is how the A/B tests exercise both routes.
  const char *flag = std::getenv("DRAW_OPS_CREATE");
  return !(flag && *flag == '0');
}

CreateRouteStats &stats() {
  static CreateRouteStats s;
  return s;
}

bool claim_dtype(at::ScalarType t) {
  return t == at::kBFloat16 || t == at::kHalf || t == at::kFloat ||
         t == at::kInt || t == at::kLong || t == at::kBool || t == at::kByte;
}

int64_t elem_bytes(at::ScalarType t) {
  switch (t) {
    case at::kLong:
    case at::kDouble:
      return 8;
    case at::kFloat:
    case at::kInt:
      return 4;
    case at::kBFloat16:
    case at::kHalf:
      return 2;
    default:
      return 1;
  }
}

/** c10 TensorImpl::compute_contiguous on (sizes, strides) - the dense test the
 *  memcpy fast path needs. */
bool contig_like(at::IntArrayRef sizes, at::IntArrayRef strides) {
  int64_t numel = 1;
  for (int64_t s : sizes) numel *= s;
  if (numel == 0 || sizes.empty()) return true;
  int64_t z = 1;
  for (int64_t d = static_cast<int64_t>(sizes.size()) - 1; d >= 0; d--) {
    if (sizes[d] != 1) {
      if (strides[d] != z) return false;
      z *= sizes[d];
    }
  }
  return true;
}

/** c10 maybe_wrap_dim; nullopt where ATen would raise. */
std::optional<int64_t> wrap_dim(int64_t dim, int64_t dim_post_expr) {
  if (dim_post_expr <= 0) return std::nullopt;
  if (dim >= 0 && dim < dim_post_expr) return dim;
  if (dim < 0 && dim >= -dim_post_expr) return dim + dim_post_expr;
  return std::nullopt;
}

/** legacy_cat_wrap_dim (WrapDimUtils.h): 1-D empty tensors do not anchor the
 *  wrap. */
std::optional<int64_t> legacy_cat_wrap_dim(int64_t dim, at::TensorList tensors) {
  for (const at::Tensor &t : tensors) {
    if (t.dim() == 1 && t.size(0) == 0) continue;
    return wrap_dim(dim, t.dim());
  }
  return dim;
}

/** cat_compute_output_memory_format (TensorShape.cpp): Contiguous wins on the
 *  first contiguous suggest or on diverging suggestions. */
at::MemoryFormat cat_out_mf(at::TensorList tensors) {
  std::optional<at::MemoryFormat> format;
  for (const at::Tensor &t : tensors) {
    const at::MemoryFormat f = t.suggest_memory_format();
    if (f == at::MemoryFormat::Contiguous) return f;
    if (format.has_value() && format.value() != f) return at::MemoryFormat::Contiguous;
    format = f;
  }
  TORCH_CHECK(format.has_value(), "cat_out_mf: no suggestion");
  return format.value();
}

bool cat_should_skip(const at::Tensor &t) { return t.numel() == 0 && t.dim() == 1; }

std::vector<int64_t> out_strides_for(at::IntArrayRef sizes, at::MemoryFormat mf) {
  return mf == at::MemoryFormat::ChannelsLast ? draw::channels_last_strides(sizes)
                                              : draw::contiguous_strides(sizes);
}

/** The copy engine: one strided view into another of identical logical shape.
 *  Dense pairs ride memcpy (the byte result of ATen's contiguous cat arms);
 *  everything else rides draw_create_copy_nd (the byte result of the
 *  narrow+copy_ fallback arm). dst_base locates the destination region in the
 *  output storage; dst strides come from the destination's own layout. */
void copy_block(const at::Tensor &src, char *dst_base, at::IntArrayRef dst_strides,
                int64_t elem, cudaStream_t stream) {
  const int ndim = static_cast<int>(src.dim());
  if (src.numel() == 0) return;
  const at::IntArrayRef sizes = src.sizes();
  if (src.is_contiguous() && contig_like(sizes, dst_strides)) {
    const int64_t bytes = src.numel() * elem;
    if (src.is_cuda()) {
      C10_CUDA_CHECK(cudaMemcpyAsync(dst_base, src.const_data_ptr(), bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
      std::memcpy(dst_base, src.const_data_ptr(), bytes);
    }
    return;
  }
  CreateArr8 s_arr{}, d_arr{}, sz{};
  const at::IntArrayRef src_strides = src.strides();
  for (int d = 0; d < ndim; d++) {
    s_arr.v[d] = src_strides[d] * elem;
    d_arr.v[d] = dst_strides[d] * elem;
    sz.v[d] = sizes[d];
  }
  if (src.is_cuda()) {
    draw_create_copy_nd(src.const_data_ptr(), s_arr, dst_base, d_arr, sz, ndim,
                        static_cast<int>(elem), src.numel(), stream);
    return;
  }
  // Single-threaded CPU gather (the CPU claims are small tables / tile pads).
  const char *sp = static_cast<const char *>(src.const_data_ptr());
  const int64_t total = src.numel();
  for (int64_t lin = 0; lin < total; lin++) {
    int64_t rest = lin, src_off = 0, dst_off = 0;
    for (int d = ndim - 1; d >= 0; d--) {
      const int64_t idx = rest % sz.v[d];
      rest /= sz.v[d];
      src_off += s_arr.v[d] * idx;
      dst_off += d_arr.v[d] * idx;
    }
    std::memcpy(dst_base + dst_off, sp + src_off, elem);
  }
}

/** fill_ with one element bit pattern (zero rides memset), over the whole
 *  dense output storage. */
void fill_dense(char *base, uint64_t pattern, int64_t total, int elem,
                bool cuda, cudaStream_t stream) {
  if (pattern == 0) {
    if (cuda) {
      C10_CUDA_CHECK(cudaMemsetAsync(base, 0, total * elem, stream));
    } else {
      std::memset(base, 0, total * elem);
    }
    return;
  }
  if (cuda) {
    draw_create_fill(base, pattern, elem, total, stream);
    return;
  }
  for (int64_t i = 0; i < total; i++) std::memcpy(base + i * elem, &pattern, elem);
}

/** The fill bit pattern for a claimed dtype, ATen fill_'s value.to<scalar_t>. */
uint64_t fill_pattern(const at::Scalar &value, at::ScalarType dtype) {
  uint64_t pattern = 0;
  switch (dtype) {
    case at::kFloat: {
      const float f = value.to<float>();
      std::memcpy(&pattern, &f, 4);
      break;
    }
    case at::kLong:
    case at::kDouble: {
      const int64_t v = value.to<int64_t>();
      std::memcpy(&pattern, &v, 8);
      break;
    }
    case at::kBFloat16: {
      const at::BFloat16 b = value.to<at::BFloat16>();
      std::memcpy(&pattern, &b, 2);
      break;
    }
    case at::kHalf: {
      const at::Half h = value.to<at::Half>();
      std::memcpy(&pattern, &h, 2);
      break;
    }
    case at::kBool: {
      const bool b = value.to<bool>();
      std::memcpy(&pattern, &b, 1);
      break;
    }
    default: {
      const uint8_t b = value.to<uint8_t>();
      std::memcpy(&pattern, &b, 1);
    }
  }
  return pattern;
}

}  // namespace

at::Tensor create_cat(at::TensorList tensors, int64_t dim) {
  const bool enabled = create_enabled();
  if (enabled && !tensors.empty()) {
    bool claim = true;
    const at::ScalarType dtype = tensors[0].scalar_type();
    for (const at::Tensor &t : tensors) {
      if (t.dim() == 0 || t.is_sparse() || t.is_quantized() || !claim_dtype(t.scalar_type()) ||
          t.scalar_type() != dtype || t.dim() > 8) {
        claim = false;
        break;
      }
    }
    int64_t wrapped = 0, valid = -1;
    at::MemoryFormat mf = at::MemoryFormat::Contiguous;
    std::vector<int64_t> out_sizes;
    if (claim) {
      const std::optional<int64_t> wrap = legacy_cat_wrap_dim(dim, tensors);
      if (!wrap.has_value()) {
        claim = false;
      } else {
        wrapped = wrap.value();
        for (int64_t i = 0; std::cmp_less(i, tensors.size()); i++) {
          if (!cat_should_skip(tensors[i])) {
            valid = i;
            break;
          }
        }
        if (valid < 0) {
          // Legacy all-skipped case: a {0}-sized 1-D output in tensor 0's
          // options (meta::cat's DimVector sizes{0} fallback).
          out_sizes = {0};
        } else if (wrapped >= tensors[valid].dim()) {
          claim = false;
        }
      }
    }
    if (claim && valid >= 0) {
      mf = cat_out_mf(tensors);
      if (mf != at::MemoryFormat::Contiguous &&
          (mf != at::MemoryFormat::ChannelsLast || tensors[valid].dim() != 4)) {
        claim = false;
      }
      at::IntArrayRef base_sizes = tensors[valid].sizes();
      out_sizes.assign(base_sizes.begin(), base_sizes.end());
      int64_t size_at_dim = 0;
      for (const at::Tensor &t : tensors) {
        if (cat_should_skip(t)) continue;
        if (t.dim() != static_cast<int64_t>(base_sizes.size())) {
          claim = false;
          break;
        }
        for (int64_t d = 0; std::cmp_less(d, base_sizes.size()) && claim; d++) {
          if (d != wrapped && t.size(d) != base_sizes[d]) claim = false;
        }
        if (!claim) break;
        size_at_dim += t.size(wrapped);
      }
      if (claim) out_sizes[wrapped] = size_at_dim;
    }
    int dev = 0;
    if (claim) {
      // get_device() is a signed 8-bit DeviceIndex; -1 (CPU) must stay -1, so the
      // widening is sign-guarded instead of the checker's unsigned hop.
      const auto raw_dev = tensors[valid < 0 ? 0 : valid].get_device();
      dev = raw_dev < 0 ? -1 : static_cast<int>(raw_dev);
      for (const at::Tensor &t : tensors) {
        if (t.get_device() != dev) {
          claim = false;
          break;
        }
      }
    }
    if (!claim) {
      stats().fallback++;
      return at::cat(tensors, dim);
    }
    stats().cat++;
    const std::vector<int64_t> strides = out_strides_for(out_sizes, mf);
    int64_t numel = 1;
    for (int64_t s : out_sizes) numel *= s;
    const Storage storage = alloc_storage(numel * elem_bytes(dtype), static_cast<int>(dev));
    const at::Tensor out = to_aten(storage, out_sizes, strides, dtype);
    char *out_base = static_cast<char *>(storage->data);
    cudaStream_t stream =
        dev >= 0 ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream() : static_cast<cudaStream_t>(nullptr);
    int64_t offset = 0;
    for (const at::Tensor &t : tensors) {
      if (cat_should_skip(t)) continue;
      const int64_t base_elems = offset * strides[wrapped];
      copy_block(t, out_base + base_elems * elem_bytes(dtype), strides, elem_bytes(dtype),
                 stream);
      offset += t.size(wrapped);
    }
    return out;
  }
  stats().fallback++;
  return at::cat(tensors, dim);
}

at::Tensor create_stack(at::TensorList tensors, int64_t dim) {
  const bool enabled = create_enabled();
  if (enabled && !tensors.empty() && !tensors[0].is_sparse()) {
    const std::optional<int64_t> wrapped = wrap_dim(dim, tensors[0].dim() + 1);
    bool equal = wrapped.has_value();
    if (equal) {
      const at::IntArrayRef entry = tensors[0].sizes();
      for (const at::Tensor &t : tensors) {
        if (t.sizes() != entry || t.is_sparse() || t.dim() > 8 ||
            !claim_dtype(t.scalar_type()) || t.scalar_type() != tensors[0].scalar_type() ||
            t.get_device() != tensors[0].get_device()) {
          equal = false;
          break;
        }
      }
    }
    if (equal) {
      stats().stack++;
      if (wrapped.value() < tensors[0].dim()) {
        // TensorShape.cpp stack(): cat the raw tensors along wrapped_dim and
        // view to the stacked shape - one can always split a dimension.
        at::Tensor out = create_cat(tensors, wrapped.value());
        std::vector<int64_t> result_sizes(tensors[0].sizes().begin(),
                                          tensors[0].sizes().end());
        result_sizes.insert(result_sizes.begin() + wrapped.value(),
                            static_cast<int64_t>(tensors.size()));
        return out.view(result_sizes);
      }
      // dim == tensors[0].dim(): view cannot express it - unsqueeze then cat
      // (get_stack_inputs unsqueezes at the RAW dim, cat wraps internally).
      std::vector<at::Tensor> unsqueezed;
      unsqueezed.reserve(tensors.size());
      for (const at::Tensor &t : tensors) unsqueezed.push_back(t.unsqueeze(dim));
      return create_cat(unsqueezed, dim);
    }
  }
  stats().fallback++;
  return at::stack(tensors, dim);
}

namespace {
/** compute_arange_size (RangeUtils.h) - double-precision ceil on the float
 *  branches; the int64 all-integral fast path mirrors the source branch. */
int64_t arange_size(const at::Scalar &start, const at::Scalar &end,
                    const at::Scalar &step, bool is_long) {
  if (is_long && start.isIntegral(false) && end.isIntegral(false) && step.isIntegral(false)) {
    const int64_t xstart = start.to<int64_t>(), xend = end.to<int64_t>(),
                   xstep = step.to<int64_t>();
    const int64_t sgn = (xstep > 0) - (xstep < 0);
    // The source divides int64 operands (truncating) BEFORE the ceil - the
    // double division would round 129/2 up to 65 where ATen says 64.
    const double size_d = std::ceil((xend - xstart + xstep - sgn) / xstep);
    return static_cast<int64_t>(size_d);
  }
  return static_cast<int64_t>(
      std::ceil((end.to<double>() - start.to<double>()) / step.to<double>()));
}

/** arange_check_bounds (RangeUtils.h); false where ATen would raise. */
bool arange_bounds_ok(const at::Scalar &start, const at::Scalar &end,
                      const at::Scalar &step) {
  const double dstart = start.to<double>(), dend = end.to<double>(),
               dstep = step.to<double>();
  if (!(dstep > 0) && !(dstep < 0)) return false;
  if (!std::isfinite(dstart) || !std::isfinite(dend)) return false;
  return (dstep > 0 && dend >= dstart) || (dstep < 0 && dend <= dstart);
}

at::Tensor arange_out(const at::Scalar &start, const at::Scalar &end,
                      const at::Scalar &step, const at::TensorOptions &options) {
  const bool enabled = create_enabled();
  const bool has_dtype = options.has_dtype();
  const bool dtype_ok =
      has_dtype ? options.dtype() == at::kFloat || options.dtype() == at::kLong
                : start.isIntegral(false) && end.isIntegral(false) && step.isIntegral(false);
  const at::Device device = options.has_device() ? options.device() : at::Device(at::kCPU);
  const bool device_ok = device.type() == at::kCPU ||
                         (device.type() == at::kCUDA && device.index() >= 0);
  const bool is_long = has_dtype ? options.dtype() == at::kLong : true;
  const bool cuda = device_ok && device.type() == at::kCUDA;
  const int dev_index = cuda ? static_cast<int>(device.index()) : -1;
  if (!enabled || !dtype_ok || !device_ok || !arange_bounds_ok(start, end, step)) {
    stats().fallback++;
    return at::arange(start, end, step, options);
  }
  // fp32 CPU claims only integral start/step (the ATen CPU kernel mixes a
  // vectorized fill whose lanes re-round (float(start+step*idx) + k*step),
  // bit-equal to the double walkway only for exact values) - decided before
  // the route counter so an unclaimed regime counts fallback only.
  if (is_long || cuda ||
      (start.isIntegral(false) && step.isIntegral(false))) {
    const int64_t n = arange_size(start, end, step, is_long);
    const Storage storage = alloc_storage(n * (is_long ? 8 : 4), dev_index);
    stats().arange++;
    const at::Tensor out =
        to_aten(storage, {n}, {1}, is_long ? at::kLong : at::kFloat);
    if (n == 0) return out;
    if (is_long) {
      const int64_t xstart = start.to<int64_t>(), xstep = step.to<int64_t>();
      if (cuda) {
        draw_create_arange_i64(storage->data, xstart, xstep, n,
                               at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_index)).stream());
      } else {
        int64_t *p = static_cast<int64_t *>(storage->data);
        for (int64_t i = 0; i < n; i++) p[i] = xstart + xstep * i;
      }
      return out;
    }
    if (cuda) {
      draw_create_arange_f32(storage->data, start.to<float>(), step.to<float>(), n,
                             at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_index)).stream());
      return out;
    }
    const double xstart = start.to<double>(), xstep = step.to<double>();
    float *p = static_cast<float *>(storage->data);
    for (int64_t i = 0; i < n; i++) {
      p[i] = static_cast<float>(xstart + xstep * static_cast<double>(i));
    }
    return out;
  }
  stats().fallback++;
  return at::arange(start, end, step, options);
}
}  // namespace

at::Tensor create_arange(const at::Scalar &end, const at::TensorOptions &options) {
  return arange_out(at::Scalar(static_cast<int64_t>(0)), end, at::Scalar(static_cast<int64_t>(1)), options);
}

at::Tensor create_arange(const at::Scalar &start, const at::Scalar &end,
                         const at::TensorOptions &options) {
  return arange_out(start, end, at::Scalar(static_cast<int64_t>(1)), options);
}

at::Tensor create_arange(const at::Scalar &start, const at::Scalar &end,
                         const at::Scalar &step, const at::TensorOptions &options) {
  return arange_out(start, end, step, options);
}

at::Tensor create_linspace(const at::Tensor &start, const at::Tensor &end, int64_t steps,
                           const at::TensorOptions &options) {
  // RangeFactories.cpp: the tensor overload checks 0-dim and delegates via
  // .item() to the scalar overload.
  TORCH_CHECK(start.dim() == 0 && end.dim() == 0,
              "linspace only supports 0-dimensional start and end tensors");
  return create_linspace(start.item(), end.item(), steps, options);
}

at::Tensor create_linspace(const at::Scalar &start, const at::Scalar &end, int64_t steps,
                           const at::TensorOptions &options) {
  const bool enabled = create_enabled();
  const bool dtype_ok = options.has_dtype() && options.dtype() == at::kFloat;
  const at::Device device = options.has_device() ? options.device() : at::Device(at::kCPU);
  const bool device_ok = device.type() == at::kCPU ||
                         (device.type() == at::kCUDA && device.index() >= 0);
  if (!enabled || steps < 0 || !dtype_ok || !device_ok) {
    stats().fallback++;
    return at::linspace(start, end, steps, options);
  }
  stats().linspace++;
  const bool cuda = device.type() == at::kCUDA;
  const int dev_index = cuda ? static_cast<int>(device.index()) : -1;
  const Storage storage = alloc_storage(steps * 4, dev_index);
  const at::Tensor out = to_aten(storage, {steps}, {1}, at::kFloat);
  if (steps == 0) return out;
  const float fstart = start.to<float>(), fend = end.to<float>();
  if (steps == 1) {
    // ATen's fill_(start) arm: one element = start.to<scalar_t>().
    static_cast<float *>(storage->data)[0] = fstart;
    return out;
  }
  if (cuda) {
    draw_create_linspace_f32(storage->data, fstart, fend, steps,
                             at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_index)).stream());
  } else {
    const float fstep = (fend - fstart) / static_cast<float>(steps - 1);
    const int64_t halfway = steps / 2;
    float *p = static_cast<float *>(storage->data);
    for (int64_t i = 0; i < steps; i++) {
      // The wheel contracts mul+add here (-ffp-contract=fast at its build);
      // this TU's gcc does not, so the single rounding is pinned explicitly.
      p[i] = i < halfway ? std::fmaf(fstep, static_cast<float>(i), fstart)
                         : std::fmaf(-fstep, static_cast<float>(steps - i - 1), fend);
    }
  }
  return out;
}

at::Tensor create_pad(const at::Tensor &self, at::IntArrayRef pad,
                      const at::Scalar &value) {
  const bool enabled = create_enabled();
  if (enabled && pad.size() % 2 == 0 && !self.is_quantized() && !self.is_sparse() &&
      static_cast<int64_t>(pad.size()) / 2 <= self.dim() && claim_dtype(self.scalar_type()) &&
      (self.is_cuda() || self.is_cpu()) && self.dim() <= 8) {
    // PadNd::constant_pad_nd verbatim: narrow negative pads off the input, the
    // all-non-positive shortcut stays on ATen (clone arm), positive pads grow
    // new_shape; output = empty(new_shape, suggest_memory_format) + fill_(value)
    // + narrowed-view copy of the input.
    const int64_t l_inp = self.dim();
    const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
    const int64_t l_diff = l_inp - l_pad;
    at::Tensor c_input = self;
    bool all_pads_non_positive = true;
    bool claim = true;
    for (int64_t i = l_diff; i < l_inp; i++) {
      const int64_t pad_idx = 2 * (l_inp - i - 1);
      if (pad[pad_idx] < 0) {
        c_input = c_input.narrow(i, -pad[pad_idx], c_input.size(i) + pad[pad_idx]);
      } else if (pad[pad_idx] != 0) {
        all_pads_non_positive = false;
      }
      if (pad[pad_idx + 1] < 0) {
        c_input = c_input.narrow(i, 0, c_input.size(i) + pad[pad_idx + 1]);
      } else if (pad[pad_idx + 1] != 0) {
        all_pads_non_positive = false;
      }
    }
    std::vector<int64_t> new_shape;
    if (!all_pads_non_positive) {
      new_shape.reserve(l_diff + l_pad);
      for (int64_t i = 0; i < l_diff; i++) new_shape.push_back(self.size(i));
      for (int64_t i = 0; i < l_pad; i++) {
        const int64_t pad_idx = static_cast<int64_t>(pad.size()) - ((i + 1) * 2);
        const int64_t new_dim = self.size(l_diff + i) + pad[pad_idx] + pad[pad_idx + 1];
        if (new_dim < 0) {
          claim = false;
          break;
        }
        new_shape.push_back(new_dim);
      }
    }
    const at::MemoryFormat mf = self.suggest_memory_format();
    if (claim && !all_pads_non_positive && mf != at::MemoryFormat::Contiguous &&
        (mf != at::MemoryFormat::ChannelsLast || self.dim() != 4)) {
      claim = false;
    }
    if (!claim || all_pads_non_positive) {
      stats().fallback++;
      return at::constant_pad_nd(self, pad, value);
    }
    stats().pad++;
    const at::ScalarType dtype = self.scalar_type();
    const int dev = self.is_cuda() ? static_cast<int>(self.get_device()) : -1;
    const std::vector<int64_t> strides = out_strides_for(new_shape, mf);
    const int64_t fill_numel = std::accumulate(new_shape.begin(), new_shape.end(),
                                               int64_t{1}, std::multiplies<>());
    const Storage storage = alloc_storage(fill_numel * elem_bytes(dtype), dev);
    const at::Tensor output = to_aten(storage, new_shape, strides, dtype);
    cudaStream_t stream = self.is_cuda()
                              ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream()
                              : static_cast<cudaStream_t>(nullptr);
    fill_dense(static_cast<char *>(storage->data), fill_pattern(value, dtype), fill_numel,
               static_cast<int>(elem_bytes(dtype)), self.is_cuda(), stream);
    // The narrowed-view copy: carve the positive pads out of the output, then
    // copy the narrowed input in (ATen's c_output.copy_(c_input)).
    at::Tensor c_output = output;
    for (int64_t i = l_diff; i < l_inp; i++) {
      const int64_t pad_idx = 2 * (l_inp - i - 1);
      if (pad[pad_idx] > 0) {
        c_output = c_output.narrow(i, pad[pad_idx], c_output.size(i) - pad[pad_idx]);
      }
      if (pad[pad_idx + 1] > 0) {
        c_output = c_output.narrow(i, 0, c_output.size(i) - pad[pad_idx + 1]);
      }
    }
    copy_block(c_input, static_cast<char *>(c_output.data_ptr()), c_output.strides(),
               elem_bytes(dtype), stream);
    return output;
  }
  stats().fallback++;
  return at::constant_pad_nd(self, pad, value);
}

at::Tensor create_index_select(const at::Tensor &self, int64_t dim,
                               const at::Tensor &index) {
  const bool enabled = create_enabled();
  const bool claimable = enabled && self.is_cuda() && self.is_contiguous() &&
                         self.dim() >= 1 && index.is_cuda() && index.is_contiguous() &&
                         index.dim() <= 1 && index.scalar_type() == at::kLong &&
                         claim_dtype(self.scalar_type()) && self.dim() <= 8;
  if (claimable) {
    const std::optional<int64_t> wrapped = wrap_dim(dim, self.dim());
    if (wrapped.has_value() && wrapped.value() < self.dim()) {
      const int64_t num_indices = index.numel();
      std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end());
      sizes[wrapped.value()] = num_indices;
      int64_t out_total = 1;
      for (int64_t s : sizes) out_total *= s;
      stats().index_select++;
      const int64_t slice_elems =
          out_total == 0 ? 0 : self.numel() / self.size(wrapped.value());
      const Storage storage = alloc_storage(out_total * elem_bytes(self.scalar_type()),
                                            static_cast<int>(self.get_device()));
      const at::Tensor out =
          to_aten(storage, sizes, draw::contiguous_strides(sizes), self.scalar_type());
      if (out_total > 0) {
        draw_create_index_select(storage->data, self.const_data_ptr(),
                                 index.const_data_ptr(), num_indices, slice_elems,
                                 static_cast<int>(elem_bytes(self.scalar_type())),
                                 at::cuda::getCurrentCUDAStream(self.get_device()).stream());
      }
      return out;
    }
  }
  stats().fallback++;
  return at::index_select(self, dim, index);
}

const CreateRouteStats &create_route_stats() { return stats(); }
}  // namespace draw
