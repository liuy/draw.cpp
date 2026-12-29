// Host side of the creation/layout C family: guards, the escape hatch, routing
// counters, the layout walk, and the ATen fallbacks. The walk mirrors the ATen
// v2.14.0 sources listed in create.h line for line - the output layout
// (cat_compute_output_memory_format), the legacy skip/wrap rules, the arange/
// linspace generation formulas, the PadNd empty+fill+narrow-copy composite and
// the index_select row gather - because every kernel arm on the ATen side is a
// deterministic byte move, so layout + gather order carry all the bits.
#include "create.h"
#include "compat.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <string>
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

// DRAW_PROFILE diagnostics: per-op claim counts, host wall time and device time
// (event pairs summed once at exit - per-call cudaEventElapsedTime would sync the
// stream and distort the run). Read-only on the route logic; the flag is
// process-stable so the branches fold away in production runs.
struct CreateProfile {
  bool on = false;
  struct SpanRec {
    cudaEvent_t a = nullptr, b = nullptr;
    cudaStream_t stream = nullptr;
    int shape = -1;  // index into shape_names, cat-only
  };
  struct Op {
    int64_t calls = 0, fallbacks = 0;
    int64_t memcpy_ops = 0, kernel_ops = 0, cpu_ops = 0;
    double host_ms = 0;
    int64_t bytes = 0;
    std::vector<SpanRec> spans;
  };
  Op cat, stack, pad, arange, linspace, index_select;
  Op empty, fill, tensor, chunk, embedding, tril;
  bool dumped = false;
  // cat aggregation per call shape: out sizes + wrapped dim + input count +
  // per-input contiguity - the memcpy fast path is exactly what the
  // contiguous/contiguous pair buys, so the key makes the hot shapes' route
  // visible next to their cost.
  struct ShapeAgg {
    int64_t count = 0, bytes = 0;
    double gpu_ms = 0;
  };
  std::map<std::string, int> shape_ids;
  std::vector<ShapeAgg> shape_aggs;
  std::vector<std::string> shape_names;

  const char *name(const Op *op) const {
    return op == &cat        ? "cat"
           : op == &stack    ? "stack"
           : op == &pad      ? "pad"
           : op == &arange   ? "arange"
           : op == &linspace ? "linspace"
           : op == &index_select ? "index_select"
           : op == &empty    ? "empty"
           : op == &fill     ? "fill"
           : op == &tensor   ? "tensor"
           : op == &chunk    ? "chunk"
           : op == &embedding ? "embedding"
           : op == &tril     ? "tril"
                             : "?";
  }

  void begin(Op &op, bool is_cuda, cudaStream_t stream, int shape = -1) {
    // stream may be the legacy default stream's null handle - a valid CUDA
    // stream; CPU-ness is carried by is_cuda, not by the pointer.
    if (!on || !is_cuda) return;
    SpanRec rec;
    const cudaError_t ea = cudaEventCreate(&rec.a);
    if (ea != cudaSuccess) return;
    if (cudaEventCreate(&rec.b) != cudaSuccess) {
      cudaEventDestroy(rec.a);
      return;
    }
    rec.stream = stream;
    rec.shape = shape;
    cudaEventRecord(rec.a, stream);
    op.spans.push_back(rec);
  }
  void end(Op &op) {
    if (!on || op.spans.empty()) return;
    const SpanRec &rec = op.spans.back();
    cudaEventRecord(rec.b, rec.stream);
  }
  int shape_id(const std::string &key) {
    const auto it = shape_ids.find(key);
    if (it != shape_ids.end()) return it->second;
    const int id = static_cast<int>(shape_names.size());
    shape_ids.emplace(key, id);
    shape_names.push_back(key);
    shape_aggs.push_back({});
    return id;
  }

  void dump() {
    if (!on || dumped) return;
    dumped = true;
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (Op *op : {&cat, &stack, &pad, &arange, &linspace, &index_select,
                   &empty, &fill, &tensor, &chunk, &embedding, &tril}) {
      double gpu = 0;
      for (SpanRec &rec : op->spans) {
        float ms = 0;
        const cudaError_t err = cudaEventElapsedTime(&ms, rec.a, rec.b);
        if (err == cudaSuccess) {
          gpu += ms;
          if (rec.shape >= 0) shape_aggs[static_cast<size_t>(rec.shape)].gpu_ms += ms;
        } else if (op->spans.size() > 0 && &rec == &op->spans.front()) {
          std::fprintf(stderr, "[create-profile] elapsed err=%s a=%p b=%p\n",
                       cudaGetErrorString(err), static_cast<void *>(rec.a),
                       static_cast<void *>(rec.b));
        }
        cudaEventDestroy(rec.a);
        cudaEventDestroy(rec.b);
      }
      op->spans.clear();
      std::fprintf(stderr, "[create-profile] %-13s calls=%" PRId64 " fallback=%" PRId64
                           " host=%.1fms gpu=%.1fms bytes=%.2fGB memcpy=%" PRId64
                           " kernel=%" PRId64 " cpu=%" PRId64 "\n",
                   name(op), op->calls, op->fallbacks, op->host_ms, gpu,
                   static_cast<double>(op->bytes) / 1e9, op->memcpy_ops, op->kernel_ops,
                   op->cpu_ops);
    }
    for (size_t i = 0; i < shape_names.size(); i++) {
      const ShapeAgg &agg = shape_aggs[i];
      std::fprintf(stderr, "[create-profile] cat shape %-46s count=%" PRId64
                           " gpu=%.1fms bytes=%.2fGB\n",
                   shape_names[i].c_str(), agg.count, agg.gpu_ms,
                   static_cast<double>(agg.bytes) / 1e9);
    }
  }

  ~CreateProfile() { dump(); }
};

CreateProfile &profile() {
  static CreateProfile p;
  static const bool wanted = std::getenv("DRAW_PROFILE") != nullptr;
  p.on = wanted;
  return p;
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
  // draw::IntArrayRef takes the plain span; .vec() keeps the old call shape.
  return mf == at::MemoryFormat::ChannelsLast
             ? draw::channels_last_strides(draw::IntArrayRef(sizes.data(), sizes.size()))
             : draw::contiguous_strides(draw::IntArrayRef(sizes.data(), sizes.size()));
}

/** The copy engine: one strided view into another of identical logical shape.
 *  Dense pairs ride memcpy (the byte result of ATen's contiguous cat arms);
 *  everything else rides draw_create_copy_nd (the byte result of the
 *  narrow+copy_ fallback arm). dst_base locates the destination region in the
 *  output storage; dst strides come from the destination's own layout. `prof`
 *  attributes the dispatch and byte counts to the owning op's profile row. */
void copy_block(const at::Tensor &src, char *dst_base, at::IntArrayRef dst_strides,
                int64_t elem, cudaStream_t stream, CreateProfile::Op *prof = nullptr) {
  const int ndim = static_cast<int>(src.dim());
  if (src.numel() == 0) return;
  const at::IntArrayRef sizes = src.sizes();
  const int64_t bytes = src.numel() * elem;
  if (prof != nullptr) prof->bytes += bytes;
  if (src.is_contiguous() && contig_like(sizes, dst_strides)) {
    if (prof != nullptr) {
      if (src.is_cuda()) prof->memcpy_ops++; else prof->cpu_ops++;
    }
    if (src.is_cuda()) {
      C10_CUDA_CHECK(cudaMemcpyAsync(dst_base, src.const_data_ptr(), bytes,
                                     cudaMemcpyDeviceToDevice, stream));
    } else {
      std::memcpy(dst_base, src.const_data_ptr(), bytes);
    }
    return;
  }
  if (prof != nullptr) {
    if (src.is_cuda()) prof->kernel_ops++; else prof->cpu_ops++;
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
    case at::kLong: {
      const int64_t v = value.to<int64_t>();
      std::memcpy(&pattern, &v, 8);
      break;
    }
    case at::kDouble: {
      const double v = value.to<double>();
      std::memcpy(&pattern, &v, 8);
      break;
    }
    case at::kChar: {
      const int8_t v = value.to<int8_t>();
      std::memcpy(&pattern, &v, 1);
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
      profile().cat.fallbacks++;
      return at::cat(tensors, dim);
    }
    stats().cat++;
    profile().cat.calls++;
    const std::vector<int64_t> strides = out_strides_for(out_sizes, mf);
    int64_t numel = 1;
    for (int64_t s : out_sizes) numel *= s;
    const Storage storage = alloc_storage(numel * elem_bytes(dtype), static_cast<int>(dev));
    const at::Tensor out = compat::to_aten(storage, out_sizes, strides, dtype);
    char *out_base = static_cast<char *>(storage->data);
    cudaStream_t stream =
        dev >= 0 ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream() : static_cast<cudaStream_t>(nullptr);
    // Profile shape key: out sizes, wrapped dim, input count and per-input
    // contiguity - contiguity decides the memcpy-vs-kernel arm, so the key is
    // what makes the hot shapes' route visible next to their cost.
    int shape_id = -1;
    if (profile().on) {
      std::string key;
      for (int64_t s : out_sizes) key += std::to_string(s) + "x";
      key += " d" + std::to_string(wrapped) + " n" + std::to_string(tensors.size()) + " [";
      for (const at::Tensor &t : tensors) {
        key += cat_should_skip(t) ? "s" : t.is_contiguous() ? "c" : "n";
      }
      key += ']';
      shape_id = profile().shape_id(key);
      CreateProfile::ShapeAgg &agg = profile().shape_aggs[static_cast<size_t>(shape_id)];
      agg.count++;
      for (const at::Tensor &t : tensors) {
        if (!cat_should_skip(t)) agg.bytes += t.numel() * elem_bytes(dtype);
      }
    }
    const auto host0 = std::chrono::steady_clock::now();
    profile().begin(profile().cat, dev >= 0, stream, shape_id);
    int64_t offset = 0;
    for (const at::Tensor &t : tensors) {
      if (cat_should_skip(t)) continue;
      const int64_t base_elems = offset * strides[wrapped];
      copy_block(t, out_base + base_elems * elem_bytes(dtype), strides, elem_bytes(dtype),
                 stream, profile().on ? &profile().cat : nullptr);
      offset += t.size(wrapped);
    }
    profile().end(profile().cat);
    if (profile().on) {
      profile().cat.host_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host0)
              .count();
    }
    return out;
  }
  stats().fallback++;
  profile().cat.fallbacks++;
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
      CreateProfile &prof = profile();
      prof.stack.calls++;
      const auto host0 = prof.on ? std::chrono::steady_clock::now()
                                 : std::chrono::steady_clock::time_point{};
      if (wrapped.value() < tensors[0].dim()) {
        // TensorShape.cpp stack(): cat the raw tensors along wrapped_dim and
        // view to the stacked shape - one can always split a dimension.
        at::Tensor out = create_cat(tensors, wrapped.value());
        std::vector<int64_t> result_sizes(tensors[0].sizes().begin(),
                                          tensors[0].sizes().end());
        result_sizes.insert(result_sizes.begin() + wrapped.value(),
                            static_cast<int64_t>(tensors.size()));
        at::Tensor viewed = out.view(result_sizes);
        if (prof.on) {
          prof.stack.host_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - host0)
                                    .count();
        }
        return viewed;
      }
      // dim == tensors[0].dim(): view cannot express it - unsqueeze then cat
      // (get_stack_inputs unsqueezes at the RAW dim, cat wraps internally).
      std::vector<at::Tensor> unsqueezed;
      unsqueezed.reserve(tensors.size());
      for (const at::Tensor &t : tensors) unsqueezed.push_back(t.unsqueeze(dim));
      at::Tensor out = create_cat(unsqueezed, dim);
      if (prof.on) {
        prof.stack.host_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host0)
                .count();
      }
      return out;
    }
  }
  stats().fallback++;
  profile().stack.fallbacks++;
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
    CreateProfile &prof = profile();
    prof.arange.calls++;
    const at::Tensor out =
        compat::to_aten(storage, {n}, {1}, is_long ? at::kLong : at::kFloat);
    if (n == 0) return out;
    const cudaStream_t stream =
        cuda ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_index)).stream()
             : static_cast<cudaStream_t>(nullptr);
    prof.begin(prof.arange, cuda, stream);
    if (is_long) {
      const int64_t xstart = start.to<int64_t>(), xstep = step.to<int64_t>();
      if (cuda) {
        draw_create_arange_i64(storage->data, xstart, xstep, n, stream);
      } else {
        prof.arange.cpu_ops++;
        int64_t *p = static_cast<int64_t *>(storage->data);
        for (int64_t i = 0; i < n; i++) p[i] = xstart + xstep * i;
      }
      prof.end(prof.arange);
      return out;
    }
    if (cuda) {
      draw_create_arange_f32(storage->data, start.to<float>(), step.to<float>(), n, stream);
      prof.end(prof.arange);
      return out;
    }
    prof.arange.cpu_ops++;
    const double xstart = start.to<double>(), xstep = step.to<double>();
    float *p = static_cast<float *>(storage->data);
    for (int64_t i = 0; i < n; i++) {
      p[i] = static_cast<float>(xstart + xstep * static_cast<double>(i));
    }
    prof.end(prof.arange);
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
  CreateProfile &prof = profile();
  prof.linspace.calls++;
  const bool cuda = device.type() == at::kCUDA;
  const int dev_index = cuda ? static_cast<int>(device.index()) : -1;
  const Storage storage = alloc_storage(steps * 4, dev_index);
  const at::Tensor out = compat::to_aten(storage, {steps}, {1}, at::kFloat);
  if (steps == 0) return out;
  const float fstart = start.to<float>(), fend = end.to<float>();
  if (steps == 1) {
    // ATen's fill_(start) arm: one element = start.to<scalar_t>().
    static_cast<float *>(storage->data)[0] = fstart;
    return out;
  }
  const cudaStream_t stream =
      cuda ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev_index)).stream()
           : static_cast<cudaStream_t>(nullptr);
  prof.begin(prof.linspace, cuda, stream);
  if (cuda) {
    draw_create_linspace_f32(storage->data, fstart, fend, steps, stream);
  } else {
    prof.linspace.cpu_ops++;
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
  prof.end(prof.linspace);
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
      profile().pad.fallbacks++;
      return at::constant_pad_nd(self, pad, value);
    }
    stats().pad++;
    CreateProfile &prof = profile();
    prof.pad.calls++;
    const auto host0 = prof.on ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    const at::ScalarType dtype = self.scalar_type();
    const int dev = self.is_cuda() ? static_cast<int>(self.get_device()) : -1;
    const std::vector<int64_t> strides = out_strides_for(new_shape, mf);
    const int64_t fill_numel = std::accumulate(new_shape.begin(), new_shape.end(),
                                               int64_t{1}, std::multiplies<>());
    const Storage storage = alloc_storage(fill_numel * elem_bytes(dtype), dev);
    const at::Tensor output = compat::to_aten(storage, new_shape, strides, dtype);
    cudaStream_t stream = self.is_cuda()
                              ? at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream()
                              : static_cast<cudaStream_t>(nullptr);
    prof.begin(prof.pad, self.is_cuda(), stream);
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
               elem_bytes(dtype), stream, prof.on ? &prof.pad : nullptr);
    prof.end(prof.pad);
    if (prof.on) {
      prof.pad.host_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host0)
              .count();
    }
    return output;
  }
  stats().fallback++;
  profile().pad.fallbacks++;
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
      CreateProfile &prof = profile();
      prof.index_select.calls++;
      const int64_t slice_elems =
          out_total == 0 ? 0 : self.numel() / self.size(wrapped.value());
      const Storage storage = alloc_storage(out_total * elem_bytes(self.scalar_type()),
                                            static_cast<int>(self.get_device()));
      const at::Tensor out =
          compat::to_aten(storage, sizes, draw::contiguous_strides(
              draw::IntArrayRef(sizes.data(), sizes.size())), self.scalar_type());
      if (out_total > 0) {
        const cudaStream_t stream =
            at::cuda::getCurrentCUDAStream(self.get_device()).stream();
        prof.begin(prof.index_select, true, stream);
        draw_create_index_select(storage->data, self.const_data_ptr(),
                                 index.const_data_ptr(), num_indices, slice_elems,
                                 static_cast<int>(elem_bytes(self.scalar_type())), stream);
        prof.end(prof.index_select);
        if (prof.on) {
          prof.index_select.bytes += out_total * elem_bytes(self.scalar_type());
        }
      }
      return out;
    }
  }
  stats().fallback++;
  profile().index_select.fallbacks++;
  return at::index_select(self, dim, index);
}

// ---------------------------------------------------------------------------
// The creation base plane (round 11). The empty walk resolves options exactly
// like ATen's TensorOptions merge: unset dtype = float (the process default is
// never changed anywhere), unset device = CPU; anything outside the claim
// routes to ATen so its errors surface.

namespace {
bool alloc_dtype_ok(at::ScalarType t) { return claim_dtype(t) || t == at::kChar; }

at::Device options_device(const at::TensorOptions &options) {
  return options.has_device() ? options.device() : at::Device(at::kCPU);
}

std::optional<std::vector<int64_t>> mf_strides(at::IntArrayRef sizes,
                                               std::optional<at::MemoryFormat> mf) {
  if (!mf.has_value() || mf.value() == at::MemoryFormat::Contiguous) {
    return draw::contiguous_strides(draw::IntArrayRef(sizes.data(), sizes.size()));
  }
  if (mf.value() == at::MemoryFormat::ChannelsLast && sizes.size() == 4) {
    return draw::channels_last_strides(draw::IntArrayRef(sizes.data(), sizes.size()));
  }
  return std::nullopt;
}

/** Shared allocation arm: throws nothing, returns nullopt outside the claim. */
std::optional<at::Tensor> empty_walk(at::IntArrayRef sizes, at::IntArrayRef strides,
                                     const at::TensorOptions &options) {
  const bool enabled = create_enabled();
  const bool dtype_ok = options.has_dtype() ? alloc_dtype_ok(options.dtype().toScalarType()) : true;
  const at::Device device = options_device(options);
  const bool device_ok = device.type() == at::kCPU ||
                         (device.type() == at::kCUDA && device.index() >= 0);
  if (!enabled || !dtype_ok || !device_ok) return std::nullopt;
  const at::ScalarType dtype = options.has_dtype() ? options.dtype().toScalarType() : at::kFloat;
  int64_t numel = 1;
  for (int64_t s : sizes) numel *= s;
  const int dev = device.type() == at::kCUDA ? static_cast<int>(device.index()) : -1;
  const Storage storage = alloc_storage(numel * elem_bytes(dtype), dev);
  return compat::to_aten(storage, sizes, strides, dtype);
}

at::Tensor empty_or_fallback(at::IntArrayRef sizes,
                             std::optional<at::MemoryFormat> mf,
                             const at::TensorOptions &options) {
  const std::optional<std::vector<int64_t>> strides = mf_strides(sizes, mf);
  if (!strides.has_value()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return mf.has_value() ? at::empty(sizes, options.memory_format(mf))
                          : at::empty(sizes, options);
  }
  std::optional<at::Tensor> out = empty_walk(sizes, strides.value(), options);
  if (!out.has_value()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return mf.has_value() ? at::empty(sizes, options.memory_format(mf))
                          : at::empty(sizes, options);
  }
  stats().empty++;
  profile().empty.calls++;
  return out.value();
}

/** TensorFactories.cpp infer_full_options: the fill value picks the dtype when
 *  options carries none (get_default_dtype() is float in this process). */
at::TensorOptions infer_full_options(const at::Scalar &value,
                                     const at::TensorOptions &options) {
  if (!options.has_dtype()) {
    if (value.isBoolean()) return options.dtype(at::kBool);
    if (value.isIntegral(false)) return options.dtype(at::kLong);
    return options.dtype(at::kFloat);
  }
  return options;
}

/** empty_like's Preserve walk (TensorFactories.cpp empty_like): dense
 *  non-overlapping inputs keep their own strides; the infer_dense_strides arm
 *  and the unsupported-format requests stay on ATen. */
at::Tensor empty_like_or_fallback(const at::Tensor &self,
                                  std::optional<at::MemoryFormat> mf) {
  const bool enabled = create_enabled();
  if (!enabled || !(self.is_cpu() || self.is_cuda()) || self.is_sparse() ||
      self.is_quantized()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return mf.has_value() ? at::empty_like(self, mf.value()) : at::empty_like(self);
  }
  if (mf.has_value()) {
    return empty_or_fallback(self.sizes(), mf, self.options());
  }
  if (!self.is_non_overlapping_and_dense()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return at::empty_like(self);
  }
  std::optional<at::Tensor> out = empty_walk(self.sizes(), self.strides(), self.options());
  if (!out.has_value()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return at::empty_like(self);
  }
  stats().empty++;
  profile().empty.calls++;
  return out.value();
}

/** The fill after any empty walk: one constant bit pattern over the whole
 *  storage (permutation-safe: every slot receives the same value). */
void fill_out(const at::Tensor &out, const at::Scalar &value) {
  const int64_t numel = out.numel();
  if (numel == 0) return;
  const bool cuda = out.is_cuda();
  const cudaStream_t stream =
      cuda ? at::cuda::getCurrentCUDAStream(out.get_device()).stream()
           : static_cast<cudaStream_t>(nullptr);
  profile().begin(profile().fill, cuda, stream);
  fill_dense(static_cast<char *>(out.mutable_data_ptr()),
             fill_pattern(value, out.scalar_type()), numel,
             static_cast<int>(elem_bytes(out.scalar_type())), cuda, stream);
  profile().end(profile().fill);
}
}  // namespace

at::Tensor create_empty(at::IntArrayRef sizes, const at::TensorOptions &options,
                        std::optional<at::MemoryFormat> memory_format) {
  // The format rides the explicit argument or the options themselves (callers
  // write options().memory_format(mf) like they did for at::empty).
  std::optional<at::MemoryFormat> mf = memory_format;
  if (!mf.has_value() && options.has_memory_format()) mf = options.memory_format_opt();
  const bool dtype_ok =
      options.has_dtype() ? alloc_dtype_ok(options.dtype().toScalarType()) : true;
  if (!dtype_ok || !mf_strides(sizes, mf).has_value()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return mf.has_value() ? at::empty(sizes, options.memory_format(mf))
                          : at::empty(sizes, options);
  }
  return empty_or_fallback(sizes, mf, options);
}

at::Tensor create_empty_strided(at::IntArrayRef sizes, at::IntArrayRef strides,
                                const at::TensorOptions &options) {
  std::optional<at::Tensor> out = empty_walk(sizes, strides, options);
  if (!out.has_value()) {
    stats().fallback++;
    profile().empty.fallbacks++;
    return at::empty_strided(sizes, strides, options);
  }
  stats().empty++;
  profile().empty.calls++;
  return out.value();
}

at::Tensor create_empty_like(const at::Tensor &self,
                             std::optional<at::MemoryFormat> memory_format) {
  return empty_like_or_fallback(self, memory_format);
}

at::Tensor create_zeros(at::IntArrayRef sizes, const at::TensorOptions &options) {
  at::Tensor out = create_empty(sizes, options);
  stats().fill++;
  profile().fill.calls++;
  fill_out(out, at::Scalar(0.0));
  return out;
}

at::Tensor create_ones(at::IntArrayRef sizes, const at::TensorOptions &options) {
  // TensorFactories.cpp ones = full(size, 1.): the fill value rides the same
  // dtype inference as full's.
  return create_full(sizes, at::Scalar(1.0), options);
}

at::Tensor create_full(at::IntArrayRef sizes, const at::Scalar &value,
                       const at::TensorOptions &options) {
  const at::TensorOptions resolved = infer_full_options(value, options);
  at::Tensor out = create_empty(sizes, resolved);
  stats().fill++;
  profile().fill.calls++;
  fill_out(out, value);
  return out;
}

at::Tensor create_zeros_like(const at::Tensor &self) {
  at::Tensor out = empty_like_or_fallback(self, std::nullopt);
  stats().fill++;
  profile().fill.calls++;
  fill_out(out, at::Scalar(0.0));
  return out;
}

at::Tensor create_ones_like(const at::Tensor &self) {
  at::Tensor out = empty_like_or_fallback(self, std::nullopt);
  stats().fill++;
  profile().fill.calls++;
  fill_out(out, at::Scalar(1.0));
  return out;
}

at::Tensor create_full_like(const at::Tensor &self, const at::Scalar &value) {
  // full_like infers the dtype from the value only when self.options carries
  // none - it always does, so the value rides self's dtype here.
  at::Tensor out = empty_like_or_fallback(self, std::nullopt);
  stats().fill++;
  profile().fill.calls++;
  fill_out(out, value);
  return out;
}

namespace {
/** tensor_walk resolves the device index itself (ATen resolves an indexless
 *  CUDA device to the current device at execution time), so an indexless
 *  request falls back instead of landing dev -1 in the CUDA allocation path. */
bool tensor_device_ok(const at::TensorOptions &options) {
  const at::Device device = options_device(options);
  return device.type() == at::kCPU ||
         (device.type() == at::kCUDA && device.index() >= 0);
}
/** tensor_cpu (Utils.cpp) + the .to(device) leg of tensor_backend: empty +
 *  std::copy semantics, i.e. one static_cast per element. The CUDA leg copies
 *  the staged CPU bytes H2D on the current stream (ATen's non_blocking=false
 *  sync is a host-timing detail, not a bit-level one). */
template <typename T, typename scalar_t>
at::Tensor tensor_walk(at::ArrayRef<T> values, const at::TensorOptions &options,
                       at::ScalarType dtype) {
  const at::Device device = options_device(options);
  const bool cuda = device.type() == at::kCUDA;
  const int dev = cuda ? static_cast<int>(device.index()) : -1;
  const int64_t n = static_cast<int64_t>(values.size());
  const Storage storage = alloc_storage(n * elem_bytes(dtype), dev);
  const at::Tensor out = compat::to_aten(storage, {n}, {1}, dtype);
  if (n == 0) return out;
  stats().tensor++;
  profile().tensor.calls++;
  CreateProfile &prof = profile();
  if (cuda) {
    const Storage host = alloc_storage(n * elem_bytes(dtype), -1);
    scalar_t *stage = static_cast<scalar_t *>(host->data);
    for (int64_t i = 0; i < n; i++) stage[i] = static_cast<scalar_t>(values[i]);
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev)).stream();
    prof.begin(prof.tensor, true, stream);
    C10_CUDA_CHECK(cudaMemcpyAsync(storage->data, stage, n * elem_bytes(dtype),
                                   cudaMemcpyHostToDevice, stream));
    prof.end(prof.tensor);
  } else {
    scalar_t *dst = static_cast<scalar_t *>(storage->data);
    prof.tensor.cpu_ops++;
    for (int64_t i = 0; i < n; i++) dst[i] = static_cast<scalar_t>(values[i]);
  }
  return out;
}
}  // namespace

at::Tensor create_tensor(at::ArrayRef<int32_t> values, const at::TensorOptions &options) {
  const at::ScalarType dtype = options.has_dtype() ? options.dtype().toScalarType() : at::kInt;
  if (!create_enabled() || (dtype != at::kInt && dtype != at::kLong && dtype != at::kFloat) ||
      !tensor_device_ok(options)) {
    stats().fallback++;
    return at::tensor(values, options);
  }
  if (dtype == at::kLong) return tensor_walk<int32_t, int64_t>(values, options, dtype);
  if (dtype == at::kFloat) return tensor_walk<int32_t, float>(values, options, dtype);
  return tensor_walk<int32_t, int32_t>(values, options, dtype);
}

at::Tensor create_tensor(at::ArrayRef<int64_t> values, const at::TensorOptions &options) {
  const at::ScalarType dtype = options.has_dtype() ? options.dtype().toScalarType() : at::kLong;
  if (!create_enabled() || (dtype != at::kInt && dtype != at::kLong && dtype != at::kFloat) ||
      !tensor_device_ok(options)) {
    stats().fallback++;
    return at::tensor(values, options);
  }
  if (dtype == at::kInt) return tensor_walk<int64_t, int32_t>(values, options, dtype);
  if (dtype == at::kFloat) return tensor_walk<int64_t, float>(values, options, dtype);
  return tensor_walk<int64_t, int64_t>(values, options, dtype);
}

at::Tensor create_tensor(at::ArrayRef<float> values, const at::TensorOptions &options) {
  const at::ScalarType dtype = options.has_dtype() ? options.dtype().toScalarType() : at::kFloat;
  if (!create_enabled() || dtype != at::kFloat || !tensor_device_ok(options)) {
    stats().fallback++;
    return at::tensor(values, options);
  }
  return tensor_walk<float, float>(values, options, dtype);
}

at::Tensor create_tensor(at::ArrayRef<double> values, const at::TensorOptions &options) {
  const at::ScalarType dtype = options.has_dtype() ? options.dtype().toScalarType() : at::kDouble;
  if (!create_enabled() || (dtype != at::kFloat && dtype != at::kDouble) ||
      !tensor_device_ok(options)) {
    stats().fallback++;
    return at::tensor(values, options);
  }
  if (dtype == at::kFloat) return tensor_walk<double, float>(values, options, dtype);
  return tensor_walk<double, double>(values, options, dtype);
}

std::vector<at::Tensor> create_chunk(const at::Tensor &self, int64_t chunks, int64_t dim) {
  if (create_enabled() && !self.is_sparse() && !self.is_quantized() && self.dim() > 0 &&
      chunks > 0) {
    const std::optional<int64_t> wrapped = wrap_dim(dim, self.dim());
    if (wrapped.has_value()) {
      stats().chunk++;
      profile().chunk.calls++;
      const int64_t n = self.size(wrapped.value());
      const int64_t split = (n + chunks - 1) / chunks;
      std::vector<int64_t> sizes;
      if (split == 0 && n == 0) {
        // The all-zero walk keeps an explicit chunk count (TensorShape.cpp
        // chunk's split_with_sizes branch).
        sizes.assign(static_cast<size_t>(chunks), 0);
      } else {
        const int64_t num = (n + split - 1) / split;
        const int64_t last = split - (split * num - n);
        sizes.assign(static_cast<size_t>(num - 1), split);
        sizes.push_back(last);
      }
      std::vector<at::Tensor> out;
      out.reserve(sizes.size());
      int64_t start = 0;
      for (int64_t len : sizes) {
        out.push_back(self.narrow(wrapped.value(), start, len));
        start += len;
      }
      return out;
    }
  }
  stats().fallback++;
  profile().chunk.fallbacks++;
  return at::chunk(self, chunks, dim);
}

at::Tensor create_embedding(const at::Tensor &weight, const at::Tensor &indices) {
  // Embedding.cpp embedding_symint: 1-D indices ride index_select(0, indices);
  // n-D indices reshape(-1) first, then view back.
  if (create_enabled() && weight.dim() == 2 && indices.dim() >= 1 &&
      indices.scalar_type() == at::kLong) {
    stats().embedding++;
    profile().embedding.calls++;
    at::Tensor flat =
        indices.dim() == 1 ? indices : indices.reshape(-1);
    at::Tensor out = create_index_select(weight, 0, flat);
    if (indices.dim() == 1) return out;
    std::vector<int64_t> size(indices.sizes().begin(), indices.sizes().end());
    for (int64_t d = 1; d < weight.dim(); d++) size.push_back(weight.size(d));
    return out.view(size);
  }
  stats().fallback++;
  profile().embedding.fallbacks++;
  return at::embedding(weight, indices);
}

namespace {
at::Tensor tril_triu_walk(const at::Tensor &self, int64_t k, bool upper) {
  const bool claimable = create_enabled() && self.dim() >= 2 && self.is_contiguous() &&
                         (self.is_cuda() || self.is_cpu()) &&
                         (claim_dtype(self.scalar_type()) || self.scalar_type() == at::kChar);
  if (!claimable) {
    stats().fallback++;
    profile().tril.fallbacks++;
    return upper ? at::triu(self, k) : at::tril(self, k);
  }
  const at::ScalarType dtype = self.scalar_type();
  const int64_t total = self.numel();
  std::optional<at::Tensor> out =
      empty_walk(self.sizes(), draw::contiguous_strides(draw::IntArrayRef(self.sizes().data(), self.sizes().size())), self.options());
  if (!out.has_value()) {
    stats().fallback++;
    profile().tril.fallbacks++;
    return upper ? at::triu(self, k) : at::tril(self, k);
  }
  stats().tril++;
  profile().tril.calls++;
  if (total == 0) return out.value();
  const bool cuda = self.is_cuda();
  const int64_t w = self.size(-1);
  const int64_t h = self.size(-2);
  if (cuda) {
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(self.get_device()).stream();
    profile().begin(profile().tril, true, stream);
    draw_create_tril_triu(out.value().mutable_data_ptr(), self.const_data_ptr(), total, h, w, k,
                          upper ? 1 : 0, static_cast<int>(elem_bytes(dtype)), stream);
    profile().end(profile().tril);
  } else {
    profile().tril.cpu_ops++;
    const char *in = static_cast<const char *>(self.const_data_ptr());
    char *dst = static_cast<char *>(out.value().mutable_data_ptr());
    const int elem = static_cast<int>(elem_bytes(dtype));
    for (int64_t i = 0; i < total; i++) {
      const int64_t col = i % w;
      const int64_t row = (i / w) % h;
      const bool mask = upper ? (col - row >= k) : (col - row <= k);
      if (mask) {
        std::memcpy(dst + i * elem, in + i * elem, static_cast<size_t>(elem));
      } else {
        std::memset(dst + i * elem, 0, static_cast<size_t>(elem));
      }
    }
  }
  return out.value();
}
}  // namespace

at::Tensor create_tril(const at::Tensor &self, int64_t diagonal) {
  return tril_triu_walk(self, diagonal, /*upper=*/false);
}

at::Tensor create_triu(const at::Tensor &self, int64_t diagonal) {
  return tril_triu_walk(self, diagonal, /*upper=*/true);
}

const CreateRouteStats &create_route_stats() { return stats(); }

void create_profile_dump() {
  CreateProfile &p = profile();
  if (!p.on) return;
  p.dump();
}
}  // namespace draw
