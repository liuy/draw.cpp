// Host side of the creation/layout C family: guards, routing counters, the
// layout walk, and the claim gates. The walk mirrors the ATen v2.14.0 sources
// listed in create.h line for line - the output layout
// (cat_compute_output_memory_format), the legacy skip/wrap rules, the arange/
// linspace generation formulas, the PadNd empty+fill+narrow-copy composite and
// the index_select row gather - because every kernel arm on the ATen side is a
// deterministic byte move, so layout + gather order carry all the bits. The
// closing round removed the ATen fallback arms: each gate throws with the
// shape detail instead, and the two production-reachable ATen arms (pad's
// all-non-positive clone walk, empty_like's contiguous fallback for a
// non-dense input) are implemented in place over the own copy family.
#include "create.h"

#include <cuda_runtime_api.h>

#include <c10/cuda/CUDAStream.h>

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
#include <stdexcept>
#include <string>
#include <vector>

#include "copy.h"
#include "kernels.h"
#include "tensor.h"

namespace draw {
namespace {

// The shim's stream layer (c10 headers, shim symbols): allocation and kernel
// launches share one current-stream source of truth with the vendored pool.
cudaStream_t cur_stream(int dev) {
  return c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(dev));
}

#define DRAW_CUDA_CHECK(expr)                                                    \
  do {                                                                           \
    const cudaError_t draw_err_ = (expr);                                        \
    if (draw_err_ != cudaSuccess) {                                              \
      throw std::runtime_error(std::string("CUDA error: ") +                     \
                               cudaGetErrorString(draw_err_));                   \
    }                                                                            \
  } while (0)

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
    int64_t calls = 0;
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
      std::fprintf(stderr, "[create-profile] %-13s calls=%" PRId64
                           " host=%.1fms gpu=%.1fms bytes=%.2fGB memcpy=%" PRId64
                           " kernel=%" PRId64 " cpu=%" PRId64 "\n",
                   name(op), op->calls, op->host_ms, gpu,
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

[[noreturn]] void claim_fail(const std::string &op, const std::string &why) {
  throw std::runtime_error("create::" + op + ": unsupported form - " + why);
}

bool claim_dtype(DType t) {
  // Double rides the creation family: the fp64 rope tables (rope_pos's
  // linspace/pow/omega chain) cat/stack/pad through the same byte-move walks.
  return t == DType::BFloat16 || t == DType::Half || t == DType::Float ||
         t == DType::Double || t == DType::Int || t == DType::Long ||
         t == DType::Bool || t == DType::Byte || t == DType::Char;
}

int64_t elem_bytes(DType t) {
  switch (t) {
    case DType::Long:
    case DType::Double:
      return 8;
    case DType::Float:
    case DType::Int:
      return 4;
    case DType::BFloat16:
    case DType::Half:
      return 2;
    default:
      return 1;
  }
}

/** c10 TensorImpl::compute_contiguous on (sizes, strides) - the dense test the
 *  memcpy fast path needs. */
bool contig_like(const IntArrayRef &sizes, const IntArrayRef &strides) {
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

/** c10 maybe_wrap_dim; throws where ATen would raise. */
int64_t wrap_dim(int64_t dim, int64_t dim_post_expr) {
  if (dim_post_expr <= 0) {
    claim_fail("dim", "expected a tensor with 1 or more dimensions");
  }
  if (dim >= 0 && dim < dim_post_expr) return dim;
  if (dim < 0 && dim >= -dim_post_expr) return dim + dim_post_expr;
  claim_fail("dim", "dimension out of range (expected " + std::to_string(dim) +
                        " in [-" + std::to_string(dim_post_expr) + ", " +
                        std::to_string(dim_post_expr) + "))");
}

/** legacy_cat_wrap_dim (WrapDimUtils.h): 1-D empty tensors do not anchor the
 *  wrap. */
int64_t legacy_cat_wrap_dim(int64_t dim, const std::vector<Tensor> &tensors) {
  for (const Tensor &t : tensors) {
    if (t.dim() == 1 && t.size(0) == 0) continue;
    return wrap_dim(dim, t.dim());
  }
  return dim;
}

/** cat_compute_output_memory_format (TensorShape.cpp): Contiguous wins on the
 *  first contiguous suggest or on diverging suggestions. */
MemoryFormat cat_out_mf(const std::vector<Tensor> &tensors) {
  std::optional<MemoryFormat> format;
  for (const Tensor &t : tensors) {
    const MemoryFormat f = t.suggest_memory_format();
    if (f == MemoryFormat::Contiguous) return f;
    if (format.has_value() && format.value() != f) return MemoryFormat::Contiguous;
    format = f;
  }
  return format.value_or(MemoryFormat::Contiguous);
}

bool cat_should_skip(const Tensor &t) { return t.numel() == 0 && t.dim() == 1; }

std::vector<int64_t> out_strides_for(const IntArrayRef &sizes, MemoryFormat mf) {
  return mf == MemoryFormat::ChannelsLast ? channels_last_strides(sizes)
                                          : contiguous_strides(sizes);
}

/** The copy engine: one strided view into another of identical logical shape.
 *  Dense pairs ride memcpy (the byte result of ATen's contiguous cat arms);
 *  everything else rides draw_create_copy_nd (the byte result of the
 *  narrow+copy_ fallback arm). dst_base locates the destination region in the
 *  output storage; dst strides come from the destination's own layout. `prof`
 *  attributes the dispatch and byte counts to the owning op's profile row. */
void copy_block(const Tensor &src, char *dst_base, const IntArrayRef &dst_strides,
                int64_t elem, cudaStream_t stream, CreateProfile::Op *prof = nullptr) {
  const int ndim = static_cast<int>(src.dim());
  if (src.numel() == 0) return;
  const IntArrayRef sizes = src.sizes();
  const int64_t bytes = src.numel() * elem;
  if (prof != nullptr) prof->bytes += bytes;
  if (src.is_contiguous() && contig_like(sizes, dst_strides)) {
    if (prof != nullptr) {
      if (src.is_cuda()) prof->memcpy_ops++; else prof->cpu_ops++;
    }
    if (src.is_cuda()) {
      DRAW_CUDA_CHECK(cudaMemcpyAsync(dst_base, src.const_data_ptr(), bytes,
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
  const IntArrayRef src_strides = src.strides();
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
      DRAW_CUDA_CHECK(cudaMemsetAsync(base, 0, total * elem, stream));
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

Tensor make_out(Storage storage, const IntArrayRef &sizes, const IntArrayRef &strides,
                DType dtype) {
  return Tensor::make(std::move(storage), sizes.vec(), strides.vec(), dtype);
}

int dev_index_of(const Tensor &t) {
  return t.is_cuda() ? (t.device().index >= 0 ? t.device().index : 0) : -1;
}

// alloc_storage maps -1 to CPU; a CUDA Device's -1 is ATen's unresolved
// current device, so the family alloc sites resolve it to the caller's
// current device first.
int alloc_dev_index(const Device &device) {
  if (!device.is_cuda()) return -1;
  if (device.index >= 0) return device.index;
  int cur = 0;
  cudaGetDevice(&cur);
  return cur;
}

}  // namespace

Tensor create_cat(const std::vector<Tensor> &tensors, int64_t dim) {
  if (!tensors.empty()) {
    bool claim = true;
    const DType dtype = tensors[0].scalar_type();
    for (const Tensor &t : tensors) {
      // Char rides the cat: the int8 convrot pack_qkv concatenation is a pure
      // byte move (the copy kernel is dtype-agnostic).
      if (t.dim() == 0 ||
          !(claim_dtype(t.scalar_type()) || t.scalar_type() == DType::Char) ||
          t.scalar_type() != dtype || t.dim() > 8) {
        claim = false;
        break;
      }
    }
    int64_t wrapped = 0, valid = -1;
    MemoryFormat mf = MemoryFormat::Contiguous;
    std::vector<int64_t> out_sizes;
    if (claim) {
      wrapped = legacy_cat_wrap_dim(dim, tensors);
      for (int64_t i = 0; i < std::ssize(tensors); i++) {
        if (!cat_should_skip(tensors[static_cast<size_t>(i)])) {
          valid = i;
          break;
        }
      }
      if (valid < 0) {
        // Legacy all-skipped case: a {0}-sized 1-D output in tensor 0's
        // options (meta::cat's DimVector sizes{0} fallback).
        out_sizes = {0};
      } else if (wrapped >= tensors[static_cast<size_t>(valid)].dim()) {
        claim = false;
      }
    }
    if (claim && valid >= 0) {
      mf = cat_out_mf(tensors);
      if (mf != MemoryFormat::Contiguous &&
          (mf != MemoryFormat::ChannelsLast || tensors[static_cast<size_t>(valid)].dim() != 4)) {
        claim = false;
      }
      const IntArrayRef base_sizes = tensors[static_cast<size_t>(valid)].sizes();
      out_sizes.assign(base_sizes.begin(), base_sizes.end());
      int64_t size_at_dim = 0;
      for (const Tensor &t : tensors) {
        if (cat_should_skip(t)) continue;
        if (t.dim() != static_cast<int64_t>(base_sizes.size())) {
          claim = false;
          break;
        }
        for (int64_t d = 0; d < std::ssize(base_sizes) && claim; d++) {
          if (d != wrapped && t.size(d) != base_sizes[d]) claim = false;
        }
        if (!claim) break;
        size_at_dim += t.size(wrapped);
      }
      if (claim) out_sizes[static_cast<size_t>(wrapped)] = size_at_dim;
    }
    int dev = 0;
    if (claim) {
      // get_device() is a signed 8-bit DeviceIndex; -1 (CPU) must stay -1, so the
      // widening is sign-guarded.
      const Tensor &anchor = tensors[static_cast<size_t>(valid < 0 ? 0 : valid)];
      dev = dev_index_of(anchor);
      for (const Tensor &t : tensors) {
        if (dev_index_of(t) != dev) {
          claim = false;
          break;
        }
      }
    }
    if (!claim) {
      std::string why = "dtype/dim/layout/device claim failed; inputs";
      for (const Tensor &t : tensors) {
        why += " [";
        for (int64_t s : t.sizes()) why += std::to_string(s) + ",";
        why += "]" + std::to_string(static_cast<int>(t.scalar_type())) + "/dev" +
               std::to_string(dev_index_of(t)) + (t.is_contiguous() ? "/cont" : "/strided");
      }
      claim_fail("cat", why);
    }
    stats().cat++;
    profile().cat.calls++;
    const std::vector<int64_t> strides = out_strides_for(out_sizes, mf);
    int64_t numel = 1;
    for (int64_t s : out_sizes) numel *= s;
    const Storage storage = alloc_storage(numel * elem_bytes(dtype), dev);
    Tensor out = make_out(storage, out_sizes, strides, dtype);
    char *out_base = static_cast<char *>(storage->data);
    cudaStream_t stream = dev >= 0 ? cur_stream(dev) : static_cast<cudaStream_t>(nullptr);
    // Profile shape key: out sizes, wrapped dim, input count and per-input
    // contiguity - contiguity decides the memcpy-vs-kernel arm, so the key is
    // what makes the hot shapes' route visible next to their cost.
    int shape_id = -1;
    if (profile().on) {
      std::string key;
      for (int64_t s : out_sizes) key += std::to_string(s) + "x";
      key += " d" + std::to_string(wrapped) + " n" + std::to_string(tensors.size()) + " [";
      for (const Tensor &t : tensors) {
        key += cat_should_skip(t) ? "s" : t.is_contiguous() ? "c" : "n";
      }
      key += ']';
      shape_id = profile().shape_id(key);
      CreateProfile::ShapeAgg &agg = profile().shape_aggs[static_cast<size_t>(shape_id)];
      agg.count++;
      for (const Tensor &t : tensors) {
        if (!cat_should_skip(t)) agg.bytes += t.numel() * elem_bytes(dtype);
      }
    }
    const auto host0 = std::chrono::steady_clock::now();
    profile().begin(profile().cat, dev >= 0, stream, shape_id);
    int64_t offset = 0;
    for (const Tensor &t : tensors) {
      if (cat_should_skip(t)) continue;
      const int64_t base_elems = offset * strides[static_cast<size_t>(wrapped)];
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
  claim_fail("cat", "expected a non-empty list of Tensors");
}

Tensor create_stack(const std::vector<Tensor> &tensors, int64_t dim) {
  if (!tensors.empty()) {
    const int64_t wrapped = wrap_dim(dim, tensors[0].dim() + 1);
    bool equal = true;
    {
      const IntArrayRef entry = tensors[0].sizes();
      for (const Tensor &t : tensors) {
        if (t.sizes() != entry || t.dim() > 8 ||
            !claim_dtype(t.scalar_type()) || t.scalar_type() != tensors[0].scalar_type() ||
            dev_index_of(t) != dev_index_of(tensors[0])) {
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
      if (wrapped < tensors[0].dim()) {
        // TensorShape.cpp stack(): cat the raw tensors along wrapped_dim and
        // view to the stacked shape - one can always split a dimension.
        Tensor out = create_cat(tensors, wrapped);
        std::vector<int64_t> result_sizes(tensors[0].sizes().begin(),
                                          tensors[0].sizes().end());
        result_sizes.insert(result_sizes.begin() + static_cast<int64_t>(wrapped),
                            static_cast<int64_t>(tensors.size()));
        Tensor viewed = out.view(result_sizes);
        if (prof.on) {
          prof.stack.host_ms += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - host0)
                                    .count();
        }
        return viewed;
      }
      // dim == tensors[0].dim(): view cannot express it - unsqueeze then cat
      // (get_stack_inputs unsqueezes at the RAW dim, cat wraps internally).
      std::vector<Tensor> unsqueezed;
      unsqueezed.reserve(tensors.size());
      for (const Tensor &t : tensors) unsqueezed.push_back(t.unsqueeze(dim));
      Tensor out = create_cat(unsqueezed, dim);
      if (prof.on) {
        prof.stack.host_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - host0)
                .count();
      }
      return out;
    }
  }
  std::string why = "size/layout claim failed on the input list;";
  for (const Tensor &t : tensors) {
    why += " [";
    for (int64_t s : t.sizes()) why += std::to_string(s) + ",";
    why += "]" + std::to_string(static_cast<int>(t.scalar_type())) + "/dev" +
           std::to_string(dev_index_of(t));
  }
  claim_fail("stack", why);
}

namespace {
/** compute_arange_size (RangeUtils.h) - double-precision ceil on the float
 *  branches; the int64 all-integral fast path mirrors the source branch. */
int64_t arange_size(const CScalar &start, const CScalar &end,
                    const CScalar &step, bool is_long) {
  if (is_long && start.integral && end.integral && step.integral) {
    const int64_t xstart = static_cast<int64_t>(start.v),
                   xend = static_cast<int64_t>(end.v),
                   xstep = static_cast<int64_t>(step.v);
    const int64_t sgn = (xstep > 0) - (xstep < 0);
    // The source's int64 scalars make (xend - xstart + xstep - sgn) / xstep a
    // truncating integer division BEFORE the ceil (acc_type<int64_t> = int64_t)
    // - a double division rounds 129/2 up to 65 where ATen says 64.
    const int64_t size = (xend - xstart + xstep - sgn) / xstep;
    return size;
  }
  return static_cast<int64_t>(
      std::ceil((end.v - start.v) / step.v));
}

/** arange_check_bounds (RangeUtils.h); throws where ATen would raise. */
void arange_check_bounds(const CScalar &start, const CScalar &end,
                         const CScalar &step) {
  const double dstart = start.v, dend = end.v, dstep = step.v;
  if (!(dstep > 0) && !(dstep < 0)) {
    claim_fail("arange", "step must be nonzero");
  }
  if (!std::isfinite(dstart) || !std::isfinite(dend)) {
    claim_fail("arange", "unsupported range: start/end must be finite");
  }
  if (!((dstep > 0 && dend >= dstart) || (dstep < 0 && dend <= dstart))) {
    claim_fail("arange", "upper bound and lower bound inconsistent with step sign: " +
                             std::to_string(dstart) + " " + std::to_string(dend) + " " +
                             std::to_string(dstep));
  }
}

Tensor arange_out(const CScalar &start, const CScalar &end,
                  const CScalar &step, DType dtype, Device device) {
  const bool dtype_ok = dtype == DType::Float || dtype == DType::Long;
  // A CUDA index of -1 is ATen's unresolved current device (the kCUDA
  // constant) - dev_index_of resolves it at allocation, so it claims.
  const bool device_ok = device.is_cpu() || device.is_cuda();
  arange_check_bounds(start, end, step);
  if (!dtype_ok || !device_ok) {
    claim_fail("arange", "dtype must be float32/long and device CPU/CUDA, got dtype " +
                             std::to_string(static_cast<int>(dtype)));
  }
  const bool is_long = dtype == DType::Long;
  const bool cuda = device.is_cuda();
  const int dev_index = alloc_dev_index(device);
  // fp32 CPU claims only integral start/step (the ATen CPU kernel mixes a
  // vectorized fill whose lanes re-round (float(start+step*idx) + k*step),
  // bit-equal to the double walkway only for exact values).
  if (is_long || cuda || (start.integral && step.integral)) {
    const int64_t n = arange_size(start, end, step, is_long);
    const Storage storage = alloc_storage(n * (is_long ? 8 : 4), dev_index);
    stats().arange++;
    CreateProfile &prof = profile();
    prof.arange.calls++;
    Tensor out = make_out(storage, {n}, {1}, dtype);
    if (n == 0) return out;
    const cudaStream_t stream = cuda ? cur_stream(dev_index)
                                     : static_cast<cudaStream_t>(nullptr);
    prof.begin(prof.arange, cuda, stream);
    if (is_long) {
      const int64_t xstart = static_cast<int64_t>(start.v),
                     xstep = static_cast<int64_t>(step.v);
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
      draw_create_arange_f32(storage->data, static_cast<float>(start.v),
                             static_cast<float>(step.v), n, stream);
      prof.end(prof.arange);
      return out;
    }
    prof.arange.cpu_ops++;
    const double xstart = start.v, xstep = step.v;
    float *p = static_cast<float *>(storage->data);
    for (int64_t i = 0; i < n; i++) {
      p[i] = static_cast<float>(xstart + xstep * static_cast<double>(i));
    }
    prof.end(prof.arange);
    return out;
  }
  claim_fail("arange", "fp32 CPU arange is claimed only for integral start/step");
}
}  // namespace

Tensor create_arange(CScalar end, DType dtype, Device device) {
  return arange_out(CScalar(static_cast<int64_t>(0)), end, CScalar(static_cast<int64_t>(1)),
                    dtype, device);
}

Tensor create_arange(CScalar start, CScalar end, DType dtype, Device device) {
  return arange_out(start, end, CScalar(static_cast<int64_t>(1)), dtype, device);
}

Tensor create_arange(CScalar start, CScalar end, CScalar step, DType dtype,
                     Device device) {
  return arange_out(start, end, step, dtype, device);
}

Tensor create_linspace(const Tensor &start, const Tensor &end, int64_t steps,
                       DType dtype, Device device) {
  // RangeFactories.cpp: the tensor overload checks 0-dim and delegates via
  // .item() to the scalar overload.
  if (start.dim() != 0 || end.dim() != 0) {
    claim_fail("linspace", "only supports 0-dimensional start and end tensors");
  }
  return create_linspace(start.item<double>(), end.item<double>(), steps, dtype, device);
}

Tensor create_linspace(CScalar start, CScalar end, int64_t steps, DType dtype,
                       Device device) {
  // fp32 everywhere, plus the fp64 form (rope_pos's interpolation table walks
  // in double on the ids' device - ATen's linspace double is start + step*i in
  // double, exactly what the host loop below computes; the CUDA result rides a
  // same-stream H2D copy).
  const bool dtype_ok = dtype == DType::Float || dtype == DType::Double;
  // -1 = ATen's unresolved current device, resolved at allocation.
  const bool device_ok = device.is_cpu() || device.is_cuda();
  if (steps < 0 || !dtype_ok || !device_ok) {
    claim_fail("linspace", "dtype must be float32 (device CPU/CUDA), got dtype " +
                               std::to_string(static_cast<int>(dtype)) + " steps " +
                               std::to_string(steps));
  }
  stats().linspace++;
  CreateProfile &prof = profile();
  prof.linspace.calls++;
  const bool cuda = device.is_cuda();
  const int dev_index = alloc_dev_index(device);
  if (dtype == DType::Double) {
    // The fp64 walk: ATen's linspace double = start + step*i in double
    // (start/end/step narrowed at the entry, like scalar.to<double>). The CUDA
    // form stages on the host and copies on the current stream - double
    // arithmetic is device-independent, so the bits are the device kernel's.
    const Storage store_d = alloc_storage(steps * 8, dev_index);
    Tensor out = make_out(store_d, {steps}, {1}, DType::Double);
    if (steps == 0) return out;
    const double dstart = start.v, dend = end.v;
    if (steps == 1) {
      static_cast<double *>(store_d->data)[0] = dstart;
      return out;
    }
    const double dstep = (dend - dstart) / static_cast<double>(steps - 1);
    std::vector<double> staged(static_cast<size_t>(steps));
    for (int64_t i = 0; i < steps; i++) {
      staged[static_cast<size_t>(i)] = dstart + dstep * static_cast<double>(i);
    }
    if (dev_index >= 0) {
      DRAW_CUDA_CHECK(cudaMemcpyAsync(store_d->data, staged.data(),
                                      static_cast<size_t>(steps) * 8, cudaMemcpyHostToDevice,
                                      cur_stream(dev_index)));
    } else {
      std::memcpy(store_d->data, staged.data(), static_cast<size_t>(steps) * 8);
      prof.linspace.cpu_ops++;
    }
    return out;
  }
  const Storage storage = alloc_storage(steps * 4, dev_index);
  Tensor out = make_out(storage, {steps}, {1}, DType::Float);
  if (steps == 0) return out;
  const float fstart = static_cast<float>(start.v), fend = static_cast<float>(end.v);
  if (steps == 1) {
    // ATen's fill_(start) arm: one element = start.to<scalar_t>().
    static_cast<float *>(storage->data)[0] = fstart;
    return out;
  }
  const cudaStream_t stream =
      cuda ? cur_stream(dev_index) : static_cast<cudaStream_t>(nullptr);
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

Tensor create_pad(const Tensor &self, const IntArrayRef &pad, double value) {
  if (pad.size() % 2 == 0 && self.defined() &&
      static_cast<int64_t>(pad.size()) / 2 <= self.dim() && claim_dtype(self.scalar_type()) &&
      (self.is_cuda() || self.is_cpu()) && self.dim() <= 8) {
    // PadNd::constant_pad_nd verbatim: narrow negative pads off the input,
    // positive pads grow new_shape; output = empty(new_shape, mf) +
    // fill_(value) + narrowed-view copy of the input. The all-non-positive
    // arm is ATen's clone shortcut, rebuilt over the own copy family.
    const int64_t l_inp = self.dim();
    const int64_t l_pad = static_cast<int64_t>(pad.size()) / 2;
    const int64_t l_diff = l_inp - l_pad;
    Tensor c_input = self;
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
      new_shape.reserve(static_cast<size_t>(l_diff + l_pad));
      for (int64_t i = 0; i < l_diff; i++) new_shape.push_back(self.size(i));
      for (int64_t i = 0; i < l_pad; i++) {
        const int64_t pad_idx = static_cast<int64_t>(pad.size()) - ((i + 1) * 2);
        const int64_t new_dim = self.size(l_diff + i) + pad[pad_idx] + pad[pad_idx + 1];
        if (new_dim < 0) {
          claim_fail("pad", "new shape dimension " + std::to_string(new_dim) +
                                " at index " + std::to_string(l_diff + i) +
                                " is negative");
        }
        new_shape.push_back(new_dim);
      }
    }
    const MemoryFormat mf = self.suggest_memory_format();
    if (claim && !all_pads_non_positive && mf != MemoryFormat::Contiguous &&
        (mf != MemoryFormat::ChannelsLast && mf != MemoryFormat::ChannelsLast3d)) {
      claim = false;
    }
    if (!claim) {
      claim_fail("pad", "memory format/layout claim failed (mf " +
                            std::to_string(static_cast<int>(mf)) + " dim " +
                            std::to_string(self.dim()) + ")");
    }
    stats().pad++;
    CreateProfile &prof = profile();
    prof.pad.calls++;
    const auto host0 = prof.on ? std::chrono::steady_clock::now()
                               : std::chrono::steady_clock::time_point{};
    const DType dtype = self.scalar_type();
    const int dev = dev_index_of(self);
    if (all_pads_non_positive) {
      // PadNd's clone shortcut: return c_input.clone() - the NARROWED input
      // (the negative pads already shrank it), so the output sizes carry the
      // reduction.
      cudaStream_t stream =
          self.is_cuda() ? cur_stream(dev) : static_cast<cudaStream_t>(nullptr);
      prof.begin(prof.pad, self.is_cuda(), stream);
      Tensor output = c_input.clone();
      prof.end(prof.pad);
      return output;
    }
    const std::vector<int64_t> strides = out_strides_for(new_shape, mf);
    const int64_t fill_numel = std::accumulate(new_shape.begin(), new_shape.end(),
                                               int64_t{1}, std::multiplies<>());
    const Storage storage = alloc_storage(fill_numel * elem_bytes(dtype), dev);
    Tensor output = make_out(storage, new_shape, strides, dtype);
    cudaStream_t stream =
        self.is_cuda() ? cur_stream(dev) : static_cast<cudaStream_t>(nullptr);
    prof.begin(prof.pad, self.is_cuda(), stream);
    fill_dense(static_cast<char *>(storage->data), fill_pattern(dtype, value),
               fill_numel, static_cast<int>(elem_bytes(dtype)), self.is_cuda(), stream);
    // The narrowed-view copy: carve the positive pads out of the output, then
    // copy the narrowed input in (ATen's c_output.copy_(c_input)).
    Tensor c_output = output;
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
  claim_fail("pad", "pad size/dtype/dim claim failed (pad len " +
                        std::to_string(pad.size()) + " dim " +
                        std::to_string(self.dim()) + " dtype " +
                        std::to_string(static_cast<int>(self.scalar_type())) + ")");
}

Tensor create_index_select(const Tensor &self_in, int64_t dim, const Tensor &index) {
  // A strided CUDA self (the packed int8 embedding tables ride slice views
  // with inter-row gaps) materializes first: contiguous() is layout-only, so
  // the gather result is bitwise the ATen walk on the original strides.
  const Tensor self = self_in.is_cuda() && !self_in.is_contiguous() ? self_in.contiguous()
                                                                    : self_in;
  const bool claimable = self.is_cuda() && self.is_contiguous() && self.dim() >= 1 &&
                         index.is_cuda() && index.is_contiguous() &&
                         index.dim() <= 1 && index.scalar_type() == DType::Long &&
                         (claim_dtype(self.scalar_type()) ||
                          self.scalar_type() == DType::Char) &&
                         self.dim() <= 8;
  if (claimable) {
    const int64_t wrapped = wrap_dim(dim, self.dim());
    if (wrapped < self.dim()) {
      const int64_t num_indices = index.numel();
      std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end());
      sizes[static_cast<size_t>(wrapped)] = num_indices;
      int64_t out_total = 1;
      for (int64_t s : sizes) out_total *= s;
      stats().index_select++;
      CreateProfile &prof = profile();
      prof.index_select.calls++;
      const int64_t slice_elems =
          out_total == 0 ? 0 : self.numel() / self.size(wrapped);
      const Storage storage = alloc_storage(out_total * elem_bytes(self.scalar_type()),
                                            dev_index_of(self));
      Tensor out = make_out(storage, sizes, contiguous_strides(sizes),
                            self.scalar_type());
      if (out_total > 0) {
        const cudaStream_t stream = cur_stream(dev_index_of(self));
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
  // The CPU gather (the DEQUANT embedding dequant runs on the mmap CPU view):
  // one byte move per index row, the same deterministic order as the kernel.
  const bool cpu_claimable = self.is_cpu() && self.is_contiguous() && self.dim() >= 1 &&
                             index.is_cpu() && index.is_contiguous() && index.dim() <= 1 &&
                             index.scalar_type() == DType::Long &&
                             (claim_dtype(self.scalar_type()) || self.scalar_type() == DType::Char);
  if (cpu_claimable && wrap_dim(dim, self.dim()) < self.dim()) {
    const int64_t wrapped = wrap_dim(dim, self.dim());
    const int64_t num_indices = index.numel();
    std::vector<int64_t> sizes(self.sizes().begin(), self.sizes().end());
    sizes[static_cast<size_t>(wrapped)] = num_indices;
    int64_t out_total = 1;
    for (int64_t s : sizes) out_total *= s;
    stats().index_select++;
    Tensor out = empty(IntArrayRef(sizes), TensorOptions().dtype_(self.scalar_type()).device_(kCPU));
    if (out_total > 0) {
      const int64_t *idx = index.const_data_ptr<int64_t>();
      const char *sp = static_cast<const char *>(self.const_data_ptr());
      char *op = static_cast<char *>(out.data_ptr());
      const int64_t row_bytes = self.numel() / self.size(wrapped) * elem_bytes(self.scalar_type());
      for (int64_t j = 0; j < num_indices; j++) {
        std::memcpy(op + j * row_bytes, sp + idx[j] * row_bytes, static_cast<size_t>(row_bytes));
      }
    }
    return out;
  }
  std::string strides_desc;
  for (int64_t s : self.strides().vec()) {
    strides_desc += (strides_desc.empty() ? "" : ",") + std::to_string(s);
  }
  claim_fail("index_select",
             "self must be CUDA contiguous (dim " +
                 std::to_string(self.dim()) + ", device " +
                 std::to_string(self.is_cuda() ? dev_index_of(self) : -1) + ", strides " +
                 strides_desc + ", self_dt " +
                 std::to_string(static_cast<int>(self.scalar_type())) + ", idx cuda " +
                 std::to_string(index.is_cuda()) + " cont " +
                 std::to_string(index.is_contiguous()) + " dim " +
                 std::to_string(index.dim()) + " dt " +
                 std::to_string(static_cast<int>(index.scalar_type())) + ")");
}

// ---------------------------------------------------------------------------
// The creation base plane (round 11). The empty walk resolves the request
// exactly like ATen's TensorOptions merge: unset dtype = float (the process
// default is never changed anywhere), unset device = CPU; anything outside the
// claim throws.

namespace {
bool alloc_dtype_ok(DType t) { return claim_dtype(t) || t == DType::Char || t == DType::Double; }

std::optional<std::vector<int64_t>> mf_strides(const IntArrayRef &sizes,
                                               std::optional<MemoryFormat> mf) {
  if (!mf.has_value() || mf.value() == MemoryFormat::Contiguous) {
    return contiguous_strides(sizes);
  }
  if (mf.value() == MemoryFormat::ChannelsLast && sizes.size() == 4) {
    return channels_last_strides(sizes);
  }
  if (mf.value() == MemoryFormat::ChannelsLast3d && sizes.size() == 5) {
    // ATen's compute_strides for the 5-D CL3d shape: the spatial dims wrap
    // [W, H, D] innermost after the channel, batch outermost.
    const int64_t D = sizes[2], H = sizes[3], W = sizes[4], C = sizes[1];
    std::vector<int64_t> s(5);
    s[0] = C * D * H * W;
    s[1] = 1;
    s[2] = C * H * W;
    s[3] = C * W;
    s[4] = C;
    return s;
  }
  return std::nullopt;
}

/** Shared allocation arm: throws outside the claim. */
Tensor empty_walk(const IntArrayRef &sizes, const IntArrayRef &strides, DType dtype,
                  Device device) {
  const bool dtype_ok = alloc_dtype_ok(dtype);
  // -1 = ATen's unresolved current device, resolved at allocation.
  const bool device_ok = device.is_cpu() || device.is_cuda();
  if (!dtype_ok || !device_ok) {
    claim_fail("empty", "dtype " + std::to_string(static_cast<int>(dtype)) +
                            " device " + (device.is_cuda() ? "cuda" : "cpu") +
                            " outside the claim set");
  }
  int64_t numel = 1;
  for (int64_t s : sizes) numel *= s;
  const int dev = alloc_dev_index(device);
  const Storage storage = alloc_storage(numel * elem_bytes(dtype), dev);
  return make_out(storage, sizes, strides, dtype);
}
}  // namespace

Tensor create_empty(const IntArrayRef &sizes, DType dtype, Device device,
                    std::optional<MemoryFormat> memory_format) {
  const std::optional<std::vector<int64_t>> strides = mf_strides(sizes, memory_format);
  if (!strides.has_value()) {
    claim_fail("empty", "memory format must be Contiguous or ChannelsLast(4-D)");
  }
  stats().empty++;
  profile().empty.calls++;
  return empty_walk(sizes, strides.value(), dtype, device);
}

Tensor create_empty_strided(const IntArrayRef &sizes, const IntArrayRef &strides,
                            DType dtype, Device device) {
  stats().empty++;
  profile().empty.calls++;
  return empty_walk(sizes, strides, dtype, device);
}

Tensor create_empty_like(const Tensor &self, std::optional<MemoryFormat> memory_format) {
  if (!self.is_cpu() && !self.is_cuda()) {
    claim_fail("empty_like", "unsupported device");
  }
  if (memory_format.has_value()) {
    const std::optional<std::vector<int64_t>> strides = mf_strides(self.sizes(), memory_format);
    if (!strides.has_value()) {
      claim_fail("empty_like", "unsupported memory format");
    }
    stats().empty++;
    profile().empty.calls++;
    return empty_walk(self.sizes(), *strides, self.scalar_type(), self.device());
  }
  if (!self.is_non_overlapping_and_dense()) {
    // ATen's infer_dense_strides arm: a non-dense input gets a contiguous
    // output - the same walk, own allocator.
    stats().empty++;
    profile().empty.calls++;
    return empty_walk(self.sizes(), contiguous_strides(self.sizes()), self.scalar_type(),
                      self.device());
  }
  stats().empty++;
  profile().empty.calls++;
  return empty_walk(self.sizes(), self.strides(), self.scalar_type(), self.device());
}

Tensor create_zeros(const IntArrayRef &sizes, DType dtype, Device device) {
  Tensor out = create_empty(sizes, dtype, device);
  stats().fill++;
  profile().fill.calls++;
  out.zero_();
  return out;
}

Tensor create_ones(const IntArrayRef &sizes, DType dtype, Device device) {
  // TensorFactories.cpp ones = full(size, 1.).
  return create_full(sizes, 1.0, dtype, device);
}

Tensor create_full(const IntArrayRef &sizes, double value, DType dtype, Device device) {
  Tensor out = create_empty(sizes, dtype, device);
  stats().fill++;
  profile().fill.calls++;
  if (out.numel() == 0) return out;
  const bool cuda = out.is_cuda();
  const cudaStream_t stream =
      cuda ? cur_stream(dev_index_of(out)) : static_cast<cudaStream_t>(nullptr);
  profile().begin(profile().fill, cuda, stream);
  fill_dense(static_cast<char *>(out.data_ptr()), fill_pattern(dtype, value),
             out.numel(), static_cast<int>(element_size(dtype)), cuda, stream);
  profile().end(profile().fill);
  return out;
}

Tensor create_zeros_like(const Tensor &self) {
  Tensor out = create_empty_like(self);
  stats().fill++;
  profile().fill.calls++;
  out.zero_();
  return out;
}

Tensor create_ones_like(const Tensor &self) {
  Tensor out = create_empty_like(self);
  stats().fill++;
  profile().fill.calls++;
  fill_dense(static_cast<char *>(out.data_ptr()), fill_pattern(out.scalar_type(), 1.0),
             out.numel(), static_cast<int>(out.element_size()), out.is_cuda(),
             out.is_cuda() ? cur_stream(dev_index_of(out))
                           : static_cast<cudaStream_t>(nullptr));
  return out;
}

Tensor create_full_like(const Tensor &self, double value) {
  // full_like infers the dtype from the value only when self.options carries
  // none - it always does, so the value rides self's dtype here.
  Tensor out = create_empty_like(self);
  stats().fill++;
  profile().fill.calls++;
  if (out.numel() == 0) return out;
  fill_dense(static_cast<char *>(out.data_ptr()), fill_pattern(out.scalar_type(), value),
             out.numel(), static_cast<int>(out.element_size()), out.is_cuda(),
             out.is_cuda() ? cur_stream(dev_index_of(out))
                           : static_cast<cudaStream_t>(nullptr));
  return out;
}

namespace {
/** tensor_walk: tensor_cpu (Utils.cpp) = empty + std::copy semantics, i.e.
 *  one static_cast per element. The CUDA leg copies the staged CPU bytes H2D
 *  on the current stream (ATen's non_blocking=false sync is a host-timing
 *  detail, not a bit-level one). */
template <typename T, typename scalar_t>
Tensor tensor_walk(const std::vector<T> &values, DType dtype, Device device) {
  const bool cuda = device.is_cuda();
  const int dev = alloc_dev_index(device);
  const int64_t n = static_cast<int64_t>(values.size());
  const Storage storage = alloc_storage(n * elem_bytes(dtype), dev);
  Tensor out = make_out(storage, {n}, {1}, dtype);
  if (n == 0) return out;
  stats().tensor++;
  profile().tensor.calls++;
  CreateProfile &prof = profile();
  if (cuda) {
    const Storage host = alloc_storage(n * elem_bytes(dtype), -1);
    scalar_t *stage = static_cast<scalar_t *>(host->data);
    for (int64_t i = 0; i < n; i++) stage[i] = static_cast<scalar_t>(values[static_cast<size_t>(i)]);
    const cudaStream_t stream = cur_stream(dev);
    prof.begin(prof.tensor, true, stream);
    DRAW_CUDA_CHECK(cudaMemcpyAsync(storage->data, stage, n * elem_bytes(dtype),
                                    cudaMemcpyHostToDevice, stream));
    prof.end(prof.tensor);
  } else {
    scalar_t *dst = static_cast<scalar_t *>(storage->data);
    prof.tensor.cpu_ops++;
    for (int64_t i = 0; i < n; i++) dst[i] = static_cast<scalar_t>(values[static_cast<size_t>(i)]);
  }
  return out;
}
}  // namespace

Tensor create_tensor(const std::vector<int32_t> &values, DType dtype, Device device) {
  if (dtype == DType::Long) return tensor_walk<int32_t, int64_t>(values, dtype, device);
  if (dtype == DType::Float) return tensor_walk<int32_t, float>(values, dtype, device);
  if (dtype == DType::Int) return tensor_walk<int32_t, int32_t>(values, dtype, device);
  claim_fail("tensor", "int32 source claims int/long/float dtypes, got " +
                           std::to_string(static_cast<int>(dtype)));
}

Tensor create_tensor(const std::vector<int64_t> &values, DType dtype, Device device) {
  if (dtype == DType::Int) return tensor_walk<int64_t, int32_t>(values, dtype, device);
  if (dtype == DType::Float) return tensor_walk<int64_t, float>(values, dtype, device);
  if (dtype == DType::Long) return tensor_walk<int64_t, int64_t>(values, dtype, device);
  if (dtype == DType::Double) return tensor_walk<int64_t, double>(values, dtype, device);
  claim_fail("tensor", "int64 source claims int/long/float/double dtypes, got " +
                           std::to_string(static_cast<int>(dtype)));
}

Tensor create_tensor(const std::vector<float> &values, DType dtype, Device device) {
  if (dtype == DType::Float) return tensor_walk<float, float>(values, dtype, device);
  claim_fail("tensor", "float source claims float dtype, got " +
                           std::to_string(static_cast<int>(dtype)));
}

Tensor create_tensor(const std::vector<double> &values, DType dtype, Device device) {
  if (dtype == DType::Float) return tensor_walk<double, float>(values, dtype, device);
  if (dtype == DType::Double) return tensor_walk<double, double>(values, dtype, device);
  claim_fail("tensor", "double source claims float/double dtypes, got " +
                           std::to_string(static_cast<int>(dtype)));
}

std::vector<Tensor> create_chunk(const Tensor &self, int64_t chunks, int64_t dim) {
  if (self.dim() > 0 && chunks > 0) {
    const int64_t wrapped = wrap_dim(dim, self.dim());
    stats().chunk++;
    profile().chunk.calls++;
    const int64_t n = self.size(wrapped);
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
    std::vector<Tensor> out;
    out.reserve(sizes.size());
    int64_t start = 0;
    for (int64_t len : sizes) {
      out.push_back(self.narrow(wrapped, start, len));
      start += len;
    }
    return out;
  }
  claim_fail("chunk", "chunks must be positive, dim count " +
                          std::to_string(self.dim()));
}

Tensor create_embedding(const Tensor &weight, const Tensor &indices) {
  // Embedding.cpp embedding_symint: 1-D indices ride index_select(0, indices);
  // n-D indices reshape(-1) first, then view back.
  if (weight.dim() == 2 && indices.dim() >= 1 && indices.scalar_type() == DType::Long) {
    stats().embedding++;
    profile().embedding.calls++;
    Tensor flat = indices.dim() == 1 ? indices : indices.reshape({-1});
    Tensor out = create_index_select(weight, 0, flat);
    if (indices.dim() == 1) return out;
    std::vector<int64_t> size(indices.sizes().begin(), indices.sizes().end());
    for (int64_t d = 1; d < weight.dim(); d++) size.push_back(weight.size(d));
    return out.view(size);
  }
  claim_fail("embedding", "weight must be 2-D and indices int64 >= 1-D (weight dim " +
                              std::to_string(weight.dim()) + ", indices dim " +
                              std::to_string(indices.dim()) + ")");
}

namespace {
Tensor tril_triu_walk(const Tensor &self, int64_t k, bool upper) {
  const bool claimable = self.dim() >= 2 && self.is_contiguous() &&
                         (self.is_cuda() || self.is_cpu()) &&
                         (claim_dtype(self.scalar_type()) || self.scalar_type() == DType::Char);
  if (!claimable) {
    claim_fail(upper ? "triu" : "tril",
               "self must be CUDA/CPU contiguous >= 2-D, got dim " +
                   std::to_string(self.dim()) + " dtype " +
                   std::to_string(static_cast<int>(self.scalar_type())));
  }
  const DType dtype = self.scalar_type();
  const int64_t total = self.numel();
  Tensor out = create_empty(self.sizes(), dtype, self.device());
  stats().tril++;
  profile().tril.calls++;
  if (total == 0) return out;
  const bool cuda = self.is_cuda();
  const int64_t w = self.size(-1);
  const int64_t h = self.size(-2);
  if (cuda) {
    const cudaStream_t stream = cur_stream(dev_index_of(self));
    profile().begin(profile().tril, true, stream);
    draw_create_tril_triu(out.data_ptr(), self.const_data_ptr(), total, h, w, k,
                          upper ? 1 : 0, static_cast<int>(elem_bytes(dtype)), stream);
    profile().end(profile().tril);
  } else {
    profile().tril.cpu_ops++;
    const char *in = static_cast<const char *>(self.const_data_ptr());
    char *dst = static_cast<char *>(out.data_ptr());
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
  return out;
}
}  // namespace

Tensor create_tril(const Tensor &self, int64_t diagonal) {
  return tril_triu_walk(self, diagonal, /*upper=*/false);
}

Tensor create_triu(const Tensor &self, int64_t diagonal) {
  return tril_triu_walk(self, diagonal, /*upper=*/true);
}

const CreateRouteStats &create_route_stats() { return stats(); }

void create_profile_dump() {
  CreateProfile &p = profile();
  if (!p.on) return;
  p.dump();
}
}  // namespace draw
