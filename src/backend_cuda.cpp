// CUDABackend: the TensorBackend vtable implementation - Tensor's private
// execution detail, invisible to draw_core. Data ops thin-forward to the
// migrated direct-connection families (lt/elt/norm/conv/create/upsample/pool/
// rng/sdpa_flash/sdpa_memeff/sdpa_cudnn) and, for the ops whose own kernels
// land in the closing rounds, to the exact ATen call - so every route keeps
// the bit-level contract the six anchors pin. The single-pool takeover, the
// OOM cross-drain and the allocator stats surface move here verbatim from the
// pre-Tensor tensor.cpp (round-11 state; see docs/de-libtorch.md section 18).
#include "compat.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <CUDACachingAllocator.h>  // the vendored draw::cudapool header

#include <c10/cuda/CUDACachingAllocator.h>  // the .so's instance: cross-drain
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/irange.h>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <mutex>

#include "conv.h"
#include "create.h"
#include "elt.h"
#include "kitchen_attn.h"
#include "kernels.h"
#include "lt.h"
#include "norm.h"
#include "ops.h"
#include "pool.h"
#include "reduce.h"
#include "rng.h"
#include "cudnn_sdpa.h"
#include "sdpa_flash.h"
#include "sdpa_memeff.h"
#include "upsample.h"

namespace draw {
namespace {

at::ScalarType s2a(DType t) { return compat::to_aten_dtype(t); }
at::Device d2a(Device d) { return compat::to_aten_device(d); }
int resolve_index(Device d) {
  if (!d.is_cuda()) return -1;
  return d.index >= 0 ? d.index : c10::cuda::current_device();
}

at::TensorOptions mkopts(DType dtype, Device device) {
  return at::TensorOptions().dtype(s2a(dtype)).device(d2a(device));
}

at::IntArrayRef aref(const IntArrayRef &v) { return {v.data(), v.size()}; }

long pool_device_allocs() {
  long total = 0;
  if (!draw::cudapool::get()->initialized()) return total;
  for (const auto i : c10::irange(c10::cuda::device_count())) {
    total += draw::cudapool::get()
                 ->getDeviceStats(static_cast<c10::DeviceIndex>(i))
                 .num_device_alloc;
  }
  return total;
}

// The .so's own allocator instance, saved before the takeover: phase
// boundaries and the OOM walk drain its parked pre-store frees through this
// pointer (the inline emptyCache resolves through the swapped atomic into the
// vendored pool, so it cannot reach the dormant instance).
c10::cuda::CUDACachingAllocator::CUDAAllocator *aten_pool = nullptr;

void pool_lazy_init() {
  static bool inited = false;
  if (inited) return;
  draw::cudapool::init(c10::cuda::device_count());
  aten_pool = c10::cuda::CUDACachingAllocator::get();
  c10::cuda::CUDACachingAllocator::allocator.store(
      reinterpret_cast<c10::cuda::CUDACachingAllocator::CUDAAllocator *>(
          draw::cudapool::get()));
  inited = true;
}

/** The vendored pool's own OOM walk released this pool before throwing; the
 *  dormant .so pool may still hold pre-store frees (the t2i-then-i2i
 *  pattern), so release that too and retry once. */
c10::DataPtr pool_allocate(int64_t nbytes) {
  try {
    return draw::cudapool::get()->allocate(static_cast<size_t>(nbytes));
  } catch (const c10::OutOfMemoryError &) {
    if (aten_pool != nullptr) aten_pool->emptyCache();
    return draw::cudapool::get()->allocate(static_cast<size_t>(nbytes));
  }
}

struct BackendState {
  std::mutex mu;  // serializes lazy init and the stats counters
  AllocatorStats stats;
};
BackendState &bstate() {
  static BackendState s;
  return s;
}

/** ATen Scalar construction preserving integer-ness: the arange/linspace claim
 *  gates branch on isFloatingPoint, and an int64-typed Scalar routes the CPU
 *  fill through the integral-acc path the bit-level receipts pin. */
at::Scalar num_scalar(double v) {
  const double r = std::nearbyint(v);
  if (r == v && std::abs(v) <= 9.0e18) return {static_cast<int64_t>(v)};
  return {v};
}

class CUDABackend final : public TensorBackend {
 public:
  // -- creation ------------------------------------------------------------
  Tensor empty(const IntArrayRef &sizes, DType dtype, Device device,
               std::optional<MemoryFormat> mf) override {
    int64_t numel = 1;
    for (const int64_t s : sizes) numel *= s;
    const int64_t nbytes = numel * static_cast<int64_t>(element_size(dtype));
    Storage st = alloc_storage(nbytes, resolve_index(device));
    std::vector<int64_t> strides;
    if (mf == MemoryFormat::ChannelsLast && sizes.size() == 4) {
      strides = channels_last_strides(sizes);
    } else if (mf == MemoryFormat::ChannelsLast3d && sizes.size() == 5) {
      // c10 get_channels_last_strides_3d.
      strides.assign(5, 0);
      strides[1] = 1;
      strides[4] = strides[1] * sizes[1];
      strides[3] = strides[4] * sizes[4];
      strides[2] = strides[3] * sizes[3];
      strides[0] = strides[2] * sizes[2];
    } else {
      strides = contiguous_strides(sizes);
    }
    return Tensor::make(std::move(st), sizes.vec(), strides, dtype);
  }

  Tensor empty_strided(const IntArrayRef &sizes, const IntArrayRef &strides, DType dtype,
                       Device device) override {
    int64_t numel = 1;
    for (const int64_t s : sizes) numel *= s;
    Storage st = alloc_storage(numel * static_cast<int64_t>(element_size(dtype)),
                               resolve_index(device));
    return Tensor::make(std::move(st), sizes.vec(), strides.vec(), dtype);
  }

  void copy_(Tensor &dst, const Tensor &src) override {
    compat::to_aten(dst).copy_(compat::to_aten(src));
  }
  void fill_(Tensor &self, double v) override { compat::to_aten(self).fill_(v); }
  void zero_(Tensor &self) override { compat::to_aten(self).zero_(); }

  Tensor to(const Tensor &x, std::optional<Device> device,
            std::optional<DType> dtype) override {
    at::Tensor a = compat::to_aten(x);
    if (device.has_value() && dtype.has_value()) {
      a = a.to(d2a(*device), s2a(*dtype));
    } else if (device.has_value()) {
      a = a.to(d2a(*device));
    } else if (dtype.has_value()) {
      a = a.to(s2a(*dtype));
    }
    return compat::from_aten(a);
  }
  Tensor clone(const Tensor &x, std::optional<MemoryFormat> mf) override {
    // clone() ALWAYS materializes (at::Tensor::clone), even for contiguous
    // inputs - delegating to contiguous() would alias the caller's storage and
    // every in-place op downstream would write through the "copy".
    at::MemoryFormat f = at::MemoryFormat::Contiguous;
    if (mf == MemoryFormat::ChannelsLast) f = at::MemoryFormat::ChannelsLast;
    if (mf == MemoryFormat::ChannelsLast3d) f = at::MemoryFormat::ChannelsLast3d;
    return compat::from_aten(compat::to_aten(x).clone(f));
  }
  double item_double(const Tensor &x) override { return compat::to_aten(x).item<double>(); }
  int64_t item_int64(const Tensor &x) override { return compat::to_aten(x).item<int64_t>(); }
  float item_float(const Tensor &x) override { return compat::to_aten(x).item<float>(); }

  // -- elementwise ---------------------------------------------------------
  Tensor silu(const Tensor &x) override {
    return compat::from_aten(::draw::elt_silu(compat::to_aten(x)));
  }
  Tensor silu_mul(const Tensor &g, const Tensor &u) override {
    return compat::from_aten(::draw::elt_silu_mul(compat::to_aten(g), compat::to_aten(u)));
  }
  Tensor gelu_erf(const Tensor &x) override {
    return compat::from_aten(::draw::elt_gelu_erf(compat::to_aten(x)));
  }
  Tensor gelu_tanh(const Tensor &x) override {
    return compat::from_aten(::draw::elt_gelu_tanh(compat::to_aten(x)));
  }
  Tensor tanh(const Tensor &x) override {
    return compat::from_aten(::draw::elt_tanh(compat::to_aten(x)));
  }
  Tensor cos(const Tensor &x) override {
    return compat::from_aten(at::cos(compat::to_aten(x)));
  }
  Tensor sin(const Tensor &x) override {
    return compat::from_aten(at::sin(compat::to_aten(x)));
  }
  Tensor exp(const Tensor &x) override {
    return compat::from_aten(at::exp(compat::to_aten(x)));
  }
  Tensor sqrt(const Tensor &x) override {
    return compat::from_aten(at::sqrt(compat::to_aten(x)));
  }
  Tensor rsqrt(const Tensor &x) override {
    return compat::from_aten(at::rsqrt(compat::to_aten(x)));
  }
  Tensor abs(const Tensor &x) override {
    return compat::from_aten(at::abs(compat::to_aten(x)));
  }
  Tensor neg(const Tensor &x) override {
    return compat::from_aten(at::neg(compat::to_aten(x)));
  }
  Tensor round(const Tensor &x) override {
    return compat::from_aten(at::round(compat::to_aten(x)));
  }
  Tensor floor(const Tensor &x) override {
    return compat::from_aten(at::floor(compat::to_aten(x)));
  }
  Tensor pow_tt(const Tensor &base, const Tensor &e) override {
    return compat::from_aten(at::pow(compat::to_aten(base), compat::to_aten(e)));
  }
  Tensor pow_st(double base, const Tensor &e) override {
    return compat::from_aten(at::pow(base, compat::to_aten(e)));
  }
  Tensor add(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(::draw::elt_add(compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor add_s(const Tensor &a, double b) override {
    return compat::from_aten(compat::to_aten(a) + b);
  }
  Tensor sub(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(::draw::elt_sub_f32(compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor sub_s(const Tensor &a, double b) override {
    return compat::from_aten(compat::to_aten(a) - b);
  }
  Tensor rsub_s(const Tensor &a, double b) override {
    return compat::from_aten(at::rsub(compat::to_aten(a), b));
  }
  Tensor mul(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(::draw::elt_mul_f32(compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor mul_s(const Tensor &a, double b) override {
    return compat::from_aten(::draw::elt_mul_scalar_f32(compat::to_aten(a), b));
  }
  Tensor div(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(::draw::elt_div_f32(compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor div_s(const Tensor &a, double b) override {
    return compat::from_aten(compat::to_aten(a) / b);
  }
  Tensor rdiv_s(const Tensor &a, double b) override {
    // ATen spells scalar/tensor as a wrapped 0-dim scalar over the tensor - the
    // reciprocal fold the sigma tables rely on stays exactly that ATen walk.
    at::Tensor scalar = at::scalar_tensor(b, compat::to_aten(a).options());
    return compat::from_aten(scalar / compat::to_aten(a));
  }
  Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2) override {
    return compat::from_aten(
        ::draw::elt_addcmul(compat::to_aten(self), compat::to_aten(t1), compat::to_aten(t2)));
  }
  Tensor clamp(const Tensor &x, std::optional<double> lo, std::optional<double> hi) override {
    at::Tensor a = compat::to_aten(x);
    if (lo.has_value()) {
      a = a.clamp(*lo, hi.value_or(std::numeric_limits<double>::infinity()));
    } else if (hi.has_value()) {
      a = a.clamp_max(*hi);
    }
    return compat::from_aten(a);
  }
  Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi) override {
    return compat::from_aten(
        ::draw::elt_clamp_f32(compat::to_aten(x), compat::to_aten(lo), compat::to_aten(hi)));
  }
  Tensor clamp_min(const Tensor &x, double lo) override {
    return compat::from_aten(at::clamp_min(compat::to_aten(x), lo));
  }
  Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b) override {
    return compat::from_aten(
        ::draw::elt_where(compat::to_aten(mask), compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor eq_s(const Tensor &x, double v) override {
    return compat::from_aten(compat::to_aten(x) == v);
  }

  // -- in-place (writes go through views onto the self storage) -------------
  void add_(Tensor &self, const Tensor &o) override {
    at::Tensor a = compat::to_aten(self);
    ::draw::elt_add_into(a, compat::to_aten(o));
  }
  void add_s_(Tensor &self, double v) override { compat::to_aten(self).add_(v); }
  void mul_s_(Tensor &self, double v) override { compat::to_aten(self).mul_(v); }
  void div_s_(Tensor &self, double v) override { compat::to_aten(self).div_(v); }
  void div_t_(Tensor &self, const Tensor &v) override {
    compat::to_aten(self).div_(compat::to_aten(v));
  }
  void round_(Tensor &self) override { compat::to_aten(self).round_(); }
  void clamp_s_(Tensor &self, double lo, double hi) override {
    compat::to_aten(self).clamp_(lo, hi);
  }
  void addcmul_(Tensor &self, const Tensor &t1, const Tensor &t2) override {
    at::Tensor a = compat::to_aten(self);
    ::draw::elt_addcmul_into(a, compat::to_aten(t1), compat::to_aten(t2));
  }
  void index_add_(Tensor &self, int64_t dim, const Tensor &idx, const Tensor &src) override {
    compat::to_aten(self).index_add_(dim, compat::to_aten(idx), compat::to_aten(src));
  }

  // -- reductions ----------------------------------------------------------
  Tensor sum(const Tensor &x) override { return reduce_sum(x); }
  Tensor argmin(const Tensor &x) override { return reduce_argmin(x); }
  Tensor norm_l2(const Tensor &x, int64_t dim, bool keepdim) override {
    if (dim == 1 && keepdim) return reduce_norm2_channels(x);
    throw std::runtime_error("norm_l2: unsupported form (claimed: norm(2, 1, keepdim) 5-D)");
  }
  Tensor std(const Tensor &x) override { return reduce_std(x); }
  std::pair<Tensor, Tensor> aminmax(const Tensor &x, int64_t dim, bool keepdim) override {
    (void)x;
    (void)dim;
    (void)keepdim;
    throw std::runtime_error("aminmax: no production call site (closing-round removal)");
  }
  std::pair<Tensor, Tensor> var_mean(const Tensor &x, const IntArrayRef &dims, bool unbiased,
                                     bool keepdim) override {
    if (dims.size() == 1 && dims[0] == -1 && !unbiased && !keepdim) {
      return reduce_var_mean_lastdim(x);
    }
    throw std::runtime_error(
        "var_mean: unsupported form (claimed: {-1}, unbiased=false, keepdim=false)");
  }

  // -- creation family -----------------------------------------------------
  Tensor cat(const std::vector<Tensor> &tensors, int64_t dim) override {
    std::vector<at::Tensor> ts;
    ts.reserve(tensors.size());
    for (const Tensor &t : tensors) ts.push_back(compat::to_aten(t));
    return compat::from_aten(::draw::create_cat(ts, dim));
  }
  Tensor stack(const std::vector<Tensor> &tensors, int64_t dim) override {
    std::vector<at::Tensor> ts;
    ts.reserve(tensors.size());
    for (const Tensor &t : tensors) ts.push_back(compat::to_aten(t));
    return compat::from_aten(::draw::create_stack(ts, dim));
  }
  Tensor arange(double start, double end, double step, std::optional<double> end_only,
                DType dtype, Device device) override {
    const at::TensorOptions o = mkopts(dtype, device);
    if (end_only.has_value()) {
      return compat::from_aten(::draw::create_arange(num_scalar(end), o));
    }
    if (step == 1.0) {
      return compat::from_aten(::draw::create_arange(num_scalar(start), num_scalar(end), o));
    }
    return compat::from_aten(
        ::draw::create_arange(num_scalar(start), num_scalar(end), num_scalar(step), o));
  }
  Tensor linspace(const Tensor &start, const Tensor &end, int64_t steps, DType dtype,
                  Device device) override {
    return compat::from_aten(::draw::create_linspace(compat::to_aten(start), compat::to_aten(end),
                                             steps, mkopts(dtype, device)));
  }
  Tensor linspace_ss(double start, double end, int64_t steps, DType dtype,
                     Device device) override {
    return compat::from_aten(
        ::draw::create_linspace(num_scalar(start), num_scalar(end), steps, mkopts(dtype, device)));
  }
  Tensor full(const IntArrayRef &sizes, double v, DType dtype, Device device) override {
    return compat::from_aten(
        ::draw::create_full(aref(sizes), num_scalar(v), mkopts(dtype, device)));
  }
  Tensor tril(const Tensor &x, int64_t diag) override {
    return compat::from_aten(at::tril(compat::to_aten(x), diag));
  }
  Tensor triu(const Tensor &x, int64_t diag) override {
    return compat::from_aten(at::triu(compat::to_aten(x), diag));
  }
  Tensor index_select(const Tensor &x, int64_t dim, const Tensor &idx) override {
    return compat::from_aten(
        ::draw::create_index_select(compat::to_aten(x), dim, compat::to_aten(idx)));
  }
  Tensor embedding(const Tensor &weight, const Tensor &idx) override {
    return compat::from_aten(
        ::draw::create_embedding(compat::to_aten(weight), compat::to_aten(idx)));
  }
  Tensor constant_pad_nd(const Tensor &x, const IntArrayRef &pad, double v) override {
    return compat::from_aten(::draw::create_pad(compat::to_aten(x), aref(pad), v));
  }
  Tensor nonzero(const Tensor &x) override {
    return compat::from_aten(at::nonzero(compat::to_aten(x)));
  }
  Tensor kron(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(at::kron(compat::to_aten(a), compat::to_aten(b)));
  }
  Tensor repeat_interleave(const Tensor &x, int64_t repeats, int64_t dim) override {
    return compat::from_aten(compat::to_aten(x).repeat_interleave(repeats, dim));
  }
  Tensor repeat(const Tensor &x, const IntArrayRef &sizes) override {
    return compat::from_aten(compat::to_aten(x).repeat(aref(sizes)));
  }

  // -- GEMM family ---------------------------------------------------------
  Tensor linear(const Tensor &x, const Tensor &w, const Tensor &bias) override {
    return compat::from_aten(
        ::draw::lt_linear(compat::to_aten(x), compat::to_aten(w),
                  bias.defined() ? compat::to_aten(bias) : at::Tensor()));
  }
  Tensor matmul(const Tensor &a, const Tensor &b) override {
    return compat::from_aten(::draw::lt_matmul(compat::to_aten(a), compat::to_aten(b)));
  }

  // -- SDPA family ---------------------------------------------------------
  Tensor sdpa_flash(const Tensor &q, const Tensor &k, const Tensor &v, double dropout_p,
                    bool is_causal, std::optional<double> scale, bool enable_gqa) override {
    return compat::from_aten(::draw::sdpa_flash(compat::to_aten(q), compat::to_aten(k),
                                        compat::to_aten(v), dropout_p, is_causal, scale,
                                        enable_gqa));
  }
  Tensor sdpa_memeff(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &mask,
                     bool has_mask, double dropout_p, bool is_causal,
                     std::optional<double> scale, bool enable_gqa) override {
    return compat::from_aten(::draw::sdpa_memeff(
        compat::to_aten(q), compat::to_aten(k), compat::to_aten(v),
        has_mask ? std::optional<at::Tensor>(compat::to_aten(mask)) : std::nullopt,
        dropout_p, is_causal, scale, enable_gqa));
  }
  Tensor sdpa_cudnn(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &mask,
                    bool has_mask, double dropout_p, bool is_causal,
                    std::optional<double> scale, bool enable_gqa) override {
    return compat::from_aten(::draw::sdpa_cudnn(
        compat::to_aten(q), compat::to_aten(k), compat::to_aten(v),
        has_mask ? std::optional<at::Tensor>(compat::to_aten(mask)) : std::nullopt,
        dropout_p, is_causal, scale, enable_gqa));
  }
  bool kitchen_available() override { return ::draw::kitchen_int8_attention_is_available(); }
  Tensor kitchen_int8_attention(const Tensor &q, const Tensor &k, const Tensor &v,
                                std::optional<double> scale) override {
    return compat::from_aten(::draw::kitchen_int8_attention(
        compat::to_aten(q), compat::to_aten(k), compat::to_aten(v), scale));
  }

  // -- norm family ---------------------------------------------------------
  Tensor rms_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight,
                  double eps) override {
    return compat::from_aten(::draw::norm_rms_norm(compat::to_aten(x), aref(shape),
                                           compat::to_aten(weight), eps));
  }
  Tensor layer_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight,
                    const Tensor &bias, double eps) override {
    return compat::from_aten(
        ::draw::norm_layer_norm(compat::to_aten(x), aref(shape),
                        weight.defined() ? compat::to_aten(weight) : at::Tensor(),
                        bias.defined() ? compat::to_aten(bias) : at::Tensor(), eps));
  }
  Tensor group_norm(const Tensor &x, int64_t groups, const Tensor &weight, const Tensor &bias,
                    double eps) override {
    return compat::from_aten(
        ::draw::norm_group_norm(compat::to_aten(x), groups,
                        weight.defined() ? compat::to_aten(weight) : at::Tensor(),
                        bias.defined() ? compat::to_aten(bias) : at::Tensor(), eps));
  }
  Tensor batch_norm_eval(const Tensor &x, const Tensor &mean, const Tensor &var,
                         double eps) override {
    return compat::from_aten(::draw::norm_batch_norm_eval(compat::to_aten(x), compat::to_aten(mean),
                                                  compat::to_aten(var), eps));
  }

  // -- conv family: the family functions share these names; the at:: argument
  //    types route to the family overloads, never back into the members ------
  Tensor conv2d(const Tensor &x, const Tensor &w, const Tensor &bias, bool has_bias,
                const IntArrayRef& stride, const IntArrayRef& padding, const IntArrayRef& dilation,
                int64_t groups) override {
    return compat::from_aten(::draw::conv2d(
        compat::to_aten(x), compat::to_aten(w),
        has_bias ? std::optional<at::Tensor>(compat::to_aten(bias)) : std::nullopt,
        aref(stride), aref(padding), aref(dilation), groups));
  }
  Tensor conv3d(const Tensor &x, const Tensor &w, const Tensor &bias, bool has_bias,
                const IntArrayRef& stride, const IntArrayRef& padding, const IntArrayRef& dilation,
                int64_t groups) override {
    return compat::from_aten(::draw::conv3d(
        compat::to_aten(x), compat::to_aten(w),
        has_bias ? std::optional<at::Tensor>(compat::to_aten(bias)) : std::nullopt,
        aref(stride), aref(padding), aref(dilation), groups));
  }

  // -- upsample / pool / rng ----------------------------------------------
  Tensor up_nearest_exact2d(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::up_nearest_exact2d(compat::to_aten(x), aref(out_size)));
  }
  Tensor up_nearest2d(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::up_nearest2d(compat::to_aten(x), aref(out_size)));
  }
  Tensor up_bilinear2d(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::up_bilinear2d(compat::to_aten(x), aref(out_size)));
  }
  Tensor up_bicubic2d_identity(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::up_bicubic2d_identity(compat::to_aten(x), aref(out_size)));
  }
  Tensor up_lanczos2d_aa(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::up_lanczos2d_aa(compat::to_aten(x), aref(out_size)));
  }
  Tensor pool_adaptive_avg2d(const Tensor &x, const IntArrayRef &out_size) override {
    return compat::from_aten(::draw::pool_adaptive_avg2d(compat::to_aten(x), aref(out_size)));
  }
  Tensor pool_avg2d(const Tensor &x, const IntArrayRef &kernel, const IntArrayRef &stride) override {
    return compat::from_aten(::draw::pool_avg2d(compat::to_aten(x), aref(kernel), aref(stride)));
  }
  void manual_seed(uint64_t seed) override { at::manual_seed(seed); }
  Tensor randn_cpu(const IntArrayRef &shape) override {
    return compat::from_aten(::draw::rng_randn_cpu(aref(shape)));
  }
  Tensor randn_cuda(const IntArrayRef &shape, void *generator, Device device) override {
    return compat::from_aten(::draw::rng_randn_cuda(aref(shape),
                                            *static_cast<at::Generator *>(generator),
                                            d2a(device)));
  }
  void *make_cuda_generator(int device_index) override {
    return new at::Generator(at::make_generator<at::CUDAGeneratorImpl>(
        static_cast<c10::DeviceIndex>(device_index)));
  }
  void seed_generator(void *generator, uint64_t seed) override {
    static_cast<at::Generator *>(generator)->set_current_seed(seed);
  }

  // -- fused-kernel hosts --------------------------------------------------
  std::pair<Tensor, Tensor> rms_rope(const Tensor &q, const Tensor &k, const Tensor &pe,
                                     const Tensor &q_scale, const Tensor &k_scale,
                                     double eps) override {
    auto [rq, rk] = ::draw::rms_rope(compat::to_aten(q), compat::to_aten(k),
                                     compat::to_aten(pe), compat::to_aten(q_scale),
                                     compat::to_aten(k_scale), eps);
    return {compat::from_aten(rq), compat::from_aten(rk)};
  }
  Tensor adaln(const Tensor &x, const Tensor &scale, const Tensor &shift,
               double eps) override {
    return compat::from_aten(::draw::adaln(compat::to_aten(x), compat::to_aten(scale),
                                           compat::to_aten(shift), eps));
  }

  // -- streams / pool ------------------------------------------------------
  void *current_stream() override { return c10::cuda::getCurrentCUDAStream().stream(); }
  void record_stream(const Tensor &x, void *stream) override {
    if (x.storage()) storage_record_stream(x.storage(), stream);
  }
  void empty_cache() override {
    draw::cudapool::emptyCache();
    // The dormant .so pool (see the pointer's comment above).
    if (aten_pool != nullptr) aten_pool->emptyCache();
  }
};

CUDABackend *cuda_backend() {
  static CUDABackend b;
  return &b;
}

}  // namespace

TensorBackend &tb() { return *cuda_backend(); }

// ---------------------------------------------------------------------------
// Storage foundation: the pool front end (verbatim from the pre-Tensor
// tensor.cpp) plus the family allocation path.
// ---------------------------------------------------------------------------

Storage alloc_storage(int64_t nbytes, int device_index) {
  Storage s = std::make_shared<StorageImpl>();
  s->nbytes = nbytes;
  s->backend = &tb();
  s->device = device_index < 0 ? Device(DeviceType::CPU)
                               : Device(DeviceType::CUDA, device_index);
  if (nbytes == 0) return s;  // null-data storage; to_aten routes it to empty_strided
  if (device_index < 0) {
    void *p = nullptr;
    if (posix_memalign(&p, 64, static_cast<size_t>(nbytes)) != 0) {
      TORCH_CHECK(false, "draw CPU allocator: posix_memalign failed");
    }
    s->data = p;
    return s;
  }
  {
    const std::scoped_lock lock(bstate().mu);
    pool_lazy_init();
  }
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  const cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index)).stream();
  s->alloc_stream = stream;
  const long before = pool_device_allocs();
  // The pool block rides a heap-held DataPtr whose deleter returns it to the
  // pool's free lists; the Storage's shared_ptr just owns that handle.
  auto *held = new c10::DataPtr(pool_allocate(nbytes));
  s->handle = std::shared_ptr<void>(
      held, [](void *p) { delete static_cast<c10::DataPtr *>(p); });
  s->data = held->get();
  const long after = pool_device_allocs();
  const std::scoped_lock lock(bstate().mu);
  bstate().stats.allocs++;
  bstate().stats.cuda_mallocs = after;
  if (after == before) bstate().stats.cache_hits++;
  return s;
}

void storage_record_stream(const Storage &storage, void *stream) {
  if (!storage || storage->device.is_cpu() || !storage->handle) return;
  const auto s = static_cast<cudaStream_t>(stream);
  if (s == static_cast<cudaStream_t>(storage->alloc_stream)) return;
  const c10::cuda::CUDAStream cuda_stream = c10::cuda::getStreamFromExternal(
      s, static_cast<c10::DeviceIndex>(storage->device.index >= 0 ? storage->device.index : 0));
  draw::cudapool::recordStream(*static_cast<c10::DataPtr *>(storage->handle.get()),
                               cuda_stream);
  storage->foreign_stream_recorded = true;
  const std::scoped_lock lock(bstate().mu);
  bstate().stats.record_stream++;
}

const AllocatorStats &allocator_stats() {
  const std::scoped_lock lock(bstate().mu);
  bstate().stats.cuda_mallocs = pool_device_allocs();
  bstate().stats.fenced_reuse_guards = fenced_reuse_guards();
  return bstate().stats;
}

long fenced_reuse_guards() { return fenced_reuse_guards_counter().load(std::memory_order_relaxed); }

// -- compat: the zero-copy borrows ------------------------------------------

at::Tensor compat::to_aten(const Tensor &t) {
  if (!t.defined()) return {};
  // The view's data pointer already carries the storage offset; the keep-alive
  // holds the whole storage so any offset stays in range. Empty/0-byte tensors
  // route through empty_strided like the storage-based form (from_blob rejects
  // a null data pointer for CUDA targets).
  if (t.numel() == 0 || t.data_ptr() == nullptr) {
    return at::empty_strided(at::IntArrayRef(t.sizes().data(), t.sizes().size()),
                             at::IntArrayRef(t.strides().data(), t.strides().size()),
                             at::TensorOptions().dtype(to_aten_dtype(t.scalar_type()))
                                 .device(to_aten_device(t.device())));
  }
  return at::from_blob(
      t.data_ptr(), at::IntArrayRef(t.sizes().data(), t.sizes().size()),
      at::IntArrayRef(t.strides().data(), t.strides().size()),
      [storage = t.storage()](void *) mutable {},
      at::TensorOptions().dtype(to_aten_dtype(t.scalar_type())).device(to_aten_device(t.device())));
}

at::Tensor compat::to_aten(const Storage &storage, at::IntArrayRef sizes,
                           at::IntArrayRef strides, at::ScalarType dtype) {
  at::Device device = storage->device.is_cuda()
                          ? at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(
                                                      storage->device.index < 0
                                                          ? 0
                                                          : storage->device.index))
                          : at::Device(at::kCPU);
  if (storage->data == nullptr) {
    // from_blob introspects the pointer for CUDA targets and rejects null; a
    // 0-byte empty carries a null DataPtr with no introspection - route the
    // same way (the round-11 note in the pre-Tensor tensor.cpp).
    return at::empty_strided(sizes, strides, at::TensorOptions().dtype(dtype).device(device));
  }
  return at::from_blob(
      storage->data, sizes, strides,
      [storage](void *) mutable {},  // keep-alive: tensor death releases the block
      at::TensorOptions().dtype(dtype).device(device));
}

Tensor compat::from_aten(const at::Tensor &t) {
  if (!t.defined()) return {};
  Storage s = std::make_shared<StorageImpl>();
  s->data = t.data_ptr();
  // The byte span of the view (a strided view may legally extend past
  // numel*itemsize; the deleter holds the whole ATen storage either way).
  const int64_t item = static_cast<int64_t>(t.itemsize());
  int64_t extent = 1;
  for (int64_t i = 0; i < t.dim(); i++) {
    extent += (t.sizes()[i] - 1) * std::abs(t.strides()[i]);
  }
  s->nbytes = extent * item;
  s->device = from_aten_device(t.device());
  s->backend = &tb();
  s->handle = std::shared_ptr<void>(new at::Tensor(t), [](void *p) {
    delete static_cast<at::Tensor *>(p);
  });
  return Tensor::make(std::move(s), t.sizes().vec(), t.strides().vec(),
                      from_aten_dtype(t.scalar_type()));
}

at::Device compat::to_aten_device(Device d) {
  if (d.is_cpu()) return {at::kCPU};
  return {at::kCUDA, static_cast<c10::DeviceIndex>(d.index >= 0 ? d.index : 0)};
}

Device compat::from_aten_device(at::Device d) {
  if (d.type() == at::kCUDA) return {DeviceType::CUDA, d.index()};
  return {DeviceType::CPU, -1};
}

DType compat::from_aten_dtype(at::ScalarType t) {
  switch (t) {
    case at::kByte: return DType::Byte;
    case at::kChar: return DType::Char;
    case at::kInt: return DType::Int;
    case at::kLong: return DType::Long;
    case at::kHalf: return DType::Half;
    case at::kFloat: return DType::Float;
    case at::kDouble: return DType::Double;
    case at::kBool: return DType::Bool;
    case at::kBFloat16: return DType::BFloat16;
    default: throw std::runtime_error("unsupported ATen scalar type");
  }
}

at::ScalarType compat::to_aten_dtype(DType t) {
  switch (t) {
    case DType::Byte: return at::kByte;
    case DType::Char: return at::kChar;
    case DType::Int: return at::kInt;
    case DType::Long: return at::kLong;
    case DType::Half: return at::kHalf;
    case DType::Float: return at::kFloat;
    case DType::Double: return at::kDouble;
    case DType::Bool: return at::kBool;
    case DType::BFloat16: return at::kBFloat16;
  }
  throw std::runtime_error("unreachable dtype");
}

TensorOptions compat::from_aten_options(const at::TensorOptions &o) {
  const at::Device dev =
      o.device_opt().has_value() ? *o.device_opt() : at::Device(at::kCPU);
  return TensorOptions().dtype_(from_aten_dtype(o.dtype().toScalarType()))
      .device_(from_aten_device(dev));
}

void *compat::current_stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

}  // namespace draw
