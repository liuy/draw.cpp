// CUDABackend: the TensorBackend vtable implementation - Tensor's private
// execution detail, invisible to draw_core. Every route is the migrated
// direct-connection family (lt/elt/norm/conv/create/upsample/pool/rng/sdpa/
// reduce/copy) or an own walk; claims cover exactly the production forms and
// the unclaimed shapes throw - there is no ATen fallback left to hand them to.
// The single-pool takeover, the OOM retry and the allocator stats surface moved
// here verbatim from the pre-Tensor tensor.cpp (round-11 state; see
// docs/de-libtorch.md section 18) - with the libtorch link gone, the vendored
// pool IS the process allocator and the dormant-.so cross-drain died with it.
#include <cuda_runtime_api.h>

#include <CUDACachingAllocator.h>  // the vendored draw::cudapool header

#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "conv.h"
#include "copy.h"
#include "create.h"
#include "elt.h"
#include "generator.h"
#include "kernels.h"
#include "kitchen_attn.h"
#include "lt.h"
#include "norm.h"
#include "pool.h"
#include "reduce.h"
#include "rng.h"
#include "cudnn_sdpa.h"
#include "sdpa_flash.h"
#include "sdpa_memeff.h"
#include "upsample.h"

namespace draw {
namespace {

int resolve_index(Device d) {
  if (!d.is_cuda()) return -1;
  return d.index >= 0 ? d.index : c10::cuda::current_device();
}

cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

std::string form_of(const Tensor &t) {
  if (!t.defined()) return "undefined";
  std::string s = std::to_string(t.dim()) + "D[";
  for (int64_t i = 0; i < t.dim(); i++) {
    s += (i ? "x" : "") + std::to_string(t.size(i));
  }
  s += "] " + std::string(t.is_cuda() ? "CUDA" : "CPU");
  return s;
}

/** Binary-op claims want both sides CUDA: a 0-dim CPU operand rides a device
 *  copy (ATen's wrapped-scalar promotion is the same byte move). */
Tensor to_cuda_operand(const Tensor &t, const Tensor &other) {
  if (t.is_cpu() && t.numel() == 1 && other.is_cuda()) {
    return t.to(t.options().device_(other.device()));
  }
  return t;
}

long pool_device_allocs() {
  long total = 0;
  if (!draw::cudapool::get()->initialized()) return total;
  const auto n = c10::cuda::device_count();
  for (c10::DeviceIndex i = 0; i < n; i++) {
    total += draw::cudapool::get()->getDeviceStats(i).num_device_alloc;
  }
  return total;
}

void pool_lazy_init() {
  static bool inited = false;
  if (inited) return;
  draw::cudapool::init(c10::cuda::device_count());
  inited = true;
}

/** The vendored pool's own OOM walk released this pool's cached blocks before
 *  throwing; a retry gives the same call one fresh round of rounding-up the
 *  fragments (the reference's own emptyCache-and-retry behavior). */
c10::DataPtr pool_allocate(int64_t nbytes) {
  try {
    return draw::cudapool::get()->allocate(static_cast<size_t>(nbytes));
  } catch (const c10::OutOfMemoryError &) {
    draw::cudapool::emptyCache();
    return draw::cudapool::get()->allocate(static_cast<size_t>(nbytes));
  }
}

void index_add_rows(Tensor &self, const Tensor &idx, const Tensor &src);
bool norm_strip_layout(const Tensor &x);
Tensor nonzero_impl(const Tensor &x);
Tensor kron_impl(const Tensor &a, const Tensor &b);
Tensor repeat_interleave_impl(const Tensor &x, int64_t repeats, int64_t dim);

struct BackendState {
  std::mutex mu;  // serializes lazy init and the stats counters
  AllocatorStats stats;
};
BackendState &bstate() {
  static BackendState s;
  return s;
}

// The dtype codes draw_ew_* kernels dispatch on (4=f32, 8=bf16, 9=f16; 6=f64).
int ew_code(DType t) {
  switch (t) {
    case DType::Float: return 4;
    case DType::BFloat16: return 8;
    case DType::Half: return 9;
    case DType::Double: return 6;
    default: return -1;
  }
}
// Host bf16 -> f32 (the bit-twiddle; no ATen/c10 dependency).
float host_widen_bf16(uint16_t bits) {
  const uint32_t wide = static_cast<uint32_t>(bits) << 16;
  float v;
  std::memcpy(&v, &wide, 4);
  return v;
}

/** The right-aligned broadcast arm: ATen's TensorIterator walks the expanded
 *  strides, so every output element is the same single op on the same pair of
 *  values - materializing the broadcast operand is a pure gather of unchanged
 *  bytes and bitwise-neutral (the production broadcast forms have tiny
 *  (1,C,1...,1) operands). */
Tensor broadcast_operand(const Tensor &small, const Tensor &big) {
  if (std::getenv("DRAW_BCAST_TRACE") != nullptr) {
    std::fprintf(stderr, "bcast: small");
    for (int64_t v : small.sizes())
      std::fprintf(stderr, " %lld", static_cast<long long>(v));
    std::fprintf(stderr, " big");
    for (int64_t v : big.sizes())
      std::fprintf(stderr, " %lld", static_cast<long long>(v));
    std::fprintf(stderr, "\n");
  }
  return small.expand(big.sizes()).contiguous();
}

bool shapes_equal(const Tensor &a, const Tensor &b) {
  if (a.dim() != b.dim()) return false;
  for (int64_t i = 0; i < a.dim(); i++) {
    if (a.size(i) != b.size(i)) return false;
  }
  return true;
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

  void copy_(Tensor &dst, const Tensor &src) override { copy_into(dst, src); }
  void fill_(Tensor &self, double v) override { fill_copy(self, v); }
  void zero_(Tensor &self) override { zero_copy(self); }

  Tensor to(const Tensor &x, std::optional<Device> device,
            std::optional<DType> dtype) override {
    return to_copy(x, device, dtype);
  }
  Tensor clone(const Tensor &x, std::optional<MemoryFormat> mf) override {
    // clone() ALWAYS materializes (at::Tensor::clone), even for contiguous
    // inputs - delegating to contiguous() would alias the caller's storage and
    // every in-place op downstream would write through the "copy".
    return clone_copy(x, mf);
  }
  double item_double(const Tensor &x) override { return item_as_double(x); }
  int64_t item_int64(const Tensor &x) override { return item_as_int64(x); }
  float item_float(const Tensor &x) override { return item_as_float(x); }

  // -- elementwise ----------------------------------------------------------
  // The fam walks cover dense bf16/fp32/f16 CUDA (their bit-level receipts are
  // ATen's CUDA functors). CPU activations have no production call site (the
  // CPU chains are scalar/add walks, covered in fam's scalar/unary arms).
  Tensor silu(const Tensor &x) override {
    if (!x.is_cpu()) return fam::silu(x);
    throw std::runtime_error("silu: unsupported form (CPU), got " + form_of(x));
  }
  Tensor silu_mul(const Tensor &g, const Tensor &u) override { return fam::silu_mul(g, u); }
  Tensor gelu_erf(const Tensor &x) override {
    if (!x.is_cpu()) return fam::gelu_erf(x);
    throw std::runtime_error("gelu: unsupported form (CPU), got " + form_of(x));
  }
  Tensor gelu_tanh(const Tensor &x) override {
    if (!x.is_cpu()) return fam::gelu_tanh(x);
    // The mask contract's CPU DiT (test_dit_mask's txt projection) is the
    // claimed CPU form; fam::gelu_tanh throws for any other CPU layout.
    return fam::gelu_tanh(x);
  }
  Tensor tanh(const Tensor &x) override {
    if (!x.is_cpu()) return fam::tanh(x);
    throw std::runtime_error("tanh: unsupported form (CPU), got " + form_of(x));
  }
  Tensor cos(const Tensor &x) override { return fam::unary(x, fam::UOp::Cos); }
  Tensor sin(const Tensor &x) override { return fam::unary(x, fam::UOp::Sin); }
  Tensor exp(const Tensor &x) override { return fam::unary(x, fam::UOp::Exp); }
  Tensor sqrt(const Tensor &x) override { return fam::unary(x, fam::UOp::Sqrt); }
  Tensor rsqrt(const Tensor &x) override { return fam::unary(x, fam::UOp::Rsqrt); }
  Tensor abs(const Tensor &x) override { return fam::unary(x, fam::UOp::Abs); }
  Tensor neg(const Tensor &x) override { return fam::unary(x, fam::UOp::Neg); }
  Tensor round(const Tensor &x) override { return fam::unary(x, fam::UOp::Round); }
  Tensor floor(const Tensor &x) override { return fam::unary(x, fam::UOp::Floor); }
  Tensor pow_tt(const Tensor &base, const Tensor &e) override {
    if (base.is_cuda() && e.is_cuda() && base.is_contiguous() && e.is_contiguous() &&
        base.numel() == 1 && base.scalar_type() == DType::Float &&
        e.scalar_type() == DType::Float) {
      // The scalar-base pow rides the kernel's base argument - fetch the 0-dim
      // value host-side first (a device pointer cannot be read here).
      const float bv = item_as_float(base);
      Tensor out = this->empty(e.sizes(), e.scalar_type(), e.device(), std::nullopt);
      draw_ew_scalar(e.const_data_ptr(), out.data_ptr(), e.numel(), bv, 10, 4, stream());
      return out;
    }
    // The CPU fp32 form (the rope-table probes build the exponent on CPU):
    // one powf per element, bitwise the ATen CPU walk.
    if (base.is_cpu() && e.is_cpu() && base.numel() == 1 &&
        e.is_contiguous() && base.scalar_type() == DType::Float &&
        e.scalar_type() == DType::Float) {
      const float bv = item_as_float(base);
      Tensor out = this->empty(e.sizes(), e.scalar_type(), e.device(), std::nullopt);
      const float *ep = e.const_data_ptr<float>();
      float *op = out.data_ptr<float>();
      for (int64_t i = 0; i < e.numel(); i++) op[i] = ::powf(bv, ep[i]);
      return out;
    }
    throw std::runtime_error("pow(tensor, tensor): unsupported form (claimed: fp32 CUDA 0-dim)");
  }
  Tensor pow_st(double base, const Tensor &e) override {
    // The rope table's theta^scale: production keeps this a per-element powf
    // walk; CUDA rides the same formula through the generic scalar kernel.
    if (e.is_cuda() && e.is_contiguous() &&
        (e.scalar_type() == DType::Float || e.scalar_type() == DType::Double)) {
      Tensor out = this->empty(e.sizes(), e.scalar_type(), e.device(), std::nullopt);
      draw_ew_scalar(e.const_data_ptr(), out.data_ptr(), e.numel(), base, 10,
                     e.scalar_type() == DType::Double ? 6 : 4, stream());
      return out;
    }
    if (e.is_cpu() && e.is_contiguous() && e.scalar_type() == DType::Float) {
      // The rope table's CPU arm (inv_freq is built on CPU and moved up; the
      // fp64 linspace feeds a fp32 powf per element). at::pow(Scalar, Tensor)
      // is base ** exponent: powf(base, in[i]) - the swapped order underflows
      // every table entry to zero (exponent^base at 1e-124) and poisons the
      // whole rope chain with NaNs.
      Tensor out = this->empty(e.sizes(), e.scalar_type(), e.device(), std::nullopt);
      const float *in = e.const_data_ptr<float>();
      float *outp = out.data_ptr<float>();
      const float bf = static_cast<float>(base);
      for (int64_t i = 0; i < e.numel(); i++) outp[i] = ::powf(bf, in[i]);
      return out;
    }
    if (e.is_cpu() && e.is_contiguous() && e.scalar_type() == DType::Double) {
      // The rope_pos/embed_nd tables' fp64 form: std::pow in double - ATen's
      // CPU double pow is std::pow, bitwise.
      Tensor out = this->empty(e.sizes(), e.scalar_type(), e.device(), std::nullopt);
      const double *in = e.const_data_ptr<double>();
      double *outp = out.data_ptr<double>();
      for (int64_t i = 0; i < e.numel(); i++) outp[i] = std::pow(base, in[i]);
      return out;
    }
    throw std::runtime_error("pow(scalar, tensor): unsupported form (claimed: fp32/f64 CUDA)");
  }
  Tensor add(const Tensor &a, const Tensor &b) override {
    // ATen's result_type(float, X) = float for the narrower X: the ViT
    // pos-embed corner adds a float raster to an int grid raster, the vision
    // rope adds fp32 tables to bf16 rasters - the non-float operand widens
    // exactly (ints and bf16/half all widen losslessly) and the add runs in
    // fp32.
    if (a.is_cuda() && b.is_cuda() && a.scalar_type() != b.scalar_type() &&
        (a.scalar_type() == DType::Float || b.scalar_type() == DType::Float)) {
      if (a.scalar_type() == DType::Float) return add(a, b.to(DType::Float));
      return add(a.to(DType::Float), b);
    }
    if (a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous() &&
        a.scalar_type() == b.scalar_type() &&
        (a.numel() == b.numel() || b.numel() == 1)) {
      return fam::add(a, b);
    }
    // The strided broadcast (the flux3 pe's (2,1,3072) slices against the
    // (2,4096,3072) hidden): fam::add materializes both sides to the common
    // broadcast shape - adds are exact, the staged walk is bitwise ATen.
    if (a.is_cuda() && b.is_cuda() && a.scalar_type() == b.scalar_type() &&
        a.numel() > 0 && b.numel() > 0) {
      return fam::add(a, b);
    }
    // The CPU fp32 form (the sampler's CPU probes): one IEEE add per
    // element, exact in any walk order, so the host loop is bitwise the ATen
    // CPU walk.
    if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Float &&
        b.scalar_type() == DType::Float && a.numel() > 0 && b.numel() > 0) {
      Tensor ac = a.is_contiguous() ? a : a.contiguous();
      Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
      const auto shape = ac.numel() == bc2.numel() ? std::nullopt : fam::bcast_shape(ac, bc2);
      Tensor aa = ac, bb = bc2;
      if (shape.has_value()) {
        aa = fam::bcast_materialize(ac, *shape);
        bb = fam::bcast_materialize(bc2, *shape);
      }
      Tensor out = create_empty(aa.sizes(), DType::Float, kCPU);
      const float *ap = aa.const_data_ptr<float>();
      const float *bp = bb.const_data_ptr<float>();
      float *op = out.data_ptr<float>();
      const int64_t db = bb.numel();
      for (int64_t i = 0; i < aa.numel(); i++) op[i] = ap[i] + bp[db == 1 ? 0 : i];
      return out;
    }
    // The general broadcast (the conv bias's (1,C,1,1) form and the vision
    // rope's (1,1,ms,1) partial forms): fam::add materializes both operands
    // to the common broadcast shape - elementwise adds are exact, so the
    // staged walk is bitwise the ATen TensorIterator broadcast.
    if (a.is_cuda() && b.is_cuda()) {
      // The family walk stages strided operands and materializes broadcast
      // sides itself - the early contiguity gate here rejected the flux3
      // embedding's transposed views.
      return fam::add(a, b);
    }
    throw std::runtime_error("add: unsupported form, got " + form_of(a) + " + " + form_of(b) +
                             " (a_cont " + std::to_string(a.is_contiguous()) + " b_cont " +
                             std::to_string(b.is_contiguous()) + " a_dt " +
                             std::to_string(static_cast<int>(a.scalar_type())) + " b_dt " +
                             std::to_string(static_cast<int>(b.scalar_type())) + ")");
  }
  Tensor add_s(const Tensor &a, double b) override { return fam::scalar_op(a, b, fam::SOp::Add); }
  Tensor sub(const Tensor &a, const Tensor &b) override {
    if (a.is_cuda() && b.is_cuda()) {
      // The family walk stages strided operands (the flux3 embedding views).
      return fam::sub_t(a, b);
    }
    // The CPU broadcast form (the sampler's CPU probes): one IEEE sub per
    // element, exact in any walk order, so the staged host loop is bitwise
    // the ATen CPU broadcast.
    if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Float &&
        b.scalar_type() == DType::Float && a.numel() > 0 && b.numel() > 0) {
      return fam::sub_t(a, b);
    }
    if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Double &&
        b.scalar_type() == DType::Double && a.numel() > 0 && b.numel() > 0) {
      // The fp64 CPU broadcast: exact double sub per element.
      Tensor aa = a.is_contiguous() ? a : a.contiguous();
      Tensor bb = b.is_contiguous() ? b : b.contiguous();
      // The right-aligned broadcast walk inline (elt.cpp's bcast_shape is
      // fam-internal).
      std::vector<int64_t> common(static_cast<size_t>(std::max(aa.dim(), bb.dim())), 1);
      for (int64_t d = 1; d <= std::max(aa.dim(), bb.dim()); d++) {
        const int64_t sa = d <= aa.dim() ? aa.size(aa.dim() - d) : 1;
        const int64_t sb = d <= bb.dim() ? bb.size(bb.dim() - d) : 1;
        common[static_cast<size_t>(common.size() - static_cast<size_t>(d))] = std::max(sa, sb);
      }
      Tensor out = create_empty(common, DType::Double, aa.device());
      const double *ap = aa.const_data_ptr<double>();
      const double *bp = bb.const_data_ptr<double>();
      double *op = out.data_ptr<double>();
      int64_t n = 1;
      for (int64_t v : common) n *= v;
      for (int64_t i = 0; i < n; i++) {
        const int64_t ia = aa.numel() == 1 ? 0 : (i % aa.numel());
        const int64_t ib = bb.numel() == 1 ? 0 : (i % bb.numel());
        op[i] = ap[ia] - bp[ib];
      }
      return out;
    }
    throw std::runtime_error("sub: unsupported form, got " + form_of(a) + " - " + form_of(b));
  }
  Tensor sub_s(const Tensor &a, double b) override {
    return fam::scalar_op(a, b, fam::SOp::Sub);
  }
  Tensor rsub_s(const Tensor &a, double b) override {
    return fam::scalar_op(a, b, fam::SOp::Rsub);
  }
  Tensor mul(const Tensor &a, const Tensor &b) override {
    const Tensor ca = to_cuda_operand(a, b), cb = to_cuda_operand(b, a);
    if (ca.is_cuda() && cb.is_cuda() && ca.is_contiguous() && cb.is_contiguous() &&
        ca.scalar_type() == cb.scalar_type() &&
        (ca.numel() == cb.numel() || cb.numel() == 1)) {
      return fam::mul_t(ca, cb);
    }
    // The 0-D CUDA operand (sample_lcm's sigma_table[0] * latent broadcasts):
    // mul is commutative bitwise in IEEE, so the 1-element operand swaps into
    // the broadcast slot the binary kernel already takes.
    if (ca.is_cuda() && cb.is_cuda() && ca.is_contiguous() && cb.is_contiguous() &&
        ca.scalar_type() == cb.scalar_type() && ca.numel() == 1 && cb.numel() > 1) {
      return fam::mul_t(cb, ca);
    }
    // result_type(bfloat16, float) = float: the vision rope's fp32 tables
    // multiply the bf16 hidden rasters - the bf16 side widens exactly and the
    // mul runs in fp32, bitwise the ATen promotion.
    if (ca.is_cuda() && cb.is_cuda() &&
        ((ca.scalar_type() == DType::Float && cb.scalar_type() == DType::BFloat16) ||
         (ca.scalar_type() == DType::BFloat16 && cb.scalar_type() == DType::Float))) {
      if (ca.scalar_type() == DType::Float) return mul(ca, cb.to(DType::Float));
      return mul(ca.to(DType::Float), cb);
    }
    // The broadcast forms (the (1,C,1...,1) VAE-norm gammas, the pos-embed
    // interpolation's diagonal (B,1,T,H) strided views, the transposed q
    // raster against its diagonal, and the rope omega's fp32*fp64 promotion):
    // fam::mul_t materializes strided operands and both sides of the broadcast
    // to a contiguous common shape, upcasting fp32/fp64 pairs exactly - the
    // staged walk is bitwise the ATen TensorIterator broadcast.
    if (ca.is_cuda() && cb.is_cuda() &&
        (ca.scalar_type() == cb.scalar_type() ||
         (ca.scalar_type() == DType::Float && cb.scalar_type() == DType::Double) ||
         (ca.scalar_type() == DType::Double && cb.scalar_type() == DType::Float)) &&
        ca.numel() > 0 && cb.numel() > 0) {
      return fam::mul_t(ca, cb);
    }
    // The rope table's CPU mixed pair (embed_nd's fp32 positions * fp64 omega):
    // ATen's TensorIterator promotes to a common double walk, which
    // fam::mul_t's fp64 host loop reproduces - the fp32 host loop below can't
    // carry the promotion.
    if (a.is_cpu() && b.is_cpu() && a.numel() > 0 && b.numel() > 0 &&
        ((a.scalar_type() == DType::Float && b.scalar_type() == DType::Double) ||
         (a.scalar_type() == DType::Double && b.scalar_type() == DType::Float))) {
      return fam::mul_t(a, b);
    }
    // The CPU broadcast (the tiled decode's ps * mask feather weighting): one
    // IEEE mul per element, exact in any walk order, so the host loop is
    // bitwise the ATen CPU broadcast.
    if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Float &&
        b.scalar_type() == DType::Float && a.numel() > 0 && b.numel() > 0) {
      Tensor ac = a.is_contiguous() ? a : a.contiguous();
      Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
      const auto shape = ac.numel() == bc2.numel() ? std::nullopt : fam::bcast_shape(ac, bc2);
      Tensor aa = ac, bb = bc2;
      if (shape.has_value()) {
        aa = fam::bcast_materialize(ac, *shape);
        bb = fam::bcast_materialize(bc2, *shape);
      }
      Tensor out = create_empty(aa.sizes(), DType::Float, kCPU);
      const float *ap = aa.const_data_ptr<float>();
      const float *bp = bb.const_data_ptr<float>();
      float *op = out.data_ptr<float>();
      const int64_t db = bb.numel();
      for (int64_t i = 0; i < aa.numel(); i++) op[i] = ap[i] * bp[db == 1 ? 0 : i];
      return out;
    }
    // The outer-product form: (m,1) * (1,n) - the quant rescale's x_scale *
    // w_scale. Same single multiply per element (draw_mul_outer_f32 is fp32,
    // the only dtype the rescale rides).
    if (ca.is_cuda() && cb.is_cuda() && ca.is_contiguous() && cb.is_contiguous() &&
        ca.scalar_type() == DType::Float && cb.scalar_type() == DType::Float &&
        ca.dim() == 2 && cb.dim() == 2 && ca.size(1) == 1 && cb.size(0) == 1 &&
        ca.numel() > 0 && cb.numel() > 0) {
      Tensor out = this->empty({ca.size(0), cb.size(1)}, DType::Float, ca.device(), std::nullopt);
      draw_mul_outer_f32(ca.const_data_ptr(), cb.const_data_ptr(), out.data_ptr(), ca.size(0),
                         cb.size(1), stream());
      return out;
    }
    throw std::runtime_error("mul: unsupported form, got " + form_of(a) + " * " + form_of(b));
  }
  Tensor mul_s(const Tensor &a, double b) override {
    return fam::scalar_op(a, b, fam::SOp::Mul);
  }
  Tensor div(const Tensor &a, const Tensor &b) override {
    // The family walk carries every claimed form (scalar/same/channel/row
    // broadcasts, CPU arms, and the non-contiguous staging) - the earlier
    // contiguous fast-path gate here rejected the CL3d slice views
    // vae_rms_norm divides.
    return fam::div_t(a, b);
  }
  Tensor div_s(const Tensor &a, double b) override {
    // div.Scalar wraps the scalar into a 0-dim tensor and redispatches
    // (BinaryOps.cpp:888) - true division, never a reciprocal fold.
    return fam::scalar_op(a, b, fam::SOp::Div);
  }
  Tensor rdiv_s(const Tensor &a, double b) override {
    // scalar / tensor: ATen wraps the scalar (0-dim) and runs the broadcast div -
    // a true division whose direction flips (the rope table's 1/omega).
    Tensor out = fam::scalar_op(a, b, fam::SOp::Rdiv);
    return a.dim() == 0 ? out.reshape({}) : out;
  }
  Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2) override {
    return fam::addcmul(self, t1, t2);
  }
  Tensor clamp(const Tensor &x, std::optional<double> lo, std::optional<double> hi) override {
    // The CPU fp32 form (the quant probes): fminf/fmaxf per element - exact.
    if (x.is_cpu() && x.is_contiguous() && x.scalar_type() == DType::Float &&
        x.numel() > 0 && lo.has_value() && hi.has_value()) {
      Tensor out = create_empty(x.sizes(), DType::Float, kCPU);
      const float *xp = x.const_data_ptr<float>();
      float *op = out.data_ptr<float>();
      const float l = static_cast<float>(*lo), h = static_cast<float>(*hi);
      for (int64_t i = 0; i < x.numel(); i++) {
        float v = xp[i];
        v = v < l ? l : v;
        op[i] = v > h ? h : v;
      }
      return out;
    }
    if (lo.has_value()) {
      const double top = hi.has_value() ? *hi : std::numeric_limits<double>::infinity();
      // min(max(x, lo), hi) through the scalar kernel: clamp_min then clamp_max
      // (the ATen two-scalar walk applies the same two min/max rounds).
      Tensor t = fam::scalar_op(x, *lo, fam::SOp::ClampMin);
      if (hi.has_value()) t = fam::scalar_op(t, top, fam::SOp::ClampMax);
      return t;
    }
    if (hi.has_value()) return fam::scalar_op(x, *hi, fam::SOp::ClampMax);
    return x;
  }
  Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi) override {
    return fam::clamp_t(x, lo, hi);
  }
  Tensor clamp_min(const Tensor &x, double lo) override {
    return fam::scalar_op(x, lo, fam::SOp::ClampMin);
  }
  Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b) override {
    // The o1 <|tms|> layout rides fam's dedicated kernel; the boolean-mask to
    // additive-bias conversion rides the dense select (each operand optionally
    // a [1] broadcast of 0-dim scalars). Pure selects - bitwise trivially.
    std::optional<Tensor> claimed;
    try {
      claimed = fam::where(mask, a, b);
    } catch (const std::runtime_error &) {
      // the claim throw means the shape/dtype form isn't ours - the
      // broadcast walk below owns it
      claimed.reset();
    }
    if (claimed) return *claimed;
    // ATen's where: the result broadcasts all three operands - here the mask
    // carries the shape (the convert_boolean_attn_mask scalars are 0-D), so
    // the 0-D/[1] operands materialize to the mask's shape and the dense
    // select runs over the mask's element count. The CPU fp32 same-shape form
    // (the quant probes' eq(0) mask build): the host loop is bitwise ATen.
    if (mask.is_cpu() && mask.is_contiguous() && mask.scalar_type() == DType::Bool &&
        a.is_cpu() && b.is_cpu() && a.scalar_type() == b.scalar_type() &&
        mask.numel() > 0 && a.numel() > 0 && b.numel() > 0) {
      Tensor aa = a.is_contiguous() ? a : a.contiguous();
      Tensor bb = b.is_contiguous() ? b : b.contiguous();
      Tensor out = create_empty(mask.sizes(), a.scalar_type(), kCPU);
      if (a.scalar_type() == DType::Float) {
        const uint8_t *mp = reinterpret_cast<const uint8_t *>(mask.const_data_ptr());
        const float *ap = aa.const_data_ptr<float>();
        const float *bp = bb.const_data_ptr<float>();
        float *op = out.data_ptr<float>();
        const int64_t n = mask.numel();
        const int64_t da = aa.numel(), db = bb.numel();
        for (int64_t i = 0; i < n; i++) {
          op[i] = mp[i] != 0 ? ap[da == 1 ? 0 : i] : bp[db == 1 ? 0 : i];
        }
        return out;
      }
      if (a.scalar_type() == DType::BFloat16) {
        const uint8_t *mp = reinterpret_cast<const uint8_t *>(mask.const_data_ptr());
        const uint16_t *ap = reinterpret_cast<const uint16_t *>(aa.const_data_ptr());
        const uint16_t *bp = reinterpret_cast<const uint16_t *>(bb.const_data_ptr());
        uint16_t *op = reinterpret_cast<uint16_t *>(out.data_ptr());
        const int64_t n = mask.numel();
        const int64_t da = aa.numel(), db = bb.numel();
        for (int64_t i = 0; i < n; i++) {
          op[i] = mp[i] != 0 ? ap[da == 1 ? 0 : i] : bp[db == 1 ? 0 : i];
        }
        return out;
      }
    }
    if (mask.is_cuda() && mask.is_contiguous() && mask.scalar_type() == DType::Bool &&
        a.is_cuda() && b.is_cuda() && a.scalar_type() == b.scalar_type() &&
        a.numel() > 0 && b.numel() > 0 && mask.numel() > 0) {
      Tensor aa = a.numel() == mask.numel() && shapes_equal(a, mask)
                      ? a
                      : broadcast_operand(a, mask);
      Tensor bb = b.numel() == mask.numel() && shapes_equal(b, mask)
                      ? b
                      : broadcast_operand(b, mask);
      Tensor out = this->empty(mask.sizes(), a.scalar_type(), a.device(), std::nullopt);
      draw_where_dense(mask.const_data_ptr(), aa.const_data_ptr(), bb.const_data_ptr(),
                       out.data_ptr(), mask.numel(), mask.numel(), mask.numel(),
                       ew_code(a.scalar_type()), stream());
      return out;
    }
    throw std::runtime_error("where: unsupported form, got " + form_of(mask) + " / " +
                             form_of(a) + " / " + form_of(b));
  }
  Tensor eq_s(const Tensor &x, double v) override {
    return fam::scalar_op(x, v, fam::SOp::Eq);
  }
  // -- in-place (writes go through views onto the self storage) -------------
  void add_(Tensor &self, const Tensor &o) override { fam::add_into(self, o); }
  void add_s_(Tensor &self, double v) override {
    fam::scalar_op_into(self, v, fam::SOp::Add);
  }
  void mul_s_(Tensor &self, double v) override { fam::mul_scalar_into(self, v); }
  void div_s_(Tensor &self, double v) override { fam::div_scalar_into(self, v); }
  void div_t_(Tensor &self, const Tensor &v) override { fam::div_tensor_into(self, v); }
  void round_(Tensor &self) override {
    Tensor r = fam::unary(self, fam::UOp::Round);
    Tensor alias = self;
    copy_into(alias, r);
  }
  void clamp_s_(Tensor &self, double lo, double hi) override {
    Tensor t = fam::scalar_op(self, lo, fam::SOp::ClampMin);
    t = fam::scalar_op(t, hi, fam::SOp::ClampMax);
    Tensor alias = self;
    copy_into(alias, t);
  }
  void addcmul_(Tensor &self, const Tensor &t1, const Tensor &t2) override {
    fam::addcmul_into(self, t1, t2);
  }
  void index_add_(Tensor &self, int64_t dim, const Tensor &idx, const Tensor &src) override {
    // The TE deepstack injection: unique vision rows scatter into the hidden
    // stream along dim 1; one contribution per output element, so any
    // sequential order is exact.
    if (dim != 1) throw std::runtime_error("index_add_: claimed dim 1 only");
    Tensor out = self;
    index_add_rows(out, idx, src);
  }

  // -- reductions ----------------------------------------------------------
  Tensor sum(const Tensor &x) override { return reduce_sum(x); }
  Tensor argmin(const Tensor &x) override { return reduce_argmin(x); }
  Tensor norm_l2(const Tensor &x, int64_t dim, bool keepdim) override {
    if (dim == 1 && keepdim) {
      // Two production layouts: the contiguous backbone frame and the narrowed
      // encoder strip window (rows keep the original H pitch). The reduce
      // machinery takes both - same per-output accumulation over the C values,
      // the only config difference ATen makes is the vectorization gate our
      // kernel mirrors through the row-contiguity check.
      if (x.is_cuda() && x.numel() > 0 && (x.dim() == 5 || x.dim() == 4) &&
          (x.is_contiguous() || norm_strip_layout(x))) {
        return reduce_norm2_channels(x);
      }
      // The channels-last 5-D form (the flux2/wan VAE encode's x.norm(2, 1)):
      // stage contiguous (a byte move) and ride the same backbone walk - the
      // per-output accumulation order depends on the shapes only, so the
      // bits are unchanged.
      if (x.is_cuda() && x.numel() > 0 && x.dim() == 5 &&
          x.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return reduce_norm2_channels(x.contiguous());
      }
      // Any other layout (slice/permute views of CL3d tensors, squeezed
      // frames): staging contiguous is a byte move and each output's
      // accumulation runs over the same dim values in the same order.
      if (x.is_cuda() && x.numel() > 0 && (x.dim() == 5 || x.dim() == 4)) {
        return reduce_norm2_channels(x.contiguous());
      }
    }
    throw std::runtime_error(
        "norm_l2: unsupported form (claimed: norm(2, 1, keepdim) contiguous or narrowed-strip "
        "4/5-D), got " +
        form_of(x));
  }
  Tensor std(const Tensor &x) override { return reduce_std(x); }
  std::pair<Tensor, Tensor> aminmax(const Tensor &x, int64_t dim, bool keepdim) override {
    // The CPU form (the quant probes build the scales host-side): min/max are
    // exact and order-free, so the host loop is bitwise the ATen walk.
    if (dim == -1 && keepdim && x.is_cpu() && x.numel() > 0 &&
        (x.scalar_type() == DType::Float || x.scalar_type() == DType::BFloat16)) {
      Tensor xc = x.is_contiguous() ? x : x.contiguous();
      (void)xc;
      const int64_t m = xc.size(-1);
      int64_t rows = 1;
      for (int64_t i = 0; i < xc.dim() - 1; i++) rows *= xc.size(i);
      std::vector<int64_t> out_sizes = xc.sizes().vec();
      out_sizes.back() = 1;
      Tensor mn = draw::create_empty(IntArrayRef(out_sizes), DType::Float, kCPU);
      Tensor mx = draw::create_empty(IntArrayRef(out_sizes), DType::Float, kCPU);
      float *mnp = mn.data_ptr<float>();
      float *mxp = mx.data_ptr<float>();
      for (int64_t r = 0; r < rows; r++) {
        float lo = 0.0f, hi = 0.0f;
        if (xc.scalar_type() == DType::Float) {
          const float *p = xc.const_data_ptr<float>() + r * m;
          lo = hi = p[0];
          for (int64_t j = 1; j < m; j++) {
            if (p[j] < lo) lo = p[j];
            if (p[j] > hi) hi = p[j];
          }
        } else {
          const uint16_t *p = reinterpret_cast<const uint16_t *>(xc.const_data_ptr()) + r * m;
          lo = hi = host_widen_bf16(p[0]);
          for (int64_t j = 1; j < m; j++) {
            const float v = host_widen_bf16(p[j]);
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
        mnp[r] = lo;
        mxp[r] = hi;
      }
      return {mn, mx};
    }
    if (dim == -1 && keepdim && x.is_contiguous() && x.numel() > 0 &&
        (x.scalar_type() == DType::Float || x.scalar_type() == DType::BFloat16)) {
      return reduce_aminmax_lastdim(x);
    }
    throw std::runtime_error(
        "aminmax: unsupported form (claimed: {dim=-1, keepdim} fp32/bf16 contiguous), got " +
        form_of(x));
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
    return create_cat(tensors, dim);
  }
  Tensor stack(const std::vector<Tensor> &tensors, int64_t dim) override {
    return create_stack(tensors, dim);
  }
  Tensor arange(double start, double end, double step, std::optional<double> end_only,
                DType dtype, Device device) override {
    // The vtable carries doubles; the CScalar integrality the CPU fp32 claim
    // gates on is recovered from the values (an integral double walks the same
    // bits through ATen's double-precision CPU kernel, so the promotion is
    // value-neutral).
    const auto scalar_of = [](double v) {
      return v == std::floor(v) && std::abs(v) < 9.0e15 ? CScalar(static_cast<int64_t>(v))
                                                        : CScalar(v);
    };
    if (end_only.has_value()) {
      return create_arange(scalar_of(end), dtype, device);
    }
    if (step == 1.0) {
      return create_arange(scalar_of(start), scalar_of(end), dtype, device);
    }
    return create_arange(scalar_of(start), scalar_of(end), scalar_of(step), dtype, device);
  }
  Tensor linspace(const Tensor &start, const Tensor &end, int64_t steps, DType dtype,
                  Device device) override {
    return create_linspace(start, end, steps, dtype, device);
  }
  Tensor linspace_ss(double start, double end, int64_t steps, DType dtype,
                     Device device) override {
    return create_linspace(CScalar(start), CScalar(end), steps, dtype, device);
  }
  Tensor full(const IntArrayRef &sizes, double v, DType dtype, Device device) override {
    return create_full(sizes, v, dtype, device);
  }
  Tensor tril(const Tensor &x, int64_t diag) override { return create_tril(x, diag); }
  Tensor triu(const Tensor &x, int64_t diag) override { return create_triu(x, diag); }
  Tensor index_select(const Tensor &x, int64_t dim, const Tensor &idx) override {
    return create_index_select(x, dim, idx);
  }
  Tensor embedding(const Tensor &weight, const Tensor &idx) override {
    return create_embedding(weight, idx);
  }
  Tensor constant_pad_nd(const Tensor &x, const IntArrayRef &pad, double v) override {
    return create_pad(x, pad, v);
  }
  Tensor nonzero(const Tensor &x) override { return nonzero_impl(x); }
  Tensor kron(const Tensor &a, const Tensor &b) override { return kron_impl(a, b); }
  Tensor repeat_interleave(const Tensor &x, int64_t repeats, int64_t dim) override {
    return repeat_interleave_impl(x, repeats, dim);
  }
  Tensor repeat(const Tensor &x, const IntArrayRef &sizes) override {
    return repeat_tile(x, sizes);
  }

  // -- GEMM family ---------------------------------------------------------
  Tensor linear(const Tensor &x, const Tensor &w, const Tensor &bias) override {
    return lt_linear(x, w, bias);
  }
  Tensor matmul(const Tensor &a, const Tensor &b) override {
    // The CPU bf16 form (the quant probes): the host fallback GEMM.
    if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::BFloat16 &&
        b.scalar_type() == DType::BFloat16 && a.is_contiguous() && b.is_contiguous() &&
        a.size(-1) == b.size(0) && a.numel() > 0 && b.numel() > 0) {
      return mm_cpu_bf16(a, b);
    }
    return lt_matmul(a, b);
  }
  // The CPU bf16 matmul (the quant probes run rotate_act/quant_rowwise
  // host-side): ATen's CPU fallback accumulates fp32 over k ascending and
  // rounds once to bf16 on the store.
  Tensor mm_cpu_bf16(const Tensor &a, const Tensor &b) {
    const int64_t m = a.numel() / a.size(-1), k = a.size(-1), n = b.size(-1);
    Tensor out = draw::create_empty({m, n}, DType::BFloat16, kCPU);
    const uint16_t *ap = reinterpret_cast<const uint16_t *>(a.contiguous().const_data_ptr());
    const uint16_t *bp = reinterpret_cast<const uint16_t *>(b.contiguous().const_data_ptr());
    uint16_t *op = reinterpret_cast<uint16_t *>(out.data_ptr());
    auto widen = [](uint16_t bits) {
      const uint32_t wide = static_cast<uint32_t>(bits) << 16;
      float v;
      std::memcpy(&v, &wide, 4);
      return v;
    };
    for (int64_t i = 0; i < m; i++) {
      for (int64_t j = 0; j < n; j++) {
        float acc = 0.0f;
        for (int64_t kk = 0; kk < k; kk++) {
          acc += widen(ap[i * k + kk]) * widen(bp[kk * n + j]);
        }
        op[i * n + j] = host_f32_to_bf16(acc);
      }
    }
    return out;
  }

  // -- norm family ---------------------------------------------------------
  Tensor rms_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight,
                  double eps) override {
    return norm_rms_norm(x, shape, weight, eps);
  }
  Tensor layer_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight,
                    const Tensor &bias, double eps) override {
    return norm_layer_norm(x, shape, weight, bias, eps);
  }
  Tensor group_norm(const Tensor &x, int64_t groups, const Tensor &weight, const Tensor &bias,
                    double eps) override {
    return norm_group_norm(x, groups, weight, bias, eps);
  }
  Tensor batch_norm_eval(const Tensor &x, const Tensor &mean, const Tensor &var,
                         double eps) override {
    return norm_batch_norm_eval(x, mean, var, eps);
  }

  // -- upsample / pool / rng ----------------------------------------------
  Tensor up_nearest_exact2d(const Tensor &x, const IntArrayRef &out_size) override {
    return famups::up_nearest_exact2d(x, out_size);
  }
  Tensor up_nearest2d(const Tensor &x, const IntArrayRef &out_size) override {
    return famups::up_nearest2d(x, out_size);
  }
  Tensor up_bilinear2d(const Tensor &x, const IntArrayRef &out_size) override {
    return famups::up_bilinear2d(x, out_size);
  }
  Tensor up_bicubic2d_identity(const Tensor &x, const IntArrayRef &out_size) override {
    return famups::up_bicubic2d_identity(x, out_size);
  }
  Tensor up_lanczos2d_aa(const Tensor &x, const IntArrayRef &out_size) override {
    return famups::up_lanczos2d_aa(x, out_size);
  }
  Tensor pool_adaptive_avg2d(const Tensor &x, const IntArrayRef &out_size) override {
    return fampool::pool_adaptive_avg2d(x, out_size);
  }
  Tensor pool_avg2d(const Tensor &x, const IntArrayRef &kernel, const IntArrayRef &stride) override {
    return fampool::pool_avg2d(x, kernel, stride);
  }
  void manual_seed(uint64_t seed) override { manual_seed_all(seed); }
  Tensor randn_cpu(const IntArrayRef &shape) override {
    return ::draw::rng_randn_cpu(shape);
  }
  Tensor randn_cuda(const IntArrayRef &shape, void *generator, Device device) override {
    return ::draw::rng_randn_cuda(shape, generator, device);
  }
  void *make_cuda_generator(int device_index) override {
    // A fresh state (own seed/offset pair), not a shared default - the o1 noise
    // generator seeds it before first use.
    return new CUDAGenerator(device_index);
  }
  void seed_generator(void *generator, uint64_t seed) override {
    static_cast<CUDAGenerator *>(generator)->set_current_seed(seed);
  }

  // -- fused-kernel hosts --------------------------------------------------
  std::pair<Tensor, Tensor> rms_rope(const Tensor &q, const Tensor &k, const Tensor &pe,
                                     const Tensor &q_scale, const Tensor &k_scale,
                                     double eps) override;
  Tensor adaln(const Tensor &x, const Tensor &scale, const Tensor &shift,
               double eps) override;

  // -- streams / pool ------------------------------------------------------
  void *current_stream() override { return c10::cuda::getCurrentCUDAStream().stream(); }
  void record_stream(const Tensor &x, void *stream) override {
    if (x.storage()) storage_record_stream(x.storage(), stream);
  }
  void empty_cache() override { draw::cudapool::emptyCache(); }
};

CUDABackend *cuda_backend() {
  static CUDABackend b;
  return &b;
}

void index_add_rows(Tensor &self, const Tensor &idx, const Tensor &src) {
  const int64_t hidden = self.size(2);
  if (self.dim() != 3 || self.size(0) != 1 || idx.dim() != 1 || src.numel() != idx.numel() * hidden ||
      self.scalar_type() != DType::Float || !self.is_contiguous() || !src.is_contiguous() ||
      !idx.is_contiguous()) {
    throw std::runtime_error("index_add_: unsupported form (claimed: [1,S,H] fp32 CUDA rows)");
  }
  draw_index_add_rows(self.data_ptr(), idx.const_data_ptr(), src.const_data_ptr(),
                      idx.numel(), hidden, stream());
}

// -- nonzero: the ATen walk's own CUDA form ----------------------------------
// nonzero is ATen's documented synchronization point: the output SIZE depends
// on the VALUES, so the count crosses D2H before the output can be allocated.
// The output VALUES are the row-major linear indices of the non-zeros, which
// makes the compaction an order-stable select - cub's DeviceSelect rides a
// deterministic scan, the same property thrust::copy_if (ATen's nonzero_cuda
// walk) relies on. Claim: 1-D contiguous bool on either device (both te.cpp
// call sites are bool masks); anything else throws with the shape.
Tensor nonzero_impl(const Tensor &x) {
  if (x.dim() != 1 || !x.is_contiguous() || x.scalar_type() != DType::Bool) {
    throw std::runtime_error("nonzero: unsupported form (claimed: 1-D contiguous bool), got " +
                             form_of(x));
  }
  const int64_t n = x.numel();
  if (!x.is_cuda()) {
    std::vector<int64_t> idx;
    idx.reserve(static_cast<size_t>(n));
    const uint8_t *xp = x.const_data_ptr<uint8_t>();
    for (int64_t i = 0; i < n; i++) {
      if (xp[i]) idx.push_back(i);
    }
    Tensor out = empty({static_cast<int64_t>(idx.size()), 1},
                       TensorOptions().dtype_(DType::Long).device_(kCPU));
    std::ranges::copy(idx, out.data_ptr<int64_t>());
    return out;
  }
  // One select into an n-slot scratch, one D2H sync for the count (the
  // data-dependent size step ATen also pays), then the shaped output rides a
  // same-stream D2D copy of exactly the selected prefix.
  Tensor scratch = empty({std::max<int64_t>(n, 1)}, TensorOptions().dtype_(DType::Long).device_(x.device()));
  Tensor count_t = empty({1}, TensorOptions().dtype_(DType::Long).device_(x.device()));
  const size_t temp_bytes = draw_nonzero_temp_bytes(n, stream());
  Tensor temp = empty({static_cast<int64_t>(std::max<size_t>(temp_bytes, 1))},
                      TensorOptions().dtype_(DType::Byte).device_(x.device()));
  draw_nonzero_flags_to_indices(x.const_data_ptr(), scratch.data_ptr(), count_t.data_ptr(), n,
                                temp.data_ptr(), temp_bytes, stream());
  // The count crosses D2H into a HOST staging slot: count_t lives on the
  // device, and reading it through const_data_ptr on the host would
  // dereference video memory (the bus error this walk originally hit).
  int64_t host_count = 0;
  cudaMemcpyAsync(&host_count, count_t.data_ptr<int64_t>(), sizeof(int64_t),
                  cudaMemcpyDeviceToHost, stream());
  cudaStreamSynchronize(stream());
  const int64_t count = host_count;
  Tensor out = empty({count, 1}, TensorOptions().dtype_(DType::Long).device_(x.device()));
  if (count > 0) {
    cudaMemcpyAsync(out.data_ptr<int64_t>(), scratch.const_data_ptr<int64_t>(),
                    static_cast<size_t>(count) * sizeof(int64_t), cudaMemcpyDeviceToDevice,
                    stream());
  }
  return out;
}

// kron on the tiny CPU fp32 Hadamard build: each output element is exactly one
// input element (pure placement), so any loop order is bitwise the ATen walk.
Tensor kron_impl(const Tensor &a, const Tensor &b) {
  if (!a.is_cpu() || !b.is_cpu() || a.dim() != 2 || b.dim() != 2 ||
      a.scalar_type() != DType::Float || b.scalar_type() != DType::Float) {
    throw std::runtime_error("kron: unsupported form (claimed: CPU fp32 2-D)");
  }
  const int64_t ar = a.size(0), ac = a.size(1), br = b.size(0), bc = b.size(1);
  Tensor out = empty({ar * br, ac * bc}, TensorOptions().dtype_(DType::Float).device_(kCPU));
  const float *ap = a.const_data_ptr<float>();
  const float *bp = b.const_data_ptr<float>();
  float *op = out.data_ptr<float>();
  for (int64_t i = 0; i < ar; i++) {
    for (int64_t j = 0; j < ac; j++) {
      for (int64_t bi = 0; bi < br; bi++) {
        for (int64_t bj = 0; bj < bc; bj++) {
          op[(i * br + bi) * (ac * bc) + j * bc + bj] = ap[i * ac + j] * bp[bi * bc + bj];
        }
      }
    }
  }
  return out;
}

// repeat_interleave over one dim with a uniform repeat: ATen's walk gathers
// each source element `repeats` times in row-major order - a pure byte move.
Tensor repeat_interleave_impl(const Tensor &x_in, int64_t repeats, int64_t dim) {
  // The CL3d VAE tensors ride slice/permute views: contiguous() is a pure
  // byte move and the per-dim repeat gather is stride-free in value.
  const Tensor x = x_in.is_contiguous() ? x_in : x_in.contiguous();
  if (repeats < 0 || dim < 0 || dim >= x.dim() || x.numel() == 0) {
    throw std::runtime_error("repeat_interleave: unsupported form");
  }
  std::vector<int64_t> out_sizes = x.sizes().vec();
  out_sizes[static_cast<size_t>(dim)] *= repeats;
  Tensor out = empty(IntArrayRef(out_sizes), TensorOptions().dtype_(x.scalar_type()).device_(x.device()));
  // Per-dim gather: each output element is one source element, repeated along
  // `dim` - a pure byte move, so the loop order carries no bits. CUDA rows go
  // through the one-warp-per-row kernel (the per-row cudaMemcpyAsync loop
  // issued 187k API submissions per qwen decode); each row is the same byte
  // count the host loop would move.
  int64_t inner = 1;
  for (int64_t d = dim + 1; d < x.dim(); d++) inner *= x.size(d);
  const int64_t src_d = x.size(dim);
  const int64_t outer_n = x.numel() / (src_d * inner);
  const int64_t eb = static_cast<int64_t>(element_size(x.scalar_type()));
  char *dst = static_cast<char *>(out.data_ptr());
  if (x.is_cuda()) {
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    draw_repeat_interleave_rows(x.const_data_ptr(), dst, inner * eb, src_d, repeats,
                                outer_n * src_d * repeats, stream);
    return out;
  }
  const char *src = static_cast<const char *>(x.const_data_ptr());
  for (int64_t o = 0; o < outer_n; o++) {
    for (int64_t i = 0; i < src_d; i++) {
      for (int64_t r = 0; r < repeats; r++) {
        const size_t bytes = static_cast<size_t>(inner * eb);
        std::memcpy(dst + ((o * src_d * repeats + i * repeats + r) * inner) * eb,
                    src + ((o * src_d + i) * inner) * eb, bytes);
      }
    }
  }
  return out;
}

// -- the fused-kernel hosts (the ops.cpp compositions, draw-native) ----------

std::pair<Tensor, Tensor> CUDABackend::rms_rope(const Tensor &q, const Tensor &k,
                                                const Tensor &pe, const Tensor &q_scale,
                                                const Tensor &k_scale, double eps) {
  // eager/rope.py:110-118. F.rms_norm runs on x in its own dtype (fp32
  // accumulation inside the kernel, bf16 result), and only the rope step
  // upcasts to the fp32 frequency table. The DiT feeds the packed-qkv chunk
  // views (token stride 3*heads*128) here, so the fused path must take strided
  // rows too.
  const bool fast = q.is_cuda() && pe.is_contiguous() && q_scale.is_contiguous() &&
                    k_scale.is_contiguous() && q.scalar_type() == DType::BFloat16 &&
                    k.scalar_type() == DType::BFloat16 &&
                    q_scale.scalar_type() == DType::BFloat16 &&
                    k_scale.scalar_type() == DType::BFloat16 &&
                    pe.scalar_type() == DType::Float && pe.dim() == 6 && pe.size(0) == 1 &&
                    pe.size(2) == 1 && pe.size(4) == 2 && pe.size(5) == 2 && q.dim() == 4 &&
                    q.size(0) == 1 && k.size(0) == 1 && shapes_equal(q, k) &&
                    q.strides() == k.strides() && q.size(3) == 128 && q.stride(3) == 1 &&
                    q.stride(2) == 128 && q.stride(1) >= q.size(2) * 128 &&
                    (q.stride(1) & 3) == 0 && pe.size(1) == q.size(1) &&
                    pe.size(3) == q.size(3) / 2;
  if (fast) {
    // One kernel replaces both rms_norms and the rotation: the ATen rms_norm
    // reduction (whose order is part of the value) runs in-register per warp,
    // so the fused values are bitwise the ATen chain with a single memory pass.
    Tensor q_out = create_empty(q.sizes(), q.scalar_type(), q.device());
    Tensor k_out = create_empty(k.sizes(), k.scalar_type(), k.device());
    draw_rms_rope_fused(q.const_data_ptr(), k.const_data_ptr(), pe.const_data_ptr(),
                        q_scale.const_data_ptr(), k_scale.const_data_ptr(), q_out.data_ptr(),
                        k_out.data_ptr(), q.size(1) * q.size(2), q.size(2), q.stride(1),
                        static_cast<float>(eps), stream());
    return {q_out, k_out};
  }
  const Tensor q_norm =
      norm_rms_norm(q, IntArrayRef(std::vector<int64_t>{q.size(-1)}), q_scale.to(q.scalar_type()),
                    eps);
  const Tensor k_norm =
      norm_rms_norm(k, IntArrayRef(std::vector<int64_t>{k.size(-1)}), k_scale.to(k.scalar_type()),
                    eps);
  return {apply_rope1(q_norm, pe), apply_rope1(k_norm, pe)};
}

Tensor CUDABackend::adaln(const Tensor &x, const Tensor &scale, const Tensor &shift,
                          double eps) {
  // eager/adaln.py:7-10: `1 + scale` - the zero-centered modulation's
  // scale-side ADD. (An rsub(1.0) here computes 1 - scale, the wrong sign -
  // the whole modulation chain garbles.)
  Tensor s2 = add_s(scale, 1.0);
  const int64_t d = x.size(-1);
  // The fused kernel is the ATen vectorized layer_norm geometry for 4096-wide
  // rows (the DiT's hidden size); other widths keep the norm + affine walk,
  // whose affine half the affine_add kernel already folds bitwise.
  if (x.is_cuda() && x.is_contiguous() && s2.is_contiguous() && shift.is_contiguous() &&
      x.scalar_type() == DType::BFloat16 && s2.scalar_type() == DType::BFloat16 &&
      shift.scalar_type() == DType::BFloat16 && d == 4096) {
    Tensor out = create_empty_like(x);
    draw_adaln_fused(x.const_data_ptr(), s2.const_data_ptr(), shift.const_data_ptr(),
                     out.data_ptr(), x.numel() / d, static_cast<float>(eps), stream());
    return out;
  }
  Tensor ln = norm_layer_norm(x, IntArrayRef(std::vector<int64_t>{d}), Tensor(), Tensor(), eps);
  // The mul and the add are two separately rounded ATen ops; one kernel keeps
  // that exact value sequence without the two intermediate full-tensor writes.
  if (ln.is_cuda() && ln.is_contiguous() && s2.is_contiguous() && shift.is_contiguous() &&
      ln.scalar_type() == DType::BFloat16 && s2.scalar_type() == DType::BFloat16 &&
      shift.scalar_type() == DType::BFloat16) {
    Tensor out = create_empty_like(ln);
    draw_affine_add(ln.const_data_ptr(), s2.const_data_ptr(), shift.const_data_ptr(),
                    out.data_ptr(), ln.numel(), d, stream());
    return out;
  }
  return ln.mul(s2).add(shift);
}

// The norm(2, 1, keepdim) narrowed-strip form: rows keep the original H pitch
// (narrow on dim 3 of a contiguous 5-D frame), so the reduction per output
// element walks the same C values with a larger row stride.
bool norm_strip_layout(const Tensor &x) {
  if (x.dim() != 5) return false;
  const int64_t w = x.size(4), hw = x.size(3) * w, thw = x.size(2) * hw;
  return x.stride(4) == 1 && x.stride(3) == w && x.stride(2) == hw &&
         x.stride(1) % thw == 0 && x.stride(1) / thw >= 1;
}

}  // namespace

// The static-init registration behind tb()'s slot: extracting this object
// (any family reference does) installs the backend before main() runs.
namespace {
const struct BackendRegistration {
  // Static-init may not throw (the checker's rule); abort is what an uncaught
  // static-init throw would end in anyway. register_backend's arg ctor may
  // throw - hence the noexcept marker on this one.
  BackendRegistration() noexcept {
    try {
      draw::register_backend(cuda_backend());
    } catch (...) {
      std::abort();
    }
  }
} g_backend_registration;
}  // namespace

// ---------------------------------------------------------------------------
// Storage foundation: the pool front end (verbatim from the pre-Tensor
// tensor.cpp) plus the family allocation path.
// ---------------------------------------------------------------------------

/** The CUDA interpretation of the graph pool protocol: the filter matches the
 *  one capture stream, mirroring ATen's captureIdMayInitCtx equality check. */
void graph_pool_begin(Device device, const MempoolId &pool, void *capture_stream) {
  pool_lazy_init();
  const int dev = device.index >= 0 ? device.index : 0;
  cudaStream_t stream_ptr = static_cast<cudaStream_t>(capture_stream);
  draw::cudapool::get()->beginAllocateToPool(
      static_cast<c10::DeviceIndex>(dev), pool,
      [stream_ptr](cudaStream_t s) { return s == stream_ptr; });
}

void graph_pool_end(Device device, const MempoolId &pool) {
  const int dev = device.index >= 0 ? device.index : 0;
  draw::cudapool::get()->endAllocateToPool(static_cast<c10::DeviceIndex>(dev), pool);
}

void graph_pool_mark_capture_begin(Device device) {
  const int dev = device.index >= 0 ? device.index : 0;
  draw::cudapool::get()->markCaptureBegin(static_cast<c10::DeviceIndex>(dev));
}

void graph_pool_release(Device device, const MempoolId &pool) {
  const int dev = device.index >= 0 ? device.index : 0;
  draw::cudapool::get()->releasePool(static_cast<c10::DeviceIndex>(dev), pool);
}

Storage alloc_storage(int64_t nbytes, int device_index) {
  Storage s = std::make_shared<StorageImpl>();
  s->nbytes = nbytes;
  s->backend = &tb();
  s->device = device_index < 0 ? Device(DeviceType::CPU)
                               : Device(DeviceType::CUDA, device_index);
  if (nbytes == 0) return s;  // null-data storage
  if (device_index < 0) {
    void *p = nullptr;
    if (posix_memalign(&p, 64, static_cast<size_t>(nbytes)) != 0) {
      throw std::runtime_error("draw CPU allocator: posix_memalign failed");
    }
    s->data = p;
    return s;
  }
  {
    const std::scoped_lock lock(bstate().mu);
    pool_lazy_init();
  }
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  const cudaStream_t alloc_stream =
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index)).stream();
  s->alloc_stream = alloc_stream;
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

int64_t pool_allocated_bytes(int device) {
  pool_lazy_init();
  return static_cast<int64_t>(
      draw::cudapool::get()
          ->getDeviceStats(static_cast<c10::DeviceIndex>(device))
          .allocated_bytes[static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE)]
          .current);
}

const AllocatorStats &allocator_stats() {
  const std::scoped_lock lock(bstate().mu);
  bstate().stats.cuda_mallocs = pool_device_allocs();
  bstate().stats.fenced_reuse_guards = fenced_reuse_guards();
  return bstate().stats;
}

long fenced_reuse_guards() { return fenced_reuse_guards_counter().load(std::memory_order_relaxed); }

}  // namespace draw
