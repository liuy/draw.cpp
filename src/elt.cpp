#include "elt.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "copy.h"
#include "kernels.h"

namespace draw::fam {
namespace {

cudaStream_t stream() { return static_cast<cudaStream_t>(current_stream()); }

EltRouteStats &stats() {
  static EltRouteStats s;
  return s;
}

std::string form_of(const Tensor &t) {
  std::string d = t.is_cuda() ? "cuda" : "cpu";
  int dt = static_cast<int>(t.scalar_type());
  return d + " dt" + std::to_string(dt) + (t.is_contiguous() ? " cont" : " strided") + " n" +
         std::to_string(t.numel());
}

bool dense_bf16(const Tensor &t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() == DType::BFloat16;
}

bool dense_f32(const Tensor &t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() == DType::Float;
}

bool dense_f16(const Tensor &t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() == DType::Half;
}

int elem_bytes(DType t) { return static_cast<int>(element_size(t)); }

// The generic-kernel dtype code (4=f32, 6=f64, 8=bf16, 9=f16).
int dtype_code(DType t) {
  switch (t) {
    case DType::Float: return 4;
    case DType::Double: return 6;
    case DType::BFloat16: return 8;
    case DType::Half: return 9;
    default: return -1;
  }
}

bool dense_any(const Tensor &t) { return dense_f32(t) || dense_bf16(t) || dense_f16(t); }

// The per-element IEEE op behind the CPU host loops (vectorization width does
// not enter the value for these arithmetic ops).
float cpu_scalar_f32(float a, float s, SOp op) {
  switch (op) {
    case SOp::Add: return a + s;
    case SOp::Sub: return a - s;
    case SOp::Mul: return a * s;
    case SOp::Div: return a / s;
    case SOp::Rsub: return s - a;
    case SOp::ClampMin: return std::max(a, s);
    case SOp::ClampMax: return std::min(a, s);
    case SOp::Eq: return a == s ? 1.0f : 0.0f;
    case SOp::Rdiv: return s / a;
    case SOp::Pow: return std::pow(a, s);
    case SOp::PowSB: return std::pow(s, a);
  }
  return 0;
}

void cpu_scalar_loop(const Tensor &x, Tensor &out, double s, SOp op) {
  const int64_t n = x.numel();
  const float *xp = x.const_data_ptr<float>();
  if (op == SOp::Eq) {
    uint8_t *op_ = out.data_ptr<uint8_t>();
    for (int64_t i = 0; i < n; i++) op_[i] = cpu_scalar_f32(xp[i], static_cast<float>(s), op) != 0 ? 1 : 0;
    return;
  }
  float *outp = out.data_ptr<float>();
  for (int64_t i = 0; i < n; i++) outp[i] = cpu_scalar_f32(xp[i], static_cast<float>(s), op);
}

// The CPU strided walk for the in-place scalar ops: gather the strided view
// onto a contiguous line, compute, scatter back (every element touched once,
// so the result is the direct strided walk value for value).
void cpu_scalar_strided(Tensor &x, double s, SOp op) {
  Tensor lin = empty(x.sizes(), x.options());
  Tensor dst = lin;
  copy_into(dst, x);
  const DType out_dtype = op == SOp::Eq ? DType::Bool : x.scalar_type();
  Tensor tmp = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(x.device()));
  cpu_scalar_loop(lin, tmp, s, op);
  Tensor alias = x;
  copy_into(alias, tmp);
}

}  // namespace

// The addcmul t2 operand form: 1 = dense same-shape, 2 = the (B,mid,1) ones_like
// tail, 0 = the (B,1,d) gate; -1 = not a claimed form.
int addcmul_t2_form(const Tensor &self, const Tensor &t2) {
  if (!t2.is_cuda() || t2.scalar_type() != DType::BFloat16 || self.dim() != 3) return -1;
  const int64_t b = self.size(0), mid = self.size(1), d = self.size(2);
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == mid && t2.size(2) == d) return 1;
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == mid && t2.size(2) == 1) return 2;
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == 1 && t2.size(2) == d) return 0;
  return -1;
}

Tensor addcmul(const Tensor &self, const Tensor &tensor1, const Tensor &tensor2) {
  // [B, mid, d] x [B, mid, d] + broadcast t2; ATen PointwiseOpsKernel.cu dispatches
  // bf16 through accscalar_t=float and pointwise_op_impl's alpha==1 branch =
  // std::fma(tensor1, tensor2, self) (DeviceAddCmulCdiv.cuh). t2 rides one of three
  // forms - the gate [., 1, d], the dense same-shape, the ones_like (B, mid, 1) tail;
  // a non-contiguous gate (the mod3 chunk views) rides a contiguous copy.
  const int t2_form = addcmul_t2_form(self, tensor2);
  if (t2_form >= 0 && dense_bf16(self) && dense_bf16(tensor1) && self.dim() == 3 &&
      self.numel() > 0) {
    ++stats().addcmul;
    const Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    Tensor out = empty_like(self, std::nullopt);
    draw_elt_addcmul_bf16(self.const_data_ptr(), tensor1.const_data_ptr(), t2c.const_data_ptr(),
                          out.data_ptr(), self.size(0), self.size(1), self.size(2), t2_form,
                          stream());
    return out;
  }
  throw std::runtime_error("addcmul: unsupported form (claimed: dense bf16 CUDA [B,mid,d]), got " + form_of(self) + " / " + form_of(tensor1) + " / " + form_of(tensor2));
}

void addcmul_into(Tensor &self, const Tensor &tensor1, const Tensor &tensor2) {
  const int t2_form = addcmul_t2_form(self, tensor2);
  const bool t1_ok = tensor1.is_cuda() && tensor1.scalar_type() == DType::BFloat16;
  if (t1_ok && t2_form >= 0 && self.dim() == 3 &&
      self.scalar_type() == DType::BFloat16 && self.numel() > 0) {
    ++stats().addcmul;
    const Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    if (self.is_contiguous()) {
      const Tensor t1c = tensor1.is_contiguous() ? tensor1 : tensor1.contiguous();
      draw_elt_addcmul_bf16(self.const_data_ptr(), t1c.const_data_ptr(), t2c.const_data_ptr(),
                            self.data_ptr(), self.size(0), self.size(1), self.size(2), t2_form,
                            stream());
      return;
    }
    // A strided self (the flux3 span write's slice view): gather to a
    // contiguous staging buffer, run the same kernel in place, scatter back -
    // every element reads/writes exactly once, so the result is bitwise the
    // direct walk.
    Tensor stage = empty(self.sizes(), self.options());
    Tensor dst = stage;
    copy_into(dst, self);
    const Tensor t1c = tensor1.is_contiguous() ? tensor1 : tensor1.contiguous();
    draw_elt_addcmul_bf16(stage.const_data_ptr(), t1c.const_data_ptr(), t2c.const_data_ptr(),
                          stage.data_ptr(), self.size(0), self.size(1), self.size(2), t2_form,
                          stream());
    Tensor alias = self;
    copy_into(alias, stage);
    return;
  }
  throw std::runtime_error("addcmul_: unsupported form (claimed: dense bf16 CUDA [B,mid,d]), got " + form_of(self) + " / " + form_of(tensor1) + " / " + form_of(tensor2));
}

Tensor silu(const Tensor &x) {
  // ActivationSiluKernel.cu: x_acc / (opmath_t(1) + ::exp(-x_acc)), opmath fp32.
  if (x.numel() > 0 && dense_any(x)) {
    ++stats().silu;
    Tensor out = empty_like(x, std::nullopt);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), 9,
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("silu: unsupported form (claimed: dense bf16/fp32/f16 CUDA), got " + form_of(x));
}

Tensor silu_mul(const Tensor &gate, const Tensor &up) {
  // at::silu(gate).mul_(up): two roundings (silu's store, then the mul's).
  const bool same = [&] {
    if (gate.dim() != up.dim()) return false;
    for (int64_t i = 0; i < gate.dim(); i++) {
      if (gate.size(i) != up.size(i)) return false;
    }
    return true;
  }();
  if (gate.numel() > 0 && same && dense_any(gate) && dense_any(up) &&
      gate.scalar_type() == up.scalar_type()) {
    ++stats().silu_mul;
    Tensor out = empty_like(gate, std::nullopt);
    if (gate.scalar_type() == DType::Half) {
      // silu round-trips to the gate buffer conceptually; the fused kernel
      // keeps both roundings (silu store, then mul) - one pass here.
      Tensor silu_out = empty_like(gate, std::nullopt);
      draw_ew_unary(gate.const_data_ptr(), silu_out.data_ptr(), gate.numel(), 9, 9, stream());
      draw_ew_binary(silu_out.const_data_ptr(), up.const_data_ptr(), out.data_ptr(), gate.numel(),
                     gate.numel(), up.numel(), 2, 9, stream());
    } else {
      draw_elt_silu_mul(gate.const_data_ptr(), up.const_data_ptr(), out.data_ptr(), gate.numel(),
                        elem_bytes(gate.scalar_type()), stream());
    }
    return out;
  }
  throw std::runtime_error("silu_mul: unsupported form (claimed: dense bf16/fp32/f16 CUDA)");
}

Tensor gelu_erf(const Tensor &x) {
  if (x.numel() > 0 && dense_any(x)) {
    ++stats().gelu;
    Tensor out = empty_like(x, std::nullopt);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), 10,
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("gelu: unsupported form (claimed: dense bf16/fp32/f16 CUDA)");
}

Tensor gelu_tanh(const Tensor &x) {
  if (x.numel() > 0 && dense_any(x)) {
    ++stats().gelu;
    Tensor out = empty_like(x, std::nullopt);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), 11,
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("gelu tanh: unsupported form (claimed: dense bf16/fp32/f16 CUDA)");
}

Tensor tanh(const Tensor &x) {
  if (dense_any(x) && x.numel() > 0) {
    ++stats().tanh;
    Tensor out = empty_like(x, std::nullopt);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), 12,
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("tanh: unsupported form (claimed: dense bf16/fp32/f16 CUDA)");
}


// at::broadcast_shapes for the right-aligned two-operand form: dims agree or
// either side is 1 (or missing). Returns the common shape, or nullopt.
std::optional<std::vector<int64_t>> bcast_shape(const Tensor &a, const Tensor &b) {
  const int64_t n = std::max(a.dim(), b.dim());
  std::vector<int64_t> out(static_cast<size_t>(n), 1);
  for (int64_t d = 1; d <= n; d++) {
    const int64_t sa = d <= a.dim() ? a.size(a.dim() - d) : 1;
    const int64_t sb = d <= b.dim() ? b.size(b.dim() - d) : 1;
    if (sa != sb && sa != 1 && sb != 1) return std::nullopt;
    out[static_cast<size_t>(n - d)] = std::max(sa, sb);
  }
  return out;
}

// Materialize the broadcast view (expand + contiguous): a pure byte move with
// stride-0 reads, so the values are bitwise the broadcast's.
Tensor bcast_materialize(const Tensor &t, const std::vector<int64_t> &shape) {
  if (t.sizes() == IntArrayRef(shape)) return t.is_contiguous() ? t : t.contiguous();
  return t.expand(IntArrayRef(shape)).contiguous();
}

Tensor add(const Tensor &a, const Tensor &b) {
  const bool same = [&] {
    if (a.dim() != b.dim()) return false;
    for (int64_t i = 0; i < a.dim(); i++) {
      if (a.size(i) != b.size(i)) return false;
    }
    return true;
  }();
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
  const auto add_bc = same ? std::nullopt : bcast_shape(ac, bc2);
  if (ac.numel() > 0 && dense_any(ac) && dense_any(bc2) &&
      ac.scalar_type() == bc2.scalar_type() && (same || add_bc.has_value())) {
    ++stats().add;
    Tensor aa = ac, bb = bc2;
    if (add_bc.has_value()) {
      aa = bcast_materialize(ac, *add_bc);
      bb = bcast_materialize(bc2, *add_bc);
    }
    Tensor out = empty_like(aa, std::nullopt);
    draw_elt_add_code(aa.const_data_ptr(), bb.const_data_ptr(), out.data_ptr(), aa.numel(),
                      dtype_code(aa.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("add: unsupported form (claimed: dense same-shape bf16/fp32/f16 CUDA), got " + form_of(a) + " / " + form_of(b));
}

void add_into(Tensor &self, const Tensor &other) {
  // A broadcast other (the TE bias add x += bias over (1, C) / (C,) forms):
  // values are the broadcast materialization's, so tmp + scatter is bitwise.
  if (self.is_cuda() && self.scalar_type() == other.scalar_type() && self.numel() > 0 &&
      other.numel() > 0) {
    const bool same = [&] {
      if (self.dim() != other.dim()) return false;
      for (int64_t i = 0; i < self.dim(); i++) {
        if (self.size(i) != other.size(i)) return false;
      }
      return true;
    }();
    if (!same) {
      const auto shape = bcast_shape(self, other);
      if (shape.has_value() && *shape == self.sizes().vec()) {
        Tensor full_other = bcast_materialize(other, *shape);
        if (dense_any(self) && dense_any(full_other)) {
          ++stats().add;
          draw_elt_add_code(self.const_data_ptr(), full_other.const_data_ptr(), self.data_ptr(),
                            self.numel(), dtype_code(self.scalar_type()), stream());
          return;
        }
      }
    }
  }
  const bool same = [&] {
    if (self.dim() != other.dim()) return false;
    for (int64_t i = 0; i < self.dim(); i++) {
      if (self.size(i) != other.size(i)) return false;
    }
    return true;
  }();
  if (same && self.is_cpu() && other.is_cpu() &&
      self.scalar_type() == DType::Float && other.scalar_type() == DType::Float &&
      self.numel() > 0) {
    // The host add (the tiled decode's weighted accumulation): IEEE add is
    // exact per element regardless of the walk's vector width, so the strided
    // staging line is bitwise the direct walk.
    const int64_t n = self.numel();
    Tensor lin_s = empty(self.sizes(), self.options());
    Tensor dst_s = lin_s;
    copy_into(dst_s, self);
    Tensor lin_o = other.is_contiguous() ? other : empty(other.sizes(), other.options());
    if (!other.is_contiguous()) {
      Tensor dst_o = lin_o;
      copy_into(dst_o, other);
    }
    const float *sp = lin_s.const_data_ptr<float>();
    const float *op_ = lin_o.const_data_ptr<float>();
    float *outp = lin_s.data_ptr<float>();
    for (int64_t i = 0; i < n; i++) outp[i] = sp[i] + op_[i];
    Tensor alias = self;
    copy_into(alias, lin_s);
    return;
  }
  if (same && self.is_cuda() && (!self.is_contiguous() || !other.is_contiguous())) {
    // Elementwise: a contiguous temp + copy back is bitwise the in-place walk.
    Tensor tmp = empty_like(self, std::nullopt);
    Tensor self_c = self.is_contiguous() ? self : empty_like(self, std::nullopt);
    Tensor other_c = other.is_contiguous() ? other : other.contiguous();
    if (!self.is_contiguous()) {
      Tensor lin = empty(self.sizes(), self.options());
      copy_into(lin, self);
      self_c = std::move(lin);
    }
    draw_elt_add_code(self_c.const_data_ptr(), other_c.const_data_ptr(), tmp.data_ptr(),
                      self.numel(), dtype_code(self.scalar_type()), stream());
    Tensor alias = self;
    copy_into(alias, tmp);
    return;
  }
  if (self.numel() > 0 && same && dense_any(self) && dense_any(other) &&
      self.scalar_type() == other.scalar_type()) {
    ++stats().add;
    draw_elt_add_code(self.const_data_ptr(), other.const_data_ptr(), self.data_ptr(),
                      self.numel(), dtype_code(self.scalar_type()), stream());
    return;
  }
  throw std::runtime_error("add_: unsupported form (claimed: dense same-shape bf16/fp32/f16 CUDA), got " + form_of(self) + " / " + form_of(other));
}


Tensor sub_t(const Tensor &a, const Tensor &b) {
  // A non-contiguous operand rides a contiguous copy (a value-neutral byte
  // move - elementwise sub is stride-free in value).
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
  const bool bc = bc2.numel() == 1 || bc2.numel() == ac.numel();
  const auto shape = bc ? std::nullopt : bcast_shape(ac, bc2);
  if (dense_any(ac) && dense_any(bc2) && ac.numel() > 0 &&
      ac.scalar_type() == bc2.scalar_type() && (bc || shape.has_value())) {
    ++stats().sub;
    Tensor aa = ac, bb = bc2;
    if (shape.has_value()) {
      aa = bcast_materialize(ac, *shape);
      bb = bcast_materialize(bc2, *shape);
    }
    Tensor lin = empty_like(aa, std::nullopt);
    draw_ew_binary(aa.const_data_ptr(), bb.const_data_ptr(), lin.data_ptr(), aa.numel(),
                   aa.numel(), bb.numel(), 1, dtype_code(aa.scalar_type()), stream());
    if (a.is_contiguous()) return lin;
    // ATen's TensorIterator propagates a dense non-overlapping input's layout
    // to the output (a transposed view gets a transposed-strided output);
    // the value move into that layout is bitwise neutral.
    Tensor out = ew_out_like(a);
    Tensor dst = out;
    copy_into(dst, lin);
    return out;
  }
  throw std::runtime_error("sub: unsupported form (claimed: dense fp32/bf16/f16 CUDA, [1] bc), got " + form_of(a) + " / " + form_of(b));
}

Tensor mul_t(const Tensor &a, const Tensor &b) {
  const bool broadcast = a.numel() == 1 || b.numel() == 1;
  const bool same2 = a.sizes() == b.sizes();
  // The rope table's fp32 * fp64 promote: upcasting fp32 to fp64 is exact, so
  // promoting first and multiplying in fp64 is bitwise the ATen walk.
  const bool f32_times_f64 =
      ((a.scalar_type() == DType::Float && b.scalar_type() == DType::Double) ||
       (a.scalar_type() == DType::Double && b.scalar_type() == DType::Float));
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
  // The vae_rms_norm gamma broadcast: b (B,C,1...,1) against a (B,C,T,H,W) - the
  // gamma index is i / spatial (the per-channel period is the leading C block).
  const bool gamma_bc = ac.dim() >= 4 && bc2.dim() >= 2 && ac.dim() == bc2.dim() &&
                        bc2.size(0) == ac.size(0) && bc2.size(1) == ac.size(1) && [&] {
    for (int64_t d = 2; d < bc2.dim(); d++) {
      if (bc2.size(d) != 1) return false;
    }
    return true;
  }();
  auto bc_shape = (broadcast || same2 || gamma_bc) ? std::nullopt : bcast_shape(ac, bc2);
  // A mixed fp32/fp64 pair promotes to fp64 before the broadcast mul, so the
  // bcast materialization upcasts first (exact widening).
  if (f32_times_f64 && bc_shape.has_value() && ac.is_cuda()) {
    const Tensor aa = ac.scalar_type() == DType::Double ? ac : ac.to(DType::Double);
    const Tensor bb = bc2.scalar_type() == DType::Double ? bc2 : bc2.to(DType::Double);
    const Tensor a2 = bcast_materialize(aa, *bc_shape);
    const Tensor b2 = bcast_materialize(bb, *bc_shape);
    Tensor bout = empty(a2.sizes(), TensorOptions().dtype_(DType::Double).device_(a.device()));
    draw_ew_binary(a2.const_data_ptr(), b2.const_data_ptr(), bout.data_ptr(), a2.numel(),
                   a2.numel(), b2.numel(), 2, 6, stream());
    return bout;
  }
  const bool claim = dense_any(ac) && dense_any(bc2) && ac.numel() > 0 && bc2.numel() > 0 &&
                     ac.scalar_type() == bc2.scalar_type() &&
                     (broadcast || same2 || gamma_bc || bc_shape.has_value());
  if (!claim) {
    throw std::runtime_error("mul: unsupported form (claimed: dense same-dtype fp32/bf16/f16 CUDA), got " + form_of(ac) + " / " + form_of(bc2));
  }
  ++stats().mul;
  if (bc_shape.has_value()) {
    const Tensor aa = bcast_materialize(ac, *bc_shape);
    const Tensor bb = bcast_materialize(bc2, *bc_shape);
    Tensor bout = empty_like(aa, std::nullopt);
    draw_ew_binary(aa.const_data_ptr(), bb.const_data_ptr(), bout.data_ptr(), aa.numel(),
                   aa.numel(), bb.numel(), 2, dtype_code(aa.scalar_type()), stream());
    return bout;
  }
  if (f32_times_f64) {
    const Tensor af = ac.scalar_type() == DType::Double ? ac : ac.to(DType::Double);
    const Tensor bf = bc2.scalar_type() == DType::Double ? bc2 : bc2.to(DType::Double);
    Tensor out = empty(bf.sizes(), TensorOptions().dtype_(DType::Double).device_(a.device()));
    draw_ew_binary(af.const_data_ptr(), bf.const_data_ptr(), out.data_ptr(), af.numel(),
                   af.numel(), bf.numel(), 2, 6, stream());
    return out;
  }
  if (gamma_bc && bc2.numel() != ac.numel()) {
    Tensor out = empty_like(ac, std::nullopt);
    draw_ew_binary_gamma(ac.const_data_ptr(), bc2.const_data_ptr(), out.data_ptr(), ac.numel(),
                         bc2.numel(), ac.numel() / bc2.numel(), 2,
                         dtype_code(ac.scalar_type()), stream());
    return out;
  }
  const Tensor &dense = ac.numel() > 1 ? ac : bc2;
  Tensor out = empty_like(dense, std::nullopt);
  draw_ew_binary(ac.const_data_ptr(), bc2.const_data_ptr(), out.data_ptr(), dense.numel(),
                 ac.numel(), bc2.numel(), 2, dtype_code(ac.scalar_type()), stream());
  return out;
}

Tensor div_t(const Tensor &a, const Tensor &b) {
  // The keepdim channel-normalize form (vae_rms_norm): b (B,1,T,H,W) against
  // a (B,C,T,H,W) - the b index cycles with period b.numel() per batch.
  const bool channel_bc = a.dim() == b.dim() && a.dim() >= 4 && b.size(1) == 1 &&
                          [&] {
                            for (int64_t d = 0; d < a.dim(); d++) {
                              if (d == 1) continue;
                              if (a.size(d) != b.size(d)) return false;
                            }
                            return true;
                          }() && a.numel() % b.numel() == 0;
  // Elementwise division is order-free, so materializing a non-contiguous
  // operand first is bitwise the ATen walk on the original strides.
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc_ = b.is_contiguous() ? b : b.contiguous();
  if (dense_any(ac) && dense_any(bc_) && ac.numel() > 0 &&
      ac.scalar_type() == bc_.scalar_type() &&
      (bc_.numel() == 1 || bc_.numel() == ac.numel() || channel_bc)) {
    ++stats().div;
    Tensor out = empty_like(ac, std::nullopt);
    const int64_t db = bc_.numel() == 1
                           ? 1
                           : (bc_.numel() == ac.numel() ? ac.numel() : bc_.numel());
    draw_ew_binary(ac.const_data_ptr(), bc_.const_data_ptr(), out.data_ptr(), ac.numel(),
                   ac.numel(), db, 3, dtype_code(ac.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("div: unsupported form (claimed: dense fp32/bf16/f16 CUDA, [1]/ch bc), got " + form_of(a) + " / " + form_of(b));
}

Tensor mul_scalar(const Tensor &a, double s) {
  // Tensor * double Scalar: ATen converts the scalar to opmath float, one rounding,
  // then an IEEE mul. The C++ double->float conversion here is the same rounding.
  const Tensor ac = a.is_contiguous() ? a : a.contiguous();
  if (dense_any(ac) && ac.numel() > 0) {
    ++stats().mul_scalar;
    Tensor lin = empty_like(ac, std::nullopt);
    draw_ew_scalar(ac.const_data_ptr(), lin.data_ptr(), ac.numel(), s, 2,
                   dtype_code(ac.scalar_type()), stream());
    if (a.is_contiguous()) return lin;
    Tensor out = ew_out_like(a);
    Tensor dst = out;
    copy_into(dst, lin);
    return out;
  }
  throw std::runtime_error("mul scalar: unsupported form (claimed: dense fp32/bf16/f16 CUDA), got " + form_of(a));
}

Tensor mul_col_bc(const Tensor &a, const Tensor &b) {
  const int64_t c = b.numel();
  if (dense_f32(a) && dense_f32(b) && a.numel() > 0 && c > 0 && a.numel() % c == 0) {
    ++stats().mul;
    Tensor out = empty_like(a, std::nullopt);
    draw_mul_col_bc_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(), c,
                        stream());
    return out;
  }
  throw std::runtime_error("mul col-broadcast: unsupported form (claimed: dense fp32 (BT,C)*(C,))");
}

Tensor mul_outer(const Tensor &a, const Tensor &b) {
  if (dense_f32(a) && dense_f32(b) && a.dim() == 1 && b.dim() == 1 && a.numel() > 0 &&
      b.numel() > 0) {
    ++stats().mul;
    Tensor out = empty({a.numel(), b.numel()}, a.options());
    draw_mul_outer_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(),
                       b.numel(), stream());
    return out;
  }
  throw std::runtime_error("outer: unsupported form (claimed: dense fp32 1-D CUDA)");
}

Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi) {
  Tensor xc = x.is_contiguous() ? x : x.contiguous();
  Tensor loc = lo.is_contiguous() ? lo : lo.contiguous();
  Tensor hic = hi.is_contiguous() ? hi : hi.contiguous();
  if (dense_f32(xc) && dense_f32(loc) && dense_f32(hic) && loc.numel() == 1 && hic.numel() == 1 &&
      xc.numel() > 0) {
    ++stats().clamp;
    Tensor lin = empty_like(xc, std::nullopt);
    draw_elt_clamp_f32(xc.const_data_ptr(), loc.const_data_ptr(), hic.const_data_ptr(),
                       lin.data_ptr(), xc.numel(), stream());
    if (x.is_contiguous()) return lin;
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, lin);
    return out;
  }
  throw std::runtime_error("clamp: unsupported form (claimed: dense fp32 CUDA, [1] bounds), got " + form_of(x));
}

Tensor where(const Tensor &mask, const Tensor &broadcast_a, const Tensor &b) {
  const int64_t d = b.size(-1);
  const int64_t bnum = b.numel() / d;
  if (dense_bf16(b) && b.numel() > 0 && broadcast_a.is_contiguous() &&
      broadcast_a.is_cuda() && broadcast_a.scalar_type() == DType::BFloat16 &&
      mask.is_contiguous() && mask.is_cuda() && mask.scalar_type() == DType::Bool &&
      broadcast_a.numel() == b.size(0) * d && mask.numel() == bnum) {
    ++stats().where;
    Tensor out = empty_like(b, std::nullopt);
    draw_elt_where(mask.const_data_ptr(), broadcast_a.const_data_ptr(), b.const_data_ptr(),
                   out.data_ptr(), b.size(0), bnum, d, stream());
    return out;
  }
  throw std::runtime_error("where: unsupported form (claimed: the o1 <|tms|> layout), got " + form_of(mask) + " / " + form_of(broadcast_a) + " / " + form_of(b));
}

// -- the closing round's extension ------------------------------------------

Tensor unary(const Tensor &x, UOp op) {
  // The rope/timestep table chains run fp64 CUDA (ATen's double functors call
  // the CUDA double math API); the activation chains are fp32/bf16/f16 with
  // fp32 opmath. A non-contiguous input rides a contiguous copy (a
  // value-neutral byte move) and the output takes ATen's layout-propagation
  // walk through ew_out_like. The production CPU forms are fp32 IEEE loops.
  if (x.numel() <= 0) {
    throw std::runtime_error("unary: unsupported form (empty), got " + form_of(x));
  }
  const bool cuda_ok = x.is_cuda() &&
                       (x.scalar_type() == DType::Float || x.scalar_type() == DType::BFloat16 ||
                        x.scalar_type() == DType::Half || x.scalar_type() == DType::Double);
  const bool cpu_ok =
      x.is_cpu() && x.is_contiguous() && x.scalar_type() == DType::Float;
  if (!cuda_ok && !cpu_ok) {
    throw std::runtime_error("unary: unsupported form (claimed: dense fp32/bf16/f16/f64 CUDA or fp32 CPU), got " + form_of(x));
  }
  if (cpu_ok) {
    ++stats().cpu;
    Tensor out = empty(x.sizes(), x.options());
    const int64_t n = x.numel();
    const float *xp = x.const_data_ptr<float>();
    float *op_ = out.data_ptr<float>();
    for (int64_t i = 0; i < n; i++) {
      const float a = xp[i];
      switch (op) {
        case UOp::Cos: op_[i] = std::cos(a); break;
        case UOp::Sin: op_[i] = std::sin(a); break;
        case UOp::Exp: op_[i] = std::exp(a); break;
        case UOp::Sqrt: op_[i] = std::sqrt(a); break;
        case UOp::Rsqrt: op_[i] = 1.0f / std::sqrt(a); break;
        case UOp::Abs: op_[i] = std::fabs(a); break;
        case UOp::Neg: op_[i] = -a; break;
        case UOp::Round: op_[i] = std::nearbyint(a); break;
        case UOp::Floor: op_[i] = std::floor(a); break;
      }
    }
    return out;
  }
  const Tensor xc = x.is_contiguous() ? x : x.contiguous();
  if (x.is_contiguous()) {
    ++stats().unary;
    Tensor out = empty_like(xc, std::nullopt);
    draw_ew_unary(xc.const_data_ptr(), out.data_ptr(), xc.numel(), static_cast<int>(op),
                  dtype_code(xc.scalar_type()), stream());
    return out;
  }
  Tensor lin = empty(xc.sizes(), TensorOptions().dtype_(xc.scalar_type()).device_(xc.device()));
  draw_ew_unary(xc.const_data_ptr(), lin.data_ptr(), xc.numel(), static_cast<int>(op),
                dtype_code(xc.scalar_type()), stream());
  Tensor out = ew_out_like(x);
  Tensor dst = out;
  copy_into(dst, lin);
  return out;
}

Tensor scalar_op(const Tensor &x, double s, SOp op) {
  // The production CPU forms (sigma tables, the encode *2-1, the tiled decode's
  // process_output chain) are fp32 IEEE per-element walks; the CUDA forms ride
  // the kernel. eq returns bool. A strided CPU view rides a contiguous line
  // both ways.
  if (x.is_cpu() && x.scalar_type() == DType::Float && x.numel() > 0) {
    ++stats().cpu;
    const DType out_dtype = op == SOp::Eq ? DType::Bool : x.scalar_type();
    if (x.is_contiguous()) {
      Tensor out = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(x.device()));
      cpu_scalar_loop(x, out, s, op);
      return out;
    }
    // A strided CPU view (the decode's channels-last pixels ride their CL
    // strides through the CPU process_output chain): compute on a contiguous
    // line, then byte-move into the ATen layout-propagated output.
    Tensor lin = empty(x.sizes(), x.options());
    Tensor dst_lin = lin;
    copy_into(dst_lin, x);
    Tensor tmp = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(x.device()));
    cpu_scalar_loop(lin, tmp, s, op);
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, tmp);
    return out;
  }
  if (x.numel() > 0 && x.is_cuda() &&
      (x.scalar_type() == DType::Float || x.scalar_type() == DType::BFloat16 ||
       x.scalar_type() == DType::Half || x.scalar_type() == DType::Double)) {
    ++stats().scalar;
    const DType out_dtype = op == SOp::Eq ? DType::Bool : x.scalar_type();
    if (op == SOp::Eq && x.scalar_type() == DType::Double) {
      // the fp64 arm writes 8-byte elements; the bool output form is not ported
      throw std::runtime_error("scalar op: eq on fp64 is not a claimed form");
    }
    if (x.is_contiguous()) {
      Tensor out = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(x.device()));
      draw_ew_scalar(x.const_data_ptr(), out.data_ptr(), x.numel(), s, static_cast<int>(op),
                     dtype_code(x.scalar_type()), stream());
      return out;
    }
    // The strided walk through a contiguous staging line (ATen's TensorIterator
    // gathers the strided input the same way); the output takes the input's
    // layout when it is dense non-overlapping.
    Tensor lin = empty(x.sizes(), x.options());
    Tensor dst_lin = lin;
    copy_into(dst_lin, x);
    Tensor tmp = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(x.device()));
    draw_ew_scalar(lin.const_data_ptr(), tmp.data_ptr(), x.numel(), s, static_cast<int>(op),
                   dtype_code(x.scalar_type()), stream());
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, tmp);
    return out;
  }
  throw std::runtime_error("scalar op: unsupported form (claimed: dense fp32/bf16/f16 CUDA or fp32 CPU), got " + form_of(x));
}

void scalar_op_into(Tensor &x, double s, SOp op) {
  if (x.is_cpu() && !x.is_contiguous()) {
    cpu_scalar_strided(x, s, op);
    return;
  }
  Tensor result = scalar_op(x, s, op);
  if (result.data_ptr() != x.data_ptr()) {
    Tensor alias = x;
    copy_into(alias, result);
  }
}

void mul_scalar_into(Tensor &x, double s) { scalar_op_into(x, s, SOp::Mul); }
void div_scalar_into(Tensor &x, double s) { scalar_op_into(x, s, SOp::Div); }

void div_tensor_into(Tensor &x, const Tensor &v) {
  Tensor result = div_t(x, v);
  if (result.data_ptr() != x.data_ptr()) {
    Tensor alias = x;
    copy_into(alias, result);
  }
}

const EltRouteStats &route_stats() { return stats(); }
}  // namespace draw::fam
