// Host side of the elementwise C family: guards, the escape hatch, and the ATen
// fallbacks. The numeric contracts (which functor / rounding boundary each kernel
// replicates) are receipts from the ATen v2.14.0 sources named per function.
#include "elt.h"

#include <ATen/cuda/CUDAContext.h>

#include <cstdlib>

#include "kernels.h"
#include "create.h"

namespace draw {
namespace {

bool elt_enabled() {
  // Per-call read (the DRAW_* convention): the escape hatch must be flippable
  // mid-process, which is how the A/B tests exercise both routes.
  const char *flag = std::getenv("DRAW_OPS_ELEM");
  return !(flag && *flag == '0');
}

EltRouteStats &stats() {
  static EltRouteStats s;
  return s;
}

bool dense_bf16(const at::Tensor &t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16;
}

bool dense_f32(const at::Tensor &t) {
  return t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat;
}

cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }

}  // namespace

at::Tensor elt_addcmul(const at::Tensor &self, const at::Tensor &tensor1,
                       const at::Tensor &tensor2) {
  // [B, mid, d] x [B, mid, d] + broadcast t2; ATen PointwiseOpsKernel.cu dispatches
  // bf16 through accscalar_t=float and pointwise_op_impl's alpha==1 branch =
  // std::fma(tensor1, tensor2, self) (DeviceAddCmulCdiv.cuh). t2 is either the gate
  // form [., 1, d] or the ones_like dense [B, mid, 1]; a non-contiguous gate (the
  // mod3 chunk views) rides a contiguous copy of the B*d broadcast operand.
  const int t2_dense = self.sizes() == tensor2.sizes() ? 1 : 0;
  const bool t2_ok = dense_bf16(tensor2) ||
                     (tensor2.is_cuda() && tensor2.scalar_type() == at::kBFloat16 &&
                      !t2_dense && tensor2.numel() == self.size(0) * self.size(2));
  if (elt_enabled() && dense_bf16(self) && dense_bf16(tensor1) && t2_ok &&
      self.sizes() == tensor1.sizes() && self.dim() == 3 && self.numel() > 0 &&
      (t2_dense || tensor2.numel() == self.size(0) * self.size(2))) {
    ++stats().addcmul;
    const at::Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    at::Tensor out = draw::create_empty_like(self);
    draw_elt_addcmul_bf16(self.const_data_ptr(), tensor1.const_data_ptr(), t2c.const_data_ptr(),
                          out.data_ptr(), self.size(0), self.size(1), self.size(2), t2_dense,
                          stream());
    return out;
  }
  ++stats().fallback;
  return at::addcmul(self, tensor1, tensor2);
}

void elt_addcmul_into(at::Tensor &self, const at::Tensor &tensor1, const at::Tensor &tensor2) {
  const int t2_dense = self.sizes() == tensor2.sizes() ? 1 : 0;
  const bool t2_ok = dense_bf16(tensor2) ||
                     (tensor2.is_cuda() && tensor2.scalar_type() == at::kBFloat16 &&
                      !t2_dense && tensor2.numel() == self.size(0) * self.size(2));
  if (elt_enabled() && dense_bf16(self) && dense_bf16(tensor1) && t2_ok &&
      self.sizes() == tensor1.sizes() && self.dim() == 3 && self.numel() > 0 &&
      (t2_dense || tensor2.numel() == self.size(0) * self.size(2))) {
    ++stats().addcmul;
    const at::Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    draw_elt_addcmul_bf16(self.const_data_ptr(), tensor1.const_data_ptr(), t2c.const_data_ptr(),
                          self.data_ptr(), self.size(0), self.size(1), self.size(2), t2_dense,
                          stream());
    return;
  }
  ++stats().fallback;
  self.addcmul_(tensor1, tensor2);
}

at::Tensor elt_silu(const at::Tensor &x) {
  // ActivationSiluKernel.cu: x_acc / (opmath_t(1) + ::exp(-x_acc)), opmath fp32.
  // Rank-free: any contiguous tensor is claimed (the VAE runs 5D t=1 blocks);
  // channels-last layouts fall back - they are the kitchen_gn round's business.
  if (elt_enabled() && x.numel() > 0 && (dense_bf16(x) || dense_f32(x))) {
    ++stats().silu;
    at::Tensor out = draw::create_empty_like(x);
    if (x.scalar_type() == at::kBFloat16) {
      draw_elt_silu_bf16(x.const_data_ptr(), out.data_ptr(), x.numel(), stream());
    } else {
      draw_elt_silu_f32(x.const_data_ptr(), out.data_ptr(), x.numel(), stream());
    }
    return out;
  }
  ++stats().fallback;
  return at::silu(x);
}

at::Tensor elt_silu_mul(const at::Tensor &gate, const at::Tensor &up) {
  // at::silu(gate).mul_(up): two roundings (silu's store, then the mul's).
  if (elt_enabled() && gate.numel() > 0 && gate.sizes() == up.sizes() &&
      ((dense_bf16(gate) && dense_bf16(up)) || (dense_f32(gate) && dense_f32(up)))) {
    ++stats().silu_mul;
    at::Tensor out = draw::create_empty_like(gate);
    if (gate.scalar_type() == at::kBFloat16) {
      draw_elt_silu_mul_bf16(gate.const_data_ptr(), up.const_data_ptr(), out.data_ptr(),
                             gate.numel(), stream());
    } else {
      draw_elt_silu_mul_f32(gate.const_data_ptr(), up.const_data_ptr(), out.data_ptr(),
                            gate.numel(), stream());
    }
    return out;
  }
  ++stats().fallback;
  return at::silu(gate).mul_(up);
}

at::Tensor elt_gelu_erf(const at::Tensor &x) {
  // ActivationGeluKernel.cu GeluType::None: x*0.5f*(1+erf(x*M_SQRT1_2)) in opmath.
  if (elt_enabled() && x.numel() > 0 && (dense_bf16(x) || dense_f32(x))) {
    ++stats().gelu;
    at::Tensor out = draw::create_empty_like(x);
    if (x.scalar_type() == at::kBFloat16) {
      draw_elt_gelu_bf16(x.const_data_ptr(), out.data_ptr(), x.numel(), 0, stream());
    } else {
      draw_elt_gelu_f32(x.const_data_ptr(), out.data_ptr(), x.numel(), 0, stream());
    }
    return out;
  }
  ++stats().fallback;
  return at::gelu(x);
}

at::Tensor elt_gelu_tanh(const at::Tensor &x) {
  // ActivationGeluKernel.cu GeluType::Tanh; the inner x + kKappa*x^3 is one
  // single-rounding FMA under nvcc's default -fmad (torch_cuda's build).
  if (elt_enabled() && x.numel() > 0 && (dense_bf16(x) || dense_f32(x))) {
    ++stats().gelu;
    at::Tensor out = draw::create_empty_like(x);
    if (x.scalar_type() == at::kBFloat16) {
      draw_elt_gelu_bf16(x.const_data_ptr(), out.data_ptr(), x.numel(), 1, stream());
    } else {
      draw_elt_gelu_f32(x.const_data_ptr(), out.data_ptr(), x.numel(), 1, stream());
    }
    return out;
  }
  ++stats().fallback;
  return at::gelu(x, "tanh");
}

at::Tensor elt_tanh(const at::Tensor &x) {
  // UnaryGeometricTanhKernel.cu: ::tanh on the promoted value, one bf16 round.
  if (elt_enabled() && dense_bf16(x) && x.numel() > 0) {
    ++stats().tanh;
    at::Tensor out = draw::create_empty_like(x);
    draw_elt_tanh_bf16(x.const_data_ptr(), out.data_ptr(), x.numel(), stream());
    return out;
  }
  ++stats().fallback;
  return x.tanh();
}

at::Tensor elt_add(const at::Tensor &a, const at::Tensor &b) {
  if (elt_enabled() && a.numel() > 0 && a.sizes() == b.sizes() &&
      ((dense_bf16(a) && dense_bf16(b)) || (dense_f32(a) && dense_f32(b)))) {
    ++stats().add;
    at::Tensor out = draw::create_empty_like(a);
    if (a.scalar_type() == at::kBFloat16) {
      draw_elt_add_bf16(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(),
                        stream());
    } else {
      draw_elt_add_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(),
                       stream());
    }
    return out;
  }
  ++stats().fallback;
  return a + b;
}

void elt_add_into(at::Tensor &self, const at::Tensor &other) {
  if (elt_enabled() && self.numel() > 0 && self.sizes() == other.sizes() &&
      ((dense_bf16(self) && dense_bf16(other)) || (dense_f32(self) && dense_f32(other)))) {
    ++stats().add;
    if (self.scalar_type() == at::kBFloat16) {
      draw_elt_add_bf16(self.const_data_ptr(), other.const_data_ptr(), self.data_ptr(),
                        self.numel(), stream());
    } else {
      draw_elt_add_f32(self.const_data_ptr(), other.const_data_ptr(), self.data_ptr(),
                       self.numel(), stream());
    }
    return;
  }
  ++stats().fallback;
  self.add_(other);
}

at::Tensor elt_sub_f32(const at::Tensor &a, const at::Tensor &b) {
  if (elt_enabled() && dense_f32(a) && dense_f32(b) && a.sizes() == b.sizes() && a.numel() > 0) {
    ++stats().sub;
    at::Tensor out = draw::create_empty_like(a);
    draw_elt_sub_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(), stream());
    return out;
  }
  ++stats().fallback;
  return a - b;
}

at::Tensor elt_mul_f32(const at::Tensor &a, const at::Tensor &b) {
  // Either side may be a [1] broadcast (the 0-dim sigma tensor); the IEEE mul is
  // order-free, so one kernel covers both broadcast sides. The result shape is the
  // dense side's, like ATen's broadcast.
  const bool broadcast = a.numel() == 1 || b.numel() == 1;
  const bool same = a.sizes() == b.sizes();
  if (elt_enabled() && dense_f32(a) && dense_f32(b) && a.numel() > 0 && b.numel() > 0 &&
      (broadcast || same)) {
    ++stats().mul;
    const at::Tensor &dense = a.numel() > 1 ? a : b;
    at::Tensor out = draw::create_empty_like(dense);
    draw_elt_mul_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), dense.numel(),
                     a.numel(), b.numel(), stream());
    return out;
  }
  ++stats().fallback;
  return a * b;
}

at::Tensor elt_div_f32(const at::Tensor &a, const at::Tensor &b) {
  // The divisor is a CUDA tensor in every claimed call site, so ATen's DivFunctor
  // branch (true IEEE division) applies - never the CPU-scalar reciprocal fold.
  if (elt_enabled() && dense_f32(a) && dense_f32(b) && a.numel() > 0 &&
      (b.numel() == 1 || b.numel() == a.numel())) {
    ++stats().div;
    at::Tensor out = draw::create_empty_like(a);
    draw_elt_div_f32(a.const_data_ptr(), b.const_data_ptr(), out.data_ptr(), a.numel(), b.numel(),
                     stream());
    return out;
  }
  ++stats().fallback;
  return a / b;
}

at::Tensor elt_mul_scalar_f32(const at::Tensor &a, double s) {
  // Tensor * double Scalar: ATen converts the scalar to opmath float, one rounding,
  // then an IEEE mul. The C++ double->float conversion here is the same rounding.
  if (elt_enabled() && dense_f32(a) && a.numel() > 0) {
    ++stats().mul_scalar;
    at::Tensor out = draw::create_empty_like(a);
    draw_elt_mul_scalar_f32(a.const_data_ptr(), s, out.data_ptr(), a.numel(), stream());
    return out;
  }
  ++stats().fallback;
  return a * s;
}

at::Tensor elt_clamp_f32(const at::Tensor &x, const at::Tensor &lo, const at::Tensor &hi) {
  // step_noise.clamp(-clip_val, clip_val) with 0-dim CUDA bounds: min/max only.
  if (elt_enabled() && dense_f32(x) && dense_f32(lo) && dense_f32(hi) && lo.numel() == 1 &&
      hi.numel() == 1 && x.numel() > 0) {
    ++stats().clamp;
    at::Tensor out = draw::create_empty_like(x);
    draw_elt_clamp_f32(x.const_data_ptr(), lo.const_data_ptr(), hi.const_data_ptr(),
                       out.data_ptr(), x.numel(), stream());
    return out;
  }
  ++stats().fallback;
  return x.clamp(lo, hi);
}

at::Tensor elt_where(const at::Tensor &mask, const at::Tensor &broadcast_a, const at::Tensor &b) {
  // attention/o1's <|tms|> form: mask [B, mid] bool, a [., 1, d], b [B, mid, d].
  // A select has no arithmetic - bitwise by construction.
  const int64_t d = b.size(-1);
  const int64_t bnum = b.numel() / d;
  if (elt_enabled() && dense_bf16(b) && b.numel() > 0 && broadcast_a.is_contiguous() &&
      broadcast_a.is_cuda() && broadcast_a.scalar_type() == at::kBFloat16 &&
      mask.is_contiguous() && mask.is_cuda() && mask.scalar_type() == at::kBool &&
      broadcast_a.numel() == b.size(0) * d && mask.numel() == bnum) {
    ++stats().where;
    at::Tensor out = draw::create_empty_like(b);
    draw_elt_where_bf16(mask.const_data_ptr(), broadcast_a.const_data_ptr(),
                        b.const_data_ptr(), out.data_ptr(), b.size(0), bnum, d, stream());
    return out;
  }
  ++stats().fallback;
  return at::where(mask, broadcast_a, b);
}

const EltRouteStats &elt_route_stats() { return stats(); }
}  // namespace draw
