// The elementwise C family (de-libtorch round 6): the ATen pointwise/activation ops
// the sampler loop and the DiT blocks spend their GPU time on, executed by the raw-ptr
// kernels in kernels.cu instead of TensorIterator. Every function is bitwise the ATen
// call it replaces inside the claimed regime (documented per function) and falls back
// to that exact ATen call outside it. DRAW_OPS_ELEM=0 routes everything to ATen
// (production escape hatch, read per call like the other DRAW_* flags).
#pragma once

#include <torch/torch.h>

namespace draw {

/** at::addcmul(self, tensor1, tensor2) with the default value=1: bf16 CUDA, self and
 *  tensor1 contiguous with identical sizes [B, mid, d], tensor2 contiguous [., 1, d]
 *  holding B*d elements (the modulation-gate broadcast). Bitwise: ATen's
 *  pointwise_op_impl takes the explicit std::fma(tensor1, tensor2, self) branch - one
 *  rounding over the whole expression, which mul+add cannot reproduce. */
at::Tensor elt_addcmul(const at::Tensor &self, const at::Tensor &tensor1,
                       const at::Tensor &tensor2);
/** The in-place addcmul_ form on a dense (slice-view) self: writes self's storage. */
void elt_addcmul_into(at::Tensor &self, const at::Tensor &tensor1, const at::Tensor &tensor2);

/** at::silu: bf16 or fp32 CUDA contiguous. ATen: x / (1 + exp(-x)) in opmath fp32. */
at::Tensor elt_silu(const at::Tensor &x);

/** at::silu(gate).mul_(up) with gate/up separate contiguous same-shape tensors (the
 *  o1 llama MLP and the TE MLP forms): keeps ATen's two roundings (the silu store,
 *  then the mul store). bf16 or fp32. */
at::Tensor elt_silu_mul(const at::Tensor &gate, const at::Tensor &up);

/** at::gelu (erf approximation) and at::gelu(x, "tanh"): bf16 or fp32 CUDA
 *  contiguous. */
at::Tensor elt_gelu_erf(const at::Tensor &x);
at::Tensor elt_gelu_tanh(const at::Tensor &x);

/** at::tanh on bf16 CUDA contiguous (the qwen modulation gates). */
at::Tensor elt_tanh(const at::Tensor &x);

/** at::add for dense same-shape bf16/fp32 CUDA contiguous operands. */
at::Tensor elt_add(const at::Tensor &a, const at::Tensor &b);
/** The h.add_(other) form: writes h's storage. */
void elt_add_into(at::Tensor &self, const at::Tensor &other);

/** The sampler's fp32 binary ops. The second operand of mul/div may be a [1]
 *  broadcast (the 0-dim sigma / clip tensors); a CPU-scalar second operand stays on
 *  the ATen callers - the reciprocal fold is a different numeric there. */
at::Tensor elt_sub_f32(const at::Tensor &a, const at::Tensor &b);
at::Tensor elt_mul_f32(const at::Tensor &a, const at::Tensor &b);
at::Tensor elt_div_f32(const at::Tensor &a, const at::Tensor &b);
at::Tensor elt_mul_scalar_f32(const at::Tensor &a, double s);
at::Tensor elt_clamp_f32(const at::Tensor &x, const at::Tensor &lo, const at::Tensor &hi);

/** at::where(mask, a, b) for the o1 <|tms|> injection: b dense [B, mid, d] bf16 CUDA
 *  contiguous, a contiguous [., 1, d] holding B*d elements, mask contiguous [B, mid]
 *  bool holding B*mid elements. Pure select - bitwise by construction. */
at::Tensor elt_where(const at::Tensor &mask, const at::Tensor &broadcast_a, const at::Tensor &b);

/** Routing counters so tests can pin that the kernels are actually taken (a silent
 *  ATen fallback would pass every bitwise comparison). */
struct EltRouteStats {
  long addcmul = 0;
  long silu = 0;
  long silu_mul = 0;
  long gelu = 0;
  long tanh = 0;
  long add = 0;
  long sub = 0;
  long mul = 0;
  long div = 0;
  long mul_scalar = 0;
  long clamp = 0;
  long where = 0;
  long fallback = 0;  // any ATen route, including DRAW_OPS_ELEM=0
};
const EltRouteStats &elt_route_stats();
}  // namespace draw
