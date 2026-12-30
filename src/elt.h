// The elementwise family (de-libtorch round 6 + the closing round's
// extension): the pointwise/activation ops behind Tensor's math methods,
// executed by the raw-ptr kernels in kernels.cu. Every function is bitwise
// the ATen call it replaces inside the claimed regime (the functor receipts
// live in kernels.cu and docs/de-libtorch.md); a claim rejection throws -
// the closing round has no ATen fallback to hand unverifiable forms to.
// CPU operands run through host loops with the same per-element IEEE
// formulas (vectorization width does not enter the value).
#pragma once

#include "tensor.h"

// The elementwise implementation surface (backend_cuda dispatches here; the
// plain-named Tensor API in tensor.h is the public face).
namespace draw::fam {

Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2);
void addcmul_into(Tensor &self, const Tensor &t1, const Tensor &t2);

Tensor silu(const Tensor &x);
Tensor silu_mul(const Tensor &gate, const Tensor &up);
Tensor gelu_erf(const Tensor &x);
Tensor gelu_tanh(const Tensor &x);
Tensor tanh(const Tensor &x);

/** Dense same-shape bf16/fp32 CUDA add (and the in-place form). */
Tensor add(const Tensor &a, const Tensor &b);
void add_into(Tensor &self, const Tensor &other);

/** fp32 tensor forms with a [1]-broadcast second operand (the sampler). */
Tensor sub_t(const Tensor &a, const Tensor &b);
Tensor mul_t(const Tensor &a, const Tensor &b);
Tensor div_t(const Tensor &a, const Tensor &b);
Tensor mul_scalar(const Tensor &a, double s);
/** out[i] = a[i] * b[i % c] over dense fp32 (BT, C) - the kitchen_gn scale
 *  fold's column broadcast (ATen broadcasts (C,) across the leading dim). */
Tensor mul_col_bc(const Tensor &a, const Tensor &b);
/** at::outer(a, b) for dense fp32 CUDA 1-D operands: out[r][c] = a[r] * b[c]. */
Tensor mul_outer(const Tensor &a, const Tensor &b);

/** min/max-only clamp with device [1] bounds. */
Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi);

/** where(mask, a, b) for the o1 <|tms|> injection form. */
Tensor where(const Tensor &mask, const Tensor &broadcast_a, const Tensor &b);
/** at::broadcast_shapes for the right-aligned two-operand form: dims agree or
 *  either side is 1 (or missing). Returns the common shape, or nullopt. */
std::optional<std::vector<int64_t>> bcast_shape(const Tensor &a, const Tensor &b);
/** bcast_shape materialization: expand + contiguous (identity when the sizes
 *  already match). */
Tensor bcast_materialize(const Tensor &t, const std::vector<int64_t> &shape);

// -- the closing round's extension ------------------------------------------

enum class UOp { Cos, Sin, Exp, Sqrt, Rsqrt, Abs, Neg, Round, Floor };
Tensor unary(const Tensor &x, UOp op);

enum class SOp { Add, Sub, Mul, Div, Rsub, ClampMin, ClampMax, Eq, Pow, Rdiv, PowSB };
/** The generic-kernel dtype code (4=f32, 6=f64, 8=bf16, 9=f16, 3=i64, 2=i32);
 *  -1 for the unclaimed widths. */
int dtype_code(DType t);
// The enum values ARE the draw_ew_scalar kernel op codes (kEltAdd..kEltPowSB in
// kernels.cu) - keep the two tables in lockstep.
Tensor scalar_op(const Tensor &x, double s, SOp op);
void scalar_op_into(Tensor &x, double s, SOp op);

/** Tensor-operand in-place forms riding the binary kernels. */
void mul_scalar_into(Tensor &x, double s);
void div_scalar_into(Tensor &x, double s);
void div_tensor_into(Tensor &x, const Tensor &v);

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
  long unary = 0;
  long scalar = 0;
  long cpu = 0;
};
const EltRouteStats &route_stats();
}  // namespace draw::fam
