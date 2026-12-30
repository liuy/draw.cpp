// The ATen-spelled overloads of the migrated surfaces, for the ATen-typed test
// fixtures, bench tools and dump paths. Each overload borrows zero-copy through
// the tests-local compat, calls the fat-Tensor family function, and hands the
// result back as at::Tensor - the A/B legs stay literally the comparisons they
// were. Production code never sees this header (it lives in tests/); the
// libtorch link it relies on is test-side only.
#pragma once

#include <torch/torch.h>

#include <type_traits>

#include "aten_compat.h"
#include "quant.h"
#include "draw_core/sampler.h"
#include "te.h"
#include "text_encode.h"
#include "elt.h"
#include "lt.h"
#include "norm.h"
#include "conv.h"
#include "create.h"
#include "rng.h"
#include "upsample.h"
#include "pool.h"
#include "reduce.h"
#include "cudnn_sdpa.h"
#include "sdpa_flash.h"
#include "sdpa_memeff.h"
#include "kitchen_attn.h"

namespace draw {

// The comfy.ops SDPA priority wrapper (pre-closing src/ops.h verbatim): the
// >=128K-element reference arm runs under comfy's {flash, cudnn, efficient,
// math} order and restores the library default on scope exit. Production
// dropped the wrapper (each call owns its branch internally); the A/B tests
// keep it to hold the reference walk exactly like the old call site did.
class SdpPriority {
 public:
  explicit SdpPriority(int64_t nelements) {
    small_ = nelements < int64_t{1024} * 128;
    if (!small_) at::globalContext().setSDPPriorityOrder({1, 3, 2, 0});
  }
  ~SdpPriority() {
    if (!small_) at::globalContext().setSDPPriorityOrder({1, 2, 0, 3, 4});
  }
  SdpPriority(const SdpPriority &) = delete;
  SdpPriority &operator=(const SdpPriority &) = delete;

 private:
  bool small_ = false;
};

// -- quant.h ----------------------------------------------------------------
inline at::Tensor hadamard(int n, at::Device device, at::ScalarType dtype) {
  return compat::to_aten(draw::hadamard(n, compat::from_aten_device(device),
                                        compat::from_aten_dtype(dtype)));
}
inline at::Tensor hadamard(int n, at::Device device) {
  return compat::to_aten(draw::hadamard(n, compat::from_aten_device(device)));
}
inline at::Tensor hadamard_t(int n, at::Device device, at::ScalarType dtype) {
  return compat::to_aten(draw::hadamard_t(n, compat::from_aten_device(device),
                                          compat::from_aten_dtype(dtype)));
}
inline at::Tensor rotate_act(const at::Tensor &x, const at::Tensor &h) {
  return compat::to_aten(draw::rotate_act(compat::from_aten(x), compat::from_aten(h)));
}
inline std::pair<at::Tensor, at::Tensor> quant_rowwise(const at::Tensor &x) {
  auto [q, s] = draw::quant_rowwise(compat::from_aten(x));
  return {compat::to_aten(q), compat::to_aten(s)};
}
inline at::Tensor int8_mm(const at::Tensor &a, const at::Tensor &bT) {
  return compat::to_aten(draw::int8_mm(compat::from_aten(a), compat::from_aten(bT)));
}
inline at::Tensor int8_gemm_lt(const at::Tensor &a, const at::Tensor &w) {
  return compat::to_aten(draw::int8_gemm_lt(compat::from_aten(a), compat::from_aten(w)));
}
inline at::Tensor scaled_mm_bf16(const at::Tensor &a, const at::Tensor &w,
                                 const at::Tensor &a_scale, const at::Tensor &w_scale,
                                 int config = -2) {
  return compat::to_aten(draw::scaled_mm_bf16(compat::from_aten(a), compat::from_aten(w),
                                              compat::from_aten(a_scale),
                                              compat::from_aten(w_scale), config));
}
inline at::Tensor dequant_convrot_weight(const at::Tensor &q, const at::Tensor &scale, int group,
                                         at::ScalarType out) {
  return compat::to_aten(draw::dequant_convrot_weight(compat::from_aten(q),
                                                      compat::from_aten(scale), group,
                                                      compat::from_aten_dtype(out)));
}
inline at::Tensor dequant_embedding(const at::Tensor &q, const at::Tensor &scale,
                                    const at::Tensor &ids, int group) {
  return compat::to_aten(draw::dequant_embedding(compat::from_aten(q), compat::from_aten(scale),
                                                 compat::from_aten(ids), group));
}
inline at::Tensor swiglu(const at::Tensor &x) {
  return compat::to_aten(draw::swiglu(compat::from_aten(x)));
}

// -- lt.h --------------------------------------------------------------------
inline at::Tensor lt_linear(const at::Tensor &x, const at::Tensor &w,
                            const at::Tensor &bias = at::Tensor()) {
  return compat::to_aten(draw::lt_linear(compat::from_aten(x), compat::from_aten(w),
                                         bias.defined() ? compat::from_aten(bias) : Tensor()));
}
inline at::Tensor lt_matmul(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(draw::lt_matmul(compat::from_aten(a), compat::from_aten(b)));
}

// -- norm.h ------------------------------------------------------------------
inline at::Tensor norm_rms_norm(const at::Tensor &x, at::IntArrayRef shape,
                                const at::Tensor &weight, double eps) {
  return compat::to_aten(draw::norm_rms_norm(compat::from_aten(x),
                                             IntArrayRef(shape.data(), shape.size()),
                                             compat::from_aten(weight), eps));
}
inline at::Tensor norm_layer_norm(const at::Tensor &x, at::IntArrayRef shape,
                                  const at::Tensor &weight, const at::Tensor &bias, double eps) {
  return compat::to_aten(draw::norm_layer_norm(
      compat::from_aten(x), IntArrayRef(shape.data(), shape.size()),
      weight.defined() ? compat::from_aten(weight) : Tensor(),
      bias.defined() ? compat::from_aten(bias) : Tensor(), eps));
}
inline at::Tensor norm_group_norm(const at::Tensor &x, int64_t groups, const at::Tensor &weight,
                                  const at::Tensor &bias, double eps) {
  return compat::to_aten(draw::norm_group_norm(
      compat::from_aten(x), groups, weight.defined() ? compat::from_aten(weight) : Tensor(),
      bias.defined() ? compat::from_aten(bias) : Tensor(), eps));
}
inline at::Tensor norm_batch_norm_eval(const at::Tensor &x, const at::Tensor &mean,
                                       const at::Tensor &var, double eps) {
  return compat::to_aten(draw::norm_batch_norm_eval(compat::from_aten(x), compat::from_aten(mean),
                                                    compat::from_aten(var), eps));
}

// -- conv.h ------------------------------------------------------------------
inline at::Tensor conv2d(const at::Tensor &x, const at::Tensor &w,
                         const std::optional<at::Tensor> &bias,
                         const at::IntArrayRef &stride = at::IntArrayRef(std::vector<int64_t>{1}),
                         const at::IntArrayRef &padding = at::IntArrayRef(std::vector<int64_t>{0}),
                         const at::IntArrayRef &dilation = at::IntArrayRef(std::vector<int64_t>{1}),
                         int64_t groups = 1) {
  return compat::to_aten(draw::conv2d(
      compat::from_aten(x), compat::from_aten(w),
      bias.has_value() ? std::optional<Tensor>(compat::from_aten(*bias)) : std::nullopt,
      IntArrayRef(stride.data(), stride.size()), IntArrayRef(padding.data(), padding.size()),
      IntArrayRef(dilation.data(), dilation.size()), groups));
}
inline at::Tensor conv3d(const at::Tensor &x, const at::Tensor &w,
                         const std::optional<at::Tensor> &bias,
                         const at::IntArrayRef &stride = at::IntArrayRef(std::vector<int64_t>{1}),
                         const at::IntArrayRef &padding = at::IntArrayRef(std::vector<int64_t>{0}),
                         const at::IntArrayRef &dilation = at::IntArrayRef(std::vector<int64_t>{1}),
                         int64_t groups = 1) {
  return compat::to_aten(draw::conv3d(
      compat::from_aten(x), compat::from_aten(w),
      bias.has_value() ? std::optional<Tensor>(compat::from_aten(*bias)) : std::nullopt,
      IntArrayRef(stride.data(), stride.size()), IntArrayRef(padding.data(), padding.size()),
      IntArrayRef(dilation.data(), dilation.size()), groups));
}

// -- SDPA families -----------------------------------------------------------
inline at::Tensor sdpa_flash(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             double dropout_p, bool is_causal, std::optional<double> scale,
                             bool enable_gqa) {
  return compat::to_aten(draw::sdpa_flash(compat::from_aten(q), compat::from_aten(k),
                                          compat::from_aten(v), dropout_p, is_causal, scale,
                                          enable_gqa));
}
inline at::Tensor sdpa_memeff(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                              const std::optional<at::Tensor> &attn_mask, double dropout_p,
                              bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return compat::to_aten(draw::sdpa_memeff(
      compat::from_aten(q), compat::from_aten(k), compat::from_aten(v),
      attn_mask.has_value() ? std::optional<Tensor>(compat::from_aten(*attn_mask)) : std::nullopt,
      dropout_p, is_causal, scale, enable_gqa));
}
inline at::Tensor sdpa_cudnn(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             const std::optional<at::Tensor> &attn_mask, double dropout_p,
                             bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return compat::to_aten(draw::sdpa_cudnn(
      compat::from_aten(q), compat::from_aten(k), compat::from_aten(v),
      attn_mask.has_value() ? std::optional<Tensor>(compat::from_aten(*attn_mask)) : std::nullopt,
      dropout_p, is_causal, scale, enable_gqa));
}

// -- create.h ----------------------------------------------------------------
inline at::Tensor create_cat(const std::vector<at::Tensor> &tensors, int64_t dim = 0) {
  std::vector<Tensor> ts;
  ts.reserve(tensors.size());
  for (const at::Tensor &t : tensors) ts.push_back(compat::from_aten(t));
  return compat::to_aten(draw::create_cat(ts, dim));
}
inline at::Tensor create_stack(const std::vector<at::Tensor> &tensors, int64_t dim = 0) {
  std::vector<Tensor> ts;
  ts.reserve(tensors.size());
  for (const at::Tensor &t : tensors) ts.push_back(compat::from_aten(t));
  return compat::to_aten(draw::create_stack(ts, dim));
}
// The CScalar bridge preserves the ATen scalar's integrality: the CPU fp32
// arange claim gates on integral start/step, so a toDouble() pass-through
// would strand every integral CPU call on the claim-fail throw.
inline CScalar cscalar(const at::Scalar &s) {
  if (s.isIntegral(false)) return CScalar(static_cast<int64_t>(s.to<long>()));
  return CScalar(s.toDouble());
}
inline DType opts_dtype(const at::TensorOptions &o) {
  return o.dtype_opt().has_value() ? compat::from_aten_dtype(o.dtype_opt()->toScalarType())
                                   : DType::Float;
}
inline Device opts_device(const at::TensorOptions &o) {
  return o.device_opt().has_value() ? compat::from_aten_device(*o.device_opt()) : Device();
}
// ATen's arange default dtype promotes integral scalars to Long; the float
// fallback covers the (never-tested-here) floating default.
inline DType arange_default_dtype(const at::Scalar &s) {
  return s.isIntegral(false) ? DType::Long : DType::Float;
}
inline MemoryFormat from_aten_memory_format(at::MemoryFormat mf) {
  switch (mf) {
    case at::MemoryFormat::ChannelsLast: return MemoryFormat::ChannelsLast;
    case at::MemoryFormat::ChannelsLast3d: return MemoryFormat::ChannelsLast3d;
    default: return MemoryFormat::Contiguous;
  }
}
inline at::Tensor create_arange(at::Scalar end, at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_arange(cscalar(end),
                                             compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_arange(at::Scalar start, at::Scalar end, at::ScalarType dtype,
                                at::Device device) {
  return compat::to_aten(draw::create_arange(cscalar(start), cscalar(end),
                                             compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_arange(at::Scalar start, at::Scalar end, at::Scalar step,
                                at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_arange(cscalar(start), cscalar(end), cscalar(step),
                                             compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_arange(at::Scalar end, const at::TensorOptions &o) {
  return compat::to_aten(draw::create_arange(
      cscalar(end),
      o.dtype_opt().has_value() ? opts_dtype(o) : arange_default_dtype(end), opts_device(o)));
}
inline at::Tensor create_arange(at::Scalar start, at::Scalar end, const at::TensorOptions &o) {
  return compat::to_aten(draw::create_arange(
      cscalar(start), cscalar(end),
      o.dtype_opt().has_value() ? opts_dtype(o) : arange_default_dtype(start), opts_device(o)));
}
inline at::Tensor create_arange(at::Scalar start, at::Scalar end, at::Scalar step,
                                const at::TensorOptions &o) {
  return compat::to_aten(draw::create_arange(
      cscalar(start), cscalar(end), cscalar(step),
      o.dtype_opt().has_value() ? opts_dtype(o) : arange_default_dtype(start), opts_device(o)));
}
inline at::Tensor create_linspace(double start, double end, int64_t steps, at::ScalarType dtype,
                                  at::Device device) {
  return compat::to_aten(draw::create_linspace(CScalar(start), CScalar(end), steps,
                                               compat::from_aten_dtype(dtype),
                                               compat::from_aten_device(device)));
}
inline at::Tensor create_linspace(double start, double end, int64_t steps,
                                  const at::TensorOptions &o) {
  return compat::to_aten(draw::create_linspace(CScalar(start), CScalar(end), steps,
                                               opts_dtype(o), opts_device(o)));
}
inline at::Tensor create_linspace(const at::Tensor &start, const at::Tensor &end, int64_t steps,
                                  at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_linspace(compat::from_aten(start), compat::from_aten(end),
                                               steps, compat::from_aten_dtype(dtype),
                                               compat::from_aten_device(device)));
}
inline at::Tensor create_pad(const at::Tensor &x, at::IntArrayRef pad, double value = 0.0) {
  return compat::to_aten(draw::create_pad(compat::from_aten(x),
                                          IntArrayRef(pad.data(), pad.size()), value));
}
inline at::Tensor create_index_select(const at::Tensor &x, int64_t dim, const at::Tensor &idx) {
  return compat::to_aten(
      draw::create_index_select(compat::from_aten(x), dim, compat::from_aten(idx)));
}
inline at::Tensor create_embedding(const at::Tensor &w, const at::Tensor &idx) {
  return compat::to_aten(draw::create_embedding(compat::from_aten(w), compat::from_aten(idx)));
}
inline at::Tensor create_empty(at::IntArrayRef sizes, at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_empty(IntArrayRef(sizes.data(), sizes.size()),
                                            compat::from_aten_dtype(dtype),
                                            compat::from_aten_device(device)));
}
inline at::Tensor create_empty(at::IntArrayRef sizes, const at::TensorOptions &o) {
  const at::Device dev =
      o.device_opt().has_value() ? *o.device_opt() : at::Device(at::kCPU);
  return compat::to_aten(draw::create_empty(IntArrayRef(sizes.data(), sizes.size()),
                                            compat::from_aten_dtype(o.dtype().toScalarType()),
                                            compat::from_aten_device(dev)));
}
inline at::Tensor create_empty_strided(at::IntArrayRef sizes, at::IntArrayRef strides,
                                       at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_empty_strided(IntArrayRef(sizes.data(), sizes.size()),
                                                    IntArrayRef(strides.data(), strides.size()),
                                                    compat::from_aten_dtype(dtype),
                                                    compat::from_aten_device(device)));
}
inline at::Tensor create_empty_like(const at::Tensor &x) {
  return compat::to_aten(draw::create_empty_like(compat::from_aten(x)));
}
inline at::Tensor create_empty_like(const at::Tensor &x, at::MemoryFormat mf) {
  return compat::to_aten(draw::create_empty_like(compat::from_aten(x),
                                                 from_aten_memory_format(mf)));
}
inline at::Tensor create_empty(at::IntArrayRef sizes, const at::TensorOptions &o,
                               at::MemoryFormat mf) {
  return compat::to_aten(draw::create_empty(IntArrayRef(sizes.data(), sizes.size()),
                                            opts_dtype(o), opts_device(o),
                                            from_aten_memory_format(mf)));
}
inline at::Tensor create_empty_strided(at::IntArrayRef sizes, std::vector<int64_t> strides,
                                       const at::TensorOptions &o) {
  return compat::to_aten(draw::create_empty_strided(IntArrayRef(sizes.data(), sizes.size()),
                                                    IntArrayRef(strides), opts_dtype(o),
                                                    opts_device(o)));
}
inline at::Tensor create_zeros(at::IntArrayRef sizes, const at::TensorOptions &o) {
  return compat::to_aten(draw::create_zeros(IntArrayRef(sizes.data(), sizes.size()),
                                            opts_dtype(o), opts_device(o)));
}
inline at::Tensor create_ones(at::IntArrayRef sizes, const at::TensorOptions &o) {
  return compat::to_aten(draw::create_ones(IntArrayRef(sizes.data(), sizes.size()),
                                           opts_dtype(o), opts_device(o)));
}
// infer_full_options: without an explicit dtype the fill scalar's KIND picks it -
// integral -> kLong, floating -> the default dtype. The kind is only visible in
// the argument's type, so the overloads are constrained templates (an int
// literal is equally convertible to double and int64_t - a plain pair would be
// ambiguous).
template <typename V>
  requires std::is_floating_point_v<V>
inline at::Tensor create_full(at::IntArrayRef sizes, V value, const at::TensorOptions &o) {
  return compat::to_aten(draw::create_full(IntArrayRef(sizes.data(), sizes.size()),
                                           static_cast<double>(value), opts_dtype(o),
                                           opts_device(o)));
}
template <typename V>
  requires std::is_integral_v<V>
inline at::Tensor create_full(at::IntArrayRef sizes, V value, const at::TensorOptions &o) {
  if (o.dtype_opt().has_value()) {
    return compat::to_aten(draw::create_full(IntArrayRef(sizes.data(), sizes.size()),
                                             static_cast<double>(value), opts_dtype(o),
                                             opts_device(o)));
  }
  return compat::to_aten(draw::create_full(IntArrayRef(sizes.data(), sizes.size()),
                                           static_cast<double>(value), DType::Long,
                                           opts_device(o)));
}
inline at::Tensor create_zeros(at::IntArrayRef sizes, at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_zeros(IntArrayRef(sizes.data(), sizes.size()),
                                            compat::from_aten_dtype(dtype),
                                            compat::from_aten_device(device)));
}
inline at::Tensor create_ones(at::IntArrayRef sizes, at::ScalarType dtype, at::Device device) {
  return compat::to_aten(draw::create_ones(IntArrayRef(sizes.data(), sizes.size()),
                                           compat::from_aten_dtype(dtype),
                                           compat::from_aten_device(device)));
}
inline at::Tensor create_full(at::IntArrayRef sizes, double value, at::ScalarType dtype,
                              at::Device device) {
  return compat::to_aten(draw::create_full(IntArrayRef(sizes.data(), sizes.size()), value,
                                           compat::from_aten_dtype(dtype),
                                           compat::from_aten_device(device)));
}
inline at::Tensor create_full_like(const at::Tensor &x, double value) {
  return compat::to_aten(draw::create_full_like(compat::from_aten(x), value));
}
inline at::Tensor create_zeros_like(const at::Tensor &x) {
  return compat::to_aten(draw::create_zeros_like(compat::from_aten(x)));
}
inline at::Tensor create_ones_like(const at::Tensor &x) {
  return compat::to_aten(draw::create_ones_like(compat::from_aten(x)));
}
inline at::Tensor create_tensor(const std::vector<float> &values, at::ScalarType dtype,
                                at::Device device = at::Device(at::kCPU)) {
  return compat::to_aten(draw::create_tensor(values, compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_tensor(const std::vector<double> &values, at::ScalarType dtype,
                                at::Device device = at::Device(at::kCPU)) {
  return compat::to_aten(draw::create_tensor(values, compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_tensor(const std::vector<int64_t> &values, at::ScalarType dtype,
                                at::Device device = at::Device(at::kCPU)) {
  return compat::to_aten(draw::create_tensor(values, compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_tensor(const std::vector<int32_t> &values, at::ScalarType dtype,
                                at::Device device = at::Device(at::kCPU)) {
  return compat::to_aten(draw::create_tensor(values, compat::from_aten_dtype(dtype),
                                             compat::from_aten_device(device)));
}
inline at::Tensor create_tensor(const std::vector<int64_t> &values,
                                const at::TensorOptions &o) {
  return compat::to_aten(draw::create_tensor(values, opts_dtype(o), opts_device(o)));
}
inline at::Tensor create_tensor(const std::vector<float> &values,
                                const at::TensorOptions &o) {
  return compat::to_aten(draw::create_tensor(values, opts_dtype(o), opts_device(o)));
}
inline at::Tensor create_tensor(const std::vector<double> &values,
                                const at::TensorOptions &o) {
  return compat::to_aten(draw::create_tensor(values, opts_dtype(o), opts_device(o)));
}
inline at::Tensor create_tensor(const std::vector<int32_t> &values,
                                const at::TensorOptions &o) {
  return compat::to_aten(draw::create_tensor(values, opts_dtype(o), opts_device(o)));
}
inline std::vector<at::Tensor> create_chunk(const at::Tensor &x, int64_t chunks, int64_t dim = 0) {
  auto parts = draw::create_chunk(compat::from_aten(x), chunks, dim);
  std::vector<at::Tensor> out;
  out.reserve(parts.size());
  for (const Tensor &t : parts) out.push_back(compat::to_aten(t));
  return out;
}
inline at::Tensor create_tril(const at::Tensor &x, int64_t diag = 0) {
  return compat::to_aten(draw::create_tril(compat::from_aten(x), diag));
}
inline at::Tensor create_triu(const at::Tensor &x, int64_t diag = 0) {
  return compat::to_aten(draw::create_triu(compat::from_aten(x), diag));
}

// -- rng.h / upsample.h / pool.h ---------------------------------------------
inline at::Tensor rng_randn_cpu(at::IntArrayRef shape) {
  return compat::to_aten(
      draw::rng_randn_cpu(IntArrayRef(shape.data(), shape.size())));
}
inline at::Tensor rng_randn_cuda(at::IntArrayRef shape, const at::Generator &generator,
                                 at::Device device) {
  // Tests ride the tensor.h Generator handle: the at::Generator overload has no
  // production counterpart - the draw-gen handle is what the backend mints.
  (void)generator;
  (void)device;
  throw std::runtime_error("rng_randn_cuda: use the draw::randn_cuda handle path in tests");
}
inline at::Tensor up_nearest_exact2d(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(famups::up_nearest_exact2d(
      compat::from_aten(x), IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor up_nearest2d(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(famups::up_nearest2d(compat::from_aten(x),
                                              IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor up_bicubic2d_identity(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(famups::up_bicubic2d_identity(
      compat::from_aten(x), IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor up_bilinear2d(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(famups::up_bilinear2d(compat::from_aten(x),
                                               IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor up_lanczos2d_aa(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(famups::up_lanczos2d_aa(compat::from_aten(x),
                                                 IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor pool_adaptive_avg2d(const at::Tensor &x, at::IntArrayRef out_size) {
  return compat::to_aten(fampool::pool_adaptive_avg2d(
      compat::from_aten(x), IntArrayRef(out_size.data(), out_size.size())));
}
inline at::Tensor pool_avg2d(const at::Tensor &x, at::IntArrayRef kernel, at::IntArrayRef stride) {
  return compat::to_aten(fampool::pool_avg2d(compat::from_aten(x),
                                             IntArrayRef(kernel.data(), kernel.size()),
                                             IntArrayRef(stride.data(), stride.size())));
}

// -- ops (the tensor.h host compositions) ------------------------------------
inline at::Tensor timestep_embedding(const at::Tensor &t, int dim, double max_period = 10000.0,
                                     double time_factor = 1000.0) {
  return compat::to_aten(draw::timestep_embedding(compat::from_aten(t), dim, max_period,
                                                  time_factor));
}
inline at::Tensor rope_pos(const at::Tensor &pos, int dim, int theta) {
  return compat::to_aten(draw::rope_pos(compat::from_aten(pos), dim, theta));
}
inline at::Tensor embed_nd(const at::Tensor &ids, const std::vector<int> &axes_dim, int theta) {
  return compat::to_aten(draw::embed_nd(compat::from_aten(ids), axes_dim, theta));
}
inline at::Tensor apply_rope1(const at::Tensor &x, const at::Tensor &pe) {
  return compat::to_aten(draw::apply_rope1(compat::from_aten(x), compat::from_aten(pe)));
}
inline std::pair<at::Tensor, at::Tensor> rms_rope(const at::Tensor &q, const at::Tensor &k,
                                                  const at::Tensor &pe, const at::Tensor &q_scale,
                                                  const at::Tensor &k_scale, double eps) {
  auto [rq, rk] = draw::rms_rope(compat::from_aten(q), compat::from_aten(k),
                                 compat::from_aten(pe), compat::from_aten(q_scale),
                                 compat::from_aten(k_scale), eps);
  return {compat::to_aten(rq), compat::to_aten(rk)};
}
inline at::Tensor adaln(const at::Tensor &x, const at::Tensor &scale, const at::Tensor &shift,
                        double eps) {
  return compat::to_aten(
      draw::adaln(compat::from_aten(x), compat::from_aten(scale), compat::from_aten(shift), eps));
}
inline at::Tensor zero_centered_rms(const at::Tensor &x, const at::Tensor &w, double eps) {
  return compat::to_aten(draw::zero_centered_rms(compat::from_aten(x), compat::from_aten(w), eps));
}
inline at::Tensor rms_norm_fp32(const at::Tensor &x, const at::Tensor &w, double eps) {
  return compat::to_aten(draw::rms_norm_fp32(compat::from_aten(x), compat::from_aten(w), eps));
}
inline at::Tensor vae_rms_norm(const at::Tensor &x, const at::Tensor &gamma, double dim) {
  return compat::to_aten(draw::vae_rms_norm(compat::from_aten(x), compat::from_aten(gamma), dim));
}
inline at::Tensor reduce_mean_strided(const at::Tensor &x, int64_t C, int64_t M,
                                      int64_t row_stride, int64_t rows) {
  return compat::to_aten(
      draw::reduce_mean_strided(compat::from_aten(x), C, M, row_stride, rows));
}
inline std::pair<at::Tensor, at::Tensor> reduce_aminmax_lastdim(const at::Tensor &x) {
  auto [mn, mx] = draw::reduce_aminmax_lastdim(compat::from_aten(x));
  return {compat::to_aten(mn), compat::to_aten(mx)};
}
inline at::Tensor nonzero(const at::Tensor &x) {
  return compat::to_aten(draw::nonzero(compat::from_aten(x)));
}

// -- te.h / text_encode.h ----------------------------------------------------
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(int64_t seq_len,
                                                                   at::Device device,
                                                                   const TEConfig &cfg) {
  auto [c, s, ns] = te_freqs_cis(seq_len, compat::from_aten_device(device), cfg);
  return {compat::to_aten(c), compat::to_aten(s), compat::to_aten(ns)};
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(const at::Tensor &ids,
                                                                   const TEConfig &cfg) {
  auto [c, s, ns] = te_freqs_cis(compat::from_aten(ids), cfg);
  return {compat::to_aten(c), compat::to_aten(s), compat::to_aten(ns)};
}
inline at::Tensor te_rope_matrix(const at::Tensor &cos, const at::Tensor &sin,
                                 const at::Tensor &neg_sin) {
  return compat::to_aten(
      te_rope_matrix(compat::from_aten(cos), compat::from_aten(sin),
                     compat::from_aten(neg_sin)));
}
inline at::Tensor te_apply_rope_split_half1(const at::Tensor &x, const at::Tensor &m) {
  return compat::to_aten(te_apply_rope_split_half1(compat::from_aten(x),
                                                   compat::from_aten(m)));
}
inline std::pair<at::Tensor, at::Tensor> te_image_inputs(int64_t seq, int64_t start,
                                                         int64_t merged_tokens,
                                                         const at::Tensor &grid,
                                                         at::Device device) {
  auto [ids, mask] = te_image_inputs(seq, start, merged_tokens, compat::from_aten(grid),
                                     compat::from_aten_device(device));
  return {compat::to_aten(ids), compat::to_aten(mask)};
}
inline at::Tensor te_slice_context(const at::Tensor &hidden, const std::vector<int32_t> &tokens) {
  return compat::to_aten(te_slice_context(compat::from_aten(hidden), tokens));
}
inline TEContext te_slice_context_with_images(const at::Tensor &hidden,
                                              const std::vector<int32_t> &tokens,
                                              const std::vector<std::pair<int64_t, int64_t>> &spans) {
  return te_slice_context_with_images(compat::from_aten(hidden), tokens, spans);
}
inline at::Tensor o1_position_ids(int64_t txt_len, int64_t h_p, int64_t w_p, at::Device device) {
  return compat::to_aten(
      o1_position_ids(txt_len, h_p, w_p, compat::from_aten_device(device)));
}
inline at::Tensor o1_position_ids_ref(int64_t txt_len, int64_t vit_gh, int64_t vit_gw,
                                      int64_t h_p, int64_t w_p, int64_t ref_hp, int64_t ref_wp,
                                      at::Device device) {
  return compat::to_aten(o1_position_ids_ref(txt_len, vit_gh, vit_gw, h_p, w_p, ref_hp, ref_wp,
                                             compat::from_aten_device(device)));
}
// -- sampler (draw_core) ------------------------------------------------------
inline at::Tensor sample(const std::function<at::Tensor(const at::Tensor &, double,
                                                        const at::Tensor &)> &denoise,
                         const at::Tensor &context_pos, const at::Tensor &context_neg,
                         const at::Tensor &noise, const std::vector<double> &sigmas, double cfg) {
  return compat::to_aten(draw::sample(
      [&denoise](const Tensor &x, double sigma, const Tensor &ctx) {
        return compat::from_aten(denoise(compat::to_aten(x), sigma, compat::to_aten(ctx)));
      },
      compat::from_aten(context_pos), compat::from_aten(context_neg),
      compat::from_aten(noise), sigmas, cfg));
}
inline at::Tensor sample_batched(
    const std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor &, double)> &denoise,
    const at::Tensor &noise, const std::vector<double> &sigmas, double cfg) {
  return compat::to_aten(draw::sample_batched(
      [&denoise](const Tensor &x, double sigma) {
        auto [c, u] = denoise(compat::to_aten(x), sigma);
        return std::make_pair(compat::from_aten(c), compat::from_aten(u));
      },
      compat::from_aten(noise), sigmas, cfg));
}
inline at::Tensor sample_lcm(
    const std::function<at::Tensor(const at::Tensor &, double)> &denoise,
    const at::Tensor &noise, const std::vector<double> &sigmas, uint64_t seed,
    double noise_scale, double clip_std, at::Device device) {
  return compat::to_aten(draw::sample_lcm(
      [&denoise](const Tensor &x, double sigma) {
        return compat::from_aten(denoise(compat::to_aten(x), sigma));
      },
      compat::from_aten(noise), sigmas, seed, noise_scale, clip_std,
      compat::from_aten_device(device)));
}

}  // namespace draw


namespace draw {
// -- elt.h (the closing round moved the family to draw::Tensor in draw::fam;
//    these adapters keep the ATen-typed A/B tests literally the comparisons
//    they were) --------------------------------------------------------------
inline at::Tensor elt_addcmul(const at::Tensor &s, const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::addcmul(compat::from_aten(s), compat::from_aten(a),
                                      compat::from_aten(b)));
}
inline void elt_addcmul_into(at::Tensor &s, const at::Tensor &a, const at::Tensor &b) {
  Tensor ts = compat::from_aten(s);
  fam::addcmul_into(ts, compat::from_aten(a), compat::from_aten(b));
}
inline at::Tensor elt_add(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::add(compat::from_aten(a), compat::from_aten(b)));
}
inline void elt_add_into(at::Tensor &s, const at::Tensor &o) {
  Tensor ts = compat::from_aten(s);
  fam::add_into(ts, compat::from_aten(o));
}
inline at::Tensor elt_sub_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::sub_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_mul_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::mul_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_div_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::div_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_mul_scalar_f32(const at::Tensor &a, double s) {
  return compat::to_aten(fam::mul_scalar(compat::from_aten(a), s));
}
inline at::Tensor elt_clamp_f32(const at::Tensor &x, const at::Tensor &lo, const at::Tensor &hi) {
  return compat::to_aten(fam::clamp_t(compat::from_aten(x), compat::from_aten(lo),
                                      compat::from_aten(hi)));
}
inline at::Tensor elt_where(const at::Tensor &m, const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::where(compat::from_aten(m), compat::from_aten(a),
                                    compat::from_aten(b)));
}
inline at::Tensor elt_silu(const at::Tensor &x) {
  return compat::to_aten(fam::silu(compat::from_aten(x)));
}
inline at::Tensor elt_silu_mul(const at::Tensor &g, const at::Tensor &u) {
  return compat::to_aten(fam::silu_mul(compat::from_aten(g), compat::from_aten(u)));
}
inline at::Tensor elt_gelu_erf(const at::Tensor &x) {
  return compat::to_aten(fam::gelu_erf(compat::from_aten(x)));
}
inline at::Tensor elt_gelu_tanh(const at::Tensor &x) {
  return compat::to_aten(fam::gelu_tanh(compat::from_aten(x)));
}
inline at::Tensor elt_tanh(const at::Tensor &x) {
  return compat::to_aten(fam::tanh(compat::from_aten(x)));
}
inline fam::EltRouteStats elt_route_stats() { return fam::route_stats(); }

}  // namespace draw
