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
  std::string sizes;
  for (int64_t s : t.sizes().vec()) {
    sizes += (sizes.empty() ? "" : "x") + std::to_string(s);
  }
  return d + " dt" + std::to_string(dt) + (t.is_contiguous() ? " cont" : " strided") + " n" +
         std::to_string(t.numel()) + "[" + sizes + "]";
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


bool dense_any(const Tensor &t) { return dense_f32(t) || dense_bf16(t) || dense_f16(t); }

// The channels-last propagation gate: a CUDA tensor laid out CL (4-D) or CL3d
// (5-D) — including H-narrowed strip windows, which c10 counts CL-contiguous
// because the size-1 batch dim skips its stride check. The flat memory order
// of such a view is one contiguous run whose innermost varying index is the
// channel, so the flat ew kernels walk it without any staging copy and the
// channel-cycle broadcasts (db = C) index it correctly.
std::optional<MemoryFormat> cl_format_of(const Tensor &t) {
  if (!t.is_cuda()) return std::nullopt;
  if (t.dim() == 4 && t.is_contiguous(MemoryFormat::ChannelsLast)) {
    return MemoryFormat::ChannelsLast;
  }
  if (t.dim() == 5 && t.is_contiguous(MemoryFormat::ChannelsLast3d)) {
    return MemoryFormat::ChannelsLast3d;
  }
  return std::nullopt;
}

bool ew_dtype_ok(DType t) {
  return t == DType::Float || t == DType::BFloat16 || t == DType::Half;
}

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

// The CPU strided walk for the in-place scalar ops: one direct pass computing
// each element's offset from the logical index (every element touched once, so
// the result is the staged walk's value without its per-call allocations - the
// tiled decode's feather ramp issues 1024 of these per tile).
void cpu_scalar_strided(Tensor &x, double s, SOp op) {
  const int64_t n = x.numel();
  const int64_t nd = x.dim();
  float sv = static_cast<float>(s);
  uint8_t *base = static_cast<uint8_t *>(x.data_ptr());
  const int e = static_cast<int>(x.element_size());
  for (int64_t li = 0; li < n; li++) {
    int64_t off = 0;
    int64_t rest = li;
    for (int64_t d = nd - 1; d >= 0; d--) {
      const int64_t idx = rest % x.size(d);
      rest /= x.size(d);
      off += idx * x.stride(d);
    }
    float a;
    std::memcpy(&a, base + off * e, 4);
    const float r = cpu_scalar_f32(a, sv, op);
    // eq stores through the float buffer like the staged walk's
    // bool->float cast round trip (0.0f / 1.0f)
    const float rv = op == SOp::Eq ? (r != 0.0f ? 1.0f : 0.0f) : r;
    std::memcpy(base + off * e, &rv, 4);
  }
}

}  // namespace
// The generic-kernel dtype code (4=f32, 6=f64, 8=bf16, 9=f16).
int dtype_code(DType t) {
  switch (t) {
    case DType::Float: return 4;
    case DType::Double: return 6;
    case DType::BFloat16: return 8;
    case DType::Half: return 9;
    case DType::Long: return 3;
    case DType::Int: return 2;
    default: return -1;
  }
}

// The addcmul t2 operand form: 1 = dense same-shape, 2 = the (B,mid,1) ones_like
// tail, 0 = the (B,1,d) gate; -1 = not a claimed form.
int addcmul_t2_form(const Tensor &self, const Tensor &t2) {
  // The kernel contract flattens self to (b, mid, d); the te rope injection
  // calls it on a 4-D selected view (b, heads, m, d) whose tail collapses the
  // same way.
  // The bf16 walk pins bf16 t2; the fp32 promoted walk (the vision rope
  // injection) pins fp32 t2 - the dtype follows the self side's form.
  if (!t2.is_cuda() || (self.dim() != 3 && self.dim() != 4)) {
    return -1;
  }
  const bool bf16_walk = self.scalar_type() == DType::BFloat16 && t2.scalar_type() == DType::BFloat16;
  const bool f32_walk = self.scalar_type() == DType::Float && t2.scalar_type() == DType::Float;
  if (!bf16_walk && !f32_walk) {
    return -1;
  }
  const int64_t b = self.size(0);
  const int64_t mid = self.size(1);
  const int64_t d = self.numel() / (b * mid);
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == mid && t2.size(2) == d) return 1;
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == mid && t2.size(2) == 1) return 2;
  if (t2.dim() == 3 && t2.size(0) == b && t2.size(1) == 1 && t2.size(2) == d) return 0;
  // the vision rope's (T, 1) matrix column select: a 2-D (b, 1) full-tail
  // broadcast (the ATen addcmul_ broadcasts it to (b, mid, d) the same way).
  if (self.dim() == 3 && t2.dim() == 2 && t2.size(0) == b && t2.size(1) == 1) return 3;
  if (self.dim() == 3 && t2.dim() == 3 && t2.size(0) == b && t2.size(1) == 1 &&
      t2.size(2) == 1) {
    return 3;
  }
  // The leading-1 forms: t2 broadcast over the whole flattened (b, mid, d)
  // tail with period d - the te injection's (b, m, d) 3-D and the vision
  // injection's (b, 1, m, d) 4-D alike (gi = i % d). Form 1 (dense) wins the
  // check order when t2 carries the mid axis itself.
  // The batch dim may ride the broadcast too (flux3's t2 (1, m, d) against
  // (2, mid, m, d)): i % d cycles correctly whether t2 carries the batch or
  // the broadcast supplies it.
  if (t2.dim() >= 3 && t2.numel() == d) {
    return 4;
  }
  return -1;
}

Tensor addcmul(const Tensor &self, const Tensor &tensor1, const Tensor &tensor2) {
  // [B, mid, d] x [B, mid, d] + broadcast t2; ATen PointwiseOpsKernel.cu dispatches
  // bf16 through accscalar_t=float and pointwise_op_impl's alpha==1 branch =
  // std::fma(tensor1, tensor2, self) (DeviceAddCmulCdiv.cuh). t2 rides one of three
  // forms - the gate [., 1, d], the dense same-shape, the ones_like (B, mid, 1) tail;
  // a non-contiguous gate (the mod3 chunk views) rides a contiguous copy.
  const int t2_form = addcmul_t2_form(self, tensor2);
  if (t2_form >= 0 && dense_bf16(self) && dense_bf16(tensor1) &&
      (self.dim() == 3 || self.dim() == 4) && self.numel() > 0) {
    ++stats().addcmul;
    const Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    // The kernel contract flattens the leading axes into (b, mid, d) - the
    // 3-D forms keep their literal dims, the 4-D te form collapses the tail.
    const int64_t kb = self.size(0);
    const int64_t kmid = self.size(1);
    const int64_t kd = self.numel() / (kb * kmid);
    Tensor out = empty_like(self, std::nullopt);
    draw_elt_addcmul_bf16(self.const_data_ptr(), tensor1.const_data_ptr(), t2c.const_data_ptr(),
                          out.data_ptr(), kb, kmid, kd, t2_form,
                          stream());
    return out;
  }
  throw std::runtime_error("addcmul: unsupported form (claimed: dense bf16 CUDA [B,mid,d]), got " + form_of(self) + " / " + form_of(tensor1) + " / " + form_of(tensor2));
}

void addcmul_into(Tensor &self, const Tensor &tensor1, const Tensor &tensor2) {
  const int t2_form = addcmul_t2_form(self, tensor2);
  const bool t1_ok = tensor1.is_cuda() && tensor1.scalar_type() == DType::BFloat16;
  if (t1_ok && t2_form >= 0 && (self.dim() == 3 || self.dim() == 4) &&
      self.scalar_type() == DType::BFloat16 && self.numel() > 0) {
    ++stats().addcmul;
    const Tensor t2c = tensor2.is_contiguous() ? tensor2 : tensor2.contiguous();
    const int64_t kb = self.size(0);
    const int64_t kmid = self.size(1);
    const int64_t kd = self.numel() / (kb * kmid);
    if (self.is_contiguous()) {
      const Tensor t1c = tensor1.is_contiguous() ? tensor1 : tensor1.contiguous();
      draw_elt_addcmul_bf16(self.const_data_ptr(), t1c.const_data_ptr(), t2c.const_data_ptr(),
                            self.data_ptr(), kb, kmid, kd, t2_form,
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
                          stage.data_ptr(), kb, kmid, kd, t2_form,
                          stream());
    Tensor alias = self;
    copy_into(alias, stage);
    return;
  }
  // The fp32 promoted form (the vision rope injection: result_type(bf16,
  // fp32) = fp32 - self fp32 (the tt*diag product), t1 the bf16 hidden slice,
  // t2 the fp32 matrix column): t1 widens exactly, the product rounds, then
  // the add rounds - ATen's two-rounding fp32 walk. The flattened walk is
  // form-1 everywhere, so the bf16 arm's t2-form table has no say here.
  const bool f32_ok = self.is_cuda() && self.scalar_type() == DType::Float &&
                      self.dim() >= 3 && self.numel() > 0 && tensor1.is_cuda() &&
                      tensor2.is_cuda() && tensor2.scalar_type() == DType::Float &&
                      (tensor1.scalar_type() == DType::BFloat16 ||
                       tensor1.scalar_type() == DType::Float);
  if (f32_ok) {
    ++stats().addcmul;
    // The general fp32 walk: self's broadcast shape, t1/t2 materialized into
    // it (pure placement byte moves for the strided views), then a flattened
    // form-1 fma pass - elementwise, so the staging is bitwise the ATen
    // TensorIterator walk for every dimensionality.
    // bcast_shape takes Tensors, so the pair-of-pairs walk is inline here.
    const int64_t nd = std::max({self.dim(), tensor1.dim(), tensor2.dim()});
    std::vector<int64_t> shape(static_cast<size_t>(nd), 1);
    for (int64_t d = 1; d <= nd; d++) {
      const int64_t ss[3] = {d <= self.dim() ? self.size(self.dim() - d) : 1,
                             d <= tensor1.dim() ? tensor1.size(tensor1.dim() - d) : 1,
                             d <= tensor2.dim() ? tensor2.size(tensor2.dim() - d) : 1};
      const int64_t m = std::max({ss[0], ss[1], ss[2]});
      if (ss[0] != m && ss[0] != 1) throw std::runtime_error("addcmul_: shape mismatch");
      if (ss[1] != m && ss[1] != 1) throw std::runtime_error("addcmul_: shape mismatch");
      if (ss[2] != m && ss[2] != 1) throw std::runtime_error("addcmul_: shape mismatch");
      shape[static_cast<size_t>(nd - static_cast<size_t>(d))] = m;
    }
    Tensor sc = self.is_contiguous() ? self : self.contiguous();
    Tensor t1c = tensor1.contiguous().to(DType::Float);
    Tensor t2c = tensor2.contiguous();
    Tensor aa = sc.sizes() == IntArrayRef(shape) ? sc : fam::bcast_materialize(sc, shape);
    Tensor bb1 = t1c.sizes() == IntArrayRef(shape) ? t1c : fam::bcast_materialize(t1c, shape);
    Tensor bb2 = t2c.sizes() == IntArrayRef(shape) ? t2c : fam::bcast_materialize(t2c, shape);
    const int64_t total = aa.numel();
    if (self.is_contiguous() && aa.sizes() == self.sizes()) {
      draw_elt_addcmul_f32(aa.const_data_ptr(), bb1.const_data_ptr(), bb2.const_data_ptr(),
                           self.data_ptr(), 1, 1, total, 1, stream());
      return;
    }
    Tensor lin = empty(aa.sizes(), aa.options());
    draw_elt_addcmul_f32(aa.const_data_ptr(), bb1.const_data_ptr(), bb2.const_data_ptr(),
                         lin.data_ptr(), 1, 1, total, 1, stream());
    Tensor alias = self;
    copy_into(alias, lin);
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
  // The CL walk: the same flat kernel over the channels-last storage order -
  // a per-element op's value is layout-free, so the output takes the input's
  // CL layout instead of staging through a contiguous line.
  const auto cl = cl_format_of(x);
  if (x.numel() > 0 && cl && ew_dtype_ok(x.scalar_type())) {
    ++stats().silu;
    Tensor out = empty_like(x, cl);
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
  const bool cpu_claimable = gate.numel() > 0 && same && gate.is_cpu() && up.is_cpu() &&
                             gate.is_contiguous() && up.is_contiguous() &&
                             gate.scalar_type() == up.scalar_type();
  if (cpu_claimable && gate.scalar_type() == DType::BFloat16) {
    // at::silu(gate).mul_(up) on CPU bf16: silu's fp32 opmath rounds to the
    // gate's bf16 store, then the mul promotes and rounds again - per-element
    // IEEE ops, order-free.
    ++stats().silu_mul;
    Tensor out = empty_like(gate, std::nullopt);
    const uint16_t *gp = reinterpret_cast<const uint16_t *>(gate.const_data_ptr());
    const uint16_t *upp = reinterpret_cast<const uint16_t *>(up.const_data_ptr());
    uint16_t *op = reinterpret_cast<uint16_t *>(out.data_ptr());
    for (int64_t i = 0; i < gate.numel(); i++) {
      const float g = draw::host_bf16_to_f32(gp[i]);
      const float sv = g / (1.0f + std::exp(-g));
      const float u = draw::host_bf16_to_f32(upp[i]);
      op[i] = draw::host_f32_to_bf16(draw::host_bf16_to_f32(draw::host_f32_to_bf16(sv)) * u);
    }
    return out;
  }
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
  // The mask contract's CPU DiT (test_dit_mask's build_sequence txt projection)
  // runs the tanh gelu on CPU: ATen's GeluTanhFunctor computes in opmath fp32
  // (kAlpha = M_SQRT1_2, kKappa = 0.044715) and rounds back - bf16 widens
  // exactly, one std::tanh per element.
  if (x.is_cpu() && x.is_contiguous() && x.numel() > 0 &&
      (x.scalar_type() == DType::Float || x.scalar_type() == DType::BFloat16)) {
    ++stats().gelu;
    Tensor out = empty_like(x, std::nullopt);
    const float kalpha = static_cast<float>(M_SQRT1_2);
    if (x.scalar_type() == DType::Float) {
      const float *ip = x.const_data_ptr<float>();
      float *op = out.data_ptr<float>();
      for (int64_t i = 0; i < x.numel(); i++) {
        const float v = ip[i];
        const float t = std::tanh(kalpha * (v + 0.044715f * v * v * v));
        op[i] = 0.5f * v * (1.0f + t);
      }
    } else {
      const uint16_t *ip = reinterpret_cast<const uint16_t *>(x.const_data_ptr());
      uint16_t *op = reinterpret_cast<uint16_t *>(out.data_ptr());
      for (int64_t i = 0; i < x.numel(); i++) {
        const float v = host_bf16_to_f32(ip[i]);
        const float t = std::tanh(kalpha * (v + 0.044715f * v * v * v));
        op[i] = host_f32_to_bf16(0.5f * v * (1.0f + t));
      }
    }
    return out;
  }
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
  // A strided input rides the contiguous staging line (a value-neutral byte
  // move for an elementwise walk); the output propagates a dense
  // non-overlapping input's layout through ew_out_like.
  if (x.numel() > 0 && x.is_cuda() &&
      (x.scalar_type() == DType::BFloat16 || x.scalar_type() == DType::Float ||
       x.scalar_type() == DType::Half)) {
    ++stats().tanh;
    const Tensor xc = x.is_contiguous() ? x : x.contiguous();
    Tensor lin = empty_like(xc, std::nullopt);
    draw_ew_unary(xc.const_data_ptr(), lin.data_ptr(), xc.numel(), 12,
                  dtype_code(xc.scalar_type()), stream());
    if (x.is_contiguous()) return lin;
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, lin);
    return out;
  }
  throw std::runtime_error("tanh: unsupported form (claimed: dense bf16/fp32/f16 CUDA), got " +
                           form_of(x));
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
// The trailing-dim broadcast: b's non-1 dims are exactly a's trailing dims, so
// the flat C-order index's low bits ARE b's index - out[i] = a[i] op b[i %
// b.numel()], the same values the bcast materialization tiles without its full
// round trip (the TE rope's (2560,)/(1,2560) against (9728,2560) used to move
// 95 MB per layer). Both sides must already be contiguous.
bool tail_bcast(const Tensor &a, const Tensor &b) {
  if (b.numel() <= 1 || b.numel() == a.numel()) return false;
  const int64_t bd = b.dim();
  if (bd == 0 || bd > a.dim()) return false;
  int64_t trail = 1;
  int64_t j = bd - 1;
  for (; j >= 0; j--) {
    const int64_t bs = b.size(j);
    if (bs != a.size(a.dim() - bd + j)) break;
    trail *= bs;
  }
  for (; j >= 0; j--) {
    if (b.size(j) != 1) return false;
  }
  return trail == b.numel() && a.numel() % b.numel() == 0;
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
  const bool tail = !same && tail_bcast(ac, bc2);
  if (ac.numel() > 0 && dense_any(ac) && dense_any(bc2) &&
      ac.scalar_type() == bc2.scalar_type() && (same || tail || add_bc.has_value())) {
    ++stats().add;
    Tensor aa = ac, bb = bc2;
    if (!tail && add_bc.has_value()) {
      aa = bcast_materialize(ac, *add_bc);
      bb = bcast_materialize(bc2, *add_bc);
    }
    Tensor out = empty_like(aa, std::nullopt);
    if (tail) {
      // db != n: the kernel's b operand cycles with bb.numel() - the
      // materialization's tiling, inline.
      draw_ew_binary(aa.const_data_ptr(), bb.const_data_ptr(), out.data_ptr(), aa.numel(),
                     aa.numel(), bb.numel(), 0, dtype_code(aa.scalar_type()), stream());
      return out;
    }
    draw_elt_add_code(aa.const_data_ptr(), bb.const_data_ptr(), out.data_ptr(), aa.numel(),
                      dtype_code(aa.scalar_type()), stream());
    return out;
  }
  throw std::runtime_error("add: unsupported form (claimed: dense same-shape bf16/fp32/f16 CUDA), got " + form_of(a) + " / " + form_of(b));
}

void add_into(Tensor &self, const Tensor &other) {
  // The CL in-place walk: self in the channels-last storage order (full frames
  // and H-narrowed strip windows alike). Two operand forms ride the flat
  // kernels directly - both sides then share one storage order, so the values
  // land in place with zero staging:
  //  - same-shape other also CL-laid (the strip accumulate dst += conv rows),
  //  - a channel-cycle other (numel == C: the conv bias (1,C,1,1)/(C,) forms;
  //    in flat CL order the channel index is i % C, which is the kernel's db
  //    cycle).
  const auto self_cl = cl_format_of(self);
  if (self_cl && self.numel() > 0 && ew_dtype_ok(self.scalar_type()) &&
      self.scalar_type() == other.scalar_type() && other.numel() > 0) {
    const bool same_sh = self.dim() == other.dim() && [&] {
      for (int64_t d = 0; d < self.dim(); d++) {
        if (self.size(d) != other.size(d)) return false;
      }
      return true;
    }();
    if (same_sh && cl_format_of(other)) {
      ++stats().add;
      draw_ew_binary(self.const_data_ptr(), other.const_data_ptr(), self.data_ptr(),
                     self.numel(), self.numel(), self.numel(), 0,
                     dtype_code(self.scalar_type()), stream());
      return;
    }
    if (!same_sh && other.is_contiguous() && other.numel() == self.size(1)) {
      ++stats().add;
      draw_ew_binary(self.const_data_ptr(), other.const_data_ptr(), self.data_ptr(),
                     self.numel(), self.numel(), other.numel(), 0,
                     dtype_code(self.scalar_type()), stream());
      return;
    }
  }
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
      // The trailing-dim broadcast rides the kernel's db cycling directly -
      // the materialization's tiling, without the round trip.
      Tensor oc = other.is_contiguous() ? other : other.contiguous();
      if (self.is_contiguous() && tail_bcast(self, oc)) {
        ++stats().add;
        draw_ew_binary(self.const_data_ptr(), oc.const_data_ptr(), self.data_ptr(),
                       self.numel(), self.numel(), oc.numel(), 0,
                       dtype_code(self.scalar_type()), stream());
        return;
      }
      const auto shape = bcast_shape(self, other);
      if (shape.has_value() && *shape == self.sizes().vec()) {
        Tensor full_other = bcast_materialize(other, *shape);
        if (dense_any(self) && dense_any(full_other)) {
          ++stats().add;
          draw_elt_add_code(self.const_data_ptr(), full_other.const_data_ptr(), self.data_ptr(),
                            self.numel(), dtype_code(self.scalar_type()), stream());
          return;
        }
        // A strided self (the conv's channels-last output bias add): stage to
        // a contiguous line, run the same kernel, scatter back - every
        // element reads/writes exactly once, bitwise the direct walk.
        if (self.is_cuda() && dense_any(full_other)) {
          ++stats().add;
          Tensor stage = empty(self.sizes(), self.options());
          Tensor dst = stage;
          copy_into(dst, self);
          draw_elt_add_code(stage.const_data_ptr(), full_other.const_data_ptr(), stage.data_ptr(),
                            stage.numel(), dtype_code(self.scalar_type()), stream());
          Tensor alias = self;
          copy_into(alias, stage);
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
    // Elementwise in-place over strided views: one pass through the generic
    // strided kernel (out strides = self's) for the ew dtypes - the values are
    // the direct walk's (per-element op, layout-free), without the staging
    // round trip. Other dtypes keep the contiguous-temp dance below.
    if (ew_dtype_ok(self.scalar_type()) && self.dim() <= 8 && self.numel() > 0 &&
        self.scalar_type() == other.scalar_type()) {
      ++stats().add;
      const auto pack_strides = [](const Tensor &t) {
        CreateArr8 a;
        for (size_t i = 0; i < 16; i++) {
          a.v[i] = static_cast<int64_t>(i) < t.dim() ? t.stride(static_cast<int64_t>(i)) : 0;
        }
        return a;
      };
      CreateArr8 s_str = pack_strides(self), o_str = pack_strides(other);
      CreateArr8 sz{};
      for (size_t i = 0; i < 16; i++) {
        sz.v[i] = static_cast<int64_t>(i) < self.dim() ? self.size(static_cast<int64_t>(i)) : 0;
      }
      draw_ew_strided(self.const_data_ptr(), s_str, other.const_data_ptr(), o_str,
                      self.data_ptr(), s_str, sz, static_cast<int>(self.dim()), 0,
                      dtype_code(self.scalar_type()), self.numel(), stream());
      return;
    }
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
  // move - elementwise sub is stride-free in value). The CPU fp32 broadcast
  // form (the sampler's CPU probes): dense_any covers CUDA only, so the CPU
  // pair gets its own exact host walk below.
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc2 = b.is_contiguous() ? b : b.contiguous();
  if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Float &&
      b.scalar_type() == DType::Float && ac.numel() > 0 && bc2.numel() > 0) {
    ++stats().sub;
    const auto shape = ac.numel() == bc2.numel() ? std::nullopt : bcast_shape(ac, bc2);
    Tensor aa = ac, bb = bc2;
    if (shape.has_value()) {
      aa = bcast_materialize(ac, *shape);
      bb = bcast_materialize(bc2, *shape);
    }
    Tensor lin = empty(aa.sizes(), aa.options());
    const float *ap = aa.const_data_ptr<float>();
    const float *bp = bb.const_data_ptr<float>();
    float *op = lin.data_ptr<float>();
    const int64_t db = bb.numel();
    for (int64_t i = 0; i < aa.numel(); i++) op[i] = ap[i] - bp[db == 1 ? 0 : i];
    return lin;
  }
  const bool bc = bc2.numel() == 1 || bc2.numel() == ac.numel();
  const bool tail = !bc && tail_bcast(ac, bc2);
  const auto shape = (bc || tail) ? std::nullopt : bcast_shape(ac, bc2);
  if (dense_any(ac) && dense_any(bc2) && ac.numel() > 0 &&
      ac.scalar_type() == bc2.scalar_type() && (bc || tail || shape.has_value())) {
    ++stats().sub;
    Tensor aa = ac, bb = bc2;
    if (!tail && shape.has_value()) {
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
  const bool tail_bc = !broadcast && !same2 && !gamma_bc && tail_bcast(ac, bc2) && ac.is_cuda();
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
  // The rope table's CPU mixed pair: fp32 positions x fp64 omega - ATen's
  // TensorIterator promotes both to double (the widening is exact) and
  // multiplies there, so the host loop in double is bitwise the walk.
  if (a.is_cpu() && b.is_cpu() && ac.numel() > 0 && bc2.numel() > 0 &&
      ((a.scalar_type() == DType::Float && b.scalar_type() == DType::Double) ||
       (a.scalar_type() == DType::Double && b.scalar_type() == DType::Float)) &&
      (same2 || bc_shape.has_value() ||
       (broadcast && (ac.numel() == 1 || bc2.numel() == 1)))) {
    ++stats().mul;
    Tensor aa = bcast_materialize(ac.to(DType::Double),
                                  bc_shape.has_value() ? *bc_shape
                                                       : (bc2.numel() == 1 ? ac.sizes().vec()
                                                                           : bc2.sizes().vec()));
    Tensor bb = bcast_materialize(bc2.to(DType::Double), aa.sizes().vec());
    Tensor out = empty(aa.sizes(), TensorOptions().dtype_(DType::Double).device_(kCPU));
    const double *ap = aa.const_data_ptr<double>();
    const double *bp = bb.const_data_ptr<double>();
    double *op = out.data_ptr<double>();
    for (int64_t i = 0; i < aa.numel(); i++) op[i] = ap[i] * bp[i];
    return out;
  }
  // The production CPU form (the tiled decode's ps * mask feather weighting):
  // one IEEE mul per element, so the host loop is bitwise the ATen walk in any
  // order; a strided side rides the contiguous staging line both ways.
  if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::Float &&
      b.scalar_type() == DType::Float && ac.numel() > 0 && bc2.numel() > 0 &&
      (same2 || bc_shape.has_value() ||
       (broadcast && (ac.numel() == 1 || bc2.numel() == 1)))) {
    ++stats().mul;
    Tensor aa = bcast_materialize(ac, bc_shape.has_value() ? *bc_shape
                                                           : (bc2.numel() == 1 ? ac.sizes().vec()
                                                                               : bc2.sizes().vec()));
    Tensor bb = bcast_materialize(bc2, aa.sizes().vec());
    Tensor out = empty(aa.sizes(), TensorOptions().dtype_(DType::Float).device_(kCPU));
    const float *ap = aa.const_data_ptr<float>();
    const float *bp = bb.const_data_ptr<float>();
    float *op = out.data_ptr<float>();
    for (int64_t i = 0; i < aa.numel(); i++) op[i] = ap[i] * bp[i];
    return out;
  }
  const bool claim = dense_any(ac) && dense_any(bc2) && ac.numel() > 0 && bc2.numel() > 0 &&
                     ac.scalar_type() == bc2.scalar_type() &&
                     (broadcast || same2 || gamma_bc || tail_bc || bc_shape.has_value());
  if (!claim) {
    throw std::runtime_error("mul: unsupported form (claimed: dense same-dtype fp32/bf16/f16 CUDA), got " + form_of(ac) + " / " + form_of(bc2));
  }
  ++stats().mul;
  if (tail_bc) {
    // The b operand cycles with its own numel in the kernel (db) - the
    // materialization's tiling, without the round trip.
    Tensor out = empty_like(ac, std::nullopt);
    draw_ew_binary(ac.const_data_ptr(), bc2.const_data_ptr(), out.data_ptr(), ac.numel(),
                   ac.numel(), bc2.numel(), 2, dtype_code(ac.scalar_type()), stream());
    return out;
  }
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
  // The quant_rowwise row-scale form: b (M,1,...,1) against a (M,...) - the
  // gamma index i / spatial rides the shared per-row broadcast kernel.
  const bool row_bc = a.dim() == b.dim() && a.dim() >= 2 && b.size(0) == a.size(0) && [&] {
    for (int64_t d = 1; d < b.dim(); d++) {
      if (b.size(d) != 1) return false;
    }
    return true;
  }() && a.numel() % b.numel() == 0;
  // The spatial-norm form: b (B,C,1,...,1) against a (B,C,...) - the qwen VAE
  // rms divides by the per-channel spatial statistic; the gamma kernel's
  // b[i / spatial] index is exactly the (B,C) block structure.
  const bool gamma_bc = a.dim() == b.dim() && a.dim() >= 2 && b.size(0) == a.size(0) &&
                        b.size(1) == a.size(1) && [&] {
                          for (int64_t d = 2; d < b.dim(); d++) {
                            if (b.size(d) != 1) return false;
                          }
                          return true;
                        }() && a.numel() % b.numel() == 0;
  // Elementwise division is order-free, so materializing a non-contiguous
  // operand first is bitwise the ATen walk on the original strides.
  Tensor ac = a.is_contiguous() ? a : a.contiguous();
  Tensor bc_ = b.is_contiguous() ? b : b.contiguous();
  if (dense_any(ac) && dense_any(bc_) && ac.numel() > 0 &&
      ac.scalar_type() == bc_.scalar_type() &&
      (bc_.numel() == 1 || bc_.numel() == ac.numel() || channel_bc || row_bc || gamma_bc)) {
    ++stats().div;
    if (row_bc && bc_.numel() != 1 && bc_.numel() != ac.numel()) {
      Tensor out = empty_like(ac, std::nullopt);
      draw_ew_binary_gamma(ac.const_data_ptr(), bc_.const_data_ptr(), out.data_ptr(), ac.numel(),
                           bc_.numel(), ac.numel() / bc_.numel(), 3,
                           dtype_code(ac.scalar_type()), stream());
      return out;
    }
    if (gamma_bc && bc_.numel() != 1 && bc_.numel() != ac.numel()) {
      Tensor out = empty_like(ac, std::nullopt);
      draw_ew_binary_gamma(ac.const_data_ptr(), bc_.const_data_ptr(), out.data_ptr(), ac.numel(),
                           bc_.numel(), ac.numel() / bc_.numel(), 3,
                           dtype_code(ac.scalar_type()), stream());
      return out;
    }
    Tensor out = empty_like(ac, std::nullopt);
    const int64_t db = bc_.numel() == 1
                           ? 1
                           : (bc_.numel() == ac.numel() ? ac.numel() : bc_.numel());
    draw_ew_binary(ac.const_data_ptr(), bc_.const_data_ptr(), out.data_ptr(), ac.numel(),
                   ac.numel(), db, 3, dtype_code(ac.scalar_type()), stream());
    return out;
  }
  // The production CPU form (the tiled decode's out.div_(out_div) and the
  // sampler's CPU probes): one IEEE true division per element, staged through
  // contiguous lines when strided.

  const auto cpu_bc = bc_.numel() == 1 || bc_.numel() == ac.numel()
                          ? std::nullopt
                          : bcast_shape(ac, bc_);
  // The CPU bf16 broadcast (the quant probes' x.div(s_math) on bf16): the
  // widening walk, exact per element.
  if (a.is_cpu() && b.is_cpu() && a.scalar_type() == DType::BFloat16 &&
      b.scalar_type() == DType::BFloat16 && ac.numel() > 0 && bc_.numel() > 0 &&
      (bc_.numel() == 1 || bc_.numel() == ac.numel() || cpu_bc.has_value())) {
    ++stats().div;
    Tensor aa = bcast_materialize(ac, cpu_bc.has_value() ? *cpu_bc : ac.sizes().vec());
    Tensor bb = bcast_materialize(bc_, cpu_bc.has_value() ? *cpu_bc : bc_.sizes().vec());
    Tensor out = empty(aa.sizes(), TensorOptions().dtype_(DType::BFloat16).device_(kCPU));
    const uint16_t *ap = reinterpret_cast<const uint16_t *>(aa.const_data_ptr());
    const uint16_t *bp = reinterpret_cast<const uint16_t *>(bb.const_data_ptr());
    uint16_t *op = reinterpret_cast<uint16_t *>(out.data_ptr());
    const int64_t db = bb.numel();
    for (int64_t i = 0; i < aa.numel(); i++) {
      op[i] = host_f32_to_bf16(host_bf16_to_f32(ap[i]) / host_bf16_to_f32(bp[db == 1 ? 0 : i]));
    }
    return out;
  }
  if (a.is_cpu() && b.is_cpu() && ac.scalar_type() == DType::Float &&
      bc_.scalar_type() == DType::Float && ac.numel() > 0 &&
      (bc_.numel() == 1 || bc_.numel() == ac.numel() || cpu_bc.has_value())) {
    ++stats().div;
    Tensor aa = ac.is_contiguous() ? ac : [&] {
      Tensor t = empty(ac.sizes(), ac.options());
      Tensor d = t;
      copy_into(d, ac);
      return t;
    }();
    Tensor bb = bc_.is_contiguous() ? bc_ : [&] {
      Tensor t = empty(bc_.sizes(), bc_.options());
      Tensor d = t;
      copy_into(d, bc_);
      return t;
    }();
    if (cpu_bc.has_value()) {
      // The general CPU broadcast (the sampler's sigma divisor probe):
      // bcast_materialize is a pure placement byte move and the IEEE divide
      // is exact per element, so the host loop is bitwise the ATen walk.
      Tensor aa = bcast_materialize(ac, *cpu_bc);
      Tensor bb = bcast_materialize(bc_, *cpu_bc);
      Tensor out = empty(aa.sizes(), TensorOptions().dtype_(DType::Float).device_(kCPU));
      const float *ap2 = aa.const_data_ptr<float>();
      const float *bp2 = bb.const_data_ptr<float>();
      float *op2 = out.data_ptr<float>();
      for (int64_t i = 0; i < aa.numel(); i++) op2[i] = ap2[i] / bp2[i];
      return out;
    }
    Tensor out = empty(ac.sizes(), TensorOptions().dtype_(DType::Float).device_(kCPU));
    const float *ap = aa.const_data_ptr<float>();
    const float *bp = bb.const_data_ptr<float>();
    float *op = out.data_ptr<float>();
    const int64_t db = bb.numel();
    for (int64_t i = 0; i < ac.numel(); i++) op[i] = ap[i] / bp[db == 1 ? 0 : i];
    if (!a.is_contiguous() || !std::equal(a.sizes().begin(), a.sizes().end(),
                                          out.sizes().begin()) || !out.is_contiguous()) {
      Tensor staged = ew_out_like(a);
      Tensor d = staged;
      copy_into(d, out);
      return staged;
    }
    return out;
  }
  throw std::runtime_error("div: unsupported form (claimed: dense fp32/bf16/f16 CUDA, [1]/ch/row bc), got " + form_of(a) + " / " + form_of(b));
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
  // The CPU fp32 form (the quant probes build the bounds host-side): one
  // fminf/fmaxf per element - exact, any walk order. The bounds ride either
  // the [1] scalar form or the same-shape elementwise form (quant_rowwise's
  // per-row clamp(amn, amax, +inf)).
  if (x.is_cpu() && lo.is_cpu() && hi.is_cpu() && x.scalar_type() == DType::Float &&
      lo.scalar_type() == DType::Float && hi.scalar_type() == DType::Float &&
      x.numel() > 0 && x.is_contiguous() &&
      (lo.numel() == 1 || lo.sizes() == x.sizes()) &&
      (hi.numel() == 1 || hi.sizes() == x.sizes())) {
    ++stats().clamp;
    Tensor lin = empty(x.sizes(), x.options());
    const float *xp = x.const_data_ptr<float>();
    const float *lp = lo.const_data_ptr<float>();
    const float *hp = hi.const_data_ptr<float>();
    float *op = lin.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); i++) {
      float v = xp[i];
      v = v < lp[lo.numel() == 1 ? 0 : i] ? lp[lo.numel() == 1 ? 0 : i] : v;
      op[i] = v > hp[hi.numel() == 1 ? 0 : i] ? hp[hi.numel() == 1 ? 0 : i] : v;
    }
    return lin;
  }
  Tensor xc = x.is_contiguous() ? x : x.contiguous();
  Tensor loc = lo.is_contiguous() ? lo : lo.contiguous();
  Tensor hic = hi.is_contiguous() ? hi : hi.contiguous();
  // The elementwise-bounds CUDA form (quant_rowwise's clamp(amn, amax, +inf)):
  // the elementwise clamp kernel reads lo[i], hi[i] per element - fminf/fmaxf
  // per element is exact, so the result is bitwise the ATen broadcast.
  if (x.is_cuda() && dense_f32(xc) && dense_f32(loc) && dense_f32(hic) && xc.numel() > 0 &&
      (loc.numel() == 1 || loc.sizes() == xc.sizes()) &&
      (hic.numel() == 1 || hic.sizes() == xc.sizes())) {
    ++stats().clamp;
    Tensor lin = empty_like(xc, std::nullopt);
    if (loc.numel() == 1 && hic.numel() == 1) {
      draw_elt_clamp_f32(xc.const_data_ptr(), loc.const_data_ptr(), hic.const_data_ptr(),
                         lin.data_ptr(), xc.numel(), stream());
    } else {
      draw_elt_clamp_ew_f32(xc.const_data_ptr(), loc.contiguous().const_data_ptr(),
                            hic.contiguous().const_data_ptr(), lin.data_ptr(), xc.numel(),
                            stream());
    }
    if (x.is_contiguous()) return lin;
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, lin);
    return out;
  }
  // The CPU fp32 form (the quant probes build the bounds host-side): one
  // fminf/fmaxf per element - exact, any walk order.
  if (x.is_cpu() && lo.is_cpu() && hi.is_cpu() && x.scalar_type() == DType::Float &&
      lo.scalar_type() == DType::Float && hi.scalar_type() == DType::Float &&
      x.numel() > 0 && x.is_contiguous() &&
      (lo.numel() == 1 || lo.sizes() == x.sizes()) &&
      (hi.numel() == 1 || hi.sizes() == x.sizes())) {
    ++stats().clamp;
    Tensor lin = empty(x.sizes(), x.options());
    const float *xp = x.const_data_ptr<float>();
    const float *lp = lo.const_data_ptr<float>();
    const float *hp = hi.const_data_ptr<float>();
    float *op = lin.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); i++) {
      float v = xp[i];
      const float l = lp[lo.numel() == 1 ? 0 : i];
      const float h = hp[hi.numel() == 1 ? 0 : i];
      v = v < l ? l : v;
      op[i] = v > h ? h : v;
    }
    return lin;
  }
  throw std::runtime_error("clamp: unsupported form (claimed: dense fp32 CUDA, [1] bounds), got " +
                           form_of(x) + " / " + form_of(lo) + " / " + form_of(hi));
}

Tensor where(const Tensor &mask, const Tensor &broadcast_a, const Tensor &b) {
  // Same-shape dense select (quant_rowwise's tiny-substitution where): one
  // bool byte per element, pure select, bitwise in any traversal.
  if (mask.is_cuda() && mask.is_contiguous() && mask.scalar_type() == DType::Bool &&
      broadcast_a.is_cuda() && broadcast_a.is_contiguous() && b.is_cuda() && b.is_contiguous() &&
      dense_bf16(b) && b.numel() > 0 && mask.numel() == b.numel() &&
      broadcast_a.numel() == b.numel()) {
    ++stats().where;
    Tensor out = empty_like(b, std::nullopt);
    draw_where_dense(mask.const_data_ptr(), broadcast_a.const_data_ptr(), b.const_data_ptr(),
                     out.data_ptr(), b.numel(), b.numel(), b.numel(),
                     dtype_code(b.scalar_type()), stream());
    return out;
  }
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
  const bool cpu_bf16_ok =
      x.is_cpu() && x.is_contiguous() && x.scalar_type() == DType::BFloat16;
  const bool cpu_ok = x.is_cpu() && x.scalar_type() == DType::Float;
  // The CPU rope table's fp64 tail (embed_nd's cos/sin pair before the float
  // downcast): the walk is fp64 std:: math per element - the 1e-6 gate that
  // consumes the table absorbs ATen's vectorized-vs-scalar libm difference.
  const bool cpu_f64_ok = x.is_cpu() && x.scalar_type() == DType::Double;
  if (!cuda_ok && !cpu_ok && !cpu_bf16_ok && !cpu_f64_ok) {
    throw std::runtime_error("unary: unsupported form (claimed: dense fp32/bf16/f16/f64 CUDA or fp32 CPU), got " + form_of(x));
  }
  if (cpu_f64_ok) {
    ++stats().cpu;
    Tensor lin = x.is_contiguous() ? x : empty(x.sizes(), x.options());
    if (!x.is_contiguous()) {
      Tensor dst_lin = lin;
      copy_into(dst_lin, x);
    }
    Tensor out = x.is_contiguous() ? empty(x.sizes(), x.options()) : ew_out_like(x);
    const double *ip = lin.const_data_ptr<double>();
    double *dp = out.data_ptr<double>();
    for (int64_t i = 0; i < x.numel(); i++) {
      const double a = ip[i];
      double r = a;
      switch (op) {
        case UOp::Cos: r = std::cos(a); break;
        case UOp::Sin: r = std::sin(a); break;
        case UOp::Exp: r = std::exp(a); break;
        case UOp::Sqrt: r = std::sqrt(a); break;
        case UOp::Abs: r = std::fabs(a); break;
        case UOp::Neg: r = -a; break;
        default: break;
      }
      dp[i] = r;
    }
    return out;
  }
  // The CPU strided fp32 view (te_freqs_cis's transposed emb): ATen's
  // TensorIterator leaves strided inputs on the scalar path - std:: per
  // element, bitwise - so gather, apply, and lay the output out through the
  // ATen layout-propagation walk.
  if (x.is_cpu() && !x.is_contiguous() && x.scalar_type() == DType::Float) {
    ++stats().cpu;
    Tensor lin = empty(x.sizes(), x.options());
    Tensor dst_lin = lin;
    copy_into(dst_lin, x);
    Tensor tmp = empty(x.sizes(), x.options());
    const float *ip = lin.const_data_ptr<float>();
    float *tp = tmp.data_ptr<float>();
    for (int64_t i = 0; i < x.numel(); i++) {
      const float a = ip[i];
      float r = 0.0f;
      switch (op) {
        case UOp::Cos: r = std::cos(a); break;
        case UOp::Sin: r = std::sin(a); break;
        case UOp::Exp: r = std::exp(a); break;
        case UOp::Sqrt: r = std::sqrt(a); break;
        case UOp::Rsqrt: r = 1.0f / std::sqrt(a); break;
        case UOp::Round: r = std::nearbyint(a); break;
        case UOp::Floor: r = std::floor(a); break;
        case UOp::Abs: r = std::fabs(a); break;
        case UOp::Neg: r = -a; break;
      }
      tp[i] = r;
    }
    Tensor out = ew_out_like(x);
    Tensor dst = out;
    copy_into(dst, tmp);
    return out;
  }
  if (cpu_bf16_ok) {
    // The quant probes' t.round_() on bf16: widen fp32, apply, round back -
    // ATen's CPU bf16 unary walk.
    ++stats().unary;
    Tensor out = empty_like(x, std::nullopt);
    const uint16_t *ip = reinterpret_cast<const uint16_t *>(x.const_data_ptr());
    uint16_t *obp = reinterpret_cast<uint16_t *>(out.data_ptr());
    for (int64_t i = 0; i < x.numel(); i++) {
      const float a = host_bf16_to_f32(ip[i]);
      float r = 0.0f;
      switch (op) {
        case UOp::Round: r = std::nearbyint(a); break;
        case UOp::Floor: r = std::floor(a); break;
        case UOp::Abs: r = std::fabs(a); break;
        case UOp::Neg: r = -a; break;
        case UOp::Cos: r = std::cos(a); break;
        case UOp::Sin: r = std::sin(a); break;
        case UOp::Exp: r = std::exp(a); break;
        case UOp::Sqrt: r = std::sqrt(a); break;
        case UOp::Rsqrt: r = 1.0f / std::sqrt(a); break;
      }
      obp[i] = host_f32_to_bf16(r);
    }
    return out;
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
  if (x.is_contiguous()) {
    ++stats().unary;
    Tensor out = empty_like(x, std::nullopt);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), static_cast<int>(op),
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  // The CL walk (see silu): flat kernel over the channels-last storage order,
  // CL-strided output - no contiguous staging.
  const auto clu = cl_format_of(x);
  if (clu && ew_dtype_ok(x.scalar_type())) {
    ++stats().unary;
    Tensor out = empty_like(x, clu);
    draw_ew_unary(x.const_data_ptr(), out.data_ptr(), x.numel(), static_cast<int>(op),
                  dtype_code(x.scalar_type()), stream());
    return out;
  }
  // The strided CUDA walk: gather the view to a contiguous line first (the
  // raw-pointer kernel must never read a strided view as flat memory - the
  // rope matrix's neg_sin half rode exactly that misread, off by one row per
  // two), apply, then scatter into the layout-propagated output.
  const Tensor xc = x.is_contiguous() ? x : x.contiguous();
  Tensor lin = empty_like(xc, std::nullopt);
  draw_ew_unary(xc.const_data_ptr(), lin.data_ptr(), xc.numel(), static_cast<int>(op),
                dtype_code(xc.scalar_type()), stream());
  if (x.is_contiguous()) return lin;
  Tensor out = ew_out_like(x);
  Tensor dst = out;
  copy_into(dst, lin);
  return out;
}

Tensor scalar_op(const Tensor &x, double s, SOp op) {
  // The production CPU forms (sigma tables, the encode *2-1, the tiled decode's
  // process_output chain) are fp32 IEEE per-element walks; the CUDA forms ride
  // the kernel. eq returns bool. A strided CPU view rides a contiguous line
  // both ways. The CPU bf16 form (the quant probes' bf16 scale arithmetic)
  // widens to fp32 per element - ATen's CPU bf16 unary/binary walks compute in
  // fp32 the same way.
  if (x.is_cpu() && x.scalar_type() == DType::BFloat16 && x.is_contiguous() && x.numel() > 0) {
    ++stats().cpu;
    const DType out_dtype = op == SOp::Eq ? DType::Bool : x.scalar_type();
    Tensor out = empty(x.sizes(), TensorOptions().dtype_(out_dtype).device_(kCPU));
    const uint16_t *ip = reinterpret_cast<const uint16_t *>(x.const_data_ptr());
    float sv = static_cast<float>(s);
    if (out_dtype == DType::Bool) {
      uint8_t *obp = out.data_ptr<uint8_t>();
      for (int64_t i = 0; i < x.numel(); i++) {
        const float a = host_bf16_to_f32(ip[i]);
        float r;
        switch (op) {
          case SOp::Add: r = a + sv; break;
          case SOp::Sub: r = a - sv; break;
          case SOp::Mul: r = a * sv; break;
          case SOp::Div: r = a / sv; break;
          case SOp::Rsub: r = sv - a; break;
          case SOp::Rdiv: r = sv / a; break;
          case SOp::ClampMin: r = std::max(a, sv); break;
          case SOp::ClampMax: r = std::min(a, sv); break;
          default: r = a == sv ? 1.0f : 0.0f; break;
        }
        obp[i] = r != 0.0f ? 1 : 0;
      }
      return out;
    }
    uint16_t *obp = reinterpret_cast<uint16_t *>(out.data_ptr());
    for (int64_t i = 0; i < x.numel(); i++) {
      const float a = host_bf16_to_f32(ip[i]);
      float r;
      switch (op) {
        case SOp::Add: r = a + sv; break;
        case SOp::Sub: r = a - sv; break;
        case SOp::Mul: r = a * sv; break;
        case SOp::Div: r = a / sv; break;
        case SOp::Rsub: r = sv - a; break;
        case SOp::Rdiv: r = sv / a; break;
        case SOp::ClampMin: r = std::max(a, sv); break;
        case SOp::ClampMax: r = std::min(a, sv); break;
        case SOp::Pow: r = std::pow(a, sv); break;
        case SOp::PowSB: r = std::pow(sv, a); break;
        default: r = a; break;
      }
      obp[i] = host_f32_to_bf16(r);
    }
    return out;
  }
  if (x.is_cpu() && x.scalar_type() == DType::Double && x.numel() > 0) {
    // The fp64 rope tables' scalar ops (1.0 / omega, the sampler's fp64
    // clamps): exact IEEE per element, order-free.
    ++stats().cpu;
    const DType out_dtype = op == SOp::Eq ? DType::Bool : x.scalar_type();
    Tensor lin = empty(x.sizes(), x.options());
    Tensor dst_lin = lin;
    copy_into(dst_lin, x);
    Tensor out = ew_out_like(x);
    const double *ip = lin.const_data_ptr<double>();
    double *dp = out.data_ptr<double>();
    for (int64_t i = 0; i < x.numel(); i++) {
      const double a = ip[i];
      double r;
      switch (op) {
        case SOp::Add: r = a + s; break;
        case SOp::Sub: r = a - s; break;
        case SOp::Mul: r = a * s; break;
        case SOp::Div: r = a / s; break;
        case SOp::Rsub: r = s - a; break;
        case SOp::Rdiv: r = s / a; break;
        case SOp::ClampMin: r = std::max(a, s); break;
        case SOp::ClampMax: r = std::min(a, s); break;
        default: r = a == s ? 1.0 : 0.0; break;
      }
      dp[i] = r;
    }
    if (out_dtype == DType::Bool) {
      Tensor bo = empty(x.sizes(), TensorOptions().dtype_(DType::Bool).device_(x.device()));
      uint8_t *bp = bo.data_ptr<uint8_t>();
      for (int64_t i = 0; i < x.numel(); i++) bp[i] = dp[i] != 0.0 ? 1 : 0;
      return bo;
    }
    return out;
  }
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
  // The integer arms (Long + Int): ATen's add/eq/clamp.Scalar on an int
  // tensor casts the host scalar to the tensor's width and computes in it -
  // exact for the production forms (the mrope slot offsets, the token-id
  // comparisons, the ViT pos-embed floor grid's +1/clamp_max); the other int
  // ops stay unclaimed.
  const DType dt = x.scalar_type();
  const bool int_claimed = x.numel() > 0 && x.is_cuda() && x.is_contiguous() &&
                           (dt == DType::Long || dt == DType::Int) &&
                           (op == SOp::Add || op == SOp::Eq ||
                            (dt == DType::Int &&
                             (op == SOp::ClampMax || op == SOp::ClampMin)));
  if (int_claimed) {
    ++stats().scalar;
    Tensor out = empty(x.sizes(),
                       TensorOptions().dtype_(op == SOp::Eq ? DType::Bool : dt)
                           .device_(x.device()));
    draw_ew_scalar(x.const_data_ptr(), out.data_ptr(), x.numel(), s, static_cast<int>(op),
                   dtype_code(dt), stream());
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
      // div.Scalar's CUDA fold (BinaryDivTrueKernel.cu): a cpu-scalar divisor
      // becomes a reciprocal multiply - fp32 (opmath float) and fp64 fold,
      // bf16/fp16 ride the binary kernel with a true division (probed bitwise
      // against the wheel). Eq returns bool through the same scalar kernel.
      if (op == SOp::Div &&
          (x.scalar_type() == DType::Float || x.scalar_type() == DType::Double)) {
        const double recip = 1.0 / s;
        draw_ew_scalar(x.const_data_ptr(), out.data_ptr(), x.numel(), recip,
                       static_cast<int>(SOp::Mul), dtype_code(x.scalar_type()), stream());
        return out;
      }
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
    if (op == SOp::Div &&
        (x.scalar_type() == DType::Float || x.scalar_type() == DType::Double)) {
      const double recip = 1.0 / s;  // the cpu-scalar divisor fold (see above)
      draw_ew_scalar(lin.const_data_ptr(), tmp.data_ptr(), x.numel(), recip,
                     static_cast<int>(SOp::Mul), dtype_code(x.scalar_type()), stream());
    } else {
      draw_ew_scalar(lin.const_data_ptr(), tmp.data_ptr(), x.numel(), s, static_cast<int>(op),
                     dtype_code(x.scalar_type()), stream());
    }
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
