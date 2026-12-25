// Ported from comfy_kitchen (Apache-2.0) tensor/int8_utils.py and
// backends/eager/quantization.py:719-1081. Every branch below has a line reference to the
// reference implementation; the tolerances in tests/test_quant.cpp exist because the GEMM
// reduction order differs, not because any step was skipped.
#include "quant.h"

#include <ATen/cuda/CUDAContext.h>

#include <cfloat>

#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <tuple>

namespace draw {
namespace {

// int8_utils.py:16-18: a regular Hadamard size must be a power of four, at least 4.
void check_hadamard_size(int size) {
  if (size < 4 || (size & (size - 1)) != 0 || std::fmod(std::log2(size) / 2.0, 1.0) != 0.0) {
    throw std::runtime_error("regular Hadamard size must be a power of 4, got " + std::to_string(size));
  }
}

std::map<std::tuple<int, int8_t, int8_t, int8_t>, at::Tensor> &hadamard_cache() {
  static std::map<std::tuple<int, int8_t, int8_t, int8_t>, at::Tensor> cache;
  return cache;
}

// quantization.py:816-819 replaces a zero scale with the dtype's smallest normal so the
// division cannot produce inf.
// torch.finfo(dtype).tiny: bfloat16 has float32's exponent width, so its smallest normal is
// FLT_MIN; float16's is 2^-14.
double dtype_tiny(at::ScalarType t) {
  switch (t) {
    case at::kHalf: return 0x1p-14;
    case at::kDouble: return std::numeric_limits<double>::min();
    default: return FLT_MIN;
  }
}

// quantization.py:726-743: Turing's cuBLASLt rejects some skinny-N int8 shapes and wants a
// coarser alignment there.
bool cuda_is_turing(c10::DeviceIndex index) {
  static std::map<c10::DeviceIndex, bool> cache;
  const auto it = cache.find(index);
  if (it != cache.end()) return it->second;
  bool turing = false;
  if (auto *prop = at::cuda::getDeviceProperties(index)) {
    turing = (prop->major == 7 && prop->minor == 5);
  }
  cache[index] = turing;
  return turing;
}

int n_alignment(const at::Tensor &a) {
  return (a.is_cuda() && cuda_is_turing(a.device().index())) ? 32 : 8;
}

int round_up(int value, int alignment) { return ((value + alignment - 1) / alignment) * alignment; }

at::Tensor pad_rows(const at::Tensor &t, int64_t rows) {
  if (rows == 0) return t;
  return at::cat({t, at::zeros({rows, t.size(1)}, t.options())}, 0);
}

at::Tensor pad_cols(const at::Tensor &t, int64_t cols) {
  if (cols == 0) return t;
  return at::cat({t, at::zeros({t.size(0), cols}, t.options())}, 1);
}

}  // namespace

at::Tensor hadamard(int n, at::Device device) {
  return hadamard(n, device, at::kFloat);
}

at::Tensor hadamard(int n, at::Device device, at::ScalarType dtype) {
  check_hadamard_size(n);
  const auto key = std::make_tuple(n, static_cast<int8_t>(device.type()),
                                   static_cast<int8_t>(device.index()), static_cast<int8_t>(dtype));
  auto &cache = hadamard_cache();
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  // int8_utils.py:24-36: H4 kroned up to size, then divided by sqrt(size). Every entry is
  // +-1/sqrt(n), which is exact in both fp32 and bf16 for n a power of four, so building in
  // fp32 and casting is the same tensor as building in the target dtype.
  auto h4 = at::tensor({1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1}, at::kFloat).reshape({4, 4});
  at::Tensor h = h4;
  for (int size = 4; size < n; size *= 4) h = at::kron(h, h4);
  h = h / std::sqrt(static_cast<double>(n));
  h = h.to(dtype).to(device).contiguous();
  cache[key] = h;
  return h;
}

at::Tensor rotate_act(const at::Tensor &x, const at::Tensor &h) {
  const int64_t g = h.size(0);
  const int64_t features = x.size(-1);
  if (features % g != 0) {
    throw std::runtime_error("features " + std::to_string(features) + " not divisible by group size " +
                             std::to_string(g));
  }
  // int8_utils.py:56-74: reshape to (-1, groups, g) and matmul by h, in x's dtype.
  at::Tensor grouped = x.reshape({-1, features / g, g});
  return at::matmul(grouped, h.to(grouped.dtype())).reshape(x.sizes());
}

std::pair<at::Tensor, at::Tensor> quant_rowwise(const at::Tensor &x) {
  // quantization.py:873-876.
  at::Tensor abs_max = x.abs().amax(-1, /*keepdim=*/true);
  at::Tensor scale = (abs_max.to(at::kFloat) / 127.0).clamp_min(1e-30);
  // _int8_scale_for_math: the division happens in x's dtype, with the fp32 scale cast down
  // first. Doing it in fp32 instead would round the quotient differently.
  at::Tensor s_math = scale.to(x.dtype());
  s_math = at::where(s_math == 0, at::full_like(s_math, dtype_tiny(x.scalar_type())), s_math);
  // _round_int8: torch.round is round-half-to-even, then clamp to the int8 range.
  at::Tensor q = (x / s_math).round().clamp(-128.0, 127.0).to(at::kChar);
  return {q, scale};
}

at::Tensor int8_mm(const at::Tensor &a, const at::Tensor &bT) {
  TORCH_CHECK(a.dim() == 2 && bT.dim() == 2, "int8_mm needs 2D inputs");
  TORCH_CHECK(a.scalar_type() == at::kChar && bT.scalar_type() == at::kChar, "int8_mm needs int8");
  // quantization.py:750-783.
  const int64_t orig_m = a.size(0);
  const int64_t orig_n = bT.size(1);
  const int64_t k = a.size(1);
  if (orig_m == 0 || k == 0) return at::_int_mm(a, bT);

  at::Tensor ap = a, bp = bT;
  const int64_t padded_m = ap.is_cuda() ? round_up(std::max<int64_t>(orig_m, 32), 32) : orig_m;
  ap = pad_rows(ap, padded_m - orig_m);

  const int64_t padded_k = ((k + 7) / 8) * 8;
  if (padded_k != k) {
    ap = pad_cols(ap, padded_k - k);
    bp = pad_rows(bp, padded_k - k);
  }

  const int64_t padded_n = round_up(orig_n, n_alignment(ap));
  bp = pad_cols(bp, padded_n - orig_n);

  at::Tensor result = at::_int_mm(ap, bp);
  if (result.size(0) != orig_m || result.size(1) != orig_n) {
    result = result.slice(0, 0, orig_m).slice(1, 0, orig_n);
  }
  return result;
}

at::Tensor dequant_convrot_weight(const at::Tensor &q, const at::Tensor &scale, int group,
                                  at::ScalarType out) {
  // quantization.py:916-919: dequantize in fp32, then _rotate_weight, which multiplies by h.T.
  at::Tensor w = q.to(at::kFloat) * scale.to(at::kFloat);
  const int64_t n = w.size(0);
  const int64_t k = w.size(1);
  if (k % group != 0) {
    throw std::runtime_error("in_features " + std::to_string(k) + " not divisible by group size " +
                             std::to_string(group));
  }
  at::Tensor h = hadamard(group, w.device(), at::kFloat);
  w = at::matmul(w.reshape({n, k / group, group}), h.t()).reshape({n, k});
  return w.to(out);
}

at::Tensor dequant_embedding(const at::Tensor &q, const at::Tensor &scale, const at::Tensor &ids,
                             int group) {
  // quantization.py:942-964: gather first, then scale, then un-rotate only the gathered rows.
  // ATen's C++ embedding takes (weight, indices), the reverse of F.embedding(indices, weight).
  at::Tensor x = at::embedding(q, ids).to(at::kFloat);
  if (scale.dim() >= 2) {
    x = x * at::embedding(scale, ids).to(at::kFloat);
  } else {
    x = x * scale.to(at::kFloat);
  }
  if (group > 0) {
    const int64_t dim = x.size(-1);
    if (dim % group != 0) {
      throw std::runtime_error("embedding dim " + std::to_string(dim) +
                               " not divisible by group size " + std::to_string(group));
    }
    at::Tensor h = hadamard(group, x.device(), at::kFloat);
    x = at::matmul(x.reshape({-1, dim / group, group}), h.t()).reshape(x.sizes());
  }
  return x;
}

at::Tensor swiglu(const at::Tensor &x) {
  // _activations.py:44-46: the last dimension carries [gate | up].
  const auto halves = x.chunk(2, -1);
  return at::silu(halves[0]).mul_(halves[1]);
}

at::Tensor QuantLinear::forward(const at::Tensor &x) const {
  const int64_t n = wT.size(1);
  const int64_t k = wT.size(0);

  if (mode == QuantMode::DEQUANT) {
    at::Tensor w = w_deq.to(x.dtype());
    return at::linear(x, w);
  }

  // int8_linear (quantization.py:1036-1042): rotate the activation into the weight's basis.
  at::Tensor x2d = x.reshape({-1, k});
  if (x2d.size(0) == 0) return x2d.reshape({-1, n}).to(x.dtype());
  at::Tensor h = hadamard(group, x.device(), x.scalar_type());
  at::Tensor x_rot = rotate_act(x2d, h);

  at::Tensor q, x_scale;
  std::tie(q, x_scale) = quant_rowwise(x_rot);

  at::Tensor result = int8_mm(q, wT);

  // quantization.py:1058-1075: rescale in chunks so the fp32 intermediate stays under
  // 256 MiB; the bound is in bytes (n * 4 per row), not elements.
  const int64_t m = result.size(0);
  const int64_t chunk_rows = std::max<int64_t>(1, std::min<int64_t>(m, (256LL * 1024 * 1024) / (n * 4)));
  at::Tensor wscale = w_scale.reshape({1, -1});
  std::vector<at::Tensor> parts;
  parts.reserve(static_cast<size_t>(m / chunk_rows + 1));
  for (int64_t i = 0; i < m; i += chunk_rows) {
    const int64_t end = std::min(i + chunk_rows, m);
    at::Tensor chunk = result.slice(0, i, end).to(at::kFloat);
    chunk = chunk * (x_scale.slice(0, i, end).to(at::kFloat) * wscale);
    parts.push_back(chunk.to(x.dtype()));
  }
  at::Tensor out = parts.size() == 1 ? parts[0] : at::cat(parts, 0);

  std::vector<int64_t> out_shape = x.sizes().vec();
  out_shape.back() = n;
  return out.reshape(out_shape);
}

}  // namespace draw
