// Ported from comfy_kitchen (Apache-2.0) tensor/int8_utils.py and
// backends/eager/quantization.py:719-1081. Every branch below has a line reference to the
// reference implementation; the tolerances in tests/test_quant.cpp exist because the GEMM
// reduction order differs, not because any step was skipped.
//
// The GEMM itself is not ATen's _int_mm but a direct cuBLASLt call: int8 accumulation is
// exact, so any algo produces bit-identical int32, and a real heuristic + workspace
// reaches ~170 TOPS on sm89 where ATen's default policy stalls at ~44. The arrangement
// keeps the weight in its stored [N, K] layout, so there is no transposed weight copy at
// load time either. The tensor face is the fat draw::Tensor end to end; every shaping op
// rides the own families.
#include "quant.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include <cublasLt.h>

#include "create.h"
#include "kernels.h"
#include "lt.h"
#include "tensor.h"
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <tuple>

namespace draw {
Tensor int8_gemm_lt_impl(const Tensor &a, const Tensor &w);
namespace {

cudaStream_t stream() { return c10::cuda::getCurrentCUDAStream().stream(); }

void int8_lt_matmul(int64_t m, int64_t k, int64_t n, const void *a, const void *w, void *out);

// int8_utils.py:16-18: a regular Hadamard size must be a power of four, at least 4.
void check_hadamard_size(int size) {
  if (size < 4 || (size & (size - 1)) != 0 || std::fmod(std::log2(size) / 2.0, 1.0) != 0.0) {
    throw std::runtime_error("regular Hadamard size must be a power of 4, got " + std::to_string(size));
  }
}

// The Hadamard caches (never destroyed: the static dtor would run during
// exit-handler teardown, after the CUDA driver starts unloading, and the cached
// CUDA tensors' cudaFree then aborts with "driver shutting down" - biting under
// PYTORCH_NO_CUDA_MEMORY_CACHING=1, the check-mem gate's required env). The
// handful of small matrices is reclaimed by process exit.
std::map<std::tuple<int, int8_t, int8_t, int8_t>, Tensor> &hadamard_cache() {
  static auto *const cache = new std::map<std::tuple<int, int8_t, int8_t, int8_t>, Tensor>;
  return *cache;
}

// quantization.py:816-819 replaces a zero scale with the dtype's smallest normal so the
// division cannot produce inf.
// torch.finfo(dtype).tiny: bfloat16 has float32's exponent width, so its smallest normal is
// FLT_MIN; float16's is 2^-14.
double dtype_tiny(DType t) {
  switch (t) {
    case DType::Half: return 0x1p-14;
    case DType::Double: return std::numeric_limits<double>::min();
    default: return FLT_MIN;
  }
}

// quantization.py:726-743: Turing's cuBLASLt rejects some skinny-N int8 shapes and wants a
// coarser alignment there.
bool cuda_is_turing(int index) {
  static std::map<int, bool> cache;
  const auto it = cache.find(index);
  if (it != cache.end()) return it->second;
  bool turing = false;
  cudaDeviceProp prop{};
  int cur = 0;
  cudaGetDevice(&cur);
  if (cudaGetDeviceProperties(&prop, index >= 0 ? index : cur) == cudaSuccess) {
    turing = (prop.major == 7 && prop.minor == 5);
  }
  cache[index] = turing;
  return turing;
}

// bf16 mma.sync (the fused swiglu chain's rotate) needs sm_80+.
bool cuda_has_bf16_mma(int index) {
  static std::map<int, bool> cache;
  const auto it = cache.find(index);
  if (it != cache.end()) return it->second;
  bool ok = false;
  cudaDeviceProp prop{};
  int cur = 0;
  cudaGetDevice(&cur);
  if (cudaGetDeviceProperties(&prop, index >= 0 ? index : cur) == cudaSuccess) {
    ok = prop.major >= 8;
  }
  cache[index] = ok;
  return ok;
}

int n_alignment(const Tensor &a) {
  return (a.is_cuda() && cuda_is_turing(a.device().index)) ? 32 : 8;
}

int64_t round_up(int64_t value, int64_t alignment) { return ((value + alignment - 1) / alignment) * alignment; }

Tensor pad_rows(const Tensor &t, int64_t rows) {
  if (rows == 0) return t;
  return create_cat({t, create_zeros({rows, t.size(1)}, t.scalar_type(), t.device())}, 0);
}

Tensor pad_cols(const Tensor &t, int64_t cols) {
  if (cols == 0) return t;
  return create_cat({t, create_zeros({t.size(0), cols}, t.scalar_type(), t.device())}, 1);
}

// The plain CPU int8 matmul: int32 accumulation is exact in any order, so the
// straightforward loop is bit-identical to every GEMM route (the reference's
// CPU _int_mm included).
Tensor int8_mm_cpu(const Tensor &a, const Tensor &bT) {
  const int64_t m = a.size(0), k = a.size(1), n = bT.size(1);
  Tensor out = create_empty({m, n}, DType::Int, kCPU);
  const int8_t *ap = a.const_data_ptr<int8_t>();
  const int8_t *bp = bT.const_data_ptr<int8_t>();
  int32_t *op = out.data_ptr<int32_t>();
  for (int64_t i = 0; i < m; i++) {
    for (int64_t j = 0; j < n; j++) {
      int32_t acc = 0;
      for (int64_t kk = 0; kk < k; kk++) {
        acc += static_cast<int32_t>(ap[i * k + kk]) * static_cast<int32_t>(bp[kk * n + j]);
      }
      op[i * n + j] = acc;
    }
  }
  return out;
}

Tensor int8_mm_impl(const Tensor &a, const Tensor &bT) {
  if (a.dim() != 2 || bT.dim() != 2) throw std::runtime_error("int8_mm needs 2D inputs");
  if (a.scalar_type() != DType::Char || bT.scalar_type() != DType::Char) {
    throw std::runtime_error("int8_mm needs int8");
  }
  // quantization.py:750-783.
  const int64_t orig_m = a.size(0);
  const int64_t orig_n = bT.size(1);
  const int64_t k = a.size(1);
  if (orig_m == 0 || k == 0 || orig_n == 0) {
    return create_empty({orig_m, orig_n}, DType::Int, a.device());
  }
  if (!a.is_cuda()) return int8_mm_cpu(a, bT);

  Tensor ap = a, bp = bT;
  const int64_t padded_m = round_up(std::max<int64_t>(orig_m, 32), 32);
  ap = pad_rows(ap, padded_m - orig_m);

  const int64_t padded_k = ((k + 7) / 8) * int64_t{8};
  if (padded_k != k) {
    ap = pad_cols(ap, padded_k - k);
    bp = pad_rows(bp, padded_k - k);
  }

  const int64_t padded_n = round_up(orig_n, n_alignment(ap));
  bp = pad_cols(bp, padded_n - orig_n);

  Tensor result = create_empty({ap.size(0), bp.size(1)}, DType::Int, a.device());
  // The lt route reads the weight in its stored [N,K] row-major bytes while
  // int8_mm's contract hands bT (K,N) - one transpose materializes the layout
  // (the reference arm only; production feeds int8_gemm_lt directly). The
  // leading dimension is the padded k, matching the padded buffers above.
  Tensor wn = bp.t().contiguous();
  int8_lt_matmul(ap.size(0), ap.size(1), wn.size(0), ap.const_data_ptr(),
                 wn.const_data_ptr(), result.data_ptr());
  if (result.size(0) != orig_m || result.size(1) != orig_n) {
    result = result.slice(0, 0, orig_m).slice(1, 0, orig_n);
  }
  return result.contiguous();
}

// 64 MiB: enough for cuBLASLt to pick split-K / wide-tile IMMA algos, which is exactly
// what ATen's tiny default workspace denies it.
constexpr size_t kLtWorkspaceBytes = 64ull << 20;

struct LtState {
  cublasLtHandle_t handle = nullptr;
  void *workspace = nullptr;
  std::mutex mu;
  // Per (m, k, n): the algo chosen by a one-shot autotune, plus the descriptors it runs
  // with; every sampler step reuses them without re-querying the heuristic.
  struct Plan {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a_layout = nullptr, w_layout = nullptr, out_layout = nullptr;
    cublasLtMatmulAlgo_t algo;
  };
  std::map<std::tuple<int64_t, int64_t, int64_t>, Plan> plans;
};

LtState &lt_state() {
  static LtState state;
  static std::once_flag once;
  std::call_once(once, [] {
    if (cublasLtCreate(&state.handle) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("cublasLtCreate failed");
    }
    if (cudaMalloc(&state.workspace, kLtWorkspaceBytes) != cudaSuccess) {
      throw std::runtime_error("cuBLASLt workspace allocation failed");
    }
  });
  return state;
}

/** Time one algo on the real buffers and return ms, or -1 if the algo rejects the shape. */
double time_algo(LtState &state, LtState::Plan &plan, const void *a, const void *w, void *out) {
  const int32_t one = 1, zero = 0;
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaStream_t s = stream();
  auto status = cublasLtMatmul(state.handle, plan.op, &one, w, plan.w_layout, a,
                               plan.a_layout, &zero, out, plan.out_layout, out,
                               plan.out_layout, &plan.algo, state.workspace,
                               kLtWorkspaceBytes, s);
  if (status != CUBLAS_STATUS_SUCCESS) {
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return -1;
  }
  cudaEventRecord(ev0, s);
  for (int r = 0; r < 3; r++) {
    cublasLtMatmul(state.handle, plan.op, &one, w, plan.w_layout, a, plan.a_layout, &zero,
                   out, plan.out_layout, out, plan.out_layout, &plan.algo, state.workspace,
                   kLtWorkspaceBytes, s);
  }
  cudaEventRecord(ev1, s);
  cudaEventSynchronize(ev1);
  float ms = 0;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return ms / 3.0;
}

/** One-shot autotune: run the heuristic's top candidates once each and keep the fastest.
 *  Runs at most a few dozen ms, once per (m, k, n). */
bool build_plan(LtState &state, LtState::Plan &plan, int64_t m, int64_t k, int64_t n,
                const void *a, const void *w, void *out) {
  cublasLtMatmulDescCreate(&plan.op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
  // cuBLASLt is column-major; our row-major bytes spell C^T: out[m,n] row-major =
  // col-major [n,m], produced as W^T_col[n,k] @ A_col[k,m] with TRANSA=T on the stored
  // row-major [N,K] weight and TRANSB=N on the row-major [M,K] activation.
  cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA));
  cublasLtMatmulDescSetAttribute(plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
  cublasLtMatrixLayoutCreate(&plan.w_layout, CUDA_R_8I, k, n, k);
  cublasLtMatrixLayoutCreate(&plan.a_layout, CUDA_R_8I, k, m, k);
  cublasLtMatrixLayoutCreate(&plan.out_layout, CUDA_R_32I, n, m, n);

  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws = kLtWorkspaceBytes;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                                       sizeof(ws));
  cublasLtMatmulHeuristicResult_t heur[8];
  int found = 0;
  cublasLtMatmulAlgoGetHeuristic(state.handle, plan.op, plan.w_layout, plan.a_layout,
                                 plan.out_layout, plan.out_layout, pref, 8, heur, &found);
  cublasLtMatmulPreferenceDestroy(pref);
  if (found == 0) {
    cublasLtMatmulDescDestroy(plan.op);
    cublasLtMatrixLayoutDestroy(plan.w_layout);
    cublasLtMatrixLayoutDestroy(plan.a_layout);
    cublasLtMatrixLayoutDestroy(plan.out_layout);
    return false;
  }
  int best = -1;
  double best_ms = -1;
  for (int i = 0; i < found; i++) {
    plan.algo = heur[i].algo;
    const double ms = time_algo(state, plan, a, w, out);
    if (ms >= 0 && (best_ms < 0 || ms < best_ms)) {
      best_ms = ms;
      best = i;
    }
  }
  if (best < 0) {
    // Every candidate declined the shape at run time; same cleanup as the empty sweep.
    cublasLtMatmulDescDestroy(plan.op);
    cublasLtMatrixLayoutDestroy(plan.w_layout);
    cublasLtMatrixLayoutDestroy(plan.a_layout);
    cublasLtMatrixLayoutDestroy(plan.out_layout);
    return false;
  }
  plan.algo = heur[best].algo;
  return true;
}

void int8_lt_matmul(int64_t m, int64_t k, int64_t n, const void *a, const void *w, void *out) {
  LtState &state = lt_state();
  std::scoped_lock lock(state.mu);
  const auto key = std::make_tuple(m, k, n);
  auto it = state.plans.find(key);
  if (it == state.plans.end()) {
    LtState::Plan plan;
    if (!build_plan(state, plan, m, k, n, a, w, out)) {
      throw std::runtime_error("no cuBLASLt int8 algo for shape " + std::to_string(m) + "x" +
                               std::to_string(k) + "x" + std::to_string(n));
    }
    it = state.plans.emplace(key, plan).first;
  }
  LtState::Plan &plan = it->second;
  const int32_t one = 1, zero = 0;
  cudaStream_t s = stream();
  auto status = cublasLtMatmul(state.handle, plan.op, &one, w, plan.w_layout, a,
                               plan.a_layout, &zero, out, plan.out_layout, out,
                               plan.out_layout, &plan.algo, state.workspace,
                               kLtWorkspaceBytes, s);
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("cublasLtMatmul failed: " + std::to_string(static_cast<int>(status)));
  }
}

// Per (m, k, n): the backend the one-shot autotune picked. -1 = cuBLASLt +
// rescale kernel, 0.. = a CUTLASS tile config. Both compute bitwise the same
// values; the race is decided purely on time.
std::map<std::tuple<int64_t, int64_t, int64_t>, int> &scaled_plans() {
  static std::map<std::tuple<int64_t, int64_t, int64_t>, int> plans;
  return plans;
}

// Steady-state time of one backend on the real buffers, or -1 if it declines
// the shape. The first call runs untimed so plan builds and can_implement
// caches don't pollute the measurement.
double time_scaled(int config, const Tensor &a, const Tensor &w, const Tensor &xs,
                   const Tensor &ws, Tensor &out) {
  const cudaStream_t s = stream();
  const int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  const auto run = [&]() -> bool {
    if (config < 0) {
      Tensor acc = int8_gemm_lt_impl(a, w);
      draw_rescale_int32(acc.const_data_ptr(), xs.const_data_ptr(), ws.const_data_ptr(),
                         out.data_ptr(), m * n, n, s);
      return true;
    }
    return draw_scaled_mm(out.data_ptr(), a.const_data_ptr(), w.const_data_ptr(),
                          xs.const_data_ptr(), ws.const_data_ptr(), m, k, n, config,
                          s) == 0;
  };
  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  try {
    if (!run()) return -1;
  } catch (const std::runtime_error &) {
    return -1;
  }
  cudaEventRecord(ev0, s);
  for (int r = 0; r < 3; r++) {
    if (!run()) return -1;
  }
  cudaEventRecord(ev1, s);
  cudaEventSynchronize(ev1);
  float ms = 0;
  cudaEventElapsedTime(&ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return ms / 3.0;
}

}  // namespace

int scaled_mm_num_configs() { return draw_scaled_mm_num_configs(); }

Tensor hadamard(int n, Device device) { return hadamard(n, device, DType::Float); }

Tensor hadamard(int n, Device device, DType dtype) {
  check_hadamard_size(n);
  const auto key = std::make_tuple(n, static_cast<int8_t>(device.type),
                                   static_cast<int8_t>(device.index), static_cast<int8_t>(dtype));
  auto &cache = hadamard_cache();
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  // int8_utils.py:24-36: H4 kroned up to size, then divided by sqrt(size). Every entry is
  // +-1/sqrt(n), which is exact in both fp32 and bf16 for n a power of four (the kron is
  // pure placement of +-1 values and the divisor is a power of two), so building in
  // fp32 and casting is the same tensor as building in the target dtype.
  Tensor h4 = create_tensor(std::vector<float>{1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1},
                            DType::Float, kCPU)
                  .reshape({4, 4});
  Tensor h = h4;
  for (int size = 4; size < n; size *= 4) h = kron(h, h4);
  h = h.div(std::sqrt(static_cast<double>(n)));
  h = h.to(dtype).to(device).contiguous();
  cache[key] = h;
  return h;
}

Tensor hadamard_t(int n, Device device, DType dtype) {
  // The fused swiglu kernel walks the Hadamard by columns (its B fragments pair
  // consecutive k values of one output column), so it wants [n][k]; cached like hadamard().
  const auto key = std::make_tuple(n, static_cast<int8_t>(device.type),
                                   static_cast<int8_t>(device.index), static_cast<int8_t>(dtype));
  // Same never-destroyed static as hadamard_cache(): its CUDA tensors must not be
  // cudaFreed during exit teardown ("driver shutting down").
  static auto *const cache =
      new std::map<std::tuple<int, int8_t, int8_t, int8_t>, Tensor>;
  const auto it = cache->find(key);
  if (it != cache->end()) return it->second;
  Tensor ht = hadamard(n, device, dtype).t().contiguous();
  (*cache)[key] = ht;
  return ht;
}

Tensor rotate_act(const Tensor &x, const Tensor &h) {
  const int64_t g = h.size(0);
  const int64_t features = x.size(-1);
  if (features % g != 0) {
    throw std::runtime_error("features " + std::to_string(features) + " not divisible by group size " +
                             std::to_string(g));
  }
  // int8_utils.py:56-74: reshape to (-1, groups, g) and matmul by h, in x's dtype.
  Tensor grouped = x.reshape({-1, features / g, g});
  return lt_matmul(grouped, h.to(grouped.scalar_type())).reshape(x.sizes());
}

std::pair<Tensor, Tensor> quant_rowwise(const Tensor &x) {
  // quantization.py:873-876. max(|row|) equals max(|row min|, |row max|) because abs is
  // exact in this dtype, so one aminmax reduction replaces abs()+amax() and their two
  // extra full-tensor passes without moving a single value. The fp32 outs carry the
  // exact widened input values, and the pair max rides clamp_t's min(max(x, lo), hi)
  // with an +inf hi (exact - no rounding involved).
  auto [mn, mx] = aminmax(x, -1, /*keepdim=*/true);
  Tensor amn = abs(mn);
  Tensor amax = clamp_t(amn, abs(mx), full_like(amn, std::numeric_limits<double>::infinity()));
  Tensor scale = amax.div(127.0).clamp_min(1e-30);
  // _int8_scale_for_math: the division happens in x's dtype, with the fp32 scale cast down
  // first. Doing it in fp32 instead would round the quotient differently.
  Tensor s_math = scale.to(x.scalar_type());
  s_math = where(s_math.eq(0), full_like(s_math, dtype_tiny(x.scalar_type())), s_math);
  // _round_int8: torch.round is round-half-to-even, then clamp to the int8 range. The
  // in-place variants are the same ops on the freshly-owned quotient.
  Tensor t = x.div(s_math);
  t.round_();
  t.clamp_(-128.0, 127.0);
  return {t.to(DType::Char), scale};
}

Tensor int8_mm(const Tensor &a, const Tensor &bT) { return int8_mm_impl(a, bT); }

Tensor scaled_mm_bf16_impl(const Tensor &a, const Tensor &w, const Tensor &a_scale,
                           const Tensor &w_scale, int config) {
  if (a.dim() != 2 || w.dim() != 2) throw std::runtime_error("scaled_mm_bf16 needs 2D inputs");
  if (a.scalar_type() != DType::Char || w.scalar_type() != DType::Char) {
    throw std::runtime_error("scaled_mm_bf16 needs int8 operands");
  }
  if (!a.is_cuda() || !a.is_contiguous() || !w.is_contiguous()) {
    throw std::runtime_error("scaled_mm_bf16 needs contiguous CUDA operands");
  }
  if (a.size(1) != w.size(1)) throw std::runtime_error("K mismatch between activation and weight");
  const int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  Tensor out = create_empty({m, n}, DType::BFloat16, a.device());
  if (m == 0 || n == 0 || k == 0) return out;
  Tensor xs = a_scale.reshape({-1}).contiguous();
  Tensor ws = w_scale.reshape({-1}).contiguous();

  if (config == -2) {
    const auto key = std::make_tuple(m, k, n);
    auto it = scaled_plans().find(key);
    if (it == scaled_plans().end()) {
      // Shapes with a probe-backed pin in cutlass_gemm.cu skip the race entirely; the
      // race measures first-call wall time only and can lock a shape onto a tile that
      // the steady-state production shape loses with (round 29: M=4096 vs M=8250).
      const int pinned = draw_scaled_mm_shape_override(m, k, n);
      if (pinned != -2) {
        it = scaled_plans().emplace(key, pinned).first;
      } else {
        // The race covers the proven base fleet only (configs past that bound are
        // pin-exclusive): adding tiles to the race would silently re-decide every
        // unmeasured shape, img2img's M=8250 included.
        int best = -1;
        double best_ms = -1;
        for (int c = -1; c < draw_scaled_mm_num_base_configs(); c++) {
          const double ms = time_scaled(c, a, w, xs, ws, out);
          if (ms >= 0 && (best_ms < 0 || ms < best_ms)) {
            best_ms = ms;
            best = c;
          }
        }
        it = scaled_plans().emplace(key, best).first;
      }
    }
    config = it->second;
  }

  if (config < 0) {
    Tensor acc = int8_gemm_lt_impl(a, w);
    draw_rescale_int32(acc.const_data_ptr(), xs.const_data_ptr(), ws.const_data_ptr(),
                       out.data_ptr(), m * n, n, stream());
  } else {
    const int status = draw_scaled_mm(out.data_ptr(), a.const_data_ptr(), w.const_data_ptr(),
                                      xs.const_data_ptr(), ws.const_data_ptr(), m, k, n, config,
                                      stream());
    if (status != 0) {
      throw std::runtime_error("cutlass scaled_mm failed with status " + std::to_string(status));
    }
  }
  return out;
}

Tensor scaled_mm_bf16(const Tensor &a, const Tensor &w, const Tensor &a_scale,
                      const Tensor &w_scale, int config) {
  return scaled_mm_bf16_impl(a, w, a_scale, w_scale, config);
}

Tensor int8_gemm_lt_impl(const Tensor &a, const Tensor &w) {
  if (a.dim() != 2 || w.dim() != 2) throw std::runtime_error("int8_gemm_lt needs 2D inputs");
  if (a.scalar_type() != DType::Char || w.scalar_type() != DType::Char) {
    throw std::runtime_error("int8_gemm_lt needs int8");
  }
  if (a.size(1) != w.size(1)) throw std::runtime_error("K mismatch between activation and weight");
  if (!a.is_cuda()) {
    // CPU keeps the plain exact loop (small shapes never justify the LT setup).
    return int8_mm_cpu(a, w.t().contiguous());
  }
  if (!a.is_contiguous() || !w.is_contiguous()) {
    throw std::runtime_error("int8_gemm_lt needs contiguous inputs");
  }

  const int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  if (m == 0 || n == 0 || k == 0) return create_empty({m, n}, DType::Int, a.device());
  try {
    Tensor out = create_empty({m, n}, DType::Int, a.device());
    int8_lt_matmul(m, k, n, a.const_data_ptr(), w.const_data_ptr(), out.data_ptr());
    return out;
  } catch (const std::runtime_error &) {
    // Shapes cuBLASLt declines (extremely skinny m, unaligned k): pad to 32 rows first,
    // then fall back to the plain exact path. Every route here is integer-exact, so they
    // all agree bit for bit.
    try {
      const int64_t padded = round_up(m, 32);
      Tensor apad = pad_rows(a, padded - m);
      Tensor out = create_empty({padded, n}, DType::Int, a.device());
      int8_lt_matmul(padded, k, n, apad.const_data_ptr(), w.const_data_ptr(), out.data_ptr());
      return out.slice(0, 0, m).contiguous();
    } catch (const std::runtime_error &) {
      return int8_mm_impl(a, w.t().contiguous());
    }
  }
}

Tensor int8_gemm_lt(const Tensor &a, const Tensor &w) { return int8_gemm_lt_impl(a, w); }

Tensor dequant_convrot_weight(const Tensor &q, const Tensor &scale, int group, DType out) {
  // quantization.py:916-919: dequantize in fp32, then _rotate_weight, which multiplies by h.T.
  Tensor w = q.to(DType::Float).mul(scale.to(DType::Float));
  const int64_t n = w.size(0);
  const int64_t k = w.size(1);
  if (k % group != 0) {
    throw std::runtime_error("in_features " + std::to_string(k) + " not divisible by group size " +
                             std::to_string(group));
  }
  Tensor h = hadamard(group, w.device(), DType::Float);
  w = lt_matmul(w.reshape({n, k / group, group}), h.t()).reshape({n, k});
  return w.to(out);
}

Tensor dequant_embedding(const Tensor &q, const Tensor &scale, const Tensor &ids, int group) {
  // quantization.py:942-964: gather first, then scale, then un-rotate only the gathered rows.
  // The C++ embedding takes (weight, indices), the reverse of F.embedding(indices, weight).
  Tensor x = create_embedding(q, ids).to(DType::Float);
  if (scale.dim() >= 2) {
    x = x.mul(create_embedding(scale, ids).to(DType::Float));
  } else {
    x = x.mul(scale.to(DType::Float));
  }
  if (group > 0) {
    const int64_t dim = x.size(-1);
    if (dim % group != 0) {
      throw std::runtime_error("embedding dim " + std::to_string(dim) +
                               " not divisible by group size " + std::to_string(group));
    }
    Tensor h = hadamard(group, x.device(), DType::Float);
    x = lt_matmul(x.reshape({-1, dim / group, group}), h.t()).reshape(x.sizes());
  }
  return x;
}

QuantLinear pack_qkv(const QuantLinear &q, const QuantLinear &k, const QuantLinear &v) {
  if (!(q.mode == QuantMode::INT8_MM && k.mode == QuantMode::INT8_MM &&
        v.mode == QuantMode::INT8_MM)) {
    throw std::runtime_error("pack_qkv only supports the INT8_MM mode");
  }
  if (!(q.group == k.group && k.group == v.group)) {
    throw std::runtime_error("pack_qkv needs one convrot group");
  }
  QuantLinear out;
  out.group = q.group;
  out.mode = QuantMode::INT8_MM;
  out.w = cat({q.w, k.w, v.w}, 0).contiguous();
  out.w_scale = cat({q.w_scale, k.w_scale, v.w_scale}, 0).contiguous();
  return out;
}

Tensor swiglu(const Tensor &x) {
  // _activations.py:44-46: the last dimension carries [gate | up]. The chunk
  // views are strided; the staging materializes them (pure byte moves) and the
  // silu_mul kernel keeps the reference's two roundings (silu's store, then
  // the mul's).
  if (x.size(-1) % 2 != 0) throw std::runtime_error("swiglu needs an even last dim");
  const int64_t half = x.size(-1) / 2;
  Tensor gate = x.slice(-1, 0, half).contiguous();
  Tensor up = x.slice(-1, half, x.size(-1)).contiguous();
  return silu_mul(gate, up);
}

Tensor QuantLinear::forward(const Tensor &x) const {
  const int64_t n = w.size(0);
  const int64_t k = w.size(1);
  // The bias enters after the bf16 rescale in the reference's own dtype (int8_linear's
  // tail add), so the int8 branches below funnel through this one call site. DEQUANT's
  // reference is a plain linear instead: its bias rides inside the addmm.
  const auto finish = [this](Tensor out) {
    if (bias.defined()) out = out.add(bias.reshape({1, -1}));
    return out;
  };

  if (mode == QuantMode::DEQUANT) {
    // full_precision_mm (comfy.ops cast_bias_weight) dequantizes and runs one
    // F.linear: handing the bias to both the linear and finish() would add it twice.
    Tensor w_d = w_deq.to(x.scalar_type());
    return lt_linear(x, w_d, bias.defined() ? bias.to(x.scalar_type()) : Tensor());
  }
  // The fused CUDA kernels read bf16 payloads; anything else stays on the exact
  // chain, same guard as forward_swiglu.
  if (!x.is_cuda() || x.scalar_type() != DType::BFloat16) {
    Tensor x_rot = rotate_act(x.reshape({-1, k}), hadamard(group, x.device(), x.scalar_type()));
    auto [q, x_scale] = quant_rowwise(x_rot);
    Tensor result = int8_gemm_lt(q, w);
    Tensor out = (result.to(DType::Float).mul(x_scale.mul(w_scale.reshape({1, -1}))))
                     .to(x.scalar_type());
    std::vector<int64_t> out_shape = x.sizes().vec();
    out_shape.back() = n;
    return finish(out.reshape(IntArrayRef(out_shape)));
  }

  // int8_linear (quantization.py:1036-1042): rotate the activation into the weight's basis.
  Tensor x2d = x.reshape({-1, k});
  if (x2d.size(0) == 0) return x2d.reshape({-1, n}).to(x.scalar_type());

  const int64_t m = x2d.size(0);
  Tensor q = empty({m, k}, TensorOptions().dtype_(DType::Char).device_(x.device()));
  Tensor x_scale = empty({m, 1}, TensorOptions().dtype_(DType::Float).device_(x.device()));
  // The fused kernels compute the identical value sequence in one pass where the
  // eager chain would spend several; test_quant.cpp pins them bitwise to that chain. The
  // rescale rides in the GEMM epilogue when the autotuned backend wins that way.
  // Same mma-order guard as forward_swiglu: below m*groups ~ 4096 cuBLAS switches the
  // rotate bmm to a different reduction order and the fused kernel stops matching.
  const bool fused_rotate_safe = m * (k / group) >= 4096;
  if (fused_rotate_safe && k == 4096 && group == 256 && x.is_contiguous() &&
      w.is_contiguous() && cuda_has_bf16_mma(x.device().index)) {
    draw_rotate_quant_fused(x2d.const_data_ptr(),
                            hadamard_t(group, x.device(), x.scalar_type()).const_data_ptr(),
                            q.data_ptr(), x_scale.data_ptr(), m, stream());
  } else {
    Tensor x_rot = rotate_act(x2d, hadamard(group, x.device(), x.scalar_type()));
    draw_quant_rowwise(x_rot.const_data_ptr(), q.data_ptr(), x_scale.data_ptr(), m, k,
                       stream());
  }
  Tensor out = scaled_mm_bf16(q, w, x_scale, w_scale);

  std::vector<int64_t> out_shape = x.sizes().vec();
  out_shape.back() = n;
  return finish(out.reshape(IntArrayRef(out_shape)));
}

Tensor QuantLinear::forward_swiglu(const Tensor &x) const {
  if (!x.is_cuda() || x.scalar_type() != DType::BFloat16) return forward(swiglu(x));

  // SwiGLUFeedForward.forward (model.py:62-64): the activation rides in one kernel, then
  // the ordinary rotate -> quantize -> GEMM -> rescale. The fused kernel covers the
  // sampler's down projection (group 256, 12288 features); it runs the rotate as an
  // mma.sync sequence that is bitwise the cuBLAS bmm, so the whole chain keeps the exact
  // value sequence of swiglu_act -> rotate_act -> quant_rowwise in one memory pass.
  const int64_t n = w.size(0), k = w.size(1);
  if (x.size(-1) != 2 * k) {
    throw std::runtime_error("forward_swiglu needs [gate | up] rows of width 2K");
  }
  const int64_t m = x.numel() / (2 * k);
  Tensor x2d = x.reshape({m, 2 * k});
  if (m == 0) return x2d.reshape({-1, n}).to(x.scalar_type());

  const cudaStream_t s = stream();
  Tensor q = empty({m, k}, TensorOptions().dtype_(DType::Char).device_(x.device()));
  Tensor x_scale = empty({m, 1}, TensorOptions().dtype_(DType::Float).device_(x.device()));
  // The fused kernel's mma.sync rotate is bitwise the cuBLAS bmm only on the
  // large-M kernel; below m*48 ~ 2784 (measured switch zone on sm_89) cuBLAS picks a
  // different algo for the (m*48, 256) @ (256, 256) rotate and the fused order stops
  // matching the reference. The prefix-KV prefix pass feeds 52-row tensors, so keep
  // those on the eager-mirror branch, which calls the very same matmul.
  const bool fused_rotate_safe = m * (k / group) >= 4096;
  if (fused_rotate_safe && k == 12288 && group == 256 && x.is_contiguous() &&
      w.is_contiguous() && cuda_has_bf16_mma(x.device().index)) {
    draw_swiglu_quant_fused(x2d.const_data_ptr(),
                            hadamard_t(group, x.device(), x.scalar_type()).const_data_ptr(),
                            q.data_ptr(), x_scale.data_ptr(), m, s);
  } else {
    Tensor act = empty({m, k}, x.options());
    draw_swiglu_act(x2d.const_data_ptr(), act.data_ptr(), m * k, k, s);
    Tensor h = hadamard(group, x.device(), x.scalar_type());
    Tensor x_rot = rotate_act(act, h);
    draw_quant_rowwise(x_rot.const_data_ptr(), q.data_ptr(), x_scale.data_ptr(), m, k, s);
  }
  Tensor out = scaled_mm_bf16(q, w, x_scale, w_scale);

  std::vector<int64_t> out_shape = x.sizes().vec();
  out_shape.back() = n;
  return out.reshape(IntArrayRef(out_shape));
}

QuantLinear load_quant_linear(const SafeFile &file, const std::string &layer, Device device,
                              QuantMode mode) {
  const std::optional<std::string> blob = file.comfy_quant(layer);
  if (!blob) throw std::runtime_error(layer + ": expected an int8 convrot layer, found none");
  const nlohmann::json conf = nlohmann::json::parse(*blob);
  if (conf.value("format", "") != "int8_tensorwise") {
    throw std::runtime_error(layer + ": unsupported quant format " + conf.value("format", "?"));
  }
  if (!conf.value("convrot", false)) {
    throw std::runtime_error(layer + ": int8 weights without convrot are not supported");
  }
  QuantLinear out;
  out.group = conf.value("convrot_groupsize", 256);
  out.mode = mode;
  if (file.has(layer + ".bias")) {
    out.bias = file.load(layer + ".bias").to(DType::BFloat16).contiguous().to(device);
  }
  Tensor w = file.load(layer + ".weight");
  Tensor s = file.load(layer + ".weight_scale").to(DType::Float);
  if (mode == QuantMode::INT8_MM) {
    out.w = w.contiguous().to(device);
    out.w_scale = s.to(device);
  } else {
    out.w_deq = dequant_convrot_weight(w, s, out.group, DType::BFloat16).to(device);
  }
  return out;
}
}  // namespace draw
