// at::linear's CUDA fp32/bf16 dispatch, replicated call for call against
// pytorch v2.14.0 (aten/src/ATen/native/Linear.cpp: the 2D/nD-contiguous bias cases
// fold into at::addmm, the rest into at::matmul's 2D mm; aten/src/ATen/native/cuda/
// Blas.cpp: beta==0 never enters the Lt interface - addmm_out_cuda_impl's
// isInputCompliesAddmmCudaLt demands beta 1 - so mm is the classic cublas GEMM and
// addmm-with-1D-bias is cuBLASLt's gemm_and_bias; aten/src/ATen/cuda/CUDABlas.cpp +
// CublasHandlePool.cpp: the exact cublasLtMatmul arguments and the handle's
// stream/workspace/math-mode state). Reproducing the calls, the descriptors and the
// workspace sizes reproduces the heuristic's answer, hence the kernel and its
// reduction order. Empirical pins for this machine (venv214 defaults, no env
// overrides): allowTF32CuBLAS off, CUBLASLT_WORKSPACE_SIZE default 1024 KiB,
// CUBLAS_WORKSPACE_CONFIG default ":4096:2:16:8" = 8519680 B (sm_89 is not
// Hopper/Blackwell, so the 32 MiB default does not apply).
#include "lt.h"

#include <ATen/cuda/CUDAContext.h>

#include <cublasLt.h>
#include <cublas_v2.h>

#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>

namespace draw {
namespace {

// ATen's default cuBLAS workspace on this device class (CublasHandlePool.cpp:
// parseChosenWorkspaceSize). The size, not the pointer, is what feeds cublas's
// internal algo selection, so a private allocation with the same size lands on the
// same kernels.
constexpr size_t kClassicWorkspace = size_t{4096} * 1024 * 2 + size_t{16} * 1024 * 8;
// CUBLASLT_WORKSPACE_SIZE's default, 1024 KiB (CublasHandlePool.cpp:
// parseCUDABlasLtWorkspaceSize).
constexpr size_t kLtWorkspace = size_t{1024} * 1024;

struct BlasState {
  cublasHandle_t handle = nullptr;
  void *classic_ws = nullptr;
  void *lt_ws = nullptr;
  std::mutex mu;
};

BlasState &blas_state() {
  // Never destroyed, like hadamard_cache(): the workspace cudaMallocs must not hit
  // driver teardown ("driver shutting down" under PYTORCH_NO_CUDA_MEMORY_CACHING=1,
  // the check-mem gate's required env).
  static auto *const state = new BlasState;
  static std::once_flag once;
  std::call_once(once, [] {
    if (cublasCreate(&state->handle) != CUBLAS_STATUS_SUCCESS) {
      throw std::runtime_error("cublasCreate failed");
    }
    if (cudaMalloc(&state->classic_ws, kClassicWorkspace) != cudaSuccess ||
        cudaMalloc(&state->lt_ws, kLtWorkspace) != cudaSuccess) {
      throw std::runtime_error("cuBLAS workspace allocation failed");
    }
  });
  return *state;
}

LtRouteStats &route_stats() {
  static LtRouteStats stats;
  return stats;
}

bool lt_enabled() {
  const char *flag = std::getenv("DRAW_LT_LINEAR");
  return !(flag && *flag == '0');
}

// CublasLtUtils.h getAlignment: the largest power of two up to 256 that divides the
// address. The preference's MIN_ALIGNMENT attributes take it per operand, so the
// heuristic's answer tracks the actual buffers like ATen's does.
uint32_t alignment_of(uintptr_t address) {
  uint32_t alignment = 256;
  for (;; alignment /= 2) {
    if (!(address % alignment)) return alignment;
  }
}

// CUDABlas.cpp detail::cublasAdjustLdLevel3, verbatim: only degenerate m/n/k get
// their ld clamped, and every case collapses to the value already in place for the
// shapes this file serves - kept anyway so a 1-row future call site cannot diverge.
void adjust_ld(char transa, char transb, int64_t m, int64_t n, int64_t k, int64_t *lda,
               int64_t *ldb, int64_t *ldc) {
  const bool ta = transa != 'n' && transa != 'N';
  const bool tb = transb != 'n' && transb != 'N';
  if (n <= 1) *ldc = std::max<int64_t>(m, 1);
  if (ta ? m <= 1 : k <= 1) *lda = std::max<int64_t>(k, 1);
  if (tb ? k <= 1 : n <= 1) *ldb = std::max<int64_t>(n, 1);
}

/** ATen's at::cuda::blas::gemm for the bias-less path: row-major out[M,N] via the
 *  column-major identity, w passed in its stored [N,K] layout with TRANSA=T. */
void classic_gemm(const at::Tensor &x, const at::Tensor &w, at::Tensor &out) {
  BlasState &state = blas_state();
  std::scoped_lock lock(state.mu);
  const int64_t m_rows = out.size(0), n_cols = out.size(1), k = w.size(1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // The per-call handle state ATen's getCurrentCUDABlasHandle applies: stream,
  // workspace of the default size, and CUBLAS_DEFAULT_MATH (allowTF32CuBLAS is off).
  TORCH_CUDABLAS_CHECK(cublasSetStream(state.handle, stream));
  TORCH_CUDABLAS_CHECK(cublasSetWorkspace(state.handle, state.classic_ws, kClassicWorkspace));
  TORCH_CUDABLAS_CHECK(cublasSetMathMode(state.handle, CUBLAS_DEFAULT_MATH));

  char transa = 't', transb = 'n';
  // Column-major C is (n_cols x m_rows); cublas m/n/k follow cublasCommonArgs.
  int64_t lda = k, ldb = k, ldc = n_cols;
  adjust_ld(transa, transb, n_cols, m_rows, k, &lda, &ldb, &ldc);
  const float one = 1.0f, zero = 0.0f;
  if (x.scalar_type() == at::kFloat) {
    TORCH_CUDABLAS_CHECK(cublasSgemm(state.handle, CUBLAS_OP_T, CUBLAS_OP_N, n_cols, m_rows,
                                     k, &one, w.const_data_ptr<float>(), lda,
                                     x.const_data_ptr<float>(), ldb, &zero,
                                     out.mutable_data_ptr<float>(), ldc));
  } else {
    // gemm_internal_cublas_bfloat16_helper: GemmEx with CUBLAS_DEFAULT_MATH held
    // across the call (bf16 reduced-precision reduction stays allowed, so no
    // DISALLOW mask) and the DEFAULT_TENSOR_OP algo picker.
    TORCH_CUDABLAS_CHECK(cublasGemmEx(state.handle, CUBLAS_OP_T, CUBLAS_OP_N, n_cols, m_rows,
                                      k, &one, w.const_data_ptr<at::BFloat16>(), CUDA_R_16BF,
                                      lda, x.const_data_ptr<at::BFloat16>(), CUDA_R_16BF, ldb,
                                      &zero, out.mutable_data_ptr<at::BFloat16>(), CUDA_R_16BF,
                                      ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    TORCH_CUDABLAS_CHECK(cublasSetMathMode(state.handle, CUBLAS_DEFAULT_MATH));
  }
}

struct LtDesc {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  ~LtDesc() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

/** ATen's gemm_and_bias: one heuristic query (result[0], no autotune) then one
 *  cublasLtMatmul with the epilogue bias. Returns false exactly where ATen's does,
 *  so the caller can fall back to the same recovery ATen runs. */
bool lt_gemm_and_bias(const at::Tensor &x, const at::Tensor &w, const at::Tensor &bias,
                      at::Tensor &out) {
  BlasState &state = blas_state();
  std::scoped_lock lock(state.mu);
  const int64_t m_rows = out.size(0), n_cols = out.size(1), k = w.size(1);

  const bool fp32 = x.scalar_type() == at::kFloat;
  const cudaDataType_t ab = fp32 ? CUDA_R_32F : CUDA_R_16BF;
  const cudaDataType_t cdt = fp32 ? CUDA_R_32F : CUDA_R_16BF;
  // TF32 is off, so fp32 and bf16 both compute in plain CUBLAS_COMPUTE_32F with
  // fp32 scales (CublasLtUtils getCublasLtTypeInfo).
  const cublasComputeType_t compute = CUBLAS_COMPUTE_32F;

  LtDesc d;
  TORCH_CUDABLAS_CHECK(cublasLtMatmulDescCreate(&d.op, compute, CUDA_R_32F));
  const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  TORCH_CUDABLAS_CHECK(
      cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  TORCH_CUDABLAS_CHECK(
      cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
  TORCH_CUDABLAS_CHECK(
      cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
  // The attribute payload is the address of a pointer variable (cublasLt's own idiom);
  // the reinterpret is only to satisfy the const void* parameter type.
  const void *bias_ptr = bias.const_data_ptr();
  const void *bias_attr = reinterpret_cast<const void *>(&bias_ptr);
  TORCH_CUDABLAS_CHECK(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                      bias_attr, sizeof(bias_ptr)));

  // CuBlasLtMatrixLayout's t-flag swaps rows/cols at creation: A ends up (K, N), B
  // (K, M), C/D (N, M) - the column-major mirror of the row-major out[M, N].
  TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(&d.a, ab, k, n_cols, k));
  TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(&d.b, ab, k, m_rows, k));
  TORCH_CUDABLAS_CHECK(cublasLtMatrixLayoutCreate(&d.c, cdt, n_cols, m_rows, n_cols));

  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceCreate(&d.pref));
  size_t ws = kLtWorkspace;
  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  const uint32_t align_a = alignment_of(reinterpret_cast<uintptr_t>(w.const_data_ptr()));
  const uint32_t align_b = alignment_of(reinterpret_cast<uintptr_t>(x.const_data_ptr()));
  const uint32_t align_c = alignment_of(reinterpret_cast<uintptr_t>(out.mutable_data_ptr()));
  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_a, sizeof(align_a)));
  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_b, sizeof(align_b)));
  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align_c, sizeof(align_c)));
  TORCH_CUDABLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align_c, sizeof(align_c)));

  // The cast is ATen's own move on CUDA: a cublas handle encapsulates an Lt handle.
  cublasLtHandle_t lt = reinterpret_cast<cublasLtHandle_t>(state.handle);
  cublasLtMatmulHeuristicResult_t heuristic = {};
  int found = 0;
  cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(
      lt, d.op, d.a, d.b, d.c, d.c, d.pref, 1, &heuristic, &found);
  if (status != CUBLAS_STATUS_SUCCESS || found == 0) return false;

  // alpha/beta by value on the stack, opmath fp32; the bias epilogue accumulates
  // with beta == 0.
  const float alpha = 1.0f, beta = 0.0f;
  void *out_ptr = out.mutable_data_ptr();
  status = cublasLtMatmul(lt, d.op, &alpha, w.const_data_ptr(), d.a, x.const_data_ptr(), d.b,
                          &beta, out_ptr, d.c, out_ptr, d.c, &heuristic.algo, state.lt_ws,
                          kLtWorkspace, at::cuda::getCurrentCUDAStream());
  return status == CUBLAS_STATUS_SUCCESS;
}

bool claimable(const at::Tensor &x, const at::Tensor &w, const at::Tensor &bias) {
  if (!lt_enabled()) return false;
  if (!x.is_cuda() || !w.is_cuda()) return false;
  const at::ScalarType dt = x.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16) return false;
  if (w.scalar_type() != dt) return false;
  if (bias.defined() && (bias.scalar_type() != dt || bias.dim() != 1 || !bias.is_contiguous()))
    return false;
  if (w.dim() != 2 || !w.is_contiguous() || !x.is_contiguous()) return false;
  if (x.dim() < 1 || x.size(-1) != w.size(1)) return false;
  if (x.numel() == 0) return false;
  if (bias.defined()) {
    // ATen's Lt shape guard: cuBLASLt declines degenerate k or n (and the 1D bias
    // must span the output columns).
    if (w.size(1) <= 1 || w.size(0) <= 1 || bias.size(0) != w.size(0)) return false;
  } else if (w.size(1) == 0) {
    return false;
  }
  return true;
}

}  // namespace

at::Tensor lt_linear(const at::Tensor &x, const at::Tensor &w, const at::Tensor &bias) {
  if (!claimable(x, w, bias)) {
    ++route_stats().fallback;
    return at::linear(x, w, bias.defined() ? bias : at::Tensor());
  }
  const int64_t n = w.size(0), k = w.size(1);
  const int64_t m = x.numel() / k;
  at::Tensor out = at::empty({m, n}, x.options());
  if (bias.defined()) {
    if (lt_gemm_and_bias(x, w, bias, out)) {
      ++route_stats().lt;
    } else {
      // ATen's own recovery from a failed heuristic/matmul is the unfused cublas
      // path; delegating to at::linear runs that exact chain.
      ++route_stats().fallback;
      return at::linear(x, w, bias);
    }
  } else {
    classic_gemm(x, w, out);
    ++route_stats().classic;
  }
  std::vector<int64_t> shape = x.sizes().vec();
  shape.back() = n;
  return out.reshape(shape);
}

const LtRouteStats &lt_route_stats() { return route_stats(); }

}  // namespace draw
