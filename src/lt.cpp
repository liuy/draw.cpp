// at::linear's and at::matmul's CUDA fp32/bf16 dispatch, replicated call for call
// against pytorch v2.14.0 (aten/src/ATen/native/Linear.cpp: the 2D/nD-contiguous bias
// cases fold into at::addmm, the rest into at::matmul's 2D mm; aten/src/ATen/native/
// LinearAlgebra.cpp _matmul_impl: 3D@2D with a foldable first operand folds into mm -
// and a leading size-1 batch dim makes even the transpose view foldable - while the
// B>=2 transpose view and the 3D@3D forms go through bmm; aten/src/ATen/native/cuda/
// Blas.cpp: beta==0 never enters the Lt interface - addmm_out_cuda_impl's
// isInputCompliesAddmmCudaLt demands beta 1 - so mm is the classic cublas GEMM and
// addmm-with-1D-bias is cuBLASLt's gemm_and_bias; baddbmm_out_cuda_impl derives the
// bmm orientation from the result's own strides and collapses a 1-batch bmm back into
// the un-batched gemm; aten/src/ATen/cuda/CUDABlas.cpp + CublasHandlePool.cpp: the
// exact cublasLtMatmul arguments and the handle's stream/workspace/math-mode state).
// Reproducing the calls, the descriptors and the workspace sizes reproduces the
// heuristic's answer, hence the kernel and its reduction order. Empirical pins for
// this machine (venv214 defaults, no env overrides): allowTF32CuBLAS off,
// CUBLASLT_WORKSPACE_SIZE default 1024 KiB, CUBLAS_WORKSPACE_CONFIG default
// ":4096:2:16:8" = 8519680 B (sm_89 is not Hopper/Blackwell, so the 32 MiB default
// does not apply).
#include "lt.h"
#include "create.h"

#include <ATen/cuda/CUDAContext.h>

#include <cublasLt.h>
#include <cublas_v2.h>

#include <algorithm>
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

// Escape hatch for this round's forms (lt_matmul and the transpose-view linear).
bool lt_gemm_enabled() {
  const char *flag = std::getenv("DRAW_LT_GEMM");
  return !(flag && *flag == '0');
}

cublasOperation_t cublas_op(char trans) { return trans == 't' ? CUBLAS_OP_T : CUBLAS_OP_N; }

// CublasLtUtils.h getAlignment: the largest power of two up to 256 that divides the
// address. The preference's MIN_ALIGNMENT attributes take it per operand, so the
// heuristic's answer tracks the actual buffers like ATen's does.
uint32_t alignment_of(uintptr_t address) {
  uint32_t alignment = 256;
  for (;; alignment /= 2) {
    if (!(address % alignment)) return alignment;
  }
}

// CUDABlas.cpp detail::cublasAdjustLdLevel3, verbatim (the v2.14 branch shapes matter:
// each op clamps to its own leading dimension, so a non-transposed B with n == 1 keeps
// ldb = k rather than collapsing to 1 - the transcription error this file carried
// through round 1, where no production shape ever hit the clamps).
void adjust_ld(char transa, char transb, int64_t m, int64_t n, int64_t k, int64_t *lda,
               int64_t *ldb, int64_t *ldc) {
  const bool ta = transa != 'n' && transa != 'N';
  const bool tb = transb != 'n' && transb != 'N';
  if (n <= 1) *ldc = std::max<int64_t>(m, 1);
  if (ta) {
    if (m <= 1) *lda = std::max<int64_t>(k, 1);
  } else {
    if (k <= 1) *lda = std::max<int64_t>(m, 1);
  }
  if (tb) {
    if (k <= 1) *ldb = std::max<int64_t>(n, 1);
  } else {
    if (n <= 1) *ldb = std::max<int64_t>(k, 1);
  }
}

/** The per-call handle state ATen's getCurrentCUDABlasHandle applies: stream, workspace
 *  of the default size, and CUBLAS_DEFAULT_MATH (allowTF32CuBLAS is off). */
void set_handle_state(BlasState &state, cudaStream_t stream) {
  TORCH_CUDABLAS_CHECK(cublasSetStream(state.handle, stream));
  TORCH_CUDABLAS_CHECK(cublasSetWorkspace(state.handle, state.classic_ws, kClassicWorkspace));
  TORCH_CUDABLAS_CHECK(cublasSetMathMode(state.handle, CUBLAS_DEFAULT_MATH));
}

/** CUDABlas.cpp gemm_internal_cublas for fp32/bf16, alpha=1 beta=0: the ATen argument
 *  order (cublas's column-major m/n/k and ld's, cublasAdjustLdLevel3's degenerate
 *  clamps included) with the bf16 math-mode bracket the un-batched helper applies. */
void gemm_classic(BlasState &state, char transa, char transb, int64_t m, int64_t n,
                  int64_t k, const void *a, int64_t lda, const void *b, int64_t ldb, void *c,
                  int64_t ldc, at::ScalarType dt) {
  std::scoped_lock lock(state.mu);
  set_handle_state(state, at::cuda::getCurrentCUDAStream());
  adjust_ld(transa, transb, m, n, k, &lda, &ldb, &ldc);
  const float one = 1.0f, zero = 0.0f;
  if (dt == at::kFloat) {
    TORCH_CUDABLAS_CHECK(cublasSgemm(state.handle, cublas_op(transa), cublas_op(transb), m, n,
                                     k, &one, static_cast<const float *>(a), lda,
                                     static_cast<const float *>(b), ldb, &zero,
                                     static_cast<float *>(c), ldc));
  } else {
    // gemm_internal_cublas_bfloat16_helper: GemmEx with CUBLAS_DEFAULT_MATH held
    // across the call (bf16 reduced-precision reduction stays allowed, so no
    // DISALLOW mask) and the DEFAULT_TENSOR_OP algo picker.
    TORCH_CUDABLAS_CHECK(cublasSetMathMode(state.handle, CUBLAS_DEFAULT_MATH));
    TORCH_CUDABLAS_CHECK(cublasGemmEx(state.handle, cublas_op(transa), cublas_op(transb), m, n,
                                      k, &one, a, CUDA_R_16BF, lda, b, CUDA_R_16BF, ldb, &zero,
                                      c, CUDA_R_16BF, ldc, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    TORCH_CUDABLAS_CHECK(cublasSetMathMode(state.handle, CUBLAS_DEFAULT_MATH));
  }
}

/** CUDABlas.cpp bgemm_internal_cublas for fp32/bf16, alpha=1 beta=0. The bf16 batched
 *  helper never touches the math mode, unlike the un-batched one above. */
void gemm_strided_batched(BlasState &state, char transa, char transb, int64_t m, int64_t n,
                          int64_t k, const void *a, int64_t lda, int64_t stridea,
                          const void *b, int64_t ldb, int64_t strideb, void *c, int64_t ldc,
                          int64_t stridec, int64_t num_batches, at::ScalarType dt) {
  std::scoped_lock lock(state.mu);
  set_handle_state(state, at::cuda::getCurrentCUDAStream());
  adjust_ld(transa, transb, m, n, k, &lda, &ldb, &ldc);
  const float one = 1.0f, zero = 0.0f;
  if (dt == at::kFloat) {
    TORCH_CUDABLAS_CHECK(cublasSgemmStridedBatched(
        state.handle, cublas_op(transa), cublas_op(transb), static_cast<int>(m),
        static_cast<int>(n), static_cast<int>(k), &one, static_cast<const float *>(a),
        static_cast<int>(lda), stridea, static_cast<const float *>(b),
        static_cast<int>(ldb), strideb, &zero, static_cast<float *>(c),
        static_cast<int>(ldc), stridec, static_cast<int>(num_batches)));
  } else {
    TORCH_CUDABLAS_CHECK(cublasGemmStridedBatchedEx(
        state.handle, cublas_op(transa), cublas_op(transb), static_cast<int>(m),
        static_cast<int>(n), static_cast<int>(k), &one, a, CUDA_R_16BF,
        static_cast<int>(lda), stridea, b, CUDA_R_16BF, static_cast<int>(ldb), strideb, &zero,
        c, CUDA_R_16BF, static_cast<int>(ldc), stridec, static_cast<int>(num_batches),
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }
}

/** ATen's at::linear for the bias-less path: row-major out[M,N] via the
 *  column-major identity, w passed in its stored [N,K] layout with TRANSA=T. */
void classic_gemm(const at::Tensor &x, const at::Tensor &w, at::Tensor &out) {
  BlasState &state = blas_state();
  const int64_t m_rows = out.size(0), n_cols = out.size(1), k = w.size(1);
  gemm_classic(state, 't', 'n', n_cols, m_rows, k, w.const_data_ptr(), k,
               x.const_data_ptr(), k, out.mutable_data_ptr(), n_cols, x.scalar_type());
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

/** baddbmm_out_cuda_impl (Blas.cpp:653) for beta=0, alpha=1: the result's own layout
 *  picks the gemm orientation, prepare_batch_matrix_for_cublas picks each operand's op
 *  flag and ld, and a single batch collapses into the un-batched gemm. Returns false
 *  when an operand would land in ATen's clone branch - deferring to at::matmul then
 *  runs the reference chain verbatim. */
bool bmm_impl(BlasState &state, const at::Tensor &batch1, const at::Tensor &batch2,
              at::Tensor &out) {
  at::IntArrayRef rs = out.strides(), rz = out.sizes();
  bool transpose_result = false;
  if ((rs[1] == 1) && ((rz[2] == 1) || (rs[2] >= std::max<int64_t>(1, rz[1])))) {
    // row-major result, borrowed as-is
  } else if ((rs[2] == 1) && (rz[1] == 1 || (rs[1] >= std::max<int64_t>(1, rz[2])))) {
    transpose_result = true;
  } else {
    return false;
  }
  const int leading_dim = transpose_result ? 1 : 2;
  const int64_t m = rz[transpose_result ? 2 : 1];
  const int64_t n = rz[leading_dim];
  const int64_t k = (transpose_result ? batch2 : batch1).sizes()[leading_dim];
  // prepare_batch_matrix_for_cublas, parameter names as declared there; the two call
  // sites pass (m, k) and (k, n) respectively.
  const auto prepare = [&](const at::Tensor &t, int64_t m_, int64_t n_, bool &transpose_tensor,
                           int64_t &ld) {
    at::IntArrayRef ts = t.strides();
    const int fast_dim = transpose_result ? 2 : 1;
    const int lead = transpose_result ? 1 : 2;
    if (ts[fast_dim] == 1 && ts[lead] >= std::max<int64_t>(1, m_)) {
      transpose_tensor = false;
      ld = ts[lead];
      return true;
    }
    if (ts[lead] == 1 && ts[fast_dim] >= std::max<int64_t>(1, n_)) {
      transpose_tensor = true;
      ld = ts[fast_dim];
      return true;
    }
    return false;  // ATen clones (or borrows with a non-obvious op flip) here
  };
  bool transpose_batch1 = false, transpose_batch2 = false;
  int64_t lda = 0, ldb = 0;
  const at::Tensor &a_mat = transpose_result ? batch2 : batch1;
  const at::Tensor &b_mat = transpose_result ? batch1 : batch2;
  if (!prepare(a_mat, m, k, transpose_batch1, lda) ||
      !prepare(b_mat, k, n, transpose_batch2, ldb)) {
    return false;
  }
  const int64_t ldc = rs[leading_dim];
  if (rz[0] == 1) {
    gemm_classic(state, transpose_batch1 ? 't' : 'n', transpose_batch2 ? 't' : 'n', m, n, k,
                 a_mat.const_data_ptr(), lda, b_mat.const_data_ptr(), ldb,
                 out.mutable_data_ptr(), ldc, batch1.scalar_type());
  } else {
    gemm_strided_batched(state, transpose_batch1 ? 't' : 'n', transpose_batch2 ? 't' : 'n', m,
                         n, k, a_mat.const_data_ptr(), lda, a_mat.strides()[0],
                         b_mat.const_data_ptr(), ldb, b_mat.strides()[0],
                         out.mutable_data_ptr(), ldc, rs[0], rz[0], batch1.scalar_type());
  }
  return true;
}

/** The flatten(2).transpose(1, 2) view of a contiguous (B, C, H, W): at::linear routes
 *  it through at::matmul, where should_fold fails for B >= 2 (merging the batch and
 *  token dims needs a copy) and the bmm branch takes over, but succeeds for B == 1
 *  (computeStride drops the size-1 batch dim, leaving a column-major 2D view). */
bool transposed_view_claimable(const at::Tensor &x, const at::Tensor &w) {
  if (!lt_gemm_enabled() || !x.is_cuda() || !w.is_cuda()) return false;
  const at::ScalarType dt = x.scalar_type();
  if (dt != at::kFloat && dt != at::kBFloat16) return false;
  if (w.scalar_type() != dt || w.dim() != 2 || !w.is_contiguous()) return false;
  if (x.dim() != 3 || x.size(2) != w.size(1) || x.numel() == 0) return false;
  if (x.stride(1) != 1 || x.stride(2) != x.size(1)) return false;
  // stride(0) only feeds the B >= 2 batch stride; a size-1 batch dim absorbs any value.
  return x.size(0) == 1 || x.stride(0) == x.size(1) * x.size(2);
}

}  // namespace

at::Tensor lt_linear(const at::Tensor &x, const at::Tensor &w, const at::Tensor &bias) {
  if (!bias.defined() && transposed_view_claimable(x, w)) {
    const int64_t b = x.size(0), rows = x.size(1), c = w.size(1), n = w.size(0);
    at::Tensor out = draw::create_empty({b, rows, n}, x.options());
    if (b == 1) {
      // should_fold's B == 1 outcome: (rows, C) with strides (1, C) mm the weight
      // transpose, i.e. cublasCommonArgs on a column-major mat1 and a column-major
      // mat2 - both flags flip to T with lda = C, ldb = rows.
      gemm_classic(blas_state(), 't', 't', n, rows, c, w.const_data_ptr(), c,
                   x.const_data_ptr(), rows, out.mutable_data_ptr(), n, x.scalar_type());
      ++route_stats().bmm;
      return out;
    }
    // The B >= 2 bmm branch: the weight rides an expanded (B, C, N) view with batch
    // stride 0. bmm_impl applies baddbmm's derivation; the flags and ld's come out the
    // same as the B == 1 fold (w.t() keeps strides (1, C)), only the cublas entry
    // differs - strided-batched instead of the single gemm.
    at::Tensor wT_batch = w.t().expand({b, c, n});
    if (bmm_impl(blas_state(), x, wT_batch, out)) {
      ++route_stats().bmm;
      return out;
    }
    ++route_stats().fallback;
    return at::linear(x, w);
  }
  if (!claimable(x, w, bias)) {
    ++route_stats().fallback;
    return at::linear(x, w, bias.defined() ? bias : at::Tensor());
  }
  const int64_t n = w.size(0), k = w.size(1);
  const int64_t m = x.numel() / k;
  at::Tensor out = draw::create_empty({m, n}, x.options());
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

at::Tensor lt_matmul(const at::Tensor &a, const at::Tensor &b) {
  const bool dtype_ok = a.is_cuda() && b.is_cuda() && a.scalar_type() == b.scalar_type() &&
                        (a.scalar_type() == at::kFloat || a.scalar_type() == at::kBFloat16);
  if (dtype_ok && lt_gemm_enabled() && b.dim() == 2 && a.dim() <= 3 && a.is_contiguous() &&
      a.numel() > 0 && b.numel() > 0 && b.size(0) == a.size(-1) &&
      (b.is_contiguous() || (b.stride(0) == 1 && b.stride(1) == b.size(0)))) {
    // _matmul_impl's should_fold branch: a's leading dims merge into the row count
    // (a contiguous reshapes to (M', K) as a view), then mm runs with b in cublas's
    // A slot. cublasCommonArgs: row-major b keeps 'n' with lda = N, the transpose view
    // of a row-major b flips to 't' with lda = K.
    const int64_t k = a.size(-1), n = b.size(1);
    const int64_t m = a.numel() / k;
    std::vector<int64_t> shape = a.sizes().vec();
    shape.back() = n;
    at::Tensor out = draw::create_empty(shape, a.options());
    const char transa = b.is_contiguous() ? 'n' : 't';
    const int64_t lda = b.is_contiguous() ? b.stride(0) : b.stride(1);
    gemm_classic(blas_state(), transa, 'n', n, m, k, b.const_data_ptr(), lda,
                 a.const_data_ptr(), k, out.mutable_data_ptr(), n, a.scalar_type());
    ++route_stats().mm;
    return out;
  }
  if (dtype_ok && lt_gemm_enabled() && a.dim() == 3 && b.dim() == 3 && a.numel() > 0 &&
      b.numel() > 0 && a.size(0) == b.size(0) && b.size(1) == a.size(2)) {
    // _matmul_impl's bmm branch for matching batch dims (no broadcast; ATen's
    // expand/reshape pair is the identity view then).
    at::Tensor out = draw::create_empty({a.size(0), a.size(1), b.size(2)}, a.options());
    if (bmm_impl(blas_state(), a, b, out)) {
      ++route_stats().bmm;
      return out;
    }
    ++route_stats().fallback;
    return at::matmul(a, b);
  }
  ++route_stats().fallback;
  return at::matmul(a, b);
}

const LtRouteStats &lt_route_stats() { return route_stats(); }

}  // namespace draw
