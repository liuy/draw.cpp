// The kernel-launch half of the mem-efficient SDPA vendor (the dense forward
// of _efficient_attention_forward, attention.cu:1515-2003 under the CUDA
// branch, plus its _scaled_dot_product_efficient_attention_cuda caller's
// process_chunk transpose, attention.cu:1304-1337). Transcribed call for call;
// the two deviations are the documented vendor-scope narrows: (a) only the
// dense path - seqstart/seqlen_k/window/dropout are never fed (the .cpp
// wrapper stands down on those), (b) dispatch_cutlassF's cc window is pinned
// to [80,121], which is exactly what the vendored .cu files instantiate (all
// 9 kernels the sm80 dispatches list for f32/bf16/f16; ATen's other arches
// and the notaligned files are not vendored).
// Compiled out-of-band by CMakeLists.txt's MEMEFF_NVCC rules with the wheel's
// exact flags; the kernel objects it links against are SASS-identical to
// libtorch_cuda.so's sm_86 mem_eff cubins.
#include "sdpa_memeff.h"
#include "create.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include <ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernels/cutlassF.h>
#include <ATen/native/transformers/cuda/mem_eff_attention/pytorch_utils.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace draw {
namespace memeff {
namespace {

using PyTorchMemEffAttention::AttentionKernel;

// The vendored pytorch_utils.h speaks at::ScalarType (a header enum, no
// libtorch linkage); the fat-Tensor allocations map it locally.
DType aten_sctype_to_dtype(c10::ScalarType t) {
  switch (t) {
    case c10::kFloat: return DType::Float;
    case c10::kBFloat16: return DType::BFloat16;
    case c10::kHalf: return DType::Half;
    default: throw std::runtime_error("mem-eff output dtype not claimed");
  }
}

[[noreturn]] void check_fail(const std::string &msg) { throw std::runtime_error(msg); }
#define MEMEFF_CHECK(cond, msg) \
  if (!(cond)) check_fail(msg)
#define MEMEFF_CHECK_CUDA(expr) \
  do { \
    const cudaError_t err_ = (expr); \
    if (err_ != cudaSuccess) { \
      check_fail(std::string("CUDA error: ") + cudaGetErrorString(err_)); \
    } \
  } while (0)
// CHECK_NOSPARSE_LASTCONTIGUOUS_CUDA (gemm_kernel_utils.h), dense regime.
#define MEMEFF_CHECK_LASTCONTIGUOUS(t) \
  MEMEFF_CHECK((t).stride(-1) == 1 || (t).size(-1) == 1, \
               std::string(#t) + " must be contiguous in the last dim")

// ATen's CUDAGuard role: save/set/restore around the launch.
struct MemeffCudaguard {
  int prev = -1;
  explicit MemeffCudaguard(int dev) { cudaGetDevice(&prev); cudaSetDevice(dev); }
  ~MemeffCudaguard() { cudaSetDevice(prev); }
};

// sdp_utils_cpp.h: calculate_scale - 1/sqrt(head_dim) in double, narrowed to
// the kernel's accum_t (float) on assignment.
float calculate_scale(const Tensor &query, const std::optional<double> &scale) {
  const double softmax_scale =
      scale.has_value() ? scale.value() : 1.0 / std::sqrt(static_cast<double>(query.size(-1)));
  return static_cast<float>(softmax_scale);
}

// The arguments _efficient_attention_forward derives before dispatching
// (attention.cu:1594-1598, dense: no seqstart, so the max seqlens are the
// dense sizes).
struct LaunchArgs {
  const Tensor &query;  // (B, S, H, K) - already transposed
  const Tensor &key;
  const Tensor &value;
  const std::optional<Tensor> &bias;
  int64_t custom_mask_type;
  bool compute_logsumexp;
  const std::optional<double> &scale;
  int64_t B, M, num_heads, num_heads_kv, max_seqlen_q, max_seqlen_k;
  size_t maxShmem;
  cudaStream_t stream;
};

// attention.cu:1819-1986's launchKernel, verbatim for the dense inputs the
// wrapper feeds it (no dropout, no seqstart, no seqlen_k, no window). Returns
// false when this kernel is not compatible; true after launching.
template <typename Kernel>
bool launch_kernel(void (*kernel_fn)(typename Kernel::Params), const LaunchArgs &a,
                   Tensor &res) {
  using scalar_t = typename Kernel::scalar_t;
  const Tensor &query = a.query, &key = a.key, &value = a.value;
  const std::optional<Tensor> &bias = a.bias;

  // Check if this kernel is compatible
  if (value.size(3) > Kernel::kMaxK || key.size(3) > Kernel::kMaxK) {
    return false;
  }
  // Alignment
  const auto is_ptr_aligned = [](const void *ptr, int64_t alignment_bytes) {
    return uint64_t(ptr) % alignment_bytes == 0;
  };
  if ((query.stride(2) % Kernel::kAlignmentQ) || (key.stride(2) % Kernel::kAlignmentK) ||
      (value.stride(2) % Kernel::kAlignmentV) ||
      !is_ptr_aligned(query.const_data_ptr(), Kernel::kAlignmentQ * sizeof(scalar_t)) ||
      !is_ptr_aligned(key.const_data_ptr(), Kernel::kAlignmentK * sizeof(scalar_t)) ||
      !is_ptr_aligned(value.const_data_ptr(), Kernel::kAlignmentV * sizeof(scalar_t))) {
    return false;
  }
  // Uses too much shmem
  size_t smem_bytes = sizeof(typename Kernel::SharedStorage);
  if (smem_bytes > a.maxShmem) {
    return false;
  }

  const int64_t B = a.B, M = a.M, num_heads = a.num_heads;
  const int64_t Kv = value.size(3);
  res = create_empty({B, M, num_heads, Kv}, DType(aten_sctype_to_dtype(
                      CutlassToAtenDtype<scalar_t>::atScalarType())), query.device());

  // NOTE: Should be aligned (by padding) in case M is
  // not a good number for loading during backward
  constexpr int64_t kAlignLSE = Kernel::kAlignLSE;
  Tensor logsumexp = create_empty(
      {B, num_heads,
       a.compute_logsumexp ? gemm_kernel_utils::ceil_div<int64_t>(M, kAlignLSE) * kAlignLSE : 0},
      DType::Float, query.device());
  if (num_heads == 0) {
    return true;
  }
  typename Kernel::Params p;
  p.query_ptr = (const scalar_t *)query.const_data_ptr();
  p.key_ptr = (const scalar_t *)key.const_data_ptr();
  p.value_ptr = (const scalar_t *)value.const_data_ptr();
  p.logsumexp_ptr =
      a.compute_logsumexp ? (typename Kernel::lse_scalar_t *)logsumexp.data_ptr() : nullptr;
  Tensor output_accum;
  if (Kernel::kNeedsOutputAccumulatorBuffer) {
    // The buffer dtype is output_accum_t's (fp32 for the half kernels), not
    // scalar_t's - a scalar_t-sized buffer is half the bytes the intermediate
    // epilogue writes (accum fragments stride head_dim_value*num_heads floats)
    // and every key iteration but the last lands past its end (the gmem
    // kernels' 25k memcheck errors).
    output_accum =
        create_empty({B, M, num_heads, Kv}, DType(aten_sctype_to_dtype(
                     CutlassToAtenDtype<typename Kernel::output_accum_t>::atScalarType())),
                     query.device());
    p.output_accum_ptr = (typename Kernel::output_accum_t *)output_accum.data_ptr();
  } else {
    p.output_accum_ptr = nullptr;
  }
  p.output_ptr = (typename Kernel::output_t *)res.data_ptr();

  // Dense: no seqstart pointers.
  p.num_heads = num_heads;
  p.q_heads_per_kv = num_heads / a.num_heads_kv;
  p.head_dim = query.size(3);
  p.head_dim_value = value.size(3);
  p.num_queries = a.max_seqlen_q;
  p.num_keys = a.max_seqlen_k;
  p.num_batches = B;
  p.custom_mask_type = a.custom_mask_type;

  p.seqlen_k_ptr = nullptr;
  p.scale = calculate_scale(query, a.scale);

  ASSIGN_CHECK_OVERFLOW(p.q_strideB, query.stride(0));
  ASSIGN_CHECK_OVERFLOW(p.k_strideB, key.stride(0));
  ASSIGN_CHECK_OVERFLOW(p.v_strideB, value.stride(0));
  ASSIGN_CHECK_OVERFLOW(p.q_strideM, query.stride(1));
  ASSIGN_CHECK_OVERFLOW(p.k_strideM, key.stride(1));
  ASSIGN_CHECK_OVERFLOW(p.v_strideM, value.stride(1));
  ASSIGN_CHECK_OVERFLOW(p.q_strideH, query.stride(2));
  ASSIGN_CHECK_OVERFLOW(p.k_strideH, key.stride(2));
  ASSIGN_CHECK_OVERFLOW(p.v_strideH, value.stride(2));
  ASSIGN_CHECK_OVERFLOW(p.o_strideM, res.stride(1));

  if (bias.has_value()) {
    MEMEFF_CHECK_LASTCONTIGUOUS((*bias));
    MEMEFF_CHECK(bias->scalar_type() == aten_sctype_to_dtype(CutlassToAtenDtype<scalar_t>::atScalarType()),
                 "invalid dtype for bias - should match query's dtype");
    p.attn_bias_ptr = (const scalar_t *)bias->const_data_ptr();

    MEMEFF_CHECK(bias->dim() == 4, "Bias expected in BMHK format");
    MEMEFF_CHECK(bias->size(0) == query.size(0), "attn_bias: wrong shape (batch dimension)");
    MEMEFF_CHECK(bias->size(1) == query.size(2), "attn_bias: wrong shape (head dimension)");
    MEMEFF_CHECK(bias->size(2) == query.size(1), "attn_bias: wrong shape (seqlenQ dimension)");
    MEMEFF_CHECK(bias->size(3) == key.size(1), "attn_bias: wrong shape (seqlenKV dimension)");
    ASSIGN_CHECK_OVERFLOW(p.bias_strideB, bias->stride(0));
    ASSIGN_CHECK_OVERFLOW(p.bias_strideH, bias->stride(1));
    ASSIGN_CHECK_OVERFLOW(p.bias_strideM, bias->stride(2));
    TORCH_CHECK(bias->stride(3) == 1,
                "attn_bias: wrong alignment (last dimension must be contiguous)");
  }

  p.use_dropout = false;

  if (smem_bytes > 0xc000) {
    auto err = cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    smem_bytes);
    MEMEFF_CHECK(err != cudaErrorInvalidValue,
                 (std::string("This GPU does not have enough shared-memory (kernel requires ") +
                  std::to_string(smem_bytes / 1024) + " kb)"));
    MEMEFF_CHECK_CUDA(err);
  }
  auto blocks = p.getBlocksGrid();
  if (blocks.x * blocks.y * blocks.z == 0 || key.size(1) == 0) {
    res.zero_();
    return true;
  }
  Kernel::check_supported(p);
  kernel_fn<<<blocks, p.getThreadsGrid(), smem_bytes, a.stream>>>(p);
  return true;
}

// The vendored instantiation set, one dispatch function per dtype mirroring
// kernels/cutlassF.h's own dispatch_cutlassF_{dtype}_sm80: the three aligned
// kernels in dispatch order, first-come-first-launched.
bool dispatch_cutlassF_bf16_sm80(const LaunchArgs &a, Tensor &res) {
  using K64x64rf = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, true, true>;
  using K64x128rf = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;
  using K32x128gmem = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 32, 128, 65536, true, true>;
  if (launch_kernel<K64x64rf>(fmha_cutlassF_bf16_aligned_64x64_rf_sm80, a, res)) return true;
  if (launch_kernel<K64x128rf>(fmha_cutlassF_bf16_aligned_64x128_rf_sm80, a, res)) return true;
  return launch_kernel<K32x128gmem>(fmha_cutlassF_bf16_aligned_32x128_gmem_sm80, a, res);
}

bool dispatch_cutlassF_f16_sm80(const LaunchArgs &a, Tensor &res) {
  using K64x64rf = AttentionKernel<cutlass::half_t, cutlass::arch::Sm80, true, 64, 64, 64, true, true>;
  using K64x128rf = AttentionKernel<cutlass::half_t, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;
  using K32x128gmem = AttentionKernel<cutlass::half_t, cutlass::arch::Sm80, true, 32, 128, 65536, true, true>;
  if (launch_kernel<K64x64rf>(fmha_cutlassF_f16_aligned_64x64_rf_sm80, a, res)) return true;
  if (launch_kernel<K64x128rf>(fmha_cutlassF_f16_aligned_64x128_rf_sm80, a, res)) return true;
  return launch_kernel<K32x128gmem>(fmha_cutlassF_f16_aligned_32x128_gmem_sm80, a, res);
}

bool dispatch_cutlassF_f32_sm80(const LaunchArgs &a, Tensor &res) {
  using K64x64rf = AttentionKernel<float, cutlass::arch::Sm80, true, 64, 64, 64, true, true>;
  using K64x128rf = AttentionKernel<float, cutlass::arch::Sm80, true, 64, 128, 128, true, true>;
  using K32x128gmem = AttentionKernel<float, cutlass::arch::Sm80, true, 32, 128, 65536, true, true>;
  if (launch_kernel<K64x64rf>(fmha_cutlassF_f32_aligned_64x64_rf_sm80, a, res)) return true;
  if (launch_kernel<K64x128rf>(fmha_cutlassF_f32_aligned_64x128_rf_sm80, a, res)) return true;
  return launch_kernel<K32x128gmem>(fmha_cutlassF_f32_aligned_32x128_gmem_sm80, a, res);
}

}  // namespace

Tensor launch_efficient_forward(const Tensor &query, const Tensor &key,
                                    const Tensor &value,
                                    const std::optional<Tensor> &bias, double dropout_p,
                                    int64_t custom_mask_type, bool compute_logsumexp,
                                    std::optional<double> scale) {
  // process_chunk's transposes (attention.cu:1309-1311): the kernel contract
  // is (B, S, H, K).
  Tensor q_t = query.transpose(1, 2);
  Tensor k_t = key.transpose(1, 2);
  Tensor v_t = value.transpose(1, 2);

  // _efficient_attention_forward's TORCH_CHECKs (attention.cu:1540-1589),
  // dense branch: seqstart absent.
  MEMEFF_CHECK(query.dim() == 4, "query must be 4D");
  MEMEFF_CHECK(key.dim() == 4, "key must be 4D");
  MEMEFF_CHECK(value.dim() == 4, "value must be 4D");
  MEMEFF_CHECK(query.size(0) == key.size(0) && query.size(0) == value.size(0),
               "batch sizes must match");
  MEMEFF_CHECK(key.size(1) == value.size(1), "key/value head counts must match");
  const int64_t num_heads = q_t.size(2);
  const int64_t num_heads_kv = k_t.size(2);
  MEMEFF_CHECK(num_heads_kv == v_t.size(2), "kv head mismatch");
  MEMEFF_CHECK((num_heads == 0 && num_heads_kv == 0) ||
                  (num_heads > 0 && num_heads_kv > 0 && num_heads % num_heads_kv == 0),
               "Number of heads in key/value must divide number of heads in query");
  MEMEFF_CHECK(query.size(3) == key.size(3), "q/k head dims must match");

  MEMEFF_CHECK_LASTCONTIGUOUS(q_t);
  MEMEFF_CHECK_LASTCONTIGUOUS(k_t);
  MEMEFF_CHECK_LASTCONTIGUOUS(v_t);

  const int q_dev = q_t.device().index >= 0 ? q_t.device().index : 0;
  MemeffCudaguard device_guard{q_dev};
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  // Vendor scope: dropout feeds the philox state the transcribed path does
  // not pack; the wrapper already stood down, this is defense in depth.
  if (std::fpclassify(dropout_p) != FP_ZERO) {
    return Tensor();
  }

  auto *p = new cudaDeviceProp;
  cudaGetDeviceProperties(p, q_dev);
  int computeCapability = p->major * 10 + p->minor;
  if (computeCapability == 121) {
    computeCapability = 120;
  }
  const size_t maxShmem = p->sharedMemPerBlockOptin;

  // DISPATCH_TYPES + dispatch_cutlassF<scalar_t> (attention.cu:1989-1991),
  // narrowed to the vendored cc window.
  bool kernel_launched = false;
  Tensor res;
  if (computeCapability < 80 || computeCapability > 121) {
    return Tensor();
  }
  LaunchArgs args{q_t,     k_t,    v_t,    bias, custom_mask_type, compute_logsumexp, scale,
                  q_t.size(0), q_t.size(1), num_heads, num_heads_kv,
                  q_t.size(1), k_t.size(1), maxShmem, stream};
  if (query.scalar_type() == DType::Float) {
    kernel_launched = dispatch_cutlassF_f32_sm80(args, res);
  } else if (query.scalar_type() == DType::Half) {
    kernel_launched = dispatch_cutlassF_f16_sm80(args, res);
  } else if (query.scalar_type() == DType::BFloat16) {
    kernel_launched = dispatch_cutlassF_bf16_sm80(args, res);
  }
  // ATen TORCH_CHECK-fails here (attention.cu:1992); an undefined tensor back
  // means a transcription mismatch and the wrapper turns it into a throw.
  if (!kernel_launched) {
    return Tensor();
  }
  MEMEFF_CHECK_CUDA(cudaGetLastError());
  return res.transpose(1, 2);
}

}  // namespace memeff
}  // namespace draw
