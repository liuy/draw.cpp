// Mirrors comfy_kitchen v0.2.45: sage_attention.py (_validate_inputs order,
// _select_cta_k, workspace byte layout) and dlpack_bindings.cpp (launch_sage_sdpa's
// stride packing). Line references name those files.
#include "kitchen_attn.h"
#include "create.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

// The vendored kernels (third_party/comfy-kitchen, sage_attn_launcher.cu:129,
// quant_qk_int8.cu:751, quant_v_int8.cu:280).
extern "C" void launch_quant_qk_per_thread_int8(
    const void *q, void *q_int8, void *q_scale, const void *k, void *k_int8,
    void *k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
    int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
    int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void *anchor_indices,
    cudaStream_t stream);
extern "C" void launch_quant_v_int8_kernel(const void *v, void *out, void *scale,
                                           int B, int H, int N, int D,
                                           int padded_N, int64_t sb, int64_t sh,
                                           int64_t sn, int input_dtype_code,
                                           cudaStream_t stream);
extern "C" bool launch_sage_attn_kernel(
    const void *q, const void *k, const void *v, void *o, const void *q_scale,
    const void *k_scale, const void *v_scale, const void *mask,
    int64_t mask_stride_b, int64_t mask_stride_h, int64_t mask_stride_q,
    int64_t mask_stride_k, int mask_dtype_code, int cta_k, int batch_size,
    int qo_len, int kv_len, int num_qo_heads, int num_kv_heads, int head_dim,
    int64_t stride_bz_q, int stride_seq_q, int64_t stride_h_q, int64_t stride_bz_k,
    int stride_seq_k, int64_t stride_h_k, int64_t stride_bz_v, int64_t stride_h_v,
    int stride_d_v, int64_t stride_bz_o, int stride_seq_o, int64_t stride_h_o,
    float sm_scale, int output_dtype_code, cudaStream_t stream,
    const float *mask_tile_bias, float *expanded_output);

namespace draw {
namespace {

// sage_attn_launcher.cu div_ceil.
int64_t div_ceil(int64_t a, int64_t b) { return (a + b - 1) / b; }

int device_capability() {
  int device = 0, major = 0, minor = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
    return 0;
  }
  return major * 10 + minor;
}

[[noreturn]] void check_fail(const std::string &msg) { throw std::runtime_error(msg); }

#define KITCHEN_CHECK(cond, msg) \
  if (!(cond)) check_fail(msg)

// sage_attention.py:57-79. Only the CUDA backend (no HIP in this build).
int select_cta_k(const Tensor &q, const Tensor &k, bool has_mask) {
  constexpr int kCtaK = 64;
  constexpr int kLargeCtaK = 128;
  const int64_t kv_length = k.size(-2);
  const int64_t kernel_head_dim = k.size(-1);
  if (!has_mask && kernel_head_dim >= 128 && kv_length > 1024) {
    // The D256 branches never fire at head_dim 128, kept for shape parity.
    return kLargeCtaK;
  }
  return kCtaK;
}

}  // namespace

bool kitchen_int8_attention_is_available() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
  return device_capability() >= 75;
}

Tensor kitchen_int8_attention(const Tensor &q, const Tensor &k, const Tensor &v,
                              std::optional<double> scale) {
  // _validate_inputs (sage_attention.py:165-219), trimmed to what this fixed call path
  // can produce: 4D bf16 CUDA with unit-stride head dim and matching batch/head geometry.
  KITCHEN_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "kitchen attention needs CUDA tensors");
  KITCHEN_CHECK(q.scalar_type() == DType::BFloat16 && k.scalar_type() == DType::BFloat16 &&
                    v.scalar_type() == DType::BFloat16,
                "kitchen attention runs bf16");
  KITCHEN_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "q/k/v must be [B, H, S, D]");
  KITCHEN_CHECK(q.size(-1) == k.size(-1) && q.size(-1) == v.size(-1), "head dims must match");
  KITCHEN_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1), "batch/heads must match");
  KITCHEN_CHECK(q.size(2) == v.size(2) && k.size(2) == v.size(2), "seq lens must match");
  KITCHEN_CHECK(q.size(3) == 128, "this path pins head_dim 128");
  KITCHEN_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1,
                "head dim must be contiguous");
  KITCHEN_CHECK(!scale.has_value(), "the flux3 call path never passes a scale");

  const int64_t B = q.size(0), H = q.size(1), Lq = q.size(2), Lk = k.size(2), D = q.size(3);
  const int cta_k = select_cta_k(q, k, false);
  const int64_t padded_Lk = div_ceil(Lk, cta_k) * cta_k;
  const int64_t key_tiles = div_ceil(Lk, cta_k);

  // sage_attention.py:286-297 workspace: qi, ki, vi, qs, ks, vs, anchors in that order
  // (bf16 output needs no fp32 staging).
  const int64_t query_scales = B * H * div_ceil(Lq, 128) * 32;  // D128: 32 per 128 queries
  const int64_t key_scales = B * H * key_tiles * 4;
  const int64_t channels = B * H * D;
  const int64_t nbytes = q.numel() + k.numel() + channels * padded_Lk +
                         4 * (query_scales + key_scales + channels + B * H);
  Tensor scratch = create_empty({nbytes}, DType::Byte, q.device());
  uint8_t *base = scratch.data_ptr<uint8_t>();
  const auto take = [&](int64_t bytes) {
    KITCHEN_CHECK(bytes <= nbytes - (base - scratch.data_ptr<uint8_t>()), "workspace overrun");
    uint8_t *p = base;
    base += bytes;
    return static_cast<void *>(p);
  };
  void *q_int8 = take(q.numel());
  void *k_int8 = take(k.numel());
  void *v_int8 = take(channels * padded_Lk);
  void *q_scale = take(4 * query_scales);
  void *k_scale = take(4 * key_scales);
  void *v_scale = take(4 * channels);
  void *anchor_indices = take(4 * B * H);
  KITCHEN_CHECK(reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 16 == 0,
                "the workspace must stay 16-byte aligned for the kernels");

  // dlpack_bindings.cpp launch_sage_sdpa (bf16 in/out, no mask, no fp32 staging).
  launch_quant_qk_per_thread_int8(
      q.const_data_ptr(), q_int8, q_scale, k.const_data_ptr(), k_int8, k_scale,
      static_cast<int>(B), static_cast<int>(H), static_cast<int>(Lq), static_cast<int>(H),
      static_cast<int>(Lk), static_cast<int>(D),
      128 /* BLKQ */, 32 /* WARPQ, D != 256 */, cta_k /* BLKK */, cta_k /* WARPK */,
      q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
      2 /* input bf16 */, anchor_indices, c10::cuda::getCurrentCUDAStream().stream());
  launch_quant_v_int8_kernel(v.const_data_ptr(), v_int8, v_scale, static_cast<int>(B),
                             static_cast<int>(H), static_cast<int>(Lk), static_cast<int>(D),
                             static_cast<int>(padded_Lk), v.stride(0), v.stride(1), v.stride(2),
                             2, c10::cuda::getCurrentCUDAStream().stream());

  // Quantization packs each head contiguously; strides mirror launch_sage_sdpa.
  const int64_t qi_st_h = Lq * D;
  const int64_t qi_st_bz = H * qi_st_h;
  const int64_t ki_st_h = Lk * D;
  const int64_t ki_st_bz = H * ki_st_h;
  const int v_st_d = static_cast<int>(padded_Lk);
  const int64_t v_st_h = D * padded_Lk;
  const int64_t v_st_bz = H * v_st_h;
  Tensor out = create_empty({B, H, Lq, D}, q.scalar_type(), q.device());
  launch_sage_attn_kernel(
      q_int8, k_int8, v_int8, out.data_ptr(), q_scale, k_scale, v_scale,
      nullptr /* mask */, 0, 0, 0, 0, -1 /* mask dtype */, cta_k,
      static_cast<int>(B), static_cast<int>(Lq), static_cast<int>(Lk), static_cast<int>(H),
      static_cast<int>(H), static_cast<int>(D),
      qi_st_bz, static_cast<int>(D), qi_st_h,
      ki_st_bz, static_cast<int>(D), ki_st_h,
      v_st_bz, v_st_h, v_st_d,
      qi_st_bz, static_cast<int>(D), qi_st_h,
      // python: original_head_dim**-0.5 in double, the binding takes float.
      static_cast<float>(std::pow(static_cast<double>(D), -0.5)),
      2 /* output bf16 */, c10::cuda::getCurrentCUDAStream().stream(), nullptr /* tile bias */,
      nullptr /* expanded fp32 out */);
  return out;
}

}  // namespace draw
