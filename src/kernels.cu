// The two elementwise chains that dominate the sampler's GPU time outside the GEMMs:
// per-row int8 quantization (absmax -> scale -> div -> round -> clamp -> cast) and the
// int32-to-bf16 rescale after the GEMM. Both fuse several ATen passes into one kernel and
// replicate ATen's arithmetic exactly (fp32 compute, bf16 round-to-nearest on every store,
// rintf for torch.round's half-to-even), which tests/test_quant.cpp pins bitwise against
// the CPU reference chain.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

/** One block per row; pass 1 reduces max|x|, pass 2 quantizes. The row is read twice,
 *  the second read hits L2 (a row is at most 24 KiB). */
__global__ void quant_rowwise_kernel(const __nv_bfloat16 *__restrict__ x, int8_t *__restrict__ q,
                                     float *__restrict__ scale_out, int64_t k) {
  const int64_t row = blockIdx.x;
  const __nv_bfloat16 *xr = x + row * k;
  __shared__ float red[kThreads];

  float local = 0.0f;
  for (int64_t i = threadIdx.x; i < k; i += kThreads) {
    const float v = __bfloat162float(xr[i]);
    local = fmaxf(local, fabsf(v));
  }
  red[threadIdx.x] = local;
  __syncthreads();
  for (int s = kThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
    __syncthreads();
  }
  // ATen: scale = (absmax_f32 / 127.0).clamp_min(1e-30); s_math = bf16(scale), and a zero
  // s_math is replaced by the dtype's smallest normal so the division cannot inf. CUDA
  // ATen folds the scalar division into a reciprocal multiply, which rounds 1 ulp
  // differently from a true fp32 division - that exact sequence is replicated here.
  const float absmax = red[0];
  const float scale = fmaxf(absmax * (1.0f / 127.0f), 1e-30f);
  if (threadIdx.x == 0) scale_out[row] = scale;
  const __nv_bfloat16 s_math = __float2bfloat16(scale);
  const float divisor = (s_math == __nv_bfloat16(0.0f)) ? FLT_MIN : __bfloat162float(s_math);

  for (int64_t i = threadIdx.x; i < k; i += kThreads) {
    const __nv_bfloat16 tb = __float2bfloat16(__bfloat162float(xr[i]) / divisor);
    const float r = rintf(__bfloat162float(tb));
    q[row * k + i] = static_cast<int8_t>(fminf(fmaxf(r, -128.0f), 127.0f));
  }
}

/** out[i] = bf16( fp32(acc[i]) * (sx[i / n] * ws[i % n]) ), same two fp32 roundings as the
 *  ATen chain (scale outer product first, then multiply, then the bf16 store). */
__global__ void rescale_int32_kernel(const int32_t *__restrict__ acc, const float *__restrict__ sx,
                                     const float *__restrict__ ws, __nv_bfloat16 *__restrict__ out,
                                     int64_t total, int64_t n) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const float s2 = sx[i / n] * ws[i % n];
    out[i] = __float2bfloat16(static_cast<float>(acc[i]) * s2);
  }
}

}  // namespace

extern "C" void draw_quant_rowwise(const void *x_bf16, void *q_int8, void *scale_f32,
                                   int64_t rows, int64_t k, cudaStream_t stream) {
  quant_rowwise_kernel<<<static_cast<unsigned int>(rows), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<int8_t *>(q_int8), static_cast<float *>(scale_f32), k);
}

extern "C" void draw_rescale_int32(const void *acc_i32, const void *sx, const void *ws,
                                   void *out_bf16, int64_t total, int64_t n,
                                   cudaStream_t stream) {
  const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 32768);
  rescale_int32_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const int32_t *>(acc_i32), static_cast<const float *>(sx),
      static_cast<const float *>(ws), static_cast<__nv_bfloat16 *>(out_bf16),
      total, n);
}
