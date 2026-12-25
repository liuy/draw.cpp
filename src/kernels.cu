// The two elementwise chains that dominate the sampler's GPU time outside the GEMMs:
// per-row int8 quantization (absmax -> scale -> div -> round -> clamp -> cast) and the
// int32-to-bf16 rescale after the GEMM. Both fuse several ATen passes into one kernel and
// replicate ATen's arithmetic exactly (fp32 compute, bf16 round-to-nearest on every store,
// rintf for torch.round's half-to-even), which tests/test_quant.cpp pins bitwise against
// the CPU reference chain.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <c10/cuda/CUDAException.h>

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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

extern "C" void draw_rescale_int32(const void *acc_i32, const void *sx, const void *ws,
                                   void *out_bf16, int64_t total, int64_t n,
                                   cudaStream_t stream) {
  const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 32768);
  rescale_int32_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const int32_t *>(acc_i32), static_cast<const float *>(sx),
      static_cast<const float *>(ws), static_cast<__nv_bfloat16 *>(out_bf16),
      total, n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

/** out = bf16( bf16(silu_f32(gate)) * up ): ATen's silu kernel and its in-place mul as
 *  one pass, same two bf16 roundings. Rows are [gate (k) | up (k)], out width k. */
__global__ void swiglu_act_kernel(const __nv_bfloat16 *__restrict__ x,
                                  __nv_bfloat16 *__restrict__ out, int64_t total, int64_t k) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const int64_t row = i / k;
    const int64_t col = i % k;
    const float g = __bfloat162float(x[row * 2 * k + col]);
    const __nv_bfloat16 sil = __float2bfloat16(g / (1.0f + expf(-g)));
    out[i] = __float2bfloat16(__bfloat162float(sil) * __bfloat162float(x[row * 2 * k + k + col]));
  }
}

/** One rope pair at a time: out_even = f0*xe + f1*xo, out_odd = f2*xe + f3*xo, where pe
 *  rows hold (cos, -sin, sin, cos) for each of the 64 pairs - exactly apply_rope1's
 *  select(-1,0) mul + select(-1,1) addcmul in fp32, with no FMA contraction and a bf16
 *  RN store. q and k share one launch. */
__global__ void rope_pairs_kernel(const __nv_bfloat16 *__restrict__ qn,
                                  const __nv_bfloat16 *__restrict__ kn, const float *__restrict__ pe,
                                  __nv_bfloat16 *__restrict__ qo, __nv_bfloat16 *__restrict__ ko,
                                  int64_t total_pairs, int64_t pairs_per_head, int64_t row_stride,
                                  int64_t head_stride) {
  // total_pairs = S * heads * pairs_per_head; the pe row for position s is 4 floats per
  // pair: (cos, -sin, sin, cos) of pair i live at pe[s][4i .. 4i+3].
  const int64_t pairs_per_row = row_stride / 2;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total_pairs; idx += stride) {
    const int64_t s = idx / pairs_per_row;
    const int64_t rem = idx % pairs_per_row;
    const int64_t h = rem / pairs_per_head;
    const int64_t i = rem % pairs_per_head;
    const float *pf = pe + s * (pairs_per_head * 4);
    const int64_t off = s * row_stride + h * head_stride + 2 * i;
    const float f0 = pf[4 * i], f1 = pf[4 * i + 1], f2 = pf[4 * i + 2], f3 = pf[4 * i + 3];
    // apply_rope1 materializes the fp32 mul, then addcmul_ contracts t1*t2 + self into an
    // FMA; replicate exactly that two-rounding sequence.
    const float qe = __bfloat162float(qn[off]), qo_v = __bfloat162float(qn[off + 1]);
    qo[off] = __float2bfloat16(__fmaf_rn(f1, qo_v, __fmul_rn(f0, qe)));
    qo[off + 1] = __float2bfloat16(__fmaf_rn(f3, qo_v, __fmul_rn(f2, qe)));
    const float ke = __bfloat162float(kn[off]), ko_v = __bfloat162float(kn[off + 1]);
    ko[off] = __float2bfloat16(__fmaf_rn(f1, ko_v, __fmul_rn(f0, ke)));
    ko[off + 1] = __float2bfloat16(__fmaf_rn(f3, ko_v, __fmul_rn(f2, ke)));
  }
}

/** out = bf16( bf16(x * s[c]) + sh[c] ): the mul and the add of adaln's second half as
 *  two separately rounded ATen ops, one pass. */
__global__ void affine_add_kernel(const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ s,
                                  const __nv_bfloat16 *__restrict__ sh, __nv_bfloat16 *__restrict__ out,
                                  int64_t total, int64_t d) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += stride) {
    const int64_t c = i % d;
    const __nv_bfloat16 m = __float2bfloat16(__bfloat162float(x[i]) * __bfloat162float(s[c]));
    out[i] = __float2bfloat16(__fadd_rn(__bfloat162float(m), __bfloat162float(sh[c])));
  }
}
extern "C" void draw_swiglu_act(const void *x_bf16, void *out_bf16, int64_t total, int64_t k,
                                cudaStream_t stream) {
  const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 32768);
  swiglu_act_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<__nv_bfloat16 *>(out_bf16),
      total, k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

extern "C" void draw_rope_pairs(const void *q_norm, const void *k_norm, const void *pe_f32,
                                void *q_out, void *k_out, int64_t total_pairs,
                                int64_t pairs_per_head, int64_t row_stride, int64_t head_stride,
                                cudaStream_t stream) {
  const int64_t blocks =
      std::min<int64_t>((total_pairs + kThreads - 1) / kThreads, 32768);
  rope_pairs_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(q_norm), static_cast<const __nv_bfloat16 *>(k_norm),
      static_cast<const float *>(pe_f32), static_cast<__nv_bfloat16 *>(q_out),
      static_cast<__nv_bfloat16 *>(k_out), total_pairs, pairs_per_head, row_stride,
      head_stride);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

extern "C" void draw_affine_add(const void *x_bf16, const void *s_bf16, const void *sh_bf16,
                                void *out_bf16, int64_t total, int64_t d, cudaStream_t stream) {
  const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 32768);
  affine_add_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<const __nv_bfloat16 *>(s_bf16),
      static_cast<const __nv_bfloat16 *>(sh_bf16), static_cast<__nv_bfloat16 *>(out_bf16),
      total, d);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
