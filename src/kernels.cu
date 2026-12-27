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

namespace {

// ATen v2.14.0 vectorized rms_norm geometry (layer_norm_kernel.cu): for a 128-wide bf16
// row, warp lane l loads vec4 l and folds its squares sequentially; a shuffle-down tree
// (16,8,4,2,1) reduces the 32 partials and the other three warps of the 128-thread block
// contribute exact zeros. The bf16 squares are exact in fp32, so FMA contraction is
// value-neutral there. rstd = rsqrtf(sum/128 + eps) and the store is gamma * (rstd * x),
// the kernel's mul order, then one bf16 round.
struct Bf16x4 {
  __nv_bfloat16 v[4];
};

__device__ __forceinline__ float warp_sum_sq(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, off));
  }
  return v;
}

// norm+rope for one tensor's row; returns the four rotated bf16 values.
__device__ __forceinline__ Bf16x4 norm_rope_row(const Bf16x4 &x, const __nv_bfloat16 *gamma,
                                                const float *pf, float eps) {
  float xf[4];
#pragma unroll
  for (int j = 0; j < 4; j++) xf[j] = __bfloat162float(x.v[j]);
  // sequential per-lane fold: ((v0^2 + v1^2) + v2^2) + v3^2; the bf16 squares are exact,
  // only the adds round (ATen's online sum order).
  float s = __fmul_rn(xf[0], xf[0]);
#pragma unroll
  for (int j = 1; j < 4; j++) s = __fadd_rn(s, __fmul_rn(xf[j], xf[j]));
  s = warp_sum_sq(s);
  s = __shfl_sync(0xffffffffu, s, 0);
  const float rstd = rsqrtf(__fadd_rn(__fdiv_rn(s, 128.0f), eps));
  Bf16x4 nb;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float gf = __bfloat162float(gamma[4 * (threadIdx.x & 31) + j]);
    nb.v[j] = __float2bfloat16(__fmul_rn(gf, __fmul_rn(rstd, xf[j])));
  }
  // lane l holds elements 4l..4l+3, i.e. rope pairs 2l and 2l+1; each pair's pe row is
  // 4 floats of (cos,-sin,sin,cos).
  const int lane = threadIdx.x & 31;
  const float4 fa = *reinterpret_cast<const float4 *>(pf + 8 * lane);
  const float4 fb = *reinterpret_cast<const float4 *>(pf + 8 * lane + 4);
  const float xe0 = __bfloat162float(nb.v[0]), xo0 = __bfloat162float(nb.v[1]);
  const float xe1 = __bfloat162float(nb.v[2]), xo1 = __bfloat162float(nb.v[3]);
  Bf16x4 out;
  out.v[0] = __float2bfloat16(__fmaf_rn(fa.y, xo0, __fmul_rn(fa.x, xe0)));
  out.v[1] = __float2bfloat16(__fmaf_rn(fa.w, xo0, __fmul_rn(fa.z, xe0)));
  out.v[2] = __float2bfloat16(__fmaf_rn(fb.y, xo1, __fmul_rn(fb.x, xe1)));
  out.v[3] = __float2bfloat16(__fmaf_rn(fb.w, xo1, __fmul_rn(fb.z, xe1)));
  return out;
}

// The q/k rows may be strided views into the packed qkv GEMM output (DiT::attention's
// chunk(3) layout: token stride 3*heads*128), so the input offset walks the token stride
// while the outputs are written dense.
__global__ void rms_rope_fused_kernel(const __nv_bfloat16 *__restrict__ q,
                                      const __nv_bfloat16 *__restrict__ k,
                                      const float *__restrict__ pe,
                                      const __nv_bfloat16 *__restrict__ qg,
                                      const __nv_bfloat16 *__restrict__ kg,
                                      __nv_bfloat16 *__restrict__ qo, __nv_bfloat16 *__restrict__ ko,
                                      int rows, int heads, int64_t row_stride, float eps) {
  const int lane = threadIdx.x & 31;
  const int64_t w = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (w >= rows) return;
  const int64_t off = (w / heads) * row_stride + (w % heads) * 128;
  const int64_t out_off = w * 128;
  const float *pf = pe + (w / heads) * 256;
  const Bf16x4 qx = *reinterpret_cast<const Bf16x4 *>(q + off + 4 * lane);
  const Bf16x4 kx = *reinterpret_cast<const Bf16x4 *>(k + off + 4 * lane);
  *reinterpret_cast<Bf16x4 *>(qo + out_off + 4 * lane) = norm_rope_row(qx, qg, pf, eps);
  *reinterpret_cast<Bf16x4 *>(ko + out_off + 4 * lane) = norm_rope_row(kx, kg, pf, eps);
}

}  // namespace

extern "C" void draw_rms_rope_fused(const void *q_bf16, const void *k_bf16, const void *pe_f32,
                                    const void *q_gamma, const void *k_gamma, void *q_out,
                                    void *k_out, int64_t rows, int64_t heads,
                                    int64_t row_stride, float eps, cudaStream_t stream) {
  constexpr int kWarpsPerBlock = 8;
  const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  rms_rope_fused_kernel<<<static_cast<unsigned int>(blocks), kWarpsPerBlock * 32, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(q_bf16), static_cast<const __nv_bfloat16 *>(k_bf16),
      static_cast<const float *>(pe_f32), static_cast<const __nv_bfloat16 *>(q_gamma),
      static_cast<const __nv_bfloat16 *>(k_gamma), static_cast<__nv_bfloat16 *>(q_out),
      static_cast<__nv_bfloat16 *>(k_out), static_cast<int>(rows), static_cast<int>(heads),
      row_stride, eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

// ATen v2.14.0 vectorized layer_norm geometry for a 4096-wide bf16 row (adaln): a
// (32x,4y)=128-thread block per row, each thread folding 8 vec4s (32 elements) into
// Welford moments. nvcc's default -fmad contracts every mul+add of that chain into a
// single-rounding FMA (torch.addcmul-verified bitwise against ATen in
// tools/bench/probe_native_eager.py), so every step here is an explicit __fmaf_rn /
// __fdiv_rn. Reduce: shuffle-down Welford-combine tree within each warp, then the
// 4-warp shared-memory combine (offsets 2,1). sigma2/4096 -> rsqrtf(+eps); the store is
// rstd * (x - mean), then the adaln affine as two separately rounded ops.
constexpr int kLnVecs = 8;  // vec4 loads per thread = 4096 / (32x * 4y threads * 4)

__device__ __forceinline__ void welford_online(float v, float &m, float &s2, float &c) {
  const float delta = __fsub_rn(v, m);
  c = __fadd_rn(c, 1.0f);
  m = __fmaf_rn(delta, __fdiv_rn(1.0f, c), m);
  s2 = __fmaf_rn(delta, __fsub_rn(v, m), s2);
}

// cuWelfordCombine(dataB, dataA) in place on B.
__device__ __forceinline__ void welford_combine(float &mB, float &s2B, float &cB, float mA,
                                                float s2A, float cA) {
  const float delta = __fsub_rn(mB, mA);
  const float count = __fadd_rn(cA, cB);
  const float coef = __fdiv_rn(1.0f, count);
  const float nA = __fmul_rn(cA, coef);
  const float nB = __fmul_rn(cB, coef);
  mB = __fmaf_rn(nB, mB, __fmul_rn(nA, mA));
  s2B = __fmaf_rn(__fmul_rn(__fmul_rn(delta, delta), cA), nB, __fadd_rn(s2A, s2B));
  cB = count;
}

__global__ void adaln_fused_kernel(const __nv_bfloat16 *__restrict__ x,
                                   const __nv_bfloat16 *__restrict__ s2,
                                   const __nv_bfloat16 *__restrict__ sh,
                                   __nv_bfloat16 *__restrict__ out, int rows, float eps) {
  __shared__ float buf[4][3];
  const int thrx = threadIdx.x + threadIdx.y * 32;
  const int64_t row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16 *xr = x + row * 4096;
  __nv_bfloat16 *yr = out + row * 4096;

  float m = 0.0f, s2v = 0.0f, c = 0.0f;
#pragma unroll
  for (int kk = 0; kk < kLnVecs; kk++) {
    const Bf16x4 v4 = *reinterpret_cast<const Bf16x4 *>(xr + 4 * (thrx + 128 * kk));
#pragma unroll
    for (int j = 0; j < 4; j++) welford_online(__bfloat162float(v4.v[j]), m, s2v, c);
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float pm = __shfl_down_sync(0xffffffffu, m, off);
    const float ps = __shfl_down_sync(0xffffffffu, s2v, off);
    const float pc = __shfl_down_sync(0xffffffffu, c, off);
    welford_combine(m, s2v, c, pm, ps, pc);
  }
  // inter-warp: only lane 0 of each warp carries its warp total; upper warps write the
  // shared slots, lower warps merge, exactly the layer_norm_kernel.cu loop.
  for (int off = 2; off > 0; off >>= 1) {
    if (threadIdx.x == 0 && threadIdx.y >= off && threadIdx.y < 2 * off) {
      buf[threadIdx.y - off][0] = m;
      buf[threadIdx.y - off][1] = s2v;
      buf[threadIdx.y - off][2] = c;
    }
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y < off) {
      welford_combine(m, s2v, c, buf[threadIdx.y][0], buf[threadIdx.y][1], buf[threadIdx.y][2]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    // compute_stats divides by N before returning; rstd comes from the divided value.
    buf[0][0] = m;
    buf[0][1] = __fdiv_rn(s2v, 4096.0f);
  }
  __syncthreads();
  const float mean = buf[0][0];
  const float rstd = rsqrtf(__fadd_rn(buf[0][1], eps));
#pragma unroll
  for (int kk = 0; kk < kLnVecs; kk++) {
    const int vec = thrx + 128 * kk;
    const Bf16x4 v4 = *reinterpret_cast<const Bf16x4 *>(xr + 4 * vec);
    Bf16x4 o4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float xf = __bfloat162float(v4.v[j]);
      const __nv_bfloat16 ln = __float2bfloat16(__fmul_rn(rstd, __fsub_rn(xf, mean)));
      const int64_t col = 4 * vec + j;
      const __nv_bfloat16 mu = __float2bfloat16(
          __fmul_rn(__bfloat162float(ln), __bfloat162float(s2[col])));
      o4.v[j] = __float2bfloat16(
          __fadd_rn(__bfloat162float(mu), __bfloat162float(sh[col])));
    }
    *reinterpret_cast<Bf16x4 *>(yr + 4 * vec) = o4;
  }
}

}  // namespace

extern "C" void draw_adaln_fused(const void *x_bf16, const void *s2_bf16, const void *shift_bf16,
                                 void *out_bf16, int64_t rows, float eps, cudaStream_t stream) {
  if (rows == 0) return;
  const dim3 threads(32, 4);
  adaln_fused_kernel<<<static_cast<unsigned int>(rows), threads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<const __nv_bfloat16 *>(s2_bf16),
      static_cast<const __nv_bfloat16 *>(shift_bf16), static_cast<__nv_bfloat16 *>(out_bf16),
      static_cast<int>(rows), eps);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

namespace {

// The convrot quantization chain fused to one memory pass: swiglu -> Hadamard rotate ->
// rowwise int8 quantize for x [rows, 24576] -> q [rows, 12288] + scale [rows].
//
// The rotate replicates the ATen bmm bitwise: at::matmul folds (rows*48, 256) @ (256,256)
// into one cuBLAS bf16 GEMM, and on sm_89 every cuBLAS bf16 kernel accumulates with
// mma.sync m16n8k16 in ascending k order - an mma-sequence kernel is bitwise identical,
// verified against the chain at both sampler row counts. Warp = one m16 tile of a row
// (16 of the 48 groups); its 32 n-tiles x 16 k-steps produce the tile's rotated values.
//
// The quant scale is row-wide, so the rotated values must all exist before any quantize:
// pass 1 keeps the swiglu'd A fragments in registers (each expf runs exactly once, each
// activation byte is read once), parks the bf16 rotated values in shared memory and
// reduces the row absmax (bf16 rounding is monotone, so max|acc| in fp32 rounds to the
// absmax the two-kernel chain reads off the rounded values); pass 2 quantizes straight
// out of shared into coalesced 8-byte q stores. ht is the Hadamard in [n][k] layout so
// each B-fragment load is one 4-byte pair of consecutive k values.
constexpr int kSwRows = 4;   // activation rows per block
constexpr int kSwTiles = 3;  // m16 tiles per row = 48 groups / 16
constexpr int kSwSlice = 16 * 256;                     // bf16: one warp's rotated tile
constexpr int kSwShared = kSwRows * kSwTiles * kSwSlice * 2;  // 96 KiB

__device__ __forceinline__ void mma_bf16(float *d, const unsigned *a, const unsigned *b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  // bf16 mma needs sm_80+; the host only launches this kernel on such devices.
  __trap();
#endif
}

__device__ __forceinline__ unsigned pack2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  const __nv_bfloat162 p = __halves2bfloat162(lo, hi);
  return *reinterpret_cast<const unsigned *>(&p);
}

// silu(gate)*up for two adjacent columns, as one packed bf16x2 - the exact two-rounding
// sequence of the proven swiglu_act kernel.
__device__ __forceinline__ unsigned swiglu_pair(const __nv_bfloat16 *xrow, int col) {
  const unsigned gu = *reinterpret_cast<const unsigned *>(xrow + col);
  const unsigned uu = *reinterpret_cast<const unsigned *>(xrow + 12288 + col);
  const __nv_bfloat16 *g2 = reinterpret_cast<const __nv_bfloat16 *>(&gu);
  const __nv_bfloat16 *u2 = reinterpret_cast<const __nv_bfloat16 *>(&uu);
  __nv_bfloat16 out[2];
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float gf = __bfloat162float(g2[j]);
    const __nv_bfloat16 sil = __float2bfloat16(gf / (1.0f + expf(-gf)));
    out[j] = __float2bfloat16(__bfloat162float(sil) * __bfloat162float(u2[j]));
  }
  return pack2(out[0], out[1]);
}

__global__ void swiglu_quant_fused_kernel(const __nv_bfloat16 *__restrict__ x,
                                          const __nv_bfloat16 *__restrict__ ht,
                                          int8_t *__restrict__ q, float *__restrict__ scale_out,
                                          int rows) {
  extern __shared__ __nv_bfloat16 rot[];  // [12 warps][16 groups][256 cols]
  __shared__ float warp_amax[kSwRows * kSwTiles];
  __shared__ float row_divisor[kSwRows];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int u = lane & 3, gid = lane >> 2;
  const int row = blockIdx.x * kSwRows + warp / kSwTiles;
  const int tile = warp % kSwTiles;
  const bool active = row < rows;
  const __nv_bfloat16 *xr = x + (active ? (int64_t)row * 24576 : 0);
  __nv_bfloat16 *slice = rot + warp * kSwSlice;

  float amax = 0.0f;
  unsigned a[64];
  const int g_lo = 16 * tile + gid, g_hi = g_lo + 8;
#pragma unroll
  for (int s = 0; s < 16; s++) {
    if (active) {
      const int c = 16 * s + 2 * u;
      a[2 * s] = swiglu_pair(xr + g_lo * 256, c);
      a[2 * s + 1] = swiglu_pair(xr + g_lo * 256, c + 8);
      a[32 + 2 * s] = swiglu_pair(xr + g_hi * 256, c);
      a[32 + 2 * s + 1] = swiglu_pair(xr + g_hi * 256, c + 8);
    }
  }
#pragma unroll
  for (int nt = 0; nt < 16; nt++) {
    // two independent accumulator chains interleave to hide the HMMA latency
    float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const int n0a = 16 * nt, n0b = n0a + 8;
    unsigned br[64];
    if (active) {
#pragma unroll
      for (int s = 0; s < 16; s++) {
        const __nv_bfloat16 *b0 = ht + (int64_t)(n0a + gid) * 256 + 16 * s + 2 * u;
        br[2 * s] = *reinterpret_cast<const unsigned *>(b0);
        br[2 * s + 1] = *reinterpret_cast<const unsigned *>(b0 + 8);
        const __nv_bfloat16 *b1 = ht + (int64_t)(n0b + gid) * 256 + 16 * s + 2 * u;
        br[32 + 2 * s] = *reinterpret_cast<const unsigned *>(b1);
        br[32 + 2 * s + 1] = *reinterpret_cast<const unsigned *>(b1 + 8);
      }
    }
#pragma unroll
    for (int s = 0; s < 16; s++) {
      const unsigned af[4] = {a[2 * s], a[32 + 2 * s], a[2 * s + 1], a[32 + 2 * s + 1]};
      mma_bf16(acc0, af, br + 2 * s);
      mma_bf16(acc1, af, br + 32 + 2 * s);
    }
    if (active) {
      const __nv_bfloat16 r0 = __float2bfloat16(acc0[0]), r1 = __float2bfloat16(acc0[1]);
      const __nv_bfloat16 r2 = __float2bfloat16(acc0[2]), r3 = __float2bfloat16(acc0[3]);
      slice[gid * 256 + n0a + 2 * u] = r0;
      slice[gid * 256 + n0a + 2 * u + 1] = r1;
      slice[(gid + 8) * 256 + n0a + 2 * u] = r2;
      slice[(gid + 8) * 256 + n0a + 2 * u + 1] = r3;
      const __nv_bfloat16 s0 = __float2bfloat16(acc1[0]), s1 = __float2bfloat16(acc1[1]);
      const __nv_bfloat16 s2 = __float2bfloat16(acc1[2]), s3 = __float2bfloat16(acc1[3]);
      slice[gid * 256 + n0b + 2 * u] = s0;
      slice[gid * 256 + n0b + 2 * u + 1] = s1;
      slice[(gid + 8) * 256 + n0b + 2 * u] = s2;
      slice[(gid + 8) * 256 + n0b + 2 * u + 1] = s3;
      amax = fmaxf(amax, fabsf(acc0[0]));
      amax = fmaxf(amax, fabsf(acc0[1]));
      amax = fmaxf(amax, fabsf(acc0[2]));
      amax = fmaxf(amax, fabsf(acc0[3]));
      amax = fmaxf(amax, fabsf(acc1[0]));
      amax = fmaxf(amax, fabsf(acc1[1]));
      amax = fmaxf(amax, fabsf(acc1[2]));
      amax = fmaxf(amax, fabsf(acc1[3]));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }
  if (lane == 0) warp_amax[warp] = amax;
  __syncthreads();
  if (active && tile == 0 && lane == 0) {
    // the proven quant kernel's scale sequence; the absmax comes from the bf16-rounded
    // rotated values in that chain, so the fp32 max rounds to bf16 first
    float rm = warp_amax[warp];
#pragma unroll
    for (int t = 1; t < kSwTiles; t++) rm = fmaxf(rm, warp_amax[warp + t]);
    const float absmax = __bfloat162float(__float2bfloat16(rm));
    const float scale = fmaxf(absmax * (1.0f / 127.0f), 1e-30f);
    scale_out[row] = scale;
    const __nv_bfloat16 s_math = __float2bfloat16(scale);
    row_divisor[warp / kSwTiles] =
        (s_math == __nv_bfloat16(0.0f)) ? FLT_MIN : __bfloat162float(s_math);
  }
  __syncthreads();
  if (!active) return;
  const float divisor = row_divisor[warp / kSwTiles];
  int8_t *qr = q + (int64_t)row * 12288 + 16 * tile * 256;
#pragma unroll
  for (int g = 0; g < 16; g++) {
    // 16B of shared per lane in, 8B of quantized values out, both coalesced
    __nv_bfloat16 rv[8];
    *reinterpret_cast<uint4 *>(rv) =
        *reinterpret_cast<const uint4 *>(slice + g * 256 + 8 * lane);
    uint2 outv;
    int8_t *o = reinterpret_cast<int8_t *>(&outv);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float tb = __bfloat162float(__float2bfloat16(__bfloat162float(rv[j]) / divisor));
      o[j] = static_cast<int8_t>(fminf(fmaxf(rintf(tb), -128.0f), 127.0f));
    }
    *reinterpret_cast<uint2 *>(qr + g * 256 + 8 * lane) = outv;
  }
}


}  // namespace

extern "C" void draw_swiglu_quant_fused(const void *x_bf16, const void *h_bf16, void *q_int8,
                                        void *scale_f32, int64_t rows, cudaStream_t stream) {
  static const bool attr_set = [] {
    // A failure cached by the static initializer would permanently skip the fix-up, so it
    // must surface here rather than as a later launch failure.
    const cudaError_t err = cudaFuncSetAttribute(
        swiglu_quant_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSwShared);
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
    return true;
  }();
  (void)attr_set;
  const int blocks = static_cast<int>((rows + kSwRows - 1) / kSwRows);
  swiglu_quant_fused_kernel<<<blocks, kSwRows * kSwTiles * 32, kSwShared, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<const __nv_bfloat16 *>(h_bf16),
      static_cast<int8_t *>(q_int8), static_cast<float *>(scale_f32), static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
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

extern "C" void draw_affine_add(const void *x_bf16, const void *s_bf16, const void *sh_bf16,
                                void *out_bf16, int64_t total, int64_t d, cudaStream_t stream) {
  const int64_t blocks = std::min<int64_t>((total + kThreads - 1) / kThreads, 32768);
  affine_add_kernel<<<static_cast<unsigned int>(blocks), kThreads, 0, stream>>>(
      static_cast<const __nv_bfloat16 *>(x_bf16), static_cast<const __nv_bfloat16 *>(s_bf16),
      static_cast<const __nv_bfloat16 *>(sh_bf16), static_cast<__nv_bfloat16 *>(out_bf16),
      total, d);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
