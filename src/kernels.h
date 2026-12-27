// Raw CUDA entry points for the fused sampler kernels (see kernels.cu for the exactness
// contract). Plain C ABI so quant.cpp can call them without dragging nvcc into its TU;
// tensor payloads are untyped and the kernel casts to the dtype it documents.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

extern "C" {

/** Per-row int8 quantization of a bf16 [rows, k] matrix, exactly replicating ATen's
 *  quant_rowwise chain. Payloads: x_bf16 bf16, q_int8 int8, scale_f32 fp32. */
void draw_quant_rowwise(const void *x_bf16, void *q_int8, void *scale_f32, int64_t rows,
                        int64_t k, cudaStream_t stream);

/** acc [rows, n] int32 * (sx[rows] * ws[n]) -> bf16, exactly replicating ATen's fp32
 *  rescale + bf16 store. Payloads: acc_i32 int32, sx/ws fp32, out_bf16 bf16. */
void draw_rescale_int32(const void *acc_i32, const void *sx, const void *ws, void *out_bf16,
                        int64_t total, int64_t n, cudaStream_t stream);

/** silu(gate)*up for rows of a bf16 [rows, 2k] [gate | up] matrix into [rows, k]; exactly
 *  the ATen silu kernel followed by its in-place mul, one pass. */
void draw_swiglu_act(const void *x_bf16, void *out_bf16, int64_t total, int64_t k,
                     cudaStream_t stream);

/** Full rms_rope in one launch: q/k bf16 [1, S, heads, 128] whose rows may be strided
 *  views of the packed qkv GEMM output (row_stride = q.stride(1) elements, dense when
 *  contiguous), per-head bf16 gamma vectors, pe fp32 [1, S, 1, 64, 2, 2] contiguous;
 *  q_out/k_out are written dense. Replicates the ATen v2.14.0 vectorized rms_norm
 *  reduction (warp shuffle-down sum of squares over vec4 lanes) in-register, then ropes
 *  the normalized values - one memory pass, bitwise the ATen chain. */
void draw_rms_rope_fused(const void *q_bf16, const void *k_bf16, const void *pe_f32,
                         const void *q_gamma, const void *k_gamma, void *q_out, void *k_out,
                         int64_t rows, int64_t heads, int64_t row_stride, float eps,
                         cudaStream_t stream);

/** adaln's mul + add (bf16 x * bf16 s + bf16 shift) in one pass, bitwise ATen. */
void draw_affine_add(const void *x_bf16, const void *s_bf16, const void *sh_bf16, void *out_bf16,
                     int64_t total, int64_t d, cudaStream_t stream);
/** Full adaln in one launch: x bf16 [rows, 4096] contiguous, s2/shift bf16 [4096].
 *  Replicates the ATen v2.14.0 vectorized layer_norm (Welford with -fmad single-rounding
 *  FMAs, warp shuffle-down tree, 4-warp shared combine) and the affine mul+add in the
 *  same pass - bitwise the ATen chain with one memory pass. */
void draw_adaln_fused(const void *x_bf16, const void *s2_bf16, const void *shift_bf16,
                      void *out_bf16, int64_t rows, float eps, cudaStream_t stream);

/** SwiGLU + Hadamard rotate + rowwise int8 quantize in one pass: x bf16 [rows, 24576]
 *  ([gate | up] of width 12288), h bf16 [256, 256], out q int8 [rows, 12288] and scale
 *  fp32 [rows]. The rotate is a bitwise copy of the ATen bmm's cuBLAS accumulation
 *  (mma.sync m16n8k16, k ascending); swiglu and quantize replicate the proven kernels'
 *  rounding sequences. 96 KiB shared per block. */
void draw_swiglu_quant_fused(const void *x_bf16, const void *h_bf16, void *q_int8,
                             void *scale_f32, int64_t rows, cudaStream_t stream);

/** Hadamard rotate + rowwise int8 quantize in one pass for the K=4096 projections
 *  (no activation): x bf16 [rows, 4096] contiguous, h bf16 [256, 256], out q int8
 *  [rows, 4096] and scale fp32 [rows]. Same mma.sync rotate (bitwise the ATen bmm's
 *  cuBLAS accumulation, k ascending) and quantize rounding sequence as the swiglu
 *  kernel's; the pure-copy A stage rides cp.async. 32 KiB shared per block. */
void draw_rotate_quant_fused(const void *x_bf16, const void *h_bf16, void *q_int8,
                             void *scale_f32, int64_t rows, cudaStream_t stream);


/** Number of compiled CUTLASS tile configs for the fused-scale int8 GEMM. */
int draw_scaled_mm_num_configs(void);
/** Configs the first-call autotune race may choose from (the vLLM-table fleet). Wider
 *  tiles beyond this bound exist for the per-shape pins only, so unmeasured shapes
 *  never get steered onto them by a noisy race. */
int draw_scaled_mm_num_base_configs(void);
/** bf16 out [M,N] = (int8 a [M,K] @ int8 w [N,K]^T) * xs[m] * ws[n], the scales fp32
 *  [M] and [N] applied inside the epilogue in the ATen order acc * (xs * ws). config
 *  indexes the compiled tile set. Returns a nonzero CUTLASS status on failure. */
int draw_scaled_mm(void *out, const void *a, const void *w, const void *xs, const void *ws,
                   int64_t m, int64_t k, int64_t n, int config, cudaStream_t stream);
/** Pinned tile config for a production shape, or -2 to let the one-shot autotune race.
 *  Pins come from probe measurements (docs/bench.md per-shape table), not from the
 *  first-call race: benchmark shapes and production shapes favor different tiles. */
int draw_scaled_mm_shape_override(int64_t m, int64_t k, int64_t n);
}
