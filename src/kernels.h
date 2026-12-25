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

/** rms_rope's rotation half for q and k in one launch: qn/kn are the ATen rms_norm
 *  outputs (bf16 [1, S, heads, 128] contiguous), pe the fp32 [1, S, 1, 64, 2, 2] table.
 *  Bitwise apply_rope1. */
void draw_rope_pairs(const void *q_norm, const void *k_norm, const void *pe_f32, void *q_out,
                     void *k_out, int64_t total_pairs, int64_t pairs_per_head, int64_t row_stride,
                     int64_t head_stride, cudaStream_t stream);

/** adaln's mul + add (bf16 x * bf16 s + bf16 shift) in one pass, bitwise ATen. */
void draw_affine_add(const void *x_bf16, const void *s_bf16, const void *sh_bf16, void *out_bf16,
                     int64_t total, int64_t d, cudaStream_t stream);
}
