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
}
