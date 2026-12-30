// The copy/cast family kernel (closing round): the strided gather-copy with
// dtype conversion behind at::copy_'s CUDA walk (cuda/Copy.cu). Same-dtype
// moves reuse the creation family's copy_nd kernel and cudaMemcpy on the host
// side; this file owns only the cast arm. Conversions replicate c10::convert's
// per-pair semantics: float->bf16/fp16 round-to-nearest-even, widenings are
// exact, int->float rounds to nearest, float->int truncates toward zero.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "kernels.h"

namespace {

// c10::BFloat16(float): round-to-nearest-even on the upper half word, NaN
// passed through with the quiet bit set (util/BFloat16.h round_to_nearest_even).
__device__ uint16_t f32_to_bf16_bits(float v) {
  const uint32_t bits = *reinterpret_cast<const uint32_t *>(&v);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    uint16_t out = static_cast<uint16_t>(bits >> 16);
    out |= 0x0040;
    return out;
  }
  const uint32_t rounding_bias = ((bits >> 16) & 1) + 0x7FFF;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// c10::Half(float): IEEE round-to-nearest-even (overflow to inf, NaN quiet).
__device__ uint16_t f32_to_f16_bits(float v) {
  const __half h = __float2half(v);
  return *reinterpret_cast<const uint16_t *>(&h);
}

__device__ float bf16_bits_to_f32(uint16_t bits) {
  const __nv_bfloat16 h = *reinterpret_cast<const __nv_bfloat16 *>(&bits);
  return __bfloat162float(h);
}

__device__ float f16_bits_to_f32(uint16_t bits) {
  const __half h = *reinterpret_cast<const __half *>(&bits);
  return __half2float(h);
}

// The per-element conversion switch (c10::convert semantics per pair). Loads
// widen into an integer lane or a double lane, then each store re-rounds the
// way ATen's static_cast does for that target.
__device__ void convert_element(void *dst, const void *src, int sd, int dd) {
  double dv = 0;
  int64_t iv = 0;
  bool is_int_lane = false;
  switch (sd) {
    case 0: iv = *static_cast<const uint8_t *>(src); is_int_lane = true; break;    // byte
    case 1: iv = *static_cast<const int8_t *>(src); is_int_lane = true; break;     // char
    case 2: iv = *static_cast<const int32_t *>(src); is_int_lane = true; break;    // int
    case 3: iv = *static_cast<const int64_t *>(src); is_int_lane = true; break;    // long
    case 4: dv = f16_bits_to_f32(*static_cast<const uint16_t *>(src)); break;      // half
    case 5: dv = *static_cast<const float *>(src); break;                          // float
    case 6: dv = *static_cast<const double *>(src); break;                         // double
    case 7: iv = *static_cast<const bool *>(src) ? 1 : 0; is_int_lane = true; break;
    case 8: dv = bf16_bits_to_f32(*static_cast<const uint16_t *>(src)); break;     // bf16
    default: return;
  }
  switch (dd) {
    case 0:
      *static_cast<uint8_t *>(dst) =
          static_cast<uint8_t>(is_int_lane ? iv : static_cast<int64_t>(dv));
      break;
    case 1:
      *static_cast<int8_t *>(dst) =
          static_cast<int8_t>(is_int_lane ? iv : static_cast<int64_t>(dv));
      break;
    case 2:
      *static_cast<int32_t *>(dst) =
          static_cast<int32_t>(is_int_lane ? iv : static_cast<int64_t>(dv));
      break;
    case 3: *static_cast<int64_t *>(dst) = is_int_lane ? iv : static_cast<int64_t>(dv); break;
    case 4: {
      const float f = is_int_lane ? static_cast<float>(iv) : static_cast<float>(dv);
      *static_cast<uint16_t *>(dst) = f32_to_f16_bits(f);
      break;
    }
    case 5:
      *static_cast<float *>(dst) = is_int_lane ? static_cast<float>(iv) : static_cast<float>(dv);
      break;
    case 6: *static_cast<double *>(dst) = is_int_lane ? static_cast<double>(iv) : dv; break;
    case 7:
      *static_cast<bool *>(dst) = (is_int_lane ? iv != 0 : dv != 0) ? static_cast<uint8_t>(1)
                                                                    : static_cast<uint8_t>(0);
      break;
    case 8: {
      const float f = is_int_lane ? static_cast<float>(iv) : static_cast<float>(dv);
      *static_cast<uint16_t *>(dst) = f32_to_bf16_bits(f);
      break;
    }
    default: break;
  }
}

// dst[i] = convert(src[i]) over the logical positions; strides in bytes.
__global__ void copy_cast_kernel(const uint8_t *src, const int64_t *src_strides, uint8_t *dst,
                                 const int64_t *dst_strides, const int64_t *sizes, int ndim,
                                 int src_elem, int dst_elem, int64_t total, int src_dtype,
                                 int dst_dtype) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  int64_t so = 0, dof = 0;
  int64_t rest = i;
  for (int d = ndim - 1; d >= 0; d--) {
    const int64_t idx = rest % sizes[d];
    rest /= sizes[d];
    so += idx * src_strides[d];
    dof += idx * dst_strides[d];
  }
  convert_element(dst + dof, src + so, src_dtype, dst_dtype);
}

}  // namespace

extern "C" {

// dst[s] = cast(src[s]) over every logical position; strides in bytes. The
// stride arrays are device-resident (the host wrapper uploads them).
void draw_copy_cast_nd(const void *src, const int64_t *src_strides_bytes, void *dst,
                       const int64_t *dst_strides_bytes, const int64_t *sizes, int ndim,
                       int src_elem, int dst_elem, int64_t total, int src_dtype, int dst_dtype,
                       cudaStream_t stream) {
  const int threads = 256;
  const int64_t blocks = (total + threads - 1) / threads;
  copy_cast_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
      static_cast<const uint8_t *>(src), src_strides_bytes, static_cast<uint8_t *>(dst),
      dst_strides_bytes, sizes, ndim, src_elem, dst_elem, total, src_dtype, dst_dtype);
}

}  // extern "C"
