// The copy/cast family kernel (closing round): the strided gather-copy with
// dtype conversion behind at::copy_'s CUDA walk (cuda/Copy.cu). Same-dtype
// moves reuse the creation family's copy_nd kernel and cudaMemcpy on the host
// side; this file owns only the cast arm. Conversions replicate c10::convert's
// per-pair semantics: float->bf16/fp16 round-to-nearest-even, widenings are
// exact, int->float rounds to nearest, float->int truncates toward zero.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "kernels.h"
#include "tensor.h"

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

// The row-decomposed cast: one warp per row over the dst's unit-stride run
// (the copy_nd perm arm's decomposition), so channels-last casts keep the
// stores coalesced instead of walking the linear C-order index. Long runs
// split into chunks (a rows==1 contiguous cast still fills the grid). Same
// per-element conversion, same bytes.
__global__ void copy_cast_rows_kernel(const uint8_t *src, uint8_t *dst, CreateArr8 s_strides,
                                      CreateArr8 d_strides, CreateArr8 row_sizes, int n_outer,
                                      int64_t s_run, int src_elem, int dst_elem,
                                      int64_t run_elems, int64_t chunks_per_row,
                                      int64_t chunk_elems, int64_t rows, int src_dtype,
                                      int dst_dtype) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int64_t warp =
      static_cast<int64_t>(blockIdx.x) * warps_per_block + (static_cast<int>(threadIdx.x) >> 5);
  const int64_t nwarps = static_cast<int64_t>(gridDim.x) * warps_per_block;
  const int64_t total_chunks = rows * chunks_per_row;
  // The fp16<->fp32 pairs the VAE's group-norm chain runs on every block:
  // straight-line forms (the generic two-switch convert_element is branch
  // soup next to 470 us casts).
  const bool h2f = src_dtype == 4 && dst_dtype == 5;
  const bool f2h = src_dtype == 5 && dst_dtype == 4;
  for (int64_t chunk = warp; chunk < total_chunks; chunk += nwarps) {
    int64_t rest, s_off = 0, d_off = 0, i0;
    if (chunks_per_row == 1) {
      rest = chunk;  // unchunked: no div/mod pair per row (see the perm kernel)
      i0 = 0;
    } else {
      rest = chunk / chunks_per_row;
      i0 = (chunk % chunks_per_row) * chunk_elems;
    }
    for (int d = n_outer - 1; d >= 0; d--) {
      const int64_t idx = rest % row_sizes.v[d];
      rest /= row_sizes.v[d];
      s_off += s_strides.v[d] * idx;
      d_off += d_strides.v[d] * idx;
    }
    const int64_t i1 = i0 + chunk_elems < run_elems ? i0 + chunk_elems : run_elems;
    const uint8_t *s = src + s_off;
    uint8_t *d = dst + d_off;
    if (h2f) {
      const int64_t sstep = s_run >> 1;
      if (s_run == src_elem) {
        // Contiguous source run: 8 halves per uint4 load, two float4 stores.
        // The chunk elems are 8-aligned (launcher), so the lane slots are too;
        // the tail after the vector sweep is sub-8 elements.
        const uint16_t *sp = reinterpret_cast<const uint16_t *>(s) + i0;
        float *dp = reinterpret_cast<float *>(d) + i0;
        const int64_t n = i1 - i0;
        const int64_t nvec = (n >> 3) << 3;
        if ((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15) {
          for (int64_t i = lane; i < n; i += 32) dp[i] = f16_bits_to_f32(sp[i]);
          continue;
        }
        for (int64_t i = lane * 8; i < nvec; i += 256) {
          const uint4 v = *reinterpret_cast<const uint4 *>(sp + i);
          float4 lo, hi;
          lo.x = f16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
          lo.y = f16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
          lo.z = f16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
          lo.w = f16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
          hi.x = f16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
          hi.y = f16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
          hi.z = f16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
          hi.w = f16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));
          *reinterpret_cast<float4 *>(dp + i) = lo;
          *reinterpret_cast<float4 *>(dp + i + 4) = hi;
        }
        for (int64_t i = nvec + lane; i < n; i += 32) dp[i] = f16_bits_to_f32(sp[i]);
        continue;
      }
      const uint16_t *sp = reinterpret_cast<const uint16_t *>(s);
      float *dp = reinterpret_cast<float *>(d);
      for (int64_t i = i0 + lane; i < i1; i += 32) dp[i] = f16_bits_to_f32(sp[i * sstep]);
      continue;
    }
    if (f2h) {
      const int64_t sstep = s_run >> 2;
      if (s_run == src_elem) {
        const float *sp = reinterpret_cast<const float *>(s) + i0;
        uint16_t *dp = reinterpret_cast<uint16_t *>(d) + i0;
        const int64_t n = i1 - i0;
        const int64_t nvec = (n >> 3) << 3;
        if ((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(dp)) & 15) {
          for (int64_t i = lane; i < n; i += 32) dp[i] = f32_to_f16_bits(sp[i]);
          continue;
        }
        for (int64_t i = lane * 8; i < nvec; i += 256) {
          const float4 a = *reinterpret_cast<const float4 *>(sp + i);
          const float4 b = *reinterpret_cast<const float4 *>(sp + i + 4);
          uint4 v;
          v.x = static_cast<uint32_t>(f32_to_f16_bits(a.x)) |
                (static_cast<uint32_t>(f32_to_f16_bits(a.y)) << 16);
          v.y = static_cast<uint32_t>(f32_to_f16_bits(a.z)) |
                (static_cast<uint32_t>(f32_to_f16_bits(a.w)) << 16);
          v.z = static_cast<uint32_t>(f32_to_f16_bits(b.x)) |
                (static_cast<uint32_t>(f32_to_f16_bits(b.y)) << 16);
          v.w = static_cast<uint32_t>(f32_to_f16_bits(b.z)) |
                (static_cast<uint32_t>(f32_to_f16_bits(b.w)) << 16);
          *reinterpret_cast<uint4 *>(dp + i) = v;
        }
        for (int64_t i = nvec + lane; i < n; i += 32) dp[i] = f32_to_f16_bits(sp[i]);
        continue;
      }
      const float *sp = reinterpret_cast<const float *>(s);
      uint16_t *dp = reinterpret_cast<uint16_t *>(d);
      for (int64_t i = i0 + lane; i < i1; i += 32) dp[i] = f32_to_f16_bits(sp[i * sstep]);
      continue;
    }
    for (int64_t i = i0 + lane; i < i1; i += 32) {
      convert_element(d + i * dst_elem, s + i * s_run, src_dtype, dst_dtype);
    }
  }
}

}  // namespace

extern "C" {

// dst[s] = cast(src[s]) over every logical position; strides in bytes (host
// arrays - the fall-through pack is uploaded here). The dst's unit-stride run
// gets the row-decomposed kernel when one exists, else the flat scalar gather.
void draw_copy_cast_nd(const void *src, const int64_t *src_strides_bytes, void *dst,
                       const int64_t *dst_strides_bytes, const int64_t *sizes, int ndim,
                       int src_elem, int dst_elem, int64_t total, int src_dtype, int dst_dtype,
                       int device, cudaStream_t stream) {
  int d_star = -1;
  for (int d = ndim - 1; d >= 0; d--) {
    if (sizes[d] > 1 && dst_strides_bytes[d] == dst_elem) {
      d_star = d;
      break;
    }
  }
  const int threads = 256;
  if (d_star >= 0) {
    int64_t run_elems = sizes[d_star];
    const int64_t s_run = src_strides_bytes[d_star];
    int dlo = d_star;
    while (dlo > 0) {
      const int dd = dlo - 1;
      if (sizes[dd] == 1) {
        dlo = dd;  // no positions, stride irrelevant
        continue;
      }
      // Chain both sides against the run's actual strides - see the copy_nd
      // perm arm (a size-1 dim's dead stride must not feed the next check).
      if (dst_strides_bytes[dd] != dst_elem * run_elems ||
          src_strides_bytes[dd] != s_run * run_elems) {
        break;
      }
      run_elems *= sizes[dd];
      dlo = dd;
    }
    const int64_t rows = total / run_elems;
    if (rows > 0) {
      CreateArr8 s_arr{}, d_arr{}, sz{};
      int n_outer = 0;
      for (int d = 0; d < ndim; d++) {
        if (d >= dlo && d <= d_star) continue;
        s_arr.v[n_outer] = src_strides_bytes[d];
        d_arr.v[n_outer] = dst_strides_bytes[d];
        sz.v[n_outer] = sizes[d];
        n_outer++;
      }
      // Chunk only when the rows can't fill the grid alone (see the copy_nd
      // perm arm's note); the capped count grows chunk_elems so the chunks
      // always cover the whole run.
      int64_t chunks_per_row = 1;
      if (rows < kCopyChunkMinWarps) {
        chunks_per_row = (run_elems + kCopyChunkElems - 1) / kCopyChunkElems;
        const int64_t want = (kCopyChunkMinWarps + rows - 1) / rows;
        if (chunks_per_row > want) chunks_per_row = want;
        if (chunks_per_row < 1) chunks_per_row = 1;
      }
      // ceil to the 8-lane vector slot: the fp16<->fp32 fast arm indexes
      // 8-element uint4 groups per lane from the chunk start.
      const int64_t chunk_elems =
          ((run_elems + chunks_per_row - 1) / chunks_per_row + 7) & ~7LL;
      const int64_t total_chunks = rows * chunks_per_row;
      const int64_t warps_per_block = threads / 32;
      const int64_t blocks = std::min<int64_t>(
          (total_chunks + warps_per_block - 1) / warps_per_block, 32768);
      copy_cast_rows_kernel<<<static_cast<unsigned>(blocks),
                              static_cast<unsigned>(threads), 0, stream>>>(
          static_cast<const uint8_t *>(src), static_cast<uint8_t *>(dst), s_arr, d_arr, sz,
          n_outer, s_run, src_elem, dst_elem, run_elems, chunks_per_row, chunk_elems, rows,
          src_dtype, dst_dtype);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
  }
  draw::Storage host_pack =
      draw::alloc_storage(static_cast<int64_t>(3 * static_cast<int64_t>(ndim) * sizeof(int64_t)),
                          -1);
  std::memcpy(host_pack->data, src_strides_bytes, static_cast<size_t>(ndim) * sizeof(int64_t));
  std::memcpy(static_cast<int64_t *>(host_pack->data) + ndim, dst_strides_bytes,
              static_cast<size_t>(ndim) * sizeof(int64_t));
  std::memcpy(static_cast<int64_t *>(host_pack->data) + 2 * ndim, sizes,
              static_cast<size_t>(ndim) * sizeof(int64_t));
  draw::Storage dev_pack =
      draw::alloc_storage(static_cast<int64_t>(3 * static_cast<int64_t>(ndim) * sizeof(int64_t)),
                          device);
  cudaMemcpyAsync(dev_pack->data, host_pack->data,
                  static_cast<size_t>(3 * ndim * sizeof(int64_t)), cudaMemcpyHostToDevice,
                  stream);
  const int64_t blocks = (total + threads - 1) / threads;
  copy_cast_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(
      static_cast<const uint8_t *>(src), static_cast<const int64_t *>(dev_pack->data),
      static_cast<uint8_t *>(dst),
      static_cast<const int64_t *>(dev_pack->data) + ndim,
      static_cast<const int64_t *>(dev_pack->data) + 2 * ndim, ndim, src_elem, dst_elem, total,
      src_dtype, dst_dtype);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // extern "C"
