// Host side of the RNG C family: routing counters, the CPU normal_fill
// replication, and the CUDA launch geometry (calc_execution_policy + the
// philox counter_offset advance). The generator states live in draw-gen.
#include "rng.h"
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define DRAW_RNG_X86 1
#include <avx_mathfun.h>
#endif
#include <cmath>
#include <cstdlib>
#include <numbers>
#include "generator.h"
#include "kernels.h"
#include "create.h"
namespace draw {
namespace {
RngRouteStats &stats() {
  static RngRouteStats s;
  return s;
}
// transformation::uniform_real<float>(random(), 0, 1) (TransformationHelper.h):
// 24 mantissa bits, the divisor 1/2^24 exact, the to-from affine a no-op.
inline float uniform_real_f32(uint32_t val) {
  constexpr uint32_t kMask = (uint32_t{1} << 24) - 1;
  constexpr float kDivisor = 1.0f / static_cast<float>(uint64_t{1} << 24);
  const float x = static_cast<float>(val & kMask) * kDivisor;
  return x * 1.0f + 0.0f;
}
/** NormalFill16<float> scalar form (the primary template): the generic-ISA ATen
 *  builds take this path; radius/theta per pair, fma(radius*sincos, std, mean). */
void normal_fill16_generic(float *data) {
  for (int j = 0; j < 8; j++) {
    const float u1 = 1.0f - data[j];
    const float u2 = data[j + 8];
    const float radius = std::sqrt(-2.0f * std::log(u1));
    const float theta = static_cast<float>(2.0f * std::numbers::pi * u2);
    data[j] = std::fma(radius * std::cos(theta), 1.0f, 0.0f);
    data[j + 8] = std::fma(radius * std::sin(theta), 1.0f, 0.0f);
  }
}
#if defined(DRAW_RNG_X86)
/** NormalFill16<float, true> under CPU_CAPABILITY_AVX2 (the path this machine's
 *  ATen dispatches to): log256_ps/sincos256_ps polynomial approximations,
 *  fmadd epilogue. Identical intrinsics sequence to DistributionTemplates.h. */
void normal_fill16_avx2(float *data) {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 minus_two = _mm256_set1_ps(-2.0f);
  const __m256 two_pi = _mm256_set1_ps(static_cast<float>(2.0f * std::numbers::pi));
  const __m256 u1 = _mm256_sub_ps(one, _mm256_loadu_ps(data));
  const __m256 u2 = _mm256_loadu_ps(data + 8);
  const __m256 radius = _mm256_sqrt_ps(_mm256_mul_ps(minus_two, log256_ps(u1)));
  const __m256 theta = _mm256_mul_ps(two_pi, u2);
  __m256 sintheta, costheta;
  sincos256_ps(theta, &sintheta, &costheta);
  const __m256 n1 = _mm256_mul_ps(radius, costheta);
  const __m256 n2 = _mm256_mul_ps(radius, sintheta);
  _mm256_storeu_ps(data, _mm256_fmadd_ps(n1, one, _mm256_setzero_ps()));
  _mm256_storeu_ps(data + 8, _mm256_fmadd_ps(n2, one, _mm256_setzero_ps()));
}
bool avx2_fma() {
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#endif
/** normal_fill<float> (cpu/DistributionTemplates.h v2.14.0): uniform pass over
 *  the whole buffer, Box-Muller over every 16-block, then a size%16 tail that
 *  redraws the LAST 16 values from fresh uniforms. Caller holds the generator
 *  mutex, like ATen. */
void normal_fill16(float *data_block) {
#if defined(DRAW_RNG_X86)
  if (avx2_fma()) {
    normal_fill16_avx2(data_block);
    return;
  }
#endif
  normal_fill16_generic(data_block);
}
void normal_fill_f32(float *data, int64_t size, CPUGenerator *gen) {
  for (int64_t i = 0; i < size; i++) {
    data[i] = uniform_real_f32(gen->random());
  }
  for (int64_t i = 0; i < size - 15; i += 16) {
    normal_fill16(data + i);
  }
  if (size % 16 != 0) {
    float *tail = data + size - 16;
    for (int j = 0; j < 16; j++) {
      tail[j] = uniform_real_f32(gen->random());
    }
    normal_fill16(tail);
  }
}
}  // namespace
Tensor rng_randn_cpu(const IntArrayRef &shape) {
  Tensor out = create_empty(shape, DType::Float, kCPU);
  const int64_t numel = out.numel();
  // normal_kernel CPU's dispatch: size >= 16 and contiguous take normal_fill;
  // the small/non-contiguous rest would take ATen's serial Box-Muller-with-cache
  // path - outside the claim (production noise is >= 16 elements, contiguous).
  if (numel < 16 || !out.is_contiguous()) {
    throw std::runtime_error("rng_randn_cpu: unsupported form (<16 elements or strided)");
  }
  const std::shared_ptr<CPUGenerator> &gen = default_cpu_generator();
  float *data = out.data_ptr<float>();
  const std::scoped_lock lock(gen->mutex_);
  normal_fill_f32(data, numel, gen.get());
  stats().cpu++;
  return out;
}
Tensor rng_randn_cuda(const IntArrayRef &shape, void *generator, Device device) {
  Tensor out = create_empty(shape, DType::Float, device);
  const int64_t numel = out.numel();
  // numel == 0 rides through like ATen (an empty tensor, no kernel, no state).
  if (!out.is_cuda() || numel < 0 || numel >= int64_t{1} << 31 || !out.is_contiguous()) {
    throw std::runtime_error("rng_randn_cuda: unsupported form (claimed CUDA fp32 < 2^31)");
  }
  if (numel == 0) return out;
  // The capture branch is claimed out entirely: the census's only CUDA draw (the
  // o1 per-step noise) never runs inside a capture, and draw-gen carries no
  // graph-capture philox state.
  auto *gen = static_cast<CUDAGenerator *>(generator);
  // calc_execution_policy (DistributionTemplates.h v2.14.0), unroll 4 for the
  // float4 curand_normal4 batch.
  const uint32_t block_size = 256;
  cudaDeviceProp props{};
  int cur_dev = 0;
  cudaGetDevice(&cur_dev);
  cudaGetDeviceProperties(&props, device.index >= 0 ? device.index : cur_dev);
  const uint32_t blocks_per_sm = props.maxThreadsPerMultiProcessor / block_size;
  dim3 grid(static_cast<uint32_t>((numel + block_size - 1) / block_size));
  grid.x = std::min(static_cast<uint32_t>(props.multiProcessorCount) * blocks_per_sm, grid.x);
  // uint32 product exactly like ATen's calc_execution_policy (no overflow: the
  // claimed grid is SM-bound), the widening to uint64 explicit for the division.
  const uint64_t counter_offset =
      ((static_cast<uint64_t>(numel) - 1) /
           static_cast<uint64_t>(block_size * grid.x * 4u) +
       1) *
      4;
  uint64_t seed = 0, offset = 0;
  {
    // See Note [Acquire lock when using random generators] (ATen's own comment).
    const std::scoped_lock lock(gen->mutex_);
    auto [s, o] = gen->philox_cuda_state(counter_offset);
    seed = s;
    offset = o;
  }
  draw_rng_normal_f32(out.data_ptr<float>(), numel, seed, offset, grid.x, block_size,
                      c10::cuda::getCurrentCUDAStream().stream());
  stats().cuda++;
  return out;
}
const RngRouteStats &rng_route_stats() { return stats(); }
}  // namespace draw
