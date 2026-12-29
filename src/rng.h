// The RNG C family (de-libtorch round 9): the two production random-normal
// draws - the per-step LCM noise on the CUDA Philox4_32_10 generator and the
// initial prepare_noise fill on the CPU MT19937 generator - executed by a
// self-hosted kernel (kernels.cu) and a self-hosted CPU fill instead of ATen's
// distribution kernels. The generators themselves (CUDAGeneratorImpl /
// CPUGeneratorImpl: seeding, philox offset bookkeeping, mutex) stay ATen - the
// migration replaces the number-producing kernels, whose bit-level contracts
// are receipts from ATen v2.14.0:
// - CUDA: templates::cuda::normal_kernel -> normal_and_transform(float4) ->
//   distribution_nullary_kernel: unroll 4, calc_execution_policy (block 256,
//   grid = min(SMs * maxThreadsPerMultiProcessor/256, ceil(numel/256)), counter
//   offset = ((numel-1)/(block*grid*4)+1)*4), then
//   distribution_elementwise_grid_stride_kernel: curand_init(seed, idx, offset),
//   grid-stride by block*grid*4, one curand_normal4 per iteration, component ii
//   written at linear_index + block*grid*ii. Same curand headers (12.6 toolkit
//   libtorch was built with) + same launch geometry + same offset consumption
//   => same bits.
// - CPU: templates::cpu::normal_kernel -> normal_fill<float> (size >= 16
//   contiguous): pass 1 fills uniform_real<float>(random() & 0xFFFFFF) * 2^-24
//   sequentially, pass 2 Box-Mullers each 16-block in place via the AVX2
//   NormalFill16 - radius = sqrt(-2*log256_ps(u1)), theta = 2pi*u2, outputs
//   fmadd(radius*sincos256_ps, std, mean) - and a size%16 tail recomputes the
//   LAST 16 values from 16 fresh uniforms. The AVX2 path uses the polynomial
//   approximations in avx_mathfun.h (zlib, vendored unmodified), NOT libm -
//   the libm-style generic path here covers the non-AVX2 dispatches.
// Outside the claimed regimes both entry points call the exact ATen op.
// DRAW_OPS_RNG=0 routes everything to ATen (production escape hatch, read per
// call like the other DRAW_* flags).
#pragma once
#include <torch/torch.h>
namespace draw {
/** at::randn(shape, at::TensorOptions().dtype(at::kFloat)) - the prepare_noise
 *  form on the default CPU generator (the caller seeds it with at::manual_seed,
 *  exactly like the ATen path). fp32 CPU contiguous numel >= 16 rides normal_fill;
 *  the generator's MT19937 state advances identically, so a subsequent at::randn
 *  on the same generator continues the sequence bit for bit. */
at::Tensor rng_randn_cpu(at::IntArrayRef shape);
/** at::randn(sizes, generator, kFloat, nullopt, device, nullopt) - the
 *  default_noise_sampler form: one CUDAGeneratorImpl seeded once, per-step draws
 *  whose philox offset advances by ATen's counter_offset formula. Capturing
 *  streams fall back to ATen (the graph-safe pointer form of the philox state is
 *  not claimed). */
at::Tensor rng_randn_cuda(at::IntArrayRef shape, const at::Generator &generator,
                          at::Device device);
/** Routing counters so tests can pin that the self-hosted paths are actually
 *  taken (a silent ATen fallback would pass every bitwise comparison). */
struct RngRouteStats {
  long cpu = 0;
  long cuda = 0;
  long fallback = 0;  // any ATen route, including DRAW_OPS_RNG=0
};
const RngRouteStats &rng_route_stats();
}  // namespace draw
