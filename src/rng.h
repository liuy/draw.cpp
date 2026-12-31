// The RNG C family (de-libtorch round 9, closing-round face): the prepare_noise
// CPU normal_fill and the o1 per-step CUDA philox randn, with the generator
// state itself moved to draw-gen (third_party/draw-gen - the MT19937 CPU engine
// and the Philox CUDA state, replicating ATen's CPUGeneratorImpl/
// CUDAGeneratorImpl state semantics the bit-level receipts pin). The claims
// cover exactly the production forms; anything else throws.
//
// Bit-level receipts (ATen v2.14.0):
// - randn CUDA fp32: cuda/DistributionTemplates.h normal_kernel ->
//   normal_and_transform(float4) -> distribution_nullary_kernel, unroll=4;
//   calc_execution_policy: block=256, grid.x=min(SMs*(maxThreadsPerMultiProcessor/256),
//   ceil(numel/256)), counter_offset = ((numel-1)/(block*grid*4)+1)*4 (the
//   philox offset advances by exactly that before the next draw); kernel =
//   curand_init(seed, idx, offset) per thread + grid-stride block*grid*4, one
//   curand_normal4 per iteration, component ii writes linear_index +
//   block*grid*ii; transformation::normal at mean=0/std=1 is the identity.
// - randn CPU fp32: cpu/DistributionTemplates.h normal_kernel -> normal_fill<float>
//   (numel >= 16 contiguous): a uniform pass over the whole buffer
//   (uniform_real(random() & 0xFFFFFF) * 2^-24, MT19937), then in-place
//   Box-Muller per 16-block, with the size%16 tail REDRAWING the last 16
//   values from fresh uniforms (16 extra draws). The AVX2 build's
//   Box-Muller uses the vendored avx_mathfun log256_ps/sincos256_ps
//   polynomials, not libm.
#pragma once
#include "tensor.h"
namespace draw {
/** randn(shape, float) on the default CPU generator (the prepare_noise form;
 *  the caller seeds it with manual_seed). */
Tensor rng_randn_cpu(const IntArrayRef &shape);
/** randn(sizes, generator, float, device) - the o1 default_noise_sampler's
 *  per-step draw; `generator` is a draw-gen CUDAGenerator handle the backend
 *  created (its philox offset advances by the calc_execution_policy stride). */
Tensor rng_randn_cuda(const IntArrayRef &shape, void *generator, Device device);
/** Routing counters so tests can pin that the own kernels are actually taken. */
struct RngRouteStats {
  long cpu = 0;
  long cuda = 0;
};
const RngRouteStats &rng_route_stats();
}  // namespace draw
