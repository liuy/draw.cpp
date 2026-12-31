// The pooling C family (de-libtorch round 9, closing-round face): the CPU
// average-pooling ops the flux3/o1 ref chains run, executed by host kernels
// that replicate ATen's arithmetic element for element. The claim covers
// exactly the production forms; anything else throws - the closing round has
// no ATen fallback to hand unverifiable shapes to.
//
// Bit-level receipts (ATen v2.14.0):
// - _adaptive_avg_pool2d (AdaptiveAveragePooling.cpp + cpu/AdaptiveAvgPoolKernel.cpp):
//   output = resize_({n, c, oh, ow}, input.suggest_memory_format()); the window
//   bounds are pure integer math (AdaptivePooling.h: start = (a/b)*c + ((a%b)*c)/b,
//   end = 1 + ((a+1)*c - 1)/b); per output cell the fp32 sum accumulates in window
//   row-major order, then the channels-last kernel divides the vectorized lanes
//   (channels % 8) ONCE by kh*kw and the scalar tail channels /kh/kw TWICE - two
//   different roundings inside one kernel, both replicated verbatim here.
// - avg_pool2d (AveragePool2d.cpp + cpu/AvgPoolKernel.cpp, contiguous path): the
//   divisor is pool_size (count_include_pad) computed from the unclamped window
//   bounds, the sum is sequential fp32, and the store is the literal
//   `0 + scalar_t(sum / divide_factor)` (the zero-add turns a -0 average into +0,
//   exactly like ATen's zero-init plus `+=`).
#pragma once
#include "tensor.h"
namespace draw::fampool {
/** _adaptive_avg_pool2d(input, {oh, ow}) - CPU fp32 4D, either memory
 *  format (the flux3 ISTTP "area" call rides channels-last). */
Tensor pool_adaptive_avg2d(const Tensor &input, const IntArrayRef &out_size);
/** avg_pool2d(input, {kH, kW}, {dH, dW}) with the o1 resize_tensor defaults:
 *  CPU fp32 4D contiguous, no padding, ceil_mode false, count_include_pad true,
 *  no divisor override. Any other form throws. */
Tensor pool_avg2d(const Tensor &input, const IntArrayRef &kernel_size,
                  const IntArrayRef &stride);
/** Routing counters so tests can pin that the host kernels are actually taken. */
struct PoolRouteStats {
  long adaptive = 0;
  long avg = 0;
};
const PoolRouteStats &pool_route_stats();
}  // namespace draw::fampool
