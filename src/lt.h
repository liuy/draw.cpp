// The de-libtorch vertical slice: at::linear's CUDA fp32/bf16 path as direct
// cuBLAS/cuBLASLt calls (see docs/de-libtorch.md section 3 for the full bit-fidelity
// spec). Everything outside the claimed regime falls back to at::linear verbatim.
#pragma once

#include <torch/torch.h>

namespace draw {

/** at::linear for CUDA contiguous fp32/bf16 inputs, 2D contiguous [N, K] weight and
 *  optional 1D contiguous bias. Bias cases ride cuBLASLt's EPILOGUE_BIAS (ATen's
 *  addmm path); bias-less cases ride the classic cublas GEMM (ATen's mm path).
 *  Bitwise equal to at::linear in the claimed regime; anything else routes to
 *  at::linear itself. */
at::Tensor lt_linear(const at::Tensor &x, const at::Tensor &w,
                     const at::Tensor &bias = at::Tensor());

/** Routing counters so tests can pin that the direct paths are actually taken
 *  (a silent at::linear fallback would pass every bitwise comparison). */
struct LtRouteStats {
  long classic = 0;  // bias-less cublas Sgemm/GemmEx
  long lt = 0;       // cuBLASLt gemm_and_bias epilogue
  long fallback = 0;  // at::linear verbatim (incl. DRAW_LT_LINEAR=0)
};
const LtRouteStats &lt_route_stats();

}  // namespace draw
