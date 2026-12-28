// The de-libtorch vertical slice: at::linear's and at::matmul's CUDA fp32/bf16 paths as
// direct cuBLAS/cuBLASLt calls (see docs/de-libtorch.md section 3 for the full
// bit-fidelity spec). Everything outside the claimed regime falls back to the ATen op
// verbatim.

#pragma once

#include <torch/torch.h>

namespace draw {

/** at::linear for CUDA contiguous fp32/bf16 inputs, 2D contiguous [N, K] weight and
 *  optional 1D contiguous bias, plus the (B, rows, C) transpose view of a contiguous
 *  (B, C, rows) input (the flatten(2).transpose(1, 2) form). Bias cases ride cuBLASLt's
 *  EPILOGUE_BIAS (ATen's addmm path); bias-less cases ride the classic cublas GEMM
 *  (ATen's mm path); the transpose view rides ATen's fold (B == 1) or bmm (B >= 2)
 *  branch. Bitwise equal to at::linear in the claimed regime; anything else routes to
 *  at::linear itself. */
at::Tensor lt_linear(const at::Tensor &x, const at::Tensor &w,
                     const at::Tensor &bias = at::Tensor());

/** at::matmul for CUDA fp32/bf16: a contiguous 2D/3D folded over mm (b row-major or
 *  the transpose view of a row-major tensor), and 3D@3D with matching batch dims
 *  (ATen's bmm branch, collapsing to one gemm at a single batch). */
at::Tensor lt_matmul(const at::Tensor &a, const at::Tensor &b);

/** Routing counters so tests can pin that the direct paths are actually taken
 *  (a silent ATen fallback would pass every bitwise comparison). */
struct LtRouteStats {
  long classic = 0;  // bias-less cublas Sgemm/GemmEx
  long lt = 0;       // cuBLASLt gemm_and_bias epilogue
  long mm = 0;       // lt_matmul's folded mm (ATen should_fold)
  long bmm = 0;      // transpose-view linear and 3D@3D (ATen bmm branch)
  long fallback = 0;  // the ATen op verbatim (incl. DRAW_LT_LINEAR/DRAW_LT_GEMM=0)
};
const LtRouteStats &lt_route_stats();
}  // namespace draw
