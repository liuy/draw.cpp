// The de-libtorch vertical slice: linear's and matmul's CUDA fp32/bf16 paths as
// one direct connection (round 2). The closing round moved the face to the fat
// Tensor: the claim gates keep the ATen-dispatch replication and every
// unclaimed form throws (production shapes are pinned by the route counters).
#pragma once

#include "tensor.h"

namespace draw {

/** linear for CUDA contiguous fp32/bf16 inputs, 2D contiguous [N, K] weight and
 *  (when present) a 1D contiguous bias of [N]: the addmm fold with cuBLASLt's
 *  gemm_and_bias epilogue. Bitwise equal to the ATen linear in the claimed
 *  regime; anything else throws. */
Tensor lt_linear(const Tensor &x, const Tensor &w, const Tensor &bias = Tensor());

/** matmul for CUDA fp32/bf16: a contiguous 2D/3D folded over mm (b row-major or
 *  its transpose view) and the matching-batch 3D@3D over bmm. Everything else
 *  throws. */
Tensor lt_matmul(const Tensor &a, const Tensor &b);

struct LtRouteStats {
  long lt = 0;  // gemm_and_bias epilogue
  long classic = 0;
  long mm = 0;
  long bmm = 0;
};
const LtRouteStats &lt_route_stats();

}  // namespace draw
