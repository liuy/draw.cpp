// The flash-attention vendor face (de-libtorch round 4): the flash segments'
// SDPA executed by the vendored pytorch_flash kernels (third_party/flash-attn
// at pytorch's own pin, SASS-identical compile) - see docs/de-libtorch.md
// section 11. The closing round moved the face to the fat Tensor; the claim
// gate mirrors can_use_flash_attention and everything else throws.
#pragma once

#include <optional>

#include "tensor.h"

namespace draw {

/** scaled_dot_product_attention(q, k, v, nullopt, dropout_p=0, is_causal,
 *  scale, enable_gqa) restricted to the flash claim: bf16 CUDA, no mask,
 *  dropout 0, head_dim in (64, 128], the GQA/head gates, no splitkv, and one
 *  of the three vendored instantiations matching the shape. The walk runs
 *  pytorch_flash::mha_fwd's dense path itself (bitwise: same kernels, same
 *  Flash_fwd_params packing, same launch). */
Tensor sdpa_flash(const Tensor &query, const Tensor &key, const Tensor &value,
                  double dropout_p, bool is_causal, std::optional<double> scale,
                  bool enable_gqa);

/** Routing counters (the lt_route_stats pattern). */
struct SdpaFlashRouteStats {
  long direct = 0;  // the vendored flash kernel launched
};
const SdpaFlashRouteStats &sdpa_flash_route_stats();
}  // namespace draw
