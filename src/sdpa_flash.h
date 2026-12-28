// The de-libtorch flash SDPA round: the ATen flash-attention dense forward,
// vendored kernels + transcribed host dispatch (see docs/de-libtorch.md
// sections 5/9/11). The kernels are third_party/flash-attn (Dao-AILab @
// pytorch v2.14.0's pin, BSD-3, unmodified, compiled with the wheel's exact
// nvcc flags - SASS-identical to libtorch_cuda.so's sm_86 cubins); the host
// side transcribes aten flash_api.cpp's mha_fwd with the variant dispatch
// narrowed to the vendored instantiations.

#pragma once

#include <optional>

#include <torch/torch.h>

namespace draw {

/** comfy.ops.scaled_dot_product_attention (ops.py:66-118) with the flash
 *  branch replaced by the vendored kernel launch: below 128K query elements
 *  the plain global backend order runs; at or above it the comfy priority
 *  {flash, cudnn, efficient, math} decides. In the claimed regime - no mask,
 *  bf16 CUDA, dropout 0, head_dim in (64, 128], the GQA/head gates of
 *  can_use_flash_attention, no splitkv, and one of the three vendored
 *  instantiations matching the shape - the walk lands on flash and this call
 *  runs pytorch_flash::mha_fwd's dense path itself (bitwise: same kernels,
 *  same Flash_fwd_params packing, same launch). Everything else routes to
 *  at::scaled_dot_product_attention unchanged. DRAW_SDPA_FLASH=0 forces the
 *  ATen path (read per call). */
at::Tensor sdpa_flash(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                      double dropout_p, bool is_causal, std::optional<double> scale,
                      bool enable_gqa);

/** Routing counters (the lt_route_stats pattern): a silent ATen fallback would
 *  pass every bitwise gate while exercising none of the vendored path. */
struct SdpaFlashRouteStats {
  long direct = 0;    // the vendored flash kernel launched
  long fallback = 0;  // at::scaled_dot_product_attention (any reason, incl. env off)
};
const SdpaFlashRouteStats &sdpa_flash_route_stats();

}  // namespace draw
