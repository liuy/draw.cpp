// The SDPA backend chooser transcription (select_sdp_backend, sdp_utils.cpp v2.14.0),
// shared by the three SDPA wrappers: each family file defines its own claim gate with
// the exact upstream gate list, and sdpa_memeff.cpp walks the priority order over
// them. The gates must never accept a shape the reference would reject, and never
// reject a shape the reference would accept - the chooser's verdict is what decides
// which kernel the reference ran, so the bit-level contract rides on these checks.
#pragma once

#include <optional>

#include "tensor.h"

namespace draw::sdpaclaims {

// sdp_params: the chooser's argument bundle (query/key/value + the optional
// mask). The mask rides by value - it is a handle (one refcount), and the
// chooser borrows tensors by reference.
struct SdpParams {
  const Tensor &query;
  const Tensor &key;
  const Tensor &value;
  std::optional<Tensor> attn_mask;
  double dropout;
  bool is_causal;
  bool enable_gqa;
};

/** can_use_flash_attention (sdp_utils.cpp): the FULL claim - fp16/bf16 dtypes,
 *  sm80..sm121 hardware, any head_dim <= 256, the dense batch/heads/stride gates.
 *  The vendored kernel scope narrows further at launch (bf16, sm8x, hdim 96/128,
 *  no splitkv, no seqlen_q==1). */
bool can_use_flash(const SdpParams &p);

/** can_use_cudnn_attention (sdp_utils.cpp:968), dense non-paged inference regime. */
bool can_use_cudnn(const SdpParams &p);

/** can_use_mem_efficient_attention (sdp_utils.cpp:1098), dense regime. */
bool can_use_mem_efficient(const SdpParams &p);

/** select_sdp_backend's walk over the priority order. `comfy_order` mirrors the
 *  SdpPriority wrapper state: >= 128K query elements run the comfy priority
 *  {flash, cudnn, efficient, math} (ops.py:74-118), below it the process default
 *  {flash, efficient, math, cudnn}. Returns -1 (error), or the SDPBackend enum
 *  value: 0 math, 1 flash, 2 efficient, 3 cudnn (ATen/SDPBackend.h). */
int choose_sdp_backend(const SdpParams &p, bool comfy_order);

}  // namespace draw::sdpaclaims
