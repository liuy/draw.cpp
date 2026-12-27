// The comfy_kitchen SAGE INT8 attention (Comfy-Org/comfy-kitchen v0.2.45), called
// through the vendored kernels in third_party/comfy-kitchen. FLUX.3 Klein's checkpoint
// declares {"attention": "comfy_kitchen_int8"} per block, ComfyUI dispatches those blocks
// through comfy_kitchen.int8_attention (attention.py ComfyAttention._load_from_state_dict),
// and the kernel's int8 quantization makes it numerically unlike any fp32 SDPA - the
// bit-level gate therefore runs this exact kernel family. This file mirrors the reference
// call path: sage_attention.py's workspace layout + _select_cta_k, and
// dlpack_bindings.cpp's launch_sage_sdpa argument packing, down to allocation order.
#pragma once

#include <optional>

#include <torch/torch.h>

namespace draw {

/** True when the vendored SAGE kernels can run on the current device
 *  (comfy_kitchen.sage_attention.is_available: SM75+ on CUDA). */
bool kitchen_int8_attention_is_available();

/** comfy_kitchen.int8_attention for the unmasked path: q/k/v [B, heads, seq, head_dim]
 *  bf16 (last dim contiguous, other strides free), output [B, heads, seq, head_dim] bf16.
 *  scale mirrors the python default (head_dim**-0.5) when nullopt. */
at::Tensor kitchen_int8_attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                  std::optional<double> scale = std::nullopt);

}  // namespace draw
