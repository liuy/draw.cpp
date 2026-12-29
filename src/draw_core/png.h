// The draw_core PNG encoder: SaveImage's bytes (nodes.py rounding + PIL
// PngImagePlugin/ZipEncode.c compression) over the platform-agnostic Tensor.
// The pixel read is a host memcpy - the image must already sit on the CPU.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tensor.h"

namespace draw::core {

/** SaveImage's PNG bytes: (1, C in {3, 4}, H, W) fp32 in [0, 1] -> an RGB(A) 8-bit PNG
 *  identical to PIL's. The 3-arg call is the flux3 family form (compress_level 4,
 *  truncate, tEXt prompt); the qwen21 fixture form is level 6, round, no text. */
std::vector<uint8_t> encode_png(const Tensor &img01, int compress_level, bool truncate,
                                const std::vector<std::pair<std::string, std::string>> &text = {});

}  // namespace draw::core
