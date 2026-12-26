// stb_image PNG loading for the reference-image path: file bytes -> [1, H, W, 3] fp32
// in [0, 1] on the CPU, the layout LoadImage hands the text encoder (sd.py HWC 0-1).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <torch/torch.h>

namespace draw {

/** Decodes a PNG (RGB or RGBA; alpha is dropped after the load, the vision tower's own
 *  composite happens in the caller when it needs one) into [1, H, W, 3] fp32 0-1. */
at::Tensor decode_png_rgb(const std::vector<uint8_t> &png);

at::Tensor load_png_rgb(const std::string &path);

}  // namespace draw
