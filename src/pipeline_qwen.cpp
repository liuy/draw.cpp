// Qwen-Image-2.1's pipeline family, split out of pipeline.cpp (pure move, no symbol
// changes): the family's separable piece is the reference-image resize math; the
// generation body itself is Pipeline::generate (its dispatch falls through to the
// qwen path), which stays in pipeline.cpp because extracting a generate_qwen member
// would add a symbol.
#include "pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace draw {

std::pair<int64_t, int64_t> ref_target_size(const int64_t width, const int64_t height) {
  // nearbyint, not llround: nodes_qwen.py rounds with python's banker's rounding and the
  // two differ at exact .5 (976px: python 960, llround 992).
  const auto round32 = [](double v) {
    return static_cast<int64_t>(std::nearbyint(v / 32.0)) * 32;
  };
  return {
      std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(width) /
                                              static_cast<double>(height)))),
      std::max<int64_t>(32, round32(std::sqrt(1024.0 * 1024.0 * static_cast<double>(height) /
                                              static_cast<double>(width))))};
}
}  // namespace draw
