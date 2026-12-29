#include "image.h"
#include "create.h"

#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace draw {
namespace {

at::Tensor decode_impl(const unsigned char *bytes, int w, int h, int comps) {
  // LoadImage keeps three channels (nodes.py LoadImage defaults to RGB output).
  at::Tensor img = draw::create_empty({h, w, 3}, at::TensorOptions().dtype(at::kFloat));
  float *out = img.data_ptr<float>();
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const unsigned char *px = bytes + (static_cast<size_t>(y) * w + x) * comps;
      for (int c = 0; c < 3; c++) {
        out[(static_cast<size_t>(y) * w + x) * 3 + c] = static_cast<float>(px[c]) / 255.0f;
      }
    }
  }
  return img.unsqueeze(0);
}

}  // namespace

at::Tensor decode_png_rgb(const std::vector<uint8_t> &png) {
  int w = 0, h = 0, comps = 0;
  unsigned char *bytes =
      stbi_load_from_memory(png.data(), static_cast<int>(png.size()), &w, &h, &comps, 3);
  if (!bytes) throw std::runtime_error("PNG decode failed: " + std::string(stbi_failure_reason()));
  at::Tensor img = decode_impl(bytes, w, h, 3);
  stbi_image_free(bytes);
  return img;
}

at::Tensor load_png_rgb(const std::string &path) {
  int w = 0, h = 0, comps = 0;
  unsigned char *bytes = stbi_load(path.c_str(), &w, &h, &comps, 3);
  if (!bytes) throw std::runtime_error("cannot read " + path + ": " + stbi_failure_reason());
  at::Tensor img = decode_impl(bytes, w, h, 3);
  stbi_image_free(bytes);
  return img;
}

}  // namespace draw
