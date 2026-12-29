// The draw_core PNG encoder: byte-for-byte PIL (PngImagePlugin/ZipEncode.c) - moved
// out of pipeline.cpp with the tensor boundary swapped; the filtering, the zlib feed
// and the chunk framing are the same code the anchors pin.
#include "draw_core/png.h"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace draw {
namespace core {

std::vector<uint8_t> encode_png(const Tensor &img01, int compress_level, bool truncate,
                                const std::vector<std::pair<std::string, std::string>> &text) {
  if (!img01.is_cpu() || img01.scalar_type() != DType::Float) {
    throw std::runtime_error("encode_png reads host memory; move the image to CPU first");
  }
  const int64_t h = img01.size(2), w = img01.size(3), c = img01.size(1);
  // numpy round is half-to-even and so is torch.round; astype(uint8) truncates but the
  // values are integers already. The current SaveImage (nodes.py:1710-1712) skips the
  // round entirely: 255*image, clip, astype - a floor for non-negative floats.
  Tensor shaped = truncate ? img01.mul(255.0).clamp(0.0, 255.0).floor().to(DType::Byte)
                           : img01.mul(255.0).round().clamp(0.0, 255.0).to(DType::Byte);
  const Tensor hwc = shaped.squeeze(0).permute({1, 2, 0}).contiguous();
  const uint8_t *pixels = hwc.const_data_ptr<uint8_t>();
  const size_t row = static_cast<size_t>(w * c);
  const int bpp = static_cast<int>(c);  // ZipEncode.c's (state->bits + 7) / 8

  std::vector<uint8_t> raw;
  raw.reserve((row + 1) * static_cast<size_t>(h));
  std::vector<uint8_t> cur(row), prev(row, 0), up(row), sub(row), paeth(row);
  const auto signed_sum = [](const std::vector<uint8_t> &v) {
    int64_t s = 0;
    for (uint8_t b : v) s += b < 128 ? b : 256 - b;
    return s;
  };
  for (int64_t y = 0; y < h; y++) {
    std::memcpy(cur.data(), pixels + static_cast<size_t>(y) * row, row);
    // The filter order and strict < are ZipEncode.c's (96-12-30): None, Up, Sub, Paeth --
    // Average only enters with optimize=True, which SaveImage never sets.
    int64_t sum = signed_sum(cur);
    const uint8_t *output = cur.data();
    uint8_t type = 0;
    if (sum > 0) {
      for (size_t i = 0; i < row; i++) up[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      const int64_t s = signed_sum(up);
      if (s < sum) { output = up.data(); sum = s; type = 2; }
    }
    if (sum > 0) {
      for (int i = 0; i < bpp; i++) sub[i] = cur[i];
      for (size_t i = static_cast<size_t>(bpp); i < row; i++)
        sub[i] = static_cast<uint8_t>(cur[i] - cur[i - bpp]);
      const int64_t s = signed_sum(sub);
      if (s < sum) { output = sub.data(); sum = s; type = 1; }
    }
    if (sum > 0) {
      for (int i = 0; i < bpp; i++) paeth[i] = static_cast<uint8_t>(cur[i] - prev[i]);
      for (size_t i = static_cast<size_t>(bpp); i < row; i++) {
        const int a = cur[i - bpp], b = prev[i], cc = prev[i - bpp];
        const int pa = std::abs(b - cc), pb = std::abs(a - cc), pc = std::abs(a + b - 2 * cc);
        const int pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : cc);
        paeth[i] = static_cast<uint8_t>(cur[i] - pred);
      }
      const int64_t s = signed_sum(paeth);
      if (s < sum) { output = paeth.data(); sum = s; type = 4; }
    }
    raw.push_back(type);
    raw.insert(raw.end(), output, output + row);
    std::swap(cur, prev);
  }

  // deflateInit2 exactly as ZipEncode.c (windowBits 15, memLevel 9, strategy Z_FILTERED
  // for PNG); SaveImage passes compress_level=4, PIL's default is 6.
  z_stream zs{};
  if (deflateInit2(&zs, compress_level, Z_DEFLATED, 15, 9, Z_FILTERED) != Z_OK) {
    throw std::runtime_error("deflateInit2 failed");
  }
  std::vector<uint8_t> idat;
  idat.reserve(raw.size() / 4 + 64);
  std::vector<uint8_t> out_buf(deflateBound(&zs, static_cast<uLong>(raw.size())));
  size_t fed = 0;
  // The codec feeds one scanline per deflate(Z_NO_FLUSH) call; zlib output is
  // chunking-independent, but mirror it anyway.
  while (fed < raw.size()) {
    const size_t n = std::min<size_t>(row + 1, raw.size() - fed);
    zs.next_in = raw.data() + fed;
    zs.avail_in = static_cast<uInt>(n);
    fed += n;
    while (zs.avail_in > 0) {
      zs.next_out = out_buf.data();
      zs.avail_out = static_cast<uInt>(out_buf.size());
      if (deflate(&zs, Z_NO_FLUSH) < 0) {
        deflateEnd(&zs);
        throw std::runtime_error("deflate failed");
      }
      idat.insert(idat.end(), out_buf.data(), out_buf.data() + out_buf.size() - zs.avail_out);
    }
  }
  zs.next_in = nullptr;
  zs.avail_in = 0;
  int err = Z_OK;
  do {
    zs.next_out = out_buf.data();
    zs.avail_out = static_cast<uInt>(out_buf.size());
    err = deflate(&zs, Z_FINISH);
    idat.insert(idat.end(), out_buf.data(), out_buf.data() + out_buf.size() - zs.avail_out);
  } while (err != Z_STREAM_END);
  deflateEnd(&zs);

  const auto append_chunk = [](std::vector<uint8_t> &dst, const char *type,
                               const uint8_t *body, size_t len) {
    const auto be32 = [](uint32_t v) {
      return std::vector<uint8_t>{static_cast<uint8_t>(v >> 24), static_cast<uint8_t>(v >> 16),
                                  static_cast<uint8_t>(v >> 8), static_cast<uint8_t>(v)};
    };
    const auto type32 = static_cast<uint32_t>(
        static_cast<uint8_t>(type[0]) | (static_cast<uint8_t>(type[1]) << 8) |
        (static_cast<uint8_t>(type[2]) << 16) | (static_cast<uint8_t>(type[3]) << 24));
    const auto len_b = be32(static_cast<uint32_t>(len));
    dst.insert(dst.end(), len_b.begin(), len_b.end());
    const uint8_t *t = reinterpret_cast<const uint8_t *>(&type32);
    dst.insert(dst.end(), t, t + 4);
    dst.insert(dst.end(), body, body + len);
    // crc32 with a NULL buf restarts the checksum instead of continuing it, so empty
    // bodies (IEND) must skip the second call.
    uint32_t crc = crc32(0, t, 4);
    if (len > 0) crc = crc32(crc, body, static_cast<uInt>(len));
    const auto crc_b = be32(crc);
    dst.insert(dst.end(), crc_b.begin(), crc_b.end());
  };

  std::vector<uint8_t> png;
  const uint8_t magic[] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  png.insert(png.end(), magic, magic + 8);
  uint8_t ihdr[13];
  const auto be32_bytes = [](uint32_t v, uint8_t *out) {
    out[0] = static_cast<uint8_t>(v >> 24);
    out[1] = static_cast<uint8_t>(v >> 16);
    out[2] = static_cast<uint8_t>(v >> 8);
    out[3] = static_cast<uint8_t>(v);
  };
  be32_bytes(static_cast<uint32_t>(w), ihdr);
  be32_bytes(static_cast<uint32_t>(h), ihdr + 4);
  ihdr[8] = 8;                   // bit depth
  ihdr[9] = c == 4 ? 6 : 2;      // color type: RGBA, RGB
  ihdr[10] = 0;                  // deflate
  ihdr[11] = 0;                  // adaptive filtering per row
  ihdr[12] = 0;                  // no interlace
  append_chunk(png, "IHDR", ihdr, 13);
  // PngInfo text chunks sit between IHDR and IDAT (PngImagePlugin._save).
  for (const auto &[key, value] : text) {
    std::vector<uint8_t> body(key.begin(), key.end());
    body.push_back(0);
    body.insert(body.end(), value.begin(), value.end());
    append_chunk(png, "tEXt", body.data(), body.size());
  }
  for (size_t i = 0; i < idat.size(); i += 65536) {
    append_chunk(png, "IDAT", idat.data() + i, std::min<size_t>(65536, idat.size() - i));
  }
  append_chunk(png, "IEND", nullptr, 0);
  return png;
}

}  // namespace core
}  // namespace draw
