// HiDream-O1 end-to-end (e2e): tokenize -> 28-step LCM (prefix-KV) -> pixel decode ->
// PNG straight through the Pipeline, gated on byte equality with the anchor the real
// ComfyUI server rendered (seed 7, 28 steps, LCM, cfg 1.0, 2048^2). Also the
// performance yardstick against comfy's int8-convrot 3.17 s/it.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;
#include "image.h"
#include "pipeline.h"
namespace {
const char *MODELS_DIR = "/home/yliu/.gbot/plugins/data/draw/models";
const char *TOK_DIR = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
const char *ANCHOR = "/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png";
const char *ANCHOR_I2I = "/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_i2i_int8_s7.png";
const char *REF_IMAGE = "/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png";

std::vector<uint8_t> read_bytes(const char *path) {
  std::ifstream f(path, std::ios::binary);
  REQUIRE_MESSAGE(f, "anchor PNG missing: " << path);
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
}
}  // namespace
TEST_CASE("hidream-o1 end to end reproduces the anchor PNG bytes") {
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  // The fixture meta names the anchor this fixture set was dumped against (the 2-step
  // render; the official 28-step anchor stays as the fallback).
  const std::string anchor_path = meta.value("anchor_png", std::string(ANCHOR));
  std::vector<uint8_t> want = read_bytes(anchor_path.c_str());
  std::ifstream prompt_txt(drawtest::fixture_path("hidream_o1/png_prompt.txt"), std::ios::binary);
  REQUIRE_MESSAGE(prompt_txt, "missing fixture hidream_o1/png_prompt.txt");
  std::string prompt_meta((std::istreambuf_iterator<char>(prompt_txt)),
                          std::istreambuf_iterator<char>());
  draw::SampleParams p;
  p.prompt = meta["pos_text"].get<std::string>();
  p.width = meta["size"].get<int>();
  p.height = meta["size"].get<int>();
  p.steps = meta["steps"].get<int>();
  p.cfg = 1.0;
  p.seed = 7;
  // The anchor PNG carries SaveImage's tEXt prompt chunk; the gate is byte equality
  // over the whole file.
  p.png_text = {{"prompt", prompt_meta}};
  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "hidream-o1");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("hidream-o1 e2e: seed %lld sample %.0f ms (%.2f s/it) wall %.0f ms\n",
              static_cast<long long>(r.seed), r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), wall_ms);
  REQUIRE(r.png.size() == want.size());
  size_t first_bad = want.size();
  for (size_t i = 0; i < want.size(); i++) {
    if (r.png[i] != static_cast<uint8_t>(want[i])) {
      first_bad = i;
      break;
    }
  }
  MESSAGE("png bytes " << r.png.size() << ", first divergence at " << first_bad);
  CHECK(first_bad == want.size());
}

TEST_CASE("hidream-o1 i2i end to end reproduces the edit-mode anchor PNG bytes") {
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  const nlohmann::json meta = drawtest::load_json("hidream_o1_i2i/tokens.json");
  const std::string anchor_path = meta.value("anchor_png", std::string(ANCHOR_I2I));
  std::vector<uint8_t> want = read_bytes(anchor_path.c_str());
  std::ifstream prompt_txt(drawtest::fixture_path("hidream_o1_i2i/png_prompt.txt"),
                           std::ios::binary);
  REQUIRE_MESSAGE(prompt_txt, "missing fixture hidream_o1_i2i/png_prompt.txt");
  std::string prompt_meta((std::istreambuf_iterator<char>(prompt_txt)),
                          std::istreambuf_iterator<char>());
  draw::SampleParams p;
  p.prompt = meta["pos_text"].get<std::string>();
  // The edit subgraph derives the target from the ref (ImageScaleToTotalPixels ->
  // floor/32); the request dims ride along unused.
  p.width = meta["size"].get<int>();
  p.height = meta["size"].get<int>();
  p.steps = meta["steps"].get<int>();
  p.cfg = 1.0;
  p.seed = 7;
  p.ref_image = draw::load_png_rgb(REF_IMAGE);
  p.png_text = {{"prompt", prompt_meta}};
  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "hidream-o1");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("hidream-o1 i2i e2e: seed %lld cond %.0f ms sample %.0f ms (%.2f s/it) "
              "wall %.0f ms\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), wall_ms);
  REQUIRE(r.png.size() == want.size());
  size_t first_bad = want.size();
  for (size_t i = 0; i < want.size(); i++) {
    if (r.png[i] != want[i]) {
      first_bad = i;
      break;
    }
  }
  MESSAGE("png bytes " << r.png.size() << ", first divergence at " << first_bad);
  CHECK(first_bad == want.size());
}
