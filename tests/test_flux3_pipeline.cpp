// FLUX.3 Klein end-to-end (e2e): TE -> DiT -> VAE -> PNG straight through the Pipeline,
// gated on md5 equality with the anchor the real ComfyUI server rendered (seed 7, 2
// steps, euler, cfg 1.0, 1024^2). Also the performance yardstick against comfy's 1.97 s/it.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "pipeline.h"
#include "draw_core/sampler.h"

namespace {
const char *MODELS_DIR = "/home/yliu/.gbot/plugins/data/draw/models";
const char *TOK_DIR = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
const char *ANCHOR = "/home/yliu/repos/ComfyUI-ref/anchors/klein_ref_s7.png";
const char *BASE_ANCHOR = "/home/yliu/repos/ComfyUI-ref/anchors/klein_base_ref_s7.png";
}  // namespace

TEST_CASE("the flux3-klein-base family registers with the base checkpoint set") {
  // Cheap registration gate for the plain suite: the ctor only mmaps headers, and
  // rejecting the family name (unknown model) is exactly the failure mode this pins.
  // The base-vs-dev checkpoint selection itself is proven byte-level by the anchor
  // test below - the base weights render differently.
  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "flux3-klein-base");
  MESSAGE("flux3-klein-base pipeline constructed");
}

TEST_CASE("flux3-klein end to end reproduces the anchor PNG bytes") {
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  const nlohmann::json meta = drawtest::load_json("flux3/tokens.json");
  // The fixture meta names the anchor this fixture set was dumped against (the 2-step
  // render; the official full-step anchor stays as the fallback).
  const std::string anchor_path = meta.value("anchor_png", std::string(ANCHOR));
  std::ifstream ref(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(ref, "anchor PNG missing: " << anchor_path);
  std::vector<char> want((std::istreambuf_iterator<char>(ref)), std::istreambuf_iterator<char>());
  MESSAGE("anchor: " << anchor_path << " (" << want.size() << " bytes)");

  const nlohmann::json png_meta = drawtest::load_json("flux3/vae_png_meta.json");
  draw::SampleParams p;
  p.prompt = meta["pos_text"].get<std::string>();
  p.negative = meta["neg_text"].get<std::string>();
  p.width = 1024;
  p.height = 1024;
  p.steps = meta["steps"].get<int>();
  p.cfg = 1.0;
  p.seed = meta["seed"].get<int64_t>();
  // The anchor PNG carries SaveImage's tEXt prompt chunk; the gate is md5 over the file.
  p.png_text = {{"prompt", png_meta["prompt_text"].get<std::string>()}};

  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "flux3-klein");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("flux3-klein e2e: seed %lld te %.0f ms sample %.0f ms (%.2f s/it) vae %.0f ms "
              "wall %.0f ms\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), r.vae_ms, wall_ms);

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

TEST_CASE("flux3-klein-base end to end reproduces the anchor PNG bytes") {
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  const nlohmann::json meta = drawtest::load_json("flux3_base/tokens.json");
  const std::string anchor_path = meta.value("anchor_png", std::string(BASE_ANCHOR));
  std::ifstream ref(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(ref, "anchor PNG missing: " << anchor_path);
  std::vector<char> want((std::istreambuf_iterator<char>(ref)), std::istreambuf_iterator<char>());

  // The anchor PNG's tEXt prompt chunk, byte for byte (SaveImage embeds the API graph).
  std::ifstream pf(drawtest::fixture_path("flux3_base/png_prompt.txt"), std::ios::binary);
  REQUIRE_MESSAGE(pf, "png_prompt.txt fixture missing");
  const std::string prompt_text((std::istreambuf_iterator<char>(pf)),
                                std::istreambuf_iterator<char>());

  draw::SampleParams p;
  p.prompt = meta["pos_text"].get<std::string>();
  p.negative = meta["neg_text"].get<std::string>();
  p.width = 1024;
  p.height = 1024;
  p.steps = meta["steps"].get<int>();
  p.cfg = meta["cfg"].get<double>();
  p.seed = meta["seed"].get<int64_t>();
  p.png_text = {{"prompt", prompt_text}};

  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "flux3-klein-base");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("flux3-klein-base e2e: seed %lld te %.0f ms sample %.0f ms (%.2f s/it) vae %.0f ms "
              "wall %.0f ms\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), r.vae_ms, wall_ms);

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
