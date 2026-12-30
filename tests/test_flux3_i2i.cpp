// FLUX.3 Klein i2i end-to-end (e2e): the official i2i workflow's semantics with the
// non-deterministic Prompt Upsampler bypassed - LoadImage -> ImageScaleToTotalPixels
// ("area", 4.0MP) -> ReferenceMultiLatent ("resize", 1.0MP lanczos + vae.encode) ->
// EmptyFlux2LatentImage at the scaled size -> KSampler(16, cfg 1.0, euler, simple) ->
// VAEDecode -> SaveImage PNG. The anchor is the in-process ComfyUI render of exactly that
// chain (tools/align/dump_flux3_i2i.py).
#include <algorithm>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

namespace {
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }
}  // namespace

#include "pipeline.h"

namespace {
const char *MODELS_DIR = "/home/yliu/.gbot/plugins/data/draw/models";
const char *TOK_DIR = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
}  // namespace

TEST_CASE("flux3-klein i2i end to end reproduces the anchor PNG bytes") {
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  // The anchor lives inside the fixture tree: the 2-step render rides under the same
  // relative name.
  const std::string anchor_path = drawtest::fixture_path("flux3/i2i_anchor.png");
  std::ifstream ref(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(ref, "anchor PNG missing: " << anchor_path);
  std::vector<char> want((std::istreambuf_iterator<char>(ref)), std::istreambuf_iterator<char>());

  draw::SafeFile fx(drawtest::fixture_path("flux3/i2i.safetensors"));
  const nlohmann::json meta = drawtest::load_json("flux3/i2i_png.json");
  draw::SampleParams p;
  p.prompt = meta["prompt"].get<std::string>();
  p.negative = meta["neg"].get<std::string>();
  p.steps = meta["steps"].get<int>();
  p.cfg = 1.0;
  p.seed = meta["seed"].get<int64_t>();
  // The anchor is the tiled decode: dump_flux3_i2i.py reproduces these bytes
  // deterministically (in-process VRAM pressure routes comfy through decode_tiled_,
  // and our tiled leg matches it bitwise), so the gate pins the leg explicitly
  // instead of letting Auto's environment-dependent fallback decide.
  p.vae_decode = draw::VaeDecodeMode::Tiled;
  // LoadImage's output (PIL RGB, EXIF-transposed, /255) is frozen in the fixture so the
  // gate never depends on a JPEG decoder.
  p.ref_image = fx.load("loadimage");  // draw:: view; SampleParams carries the fat Tensor
  REQUIRE(sizes(A(p.ref_image)) == std::vector<int64_t>({1, 1184, 1776, 3}));

  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "flux3-klein");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("flux3-klein i2i e2e: seed %lld te %.0f ms sample %.0f ms (%.2f s/it) vae %.0f ms "
              "wall %.0f ms\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), r.vae_ms, wall_ms);
  REQUIRE(sizes(A(r.latent_raw)) == std::vector<int64_t>({1, 128, 104, 156}));
  const double le = drawtest::rel_err(A(r.latent_raw.cpu()), A(fx.load("latent_raw")));
  MESSAGE("latent rel err = " << le);
  CHECK(A(r.latent_raw.cpu()).equal(A(fx.load("latent_raw"))));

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

TEST_CASE("flux3-klein-base i2i end to end reproduces the anchor PNG bytes") {
  // The base variant runs the same ref chain through the batch-2 CFG path: the target
  // stays at the request size (the base t2i graph + ref nodes), the reference rides both
  // cond rows, and the anchor is the comfy server's render of exactly that graph.
  if (std::getenv("DRAW_E2E") == nullptr) {
    MESSAGE("DRAW_E2E not set; skipping");
    return;
  }
  const nlohmann::json meta = drawtest::load_json("flux3_base_i2i/tokens.json");
  const std::string anchor_path = meta.value("anchor_png",
    std::string("/home/yliu/repos/ComfyUI-ref/anchors/klein_base_i2i_s7.png"));
  std::ifstream ref(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(ref, "anchor PNG missing: " << anchor_path);
  std::vector<char> want((std::istreambuf_iterator<char>(ref)), std::istreambuf_iterator<char>());

  draw::SafeFile fx(drawtest::fixture_path("flux3_base_i2i/dit_steps.safetensors"));
  std::ifstream pf(drawtest::fixture_path("flux3_base_i2i/png_prompt.txt"), std::ios::binary);
  REQUIRE_MESSAGE(pf, "png_prompt.txt fixture missing");
  const std::string prompt_text((std::istreambuf_iterator<char>(pf)),
                                std::istreambuf_iterator<char>());

  draw::SampleParams p;
  p.prompt = meta["pos_text"].get<std::string>();
  p.negative = meta["neg_text"].get<std::string>();
  p.width = meta["width"].get<int>();
  p.height = meta["height"].get<int>();
  p.steps = meta["steps"].get<int>();
  p.cfg = meta["cfg"].get<double>();
  p.seed = meta["seed"].get<int64_t>();
  p.png_text = {{"prompt", prompt_text}};
  // LoadImage's output (PIL RGB /255) is frozen in the fixture so the gate never
  // depends on a PNG decoder.
  draw::SafeFile ref_fx(drawtest::fixture_path("flux3_base_i2i/ref_chain.safetensors"));
  p.ref_image = ref_fx.load("loadimage");
  REQUIRE(sizes(A(p.ref_image)) == std::vector<int64_t>({1, 1024, 1024, 3}));

  draw::Pipeline pipeline(MODELS_DIR, TOK_DIR, draw::kCUDA, "flux3-klein-base");
  const auto t0 = std::chrono::steady_clock::now();
  const draw::GenResult r = pipeline.generate(p);
  const double wall_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
  std::printf("flux3-klein-base i2i e2e: seed %lld te %.0f ms sample %.0f ms (%.2f s/it) "
              "vae %.0f ms wall %.0f ms\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, p.steps), r.vae_ms, wall_ms);
  REQUIRE(sizes(A(r.latent_raw)) == std::vector<int64_t>({1, 128, 64, 64}));
  const double le = drawtest::rel_err(A(r.latent_raw.cpu()), A(fx.load("latent_raw")));
  MESSAGE("latent rel err = " << le);
  CHECK(A(r.latent_raw.cpu()).equal(A(fx.load("latent_raw"))));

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
