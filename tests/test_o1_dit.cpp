// HiDream-O1-Image against ComfyUI's per-step captures (tools/align/dump_o1.py): the
// conditioning build, the cold + hot (prefix-KV) forwards, and the 28-step LCM loop all
// must be bitwise equal; the loop lands on the Phase 0 anchor latent bitwise.
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "o1_dit.h"
#include "pipeline.h"
#include "sampler.h"
#include "safetensors.h"
#include "text_encode.h"
#include "tokenizer.h"

namespace {
const char *DIT_PATH =
    "/home/yliu/.gbot/plugins/data/draw/models/diffusion_models/"
    "hidream_o1_image_dev_int8_convrot.safetensors";
const char *TOK_DIR = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";

std::vector<double> json_sigmas(const nlohmann::json &j) {
  std::vector<double> out;
  for (const auto &v : j["sigmas"]) out.push_back(v.get<double>());
  return out;
}

draw::SafeFile &fixture(const std::string &name) {
  static std::map<std::string, std::unique_ptr<draw::SafeFile>> files;
  auto &f = files[name];
  if (!f) f = std::make_unique<draw::SafeFile>(drawtest::fixture_path("hidream_o1/" + name));
  return *f;
}

draw::HiDreamO1DiT &dit() {
  static draw::SafeFile wf(DIT_PATH);
  static draw::HiDreamO1DiT model(draw::O1Config{}, at::Device(at::kCUDA), wf);
  return model;
}

/** The fixture's conditioning (tokens.json + cond.safetensors) as the forward wants it. */
struct Cond {
  std::vector<int32_t> tokens;
  at::Tensor position_ids;  // (3, T) long CUDA
  int64_t ar_len;
  int64_t txt_len;
};

const Cond &cond() {
  static const Cond c = [] {
    const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
    Cond out;
    for (const auto &v : meta["pos_tokens"]) out.tokens.push_back(v.get<int32_t>());
    out.txt_len = meta["txt_len"].get<int64_t>();
    out.ar_len = meta["ar_len"].get<int64_t>();
    out.position_ids = fixture("cond.safetensors").load("position_ids")
                           .to(at::kLong)
                           .cuda()
                           .squeeze(0);
    return out;
  }();
  return c;
}
}  // namespace

TEST_CASE("o1 chat-template token ids match the reference tokenizer") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const draw::Qwen2Tokenizer tok(TOK_DIR);
  const std::vector<int32_t> pos = draw::o1_tokenize(tok, meta["pos_text"].get<std::string>());
  REQUIRE(pos.size() == meta["pos_tokens"].size());
  std::vector<int32_t> want;
  for (const auto &v : meta["pos_tokens"]) want.push_back(v.get<int32_t>());
  CHECK(pos == want);

  const std::vector<int32_t> neg = draw::o1_tokenize(tok, meta["neg_text"].get<std::string>());
  std::vector<int32_t> neg_want;
  for (const auto &v : meta["neg_tokens"]) neg_want.push_back(v.get<int32_t>());
  CHECK(neg == neg_want);
}

TEST_CASE("the MRoPE position ids match the reference conditioning bitwise") {
  at::Tensor want = fixture("cond.safetensors").load("position_ids").to(at::kLong).cuda().squeeze(0);
  REQUIRE(want.sizes() == std::vector<int64_t>({3, 4127}));
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const int64_t txt = meta["txt_len"].get<int64_t>();
  at::Tensor got = draw::o1_position_ids(txt, 64, 64, want.device());
  CHECK(got.equal(want));
}

TEST_CASE("the normal scheduler sigmas match the reference schedule bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const std::vector<double> want = json_sigmas(meta);
  REQUIRE(want.size() == 29);
  const std::vector<double> got = draw::normal_sigmas(3.0, 28);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < want.size(); i++) {
    CHECK_MESSAGE(got[i] == want[i], "sigma[" << i << "] " << got[i] << " != " << want[i]);
  }
}

TEST_CASE("one cold DiT forward matches ComfyUI's step capture bitwise and fills the KV cache") {
  const std::vector<double> sigmas = json_sigmas(drawtest::load_json("hidream_o1/tokens.json"));
  draw::SafeFile &fx = fixture("dit_steps.safetensors");
  at::Tensor x = fx.load("x0").to(at::kBFloat16).cuda();
  at::Tensor t = fx.load("t0").cuda();
  REQUIRE(x.sizes() == std::vector<int64_t>({1, 3, 2048, 2048}));
  REQUIRE(drawtest::dtype_str(t.scalar_type()) == "Float");

  draw::O1Cache cache;
  at::Tensor out = dit().forward(x, t, cond().tokens, cond().position_ids, cond().ar_len, &cache);
  REQUIRE(out.sizes() == std::vector<int64_t>({1, 3, 2048, 2048}));
  REQUIRE(cache.valid);
  REQUIRE(cache.cache_len == cond().ar_len);
  CHECK(out.cpu().to(at::kFloat).equal(fx.load("out0")));

  // The prefix snapshot the reference carries into steps 2..28, all 36 layers.
  draw::SafeFile &kv = fixture("kv.safetensors");
  int first_bad_layer = -1;
  const char *bad_side = "";
  for (int i = 0; i < 36 && first_bad_layer < 0; i++) {
    if (!cache.kv[static_cast<size_t>(i)].first.cpu().to(at::kFloat)
             .equal(kv.load("k" + std::to_string(i)))) {
      first_bad_layer = i;
      bad_side = "K";
    } else if (!cache.kv[static_cast<size_t>(i)].second.cpu().to(at::kFloat)
                       .equal(kv.load("v" + std::to_string(i)))) {
      first_bad_layer = i;
      bad_side = "V";
    }
  }
  if (first_bad_layer >= 0) {
    MESSAGE("cache first diverges at layer " << first_bad_layer << " (" << bad_side << ")");
  }
  CHECK(first_bad_layer == -1);

  // Step 1 rides the cache: fresh Q rows only.
  at::Tensor x1 = fx.load("x1").to(at::kBFloat16).cuda();
  at::Tensor t1 = fx.load("t1").cuda();
  at::Tensor out1 =
      dit().forward(x1, t1, cond().tokens, cond().position_ids, cond().ar_len, &cache);
  CHECK(out1.cpu().to(at::kFloat).equal(fx.load("out1")));
}

TEST_CASE("the 28-step LCM loop from the fixture noise lands on the reference latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  draw::SafeFile &fx = fixture("dit_steps.safetensors");
  at::Tensor noise = fx.load("noise").cuda();

  draw::O1Cache cache;
  int calls = 0;
  std::vector<at::Tensor> step_x;
  const auto denoise = [&](const at::Tensor &x, double sigma) {
    calls++;
    step_x.push_back(x.cpu());
    // _apply_model feeds the model the timestep (model_sampling.timestep = sigma*1000,
    // a CUDA mul) while calculate_denoised rescales by the sigma itself.
    at::Tensor ts = at::tensor({sigma}, x.options());
    at::Tensor t = ts.mul(1000.0);
    at::Tensor out = dit().forward(x.to(at::kBFloat16), t, cond().tokens, cond().position_ids,
                                   cond().ar_len, &cache);
    // CONST.calculate_denoised with a materialized broadcast divisor, exactly what
    // model_base._apply_model folds in.
    return x - out.to(at::kFloat) * ts.view({1, 1, 1, 1});
  };
  at::Tensor latent = draw::sample_lcm(denoise, noise, sigmas, 7, meta["noise_scale"].get<double>(),
                                       meta["clip_std"].get<double>(), at::Device(at::kCUDA));
  REQUIRE(calls == 28);
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 3, 2048, 2048}));

  // The evolved state must ride the reference's per-step x bitwise (step_x fixtures at
  // 0/1/2/27 pin the loop; the noise draw order pins the rest through them).
  int first_bad = -1;
  double first_err = 0.0;
  for (const int s : {0, 1, 2, 27}) {
    at::Tensor want = fx.load("step_x" + std::to_string(s));
    if (!step_x[static_cast<size_t>(s)].equal(want)) {
      if (first_bad < 0) {
        first_bad = s;
        first_err = drawtest::rel_err(step_x[static_cast<size_t>(s)], want);
      }
    }
  }
  if (first_bad >= 0) {
    MESSAGE("loop state first diverges at step " << first_bad << ", rel err " << first_err);
  }
  CHECK(first_bad == -1);
  MESSAGE("latent rel err = " << drawtest::rel_err(latent.cpu(), fx.load("latent_raw")));
  CHECK(latent.cpu().equal(fx.load("latent_raw")));

  // VAEDecode -> SaveImage on the pixel-space checkpoint, through the pipeline's own
  // conversion (o1_pixels): the bf16 vae_dtype detour, the identity decode, sd.py:540's
  // process_output, then SaveImage's truncate at compress_level 4 with the API-graph
  // tEXt chunk - the klein PNG family. The gate is the anchor file byte for byte
  // (md5 83b38ec70b601c4b2640b5e4b2f43b0e).
  at::Tensor img = draw::o1_pixels(latent.cpu());
  std::ifstream prompt_txt(drawtest::fixture_path("hidream_o1/png_prompt.txt"),
                           std::ios::binary);
  REQUIRE_MESSAGE(prompt_txt, "missing fixture hidream_o1/png_prompt.txt");
  std::string prompt_meta((std::istreambuf_iterator<char>(prompt_txt)),
                          std::istreambuf_iterator<char>());
  std::vector<uint8_t> png = draw::encode_png(
      img, 4, /*truncate=*/true, {{"prompt", prompt_meta}});
  MESSAGE("png bytes " << png.size());
  std::ifstream anchor("/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png",
                       std::ios::binary);
  REQUIRE_MESSAGE(anchor, "anchor PNG missing: anchors_o1/o1_int8_s7.png");
  std::vector<uint8_t> want_png((std::istreambuf_iterator<char>(anchor)),
                                std::istreambuf_iterator<char>());
  size_t png_bad = want_png.size();
  if (png.size() == want_png.size()) {
    for (size_t i = 0; i < want_png.size(); i++) {
      if (png[i] != want_png[i]) {
        png_bad = i;
        break;
      }
    }
  }
  MESSAGE("png first divergence at " << png_bad << " of " << want_png.size()
                                     << " (anchor md5 83b38ec70b601c4b2640b5e4b2f43b0e)");
  CHECK(png_bad == want_png.size());
}
