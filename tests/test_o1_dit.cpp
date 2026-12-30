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

using namespace drawtest;
#include "image.h"
#include "o1_dit.h"
#include "pipeline.h"
#include "draw_core/sampler.h"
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

draw::SafeFile &i2i_fixture(const std::string &name) {
  static std::map<std::string, std::unique_ptr<draw::SafeFile>> files;
  auto &f = files[name];
  if (!f) f = std::make_unique<draw::SafeFile>(drawtest::fixture_path("hidream_o1_i2i/" + name));
  return *f;
}

draw::HiDreamO1DiT &dit() {
  static draw::SafeFile wf(DIT_PATH);
  static draw::HiDreamO1DiT model(draw::O1Config{}, draw::kCUDA, wf);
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
    out.position_ids = A(fixture("cond.safetensors").load("position_ids"))
                           .to(at::kLong)
                           .cuda()
                           .squeeze(0);
    return out;
  }();
  return c;
}

/** The i2i edit-mode conditioning (fixtures/hidream_o1_i2i, tools/align/dump_o1_i2i.py):
 *  the spliced ids with the ref's ViT tokens, the (3, 8369) MRoPE ids, and the ref
 *  dual-path tensors the model boundary sees. */
struct I2iCond {
  std::vector<int32_t> tokens;
  at::Tensor position_ids;  // (3, T) long CUDA
  at::Tensor ref_patches;   // (1, 4096, 3072) bf16 CUDA
  at::Tensor pixel_values;  // (576, 1536) bf16 CUDA
  at::Tensor grid;          // (1, 3) long CUDA
  int64_t ar_len;
  int64_t txt_len;
  int64_t vit_tokens;
  int64_t vit_gh, vit_gw;
};

const I2iCond &i2i_cond() {
  static const I2iCond c = [] {
    const nlohmann::json meta = drawtest::load_json("hidream_o1_i2i/tokens.json");
    I2iCond out;
    out.txt_len = meta["txt_len"].get<int64_t>();
    out.ar_len = meta["ar_len"].get<int64_t>();
    out.vit_tokens = meta["vit_tokens"].get<int64_t>();
    at::Tensor ids = A(i2i_fixture("cond.safetensors").load("input_ids")).to(at::kLong).flatten();
    out.tokens.reserve(static_cast<size_t>(ids.numel()));
    for (int64_t i = 0; i < ids.numel(); i++) out.tokens.push_back(ids[i].item<int32_t>());
    out.position_ids =
        A(i2i_fixture("cond.safetensors").load("position_ids")).to(at::kLong).cuda().squeeze(0);
    out.ref_patches = A(i2i_fixture("cond.safetensors").load("ref_patches")).cuda();
    out.pixel_values = A(i2i_fixture("cond.safetensors").load("ref_pixel_values")).cuda().squeeze(0);
    at::Tensor grid = A(i2i_fixture("cond.safetensors").load("ref_image_grid_thw")).to(at::kLong);
    // The extra leading batch dim is extra_conds' wrap; the tower reads row 0.
    out.grid = grid.reshape({-1, 3}).cuda();
    out.vit_gh = out.grid[0][1].item<int64_t>() / 2;
    out.vit_gw = out.grid[0][2].item<int64_t>() / 2;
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
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  at::Tensor want = A(fixture("cond.safetensors").load("position_ids")).to(at::kLong).cuda().squeeze(0);
  const int64_t total = meta["total_len"].get<int64_t>();
  REQUIRE(want.sizes() == std::vector<int64_t>({3, total}));
  const int64_t txt = meta["txt_len"].get<int64_t>();
  const int64_t grid = meta["size"].get<int64_t>() / 32;
  at::Tensor got = draw::o1_position_ids(txt, grid, grid, want.device());
  CHECK(got.equal(want));
}

TEST_CASE("the normal scheduler sigmas match the reference schedule bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const int steps = meta["steps"].get<int>();
  const std::vector<double> want = json_sigmas(meta);
  REQUIRE(want.size() == static_cast<size_t>(steps) + 1);
  const std::vector<double> got = draw::normal_sigmas(3.0, steps);
  REQUIRE(got.size() == want.size());
  for (size_t i = 0; i < want.size(); i++) {
    CHECK_MESSAGE(got[i] == want[i], "sigma[" << i << "] " << got[i] << " != " << want[i]);
  }
}

TEST_CASE("the o1 TE rope injection is bitwise the ATen chain at the DiT shapes") {
  at::manual_seed(9);
  const auto bf = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  const int64_t heads = 8, seq = 1055, dim = 128, half = dim / 2;
  at::Tensor x = at::randn({1, heads, seq, dim}, bf);
  // The rope matrix exactly as te_rope_matrix builds it (from float tables).
  at::Tensor cos = at::randn({1, seq, dim}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  at::Tensor sin = at::randn({1, seq, half}, cos.options());
  at::Tensor neg_sin = -sin;
  at::Tensor matrix = at::stack({cos.slice(-1, 0, half), neg_sin, sin,
                                 cos.slice(-1, half, dim)}, -1)
                          .reshape({1, seq, half, 2, 2})
                          .to(at::kBFloat16);
  // The ATen reference chain (te.cpp's own walk spelled in ATen).
  at::Tensor diagonal = matrix.diagonal(0, -2, -1).movedim(-1, -2);
  at::Tensor want = x.unflatten(-1, {2, half}) * diagonal;
  want.select(-2, 0).addcmul_(x.slice(-1, half, dim), matrix.select(-2, 0).select(-1, 1));
  want.select(-2, 1).addcmul_(x.slice(-1, 0, half), matrix.select(-2, 1).select(-1, 0));
  const at::Tensor want_merged = want.reshape(x.sizes());  // the function's (..., 128) form
  at::Tensor got = draw::te_apply_rope_split_half1(x, matrix);
  CHECK(at::equal(got, want_merged));
  // Bisect: the diagonal mul, then each injection, one own op at a time.
  draw::Tensor dx = drawtest::D(x);
  draw::Tensor dmatrix = drawtest::D(matrix);
  draw::Tensor ddiag = dmatrix.diagonal(0, -2, -1).movedim(-1, -2);
  draw::Tensor dmul = dx.unflatten(-1, {2, half}) * ddiag;
  at::Tensor want_mul = x.unflatten(-1, {2, half}) * diagonal;
  CHECK(at::equal(drawtest::A(dmul), want_mul));
  dmul.select(-2, 0).addcmul_(dx.slice(-1, half, dim), dmatrix.select(-2, 0).select(-1, 1));
  {
    at::Tensor want1 = x.unflatten(-1, {2, half}) * diagonal;
    want1.select(-2, 0).addcmul_(x.slice(-1, half, dim), matrix.select(-2, 0).select(-1, 1));
    CHECK(at::equal(drawtest::A(dmul), want1));
  }
  dmul.select(-2, 1).addcmul_(dx.slice(-1, 0, half), dmatrix.select(-2, 1).select(-1, 0));
  CHECK(at::equal(drawtest::A(dmul), want));
  // All-contiguous form-4 (no staging): isolates the kernel from the staging.
  {
    at::Tensor self_c = at::randn({1, 8, seq, 64}, bf);
    at::Tensor t1_c = at::randn({1, 8, seq, 64}, bf);
    at::Tensor t2_c = at::randn({1, seq, 64}, bf);
    at::Tensor want_c = self_c.clone();
    want_c.addcmul_(t1_c, t2_c);
    draw::Tensor dself_c = drawtest::D(self_c);
    dself_c.addcmul_(drawtest::D(t1_c), drawtest::D(t2_c));
    CHECK(at::equal(drawtest::A(dself_c), want_c));
  }
}

TEST_CASE("one cold DiT forward matches ComfyUI's step capture bitwise and fills the KV cache") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const int64_t size = meta["size"].get<int64_t>();
  const std::vector<double> sigmas = json_sigmas(meta);
  draw::SafeFile &fx = fixture("dit_steps.safetensors");
  at::Tensor x = A(fx.load("x0")).to(at::kBFloat16).cuda();
  at::Tensor t = A(fx.load("t0")).cuda();
  REQUIRE(x.sizes() == std::vector<int64_t>({1, 3, size, size}));
  REQUIRE(drawtest::dtype_str(t.scalar_type()) == "Float");

  draw::O1Cache cache;
  at::Tensor out = A(dit().forward(D(x), D(t), cond().tokens, D(cond().position_ids), cond().ar_len, &cache));
  REQUIRE(out.sizes() == std::vector<int64_t>({1, 3, size, size}));
  REQUIRE(cache.valid);
  REQUIRE(cache.cache_len == cond().ar_len);
  CHECK(out.cpu().to(at::kFloat).equal(A(fx.load("out0"))));

  // The prefix snapshot the reference carries into steps 2..28, all 36 layers.
  draw::SafeFile &kv = fixture("kv.safetensors");
  int first_bad_layer = -1;
  const char *bad_side = "";
  for (int i = 0; i < 36 && first_bad_layer < 0; i++) {
    if (!A(cache.kv[static_cast<size_t>(i)].first).cpu().to(at::kFloat)
             .equal(A(kv.load("k" + std::to_string(i))))) {
      first_bad_layer = i;
      bad_side = "K";
    } else if (!A(cache.kv[static_cast<size_t>(i)].second).cpu().to(at::kFloat)
                       .equal(A(kv.load("v" + std::to_string(i))))) {
      first_bad_layer = i;
      bad_side = "V";
    }
  }
  if (first_bad_layer >= 0) {
    MESSAGE("cache first diverges at layer " << first_bad_layer << " (" << bad_side << ")");
  }
  CHECK(first_bad_layer == -1);

  // Step 1 rides the cache: fresh Q rows only.
  at::Tensor x1 = A(fx.load("x1")).to(at::kBFloat16).cuda();
  at::Tensor t1 = A(fx.load("t1")).cuda();
  at::Tensor out1 = A(dit().forward(D(x1), D(t1), cond().tokens, D(cond().position_ids),
                                    cond().ar_len, &cache));
  CHECK(out1.cpu().to(at::kFloat).equal(A(fx.load("out1"))));
}

TEST_CASE("the 28-step LCM loop from the fixture noise lands on the reference latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1/tokens.json");
  const int steps = meta["steps"].get<int>();
  const int64_t size = meta["size"].get<int64_t>();
  const std::vector<double> sigmas = json_sigmas(meta);
  draw::SafeFile &fx = fixture("dit_steps.safetensors");
  at::Tensor noise = A(fx.load("noise")).cuda();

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
    at::Tensor out = A(dit().forward(D(x.to(at::kBFloat16)), D(t), cond().tokens,
                                     D(cond().position_ids), cond().ar_len, &cache));
    // CONST.calculate_denoised with a materialized broadcast divisor, exactly what
    // model_base._apply_model folds in.
    return x - out.to(at::kFloat) * ts.view({1, 1, 1, 1});
  };
  at::Tensor latent = draw::sample_lcm(denoise, noise, sigmas, 7, meta["noise_scale"].get<double>(),
                                       meta["clip_std"].get<double>(), at::Device(at::kCUDA));
  REQUIRE(calls == steps);
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 3, size, size}));

  // The evolved state must ride the reference's per-step x bitwise (step_x fixtures at
  // 0/1/2/last pin the loop; the noise draw order pins the rest through them).
  int first_bad = -1;
  double first_err = 0.0;
  for (const int s : std::vector<int>{0, 1, 2, steps - 1}) {
    if (s >= steps) continue;  // the 2-step anchor has no step 2
    at::Tensor want = A(fx.load("step_x" + std::to_string(s)));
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
  MESSAGE("latent rel err = " << drawtest::rel_err(latent.cpu(), A(fx.load("latent_raw"))));
  CHECK(latent.cpu().equal(A(fx.load("latent_raw"))));

  // VAEDecode -> SaveImage on the pixel-space checkpoint, through the pipeline's own
  // conversion (o1_pixels): the bf16 vae_dtype detour, the identity decode, sd.py:540's
  // process_output, then SaveImage's truncate at compress_level 4 with the API-graph
  // tEXt chunk - the klein PNG family. The gate is the anchor file byte for byte.
  at::Tensor img = A(draw::o1_pixels(D(latent.cpu())));
  std::ifstream prompt_txt(drawtest::fixture_path("hidream_o1/png_prompt.txt"),
                           std::ios::binary);
  REQUIRE_MESSAGE(prompt_txt, "missing fixture hidream_o1/png_prompt.txt");
  std::string prompt_meta((std::istreambuf_iterator<char>(prompt_txt)),
                          std::istreambuf_iterator<char>());
  std::vector<uint8_t> png = draw::encode_png(
      drawtest::D(img), 4, /*truncate=*/true, {{"prompt", prompt_meta}});
  MESSAGE("png bytes " << png.size());
  const std::string anchor_path =
      meta.value("anchor_png", std::string("/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png"));
  std::ifstream anchor(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(anchor, "anchor PNG missing: " << anchor_path);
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

// ---------------------------------------------------------------------------
// Edit mode (i2i): the ref dual path. Fixtures from tools/align/dump_o1_i2i.py,
// anchor = anchors_o1/o1_i2i_int8_s7.{png,latent} (seed 7, ref = the t2i anchor PNG,
// official edit subgraph with ImageScaleToTotalPixels(lanczos, 4MP)).
// ---------------------------------------------------------------------------

TEST_CASE("the i2i spliced token ids match the reference build_ref_input_ids") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1_i2i/tokens.json");
  const draw::Qwen2Tokenizer tok(TOK_DIR);
  const std::vector<int32_t> got =
      draw::o1_tokenize_ref(tok, meta["pos_text"].get<std::string>(),
                            meta["vit_tokens"].get<int64_t>());
  at::Tensor want = A(i2i_fixture("cond.safetensors").load("input_ids")).to(at::kLong).flatten();
  REQUIRE(static_cast<int64_t>(got.size()) == want.numel());
  bool same = true;
  for (size_t i = 0; i < got.size(); i++) {
    if (got[i] != want[i].item<int32_t>()) {
      same = false;
      break;
    }
  }
  CHECK_MESSAGE(same, "spliced ids diverge (vstart@3 / pad block / vend / suffix)");
}

TEST_CASE("the i2i MRoPE position ids match the reference conditioning bitwise") {
  const I2iCond &c = i2i_cond();
  at::Tensor got = draw::o1_position_ids_ref(c.txt_len, c.vit_gh, c.vit_gw, 64, 64, 64, 64,
                                             c.position_ids.device());
  REQUIRE(got.sizes() == std::vector<int64_t>({3, 8369}));
  CHECK(got.equal(c.position_ids));
}

TEST_CASE("the edit-subgraph ref chain reproduces the model-boundary tensors bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1_i2i/tokens.json");
  draw::SafeFile &fx = i2i_fixture("cond.safetensors");
  at::Tensor ref_image =
      A(draw::load_png_rgb("/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_int8_s7.png"));
  draw::O1Ref ref = draw::o1_prepare_ref(D(ref_image), draw::kCUDA);

  // ImageScaleToTotalPixels(4MP) on the exactly-4MP anchor: the scale is the identity,
  // so floor32 lands back on 2048^2 - the target the anchor latent carries.
  CHECK_EQ(ref.target_w, 2048);
  CHECK_EQ(ref.target_h, 2048);
  CHECK_EQ(ref.vit_tokens, meta["vit_tokens"].get<int64_t>());
  CHECK_EQ(ref.ref_hp, 64);
  CHECK_EQ(ref.ref_wp, 64);

  // The conds' bf16 cast happened before the model boundary, so the fixture rows are
  // the fp32 chain's single rounding through bf16 - exactly what o1_prepare_ref keeps.
  at::Tensor patches_want = A(fx.load("ref_patches")).cuda();
  REQUIRE(ref.patches.sizes() == patches_want.sizes());
  CHECK(A(ref.patches).equal(patches_want));

  at::Tensor pv_want = A(fx.load("ref_pixel_values")).cuda().squeeze(0);
  REQUIRE(ref.pixel_values.sizes() == pv_want.sizes());
  CHECK(A(ref.pixel_values).equal(pv_want));
  at::Tensor grid_want = A(fx.load("ref_image_grid_thw")).to(at::kLong).reshape({-1, 3}).cuda();
  CHECK(A(ref.grid).equal(grid_want));
}

TEST_CASE("the o1 ref chain rejects a reference the 4MP identity form would rescale") {
  // ISTTP(lanczos, 4MP) only rides this chain as the identity: the true rescaled form is
  // unimplemented, and the scale math alone silently accepting a smaller ref would pin a
  // fake alignment - the guard must name the unsupported semantics instead.
  at::Tensor small = at::zeros({1, 512, 512, 3}, at::TensorOptions().dtype(at::kFloat));
  REQUIRE_THROWS_WITH(draw::o1_prepare_ref(D(small), draw::kCUDA),
                      "ideogram/lanczos semantics unimplemented: provide a 4MP (2048^2) reference "
                      "image or the identity form");
  // A reference already at 4MP rounds back to itself - any near-4MP shape is the
  // identity form and must pass the guard (2508x1672 is the toast's 4MP area fit).
  at::Tensor four_mp = at::zeros({1, 1672, 2508, 3}, at::TensorOptions().dtype(at::kFloat));
  draw::O1Ref ref = draw::o1_prepare_ref(D(four_mp), draw::kCUDA);
  CHECK_EQ(ref.target_w, 2496);
  CHECK_EQ(ref.target_h, 1664);
}

TEST_CASE("the O1 ViT tower matches ComfyUI's stage captures bitwise") {
  draw::SafeFile &fx = i2i_fixture("vit.safetensors");
  const I2iCond &c = i2i_cond();
  at::Tensor embeds = A(dit().vision_embeds(D(c.pixel_values), D(c.grid)));
  REQUIRE(embeds.sizes() == std::vector<int64_t>({144, 4096}));
  REQUIRE(drawtest::dtype_str(embeds.scalar_type()) == "BFloat16");
  // vit_merger_out is the hook on the reference merger's output (bf16 there, saved as
  // fp32): the fp32 view of the same bf16 bits. Stage bisection below the merger rides
  // the DRAW_O1_BISECT probes vs this same fixture's vit_patch_embed / vit_block{i}.
  CHECK(embeds.cpu().to(at::kFloat).equal(A(fx.load("vit_merger_out"))));
}

TEST_CASE("one i2i cold forward matches ComfyUI's step capture bitwise and fills the KV cache") {
  draw::SafeFile &fx = i2i_fixture("dit_steps.safetensors");
  const I2iCond &c = i2i_cond();
  at::Tensor x = A(fx.load("x0")).to(at::kBFloat16).cuda();
  at::Tensor t = A(fx.load("t0")).cuda();
  REQUIRE(x.sizes() == std::vector<int64_t>({1, 3, 2048, 2048}));

  draw::O1Cache cache;
  at::Tensor embeds = A(dit().vision_embeds(D(c.pixel_values), D(c.grid)));
  at::Tensor out =
      A(dit().forward(D(x), D(t), c.tokens, D(c.position_ids), c.ar_len, &cache,
                      D(c.ref_patches), D(embeds)));
  REQUIRE(out.sizes() == std::vector<int64_t>({1, 3, 2048, 2048}));
  REQUIRE(cache.valid);
  REQUIRE(cache.cache_len == c.ar_len);
  CHECK(out.cpu().to(at::kFloat).equal(A(fx.load("out0"))));

  draw::SafeFile &kv = i2i_fixture("kv.safetensors");
  int first_bad_layer = -1;
  const char *bad_side = "";
  for (int i = 0; i < 36 && first_bad_layer < 0; i++) {
    if (!A(cache.kv[static_cast<size_t>(i)].first).cpu().to(at::kFloat)
             .equal(A(kv.load("k" + std::to_string(i))))) {
      first_bad_layer = i;
      bad_side = "K";
    } else if (!A(cache.kv[static_cast<size_t>(i)].second).cpu().to(at::kFloat)
                       .equal(A(kv.load("v" + std::to_string(i))))) {
      first_bad_layer = i;
      bad_side = "V";
    }
  }
  if (first_bad_layer >= 0) {
    MESSAGE("i2i cache first diverges at layer " << first_bad_layer << " (" << bad_side << ")");
  }
  CHECK(first_bad_layer == -1);

  // Step 1 rides the cache: fresh Q rows only (tms + target + ref patch stream).
  at::Tensor x1 = A(fx.load("x1")).to(at::kBFloat16).cuda();
  at::Tensor t1 = A(fx.load("t1")).cuda();
  at::Tensor out1 =
      A(dit().forward(D(x1), D(t1), c.tokens, D(c.position_ids), c.ar_len, &cache,
                      D(c.ref_patches), D(A(dit().vision_embeds(D(c.pixel_values), D(c.grid))))));
  CHECK(out1.cpu().to(at::kFloat).equal(A(fx.load("out1"))));
}

TEST_CASE("the i2i 28-step LCM loop lands on the edit-mode anchor latent and PNG bitwise") {
  const nlohmann::json meta = drawtest::load_json("hidream_o1_i2i/tokens.json");
  const int steps = meta["steps"].get<int>();
  const int64_t size = meta["size"].get<int64_t>();
  const std::vector<double> sigmas = json_sigmas(meta);
  draw::SafeFile &fx = i2i_fixture("dit_steps.safetensors");
  const I2iCond &c = i2i_cond();
  at::Tensor noise = A(fx.load("noise")).cuda();
  // The fixture noise must be prepare_noise(seed 7) of this anchor's own target shape -
  // shape-independent statement (the 2-step anchor's t2i and i2i sizes differ, so the
  // old same-tensor cross-check only held for the full set).
  CHECK(noise.equal(A(draw::make_noise(7, draw::IntArrayRef(noise.sizes().data(), noise.sizes().size()))).cuda()));

  at::Tensor image_embeds = A(dit().vision_embeds(D(c.pixel_values), D(c.grid)));
  draw::O1Cache cache;
  int calls = 0;
  std::vector<at::Tensor> step_x;
  const auto denoise = [&](const at::Tensor &x, double sigma) {
    calls++;
    step_x.push_back(x.cpu());
    at::Tensor ts = at::tensor({sigma}, x.options());
    at::Tensor t = ts.mul(1000.0);
    at::Tensor out = A(dit().forward(D(x.to(at::kBFloat16)), D(t), c.tokens,
                                     D(c.position_ids), c.ar_len, &cache, D(c.ref_patches),
                                     D(image_embeds)));
    return x - out.to(at::kFloat) * ts.view({1, 1, 1, 1});
  };
  at::Tensor latent = draw::sample_lcm(denoise, noise, sigmas, 7,
                                       meta["noise_scale"].get<double>(),
                                       meta["clip_std"].get<double>(), at::Device(at::kCUDA));
  REQUIRE(calls == steps);
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 3, size, size}));

  int first_bad = -1;
  double first_err = 0.0;
  for (const int s : std::vector<int>{0, 1, 2, steps - 1}) {
    if (s >= steps) continue;  // the 2-step anchor has no step 2
    at::Tensor want = A(fx.load("step_x" + std::to_string(s)));
    if (!step_x[static_cast<size_t>(s)].equal(want)) {
      if (first_bad < 0) {
        first_bad = s;
        first_err = drawtest::rel_err(step_x[static_cast<size_t>(s)], want);
      }
    }
  }
  if (first_bad >= 0) {
    MESSAGE("i2i loop state first diverges at step " << first_bad << ", rel err " << first_err);
  }
  CHECK(first_bad == -1);
  MESSAGE("i2i latent rel err = " << drawtest::rel_err(latent.cpu(), A(fx.load("latent_raw"))));
  CHECK(latent.cpu().equal(A(fx.load("latent_raw"))));

  // SaveImage's bytes for the edit-mode anchor (md5 0f62ee6aabe92f4e07f112f5f6f5791d):
  // the same pixel decode + PNG encode as t2i, gated on the anchor file byte for byte.
  at::Tensor img = A(draw::o1_pixels(D(latent.cpu())));
  std::ifstream prompt_txt(drawtest::fixture_path("hidream_o1_i2i/png_prompt.txt"),
                           std::ios::binary);
  REQUIRE_MESSAGE(prompt_txt, "missing fixture hidream_o1_i2i/png_prompt.txt");
  std::string prompt_meta((std::istreambuf_iterator<char>(prompt_txt)),
                          std::istreambuf_iterator<char>());
  std::vector<uint8_t> png = draw::encode_png(
      drawtest::D(img), 4, /*truncate=*/true, {{"prompt", prompt_meta}});
  MESSAGE("png bytes " << png.size());
  const std::string anchor_path =
      meta.value("anchor_png", std::string("/home/yliu/repos/ComfyUI-ref/anchors_o1/o1_i2i_int8_s7.png"));
  std::ifstream anchor(anchor_path, std::ios::binary);
  REQUIRE_MESSAGE(anchor, "anchor PNG missing: " << anchor_path);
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
  MESSAGE("png first divergence at " << png_bad << " of " << want_png.size());
  CHECK(png_bad == want_png.size());
}
