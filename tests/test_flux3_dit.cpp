// FLUX.3 Klein DiT against ComfyUI's per-step captures (tools/align/dump_flux3.py):
// each sampler forward's (x, t, context) and the model output must be bitwise equal,
// and the 16-step euler run must land on the anchor latent bitwise. The base variant
// (flow_map=false) is gated the same way at 50 steps cfg 4.0 - one batch-2 forward per
// step, text states precomputed per conditioning.
#include <cstdlib>
#include <fstream>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

namespace {
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }
}  // namespace
#include "flux3_dit.h"
#include "draw_core/sampler.h"
#include "safetensors.h"

namespace {
const char *DIT_PATH =
    "/home/yliu/.gbot/plugins/data/draw/models/diffusion_models/"
    "flux3-image-klein-int8-convrot.safetensors";
const char *BASE_DIT_PATH =
    "/home/yliu/.gbot/plugins/data/draw/models/diffusion_models/"
    "flux3-image-klein-base-int8-convrot.safetensors";

std::vector<double> json_sigmas(const nlohmann::json &j) {
  std::vector<double> out;
  for (const auto &v : j["sigmas"]) out.push_back(v.get<double>());
  return out;
}

draw::SafeFile &fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3/dit_steps.safetensors"));
  return fx;
}

draw::Flux3DiT &dit() {
  static draw::SafeFile wf(DIT_PATH);
  static draw::Flux3DiT model(draw::Flux3Config{}, drawtest::Dev(at::Device(at::kCUDA)), wf);
  return model;
}

draw::SafeFile &base_fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3_base/dit_steps.safetensors"));
  return fx;
}

draw::SafeFile &base_te_fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3_base/te.safetensors"));
  return fx;
}

draw::SafeFile &i2i_fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3_base_i2i/dit_steps.safetensors"));
  return fx;
}

draw::SafeFile &i2i_ref_fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3_base_i2i/ref_chain.safetensors"));
  return fx;
}

draw::SafeFile &base_i2i_te_fixture() {
  static draw::SafeFile fx(drawtest::fixture_path("flux3_base_i2i/te.safetensors"));
  return fx;
}

draw::Flux3DiT &base_dit() {
  static draw::SafeFile wf(BASE_DIT_PATH);
  static draw::Flux3DiT model(draw::Flux3Config{}, drawtest::Dev(at::Device(at::kCUDA)), wf);
  return model;
}
}  // namespace

TEST_CASE("one flux3 DiT forward matches ComfyUI's capture bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  REQUIRE(sigmas.size() == static_cast<size_t>(steps) + 1);
  draw::SafeFile &fx = fixture();
  at::Tensor ctx = A(fx.load("ctx0")).cuda();
  REQUIRE(drawtest::dtype_str(ctx.scalar_type()) == "BFloat16");
  REQUIRE(ctx.sizes() == std::vector<int64_t>({1, 80, 20480}));

  // The first and the last sampler forward; every intermediate step shares the code path.
  for (const std::string step : std::vector<std::string>{"0", std::to_string(steps - 1)}) {
    at::Tensor x = A(fx.load("x" + step)).to(at::kBFloat16).cuda();
    at::Tensor t = A(fx.load("t" + step)).cuda();
    REQUIRE(x.sizes() == std::vector<int64_t>({1, 128, 64, 64}));
    REQUIRE(drawtest::dtype_str(t.scalar_type()) == "Float");
    at::Tensor out = A(dit().forward(D(x), D(t), D(ctx), sigmas));
    REQUIRE(sizes(out) == std::vector<int64_t>({1, 128, 64, 64}));
    // The fixture holds the fp32 copy of the reference's bf16 output; the cast back is
    // exact, so bitwise equality is the gate.
    const double e = drawtest::rel_err(out.cpu().to(at::kFloat), A(fx.load("out" + step)));
    MESSAGE("step " << step << " rel err = " << e);
    CHECK(out.cpu().to(at::kFloat).equal(A(fx.load("out" + step))));
  }
}

TEST_CASE("16 euler steps from the fixture noise reproduce the clean latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  draw::SafeFile &fx = fixture();
  at::Tensor noise = A(fx.load("noise")).cuda();
  at::Tensor ctx = A(fx.load("ctx0")).cuda();

  int calls = 0;
  std::vector<at::Tensor> step_inputs;
  const std::function<at::Tensor(const at::Tensor &, double, const at::Tensor &)> denoise = [&](const at::Tensor &x, double sigma,
                                      const at::Tensor &c) {
    calls++;
    step_inputs.push_back(x.to(at::kBFloat16).cpu());
    at::Tensor t = at::tensor({sigma}, x.options());
    at::Tensor out = A(dit().forward(D(x.to(at::kBFloat16)), D(t), D(c), sigmas));
    // CONST.calculate_denoised, exactly what the production denoise closure folds in.
    return x - out.to(at::kFloat) * sigma;
  };
  // cfg = 1.0: the single-forward path, one DiT call per step.
  at::Tensor latent = draw::sample(denoise, ctx, ctx, noise, sigmas, 1.0);
  REQUIRE(calls == steps);
  REQUIRE(drawtest::dtype_str(latent.scalar_type()) == "Float");
  // The loop's evolved state feeds the next forward: each step's input must be bitwise
  // the reference's (x_i is the fp32 copy of the reference's bf16 diffusion input).
  int first_bad = -1;
  double first_err = 0.0;
  for (int i = 0; i < steps; i++) {
    at::Tensor want = A(fx.load("x" + std::to_string(i)));
    if (!step_inputs[i].to(at::kFloat).equal(want)) {
      if (first_bad < 0) {
        first_bad = i;
        first_err = drawtest::rel_err(step_inputs[i].to(at::kFloat), want);
      }
    }
  }
  if (first_bad >= 0) {
    MESSAGE("loop state first diverges at step " << first_bad << ", rel err " << first_err);
  }
  CHECK(first_bad == -1);
  const double e = drawtest::rel_err(latent.cpu(), A(fx.load("latent_raw")));
  MESSAGE("latent rel err = " << e);
  CHECK(latent.cpu().equal(A(fx.load("latent_raw"))));
}

TEST_CASE("base preprocess_txt reproduces the reference's per-cond text states bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base/tokens.json");
  REQUIRE(meta.value("cfg", 0.0) == doctest::Approx(4.0));
  REQUIRE(meta["forwards_captured"].get<int>() == meta["steps"].get<int>());
  REQUIRE_FALSE(base_dit().flow_map());
  REQUIRE(base_te_fixture().has("context_pos"));
  at::Tensor ts_pos =
      A(base_dit().preprocess_txt(D(A(base_te_fixture().load("context_pos")).to(at::kBFloat16).cuda())));
  at::Tensor ts_neg =
      A(base_dit().preprocess_txt(D(A(base_te_fixture().load("context_neg")).to(at::kBFloat16).cuda())));
  // cond_cat stacked the per-cond states into the batch-2 forward input.
  at::Tensor ts2 = at::cat({ts_neg, ts_pos});
  REQUIRE(ts2.sizes() == std::vector<int64_t>({2, 80, 3072}));
  REQUIRE(drawtest::dtype_str(ts2.scalar_type()) == "BFloat16");
  at::Tensor want = A(base_fixture().load("txt_states0"));
  MESSAGE("txt_states pos rel err = "
          << drawtest::rel_err(ts_pos.cpu().to(at::kFloat), want.slice(0, 1, 2)));
  MESSAGE("txt_states neg rel err = "
          << drawtest::rel_err(ts_neg.cpu().to(at::kFloat), want.slice(0, 0, 1)));
  const double e = drawtest::rel_err(ts2.cpu().to(at::kFloat), want);
  MESSAGE("txt_states rel err = " << e);
  CHECK(ts2.cpu().to(at::kFloat).equal(want));
}

TEST_CASE("one base DiT forward matches the batched capture bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  REQUIRE(sigmas.size() == static_cast<size_t>(steps) + 1);
  draw::SafeFile &fx = base_fixture();
  at::Tensor ts = A(fx.load("txt_states0")).cuda();
  REQUIRE(ts.sizes() == std::vector<int64_t>({2, 80, 3072}));

  for (const std::string step : std::vector<std::string>{"0", "1", std::to_string(steps - 1)}) {
    at::Tensor x = A(fx.load("x" + step)).to(at::kBFloat16).cuda();
    at::Tensor t = A(fx.load("t" + step)).cuda();
    REQUIRE(x.sizes() == std::vector<int64_t>({2, 128, 64, 64}));
    at::Tensor out = A(base_dit().forward(D(x), D(t), draw::Tensor(), sigmas, std::vector<draw::Tensor>{}, D(ts)));
    REQUIRE(sizes(out) == std::vector<int64_t>({2, 128, 64, 64}));
    const double e = drawtest::rel_err(out.cpu().to(at::kFloat), A(fx.load("out" + step)));
    MESSAGE("base step " << step << " rel err = " << e);
    CHECK(out.cpu().to(at::kFloat).equal(A(fx.load("out" + step))));
  }
}

TEST_CASE("50 batched euler steps at cfg 4 reproduce the base anchor latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  draw::SafeFile &fx = base_fixture();
  at::Tensor noise = A(fx.load("noise")).cuda();
  at::Tensor ts_pos =
      A(base_dit().preprocess_txt(D(A(base_te_fixture().load("context_pos")).to(at::kBFloat16).cuda())));
  at::Tensor ts_neg =
      A(base_dit().preprocess_txt(D(A(base_te_fixture().load("context_neg")).to(at::kBFloat16).cuda())));

  int calls = 0;
  std::vector<at::Tensor> step_inputs;
  const std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor &, double)> denoise = [&](const at::Tensor &x, double sigma) {
    calls++;
    step_inputs.push_back(x.to(at::kBFloat16).cpu());
    at::Tensor x2 = at::cat({x, x});
    at::Tensor t2 = at::tensor({sigma, sigma}, x.options());
  at::Tensor out = A(base_dit().forward(D(x2.to(at::kBFloat16)), D(t2), draw::Tensor(),
                                        sigmas, std::vector<draw::Tensor>{},
                                        draw::cat({D(ts_neg), D(ts_pos)}),
                                        draw::Tensor(),
                                        std::vector<std::array<int64_t, 2>>{}));
  at::Tensor den2 = x2 - out.to(at::kFloat) * sigma;
  // The reference batch rows are uncond first (samplers.py:270); the pair is
  // (cond, uncond).
  return std::make_pair(den2.slice(0, 1, 2), den2.slice(0, 0, 1));
  };
  at::Tensor latent = draw::sample_batched(denoise, noise, sigmas, 4.0);
  REQUIRE(calls == steps);
  // The loop state is shared by both branches: each capture is one batch-2 input whose
  // rows are the same x twice.
  int first_bad = -1;
  double first_err = 0.0;
  for (int i = 0; i < steps; i++) {
    // Only the dumped steps carry captures (the dump keeps 0,1,49); the terminal-latent
    // gate pins every step in between - a diverged loop state cannot re-converge bitwise.
    if (!fx.has("x" + std::to_string(i))) continue;
    // The captures hold the batch-2 forward input; both rows are the same loop state.
    at::Tensor want = A(fx.load("x" + std::to_string(i))).slice(0, 0, 1);
    at::Tensor got = step_inputs[static_cast<size_t>(i)];
    if (got.sizes() != want.sizes() || !got.equal(want)) {
      if (first_bad < 0) {
        first_bad = i;
        first_err = drawtest::rel_err(got.to(at::kFloat), want);
      }
    }
  }
  if (first_bad >= 0) {
    MESSAGE("base loop state first diverges at step " << first_bad << ", rel err " << first_err);
  }
  CHECK(first_bad == -1);
  const double e = drawtest::rel_err(latent.cpu(), A(fx.load("latent_raw")));
  MESSAGE("base latent rel err = " << e);
  CHECK(latent.cpu().equal(A(fx.load("latent_raw"))));
}

TEST_CASE("base preprocess_ref reproduces the reference's ref states bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base_i2i/tokens.json");
  REQUIRE(meta.value("cfg", 0.0) == doctest::Approx(4.0));
  REQUIRE(meta["forwards_captured"].get<int>() == meta["steps"].get<int>());
  // The reference rides both rows of the batch-2 forward: the two cond entries carry the
  // same ref latent, and the ref early stream never sees the text, so cond_cat's rows
  // must be identical - the pipeline runs preprocess_ref once and repeats the row.
  REQUIRE(meta["ref_rows_identical"].get<bool>());
  REQUIRE_FALSE(base_dit().flow_map());
  at::Tensor ref_latent =
      A(i2i_ref_fixture().load("ref_latent_raw")).to(at::kBFloat16).cuda();
  REQUIRE(ref_latent.sizes() == std::vector<int64_t>({1, 128, 64, 64}));
  at::Tensor rs = A(base_dit().preprocess_ref({D(ref_latent)}));
  REQUIRE(rs.sizes() == std::vector<int64_t>({1, 4096, 3072}));
  REQUIRE(drawtest::dtype_str(rs.scalar_type()) == "BFloat16");
  at::Tensor want = A(i2i_fixture().load("ref_states0"));
  REQUIRE(want.sizes() == std::vector<int64_t>({2, 4096, 3072}));
  // Both rows of the capture carry the same ref states (cond_cat of two identical conds).
  const double er = drawtest::rel_err(want.slice(0, 0, 1), want.slice(0, 1, 2));
  MESSAGE("capture rows differ by rel err " << er);
  CHECK(want.slice(0, 0, 1).equal(want.slice(0, 1, 2)));
  const double e = drawtest::rel_err(rs.cpu().to(at::kFloat), want.slice(0, 0, 1));
  MESSAGE("ref_states rel err = " << e);
  CHECK(rs.cpu().to(at::kFloat).equal(want.slice(0, 0, 1)));
}

TEST_CASE("one base i2i DiT forward matches the batched capture bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base_i2i/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  REQUIRE(sigmas.size() == static_cast<size_t>(steps) + 1);
  draw::SafeFile &fx = i2i_fixture();
  at::Tensor ts = A(fx.load("txt_states0")).cuda();
  at::Tensor rs = A(fx.load("ref_states0")).cuda();
  REQUIRE(ts.sizes() == std::vector<int64_t>({2, 80, 3072}));
  REQUIRE(rs.sizes() == std::vector<int64_t>({2, 4096, 3072}));

  for (const std::string step : std::vector<std::string>{"0", std::to_string(steps - 1)}) {
    at::Tensor x = A(fx.load("x" + step)).to(at::kBFloat16).cuda();
    at::Tensor t = A(fx.load("t" + step)).cuda();
    REQUIRE(x.sizes() == std::vector<int64_t>({2, 128, 64, 64}));
    at::Tensor out = A(base_dit().forward(D(x), D(t), draw::Tensor(), sigmas, std::vector<draw::Tensor>{}, D(ts), D(rs), std::vector<std::array<int64_t, 2>>{{64, 64}}));
    REQUIRE(sizes(out) == std::vector<int64_t>({2, 128, 64, 64}));
    const double e = drawtest::rel_err(out.cpu().to(at::kFloat), A(fx.load("out" + step)));
    MESSAGE("base i2i step " << step << " rel err = " << e);
    CHECK(out.cpu().to(at::kFloat).equal(A(fx.load("out" + step))));
  }
}

TEST_CASE("50 batched euler i2i steps at cfg 4 reproduce the base i2i anchor latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3_base_i2i/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  const int steps = meta["steps"].get<int>();
  draw::SafeFile &fx = i2i_fixture();
  at::Tensor noise = A(fx.load("noise")).cuda();
  at::Tensor ts_pos =
      A(base_dit().preprocess_txt(D(A(base_i2i_te_fixture().load("context_pos")).to(at::kBFloat16).cuda())));
  at::Tensor ts_neg =
      A(base_dit().preprocess_txt(D(A(base_i2i_te_fixture().load("context_neg")).to(at::kBFloat16).cuda())));
  at::Tensor rs =
      A(base_dit().preprocess_ref({D(A(i2i_ref_fixture().load("ref_latent_raw")).to(at::kBFloat16).cuda())}));

  int calls = 0;
  std::vector<at::Tensor> step_inputs;
  const std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor &, double)> denoise = [&](const at::Tensor &x, double sigma) {
    calls++;
    step_inputs.push_back(x.to(at::kBFloat16).cpu());
    at::Tensor x2 = at::cat({x, x});
    at::Tensor t2 = at::tensor({sigma, sigma}, x.options());
    at::Tensor out = A(base_dit().forward(D(x2.to(at::kBFloat16)), D(t2), draw::Tensor(),
                                        sigmas, std::vector<draw::Tensor>{},
                                        draw::cat({D(ts_neg), D(ts_pos)}), draw::cat({D(rs), D(rs)}),
                                        std::vector<std::array<int64_t, 2>>{{64, 64}}));

    at::Tensor den2 = x2 - out.to(at::kFloat) * sigma;
    return std::make_pair(den2.slice(0, 1, 2), den2.slice(0, 0, 1));
  };
  at::Tensor latent = draw::sample_batched(denoise, noise, sigmas, 4.0);
  REQUIRE(calls == steps);
  int first_bad = -1;
  double first_err = 0.0;
  for (int i = 0; i < steps; i++) {
    if (!fx.has("x" + std::to_string(i))) continue;
    at::Tensor want = A(fx.load("x" + std::to_string(i))).slice(0, 0, 1);
    at::Tensor got = step_inputs[static_cast<size_t>(i)];
    if (got.sizes() != want.sizes() || !got.equal(want)) {
      if (first_bad < 0) {
        first_bad = i;
        first_err = drawtest::rel_err(got.to(at::kFloat), want);
      }
    }
  }
  if (first_bad >= 0) {
    MESSAGE("base i2i loop state first diverges at step " << first_bad << ", rel err " << first_err);
  }
  CHECK(first_bad == -1);
  const double e = drawtest::rel_err(latent.cpu(), A(fx.load("latent_raw")));
  MESSAGE("base i2i latent rel err = " << e);
  CHECK(latent.cpu().equal(A(fx.load("latent_raw"))));
}

TEST_CASE("sample_batched rejects the cfg~1 misuse its router forbids") {
  // comfy's cfg1 optimization (samplers.py:621) routes cfg~1 to the batch-1 path;
  // sample_batched is the batch-2 leg and must refuse that band (guard added after
  // the reviewer flagged the router/guard tolerance mismatch).
  const std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor &, double)> flat = [](const at::Tensor &x, double) {
    return std::make_pair(at::zeros_like(x), at::zeros_like(x));
  };
  REQUIRE_THROWS_AS(draw::sample_batched(flat, at::zeros({1, 1, 2, 2}),
                                          {1.0, 0.5, 0.0}, 1.0),
                    std::runtime_error);
  draw::sample_batched(flat, at::zeros({1, 1, 2, 2}), {1.0, 0.5, 0.0}, 1.000005);
}
