// FLUX.3 Klein DiT against ComfyUI's per-step captures (tools/align/dump_flux3.py):
// each sampler forward's (x, t, context) and the model output must be bitwise equal,
// and the 16-step euler run must land on the anchor latent bitwise.
#include <cstdlib>
#include <fstream>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "flux3_dit.h"
#include "sampler.h"
#include "safetensors.h"

namespace {
const char *DIT_PATH =
    "/home/yliu/.gbot/plugins/data/draw/models/diffusion_models/"
    "flux3-image-klein-int8-convrot.safetensors";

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
  static draw::Flux3DiT model(draw::Flux3Config{}, at::Device(at::kCUDA), wf);
  return model;
}
}  // namespace

TEST_CASE("one flux3 DiT forward matches ComfyUI's capture bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  REQUIRE(sigmas.size() == 17);
  draw::SafeFile &fx = fixture();
  at::Tensor ctx = fx.load("ctx0").cuda();
  REQUIRE(drawtest::dtype_str(ctx.scalar_type()) == "BFloat16");
  REQUIRE(ctx.sizes() == std::vector<int64_t>({1, 80, 20480}));

  // The first and the last sampler forward; every intermediate step shares the code path.
  for (const std::string step : {"0", "15"}) {
    at::Tensor x = fx.load("x" + step).to(at::kBFloat16).cuda();
    at::Tensor t = fx.load("t" + step).cuda();
    REQUIRE(x.sizes() == std::vector<int64_t>({1, 128, 64, 64}));
    REQUIRE(drawtest::dtype_str(t.scalar_type()) == "Float");
    at::Tensor out = dit().forward(x, t, ctx, sigmas);
    REQUIRE(out.sizes() == std::vector<int64_t>({1, 128, 64, 64}));
    // The fixture holds the fp32 copy of the reference's bf16 output; the cast back is
    // exact, so bitwise equality is the gate.
    const double e = drawtest::rel_err(out.cpu().to(at::kFloat), fx.load("out" + step));
    MESSAGE("step " << step << " rel err = " << e);
    CHECK(out.cpu().to(at::kFloat).equal(fx.load("out" + step)));
  }
}

TEST_CASE("16 euler steps from the fixture noise reproduce the clean latent bitwise") {
  const nlohmann::json meta = drawtest::load_json("flux3/tokens.json");
  const std::vector<double> sigmas = json_sigmas(meta);
  draw::SafeFile &fx = fixture();
  at::Tensor noise = fx.load("noise").cuda();
  at::Tensor ctx = fx.load("ctx0").cuda();

  int calls = 0;
  std::vector<at::Tensor> step_inputs;
  const draw::DenoiseFn denoise = [&](const at::Tensor &x, double sigma,
                                      const at::Tensor &c) {
    calls++;
    step_inputs.push_back(x.to(at::kBFloat16).cpu());
    at::Tensor t = at::tensor({sigma}, x.options());
    at::Tensor out = dit().forward(x.to(at::kBFloat16), t, c, sigmas);
    // CONST.calculate_denoised, exactly what the production denoise closure folds in.
    return x - out.to(at::kFloat) * sigma;
  };
  // cfg = 1.0: the single-forward path, one DiT call per step.
  at::Tensor latent = draw::sample(denoise, ctx, ctx, noise, sigmas, 1.0);
  REQUIRE(calls == 16);
  REQUIRE(drawtest::dtype_str(latent.scalar_type()) == "Float");
  // The loop's evolved state feeds the next forward: each step's input must be bitwise
  // the reference's (x_i is the fp32 copy of the reference's bf16 diffusion input).
  int first_bad = -1;
  double first_err = 0.0;
  for (int i = 0; i < 16; i++) {
    at::Tensor want = fx.load("x" + std::to_string(i));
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
  const double e = drawtest::rel_err(latent.cpu(), fx.load("latent_raw"));
  MESSAGE("latent rel err = " << e);
  CHECK(latent.cpu().equal(fx.load("latent_raw")));
}
