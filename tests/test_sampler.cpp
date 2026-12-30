// Step 6: the sigma schedule, the noise RNG, the cfg rule and the Euler step.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "qwen_latent.h"
#include "draw_core/sampler.h"
#include "qwen_dit.h"
#include "safetensors.h"

namespace {

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

const char *DIT_PATH = "/home/yliu/apps/ComfyUI/models/diffusion_models/"
                        "qwen_image_2.1_int8_convrot.safetensors";

}  // namespace

TEST_CASE("simple_sigmas reproduces the 26 captured sigmas bit for bit") {
  auto gt = drawtest::load_json("ground_truth.json");
  std::vector<double> want;
  for (const auto &v : gt["sigmas_25"]) want.push_back(v.get<double>());
  REQUIRE(want.size() == 26);

  const std::vector<double> got = draw::simple_sigmas(0.69, 25);
  REQUIRE(got.size() == 26);
  for (size_t i = 0; i < want.size(); i++) {
    INFO("sigma[" << i << "]");
    // Bit for bit: the reference table is float32 and so is this one.
    CHECK_EQ(got[i], want[i]);
  }
  CHECK_EQ(got.front(), 1.0);
  CHECK_EQ(got.back(), 0.0);
  CHECK(std::is_sorted(got.rbegin(), got.rend()));
}

TEST_CASE("the schedule stays monotonic for other step counts") {
  for (int steps : {1, 2, 4, 30, 50}) {
    const std::vector<double> s = draw::simple_sigmas(0.69, steps);
    INFO("steps=" << steps);
    REQUIRE(s.size() == static_cast<size_t>(steps) + 1);
    CHECK_EQ(s.front(), 1.0);
    CHECK_EQ(s.back(), 0.0);
    CHECK(std::is_sorted(s.rbegin(), s.rend()));
  }
  CHECK_THROWS_AS((draw::simple_sigmas(0.69, 0)), std::runtime_error);
}

TEST_CASE("make_noise matches ComfyUI's prepare_noise bit for bit") {
  auto gt = drawtest::load_json("ground_truth.json");
  std::vector<double> want;
  for (const auto &v : gt["noise_head8"]) want.push_back(v.get<double>());

  at::Tensor n = A(draw::make_noise(42, {1, 64, 64, 64}));
  CHECK(sizes(n) == std::vector<int64_t>({1, 64, 64, 64}));
  CHECK_EQ(drawtest::dtype_str(n.scalar_type()), drawtest::dtype_str(at::kFloat));
  at::Tensor head = n.flatten().slice(0, 0, 8).to(at::kDouble);
  for (int i = 0; i < 8; i++) CHECK_EQ(head[i].item<double>(), want[i]);
  CHECK(std::abs(n.mean().item<double>() - gt["noise_mean"].get<double>()) < 1e-9);

  // The seed is re-set on every call, so the same seed gives the same noise.
  CHECK(at::equal(n, A(draw::make_noise(42, {1, 64, 64, 64}))));
  CHECK_FALSE(at::equal(n, A(draw::make_noise(43, {1, 64, 64, 64}))));
}

TEST_CASE("isclose_one matches math.isclose(cfg, 1.0)") {
  CHECK(draw::isclose_one(1.0));
  CHECK(draw::isclose_one(1.0 + 1e-12));
  CHECK(draw::isclose_one(1.0 - 1e-12));
  CHECK_FALSE(draw::isclose_one(1.0000001));
  CHECK_FALSE(draw::isclose_one(2.5));
  CHECK_FALSE(draw::isclose_one(0.0));
}

TEST_CASE("the Euler step matches k_diffusion's update") {
  const std::vector<double> sigmas = draw::simple_sigmas(0.69, 25);
  at::Tensor noise = A(draw::make_noise(7, {1, 64, 8, 8}));

  // A model that predicts the noise itself (out = x/sigma) denoises to zero, so the step
  // must land exactly on x scaled to the next sigma.
  int calls = 0;
  std::function<at::Tensor(const at::Tensor &, double, const at::Tensor &)> noise_predictor = [&](const at::Tensor &x, double sigma, const at::Tensor &) {
    calls++;
    return x - (x.to(at::kFloat) / sigma) * sigma;  // CONST.calculate_denoised
  };
  at::Tensor one_step = draw::sample(noise_predictor, {}, {}, noise,
                                     {sigmas[0], sigmas[1]}, 2.5);
  CHECK(sizes(one_step) == sizes(noise));
  CHECK_EQ(calls, 2);  // one step, both conditioning branches at cfg 2.5
  CHECK(drawtest::rel_err(one_step, noise * (sigmas[1] / sigmas[0]), 1e-6) <= 1e-6);

  // A model that outputs nothing leaves x untouched: denoised == x, so d == 0.
  std::function<at::Tensor(const at::Tensor &, double, const at::Tensor &)> zero_out = [&](const at::Tensor &x, double sigma, const at::Tensor &) {
    return x - at::zeros_like(x) * sigma;
  };
  at::Tensor still = draw::sample(zero_out, {}, {}, noise, sigmas, 2.5);
  CHECK(drawtest::max_abs(still, noise) == 0.0);
}

TEST_CASE("cfg combines the two denoised predictions, and cfg 1.0 skips the negative") {
  const std::vector<double> sigmas = {1.0, 0.5};
  at::Tensor noise = at::ones({1, 1, 2, 2});

  // The callback returns a denoised of x - target*sigma, so at sigma 1.0 the conditional
  // branch denoises to 0.75 and the unconditional to 0.25. cfg 2.5 combines them as
  // 0.25 + (0.75 - 0.25) * 2.5 = 1.5, and the Euler step gives 1 + (1 - 1.5)/1 * (0.5-1).
  int pos_calls = 0, neg_calls = 0;
  std::function<at::Tensor(const at::Tensor &, double, const at::Tensor &)> fn = [&](const at::Tensor &x, double sigma, const at::Tensor &ctx) {
    const bool is_pos = ctx.defined() && ctx.flatten()[0].item<double>() > 0.5;
    const double target = is_pos ? 0.25 : 0.75;
    if (is_pos) pos_calls++; else neg_calls++;
    return x - at::full_like(x, target) * sigma;
  };
  at::Tensor pos_ctx = at::ones({1, 1, 1});
  at::Tensor neg_ctx = at::zeros({1, 1, 1});
  at::Tensor out = draw::sample(fn, pos_ctx, neg_ctx, noise, sigmas, 2.5);
  CHECK_EQ(pos_calls, 1);
  CHECK_EQ(neg_calls, 1);
  const double den = 0.25 + (0.75 - 0.25) * 2.5;
  CHECK(std::abs((out[0][0][0][0].item<double>()) - (1.0 + ((1.0 - den) / 1.0) * (0.5 - 1.0))) < 1e-5);

  // cfg 1.0 must run exactly one forward per step (samplers.py:610-613).
  pos_calls = neg_calls = 0;
  at::Tensor out1 = draw::sample(fn, pos_ctx, neg_ctx, noise, sigmas, 1.0);
  CHECK_EQ(pos_calls, 1);
  CHECK_EQ(neg_calls, 0);
  CHECK(std::abs((out1[0][0][0][0].item<double>()) - (1.0 + ((1.0 - 0.75) / 1.0) * (0.5 - 1.0))) < 1e-5);
  // and the result must equal the plain conditional path, not the combined one.
  CHECK_FALSE(at::allclose(out, out1));
}

TEST_CASE("the latent format normalizes and inverts exactly") {
  at::Tensor z = at::randn({1, 64, 8, 8}, at::kFloat);
  at::Tensor back = A(draw::QwenImage21Latent::process_out(draw::QwenImage21Latent::process_in(D(z))));
  CHECK(drawtest::rel_err(back, z, 1e-6) <= 1e-5);

  // The constants are per channel and match ComfyUI's first/last entries.
  at::Tensor mean = A(draw::QwenImage21Latent::mean(draw::kCPU, draw::DType::Float));
  at::Tensor sd = A(draw::QwenImage21Latent::std(draw::kCPU, draw::DType::Float));
  CHECK(sizes(mean) == std::vector<int64_t>({1, 64, 1, 1}));
  CHECK(sizes(sd) == std::vector<int64_t>({1, 64, 1, 1}));
  CHECK_EQ(mean[0][0][0][0].item<float>(), 0.5126f);
  CHECK_EQ(mean[0][63][0][0].item<float>(), 0.0304f);
  CHECK_EQ(sd[0][0][0][0].item<float>(), 3.2001f);
  CHECK_EQ(sd[0][63][0][0].item<float>(), 3.8161f);
  CHECK_EQ(sd.min().item<float>(), 2.8063f);
  CHECK_EQ(sd.max().item<float>(), 5.5614f);

  // An all-zero latent is left unshifted by the sampler (samplers.py:1223); process_in on
  // it would move the start point, which is why that branch exists.
  at::Tensor zero = at::zeros({1, 64, 8, 8}, at::kFloat);
  CHECK_EQ(torch::count_nonzero(zero).item<int64_t>(), 0);
  CHECK_NE(drawtest::max_abs(A(draw::QwenImage21Latent::process_in(D(zero))), zero), 0.0);
}

namespace {

// One real DiT-backed Euler step at 1024x1024 against ComfyUI's sampler output
// (dump_sample.py --steps 1). This is the shortest test that covers the whole
// noise -> context -> DiT -> cfg -> euler chain on the real weights.
// The context MUST come from the sample fixture itself: the TE forward is deterministic
// within a process but not across runs, and a re-encoded context flips bf16 rounding
// boundaries that a 32-block net amplifies past the kernel-noise budget.
at::Tensor one_real_step(const std::string &latent_path, int64_t seed, double cfg, int &calls) {
  std::ifstream probe(latent_path);
  REQUIRE_MESSAGE(probe, "missing fixture: " << latent_path << " (run tools/align/dump_sample.py)");
  draw::SafeFile sf(latent_path);
  at::Tensor ctx_pos = A(sf.load("context_pos"));
  at::Tensor ctx_neg = A(sf.load("context_neg"));

  draw::SafeFile weights(DIT_PATH);
  draw::DiTConfig cfg_dit;
  draw::DiT dit(cfg_dit, drawtest::Dev(at::Device(at::kCUDA)), weights);

  at::Tensor noise = A(draw::make_noise(seed, {1, 64, 64, 64}));
  const std::vector<double> sigmas = draw::simple_sigmas(0.69, 1);
  REQUIRE_EQ(sigmas.size(), 2);

  std::function<at::Tensor(const at::Tensor &, double, const at::Tensor &)> denoise = [&](const at::Tensor &x, double sigma, const at::Tensor &context) {
    calls++;
    at::Tensor t = at::tensor({sigma}, x.options());
    at::Tensor out = A(dit.forward(D(x.to(at::kBFloat16).to(at::kCUDA)), D(t.to(at::kCUDA)),
                                   D(context.to(at::kCUDA))));
    // CONST.calculate_denoised on the fp32 x, exactly the way the plan's D1 spells it.
    return x - out.to(at::kFloat).cpu() * sigma;
  };
  // sample() works in the raw sampling space, so this comes back without the
  // process_latent_out denormalization — the fixture's "latent_raw" key is the same space
  // (dump_sample.py recovers it with the exact inverse). Comparing here keeps the budget
  // 1:1 with the sampling chain; the denormalized latent would amplify through the
  // per-channel std.
  at::Tensor final_latent = draw::sample(denoise, ctx_pos, ctx_neg, noise, sigmas, cfg);
  return final_latent;
}

}  // namespace

TEST_CASE("one real Euler step at 1024x1024 matches ComfyUI's latent") {
  const std::string path = drawtest::fixture_dir() + "/large/s1_latent.safetensors";
  at::Tensor want = A(draw::SafeFile(path).load("latent_raw"));

  int calls = 0;
  at::Tensor got = one_real_step(path, 42, 2.5, calls);
  CHECK_EQ(calls, 2);  // cfg 2.5: both conditioning branches, one step
  REQUIRE(sizes(got) == sizes(want));
  const double err = drawtest::rel_err(got, want, 1e-6);
  MESSAGE("1-step latent rel err = " << err);
  // 0.15, not the DiT's 5e-2: the denoised signal at sigma=1 is noise - out, so the
  // branch-level GEMM/rounding diff is measured against a smaller denominator, and cfg 2.5
  // extrapolates (c - u) another 1 + cfg times. Measured physics for this chain is ~0.11
  // (ComfyUI's own CPU-vs-GPU reference moves 0.62 at DiT level); any real bug — a wrong
  // rope sign, an untruncated K/V segment, an inverted cfg — lands at O(1) and goes red.
  CHECK(err <= 0.15);
}

TEST_CASE("cfg 1.0 runs one forward per step and matches ComfyUI's single-branch latent") {
  const std::string path = drawtest::fixture_dir() + "/large/s1cfg1_latent.safetensors";
  at::Tensor want = A(draw::SafeFile(path).load("latent_raw"));

  int calls = 0;
  at::Tensor got = one_real_step(path, 42, 1.0, calls);
  CHECK_EQ(calls, 1);  // the whole point: the negative branch never runs
  REQUIRE(sizes(got) == sizes(want));
  const double err = drawtest::rel_err(got, want, 1e-6);
  MESSAGE("1-step cfg1.0 latent rel err = " << err);
  // Same calibration as the cfg 2.5 case: no extrapolation here, but the denoised
  // denominator shrinks below the out magnitude; measured ~0.107.
  CHECK(err <= 0.15);
}
