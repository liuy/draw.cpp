// Step 5 e2e-level check: one full 32-block DiT forward against ComfyUI's dumped tensors
// (tools/align/dump_dit.py: 8x8 latent, sigma = 1.0, real TE context, reference forward
// on cuda:0 unless DRAW_ALIGN_DEVICE=cpu).
// The 5e-2 rel-err budget is the int8/bf16 GEMM reduction-order allowance from the plan's
// Test Design; a wrong rope sign, an unclipped K/V segment or a swapped modulation split
// moves the output by orders of magnitude more, so this one comparison gates the whole DiT.
#include <fstream>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "dit.h"
#include "safetensors.h"

namespace {

const char *DIT_PATH = "/home/yliu/apps/ComfyUI/models/diffusion_models/"
                        "qwen_image_2.1_int8_convrot.safetensors";

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("one DiT step on the GPU matches ComfyUI's reference forward") {
  const std::string large = drawtest::fixture_dir() + "/large/dit_step.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_dit.py)");

  draw::SafeFile f(large);
  at::Tensor x = f.load("x").to(at::kBFloat16);
  at::Tensor context = f.load("context").to(at::kBFloat16);
  at::Tensor t = f.load("timesteps").to(at::kFloat);
  at::Tensor want_out = f.load("out").to(at::kBFloat16);
  at::Tensor want_hidden = f.load("hidden").to(at::kBFloat16);

  draw::DiTConfig cfg;
  REQUIRE_EQ(cfg.layers, 32);
  REQUIRE_EQ(cfg.inner(), 4096);
  draw::SafeFile weights(DIT_PATH);
  draw::DiT dit(cfg, at::Device(at::kCUDA), weights);

  // block0_in is exactly what build_sequence produces (dump_dit.py patches it), so a
  // failure here localises to txt_in/img_in/pe before the 32 blocks run.
  at::Tensor xc = x.to(at::kCUDA), cc = context.to(at::kCUDA);
  auto seq = dit.build_sequence(xc, cc, {}, {});
  CHECK(drawtest::rel_err(seq.hidden.cpu(), want_hidden, 1e-6) <= 5e-2);

  at::Tensor out = dit.forward(xc, t.to(at::kCUDA), cc);
  REQUIRE(sizes(out) == drawtest::json_ints(drawtest::load_json("dit_meta.json")["out_shape"]));
  const double err = drawtest::rel_err(out.cpu(), want_out, 1e-6);
  MESSAGE("DiT single-step rel err = " << err);
  CHECK(err <= 5e-2);
}
