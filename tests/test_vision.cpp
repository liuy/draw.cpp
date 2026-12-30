// The img2img vision tower against ComfyUI's dumped outputs (tools/align/dump_vision.py,
// grey1024 workflow): preprocessing bitwise, tower outputs at the fp32/bf16-weight
// promotion tolerance. The reference computes in fp32 after the float32 image cast, so
// the residual against our fp32 ATen chain is the bf16 weight rounding, ~1e-2 rel.
#include <fstream>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;
#include <ATen/cuda/CUDAContext.h>
#include "vision.h"
#include "copy.h"
#include "safetensors.h"

namespace {
const char *TE_PATH = "/home/yliu/apps/ComfyUI/models/text_encoders/qwen3vl_8b_int8_convrot.safetensors";
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }
}  // namespace

TEST_CASE("the vision tower matches ComfyUI on the grey1024 reference") {
  const std::string large = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_vision.py)");
  draw::SafeFile f(large);
  at::Tensor image_vl = A(f.load("image_vl"));          // (1024,1024,3) fp32 0-1
  at::Tensor patches_flat = A(f.load("patches_flat"));  // (4096, 1536) fp32
  at::Tensor merged_want = A(f.load("merged"));         // (1024, 4096) fp32
  const auto grid_want = drawtest::json_ints(drawtest::load_json("vision_meta.json")["grid"]);

  draw::VisionConfig cfg;
  REQUIRE_EQ(cfg.hidden, 1152);
  draw::SafeFile weights(TE_PATH);
  draw::Qwen3VLVisionModel vision(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  // Preprocessing bitwise against process_qwen2vl_images.
  auto pr = draw::vision_preprocess(D(image_vl.unsqueeze(0).cpu()), cfg);
  const at::Tensor patches = A(pr.first), grid = A(pr.second);
  CHECK(sizes(patches) == sizes(patches_flat));
  CHECK(at::equal(patches, patches_flat));
  // qwen_vl.py:58-60: the grid is (n_images, 3) with row (t, h, w); meta stores the values.
  CHECK(sizes(grid) == std::vector<int64_t>({1, 3}));
  auto grid_flat = grid.flatten().cpu();
  for (size_t i = 0; i < grid_want.size(); i++) {
    CHECK_EQ(grid_flat[i].item<int64_t>(), grid_want[i]);
  }

  auto out = vision.forward(D(patches.to(at::kCUDA)), D(grid.to(at::kCUDA)));
  REQUIRE(sizes(out.merged) == sizes(merged_want));
  const double merged_rel = drawtest::rel_err(A(out.merged).cpu(), merged_want, 1e-6);
  MESSAGE("merged rel err = " << merged_rel);
  // Round 9 (#1352): three call-form fixes make the tower bitwise - the mergers use the
  // reference's erf gelu (F.gelu default, not tanh) and inv_freq is computed on the CPU
  // like qwen35.py:486-492's module-init arange (CUDA pow rounds the last ulp
  // differently, and the error amplifies through the rope table into every block).
  CHECK(merged_rel == 0.0);
  REQUIRE_EQ(out.deepstack.size(), static_cast<size_t>(3));
  for (int i = 0; i < 3; i++) {
    at::Tensor want = A(f.load("deepstack_" + std::to_string(i)));
    REQUIRE(sizes(A(out.deepstack[static_cast<size_t>(i)])) == sizes(want));
    const double rel = drawtest::rel_err(A(out.deepstack[static_cast<size_t>(i)]).cpu(), want, 1e-6);
    MESSAGE("deepstack " << i << " rel err = " << rel);
    CHECK(rel == 0.0);
  }
}
