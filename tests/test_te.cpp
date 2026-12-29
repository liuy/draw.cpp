// Step 8: the Qwen3-VL-8B decoder stack against ComfyUI's TE (tools/align/dump_te.py).
// The TE runs fp32 end to end, so the budget is the fp32 reduction-order 1e-3.
#include <cmath>
#include <fstream>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "te.h"
#include "safetensors.h"

namespace {

const char *TE_PATH = "/home/yliu/apps/ComfyUI/models/text_encoders/"
                        "qwen3vl_8b_int8_convrot.safetensors";

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }

std::vector<int32_t> ids_from(const nlohmann::json &j) {
  std::vector<int32_t> out;
  for (const auto &v : j["ids"]) out.push_back(v.get<int32_t>());
  return out;
}

}  // namespace

TEST_CASE("the normal-branch rope tables have the documented shapes") {
  draw::TEConfig cfg;
  auto [cos, sin, neg_sin] = draw::te_freqs_cis(52, at::kCPU, cfg);
  CHECK(sizes(cos) == std::vector<int64_t>({1, 1, 52, 128}));
  CHECK(sizes(sin) == std::vector<int64_t>({1, 1, 52, 64}));
  CHECK(sizes(neg_sin) == std::vector<int64_t>({1, 1, 52, 64}));
  // freq 0 at position 0: cos = 1, sin = 0; position 1 at freq 0 is cos(1)/sin(1)
  // (inv_freq[0] = theta**0 = 1, so the angular frequency is the position itself).
  CHECK(std::abs(cos[0][0][0][0].item<double>() - 1.0) < 1e-6);
  CHECK(std::abs(cos[0][0][1][0].item<double>() - std::cos(1.0)) < 1e-6);
  CHECK(std::abs(sin[0][0][1][0].item<double>() - std::sin(1.0)) < 1e-6);
  CHECK(std::abs(neg_sin[0][0][1][0].item<double>() + std::sin(1.0)) < 1e-6);
  // theta 5e6: cos(1, freq 1) = cos(5e6**(-2/128)).
  const double want = std::cos(std::pow(5e6, -2.0 / 128.0));
  CHECK(std::abs(cos[0][0][1][1].item<double>() - want) < 1e-6);
  // neg_sin is exactly -sin of the second half (the split-half convention).
  CHECK(at::equal(neg_sin, -sin));
}

TEST_CASE("contexts and pre-layer tensors match ComfyUI's TE") {
  auto gt = drawtest::load_json("ground_truth.json");
  const std::string fixture = drawtest::fixture_dir() + "/large/te.safetensors";
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture << " (run tools/align/dump_te.py)");
  draw::SafeFile fx(fixture);
  draw::SafeFile wf(TE_PATH);

  draw::TEConfig cfg;
  draw::Qwen3VL8B te(cfg, drawtest::Dev(at::Device(at::kCUDA)), wf);

  const std::vector<int32_t> pos_ids = ids_from(gt["positive"]);
  const std::vector<int32_t> neg_ids = ids_from(gt["negative"]);
  REQUIRE_EQ(pos_ids.size(), static_cast<size_t>(gt["positive"]["n"].get<int>()));
  REQUIRE_EQ(neg_ids.size(), static_cast<size_t>(gt["negative"]["n"].get<int>()));

  // encode_pair (the production path: one weight materialization for both
  // prompts, side-stream upload) must stay bitwise against the same fixtures.
  auto [pos, neg] = te.encode_pair(pos_ids, neg_ids, {0, 18, 35}, {});
  REQUIRE(sizes(A(pos.hidden)) == std::vector<int64_t>({1, 66, 4096}));

  at::Tensor ctx_pos = A(draw::te_slice_context(pos.hidden, pos_ids));
  at::Tensor ctx_neg = A(draw::te_slice_context(neg.hidden, neg_ids));
  REQUIRE(sizes(ctx_pos) == std::vector<int64_t>({1, 52, 4096}));
  REQUIRE(sizes(ctx_neg) == std::vector<int64_t>({1, 26, 4096}));

  const double e_pos = drawtest::rel_err(ctx_pos.cpu(), A(fx.load("context_pos")), 1e-6);
  const double e_neg = drawtest::rel_err(ctx_neg.cpu(), A(fx.load("context_neg")), 1e-6);
  MESSAGE("context_pos rel err = " << e_pos);
  MESSAGE("context_neg rel err = " << e_neg);
  // Round 9 (#1352): every op in the TE chain is bitwise-exact against ComfyUI once the
  // embedding keeps the reference's bf16 grain - the fp32 stream has no reduction-order
  // freedom left, so the contexts must be bitwise equal, not merely close.
  CHECK(e_pos == 0.0);
  CHECK(e_neg == 0.0);

  // The pre-layer inputs (llama.py appends at the top of the layer loop): (1, 3, 66, 4096).
  REQUIRE(sizes(A(pos.prelayers)) == std::vector<int64_t>({1, 3, 66, 4096}));
  const double e_pre = drawtest::rel_err(A(pos.prelayers.cpu()), A(fx.load("prelayer_pos")), 1e-6);
  MESSAGE("prelayer rel err = " << e_pre);
  CHECK(e_pre == 0.0);
}
