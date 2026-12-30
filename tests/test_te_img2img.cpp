// The img2img TE path against ComfyUI's captured reference run (tools/align/dump_vision.py):
// the (3, S) interleaved-MRoPE tables, the vision rows spliced into the embedding stream,
// the deepstack injection after the first three decoder layers, and the context slice with
// its image slot. The TE is fp32, so the context budget is the reduction-order 1e-3.
#include <cmath>
#include <fstream>
#include <vector>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;
#include "te.h"
#include "text_encode.h"
#include "tokenizer.h"
#include "safetensors.h"

namespace {
const char *TE_PATH = "/home/yliu/apps/ComfyUI/models/text_encoders/"
                      "qwen3vl_8b_int8_convrot.safetensors";
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

nlohmann::json ref_prompts() {
  nlohmann::json wf = drawtest::load_json("workflow_reference.json");
  for (const auto &[id, node] : wf.items()) {
    if (node["class_type"] == "TextEncodeQwenImage21") return node["inputs"];
  }
  throw std::runtime_error("workflow_reference.json has no TextEncodeQwenImage21 node");
}

// The expanded span of the single <|image_pad|> placeholder.
std::pair<int64_t, int64_t> image_span(const std::vector<int32_t> &tokens) {
  for (size_t i = 0; i < tokens.size(); i++) {
    if (tokens[i] == draw::kImagePad) return {static_cast<int64_t>(i), 1};
  }
  throw std::runtime_error("no image pad token in the tokenized prompt");
}

draw::TEImageInput image_input(int64_t start, const at::Tensor &grid, const draw::SafeFile &fx) {
  (void)0;
  draw::TEImageInput in;
  in.start = start;
  in.merged = drawtest::D(fx.load("merged").to(drawtest::Dev(at::kCUDA)));
  for (int i = 0; i < 3; i++)
    in.deepstack.push_back(drawtest::D(
        fx.load("deepstack_" + std::to_string(i)).to(drawtest::Dev(at::kCUDA))));
  in.grid = drawtest::D(grid);
  return in;
}
}  // namespace

TEST_CASE("the interleaved-MRoPE branch replaces every third dim with H, then W") {
  draw::TEConfig cfg;
  // T axis advances 2 per token, H 3, W 5 - distinct values per axis.
  at::Tensor pos = at::stack({at::tensor({0, 2}, at::TensorOptions().dtype(at::kFloat)),
                              at::tensor({0, 3}, at::TensorOptions().dtype(at::kFloat)),
                              at::tensor({0, 5}, at::TensorOptions().dtype(at::kFloat))});
  auto [cos, sin, neg_sin] = draw::te_freqs_cis(pos, cfg);
  CHECK(sizes(cos) == std::vector<int64_t>({1, 2, 128}));
  CHECK(sizes(sin) == std::vector<int64_t>({1, 2, 64}));
  CHECK(sizes(neg_sin) == std::vector<int64_t>({1, 2, 64}));
  // dim d of the emb table is cos(position * inv_freq[d]) with inv_freq[d] =
  // theta**(-d/64); dims 0,3,..,57 stay T, 1,4,..,58 use H, 2,5,..,59 use W, 60..63 stay T.
  const auto inv = [&](double d) { return std::pow(cfg.rope_theta, -d / 64.0); };
  const auto want = [&](double p, double d) { return std::cos(p * inv(d)); };
  const double tok_t = 2.0, tok_h = 3.0, tok_w = 5.0;
  const at::Tensor c = cos.cpu();
  CHECK(std::abs(c[0][1][0].item<double>() - want(tok_t, 0)) < 1e-5);   // dim 0
  CHECK(std::abs(c[0][1][1].item<double>() - want(tok_h, 1)) < 1e-5);   // dim 1
  CHECK(std::abs(c[0][1][2].item<double>() - want(tok_w, 2)) < 1e-5);   // dim 2
  CHECK(std::abs(c[0][1][3].item<double>() - want(tok_t, 3)) < 1e-5);   // dim 3
  CHECK(std::abs(c[0][1][57].item<double>() - want(tok_t, 57)) < 1e-5);
  CHECK(std::abs(c[0][1][58].item<double>() - want(tok_h, 58)) < 1e-5);
  CHECK(std::abs(c[0][1][59].item<double>() - want(tok_w, 59)) < 1e-5);
  CHECK(std::abs(c[0][1][60].item<double>() - want(tok_t, 60)) < 1e-5);  // tail stays T
  CHECK(std::abs(c[0][1][63].item<double>() - want(tok_t, 63)) < 1e-5);
}

TEST_CASE("build_image_inputs reproduces the captured (3, 1070) run and the slot") {
  auto gt = ref_prompts();
  const auto meta = drawtest::load_json("vision_meta.json");
  const std::string fixture = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture << " (run tools/align/dump_vision.py)");
  draw::SafeFile fx(fixture);

  const std::string models = "/home/yliu/apps/ComfyUI";
  draw::Qwen2Tokenizer tok(models + "/comfy/text_encoders/qwen25_tokenizer");
  const auto neg_ids = draw::tokenize_prompt_with_image(tok, gt["negative_prompt"]);
  // The fixture captured the negative prompt's run (it encodes last): 47 raw tokens with
  // the pad expanded to the merged 1024.
  REQUIRE_EQ(neg_ids.size() - 1 + meta["merged_tokens"].get<int64_t>(), meta["seq"].get<int64_t>());
  auto [start, one] = image_span(neg_ids);

  at::Tensor grid = at::tensor(std::vector<int64_t>{1, 64, 64},
                               at::TensorOptions().dtype(at::kLong))
                        .unsqueeze(0);
  auto [position_ids, mask] = draw::te_image_inputs(
      meta["seq"].get<int64_t>(), start, meta["merged_tokens"].get<int64_t>(),
      drawtest::D(grid), draw::kCPU);
  REQUIRE(sizes(A(position_ids)) == std::vector<int64_t>({3, meta["seq"].get<int64_t>()}));
  at::Tensor want = drawtest::A(fx.load("position_ids"));
  MESSAGE("position_ids max abs diff = " << drawtest::max_abs(A(position_ids), want));
  CHECK(drawtest::max_abs(A(position_ids), want) == 0.0);
  // The mask covers exactly the merged span.
  CHECK(mask.sum().item<int64_t>() == meta["merged_tokens"].get<int64_t>());
  CHECK(mask[start].item<bool>());
  CHECK(!mask[start - 1].item<bool>());
  CHECK(!mask[start + meta["merged_tokens"].get<int64_t>()].item<bool>());
}

TEST_CASE("the image conditioning matches ComfyUI's TE") {
  auto gt = ref_prompts();
  const auto meta = drawtest::load_json("vision_meta.json");
  const std::string fixture = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture << " (run tools/align/dump_vision.py)");
  draw::SafeFile fx(fixture);

  draw::SafeFile wf(TE_PATH);
  draw::TEConfig cfg;
  draw::Qwen3VL8B te(cfg, drawtest::Dev(at::Device(at::kCUDA)), wf);
  const std::string models = "/home/yliu/apps/ComfyUI";
  draw::Qwen2Tokenizer tok(models + "/comfy/text_encoders/qwen25_tokenizer");
  const auto pos_ids = draw::tokenize_prompt_with_image(tok, gt["prompt"]);
  const auto neg_ids = draw::tokenize_prompt_with_image(tok, gt["negative_prompt"]);

  at::Tensor grid = at::tensor(std::vector<int64_t>{1, 64, 64},
                               at::TensorOptions().dtype(at::kLong))
                        .unsqueeze(0);
  auto in = image_input(image_span(pos_ids).first, grid, fx);
  auto neg_in = image_input(image_span(neg_ids).first, grid, fx);
  auto [pos, neg] = te.encode_pair(pos_ids, neg_ids, {}, {}, &in, &neg_in);

  const int64_t merged = meta["merged_tokens"].get<int64_t>();
  auto [ctx_pos, slots_pos] = draw::te_slice_context_with_images(
      pos.hidden, pos_ids, {{image_span(pos_ids).first, merged}});
  auto [ctx_neg, slots_neg] = draw::te_slice_context_with_images(
      neg.hidden, neg_ids, {{image_span(neg_ids).first, merged}});
  REQUIRE(sizes(A(ctx_pos)) == std::vector<int64_t>(meta["context_pos_shape"].begin(),
                                                    meta["context_pos_shape"].end()));
  REQUIRE(sizes(A(ctx_neg)) == std::vector<int64_t>(meta["context_neg_shape"].begin(),
                                                    meta["context_neg_shape"].end()));
  const double e_pos = drawtest::rel_err(A(ctx_pos.cpu()), A(fx.load("context_pos")), 1e-6);
  const double e_neg = drawtest::rel_err(A(ctx_neg.cpu()), A(fx.load("context_neg")), 1e-6);
  MESSAGE("context_pos rel err = " << e_pos);
  MESSAGE("context_neg rel err = " << e_neg);
  // Round 9 (#1352): with the reference's bf16-grained embedding and bitwise deepstack
  // features the fp32 TE chain is fully determined - bitwise, not merely 1e-3.
  CHECK(e_pos == 0.0);
  CHECK(e_neg == 0.0);
  // The single image lands at slot 8: 8 kept text tokens precede the vision span.
  REQUIRE_EQ(slots_pos.size(), static_cast<size_t>(1));
  CHECK_EQ(slots_pos[0], meta["image_slots"][0].get<int>());
  REQUIRE_EQ(slots_neg.size(), static_cast<size_t>(1));
  CHECK_EQ(slots_neg[0], meta["image_slots"][0].get<int>());
}
