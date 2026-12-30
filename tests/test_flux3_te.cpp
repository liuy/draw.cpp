// FLUX.3 Klein TE: the Qwen3-VL-4B language-only stack against ComfyUI's Flux3TEModel
// (tools/align/dump_flux3.py). The TE runs fp32 end to end, so the gate is bitwise.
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
#include "safetensors.h"
#include "te.h"
#include "text_encode.h"

namespace {
const char *TE4B_PATH =
    "/home/yliu/.gbot/plugins/data/draw/models/text_encoders/qwen3vl_4b_int8_convrot.safetensors";
const char *TOK_DIR = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";
const char *FLUX3_FIXTURE = "flux3/tokens.json";
const char *TE_FIXTURE = "flux3/te.safetensors";

draw::TEConfig flux3_te_config() {
  // llama.py Qwen3VL_4BConfig: the 8B's attention geometry over a 2560-wide body.
  draw::TEConfig cfg;
  cfg.hidden = 2560;
  cfg.intermediate = 9728;
  cfg.key_prefix = "model.language_model.";
  return cfg;
}

std::vector<int32_t> json_ids(const nlohmann::json &j, const char *key) {
  std::vector<int32_t> out;
  for (const auto &v : j[key]) out.push_back(v.get<int32_t>());
  return out;
}

std::vector<int8_t> real_mask(int64_t real_len, size_t total) {
  std::vector<int8_t> m(total, 0);
  for (int64_t i = 0; i < real_len && i < static_cast<int64_t>(total); i++) m[static_cast<size_t>(i)] = 1;
  return m;
}
}  // namespace

TEST_CASE("the flux3 template tokenizes to the fixture ids bitwise") {
  const nlohmann::json meta = drawtest::load_json(FLUX3_FIXTURE);
  draw::Qwen2Tokenizer tok(TOK_DIR);
  const draw::Flux3Prompt pos = draw::flux3_tokenize(tok, meta["pos_text"].get<std::string>());
  const draw::Flux3Prompt neg = draw::flux3_tokenize(tok, meta["neg_text"].get<std::string>());
  const std::vector<int32_t> want_pos = json_ids(meta, "pos_tokens");
  const std::vector<int32_t> want_neg = json_ids(meta, "neg_tokens");
  REQUIRE(pos.ids == want_pos);
  REQUIRE(neg.ids == want_neg);
  REQUIRE(pos.real_len == meta["pos_real_len"].get<int64_t>());
  REQUIRE(neg.real_len == meta["neg_real_len"].get<int64_t>());
  // flux.py:214: the pad tail rounds the sequence up to a multiple of 80.
  CHECK(pos.ids.size() % 80 == 0);
  CHECK(neg.ids.size() % 80 == 0);
  for (size_t i = static_cast<size_t>(pos.real_len); i < pos.ids.size(); i++) {
    CHECK(pos.ids[i] == 151643);
  }
  for (size_t i = static_cast<size_t>(neg.real_len); i < neg.ids.size(); i++) {
    CHECK(neg.ids[i] == 151643);
  }
}

TEST_CASE("the flux3 TE contexts match ComfyUI bitwise") {
  const nlohmann::json meta = drawtest::load_json(FLUX3_FIXTURE);
  const std::string fixture = drawtest::fixture_path(TE_FIXTURE);
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture << " (run tools/align/dump_flux3.py)");
  draw::SafeFile fx(fixture);
  draw::SafeFile wf(TE4B_PATH);
  draw::Qwen3VL8B te(flux3_te_config(), drawtest::Dev(at::Device(at::kCUDA)), wf);

  draw::Qwen2Tokenizer tok(TOK_DIR);
  const draw::Flux3Prompt pos = draw::flux3_tokenize(tok, meta["pos_text"].get<std::string>());
  const draw::Flux3Prompt neg = draw::flux3_tokenize(tok, meta["neg_text"].get<std::string>());
  const std::vector<int8_t> pos_mask = real_mask(pos.real_len, pos.ids.size());
  const std::vector<int8_t> neg_mask = real_mask(neg.real_len, neg.ids.size());

  // The production path: one weight materialization for both prompts (encode_pair).
  const std::vector<int> taps = {4, 8, 12, 16, 20, 24, 28, 32};
  auto [pos_out, neg_out] = te.encode_pair(pos.ids, neg.ids, taps, taps, nullptr, nullptr,
                                           &pos_mask, &neg_mask);
  REQUIRE(pos_out.prelayers.defined());
  REQUIRE(neg_out.prelayers.defined());
  // llama.py stacks the tap INPUTS as (1, n_taps, S, hidden).
  REQUIRE(sizes(A(pos_out.prelayers)) ==
          std::vector<int64_t>({1, 8, static_cast<int64_t>(pos.ids.size()), 2560}));

  at::Tensor ctx_pos = A(draw::flux3_context(pos_out));
  at::Tensor ctx_neg = A(draw::flux3_context(neg_out));
  REQUIRE(sizes(ctx_pos) == std::vector<int64_t>({1, static_cast<int64_t>(pos.ids.size()), 20480}));
  const at::Tensor want_pos = A(fx.load("context_pos"));
  const at::Tensor want_neg = A(fx.load("context_neg"));
  REQUIRE(sizes(want_pos) == sizes(ctx_pos));
  REQUIRE(sizes(want_neg) == sizes(ctx_neg));
  // fp32 stream, no reduction-order freedom: bitwise equal, not merely close.
  const double e_pos = drawtest::rel_err(ctx_pos.cpu(), want_pos);
  const double e_neg = drawtest::rel_err(ctx_neg.cpu(), want_neg);
  MESSAGE("context_pos rel err = " << e_pos);
  MESSAGE("context_neg rel err = " << e_neg);
  CHECK(ctx_pos.cpu().equal(want_pos));
  CHECK(ctx_neg.cpu().equal(want_neg));
}
