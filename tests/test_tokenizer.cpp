// Step 2: the Qwen2 BPE tokenizer, checked id-by-id against the ids ComfyUI's own
// QwenImage21Tokenizer produces (tests/fixtures/tokens.json).

#include <algorithm>
#include <string>
#include <vector>

#include "text_encode.h"
#include "tokenizer.h"
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

const char *kTokenizerDir = "/home/yliu/apps/ComfyUI/comfy/text_encoders/qwen25_tokenizer";

std::vector<int64_t> to_ints(const std::vector<int32_t> &ids) {
  return std::vector<int64_t>(ids.begin(), ids.end());
}

std::vector<int64_t> want_ids(const nlohmann::json &j) {
  std::vector<int64_t> out;
  for (const auto &v : j) out.push_back(v.get<int64_t>());
  return out;
}

const draw::Qwen2Tokenizer &tokenizer() {
  static const draw::Qwen2Tokenizer tok(kTokenizerDir);
  return tok;
}

}  // namespace

TEST_CASE("the tokenizer directory loads") {
  const draw::Qwen2Tokenizer &tok = tokenizer();
  CHECK_EQ(tok.vocab_size(), 151643u);
  for (const char *s : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                        "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"}) {
    auto id = tok.added_token_id(s);
    REQUIRE_MESSAGE(id.has_value(), s << " is not an added token");
    CHECK(*id >= 151643);
    CHECK(*id <= 151668);
  }
  CHECK_EQ(tok.added_token_id("<|im_start|>").value(), draw::kImStart);
  CHECK_EQ(tok.added_token_id("<|im_end|>").value(), draw::kImEnd);
  CHECK_EQ(tok.added_token_id("<|image_pad|>").value(), draw::kImagePad);
  CHECK_FALSE(tok.added_token_id("hello").has_value());
  CHECK_FALSE(tok.added_token_id("").has_value());
}

TEST_CASE("the acceptance prompts match the captured ground truth id by id") {
  auto gt = drawtest::load_json("ground_truth.json");
  const draw::Qwen2Tokenizer &tok = tokenizer();

  auto pos = draw::tokenize_prompt(tok, "动漫风格猫女头像特写，fluffy 银白色猫耳，琥珀色大眼睛，银白色长发，温柔微笑，精致脸庞，纯白色背景，高质量动漫插画");
  auto neg = draw::tokenize_prompt(tok, "复杂背景，阴影，渐变，多个主体，文字，水印，低质量");

  CHECK_EQ(pos.size(), gt["positive"]["n"].get<size_t>());
  CHECK(to_ints(pos) == want_ids(gt["positive"]["ids"]));
  CHECK_EQ(neg.size(), gt["negative"]["n"].get<size_t>());
  CHECK(to_ints(neg) == want_ids(gt["negative"]["ids"]));
}

TEST_CASE("every edge-case sample matches ComfyUI's tokenizer exactly") {
  auto fixture = drawtest::load_json("tokens.json");
  const draw::Qwen2Tokenizer &tok = tokenizer();
  for (const auto &[name, ids] : fixture["samples"].items()) {
    // The fixture holds the ids of the templated text, which is what tokenize_prompt builds.
    std::string prompt;
    const std::string key = name;
    if (key == "empty") prompt = "";
    else if (key == "space") prompt = " ";
    else if (key == "spaces_only") prompt = "   ";
    else if (key == "english") prompt = "a cat wearing sunglasses, photo";
    else if (key == "contractions") prompt = "don't you see I'm late -- it's fine";
    else if (key == "numbers") prompt = "3.14159 and 1,000,000 items #7";
    else if (key == "tabs_crlf") prompt = "a\tb\r\nc\n\nd";
    else if (key == "trailing_spaces") prompt = "hello   world   ";
    else if (key == "emoji") prompt = "a red apple \U0001f34e\U0001f600 ok";
    else if (key == "cjk") prompt = "动漫风格猫女头像特写，纯白色背景";
    else if (key == "decomposed_nfc") prompt = "caf\u0065\u0301 na\u00efve re\u0301sume\u0301";
    else if (key == "precomposed") prompt = "caf\u00e9 na\u00efve r\u00e9sum\u00e9";
    else if (key == "special_literal") prompt = "text with <|im_start|> and <|endoftext|> inside";
    else if (key == "think_tags") prompt = "text with <think> and </think> inside";
    else if (key == "backslash_paren") prompt = "escaped \\(paren\\) here";
    else if (key == "control_chars") prompt = std::string("a\x01" "b\x0b" "c");
    else if (key == "long") { for (int i = 0; i < 20; i++) prompt += "a quick brown fox jumps over the lazy dog. "; }
    else if (key == "zero_width") prompt = "a\u200bb\u200bc";
    else if (key == "hangul_arabic") prompt = "안녕하세요 مرحبا بالعالم";
    else if (key == "single_char") prompt = "x";
    else FAIL("unknown sample " << key);

    INFO("sample: " << key);
    CHECK(to_ints(draw::tokenize_prompt(tok, prompt)) == want_ids(ids));
  }
}

TEST_CASE("decomposed and precomposed text tokenize identically (NFC)") {
  const draw::Qwen2Tokenizer &tok = tokenizer();
  CHECK(to_ints(tok.encode("caf\u0065\u0301 na\u00efve")) == to_ints(tok.encode("caf\u00e9 na\u00efve")));
}

TEST_CASE("the template is applied, and skipped when the prompt already opens a turn") {
  auto fixture = drawtest::load_json("tokens.json");
  CHECK_EQ(fixture["template"].get<std::string>(),
           "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
           "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n");

  CHECK_EQ(draw::t2i_text(""), "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                               "<|im_start|>user\n <|im_end|>\n<|im_start|>assistant\n");
  CHECK_EQ(draw::t2i_text("hi"), "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
                                 "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");
  // qwen3vl.py:176: thinking=false appends the empty think block.
  CHECK_EQ(draw::t2i_text("hi", false), draw::t2i_text("hi") + "<think>\n\n</think>\n\n");
  // qwen3vl.py:163: a prompt that opens its own turn bypasses the template entirely.
  CHECK_EQ(draw::t2i_text("<|im_start|>user\nraw<|im_end|>\n"), "<|im_start|>user\nraw<|im_end|>\n");

  const draw::Qwen2Tokenizer &tok = tokenizer();
  auto ids = tok.encode(draw::t2i_text("hi"));
  REQUIRE(ids.size() >= 4);
  CHECK_EQ(ids.front(), draw::kImStart);
  CHECK_EQ(ids[1], 8948);  // "system"
  CHECK_EQ(ids.back(), 198);
}

TEST_CASE("added tokens inside the text are matched literally, not BPE-split") {
  const draw::Qwen2Tokenizer &tok = tokenizer();
  auto ids = tok.encode("a<|im_start|>b");
  auto a = tok.encode("a");
  auto b = tok.encode("b");
  REQUIRE(ids.size() == a.size() + 1 + b.size());
  // If the marker were BPE-split there would be no 151644 anywhere in the sequence.
  CHECK_EQ(ids[a.size()], draw::kImStart);
  CHECK(std::vector<int32_t>(ids.begin(), ids.begin() + (std::ptrdiff_t)a.size()) == a);
  CHECK(std::vector<int32_t>(ids.begin() + (std::ptrdiff_t)(a.size() + 1), ids.end()) == b);
  CHECK_EQ(std::count(ids.begin(), ids.end(), draw::kImStart), 1);
}

TEST_CASE("invalid UTF-8 input is rejected") {
  const draw::Qwen2Tokenizer &tok = tokenizer();
  CHECK_THROWS_AS((tok.encode(std::string("a\xff\xfe" "b"))), std::runtime_error);
}
