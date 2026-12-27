// Ported from ComfyUI comfy/text_encoders/qwen_image21.py + qwen3vl.py (GPL-3.0).
#include "text_encode.h"

namespace draw {

const char *const kT2ITemplate =
    "<|im_start|>system\n"
    "Comprehend and analyze the provided prompt.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n";

std::string t2i_text(const std::string &prompt, bool thinking) {
  // qwen3vl.py:164-165: an empty prompt would otherwise leave the user turn empty and shift
  // every position; a single space keeps the sequence length the model saw in training.
  std::string text = prompt;
  if (text.empty()) text = " ";
  // qwen3vl.py:163: a prompt that already opens a turn is taken verbatim, template and all.
  if (text.rfind("<|im_start|>", 0) == 0) return text;
  std::string out;
  out.reserve(std::string(kT2ITemplate).size() + text.size());
  const std::string tmpl = kT2ITemplate;
  const size_t at = tmpl.find("{}");
  out.append(tmpl, 0, at);
  out.append(text);
  out.append(tmpl, at + 2, std::string::npos);
  if (!thinking) out += "<think>\n\n</think>\n\n";
  return out;
}

namespace {

// sd1_clip.py:573-575: "\" (" and "\)" collapse to bare parens before tokenization.
std::string escape_important(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  for (size_t i = 0; i < text.size(); i++) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out += text[i + 1];
      i++;
      continue;
    }
    out += text[i];
  }
  return out;
}

}  // namespace

std::vector<int32_t> tokenize_prompt(const Qwen2Tokenizer &tok, const std::string &prompt) {
  return tok.encode(escape_important(t2i_text(prompt)));
}

std::vector<int32_t> tokenize_prompt_with_image(const Qwen2Tokenizer &tok,
                                                const std::string &prompt) {
  // qwen_image21.py:22-24: the first template slot gets "<image1>" plus the vision block,
  // no space between them; one reference image is the only supported form.
  std::string text = prompt;
  if (text.empty()) text = " ";
  if (text.rfind("<|im_start|>", 0) == 0) return tok.encode(escape_important(text));
  const std::string refs = "<image1>" + std::string(kVisionStartText) + kImagePadText +
                           kVisionEndText;
  std::string tmpl = kT2ITemplate;
  const size_t at = tmpl.find("{}");
  std::string out;
  out.reserve(tmpl.size() + refs.size() + text.size());
  out.append(tmpl, 0, at);
  out += refs;
  out += text;
  out.append(tmpl, at + 2, std::string::npos);
  return tok.encode(escape_important(out));
}

Flux3Prompt flux3_tokenize(const Qwen2Tokenizer &tok, const std::string &prompt) {
  // qwen3vl.py:169-190: a prompt that already opens a turn skips the template entirely,
  // and an empty prompt stays empty (prevent_empty_text defaults false here).
  std::string text = prompt;
  if (text.rfind("<|im_start|>", 0) != 0) {
    const char *tmpl = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n";
    const std::size_t at = std::string(tmpl).find("{}");
    std::string out;
    out.reserve(std::string(tmpl).size() + text.size());
    out.append(tmpl, 0, at);
    out += text;
    out.append(tmpl, at + 2, std::string::npos);
    text = std::move(out);
  }
  Flux3Prompt p;
  p.ids = tok.encode(escape_important(text));
  p.real_len = static_cast<int64_t>(p.ids.size());
  // flux.py:214: pad 151643 up to the next multiple of 80.
  const size_t pad = (80 - p.ids.size() % 80) % 80;
  p.ids.insert(p.ids.end(), pad, kEndOfText);
  return p;
}

at::Tensor flux3_context(const TEOutput &out) {
  return out.prelayers.movedim(1, 2).flatten(2);
}

}  // namespace draw
