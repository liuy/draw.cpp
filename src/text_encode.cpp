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

std::vector<int32_t> tokenize_prompt(const Qwen2Tokenizer &tok, const std::string &prompt) {
  // sd1_clip.py:573-575 runs escape_important then unescape_important over the text. That
  // pair is not the identity: escape maps "\)" and "\(" to control-byte pairs and unescape
  // puts back a bare ")" / "(" — so a prompt's "\(" escapes lose the backslash before the
  // tokenizer sees them, and the ids differ if you skip it.
  std::string text = t2i_text(prompt);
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
  return tok.encode(out);
}

}  // namespace draw
