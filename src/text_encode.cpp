// Ported from ComfyUI comfy/text_encoders/qwen_image21.py + qwen3vl.py (GPL-3.0).
#include "text_encode.h"
#include "create.h"

#include <algorithm>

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
  if (text.starts_with("<|im_start|>"))
    return text;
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
  if (text.starts_with("<|im_start|>"))
    return tok.encode(escape_important(text));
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
  if (!text.starts_with("<|im_start|>")) {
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

std::vector<int32_t> o1_tokenize(const Qwen2Tokenizer &tok, const std::string &text) {
  // hidream_o1.py:69-87: the prompt tokenizes bare (no template), every pad row drops
  // out, and the chat-template ids wrap it - prefix [<|im_start|>, user, \n], suffix
  // [<|im_end|>, \n, <|im_start|>, assistant, \n, <|boi|>, <|tms|>].
  std::vector<int32_t> ids = tok.encode(escape_important(text));
  ids.erase(std::ranges::remove(ids, 151643).begin(), ids.end());
  static const int32_t kPrefix[3] = {151644, 872, 198};
  static const int32_t kSuffix[7] = {151645, 198, 151644, 77091, 198, 151669, 151673};
  ids.insert(ids.begin(), kPrefix, kPrefix + 3);
  ids.insert(ids.end(), kSuffix, kSuffix + 7);
  return ids;
}

at::Tensor o1_position_ids(int64_t txt_len, int64_t h_p, int64_t w_p, at::Device device) {
  // utils.py get_rope_index_fix_point, the T2I branch: the text run covers indices
  // [0, txt_len) (ed is the FIRST <|image_pad|> at txt_len + 1, minus the skipped
  // <|vision_start|>), then the image grid covers [txt_len, txt_len + h_p*w_p) - the
  // grid's 4096 rows include the <|vision_start|> slot itself; no trailing text (st
  // == len(input_tokens) exactly).
  const int64_t image_len = h_p * w_p;
  const int64_t total = txt_len + image_len;
  at::Tensor ids = draw::create_empty({3, total}, at::TensorOptions().dtype(at::kLong).device(device));
  ids.slice(1, 0, txt_len) = draw::create_arange(txt_len, at::TensorOptions().dtype(at::kLong)
                                                              .device(device))
                                 .unsqueeze(0)
                                 .expand({3, txt_len});
  // The image segment: stack([t, h, w]) + fix_point (4096) + st_idx (0); t sits at 0.
  at::Tensor h_index = draw::create_arange(h_p, at::TensorOptions().dtype(at::kLong).device(device))
                           .view({-1, 1})
                           .expand({h_p, w_p})
                           .reshape(-1);
  at::Tensor w_index = draw::create_arange(w_p, at::TensorOptions().dtype(at::kLong).device(device))
                           .view({1, -1})
                           .expand({h_p, w_p})
                           .reshape(-1);
  ids.slice(1, txt_len, total).select(0, 0).fill_(4096);
  ids.slice(1, txt_len, total).select(0, 1) = h_index + 4096;
  ids.slice(1, txt_len, total).select(0, 2) = w_index + 4096;
  return ids;
}

std::vector<int32_t> o1_tokenize_ref(const Qwen2Tokenizer &tok, const std::string &prompt,
                                     int64_t vit_tokens) {
  std::vector<int32_t> ids = o1_tokenize(tok, prompt);
  // build_ref_input_ids: ids[:3] + [vstart, image_pad*N, vend] + ids[3:].
  std::vector<int32_t> out(ids.begin(), ids.begin() + 3);
  out.push_back(kVisionStart);
  out.insert(out.end(), vit_tokens, kImagePad);
  out.push_back(kVisionEnd);
  out.insert(out.end(), ids.begin() + 3, ids.end());
  return out;
}

at::Tensor o1_position_ids_ref(int64_t txt_len, int64_t vit_gh, int64_t vit_gw, int64_t h_p,
                               int64_t w_p, int64_t ref_hp, int64_t ref_wp, at::Device device) {
  // get_rope_index_fix_point over the spliced sequence (skip_vision_start = [0, 1, 1]):
  // entries follow tokens in order, one per <|image_pad|>-expanded row.
  const int64_t n_vit = vit_gh * vit_gw;
  const int64_t g = std::max(vit_gh, vit_gw);
  // The remaining text: <|vision_end|> + the ids after the prefix = vend + suffix.
  const int64_t m = txt_len - 4 - n_vit;
  const int64_t tgt = h_p * w_p;
  const int64_t rl = ref_hp * ref_wp;
  const int64_t total = txt_len + tgt + rl;
  const auto opts = at::TensorOptions().dtype(at::kLong).device(device);
  at::Tensor ids = draw::create_empty({3, total}, opts);

  // Text [0, 4): the prefix plus <|vision_start|> (skip=0 keeps it out of the grid).
  ids.slice(1, 0, 4) = draw::create_arange(4, opts).unsqueeze(0).expand({3, 4});
  // ViT grid [4, 4 + n_vit): +text_len(4) + st_idx(0), row-major.
  at::Tensor vh = draw::create_arange(vit_gh, opts).view({-1, 1}).expand({vit_gh, vit_gw}).reshape(-1);
  at::Tensor vw = draw::create_arange(vit_gw, opts).view({1, -1}).expand({vit_gh, vit_gw}).reshape(-1);
  ids.slice(1, 4, 4 + n_vit).select(0, 0).fill_(4);
  ids.slice(1, 4, 4 + n_vit).select(0, 1) = vh + 4;
  ids.slice(1, 4, 4 + n_vit).select(0, 2) = vw + 4;
  // Text [4 + n_vit, txt_len): vend + suffix, restarting at max(ViT grid) + 4.
  ids.slice(1, 4 + n_vit, txt_len) =
      (draw::create_arange(m, opts) + (g + 4)).unsqueeze(0).expand({3, m});
  // Target grid [txt_len, txt_len + tgt): the fix point lands the image at +4096
  // regardless of st_idx (fp = 4096 - st_idx, image = stack + fp + st_idx).
  at::Tensor th = draw::create_arange(h_p, opts).view({-1, 1}).expand({h_p, w_p}).reshape(-1);
  at::Tensor tw = draw::create_arange(w_p, opts).view({1, -1}).expand({h_p, w_p}).reshape(-1);
  ids.slice(1, txt_len, txt_len + tgt).select(0, 0).fill_(4096);
  ids.slice(1, txt_len, txt_len + tgt).select(0, 1) = th + 4096;
  ids.slice(1, txt_len, txt_len + tgt).select(0, 2) = tw + 4096;
  // Ref patch stream [txt_len + tgt, total): st_idx = 4096 + max(target grid) (the
  // previous segment's max + 1), empty text run in between.
  const int64_t off = 4096 + std::max(h_p, w_p);
  at::Tensor rh = draw::create_arange(ref_hp, opts).view({-1, 1}).expand({ref_hp, ref_wp}).reshape(-1);
  at::Tensor rw = draw::create_arange(ref_wp, opts).view({1, -1}).expand({ref_hp, ref_wp}).reshape(-1);
  ids.slice(1, txt_len + tgt, total).select(0, 0).fill_(off);
  ids.slice(1, txt_len + tgt, total).select(0, 1) = rh + off;
  ids.slice(1, txt_len + tgt, total).select(0, 2) = rw + off;
  return ids;
}

at::Tensor flux3_context(const TEOutput &out) {
  return out.prelayers.movedim(1, 2).flatten(2);
}

}  // namespace draw
