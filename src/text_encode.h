// Ported from ComfyUI comfy/text_encoders/qwen_image21.py + qwen3vl.py (GPL-3.0).
// The txt2img prompt template and its tokenization, for the no-image path.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "te.h"
#include "tokenizer.h"

namespace draw {

// Special token ids from qwen25_tokenizer/tokenizer_config.json's added_tokens_decoder.
constexpr int32_t kEndOfText = 151643;
constexpr int32_t kImStart = 151644;
constexpr int32_t kImEnd = 151645;
constexpr int32_t kVisionStart = 151652;
constexpr int32_t kVisionEnd = 151653;
constexpr int32_t kImagePad = 151655;

// The literal spellings the templates carry (qwen_image21.py:8, qwen3vl.py:160).
constexpr const char *kVisionStartText = "<|vision_start|>";
constexpr const char *kVisionEndText = "<|vision_end|>";
constexpr const char *kImagePadText = "<|image_pad|>";

// qwen_image21.py:5-7. The {} is where the user prompt goes.
extern const char *const kT2ITemplate;

/**
 * The text that gets tokenized for a txt2img prompt. `thinking` false appends Qwen3's empty
 * think block (qwen3vl.py:176); the txt2img node calls with thinking=true, so by default
 * nothing is appended. A prompt that already opens a turn is used as-is (skip_template,
 * qwen3vl.py:163), and an empty prompt becomes a single space (prevent_empty_text).
 */
std::string t2i_text(const std::string &prompt, bool thinking = true);

/** The token ids of a txt2img prompt, template included. */
std::vector<int32_t> tokenize_prompt(const Qwen2Tokenizer &tok, const std::string &prompt);

/** The ids for one reference image: "<image1><|vision_start|><|image_pad|><|vision_end|>"
 *  sits where the template's {} was (qwen_image21.py:22-24); the pad's index marks the
 *  vision span, which the caller replaces with the merged tower output. */
std::vector<int32_t> tokenize_prompt_with_image(const Qwen2Tokenizer &tok,
                                                const std::string &prompt);

// FLUX.3 Klein (flux.py:205-215): the Qwen3-VL-4B instruct template - no system turn, no
// vision block - right-padded with 151643 to a multiple of 80 tokens.
struct Flux3Prompt {
  std::vector<int32_t> ids;
  int64_t real_len = 0;  // ids before the pad tail; 1s in the attention mask
};

Flux3Prompt flux3_tokenize(const Qwen2Tokenizer &tok, const std::string &prompt);

/** HiDream-O1 (hidream_o1.py:69-87): the bare prompt's ids (pad rows dropped) wrapped in
 *  the chat-template constants, ending on <|boi|><|tms|>. The empty negative prompt
 *  yields just the wrap - 10 ids. */
std::vector<int32_t> o1_tokenize(const Qwen2Tokenizer &tok, const std::string &prompt);

/** HiDream-O1 conditioning.py:203-223 (T2I branch of build_extra_conds): the (3, T)
 *  MRoPE ids - text rows 0..txt_len-1 on every axis, then the 32-px grid at +4096
 *  (t, row, col; row-major like the patchify order). The grid covers the whole image
 *  segment [txt_len, T): <|vision_start|> sits at its first slot (skip_vision_start_
 *  token=[1] shortens the TEXT run, not the grid), fix_point=4096. */
at::Tensor o1_position_ids(int64_t txt_len, int64_t h_p, int64_t w_p, at::Device device);

/** HiDream-O1 edit mode (conditioning.py:93-108 build_ref_input_ids): the ref's ViT
 *  tokens splice in as [<|vision_start|>, <|image_pad|>*vit_tokens, <|vision_end|>]
 *  right after the [im_start, user, \n] prefix - the layout the DiT's image_pad
 *  scatter keys on. vit_tokens = (ViT grid / 2).prod() for one reference image. */
std::vector<int32_t> o1_tokenize_ref(const Qwen2Tokenizer &tok, const std::string &prompt,
                                     int64_t vit_tokens);

/** conditioning.py:148-189 (i2i branch): the spliced sequence's MRoPE ids. The first
 *  image (the ViT block, skip_vision_start=0) keeps <|vision_start|> in the text run,
 *  so the text prefix is [0,4), the merged ViT grid rides at +4, the remaining text
 *  (vision_end + prompt suffix) restarts at max(ViT grid)+4, the target's 32-px grid
 *  sits at the 4096 fix point, and the ref's 32-patch stream follows at 4096 +
 *  max(target grid) - a shared image plane despite different sequence indices. */
at::Tensor o1_position_ids_ref(int64_t txt_len, int64_t vit_gh, int64_t vit_gw, int64_t h_p,
                               int64_t w_p, int64_t ref_hp, int64_t ref_wp, at::Device device);

/** flux.py:236: the 8 tapped prelayer states movedim(1,2).flatten(2) - token-major rows,
 *  the tap index concatenated along the last dim: (1, S, 8 * hidden). */
at::Tensor flux3_context(const TEOutput &out);

}  // namespace draw
