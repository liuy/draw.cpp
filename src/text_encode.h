// Ported from ComfyUI comfy/text_encoders/qwen_image21.py + qwen3vl.py (GPL-3.0).
// The txt2img prompt template and its tokenization, for the no-image path.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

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

}  // namespace draw
