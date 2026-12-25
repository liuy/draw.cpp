// Ported from speech.cpp src/common/qwen2-tokenizer.h (MIT, Copyright (c) 2026 Sakasegawa).
// See src/NOTICE-speech-cpp.txt. The data source is ComfyUI's qwen25_tokenizer directory
// (vocab.json / merges.txt / tokenizer_config.json) instead of speech.cpp's model-file keys.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace draw {

/**
 * The Qwen2 byte-level BPE with Qwen2's pre-tokenizer regex and NFC normalization, matching
 * what transformers' slow Qwen2Tokenizer does on ComfyUI's side: NFC first, then a split on
 * the added tokens (all 26, longest match first, no whitespace eating), then regex
 * pre-tokenization and BPE on the text in between.
 */
class Qwen2Tokenizer {
 public:
  /**
   * Reads vocab.json, merges.txt and tokenizer_config.json from `dir`. Throws if any is
   * missing or the vocab has a token that no merge can reach.
   */
  explicit Qwen2Tokenizer(const std::string &dir);

  /** The ids of `text`, with added tokens written in the text taken literally. */
  std::vector<int32_t> encode(const std::string &text) const;

  /** The pieces the pre-tokenizer splits `text` into after NFC, as UTF-8. */
  std::vector<std::string> pre_tokenize(const std::string &text) const;

  /** The id of an added token such as "<|im_start|>", or nullopt if it is not one. */
  std::optional<int32_t> added_token_id(const std::string &token) const;

  size_t vocab_size() const { return vocab_.size(); }

 private:
  std::vector<int32_t> bpe(const std::string &piece) const;

  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::map<std::pair<std::string, std::string>, int> ranks_;
  std::string byte_to_unicode_[256];
  // Added tokens bucketed by first byte, longest first, so a longer marker wins.
  std::vector<std::pair<std::string, int32_t>> added_by_first_byte_[256];
};

}  // namespace draw
