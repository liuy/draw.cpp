// Ported from speech.cpp src/common/qwen2-tokenizer.cpp (MIT, Copyright (c) 2026 Sakasegawa).
// See src/NOTICE-speech-cpp.txt.
#include "tokenizer.h"

#include <algorithm>
#include <climits>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "unicode.h"
#include "utf8.h"

namespace draw {
namespace {

bool is_crlf(uint32_t cp) { return cp == '\r' || cp == '\n'; }

std::vector<uint32_t> code_points(const std::string &text) {
  std::optional<std::vector<uint32_t>> cps = decode_utf8(text);
  if (!cps) throw std::runtime_error("the text to tokenize is not valid UTF-8");
  return std::move(*cps);
}

std::string read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

/**
 * Length of the pre-token at `i` after the non-whitespace alternatives: a run of whitespace,
 * cut as \s*[\r\n]+, \s+(?!\S) or \s+ cut it.
 */
size_t match_space(const std::vector<uint32_t> &cps, size_t i) {
  const size_t n = cps.size();
  size_t run = i;
  while (run < n && unicode_space(cps[run])) run++;
  // \s*[\r\n]+ : ends after the last \r or \n of the run.
  for (size_t j = run; j > i; j--) {
    if (is_crlf(cps[j - 1])) return j - i;
  }
  // \s+(?!\S) : the run, less its last character when something other than whitespace follows.
  if (run == n) return run - i;
  if (run - i >= 2) return run - i - 1;
  // \s+
  return run - i;
}

/** Length of the pre-token at `i`, following the alternatives of Qwen2's pattern in order. */
size_t match_at(const std::vector<uint32_t> &cps, size_t i) {
  const size_t n = cps.size();
  const auto is_word = [](uint32_t c) { return unicode_letter(c); };
  const auto is_other = [&](uint32_t c) { return !unicode_space(c) && !unicode_number(c) && !is_word(c); };
  auto lower = [](uint32_t c) {
    return c < 128 ? static_cast<uint32_t>(std::tolower(static_cast<int>(c))) : c;
  };
  // (?i:'s|'t|'re|'ve|'m|'ll|'d)
  if (cps[i] == '\'' && i + 1 < n) {
    const uint32_t a = lower(cps[i + 1]);
    const uint32_t b = i + 2 < n ? lower(cps[i + 2]) : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
  }
  // [^\r\n\p{L}\p{N}]?\p{L}+
  {
    size_t j = i;
    if (!unicode_letter(cps[j]) && !is_crlf(cps[j]) && !unicode_number(cps[j]) && j + 1 < n && is_word(cps[j + 1])) j++;
    if (is_word(cps[j])) {
      while (j < n && is_word(cps[j])) j++;
      return j - i;
    }
  }
  // \p{N}
  if (unicode_number(cps[i])) return 1;
  // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
  {
    size_t j = i;
    if (cps[j] == ' ' && j + 1 < n && is_other(cps[j + 1])) j++;
    if (is_other(cps[j])) {
      while (j < n && is_other(cps[j])) j++;
      while (j < n && is_crlf(cps[j])) j++;
      return j - i;
    }
  }
  return match_space(cps, i);
}

}  // namespace

Qwen2Tokenizer::Qwen2Tokenizer(const std::string &dir) {
  nlohmann::json vocab_json = nlohmann::json::parse(read_file(dir + "/vocab.json"));
  tokens_.resize(vocab_json.size());
  // vocab.json maps token -> id and holds no special tokens; the ids are dense from 0.
  for (const auto &[token, id] : vocab_json.items()) {
    const int32_t v = id.get<int32_t>();
    if (v < 0 || static_cast<size_t>(v) >= tokens_.size()) {
      throw std::runtime_error(dir + "/vocab.json: id " + std::to_string(v) + " is out of range");
    }
    if (!tokens_[v].empty()) {
      throw std::runtime_error(dir + "/vocab.json: two tokens claim id " + std::to_string(v));
    }
    tokens_[v] = token;
    vocab_[token] = v;
  }
  for (const std::string &t : tokens_) {
    if (t.empty()) throw std::runtime_error(dir + "/vocab.json: id gap in the vocabulary");
  }

  std::ifstream merges(dir + "/merges.txt");
  if (!merges) throw std::runtime_error("cannot open " + dir + "/merges.txt");
  std::string line;
  int rank = 0;
  while (std::getline(merges, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    // The "#version:" banner and blank lines are not merges; transformers skips them the
    // same way, and the rank numbering has to stay aligned with the file.
    if (rank == 0 && line.starts_with("#version:"))
      continue;
    if (line.empty()) continue;
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) {
      std::string msg = dir + "/merges.txt: merge without a space: ";
      msg += line;
      throw std::runtime_error(msg);
    }
    ranks_[{line.substr(0, sp), line.substr(sp + 1)}] = rank++;
  }

  nlohmann::json config = nlohmann::json::parse(read_file(dir + "/tokenizer_config.json"));
  const auto &added = config.at("added_tokens_decoder");
  for (const auto &[id_str, spec] : added.items()) {
    const int32_t id = std::stoi(id_str);
    const std::string &content = spec.at("content").get_ref<const std::string &>();
    // Every added token here is lstrip/rstrip/single_word false, so a plain longest literal
    // match is what transformers' trie does; anything else would need different trimming.
    if (spec.value("lstrip", false) || spec.value("rstrip", false) || spec.value("single_word", false)) {
      std::string msg = dir + "/tokenizer_config.json: added token ";
      msg += content;
      msg += " needs whitespace handling this tokenizer does not implement";
      throw std::runtime_error(msg);
    }
    added_by_first_byte_[static_cast<unsigned char>(content[0])].emplace_back(content, id);
  }
  for (auto &same : added_by_first_byte_) {
    std::ranges::stable_sort(
        same, [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });
  }

  // GPT-2's byte-to-unicode table: printable bytes map to themselves, the rest to 256 and up.
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    const bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    const uint32_t cp = printable ? static_cast<uint32_t>(b) : static_cast<uint32_t>(256 + extra++);
    byte_to_unicode_[b] = encode_utf8({cp});
  }
}

std::vector<std::string> Qwen2Tokenizer::pre_tokenize(const std::string &text) const {
  // V13, not V9: ComfyUI drives the *slow* transformers Qwen2Tokenizer, whose
  // prepare_for_tokenization calls Python's unicodedata.normalize("NFC", ...), and this
  // machine's Python 3.10 carries the Unicode 13.0 tables.
  const std::vector<uint32_t> cps = nfc(code_points(text), UnicodeVersion::V13);
  std::vector<std::string> pieces;
  for (size_t i = 0; i < cps.size();) {
    const size_t len = match_at(cps, i);
    pieces.push_back(
        encode_utf8(std::vector<uint32_t>(cps.begin() + static_cast<std::ptrdiff_t>(i),
                                          cps.begin() + static_cast<std::ptrdiff_t>(i + len))));
    i += len;
  }
  return pieces;
}

std::vector<int32_t> Qwen2Tokenizer::bpe(const std::string &piece) const {
  std::vector<std::string> symbols;
  for (unsigned char c : piece) symbols.push_back(byte_to_unicode_[c]);
  while (symbols.size() > 1) {
    int best = INT_MAX;
    size_t at = 0;
    for (size_t k = 0; k + 1 < symbols.size(); k++) {
      const auto it = ranks_.find({symbols[k], symbols[k + 1]});
      if (it != ranks_.end() && it->second < best) {
        best = it->second;
        at = k;
      }
    }
    if (best == INT_MAX) break;
    symbols[at] += symbols[at + 1];
    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  }
  std::vector<int32_t> ids;
  ids.reserve(symbols.size());
  for (const std::string &s : symbols) {
    const auto it = vocab_.find(s);
    if (it == vocab_.end()) {
      // Unreachable for this vocabulary: all 256 byte-level symbols are present, so every
      // merge sequence is representable. transformers would produce a None id here, which
      // is an error too, so failing loudly is the faithful behaviour.
      throw std::runtime_error("the tokenizer has no token for the byte sequence " + s);
    }
    ids.push_back(it->second);
  }
  return ids;
}

std::vector<int32_t> Qwen2Tokenizer::encode(const std::string &text) const {
  std::vector<int32_t> ids;
  const auto encode_between = [&](size_t from, size_t to) {
    if (to == from) return;
    for (const std::string &piece : pre_tokenize(text.substr(from, to - from))) {
      const std::vector<int32_t> p = bpe(piece);
      ids.insert(ids.end(), p.begin(), p.end());
    }
  };
  size_t last = 0;
  for (size_t i = 0; i < text.size();) {
    const auto &same = added_by_first_byte_[static_cast<unsigned char>(text[i])];
    const auto match = std::ranges::find_if(
        same, [&](const auto &a) { return text.compare(i, a.first.size(), a.first) == 0; });
    if (match == same.end()) {
      i++;
      continue;
    }
    encode_between(last, i);
    ids.push_back(match->second);
    i += match->first.size();
    last = i;
  }
  encode_between(last, text.size());
  return ids;
}

std::optional<int32_t> Qwen2Tokenizer::added_token_id(const std::string &token) const {
  if (token.empty()) return std::nullopt;
  for (const auto &[text, id] : added_by_first_byte_[static_cast<unsigned char>(token[0])]) {
    if (text == token) return id;
  }
  return std::nullopt;
}

}  // namespace draw
