// Ported from ComfyUI comfy/text_encoders/llama.py (GPL-3.0): the Qwen3-VL-8B decoder
// stack, text-only txt2img path (no vision tower, (1,S) position ids, normal rope branch).
#pragma once

#include <cstdint>
#include <tuple>
#include <vector>

#include <torch/torch.h>

#include "safetensors.h"

namespace draw {

struct TEConfig {
  int layers = 36;
  int hidden = 4096;
  int heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int intermediate = 12288;
  double norm_eps = 1e-6;
  double rope_theta = 5000000.0;
  int group = 256;
};

struct TEOutput {
  at::Tensor hidden;     // (1, S, hidden) fp32: the last layer's output, before the final norm
  at::Tensor prelayers;  // (1, n, S, hidden) fp32, only when prelayer_blocks was non-empty
};

/** rope tables for a (1, S) position run (llama.py:543-556 normal branch):
 *  (cos (1,1,S,128), sin (1,1,S,64), -sin[..., 64:]). Walking the interleaved-MRoPE
 *  branch would need (3,S) image position ids (P2). */
std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(int64_t seq_len, at::Device device,
                                                            const TEConfig &cfg);

/** llama.py:561-567: the split-half rotation matrices from the freqs_cis triple. */
at::Tensor te_rope_matrix(const at::Tensor &cos, const at::Tensor &sin,
                          const at::Tensor &neg_sin);

/** drop everything before the second <|im_start|> (qwen_image21.py:71-79, no image spans). */
at::Tensor te_slice_context(const at::Tensor &hidden, const std::vector<int32_t> &tokens);

/**
 * The int8 layer weights stay in the page cache (the mmap view); each encode() streams
 * them layer by layer: upload -> un-rotate in fp32 -> compute -> free, which keeps the
 * GPU footprint near two fp32 layers at a time (plan D4).
 */
class Qwen3VL8B {
 public:
  Qwen3VL8B(const TEConfig &cfg, at::Device device, SafeFile &weights);

  TEOutput encode(const std::vector<int32_t> &tokens,
                  const std::vector<int> &prelayer_blocks = {}) const;

 private:
  /** One quantized [N,K] weight, dequantized to fp32 on the GPU. */
  at::Tensor layer_weight(const std::string &name) const;

  TEConfig cfg_;
  at::Device device_;
  SafeFile &weights_;
  at::Tensor embed_q_;  // int8 [vocab, hidden], resident on the GPU
  at::Tensor embed_scale_;
  struct Norms {  // resident: bf16 checkpoint values are exact in fp32
    at::Tensor ln1, ln2, qn, kn;
  };
  std::vector<Norms> norms_;
};

}  // namespace draw
