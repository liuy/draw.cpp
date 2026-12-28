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
  // Qwen3VL_8BConfig (llama.py:346-347): the interleaved-MRoPE section table.
  std::vector<int> rope_dims = {24, 20, 20};
  // The FLUX.3 Klein TE is the Qwen3-VL-4B language-only checkpoint, stored under
  // "model.language_model.*" instead of the 8B's "model.*" (PHASE0_NOTES.md).
  std::string key_prefix = "model.";
};

/** One reference image wired into an encode() call. `start` is the expanded-sequence
 *  index of the first merged vision row (the raw <|image_pad|> position); merged and
 *  deepstack come from the vision tower, all fp32. */
struct TEImageInput {
  int64_t start = 0;
  at::Tensor grid;                    // (1, 3) int64: (t, h, w) of the patch grid
  at::Tensor merged;                  // (n, hidden) fp32
  std::vector<at::Tensor> deepstack;  // one entry per decoder layer 0..n-1
};

struct TEOutput {
  at::Tensor hidden;     // (1, S, hidden) fp32: the last layer's output, before the final norm
  at::Tensor prelayers;  // (1, n, S, hidden) fp32, only when prelayer_blocks was non-empty
};

struct TEContext {
  at::Tensor context;      // (1, S', hidden) fp32, the encode_token_weights slice
  std::vector<int> slots;  // kept-token index each image splice goes back into
};

/** One prompt's run state through the decoder loop (te.cpp's internal helper,
 *  header-visible for the private method signatures). */
struct TEPromptRun {
  at::Tensor x;                // (1, S, hidden) fp32
  at::Tensor matrix;           // rope matrices (1, 1, S, 64, 2, 2) fp32
  at::Tensor attn_mask;        // (S, S) fp32, bias above the diagonal
  int64_t total = 0;
  const std::vector<int> *prelayer_blocks = nullptr;
  const TEImageInput *image = nullptr;
  at::Tensor vision_rows;      // deepstack target rows, defined iff image has deepstack
  std::vector<at::Tensor> pres;
};

/** rope tables for a (1, S) position run (llama.py:543-556 normal branch):
 *  (cos (1,1,S,128), sin (1,1,S,64), -sin[..., 64:]). */
std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(int64_t seq_len, at::Device device,
                                                            const TEConfig &cfg);

/** The interleaved-MRoPE branch (llama.py:532-541) for (3, S) T/H/W position ids: T fills
 *  every dim, H overwrites 1::3 of the first 60, W 2::3; the 60..63 tail stays T. */
std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(const at::Tensor &position_ids,
                                                            const TEConfig &cfg);

/** qwen3vl.py:70-92 for one image: (position_ids (3, S) fp32, mask (S) bool over the
 *  merged span). S is the expanded prompt length; merged_tokens = (gh/m)*(gw/m). */
std::pair<at::Tensor, at::Tensor> te_image_inputs(int64_t seq, int64_t start, int64_t merged_tokens,
                                                  const at::Tensor &grid, at::Device device);

/** drop everything before the second <|im_start|> (qwen_image21.py:71-79, no image spans). */
at::Tensor te_slice_context(const at::Tensor &hidden, const std::vector<int32_t> &tokens);

/** qwen_image21.py:47-77 with image spans (expanded coordinates): drops the system turn
 *  and each vision span, and records where in the kept sequence each image goes. */
TEContext te_slice_context_with_images(const at::Tensor &hidden,
                                       const std::vector<int32_t> &tokens,
                                       const std::vector<std::pair<int64_t, int64_t>> &spans);

/** llama.py:561-567: the split-half rotation matrices from the freqs_cis triple. */
at::Tensor te_rope_matrix(const at::Tensor &cos, const at::Tensor &sin,
                          const at::Tensor &neg_sin);

/** comfy_kitchen eager/rope.py:40-53 (llama.py:829-845's body), shared by the TE and the
 *  O1 LM-as-DiT paths: x pairs (x[..., i], x[..., i + half]) rotate by the per-frequency
 *  2x2 matrix m. */
at::Tensor te_apply_rope_split_half1(const at::Tensor &x, const at::Tensor &m);

/**
 * The int8 layer weights stay in the page cache (the mmap view); each encode() streams
 * them layer by layer: upload -> un-rotate in fp32 -> compute -> free, which keeps the
 * GPU footprint near two fp32 layers at a time (plan D4).
 */
class Qwen3VL8B {
 public:
     Qwen3VL8B(TEConfig cfg, at::Device device, SafeFile &weights);

     TEOutput encode(const std::vector<int32_t> &tokens, const std::vector<int> &prelayer_blocks = {},
                   const TEImageInput* image = nullptr,
                   const std::vector<int8_t>* attention_mask = nullptr) const;

   /** Both prompts through one pass: each layer's weights upload + dequant once
    *  (shared by the two hidden streams) instead of once per prompt, with the
    *  int8 upload one layer ahead on a side stream. Per-prompt numerics are the
    *  same op sequence as encode(), so the outputs are bitwise identical.
    *  attention_mask (0 = pad key, 1 = real) is the FLUX.3 right-padding form:
    *  rope positions compact over the real tokens (pads all sit at 1,
    *  flux.py:223) and the SDPA mask biases the pad columns (llama.py:1206-1217). */
     std::pair<TEOutput, TEOutput> encode_pair(const std::vector<int32_t> &pos_tokens,
                                             const std::vector<int32_t> &neg_tokens,
                                             const std::vector<int> &pos_prelayers = {},
                                             const std::vector<int> &neg_prelayers = {},
                                             const TEImageInput* pos_image = nullptr,
                                             const TEImageInput* neg_image = nullptr,
                                             const std::vector<int8_t>* pos_mask = nullptr,
                                             const std::vector<int8_t>* neg_mask = nullptr) const;

 private:
  /** One quantized [N,K] weight, dequantized to fp32 on the GPU. */
  at::Tensor layer_weight(const std::string &name) const;
  TEPromptRun prepare_prompt(const std::vector<int32_t> &tokens,
                             const std::vector<int> &prelayer_blocks,
                             const TEImageInput *image,
                             const std::vector<int8_t> *attention_mask) const;
  void run_layer(TEPromptRun &run, const at::Tensor (&w)[7], int i) const;
  TEOutput finish_prompt(TEPromptRun &run) const;

  TEConfig cfg_;
  at::Device device_;
  SafeFile &weights_;
  const std::string &prefix() const { return cfg_.key_prefix; }
  at::Tensor embed_q_;  // int8 [vocab, hidden], resident on the GPU
  at::Tensor embed_scale_;
  struct Norms {  // resident: bf16 checkpoint values are exact in fp32
    at::Tensor ln1, ln2, qn, kn;
  };
  std::vector<Norms> norms_;
};

}  // namespace draw
