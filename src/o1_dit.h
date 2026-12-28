// Ported from ComfyUI comfy/ldm/hidream_o1/model.py (GPL-3.0): HiDream-O1-Image -
// a Qwen3-VL-8B decoder stack used AS the diffusion backbone over raw RGB pixels
// (LM-as-DiT): the chat-template text tokens embed through the LM's own embedding
// table, the timestep rides a <|tms|> token embedding, the noised 32x32 pixel patches
// join as a second segment, and the final hidden rows at the image positions map back
// to pixels through a bottleneck patch embed / unembed pair.
#pragma once

#include <vector>

#include <torch/torch.h>

#include "quant.h"
#include "safetensors.h"
#include "vision.h"

namespace draw {

struct O1Config {
  int layers = 36;
  int hidden = 4096;
  int heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int intermediate = 12288;
  double norm_eps = 1e-6;
  double rope_theta = 5000000.0;
  // HiDreamO1TextConfig (model.py:45): the interleaved-MRoPE section table, shared with
  // the FLUX.3 Klein text encoder's Qwen3-VL config.
  std::vector<int> rope_dims = {24, 20, 20};
  int patch = 32;
  int in_channels = 3;
  int pca_dim = 1024;  // x_embedder bottleneck width (hidden / 4)
  QuantMode mode = QuantMode::INT8_MM;

  int inner() const { return heads * head_dim; }
  int kv_inner() const { return kv_heads * head_dim; }
  int patch_ch() const { return in_channels * patch * patch; }
};

/** One conditioning branch's AR-prefix K/V cache (model.py _kv_cache_entries): the rope'd
 *  K/V of token rows [0, cache_len) per layer, snapshotted by the cold (first) forward and
 *  consumed by every later one. The reference keys entries by input_ids/position_ids/ref_id
 *  and keeps two; the C++ caller owns one slot per branch instead. */
struct O1Cache {
  std::vector<std::pair<at::Tensor, at::Tensor>> kv;  // per layer, [1, kv_heads, len, head_dim]
  int64_t cache_len = 0;
  bool valid = false;
};

class HiDreamO1DiT {
 public:
  HiDreamO1DiT(const O1Config &config, at::Device device, const SafeFile &weights);

  /** The ref-image ViT (model.py:192-207): pixel_values [N, 1536] bf16 + grid (1,3)
   *  long -> merged embeds (N_merged, hidden) bf16, ready to scatter into the
   *  <|image_pad|> rows. Constant across sampling steps; the caller computes it once. */
  at::Tensor vision_embeds(const at::Tensor &pixel_values, const at::Tensor &grid) const;

  /** x [B,3,H,W] bf16 (pixel latent, RGB in [-1,1]), timestep [B] fp32 (sigma*1000),
   *  tokens the chat-template ids (txt_len, with the ref's image_pad rows spliced in
   *  for i2i), position_ids (3, T) long, ar_len the prefix-causal boundary
   *  (txt_len - 1). cache null or invalid: full-sequence cold forward; a valid cache
   *  with cache_len == ar_len: the hot path (fresh Q rows only) - the same split the
   *  reference makes between step 1 and steps 2..n. i2i additionally carries the
   *  32-patch ref stream (concat'ed after the target patches, model.py:187) and the
   *  ViT embeds (scattered over the image_pad rows of the text segment). */
  at::Tensor forward(const at::Tensor &x, const at::Tensor &timestep,
                     const std::vector<int32_t> &tokens, const at::Tensor &position_ids,
                     int64_t ar_len, O1Cache *cache = nullptr,
                     const at::Tensor &ref_patches = {},
                     const at::Tensor &image_embeds = {}) const;

 private:
  struct Layer {
    // The O1 forward reaches the blocks without a prefetch queue, so the reference's
    // CombinedLinear pairs stay unprepared and each projection quantizes separately
    // (llama.py:892-898 fallback): q, k, v, o, then the MLP trio, no packing.
    QuantLinear q, k, v, o, gate, up, down;
    at::Tensor ln1, ln2, qn, kn;
  };

  /** make_two_pass_attention's body (attention.py:18-42) in heads-major layout: AR rows
   *  causal, gen rows full; `total` is the full sequence length the cached K/V extends
   *  to. The caller does the transpose/reshape merge the python closure ends with. */
  at::Tensor two_pass_attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                int64_t ar_len, int64_t q_len, int64_t total) const;

  O1Config config_;
  at::Device device_;
  at::Tensor embed_q_, embed_scale_;
  QuantLinear t_in1_, t_in2_;  // t_embedder1.mlp.{0,2}, int8 + bias
  QuantLinear x_proj1_, x_proj2_;  // x_embedder.proj1 (no bias), proj2 (bias)
  QuantLinear final_;              // final_layer2.linear, int8 + bias
  at::Tensor final_norm_;
  std::vector<Layer> layers_;
  // model.visual.*: the ref-image tower (QWEN3VL_VISION_DEFAULTS with the deepstack
  // mergers dropped, model.py:75-87). NativeBf16: bf16 blocks + int8 convrot merger.
  Qwen3VLVisionModel visual_;
};

}  // namespace draw
