// Ported from ComfyUI comfy/ldm/flux3/model.py (GPL-3.0): the FLUX.3 Klein DiT -
// 5 early dual blocks per content mode (image / image_cond / txt, mutually invisible)
// plus 28 joint single blocks with span-range modulation, one adaLN (3 params) and one
// gate per block, parallel attention + SwiGLU, a 4-axis RoPE, and the step-distilled
// flow map (ref_time_in embeds the sigma each step jumps to).
#pragma once

#include <vector>

#include <torch/torch.h>

#include "quant.h"
#include "safetensors.h"

namespace draw {

struct Flux3Config {
  int hidden = 3072;
  int heads = 24;
  int head_dim = 128;
  int depth = 5;
  int single_blocks = 28;
  double eps = 1e-6;
  int in_channels = 128;  // 32ch latent, patchified 2x2
  // model.py:85: references and the target share the row/col axes at half step.
  double image_rope_scale = 0.5;
  QuantMode mode = QuantMode::INT8_MM;

  int inner() const { return heads * head_dim; }
};

/**
 * Every block is the same parallel attn+SwiGLU shape; the checkpoint stores the fused
 * qkv [3*hidden, hidden]. Spans carry per-stream modulation: the first span's
 * shift/scale normalize every row, later spans redo their own rows (model.py:58-60),
 * and each span's gate is applied in place over its rows (model.py:75-76).
 */
class Flux3DiT {
 public:
  Flux3DiT(const Flux3Config &config, at::Device device, const SafeFile &weights);

  /** x [B, 128, H, W] bf16, t [B] fp32 (the sigma itself), context [B, S, 20480] bf16,
   *  sigmas the sampler schedule including the trailing 0 (the flow map target comes
   *  from the next entry, model.py:164-169). ref_latents: [B, 128, h, w] processed
   *  latents riding the image_cond stream. */
  at::Tensor forward(const at::Tensor &x, const at::Tensor &t, const at::Tensor &context,
                     const std::vector<double> &sigmas,
                     const std::vector<at::Tensor> &ref_latents = {}) const;

 private:
  struct Block {
    QuantLinear qkv, attn_out, mlp_in, mlp_out;
    at::Tensor norm_q, norm_k;
    // The checkpoint's comfy_attention.config blob ({"attention": "comfy_kitchen_int8"}):
    // ComfyUI dispatches these blocks through comfy_kitchen's SAGE INT8 kernel, whose
    // quantized math no fp32 SDPA can reproduce bitwise. Blocks without the blob (the
    // early txt/image_cond blocks) run plain SDPA exactly as the reference does.
    bool kitchen_attention = false;
  };
  /** model.py:54-77. spans: (start, end, shift, scale, gate) row ranges over x;
   *  label names the bisect probe files. */
  at::Tensor block_forward(const Block &block, const at::Tensor &x, const at::Tensor &pe,
                           const std::vector<std::tuple<int64_t, int64_t, at::Tensor, at::Tensor,
                                                       at::Tensor>> &spans,
                           const std::string &label) const;
  /** Modulation (flux/layers.py:140-155): silu(vec) through the [9216, 3072] lin, chunked
   *  shift | scale | gate, each (1, 1, hidden). */
  std::tuple<at::Tensor, at::Tensor, at::Tensor> mod3(const at::Tensor &lin,
                                                      const at::Tensor &vec) const;
  /** MLPEmbedder (flux/layers.py:63-71): out_layer(silu(in_layer(x))). */
  at::Tensor mlp_embed(const at::Tensor &in_w, const at::Tensor &out_w,
                       const at::Tensor &x) const;
  /** model.py:123-124: rope over (1, N, 4) ids, then transpose(1, 2).contiguous(). */
  at::Tensor rope(const at::Tensor &ids) const;
  at::Tensor image_ids(int64_t h, int64_t w, int64_t index) const;
  at::Tensor text_ids(int64_t length) const;

  Flux3Config config_;
  at::Device device_;

  at::Tensor emb_in_image_, emb_in_cond_, txt_in_w_;
  at::Tensor time_in_1_, time_in_2_, ref_time_in_1_, ref_time_in_2_;
  at::Tensor early_image_, early_cond_, early_txt_;
  at::Tensor single_image_, single_cond_, single_txt_;
  at::Tensor final_ada_, final_lin_;
  std::vector<Block> image_blocks_, cond_blocks_, txt_blocks_, single_blocks_;
};

}  // namespace draw
