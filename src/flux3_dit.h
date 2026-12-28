// Ported from ComfyUI comfy/ldm/flux3/model.py (GPL-3.0): the FLUX.3 Klein DiT -
// 5 early dual blocks per content mode (image / image_cond / txt, mutually invisible)
// plus 28 joint single blocks with span-range modulation, one adaLN (3 params) and one
// gate per block, parallel attention + SwiGLU, a 4-axis RoPE, and the step-distilled
// flow map (ref_time_in embeds the sigma each step jumps to).
#pragma once

#include <array>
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
   *  latents riding the image_cond stream.
   *
   *  txt_states/ref_states (flow_map=false checkpoints only): the precomputed early-
   *  stream outputs from preprocess_txt/preprocess_ref, cat'd over the batch exactly
   *  like comfy's cond_cat - model_base.py:1153-1164 hands them to _forward instead of
   *  the raw context and reference latents, and the base anchor chains forward them
   *  this way at the calc_cond_batch batch size. ref_shapes carries one (h, w) per
   *  ref_states entry (comfy's CONDConstant ref_shapes) for the image_cond rope ids. */
  at::Tensor forward(const at::Tensor &x, const at::Tensor &t, const at::Tensor &context,
                     const std::vector<double> &sigmas,
                     const std::vector<at::Tensor> &ref_latents = {},
                     const at::Tensor &txt_states = {},
                     const at::Tensor &ref_states = {},
                     const std::vector<std::array<int64_t, 2>> &ref_shapes = {}) const;

  /** The step-distilled variant embeds the next sigma per step (ref_time_in weights
   *  present, model_detection.py:273); the base variant lacks them and runs the early
   *  text stream once per conditioning instead (see preprocess_txt). */
  bool flow_map() const { return flow_map_; }

  /** model_base.py:1158 preprocess_conds for the text stream: txt_in + the 5 txt blocks
   *  at batch 1 with the t=0 modulation only (no per-step target time - the base
   *  variant has no flow map). context bf16 [1, S, 20480] -> states bf16 [1, S, 3072].
   *  comfy runs this once per conditioning under torch.inference_mode; the C++ pipeline
   *  calls it once per generate() in the DIT phase. */
  at::Tensor preprocess_txt(const at::Tensor &context) const;

  /** The reference half of the same preprocess_conds call: emb_in.image_cond + the 5
   *  image_cond blocks at batch 1, t=0 modulation. The stream never sees the text, so
   *  every conditioning carrying the same ref latent gets bitwise-identical states -
   *  comfy recomputes them per cond, the pipeline runs this once and repeats the row
   *  over the batch like cond_cat does. ref latents bf16 [B, 128, h, w] -> states
   *  bf16 [1, sum(h*w*4), 3072]. */
  at::Tensor preprocess_ref(const std::vector<at::Tensor> &ref_latents) const;

  /** The txt stream body shared by preprocess_txt and the distilled forward (which
   *  re-runs it every step with time 0 + the flow-map target in vec0). */
  at::Tensor txt_stream(const at::Tensor &context, const at::Tensor &vec0) const;

  /** The image_cond stream body shared by preprocess_ref and the distilled forward;
   *  the rope ids ride along for the joint sequence's image_cond span. */
  std::pair<at::Tensor, at::Tensor> ref_stream(const std::vector<at::Tensor> &ref_latents,
                                               const at::Tensor &vec0) const;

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
   *  shift | scale | gate, each (rows, 1, hidden) - one row per sample, or one total at
   *  batch 1. */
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
  bool flow_map_ = true;

  at::Tensor emb_in_image_, emb_in_cond_, txt_in_w_;
  at::Tensor time_in_1_, time_in_2_, ref_time_in_1_, ref_time_in_2_;
  at::Tensor early_image_, early_cond_, early_txt_;
  at::Tensor single_image_, single_cond_, single_txt_;
  at::Tensor final_ada_, final_lin_;
  std::vector<Block> image_blocks_, cond_blocks_, txt_blocks_, single_blocks_;
};

}  // namespace draw
