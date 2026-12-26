// Ported from ComfyUI comfy/text_encoders/qwen35.py:460-694 (Qwen35VisionModel) and
// qwen_vl.py:9-88 (process_qwen2vl_images) + qwen3vl.py:25-47 (deepstack merger) (GPL-3.0):
// the Qwen3-VL-8B vision tower, BF16 checkpoint weights computed in fp32 (ComfyUI casts
// the plain-ops modules to the fp32 input dtype, and bf16 -> fp32 is exact).
#pragma once

#include <utility>
#include <vector>

#include <torch/torch.h>

#include "safetensors.h"

namespace draw {

struct VisionConfig {
  int hidden = 1152;
  int out_hidden = 4096;
  int intermediate = 4304;
  int heads = 16;
  int depth = 27;
  int patch_size = 16;
  int temporal_patch_size = 2;
  int in_channels = 3;
  int spatial_merge = 2;
  int num_position_embeddings = 2304;  // 48 x 48 learned grid
  // qwen3vl.py:16: the tower blocks whose outputs feed the deepstack mergers.
  std::vector<int> deepstack_indexes = {8, 16, 24};

  int head_dim() const { return hidden / heads; }
  int grid_per_side() const { return 48; }
};

/** process_qwen2vl_images with the Qwen3-VL normalization (qwen3vl.py:65, mean/std 0.5):
 *  image [1, H, W, 3] fp32 0-1 -> patches [grid_t*grid_h*grid_w, 1536] fp32 and the
 *  (n_images, 3) int64 grid_thw (row = t, h, w). Resizes to multiples of patch*merge (32)
 *  with bilinear, clamped to [3136, 12845056] pixels. */
std::pair<at::Tensor, at::Tensor> vision_preprocess(const at::Tensor &image,
                                                    const VisionConfig &cfg);

struct VisionOutput {
  at::Tensor merged;                  // (n_merged, out_hidden) fp32, 2x2-merged patches
  std::vector<at::Tensor> deepstack;  // one entry per deepstack_indexes, (n_merged, out_hidden)
};

/** qwen_vl.py:91-114 for exactly one image span: (3, S) T/H/W MRoPE position ids over the
 *  full prompt sequence with the span spliced in at `start`. `size` is the span's token
 *  count (the MERGED rows, not the patch grid area); text runs sequentially, the span
 *  carries grid positions, and everything after restarts at start + max(grid)//2 - the
 *  vision rows advance the position by the merged grid's longest side, not by size. */
at::Tensor vision_mrope_position_ids(int64_t seq, int64_t start, int64_t size, const at::Tensor &grid,
                                     at::Device device);

class Qwen3VLVisionModel {
 public:
  Qwen3VLVisionModel(const VisionConfig &cfg, at::Device device, const SafeFile &weights);

  VisionOutput forward(const at::Tensor &patches, const at::Tensor &grid) const;

 private:
  at::Tensor deepstack_merger(int i, const at::Tensor &x) const;

  VisionConfig cfg_;
  at::Device device_;
  at::Tensor patch_w_, patch_b_;  // conv3d [hidden, 3, tps, ps, ps], stride = kernel
  at::Tensor pos_embed_;          // [grid_per_side^2, hidden]
  struct Block {
    at::Tensor norm1_w, norm1_b, norm2_w, norm2_b;
    at::Tensor qkv_w, qkv_b, proj_w, proj_b;
    at::Tensor fc1_w, fc1_b, fc2_w, fc2_b;
  };
  std::vector<Block> blocks_;
  struct Merger {  // main merger: LayerNorm over `hidden` BEFORE the 2x2 reshape
    at::Tensor norm_w, norm_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  Merger merger_;
  std::vector<Merger> deepstack_mergers_;  // norm over the merged 4608 (postshuffle)
};

}  // namespace draw
