// Ported from ComfyUI comfy/ldm/qwen_image21/model.py (GPL-3.0).
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "quant.h"
#include "safetensors.h"

namespace draw {

/** CUDA-graph capture of the split target forward, one per conditioning branch; defined
 *  in dit.cpp (keeps the ATen/cuda headers out of dit.h). */
struct DiTGraph;

struct DiTConfig {
  int layers = 32;
  int heads = 32;
  int head_dim = 128;
  int in_ch = 64;
  int out_ch = 64;
  int ctx_dim = 4096;
  int mlp_ratio = 3;
  // model.py:214 EmbedND(dim=attention_head_dim, theta=10000, axes_dim=[16,56,56]).
  // The text encoder's rope theta is 5e6 and must not be mixed up with this one.
  std::array<int, 3> axes_dim{16, 56, 56};
  int rope_theta = 10000;
  double eps = 1e-6;
  QuantMode mode = QuantMode::INT8_MM;

  int inner() const { return heads * head_dim; }
};

/**
 * The rope position ids for one text run: all three axes carry the same running position
 * (model.py:277). Split out so the cross-check against Draw Things' expected values runs
 * through the same layout build_sequence uses.
 */
Tensor text_ids(int64_t pos, int64_t n, Device device);

/**
 * The rope position ids for one image block: (pos, row, column), with the row and column
 * ids centred on the target image (model.py:284-286).
 */
Tensor image_ids(int64_t pos, int64_t h, int64_t w, int64_t target_h, int64_t target_w,
                     Device device);

struct Segment {
  int64_t start = 0;
  int64_t end = 0;
  Tensor mask;  // bool [end-start, end]; undefined means fully visible
};

/** The prefix K/V cache (model.py's PoseBranchCache slots, default dtype): one entry per
 *  block holding stack([k, v], dim=1) over the prefix rows - text plus reference images,
 *  the step-independent part that modulates from t = 0. One slot per distinct
 *  conditioning; the values are raw bf16 both through put and take, so the store device
 *  is a performance choice only. */
struct PrefixKV {
  /** Per block: [B, 2, prefix_len, heads, head_dim]. */
  std::vector<Tensor> layers;
  int64_t prefix_len = 0;
  bool valid = false;
  /** Captured target forward for this branch. Armed after the branch's first cached
   *  forward (which doubles as the capture warmup), live after the second; the tensors it
   *  holds keep the sampler's whole run. Null when graphs are off (the default) or after
   *  a failed capture. */
  std::shared_ptr<DiTGraph> graph;
};

/** Opts the sampler into per-branch CUDA graph capture/replay (1.2-1.4 GB pool, zero
 *  measured speedup - round 28). Default off; wired to `--cuda-graph` in main. Must run
 *  before the first DiT forward: graph_wanted() caches its decision on first call. */
void set_cuda_graph_enabled(bool on);

/**
 * The causal mask for a text segment: True means "this query may attend this key". Keys run
 * over the whole sequence built so far, so the diagonal offset is the segment's start
 * (model.py:278).
 */
Tensor segment_mask(int64_t start, int64_t end, Device device);

/**
 * Qwen-Image-2.1's DiT.
 *
 * q/k/v stay in (B, N, heads, head_dim) throughout, like the reference: the rope table is
 * laid out as (1, N, 1, head_dim/2, 2, 2) to broadcast against that layout, and only the
 * SDPA call transposes to (B, heads, N, head_dim).
 */
class DiT {
 public:
  DiT(const DiTConfig &config, Device device, const SafeFile &weights);

  struct Sequence {
    Tensor hidden;
    Tensor pe;
    std::vector<Segment> segments;
    int64_t prefix_len = 0;
  };

  /** Text first, then each reference image at its slot, then the target image. */
  Sequence build_sequence(const Tensor &x, const Tensor &context,
                          const std::vector<Tensor> &ref_latents,
                          const std::vector<int> &image_slots) const;

  /** x [B,in_ch,H,W] bf16, t [B] (the sigma itself), context [B,S,ctx_dim] fp32 or bf16.
   *  With a cache: the first call computes the prefix pass (text + reference rows, all
   *  segments but the target) and fills it, then every call runs the target rows against
   *  the cached prefix K/V - the 1d61dcc3 split. Without one: the full-sequence forward
   *  (the 0.36.0 semantics, which the alignment fixtures still pin). */
  Tensor forward(const Tensor &x, const Tensor &t, const Tensor &context,
                 const std::vector<Tensor> &ref_latents = {},
                 const std::vector<int> &image_slots = {},
                 PrefixKV *cache = nullptr) const;

  const DiTConfig &config() const { return config_; }

 private:
  /** The eager body of forward(); forward() wraps it with the CUDA-graph staging and
   *  capture. prof runs the per-phase device synchronizations, which must never happen
   *  inside a capture. */
  Tensor forward_impl(const Tensor &x, const Tensor &t, const Tensor &context,
                      const std::vector<Tensor> &ref_latents,
                      const std::vector<int> &image_slots, PrefixKV *cache,
                      bool prof) const;
  struct Block {
    // INT8_MM carries the packed [3*inner, inner] q|k|v projection; DEQUANT keeps the
    // three linears separate because a wider bf16 GEMM is not bitwise-safe.
    QuantLinear to_qkv, to_q, to_k, to_v, to_out, gate_up, out;
    Tensor norm_q, norm_k;
    /** [.., inner] -> [.., 3*inner] with the last dimension ordered q|k|v. */
    Tensor qkv(const Tensor &x) const {
      if (to_qkv.w.defined()) return to_qkv.forward(x);
      return cat({to_q.forward(x), to_k.forward(x), to_v.forward(x)}, -1);
    }
  };

  /** One attention: per-segment block-causal SDPA over the pass's own rows. kv_out, when
   *  set, receives stack([k, v], 1) of the pass's rope'd K and raw V (model.py's
   *  cache.put payload). */
  Tensor attention(const Block &block, const Tensor &x, const Tensor &pe,
                   const std::vector<Segment> &segments,
                   Tensor *kv_out = nullptr) const;
  /** Target rows against the cached prefix: one full SDPA over cat([prefix_k, k], 1)
   *  (model.py's prefix_cached_attention). */
  Tensor attention_cached(const Block &block, const Tensor &x, const Tensor &pe,
                          const Tensor &prefix_kv) const;
  Tensor modulated_norm(const Tensor &x, const std::pair<Tensor, Tensor> &scale,
                        int64_t prefix_len, const Tensor &zero) const;
  static Tensor gated_residual(const Tensor &x, const Tensor &y,
                               const std::pair<Tensor, Tensor> &gate,
                                   int64_t prefix_len);

  DiTConfig config_;
  Device device_;
  /** The shared capture pool id for this DiT generation (cond/uncond co-record). */
  mutable std::pair<uint64_t, uint64_t> graph_pool_{0, 0};

  Tensor img_in_w_;
  Tensor txt_norm_w_, txt_in_w_, txt_out_w_;
  Tensor time_lin1_w_, time_lin2_w_, modulation_w_;
  Tensor norm_out_w_, proj_out_w_;
  std::vector<Block> blocks_;
  /** Shared capture pool of the CUDA graphs of this generation's two branches; made on
   *  the first capture. A DiT lives for one generate() call, which is the pool's whole
   *  life - its id must never be captured into again after the graphs die. */

};

}  // namespace draw
