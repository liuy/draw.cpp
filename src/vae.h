// Ported from ComfyUI comfy/ldm/wan/vae2_2.py + comfy/ldm/wan/vae.py (GPL-3.0).
#pragma once

#include <functional>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "safetensors.h"

namespace draw {

/** Stage capture sink for decode(): mirrors the python hook dump's firing pattern (first
 *  firing plain, repeats "#k"; "in:<name>" precedes the module's own capture). */
using StageSink = std::function<void(const std::string &, const at::Tensor &)>;

/** Qwen-Image-2.1's VAE is a Wan 2.2 decoder with temporal kernel 1 and no patchify. */
struct VAEConfig {
  int z_dim = 64;
  int dec_dim = 144;
  int enc_dim = 96;  // ddconfig dim (sd.py:842, encoder.conv1.weight.shape[0])
  std::vector<int> dim_mult{1, 2, 4, 8, 8};
  // WanVAE.temperal_upsample is temperal_downsample reversed (vae2_2.py:686).
  std::vector<bool> temporal_upsample{true, true, true, false};
  std::vector<bool> temporal_downsample{false, true, true, true};
  int num_res_blocks = 2;
  int image_channels = 4;
  int patch_size = 1;
};

/** A conv weight plus optional bias; an undefined weight means identity. */
struct Conv {
  at::Tensor w, b;
};

/**
 * DupUp3D's channel-to-pixel scatter (vae2_2.py:288-327): x (B, in_dim, h, w) grows
 * out_dim * factor_t * factor_s^2 channels via repeat_interleave, the (f_t, f_s, f_s)
 * block scatters into the 2x grid, and first_chunk drops every temporal frame but the
 * last — t stays 1 end to end.
 */
at::Tensor dup_up_shortcut(const at::Tensor &x, int64_t out_dim, int64_t factor_t);

/**
 * Image decode only: AutoencoderKLWan.decode's `z.ndim == 4` branch
 * (vae2_2.py:741-744), which is the feat_cache=None path.
 *
 * With temporal_kernel=1 the checkpoint's conv weights are all (C_out, C_in, 1, kh, kw)
 * and the temporal axis stays 1 end to end. The backbone CausalConv3d ops still run in
 * 5-D (ops.py:613-622's causal_zero fast path slices the weight and calls F.conv3d with
 * only spatial padding), so decode keeps tensors 5-D and mirrors that call form: on the
 * old 4-D chain the first conv matched bitwise at 64 channels but the 1152-wide middle
 * diverged (the vae.safetensors stage fixture measured both).
 * DupUp3D is the one place where the temporal axis is not trivial: it expands to
 * factor_t frames and first_chunk keeps only the last one.
 *
 * The feat_cache=None decode also runs every ResidualBlock / upsample-Resample /
 * DupUp shortcut through strip_apply (vae2_2.py:121-143): blocks whose
 * numel*scale^2 crosses 2^24 are computed in row strips with halo rows, so the convs
 * see smaller problems than the full image -- mirrored exactly, halo and all.
 */
class VAE {
 public:
  VAE(const VAEConfig &config, at::Device device, SafeFile &weights);

  /** (1, z_dim, h, w) latent -> (1, image_channels, h*16, w*16) image in [-1, 1]. */
  at::Tensor decode(const at::Tensor &z) const;
  /** decode() with the stage sink wired at the same module boundaries the python hook
   *  dump records (dump_vae_decode_stages.py). */
  at::Tensor decode(const at::Tensor &z, const StageSink &sink) const;

  /** [1, C<=image_channels, H, W] in [0, 1] -> mu (1, z_dim, H/16, W/16), the raw
   *  WanVAE.encode single-image output before process_latent_in. RGB inputs get an
   *  opaque alpha channel (sd.py:1150-1158, pad_channel_value = 1.0). The encoder runs
   *  5-D with the temporal axis at 1: AvgDown3D needs the axis for its zero pad. */
  at::Tensor encode(const at::Tensor &image) const;
  /** encode() with the stage sink wired at the coarse boundaries dump_vae_encode_stages.py
   *  records ("input", "encoder.conv1", "downsamples.i", "middle.i", "encoder",
   *  "encoder.head.2", "conv1", "mu"). */
  at::Tensor encode(const at::Tensor &image, const StageSink &sink) const;

  int upscale() const { return 1 << (static_cast<int>(config_.dim_mult.size()) - 1); }

  struct ResBlock {
    at::Tensor g0, g3;
    Conv c2, c6;
    Conv shortcut;
  };
  struct UpGroup {
    std::vector<ResBlock> blocks;
    Conv resample;              // empty for the last group
    bool up = false;
    int factor_t = 1;           // DupUp3D's temporal factor; only used when up
    int in_dim = 0, out_dim = 0;
  };
  struct DownGroup {
    std::vector<ResBlock> blocks;
    Conv resample;              // pad + strided conv, empty for the last group
    int factor_t = 1;           // AvgDown3D's temporal factor
    int in_dim = 0, out_dim = 0;
  };

  at::Tensor conv(const Conv &c, const at::Tensor &x, int pad) const;

  VAEConfig config_;
  at::Device device_;
  at::ScalarType dtype_{at::kBFloat16};
  std::vector<int> dims_;

  Conv conv2_, conv1_, head_conv_, attn_qkv_, attn_proj_;
  at::Tensor head_gamma_, attn_gamma_;
  ResBlock middle_[2];
  std::vector<UpGroup> up_;

  // Encoder side (Encoder3d, vae2_2.py:422-538). Same ResBlock layout as the decoder but
  // run 5-D; mu_conv_ is WanVAE.conv1, the mean/log-variance split.
  at::Tensor enc_res_block(const ResBlock &block, const at::Tensor &x, const std::string &p,
                           const StageSink &sink = nullptr) const;
  at::Tensor enc_res_chain(const ResBlock &block, const at::Tensor &x, const std::string &p,
                           const StageSink &sink) const;
  at::Tensor enc_attention(const at::Tensor &x, const StageSink &sink = nullptr) const;
  /** AvgDown3D (vae2_2.py:234-274): zero-pad the temporal axis to a multiple of factor_t,
   *  then channel-average each (factor_t, factor_s, factor_s) block. */
  at::Tensor avg_down(const at::Tensor &x, int64_t out_dim, int64_t factor_t, int64_t factor_s) const;

  Conv enc_conv1_, mu_conv_, enc_head_conv_, enc_attn_qkv_, enc_attn_proj_;
  at::Tensor enc_head_gamma_, enc_attn_gamma_;
  ResBlock enc_middle_[2];
  std::vector<DownGroup> down_;

  // Decoder internals (Decoder3d, vae2_2.py:541-650), each mirroring one python module's
  // forward so the stage sink sits at the exact hook boundaries.
  at::Tensor dec_res_block(const ResBlock &block, const at::Tensor &x, const std::string &name,
                           const StageSink &sink) const;
  at::Tensor dec_res_chain(const ResBlock &block, const at::Tensor &x, const std::string &name,
                           const StageSink &sink) const;
  at::Tensor dec_up_group(const UpGroup &group, const at::Tensor &x, const std::string &name,
                          const StageSink &sink) const;
  at::Tensor dec_resample(const UpGroup &group, const at::Tensor &x, const std::string &name,
                          const StageSink &sink) const;
  at::Tensor dec_resample_chain(const UpGroup &group, const at::Tensor &x, const std::string &name,
                                const StageSink &sink) const;
  void dec_dup_up(const UpGroup &group, const at::Tensor &x, const at::Tensor &main,
                  const std::string &name, const StageSink &sink) const;
  at::Tensor dec_attention(const at::Tensor &x, const std::string &name, const StageSink &sink) const;
  at::Tensor dec_conv(const Conv &c, const at::Tensor &x, int64_t pad) const;
};

}  // namespace draw
