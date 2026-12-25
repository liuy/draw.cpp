// Step 7: the Wan 2.2 decoder chain — checkpoint structure, the DupUp3D scatter, and
// stage-by-stage + full-size decodes against ComfyUI's own (tools/align/dump_vae.py,
// dump_sample.py).
#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "vae.h"
#include "ops.h"
#include "safetensors.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {

const char *VAE_PATH = "/home/yliu/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors";

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }

// vae2_2.py:308-329 transcribed in the 5-D layout the reference uses, as an independent
// oracle for dup_up_shortcut's 4-D version.
at::Tensor ref_dup_up(const at::Tensor &x, int64_t out_dim, int64_t factor_t) {
  const int64_t fs = 2;
  const int64_t repeats = out_dim * factor_t * fs * fs / x.size(1);
  at::Tensor r = x.repeat_interleave(repeats, 1).unsqueeze(2);  // (B, C, t=1, h, w)
  at::Tensor v = r.reshape({x.size(0), out_dim, factor_t, fs, fs, 1, x.size(2), x.size(3)});
  v = v.permute({0, 1, 5, 2, 6, 3, 7, 4}).contiguous();
  v = v.reshape({x.size(0), out_dim, factor_t, x.size(2) * fs, x.size(3) * fs});
  // first_chunk keeps only the last temporal frame (vae2_2.py:328-329).
  return v.slice(2, factor_t - 1, factor_t).squeeze(2);
}

// The group dimension chain (vae2_2.py:566-597, confirmed by Draw Things'
// decoderChannels = [1152,1152,576,288,144]).
const std::vector<std::pair<int, int>> kGroups = {
    {1152, 1152}, {1152, 1152}, {1152, 576}, {576, 288}, {288, 144},
};

}  // namespace

TEST_CASE("the decoder chain matches the checkpoint's structure") {
  draw::SafeFile f(VAE_PATH);
  draw::VAEConfig cfg;
  draw::VAE vae(cfg, at::kCPU, f);

  REQUIRE(vae.up_.size() == 5);
  for (size_t i = 0; i < kGroups.size(); i++) {
    INFO("group " << i);
    CHECK_EQ(vae.up_[i].in_dim, kGroups[i].first);
    CHECK_EQ(vae.up_[i].out_dim, kGroups[i].second);
    // up_flag = i != len(dim_mult)-1: groups 0-3 resample, group 4 does not.
    CHECK(vae.up_[i].resample.w.defined() == (i < 4));
    // temperal_upsample = [T,T,T,F] reversed: factor 2 for groups 0-2, 1 for group 3.
    CHECK_EQ(vae.up_[i].factor_t, i < 3 ? 2 : 1);
  }

  // time_conv exists in the checkpoint only for the temporal groups and is never loaded
  // (the whole upsample3d time branch lives behind feat_cache != None).
  for (int i = 0; i < 5; i++) {
    const std::string p = "decoder.upsamples." + std::to_string(i) + ".upsamples.3.time_conv.weight";
    CHECK(f.has(p) == (i < 3));
  }

  // Shortcut convs exist exactly where the width changes: block 0 of groups 2/3/4.
  for (size_t i = 0; i < kGroups.size(); i++) {
    for (int j = 0; j < 3; j++) {
      const bool want = j == 0 && kGroups[i].first != kGroups[i].second;
      CHECK(vae.up_[i].blocks[j].shortcut.w.defined() == want);
    }
  }
  // middle is 1152 wide end to end: no shortcut convs there.
  for (int i = 0; i < 2; i++) CHECK_FALSE(vae.middle_[i].shortcut.w.defined());
}

TEST_CASE("dup_up_shortcut equals the 5-D reference transcription") {
  // in_dim 4 divides out_dim * factor_t * fs * fs for both factors, so repeats is whole,
  // and the interleaved channel blocks carry distinct values so a wrong layout cannot alias.
  at::Tensor x = at::arange(4 * 4 * 4, at::kFloat).reshape({1, 4, 4, 4});
  for (int64_t ft : {2, 1}) {
    at::Tensor got = draw::dup_up_shortcut(x, 1, ft);
    at::Tensor want = ref_dup_up(x, 1, ft);
    INFO("factor_t=" << ft);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    CHECK(sizes(got) == std::vector<int64_t>({1, 1, 8, 8}));
  }
}

TEST_CASE("decode's stages match ComfyUI's hooked decoder") {
  const std::string path = drawtest::fixture_dir() + "/large/vae.safetensors";
  std::ifstream probe(path);
  REQUIRE_MESSAGE(probe, "missing fixture: " << path << " (run tools/align/dump_vae.py)");
  draw::SafeFile fx(path);
  draw::SafeFile wf(VAE_PATH);
  draw::VAE vae(draw::VAEConfig{}, at::Device(at::kCUDA), wf);

  at::Tensor x = fx.load("latent").to(at::kBFloat16).to(at::kCUDA);
  // 0.15, not tighter: ComfyUI's 5-D tensors reduce the RMS norm with a different kernel
  // config than our 4-D ones, so a 1-ulp bf16 difference enters at the first norm and
  // compounds through ~15 convs (measured 0.0079 -> 0.085 on the random fixture latent;
  // the real acceptance latent decodes at 56.7 dB, i.e. at the PNG quantization ceiling).
  // A structural bug — a wrong width pair, a missing shortcut, a bad scatter — is O(1).
  constexpr double kStageRelErr = 0.15;
  const auto check = [&](const at::Tensor &got, const char *key) {
    at::Tensor want = fx.load(key).to(at::kBFloat16).to(at::kCUDA);
    const double e = drawtest::rel_err(got, want, 1e-6);
    MESSAGE(std::string(key), " rel err = ", e);
    CHECK(e <= kStageRelErr);
  };

  auto conv = [&](const draw::Conv &c, const at::Tensor &t, int pad) {
    return vae.conv(c, t, pad);
  };

  at::Tensor h = conv(vae.conv2_, x, 0);
  h = conv(vae.conv1_, h, 1);
  check(h, "stage_conv1");
  h = vae.res_block(vae.middle_[0], h);
  check(h, "stage_middle0");
  h = vae.attention(h);
  check(h, "stage_middle1");
  h = vae.res_block(vae.middle_[1], h);
  check(h, "stage_middle");
  for (size_t i = 0; i < vae.up_.size(); i++) {
    const draw::VAE::UpGroup &g = vae.up_[i];
    at::Tensor main = h;
    for (const draw::VAE::ResBlock &rb : g.blocks) main = vae.res_block(rb, main);
    if (g.resample.w.defined()) {
      main = at::_upsample_nearest_exact2d(main, at::IntArrayRef{main.size(2) * 2, main.size(3) * 2},
                                           std::nullopt);
      main = conv(g.resample, main, 1);
    }
    if (g.resample.w.defined()) main = main + draw::dup_up_shortcut(h, g.out_dim, g.factor_t);
    h = main;
    check(h, ("stage_up" + std::to_string(i)).c_str());
  }
  h = draw::vae_rms_norm(h, vae.head_gamma_, 144.0);
  h = at::silu(h);
  h = conv(vae.head_conv_, h, 1);
  check(h, "stage_head");
  // patch_size 1 makes unpatchify the identity: the head output IS the image.
  check(h, "image");
}

TEST_CASE("decoding the acceptance latent reproduces the ComfyUI PNG") {
  const std::string path = drawtest::fixture_dir() + "/large/full_latent.safetensors";
  const std::string png_path = drawtest::fixture_dir() + "/large/baseline.png";
  std::ifstream probe(path);
  REQUIRE_MESSAGE(probe, "missing fixture: " << path << " (run tools/align/dump_sample.py)");
  draw::SafeFile fx(path);
  draw::SafeFile wf(VAE_PATH);
  draw::VAE vae(draw::VAEConfig{}, at::Device(at::kCUDA), wf);

  at::Tensor img = vae.decode(fx.load("latent")).to(at::kFloat).cpu();
  img = (img + 1.0) / 2.0;  // sd.py process_output; clamp after the comparison anyway
  REQUIRE(sizes(img) == std::vector<int64_t>({1, 4, 1024, 1024}));

  int w = 0, h = 0, comp = 0;
  unsigned char *ref = stbi_load(png_path.c_str(), &w, &h, &comp, 4);
  REQUIRE_MESSAGE(ref, "cannot read " << png_path);
  REQUIRE(w == 1024);
  REQUIRE(h == 1024);
  at::Tensor ref_img =
      at::from_blob(ref, {h, w, 4}, at::TensorOptions().dtype(at::kByte)).to(at::kFloat) / 255.0;  // HWC RGBA in [0,1]
  at::Tensor got_rgb = img.squeeze(0).slice(0, 0, 3).clamp(0.0, 1.0);   // CHW RGB
  at::Tensor ref_rgb = ref_img.permute({2, 0, 1}).slice(0, 0, 3);
  const double p = drawtest::psnr(got_rgb, ref_rgb);
  MESSAGE("RGB PSNR vs baseline.png = " << p << " dB");
  stbi_image_free(ref);
  CHECK(p >= 40.0);
}
