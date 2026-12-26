// The img2img VAE encoder against ComfyUI's captured reference latent (dump_vision.py
// captured vae.encode(s) on the grey1024 reference, raw mu before process_latent_in).
// Both sides compute the same ATen conv chain in bf16, so the residual is reduction-order.
#include <cmath>
#include <fstream>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "vae.h"
#include "safetensors.h"

namespace {
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
}  // namespace

TEST_CASE("the VAE encoder reproduces the reference latent") {
  const std::string large = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_vision.py)");
  draw::SafeFile fx(large);
  at::Tensor image_vl = fx.load("image_vl");  // (1024,1024,3) fp32 0-1
  at::Tensor want = fx.load("ref_latent");    // (1,64,64,64) fp32

  draw::VAEConfig cfg;
  draw::SafeFile weights("/home/yliu/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors");
  draw::VAE vae(cfg, at::Device(at::kCUDA), weights);

  // VAE.encode: HWC 0-1 -> CHW, RGB padded with opaque alpha, shifted to [-1, 1]
  // (sd.py:511-513 + the pad_channel_value=1.0 branch at sd.py:1150-1158).
  at::Tensor pixels = image_vl.permute({2, 0, 1}).unsqueeze(0).to(at::kCUDA);
  pixels = at::constant_pad_nd(pixels, {0, 0, 0, 0, 0, cfg.image_channels - pixels.size(1)}, 1.0);
  pixels = pixels * 2.0 - 1.0;

  at::Tensor mu = vae.encode(pixels);
  REQUIRE(sizes(mu) == sizes(want));
  // The python reference is bit-reproducible (three independent reruns measured 0.0:
  // fixture vs fullref ref_latent, fresh python encode vs fixture, sampler run-to-run;
  // ComfyUI only enables cudnn.benchmark under --fast, model_management.py:563-565).
  // The C++ port is expected to match BITWISE once every op form mirrors python. The
  // historically observed ~0.4% rel was not conv-chain noise: it was the attention
  // blocks feeding SDPA transposed views where ComfyUI's pytorch_attention forces
  // contiguous q/k/v (model.py:306-310) -- the math kernel's reduction order differs,
  // and the projection conv + every downstream stage amplify the residue.
  const double rel = drawtest::rel_err(mu.cpu(), want, 1e-6);
  MESSAGE("ref_latent rel err = " << rel << " (max abs " << drawtest::max_abs(mu.cpu(), want) << ")");
  CHECK(mu.cpu().equal(want));
}
