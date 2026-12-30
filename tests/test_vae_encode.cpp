// The img2img VAE encoder against ComfyUI's captured reference latent (dump_vision.py
// captured vae.encode(s) on the grey1024 reference, raw mu before process_latent_in).
// Both sides compute the same ATen conv chain in bf16, so the residual is reduction-order.
#include <algorithm>
#include <set>
#include <cmath>
#include <fstream>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;
#include "qwen_vae.h"
#include "safetensors.h"

namespace {
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }
}  // namespace

TEST_CASE("the VAE encoder reproduces the reference latent") {
  const std::string large = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_vision.py)");
  draw::SafeFile fx(large);
  at::Tensor image_vl = A(fx.load("image_vl"));  // (1024,1024,3) fp32 0-1
  at::Tensor want = A(fx.load("ref_latent"));    // (1,64,64,64) fp32

  draw::VAEConfig cfg;
  draw::SafeFile weights("/home/yliu/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors");
  draw::VAE vae(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  // VAE.encode: HWC 0-1 -> CHW, RGB padded with opaque alpha, shifted to [-1, 1]
  // (sd.py:511-513 + the pad_channel_value=1.0 branch at sd.py:1150-1158).
  at::Tensor pixels = image_vl.permute({2, 0, 1}).unsqueeze(0).to(at::kCUDA);
  pixels = at::constant_pad_nd(pixels, {0, 0, 0, 0, 0, cfg.image_channels - pixels.size(1)}, 1.0);
  pixels = pixels * 2.0 - 1.0;

  at::Tensor mu = A(vae.encode(D(pixels)));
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

TEST_CASE("the staged encode matches the python hook dump stage by stage") {
  // Same pattern as the decode-side stage diff: run the encode with the sink wired at
  // the coarse module boundaries and diff every firing against
  // dump_vae_encode_stages.py's capture. Gate: DRAW_VAE_STAGE_REF=<py.safetensors>.
  const char *ref_path = std::getenv("DRAW_VAE_STAGE_REF");
  if (ref_path == nullptr) {
    std::printf("DRAW_VAE_STAGE_REF unset; skipping the per-stage encode diff\n");
    return;
  }
  const std::string large = drawtest::fixture_dir() + "/large/vision.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_vision.py)");
  draw::SafeFile fx(large);
  at::Tensor image_vl = A(fx.load("image_vl"));

  draw::VAEConfig cfg;
  draw::SafeFile weights("/home/yliu/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors");
  draw::VAE vae(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);
  draw::SafeFile ref(ref_path);

  at::Tensor pixels = image_vl.permute({2, 0, 1}).unsqueeze(0).to(at::kCUDA);
  pixels = at::constant_pad_nd(pixels, {0, 0, 0, 0, 0, cfg.image_channels - pixels.size(1)}, 1.0);
  pixels = pixels * 2.0 - 1.0;

  int checked = 0, bad = 0;
  std::vector<std::string> fired;
  // dump_vae_encode_stages.py keeps only the FIRST firing per name (strip repeats are
  // dropped), so compare the first firing of each name and skip the repeats.
  std::set<std::string> compared;
  const auto sink = [&](const std::string &name, const at::Tensor &t) {
    fired.push_back(name);
    if (!compared.insert(name).second) return;
    if (!ref.has(name)) {
      MESSAGE("MISSING IN REF: " << name << " shape " << t.sizes());
      bad++;
      return;
    }
    at::Tensor want = A(ref.load(name));
    at::Tensor got = t.cpu().to(at::kFloat);
    checked++;
    if (got.sizes() != want.sizes()) {
      MESSAGE("SHAPE MISMATCH: " << name << " got " << got.sizes() << " want " << want.sizes());
      bad++;
      return;
    }
    if (!got.equal(want)) {
      MESSAGE("BITWISE MISMATCH: " << name << " max abs " << drawtest::max_abs(got, want)
                                   << " rel " << drawtest::rel_err(got, want, 1e-6));
      bad++;
    }
  };
  vae.encode(D(pixels), [&sink](const std::string &n, const draw::Tensor &t) { sink(n, A(t)); });
  for (const draw::SafeTensor &st : ref.tensors()) {
    // "ref_latent" is the fp32 pipeline-level capture; the rest must all fire.
    if (st.key == "ref_latent") continue;
    if (std::find(fired.begin(), fired.end(), st.key) == fired.end()) {
      MESSAGE("NOT FIRED BY C++: " << st.key);
      bad++;
    }
  }
  MESSAGE("compared " << checked << " firings, " << bad << " bad");
  CHECK(bad == 0);
}
