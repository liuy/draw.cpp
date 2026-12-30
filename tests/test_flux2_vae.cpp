// FLUX.2 VAE decode (the FLUX.3 Klein VAE) against ComfyUI's own decode of the anchor
// latent (tools/align/dump_flux2_vae.py): every stage bitwise, then the SaveImage PNG
// bytes md5-equal to the anchor rendered by the real server.
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "flux2_vae.h"
#include "pipeline.h"
#include "safetensors.h"

namespace {
const char *VAE_PATH = "/home/yliu/.gbot/plugins/data/draw/models/vae/flux2-vae.safetensors";
// The anchor this fixture set was dumped against rides in the tree's tokens.json, so
// the gate follows the 2-step anchor the set was dumped against.
const char *ANCHOR_LATENT = "/home/yliu/repos/ComfyUI-ref/anchors/klein_ref_s7.safetensors";
const char *ANCHOR_PNG = "/home/yliu/repos/ComfyUI-ref/anchors/klein_ref_s7.png";
std::string anchor_latent() {
  return drawtest::load_json("flux3/tokens.json")
      .value("anchor_safetensors", std::string(ANCHOR_LATENT));
}
std::string anchor_png() {
  return drawtest::load_json("flux3/tokens.json").value("anchor_png", std::string(ANCHOR_PNG));
}
const char *FIXTURE = "flux3/vae_decode.safetensors";
const char *PNG_META = "flux3/vae_png_meta.json";
}  // namespace

TEST_CASE("the flux2 decode chain matches ComfyUI bitwise at every stage") {
  const std::string fixture = drawtest::fixture_path(FIXTURE);
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture << " (run tools/align/dump_flux2_vae.py)");
  draw::SafeFile anchor(anchor_latent());
  at::Tensor latent = A(anchor.load("latent_tensor")).to(at::kFloat);
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 128, 64, 64}));

  draw::SafeFile fx(drawtest::fixture_path(FIXTURE));
  draw::SafeFile wf(VAE_PATH);
  draw::Flux2VAE vae(drawtest::Dev(at::Device(at::kCUDA)), wf);

  std::map<std::string, at::Tensor> stages;
  const draw::Flux2StageSink sink = [&](const std::string &name, const draw::Tensor &t) {
    stages[name] = A(t).detach().cpu().contiguous().clone();
  };
  at::Tensor img = A(vae.decode(D(latent), sink));

  for (const char *name : {"z16", "postq_in", "postq", "conv_in", "mid0", "attn", "mid1",
                           "up0_in", "up0_out", "up1_in", "up1_out", "up2_in", "up2_out",
                           "up3_in", "up3_out", "dec"}) {
    auto it = stages.find(name);
    REQUIRE_MESSAGE(it != stages.end(), "stage not captured: " << name);
    at::Tensor want = A(fx.load(name));
    INFO(name << " got " << drawtest::dtype_str(it->second.scalar_type()) << " "
              << it->second.sizes() << " want " << drawtest::dtype_str(want.scalar_type())
              << " " << want.sizes());
    REQUIRE(it->second.sizes() == want.sizes());
    REQUIRE(drawtest::dtype_str(it->second.scalar_type()) == drawtest::dtype_str(want.scalar_type()));
    const double e = drawtest::rel_err(it->second, want);
    MESSAGE(std::string(name) << " rel err = " << e);
    CHECK(it->second.equal(want));
  }
  // The returned image: fp32 BCHW on the CPU. VAE.decode applies process_output itself
  // (sd.py:1499's self.process_output inside the copy loop): (v + 1) / 2 clamped.
  REQUIRE(img.sizes() == std::vector<int64_t>({1, 3, 1024, 1024}));
  REQUIRE(drawtest::dtype_str(img.scalar_type()) == "Float");
  at::Tensor pixels = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0).permute({0, 2, 3, 1}).contiguous();
  CHECK(pixels.equal(A(fx.load("pixels"))));
}

TEST_CASE("the flux2 encode chain matches ComfyUI's vae.encode bitwise") {
  std::ifstream probe(drawtest::fixture_path("flux3/i2i.safetensors"));
  REQUIRE_MESSAGE(probe, "missing fixture: flux3/i2i.safetensors (run "
                         "tools/align/dump_flux3_i2i.py)");
  draw::SafeFile fx(drawtest::fixture_path("flux3/i2i.safetensors"));
  draw::SafeFile wf(VAE_PATH);
  draw::Flux2VAE vae(drawtest::Dev(at::Device(at::kCUDA)), wf);
  at::Tensor ref = A(fx.load("ref_lanczos"));  // [1, 836, 1254, 3] fp32 CPU 0-1
  REQUIRE(ref.sizes() == std::vector<int64_t>({1, 836, 1254, 3}));
  at::Tensor latent = A(vae.encode(D(ref)));
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 128, 52, 78}));
  // The ReferenceMultiLatent entry is deterministic (the gaussian takes the mean), so the
  // gate is bitwise like the decode's.
  const double e = drawtest::rel_err(latent.cpu(), A(fx.load("ref_latent_raw")));
  MESSAGE("encode rel err = " << e);
  CHECK(latent.cpu().equal(A(fx.load("ref_latent_raw"))));
}

TEST_CASE("the tiled decode reproduces the klein i2i anchor's tile math bitwise") {
  // The dev i2i anchor (77deb480) is the tiled decode - anchoring froze the OOM
  // fallback's bytes (its pixels in
  // the i2i fixture are decode_tiled_ of the i2i latent, so they gate the tile fusion
  // (three pass shapes, feather ramp, fp32 average /3) without a new dump. The untiled
  // leg of the same latent must differ - the two modes are distinct semantics.
  std::ifstream probe(drawtest::fixture_path("flux3/i2i.safetensors"));
  REQUIRE_MESSAGE(probe, "missing fixture: flux3/i2i.safetensors (run "
                         "tools/align/dump_flux3_i2i.py)");
  draw::SafeFile fx(drawtest::fixture_path("flux3/i2i.safetensors"));
  draw::SafeFile wf(VAE_PATH);
  draw::Flux2VAE vae(drawtest::Dev(at::Device(at::kCUDA)), wf);
  at::Tensor latent = A(fx.load("latent_raw"));
  REQUIRE(latent.sizes() == std::vector<int64_t>({1, 128, 104, 156}));

  at::Tensor tiled = A(vae.decode_tiled(D(latent))).add_(1.0).div_(2.0).clamp_(0.0, 1.0);
  at::Tensor u8_tiled = tiled.mul(255.0).clamp(0.0, 255.0).floor().to(at::kByte);
  at::Tensor want = A(fx.load("png_u8"));
  REQUIRE(want.sizes() == std::vector<int64_t>({1664, 2496, 3}));
  CHECK(u8_tiled.squeeze(0).permute({1, 2, 0}).contiguous().equal(want));

  at::Tensor untiled = A(vae.decode(D(latent))).add_(1.0).div_(2.0).clamp_(0.0, 1.0);
  at::Tensor u8_untiled = untiled.mul(255.0).clamp(0.0, 255.0).floor().to(at::kByte);
  CHECK_FALSE(u8_untiled.equal(u8_tiled));
}

TEST_CASE("the flux2 decode reproduces the anchor PNG bytes") {
  const std::string fixture = drawtest::fixture_path(FIXTURE);
  std::ifstream probe(fixture);
  REQUIRE_MESSAGE(probe, "missing fixture: " << fixture);
  draw::SafeFile fx(drawtest::fixture_path(FIXTURE));
  draw::SafeFile anchor(anchor_latent());
  draw::SafeFile wf(VAE_PATH);
  draw::Flux2VAE vae(drawtest::Dev(at::Device(at::kCUDA)), wf);
  at::Tensor img = A(vae.decode(D(A(anchor.load("latent_tensor")).to(at::kFloat))));

  // process_output (sd.py:540 default): (v + 1) / 2 clamped to [0, 1], in place.
  img = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);
  // SaveImage (nodes.py:1710-1712): 255. * image, clip, truncate toward zero.
  at::Tensor u8 = img.mul(255.0).clamp(0.0, 255.0).floor().to(at::kByte);
  CHECK(u8.squeeze(0).permute({1, 2, 0}).contiguous().equal(A(fx.load("png_u8"))));

  const nlohmann::json meta = drawtest::load_json(PNG_META);
  const std::vector<uint8_t> png =
      draw::encode_png(drawtest::D(img), /*compress_level=*/4, /*truncate=*/true,
                       {{"prompt", meta["prompt_text"].get<std::string>()}});

  // The acceptance gate: md5 against the anchor rendered by the real ComfyUI server.
  std::ifstream ref(anchor_png(), std::ios::binary);
  REQUIRE_MESSAGE(ref, "anchor PNG missing: " << anchor_png());
  std::vector<char> want((std::istreambuf_iterator<char>(ref)), std::istreambuf_iterator<char>());
  REQUIRE(png.size() == want.size());
  size_t first_bad = want.size();
  for (size_t i = 0; i < want.size(); i++) {
    if (png[i] != static_cast<uint8_t>(want[i])) {
      first_bad = i;
      break;
    }
  }
  MESSAGE("png bytes " << png.size() << ", first divergence at " << first_bad);
  CHECK(first_bad == want.size());
}
