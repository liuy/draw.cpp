// Step 7: the Wan 2.2 decoder chain — checkpoint structure, the DupUp3D scatter, and
// stage-by-stage + full-size decodes against ComfyUI's own (tools/align/dump_vae.py,
// dump_sample.py).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "qwen_vae.h"
#include "ops.h"
#include "pipeline.h"
#include "safetensors.h"

namespace {

const char *VAE_PATH = "/home/yliu/apps/ComfyUI/models/vae/qwen_image_2.1_vae_bf16.safetensors";

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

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
  draw::VAE vae(cfg, drawtest::Dev(at::Device(at::kCPU)), f);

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
    at::Tensor got = A(draw::dup_up_shortcut(D(x), 1, ft));
    at::Tensor want = ref_dup_up(x, 1, ft);
    INFO("factor_t=" << ft);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    CHECK(sizes(got) == std::vector<int64_t>({1, 1, 8, 8}));
  }
}

TEST_CASE("the staged decode matches the python hook dump op by op") {
  // Investigation gate for dump_vae_decode_stages.py's per-op captures: run the decode
  // with the stage sink and diff every firing against the python reference (same names,
  // same "#k" firing suffixes, "in:" keys for module inputs). A 64x1024 decode dumps
  // ~50 GB, so the reference is streamed from the mmap one key at a time.
  const char *ref_path = std::getenv("DRAW_VAE_STAGE_REF");
  if (ref_path == nullptr) {
    std::printf("DRAW_VAE_STAGE_REF unset; skipping the per-op stage diff\n");
    return;
  }
  const std::string latent_path = drawtest::fixture_dir() + "/large/vae_decode.safetensors";
  std::ifstream probe(latent_path);
  REQUIRE_MESSAGE(probe, "missing fixture: " << latent_path);
  draw::SafeFile fx(latent_path);
  draw::SafeFile wf(VAE_PATH);
  draw::VAE vae(draw::VAEConfig{}, draw::kCUDA, wf);
  draw::SafeFile ref(ref_path);

  int checked = 0, bad = 0;
  std::vector<std::string> fired;
  // The python dump counts FIRINGS per module (the output capture advances the counter,
  // the "in:" view shares its suffix), so "in:conv2"/"conv2", "conv2#1" on repeats.
  std::map<std::string, int64_t> counts;
  const auto resolve = [&](const std::string &name) {
    const bool is_input = name.rfind("in:", 0) == 0;
    const std::string base = is_input ? name.substr(3) : name;
    const int64_t k = counts[base];
    std::string s = base;
    if (k != 0) s += "#" + std::to_string(k);
    if (!is_input) counts[base] = k + 1;
    return (is_input ? "in:" : "") + s;
  };
  const auto sink = [&](const std::string &name, const at::Tensor &t) {
    static const bool trace = std::getenv("DRAW_VAE_TRACE") != nullptr;
    if (trace) std::printf("[vae-trace] %s\n", name.c_str());
    const std::string key = resolve(name);
    fired.push_back(key);
    if (!ref.has(key)) {
      MESSAGE("MISSING IN REF: " << key << " shape " << t.sizes());
      bad++;
      return;
    }
    at::Tensor want = A(ref.load(key));
    at::Tensor got = t.cpu();
    checked++;
    if (got.sizes() != want.sizes() ||
        static_cast<int>(got.scalar_type()) != static_cast<int>(want.scalar_type())) {
      MESSAGE("SHAPE/DTYPE MISMATCH: " << key << " got " << got.sizes() << " want "
                                       << want.sizes());
      bad++;
      return;
    }
    if (!got.equal(want)) {
      const double e = drawtest::rel_err(got, want, 1e-6);
      MESSAGE("BITWISE MISMATCH: " << key << " rel err " << e);
      bad++;
    }
  };
  at::Tensor img = A(vae.decode(D(A(fx.load("latent"))), [&sink](const std::string &n, const draw::Tensor &t) { sink(n, A(t)); }));
  for (const draw::SafeTensor &st : ref.tensors()) {
    // "z"/"out"/"final" belong to the python wrapper's own captures: the C++ decode's
    // return value IS "out" and "final" is the pipeline-level fp32 process_output image.
    if (st.key == "out" || st.key == "final") continue;
    if (std::find(fired.begin(), fired.end(), st.key) == fired.end()) {
      MESSAGE("NOT FIRED BY C++: " << st.key);
      bad++;
    }
  }
  MESSAGE("compared " << checked << " firings, " << bad << " bad");
  CHECK(bad == 0);
}

TEST_CASE("decode reproduces the python reference's raw output bitwise") {
  // vae_decode.safetensors comes from tools/align/dump_vae_decode_stages.py: "latent" is
  // the frozen final sampler latent (fp32, post process_latent_out), "out" is WanVAE.decode's
  // raw bf16 image before sd.py's fp32 copy + process_output. The sampler forward chain is
  // already bitwise, so the decode is the last delta on the road to byte-identical PNGs.
  const std::string path = drawtest::fixture_dir() + "/large/vae_decode.safetensors";
  std::ifstream probe(path);
  REQUIRE_MESSAGE(probe, "missing fixture: " << path << " (run tools/align/dump_vae_decode_stages.py)");
  draw::SafeFile fx(path);
  draw::SafeFile wf(VAE_PATH);
  draw::VAE vae(draw::VAEConfig{}, draw::kCUDA, wf);

  at::Tensor got;
  if (std::getenv("DRAW_VAE_TRACE") != nullptr) {
    // Same values, but every module firing is announced so a crash mid-decode points at
    // the op that follows the last firing.
    const auto trace_sink = [](const std::string &name, const at::Tensor &) {
      std::printf("[vae-trace] %s\n", name.c_str());
      std::fflush(stdout);
    };
    got = A(vae.decode(D(A(fx.load("latent"))), [&trace_sink](const std::string &n, const draw::Tensor &t) { trace_sink(n, A(t)); }));
  } else {
    got = A(vae.decode(D(A(fx.load("latent")))));
  }
  at::Tensor want = A(fx.load("out"));
  REQUIRE(sizes(got) == sizes(want));
  // doctest cannot stringify at::ScalarType (see AGENTS.md); cast to int.
  REQUIRE(static_cast<int>(got.scalar_type()) == static_cast<int>(want.scalar_type()));
  MESSAGE("rel err = " << drawtest::rel_err(got.cpu(), want.cpu(), 1e-6));
  CHECK(got.cpu().equal(want.cpu()));
}

TEST_CASE("decoding the sampler latents reproduces ComfyUI's PNG bytes") {
  // The terminal gate: decode is bitwise AND the PNG encoder is PIL-identical, so the
  // emitted bytes must equal the python fixture PNGs (dump_sample.py save_png's RGBA
  // uint8 rounding + PIL compression). txt2img and img2img both had decode residuals.
  draw::SafeFile wf(VAE_PATH);
  struct Case {
    const char *latent_fixture;
    const char *latent_key;
    const char *png;
  };
  const std::string large = drawtest::fixture_dir() + "/large/";
  const std::vector<Case> cases = {
      {"full_latent.safetensors", "latent", "baseline.png"},
      {"fullref_latent.safetensors", "latent", "baseline_ref.png"},
  };
  for (const Case &tc : cases) {
    CAPTURE(tc.png);
    const std::string latent_path = large + tc.latent_fixture;
    std::ifstream probe(latent_path);
    REQUIRE_MESSAGE(probe, "missing fixture: " << latent_path << " (run tools/align/dump_sample.py)");
    draw::SafeFile fx(latent_path);
    draw::VAE vae(draw::VAEConfig{}, draw::kCUDA, wf);

    at::Tensor img = A(vae.decode(D(A(fx.load(tc.latent_key))))).to(at::kFloat).cpu();
    img = img.add_(1.0).div_(2.0).clamp_(0.0, 1.0);  // sd.py:513 process_output
    REQUIRE(sizes(img) == std::vector<int64_t>({1, 4, 1024, 1024}));
    const std::vector<uint8_t> got = draw::encode_png(D(img));

    const std::string png_path = large + tc.png;
    std::ifstream png_file(png_path, std::ios::binary);
    REQUIRE_MESSAGE(png_file, "cannot read " << tc.png);
    const std::vector<uint8_t> want((std::istreambuf_iterator<char>(png_file)),
                                    std::istreambuf_iterator<char>());
    REQUIRE(got.size() == want.size());
    size_t diff_off = got.size();
    for (size_t i = 0; i < got.size(); i++) {
      if (got[i] != want[i]) { diff_off = i; break; }
    }
    INFO("png " << tc.png << " size " << got.size() << " first diff at " << diff_off);
    CHECK(std::memcmp(got.data(), want.data(), got.size()) == 0);
  }
}
