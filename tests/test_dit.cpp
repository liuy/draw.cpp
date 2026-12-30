// Step 5 e2e-level check: one full 32-block DiT forward against ComfyUI's dumped tensors
// (tools/align/dump_dit.py: 8x8 latent, sigma = 1.0, real TE context, reference forward
// on cuda:0 unless DRAW_ALIGN_DEVICE=cpu).
// Both comparisons gate bitwise (AGENTS.md 数值对齐铁律): a wrong rope sign, an unclipped
// K/V segment or a swapped modulation split moves the output by orders of magnitude more,
// so this one comparison gates the whole DiT.
#include <fstream>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "qwen_dit.h"
#include "qwen_latent.h"
#include "safetensors.h"

namespace {

const char *DIT_PATH = "/home/yliu/apps/ComfyUI/models/diffusion_models/"
                        "qwen_image_2.1_int8_convrot.safetensors";

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("one DiT step on the GPU matches ComfyUI's reference forward") {
  const std::string large = drawtest::fixture_dir() + "/large/dit_step.safetensors";
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_dit.py)");

  draw::SafeFile f(large);
  at::Tensor x = A(f.load("x")).to(at::kBFloat16);
  at::Tensor context = A(f.load("context")).to(at::kBFloat16);
  at::Tensor t = A(f.load("timesteps")).to(at::kFloat);
  at::Tensor want_out = A(f.load("out")).to(at::kBFloat16);
  at::Tensor want_hidden = A(f.load("hidden")).to(at::kBFloat16);

  draw::DiTConfig cfg;
  REQUIRE_EQ(cfg.layers, 32);
  REQUIRE_EQ(cfg.inner(), 4096);
  draw::SafeFile weights(DIT_PATH);
  draw::DiT dit(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  // block0_in is exactly what build_sequence produces (dump_dit.py patches it), so a
  // failure here localises to txt_in/img_in/pe before the 32 blocks run.
  at::Tensor xc = x.to(at::kCUDA), cc = context.to(at::kCUDA);
  auto seq = dit.build_sequence(D(D(xc)), D(D(cc)), {}, {});
  MESSAGE("hidden bitwise: " << at::equal(A(seq.hidden).cpu(), want_hidden));
  CHECK(at::equal(A(seq.hidden).cpu(), want_hidden));

  at::Tensor out = A(dit.forward(D(xc), D(t.to(at::kCUDA)), D(cc)));
  REQUIRE(sizes(out) == drawtest::json_ints(drawtest::load_json("dit_meta.json")["out_shape"]));
  MESSAGE("out bitwise: " << at::equal(out.cpu(), want_out) << " maxabs "
          << (out.cpu().to(at::kFloat) - want_out.to(at::kFloat)).abs().max().item<double>());
  CHECK(at::equal(out.cpu(), want_out));
}

TEST_CASE("the prefix-KV split step matches ComfyUI's cached forward bitwise") {
  // tools/align/dump_dit_prefix.py: the sampler's own step 1 (cond branch, cache miss:
  // the 52-row prefix pass fills the K/V, then the target pass runs against it) and
  // step 2 (cache hit: target rows only). The K/V comparisons gate the whole prefix
  // chain - layer i's K/V are computed from the prefix states after blocks 0..i-1, so
  // a divergence anywhere lands in some later layer's cache.
  const std::string path = drawtest::fixture_dir() + "/large/dit_prefix_t2i.safetensors";
  std::ifstream probe(path);
  if (!probe) {
    MESSAGE("missing fixture: " << path << " (run tools/align/dump_dit_prefix.py)");
    return;
  }

  draw::SafeFile f(path);
  at::Tensor x = A(f.load("x")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor context = A(f.load("context")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor t = A(f.load("timesteps")).to(at::kFloat).to(at::kCUDA);

  draw::DiTConfig cfg;
  REQUIRE_EQ(cfg.layers, 32);
  draw::SafeFile weights(DIT_PATH);
  draw::DiT dit(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  draw::PrefixKV cache;
  at::Tensor out = A(dit.forward(D(x), D(t), D(context),  {},  {},  &cache));
  REQUIRE(cache.valid);
  REQUIRE_EQ(cache.prefix_len, A(f.load("prefix_len")).cpu().item<int64_t>());
  REQUIRE_EQ(cache.layers.size(), static_cast<size_t>(cfg.layers));
  MESSAGE("step-1 out bitwise: " << at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
  CHECK(at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
  for (int i = 0; i < cfg.layers; i++) {
    const at::Tensor kv = A(cache.layers[static_cast<size_t>(i)]);
    if (!at::equal(kv.select(1, 0).cpu(), A(f.load("kv" + std::to_string(i) + "_k"))) ||
        !at::equal(kv.select(1, 1).cpu(), A(f.load("kv" + std::to_string(i) + "_v")))) {
      MESSAGE("cached K/V diverge at layer " << i);
      CHECK(false);
      break;
    }
  }

  at::Tensor x2 = A(f.load("x2")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor t2 = A(f.load("timesteps2")).to(at::kFloat).to(at::kCUDA);
  at::Tensor out2 = A(dit.forward(D(x2), D(t2), D(context),  {},  {},  &cache));
  MESSAGE("step-2 (cached) out bitwise: " << at::equal(out2.cpu(), A(f.load("out2")).to(at::kBFloat16)));
  CHECK(at::equal(out2.cpu(), A(f.load("out2")).to(at::kBFloat16)));

  // A value comparison cannot see a refill (recomputing the prefix would give
  // identical bits), so the third forward pins what is actually observable here: the
  // cache-hit path is deterministic - step-1's inputs re-run against the cache the
  // later forwards exercised must reproduce step-1's output bitwise.
  at::Tensor out3 = A(dit.forward(D(x), D(t), D(context),  {},  {},  &cache));
  CHECK(at::equal(out3.cpu(), A(f.load("out")).to(at::kBFloat16)));
}

TEST_CASE("the img2img prefix-KV step matches ComfyUI's cached forward bitwise") {
  // The img2img split: prefix = 58 text + 4096 reference rows, all segments but the
  // target's. The split is numerically neutral against the full forward at these
  // shapes (the rotate bmm stays on the large-M kernel), but the cached-K/V and
  // cat-based target attention are new code paths, so they get their own gate.
  const std::string path = drawtest::fixture_dir() + "/large/dit_prefix_ref.safetensors";
  std::ifstream probe(path);
  if (!probe) {
    MESSAGE("missing fixture: " << path << " (run tools/align/dump_dit_prefix.py --ref)");
    return;
  }

  draw::SafeFile f(path);
  at::Tensor x = A(f.load("x")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor context = A(f.load("context")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor t = A(f.load("timesteps")).to(at::kFloat).to(at::kCUDA);
  at::Tensor ref = A(draw::QwenImage21Latent::process_in(D(A(f.load("ref_latent")))))
                       .to(at::kBFloat16)
                       .to(at::kCUDA);
  const int slot = A(f.load("slots")).cpu().item<int>();
  const std::vector<int> slots{slot};

  draw::DiTConfig cfg;
  draw::SafeFile weights(DIT_PATH);
  draw::DiT dit(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  draw::PrefixKV cache;
  at::Tensor out = A(dit.forward(D(x), D(t), D(context),  {D(ref)}, slots,  &cache));
  REQUIRE(cache.valid);
  MESSAGE("step-1 out bitwise: " << at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
  CHECK(at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
  for (int i : {0, 16, 31}) {
    const at::Tensor kv = A(cache.layers[static_cast<size_t>(i)]);
    if (!at::equal(kv.select(1, 0).cpu(), A(f.load("kv" + std::to_string(i) + "_k"))) ||
        !at::equal(kv.select(1, 1).cpu(), A(f.load("kv" + std::to_string(i) + "_v")))) {
      MESSAGE("cached K/V diverge at layer " << i);
      CHECK(false);
    }
  }

  at::Tensor x2 = A(f.load("x2")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor t2 = A(f.load("timesteps2")).to(at::kFloat).to(at::kCUDA);
  at::Tensor out2 = A(dit.forward(D(x2), D(t2), D(context),  {D(ref)}, slots,  &cache));
  MESSAGE("step-2 (cached) out bitwise: " << at::equal(out2.cpu(), A(f.load("out2")).to(at::kBFloat16)));
  CHECK(at::equal(out2.cpu(), A(f.load("out2")).to(at::kBFloat16)));
}

TEST_CASE("img2img real-shape DiT step (M=8250) is bitwise the python sampler probe") {
  // tools/align/dump_dit_ref.py: the sampler's own step-1 forward (sigma_max, seed 42,
  // grey1024 reference through the TE's image path), captured with build_sequence /
  // block-0 / rms_rope hooks. The python run is bitwise-stable across processes
  // (verified twice), so every mismatch here is a C++ divergence.
  const std::string path = drawtest::fixture_dir() + "/large/dit_ref_step.safetensors";
  std::ifstream probe(path);
  if (!probe) {
    MESSAGE("missing fixture: " << path << " (run tools/align/dump_dit_ref.py)");
    return;
  }

  draw::SafeFile f(path);
  at::Tensor x = A(f.load("x")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor context = A(f.load("context")).to(at::kBFloat16).to(at::kCUDA);
  at::Tensor t = A(f.load("timesteps")).to(at::kFloat).to(at::kCUDA);
  at::Tensor ref = A(draw::QwenImage21Latent::process_in(D(A(f.load("ref_latent")))))
                       .to(at::kBFloat16)
                       .to(at::kCUDA);
  const int slot = A(f.load("slots")).cpu().item<int>();
  const std::vector<int> slots{slot};

  draw::DiTConfig cfg;
  draw::SafeFile weights(DIT_PATH);
  draw::DiT dit(cfg, drawtest::Dev(at::Device(at::kCUDA)), weights);

  // The op the python run served through comfy_kitchen's registry (eager backend): the
  // C++ rms_rope must reproduce it bitwise at this shape too.
  auto [qg, kg] = draw::rms_rope(A(f.load("rms_q_in")).to(at::kCUDA), A(f.load("rms_k_in")).to(at::kCUDA),
                                 A(f.load("rms_pe")).to(at::kCUDA), A(f.load("rms_qs")).to(at::kCUDA),
                                 A(f.load("rms_ks")).to(at::kCUDA), 1e-6);
  CHECK(at::equal(qg.cpu(), A(f.load("rms_q_out"))));
  CHECK(at::equal(kg.cpu(), A(f.load("rms_k_out"))));

  auto seq = dit.build_sequence(D(D(x)), D(D(context)), {D(D(ref))}, slots);
  CHECK(drawtest::dtype_str(A(seq.pe).scalar_type()) == "Float");
  CHECK(at::equal(A(seq.pe).cpu(), A(f.load("pe"))));
  MESSAGE("hidden bitwise: " << at::equal(A(seq.hidden).cpu(), A(f.load("hidden"))));
  CHECK(at::equal(A(seq.hidden).cpu(), A(f.load("hidden"))));

  at::Tensor out = A(dit.forward(D(x), D(t), D(context),  {D(ref)}, slots));
  MESSAGE("out bitwise: " << at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
  CHECK(at::equal(out.cpu(), A(f.load("out")).to(at::kBFloat16)));
}
