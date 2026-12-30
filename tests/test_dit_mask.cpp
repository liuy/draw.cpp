// Step 5 cross-check (D5): the block-causal mask and the rope ids are validated against a
// second, independent reference -- Draw Things' QwenImage2_1ContractTests.swift, transcribed
// rather than executed (no Swift toolchain here) -- and against ComfyUI's dumped tensors.
// Both sides have to pass; agreement with ComfyUI alone would not catch a shared misreading.
#include <cmath>
#include <string>
#include <vector>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

using namespace drawtest;

#include "qwen_dit.h"
#include "ops.h"
#include "safetensors.h"

namespace {

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

// QwenImage2_1ContractTests.swift:7-11: (image?, length, sourceOffset, height, width).
struct Seg {
  bool image;
  int64_t length;
  int64_t height = 0, width = 0;
};

}  // namespace

TEST_CASE("the block-causal mask satisfies Draw Things' independent predicate") {
  const std::vector<Seg> segs = {
      {false, 2}, {true, 4, 2, 2}, {true, 2, 1, 2}, {false, 2}, {true, 4, 2, 2},
  };
  // imageIDs from the Swift test: -1 for text, a per-image id otherwise.
  const std::vector<int> image_ids = {-1, -1, 0, 0, 0, 0, 1, 1, -1, -1, 2, 2, 2, 2};
  const int64_t total = 14;
  REQUIRE(static_cast<int64_t>(image_ids.size()) == total);

  // Lay the segments out the way build_sequence does: pos advances by max(h,w) for images
  // and by n for text; the mask covers keys [0, end).
  std::vector<std::pair<int64_t, int64_t>> ranges;
  std::vector<at::Tensor> masks;
  int64_t length = 0, pos = 0;
  for (const Seg &s : segs) {
    ranges.emplace_back(length, length + s.length);
    masks.push_back(s.image ? at::Tensor() : A(draw::segment_mask(length, length + s.length, drawtest::Dev(at::Device(at::kCPU)))));
    length += s.length;
    pos += s.image ? std::max(s.height, s.width) : s.length;
  }

  // Assemble the full [total, total] visibility matrix from the per-segment masks.
  auto allowed = at::zeros({total, total}, at::TensorOptions().dtype(at::kBool));
  for (size_t i = 0; i < segs.size(); i++) {
    const int64_t start = ranges[i].first, end = ranges[i].second;
    if (masks[i].defined()) {
      allowed.slice(0, start, end).slice(1, 0, end) = masks[i];
    } else {
      allowed.slice(0, start, end).slice(1, 0, end).fill_(true);
    }
  }

  // QwenImage2_1ContractTests.swift:16-21.
  for (int64_t q = 0; q < total; q++) {
    for (int64_t k = 0; k < total; k++) {
      const bool want = k <= q || (image_ids[q] >= 0 && image_ids[q] == image_ids[k]);
      INFO("q=" << q << " k=" << k);
      CHECK(allowed[q][k].item<bool>() == want);
    }
  }

  // The point of the test name: a later image must not be visible to an earlier one.
  CHECK_FALSE(allowed[2][6].item<bool>());
  CHECK(allowed[6][2].item<bool>());
}

TEST_CASE("image rope ids are centred, and pos advances by max(h,w) not h*w") {
  // QwenImage2_1ContractTests.swift:23-35: text(2), image(2x4), text(1).
  at::Tensor t0 = A(draw::text_ids(0, 2, drawtest::Dev(at::Device(at::kCPU))));
  at::Tensor im = A(draw::image_ids(2, 2, 4, 2, 4, drawtest::Dev(at::Device(at::kCPU))));
  at::Tensor t1 = A(draw::text_ids(2 + std::max<int64_t>(2, 4), 1, drawtest::Dev(at::Device(at::kCPU))));
  CHECK(sizes(im) == std::vector<int64_t>({8, 3}));

  at::Tensor ids = at::cat({t0, im, t1}, 0);
  at::Tensor pe = draw::embed_nd(ids.unsqueeze(0), {16, 56, 56}, 10000);
  CHECK(sizes(pe) == std::vector<int64_t>({1, 1, 11, 64, 2, 2}));

  // pe[..., k, 0, 0] is cos(freq_k * axis_value); frequency 0 of each axis has unit angular
  // frequency. Axis boundaries for axes_dim [16,56,56]: 0..7, 8..35, 36..63.
  const double tol = 1e-6;
  auto cos_at = [&](int64_t row, int k) {
    return pe[0][0][row][k][0][0].item<double>();
  };
  // rotary[0, 2, 0,  0] == cos(2): the first image row's position axis.
  CHECK(std::abs(cos_at(2, 0) - std::cos(2.0)) < tol);
  // rotary[0, 2, 0, 16] == cos(-1): the first row id of a 2-high grid, arange(2)-(2-2//2).
  CHECK(std::abs(cos_at(2, 8) - std::cos(-1.0)) < tol);
  // rotary[0, 2, 0, 72] == cos(-2): the first column id of a 4-wide grid.
  CHECK(std::abs(cos_at(2, 36) - std::cos(-2.0)) < tol);
  // rotary[0, 9, 0, 0] == cos(2): the last image row keeps the segment's position.
  CHECK(std::abs(cos_at(9, 0) - std::cos(2.0)) < tol);
  // rotary[0,10,0,0] == cos(6): the text after the image sits at pos 2 + max(2,4).
  // Advancing by h*w instead would put it at 10, and this assertion would go red.
  CHECK(std::abs(cos_at(10, 0) - std::cos(6.0)) < tol);
  CHECK(std::abs(cos_at(10, 0) - std::cos(10.0)) > 1e-3);
}

TEST_CASE("a 64x64 target's image ids run exactly -32..31 on both spatial axes") {
  at::Tensor im = A(draw::image_ids(52, 64, 64, 64, 64, drawtest::Dev(at::Device(at::kCPU))));
  REQUIRE(sizes(im) == std::vector<int64_t>({4096, 3}));

  at::Tensor pos_axis = im.select(1, 0), h_axis = im.select(1, 1), w_axis = im.select(1, 2);
  CHECK_EQ(pos_axis.min().item<double>(), 52.0);
  CHECK_EQ(pos_axis.max().item<double>(), 52.0);
  CHECK_EQ(h_axis.min().item<double>(), -32.0);
  CHECK_EQ(h_axis.max().item<double>(), 31.0);
  CHECK_EQ(w_axis.min().item<double>(), -32.0);
  CHECK_EQ(w_axis.max().item<double>(), 31.0);
  // arange(64) - 32, in row-major order: the first row of the grid is all -32.
  CHECK_EQ(h_axis.reshape({64, 64})[0][0].item<double>(), -32.0);
  CHECK_EQ(h_axis.reshape({64, 64})[63][63].item<double>(), 31.0);
  CHECK_EQ(w_axis.reshape({64, 64})[0][63].item<double>(), 31.0);

  // A reference grid of the other parity is offset by half a token (model.py:283).
  // arange(63) - (63 - 31) + 0.5*(1 - 0) = arange(63) - 31.5: half a token off the target's
  // -32..31 grid, which is what "centres on the target" means for an odd side.
  at::Tensor odd = A(draw::image_ids(52, 63, 64, 64, 64, drawtest::Dev(at::Device(at::kCPU))));
  CHECK_EQ(odd.select(1, 1).min().item<double>(), -31.5);
  CHECK_EQ(odd.select(1, 1).max().item<double>(), 30.5);
  CHECK_EQ(odd.select(1, 2).min().item<double>(), -32.0);
}

TEST_CASE("build_sequence's mask and rope table match the tensors ComfyUI dumped") {
  const std::string large = drawtest::fixture_dir() + "/large/dit_step.safetensors";
  const std::string meta_path = drawtest::fixture_path("dit_meta.json");
  std::ifstream probe(large);
  REQUIRE_MESSAGE(probe, "missing fixture: " << large << " (run tools/align/dump_dit.py)");

  nlohmann::json meta = drawtest::load_json("dit_meta.json");
  draw::SafeFile f(large);
  at::Tensor x = A(f.load("x")).to(at::kBFloat16);
  at::Tensor context = A(f.load("context")).to(at::kBFloat16);
  at::Tensor want_mask = A(f.load("mask0")).to(at::kBool);
  at::Tensor want_pe = A(f.load("pe"));

  draw::DiTConfig cfg;
  // build_sequence needs the real projections; the fixture only carries activations.
  draw::SafeFile weights("/home/yliu/apps/ComfyUI/models/diffusion_models/"
                         "qwen_image_2.1_int8_convrot.safetensors");
  draw::DiT dit(cfg, drawtest::Dev(at::Device(at::kCPU)), weights);
  auto seq = dit.build_sequence(D(x), D(context), {}, {});

  CHECK(sizes(A(seq.hidden)) == meta["hidden_shape"].get<std::vector<int64_t>>());
  CHECK(sizes(A(seq.pe)) == sizes(want_pe));
  REQUIRE(seq.segments.size() == 2);
  CHECK_EQ(seq.segments[0].start, 0);
  CHECK_EQ(seq.segments[0].end, meta["context_shape"].get<std::vector<int64_t>>()[1]);
  CHECK(seq.segments[1].mask.defined() == false);
  CHECK_EQ(seq.prefix_len, seq.segments[0].end);

  CHECK(sizes(A(seq.segments[0].mask)) == sizes(want_mask));
  CHECK(at::equal(A(seq.segments[0].mask), want_mask));

  // The rope table stays fp32 on both sides: apply_rope1 upcasts q/k to it, it is never
  // rounded to the compute dtype.
  CHECK(drawtest::rel_err(A(seq.pe), want_pe, 1e-6) <= 1e-6);
  // And the ids behind it: the 8x8 fixture target's image rows carry the centred grid
  // -4..3 (arange(8) - (8 - 8//2)); a wrong centring formula moves the first/last cosine.
  at::Tensor pe_f = A(seq.pe).to(at::kFloat);
  const int64_t s0 = seq.segments[0].end;
  CHECK(std::abs(pe_f[0][s0][0][8][0][0].item<double>() - std::cos(-4.0)) < 1e-3);
  CHECK(std::abs(pe_f[0][s0 + 63][0][8][0][0].item<double>() - std::cos(3.0)) < 1e-3);
}
