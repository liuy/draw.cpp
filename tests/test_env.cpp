// Step 0 toolchain acceptance: every ATen primitive the pipeline depends on must be
// callable on this machine, and the CPU RNG must reproduce ComfyUI's noise bit for bit
// (ComfyUI's prepare_noise uses the global CPU generator, sample.py:22-27).

#include <cmath>
#include <optional>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

// doctest's CHECK is a macro, so a braced initializer list with commas has to live
// behind a function call rather than inline in the assertion.
std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("CUDA is visible") {
  CHECK(at::cuda::is_available());
  if (at::cuda::is_available()) {
    auto *prop = at::cuda::getDeviceProperties(0);
    MESSAGE(prop->name << " sm_" << prop->major << prop->minor
                       << " " << (prop->totalGlobalMem >> 20) << " MiB");
  }
}

TEST_CASE("_int_mm runs on int8 and returns int32") {
  at::Tensor a = at::ones({32, 64}, at::kChar);
  a[0] = at::tensor({1, 2, 3, 4}).to(at::kChar).repeat(16);
  at::Tensor b = at::ones({64, 16}, at::kChar);

  CHECK(sizes(a) == std::vector<int64_t>({32, 64}));
  CHECK(sizes(b) == std::vector<int64_t>({64, 16}));

  at::Tensor y = at::_int_mm(a, b);
  CHECK_EQ(drawtest::dtype_str(y.scalar_type()), drawtest::dtype_str(at::kInt));
  CHECK(sizes(y) == std::vector<int64_t>({32, 16}));

  // Row 0 is [1,2,3,4] tiled 16 times against an all-ones column: 16*(1+2+3+4) = 160.
  CHECK_EQ(y[0][0].item<int>(), 160);
  CHECK_EQ(y[0][15].item<int>(), 160);
  CHECK_EQ(y[31][0].item<int>(), 64);  // rows 1..31 are all-ones

  if (at::cuda::is_available()) {
    at::Tensor yc = at::_int_mm(a.to(at::kCUDA), b.to(at::kCUDA));
    CHECK(at::equal(y, yc.cpu()));
  }
}

TEST_CASE("manual_seed(42) + randn reproduces the ComfyUI noise fixture") {
  auto gt = drawtest::load_json("ground_truth.json");
  std::vector<double> want;
  for (const auto &v : gt["noise_head8"]) want.push_back(v.get<double>());
  REQUIRE(want.size() == 8);

  at::manual_seed(42);
  // Same shape as prepare_noise's latent ([1,64,64,64] for 1024x1024): the CPU normal_
  // kernel consumes the MT19937 stream in Box-Muller pairs, so the element count has to
  // match as well as the seed.
  at::Tensor n = at::randn({1, 64, 64, 64}, at::kFloat);
  CHECK_EQ(drawtest::dtype_str(n.scalar_type()), drawtest::dtype_str(at::kFloat));

  at::Tensor head = n.flatten().slice(0, 0, 8).to(at::kDouble);
  for (int i = 0; i < 8; i++) {
    // Bitwise: both sides are the same ATen CPU generator, no rounding involved.
    CHECK_EQ(head[i].item<double>(), want[i]);
  }
}

TEST_CASE("scaled_dot_product_attention is callable") {
  at::Tensor q = at::randn({2, 4, 8, 16});
  at::Tensor k = at::randn({2, 4, 8, 16});
  at::Tensor v = at::randn({2, 4, 8, 16});
  at::Tensor o = at::scaled_dot_product_attention(q, k, v);
  CHECK(sizes(o) == std::vector<int64_t>({2, 4, 8, 16}));

  // GQA path (the TE has 32 query heads over 8 key/value heads; kv heads must divide
  // query heads, not the other way round).
  at::Tensor qg = at::randn({2, 32, 8, 16});
  at::Tensor kg = at::randn({2, 8, 8, 16});
  at::Tensor vg = at::randn({2, 8, 8, 16});
  at::Tensor oq = at::scaled_dot_product_attention(qg, kg, vg, {}, 0.0, false, 1.0, true);
  CHECK(sizes(oq) == std::vector<int64_t>({2, 32, 8, 16}));
}

TEST_CASE("_upsample_nearest_exact2d and gelu(tanh) exist under these exact names") {
  at::Tensor x = at::arange(16.0).reshape({1, 1, 4, 4});
  // Both the IntArrayRef and the SymIntArrayRef overload take a braced list, so the
  // call has to name the optional explicitly or the overload set is ambiguous.
  std::vector<int64_t> out_hw{8, 8};
  at::OptionalIntArrayRef out{at::IntArrayRef(out_hw.data(), out_hw.size())};
  std::optional<at::ArrayRef<double>> no_scale;
  at::Tensor u = at::_upsample_nearest_exact2d(x, out, no_scale);
  CHECK(sizes(u) == std::vector<int64_t>({1, 1, 8, 8}));
  // nearest-exact duplicates each source pixel twice; plain nearest2d would half-pixel
  // shift and give 0,0,1,1 -> the same here only by luck of the even factor, so pin the
  // middle boundary too.
  CHECK_EQ(u[0][0][0][0].item<double>(), 0.0);
  CHECK_EQ(u[0][0][0][1].item<double>(), 0.0);
  CHECK_EQ(u[0][0][0][2].item<double>(), 1.0);
  CHECK_EQ(u[0][0][2][0].item<double>(), 4.0);  // output row 2 -> input row 1

  at::Tensor g = at::gelu(at::tensor({-1.0, 0.0, 1.0}), "tanh");
  CHECK_EQ(g[1].item<double>(), 0.0);
  CHECK(std::abs(g[2].item<double>() - 0.84119199060299896) < 1e-6);
}

TEST_CASE("bf16 conv3d works (VAE path)") {
  at::Tensor x = at::randn({1, 4, 8, 8, 8}).to(at::kBFloat16);
  at::Tensor w = at::randn({8, 4, 1, 3, 3}).to(at::kBFloat16);
  at::Tensor y = at::conv3d(x, w, {}, {1, 1, 1}, {0, 1, 1});
  CHECK(sizes(y) == std::vector<int64_t>({1, 8, 8, 8, 8}));
  CHECK_EQ(drawtest::dtype_str(y.scalar_type()), drawtest::dtype_str(at::kBFloat16));
}
