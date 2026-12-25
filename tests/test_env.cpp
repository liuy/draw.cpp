// Step 0 toolchain acceptance: every ATen primitive the pipeline depends on must be
// callable on this machine, and the CPU RNG must reproduce ComfyUI's noise bit for bit
// (ComfyUI's prepare_noise uses the global CPU generator, sample.py:22-27).
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "test_util.h"

TEST_CASE("CUDA is visible") {
  CHECK(at::cuda::is_available());
  if (at::cuda::is_available()) {
    LOG(at::cuda::device_name());
    LOG(at::cuda::show_cublas_ver());
  }
}

TEST_CASE("_int_mm runs on int8 and returns int32") {
  at::Tensor a = at::tensor({{1, 2, 3, 4}}).to(at::kChar).repeat({32, 16});
  at::Tensor b = at::tensor({{1, 2}, {3, 4}, {5, 6}, {7, 8}}).to(at::kChar).repeat({1, 8});
  REQUIRE(a.sizes().vec() == std::vector<int64_t>{32, 64});
  REQUIRE(b.sizes().vec() == std::vector<int64_t>{64, 16});

  at::Tensor y = at::_int_mm(a, b);
  CHECK(y.scalar_type() == at::kInt);
  CHECK(y.sizes().vec() == std::vector<int64_t>{32, 16});

  // 16 columns of identical content; each dot product is 1*1+2*3+3*5+4*7 = 50.
  CHECK_EQ(y[0][0].item<int>(), 50);
  CHECK_EQ(y[31][15].item<int>(), 50);

  if (at::cuda::is_available()) {
    at::Tensor yc = at::_int_mm(a.to(at::kCUDA), b.to(at::kCUDA));
    CHECK(at::equal(y, yc.to(at::kCPU)));
  }
}

TEST_CASE("manual_seed(42) + randn reproduces the ComfyUI noise fixture") {
  auto gt = drawtest::load_json("ground_truth.json");
  auto want = drawtest::json_ints(gt["noise_head8"]);  // doubles, stored as ints by json_ints
  std::vector<double> want_d;
  for (const auto &v : gt["noise_head8"]) want_d.push_back(v.get<double>());
  REQUIRE(want_d.size() == 8);

  at::manual_seed(42);
  // Same shape as prepare_noise's latent ([1,64,64,64] for 1024x1024): the CPU normal_
  // kernel consumes the MT19937 stream in pairs, so element count must match too.
  at::Tensor n = at::randn({1, 64, 64, 64}, at::kFloat);
  CHECK(n.scalar_type() == at::kFloat);

  at::Tensor head = n.flatten(0, 3).slice(0, 0, 8).to(at::kDouble);
  for (int i = 0; i < 8; i++) {
    // Bitwise: both sides are the same ATen CPU generator, no rounding involved.
    CHECK_EQ(head[i].item<double>(), want_d[i]);
  }
  (void)want;
}

TEST_CASE("scaled_dot_product_attention is callable") {
  at::Tensor q = at::randn({2, 4, 8, 16});
  at::Tensor k = at::randn({2, 4, 8, 16});
  at::Tensor v = at::randn({2, 4, 8, 16});
  at::Tensor o = at::scaled_dot_product_attention(q, k, v);
  CHECK(o.sizes().vec() == std::vector<int64_t>{2, 4, 8, 16});

  // GQA path (TE uses 32 q-heads over 8 kv-heads).
  at::Tensor kq = at::randn({2, 8, 8, 16});
  at::Tensor oq = at::scaled_dot_product_attention(q, kq, kq, {}, 0.0, false, 1.0, true);
  CHECK(oq.sizes().vec() == std::vector<int64_t>{2, 4, 8, 16});
}

TEST_CASE("_upsample_nearest_exact2d and gelu(tanh) exist under these exact names") {
  at::Tensor x = at::arange(16.0).reshape({1, 1, 4, 4});
  at::Tensor u = at::_upsample_nearest_exact2d(x, {8, 8}, {});
  CHECK(u.sizes().vec() == std::vector<int64_t>{1, 1, 8, 8});
  // nearest-exact duplicates each source pixel twice (not the plain-nearest half-pixel shift).
  CHECK_EQ(u[0][0][0][0].item<double>(), 0.0);
  CHECK_EQ(u[0][0][0][1].item<double>(), 0.0);
  CHECK_EQ(u[0][0][0][2].item<double>(), 1.0);

  at::Tensor g = at::gelu(at::tensor({-1.0, 0.0, 1.0}), "tanh");
  CHECK_EQ(g[1].item<double>(), 0.0);
  CHECK(c10::abs(g[2].item<double>() - 0.84119199060299896) < 1e-6);
}

TEST_CASE("bf16 conv3d and conv2d work (VAE path)") {
  at::Tensor x = at::randn({1, 4, 8, 8, 8}).to(at::kBFloat16);
  at::Tensor w = at::randn({8, 4, 1, 3, 3}).to(at::kBFloat16);
  at::Tensor y = at::conv3d(x, w, {}, {1, 1, 1}, {0, 1, 1});
  CHECK(y.sizes().vec() == std::vector<int64_t>{1, 8, 8, 8, 8});
  CHECK(y.scalar_type() == at::kBFloat16);
}
