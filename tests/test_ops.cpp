// Step 4: the shared math primitives, checked against the functions ComfyUI calls
// (tests/fixtures/ops.safetensors, from tools/align/dump_ops.py).
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "ops.h"
#include "safetensors.h"

namespace {

const draw::SafeFile &ops_fixture() {
  static const draw::SafeFile f(drawtest::fixture_path("ops.safetensors"));
  return f;
}

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("timestep_embedding matches flux layers.py:29-48") {
  const auto &f = ops_fixture();
  at::Tensor got = draw::timestep_embedding(drawtest::A(f.load("t")), 256);
  at::Tensor want = drawtest::A(f.load("timestep_emb"));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(at::equal(got, want));
  // sigma=0 must land on cos(0)=1 / sin(0)=0, which is what pins time_factor's placement.
  CHECK_EQ(got[2][0].item<double>(), 1.0);
  CHECK_EQ(got[2][128].item<double>(), 0.0);
}

TEST_CASE("embed_nd matches EmbedND(dim=128, theta=10000, axes_dim=[16,56,56])") {
  const auto &f = ops_fixture();
  at::Tensor got = draw::embed_nd(drawtest::A(f.load("ids")), {16, 56, 56}, 10000);
  at::Tensor want = drawtest::A(f.load("embed_nd"));
  CHECK(sizes(got) == std::vector<int64_t>({1, 1, 16, 64, 2, 2}));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(at::equal(got, want));

  if (at::cuda::is_available()) {
    at::Tensor gc = draw::embed_nd(drawtest::A(f.load("ids")).to(at::kCUDA), {16, 56, 56}, 10000).to(at::kCPU);
    CHECK(at::equal(gc, want));
  }

  // The stacked matrix is (cos, -sin; sin, cos). A sign flip in either off-diagonal would
  // leave the norms untouched and rotate the wrong way, so pin the layout directly.
  at::Tensor m01 = got.select(-2, 0).select(-1, 1);
  at::Tensor m10 = got.select(-2, 1).select(-1, 0);
  at::Tensor m00 = got.select(-2, 0).select(-1, 0);
  at::Tensor m11 = got.select(-2, 1).select(-1, 1);
  CHECK_EQ(drawtest::max_abs(m01 + m10, at::zeros_like(m10)), 0.0);
  CHECK(at::equal(m00, m11));
  CHECK_GT(m00.abs().max().item<double>(), 0.0);

  CHECK_THROWS_AS((draw::embed_nd(drawtest::A(f.load("ids")), {16, 56}, 10000)), std::runtime_error);
  CHECK_THROWS_AS((draw::rope_pos(drawtest::A(f.load("ids")), 15, 10000)), std::runtime_error);
}

TEST_CASE("rms_rope matches comfy_kitchen's eager rms_rope") {
  const auto &f = ops_fixture();
  auto [q, k] = draw::rms_rope(drawtest::A(f.load("q")), drawtest::A(f.load("k")), drawtest::A(f.load("pe")), drawtest::A(f.load("q_scale")),
                               drawtest::A(f.load("k_scale")), 1e-6);
  at::Tensor want_q = drawtest::A(f.load("rms_rope_q")), want_k = drawtest::A(f.load("rms_rope_k"));
  CHECK(sizes(q) == sizes(want_q));
  CHECK_EQ(drawtest::dtype_str(q.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  // 1e-3: same dtype, same ops, but the rms_norm kernel's reduction order is not promised.
  CHECK(drawtest::rel_err(q, want_q, 1e-3) <= 1e-3);
  CHECK(drawtest::rel_err(k, want_k, 1e-3) <= 1e-3);

  if (at::cuda::is_available()) {
    auto [qc, kc] = draw::rms_rope(drawtest::A(f.load("q")).to(at::kCUDA), drawtest::A(f.load("k")).to(at::kCUDA),
                                   drawtest::A(f.load("pe")).to(at::kCUDA), drawtest::A(f.load("q_scale")).to(at::kCUDA),
                                   drawtest::A(f.load("k_scale")).to(at::kCUDA), 1e-6);
    CHECK(drawtest::rel_err(qc.to(at::kCPU), drawtest::A(f.load("rms_rope_q_cuda")), 1e-3) <= 1e-3);
    CHECK(drawtest::rel_err(kc.to(at::kCPU), drawtest::A(f.load("rms_rope_k_cuda")), 1e-3) <= 1e-3);
  }

  // q and k use different scales; sharing one would make the outputs equal.
  CHECK_FALSE(at::equal(q, k));
  auto [q2, k2] = draw::rms_rope(drawtest::A(f.load("q")), drawtest::A(f.load("k")), drawtest::A(f.load("pe")), drawtest::A(f.load("q_scale")),
                                 drawtest::A(f.load("q_scale")), 1e-6);
  CHECK_FALSE(at::equal(k2, want_k));
}

TEST_CASE("apply_rope1 trims the frequency table for a short segment") {
  const auto &f = ops_fixture();
  at::Tensor pe = drawtest::A(f.load("pe"));  // [1, 1, 16, 64, 2, 2]
  at::Tensor q = drawtest::A(f.load("q"));    // [1, 4, 16, 128]

  auto full = draw::apply_rope1(q, pe);
  // trim_rope_freqs keeps the PREFIX of the table, so a short input rotates with positions
  // 0..len-1 and matches the same rows of the full rotation. (The DiT rotates the whole
  // sequence before splitting it into segments, so this path is a guard, not the hot one.)
  at::Tensor head = q.slice(2, 0, 4);
  at::Tensor head_out = draw::apply_rope1(head, pe);
  CHECK(sizes(head_out) == std::vector<int64_t>({1, 4, 4, 128}));
  CHECK(at::equal(head_out, full.slice(2, 0, 4)));
  // And it must not match the last rows, which would mean the table was sliced from the
  // wrong end.
  CHECK_FALSE(at::equal(head_out, full.slice(2, 12, 16)));
}

TEST_CASE("adaln matches eager/adaln.py:7-10") {
  const auto &f = ops_fixture();
  at::Tensor got = draw::adaln(drawtest::A(f.load("adaln_x")), drawtest::A(f.load("adaln_scale")), drawtest::A(f.load("adaln_shift")), 1e-6);
  at::Tensor want = drawtest::A(f.load("adaln"));
  CHECK(sizes(got) == sizes(want));
  CHECK(drawtest::rel_err(got, want, 1e-3) <= 1e-3);

  // shift=0 and scale=0 must reduce to a plain layer norm, which is the norm_out path.
  at::Tensor zero_scale = at::zeros_like(drawtest::A(f.load("adaln_scale")));
  at::Tensor plain = draw::adaln(drawtest::A(f.load("adaln_x")), zero_scale, zero_scale, 1e-6);
  CHECK(drawtest::rel_err(plain, at::layer_norm(drawtest::A(f.load("adaln_x")), {512}, {}, {}, 1e-6), 1e-6) <= 1e-6);
  CHECK_FALSE(at::equal(plain, want));
  if (at::cuda::is_available()) {
    // The CUDA affine kernel against the same ATen ops on the same device, bitwise.
    at::Tensor x = (at::randn({1, 4148, 512}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor scale = (at::rand({1, 1, 512}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor shift = (at::rand({1, 1, 512}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor ln = at::layer_norm(x, {512}, {}, {}, 1e-6);
    at::Tensor want_cuda = ln * (1 + scale) + shift;
    at::Tensor got_cuda = draw::adaln(x, scale, shift, 1e-6);
    CHECK(at::equal(got_cuda, want_cuda));
  }
}

TEST_CASE("the CUDA rms_rope kernel is bitwise the ATen chain at the sampler's shapes") {
  if (!at::cuda::is_available()) return;
  const double eps = 1e-6;
  for (const int64_t s : {4148, 8250}) {
    const int64_t heads = 32, hd = 128;
    // Both layouts the forward produces: a fresh contiguous q/k, and the packed-qkv
    // chunk views (token stride 3*heads*hd) that DiT::attention actually feeds - the
    // fused kernel must dispatch on both or the forward falls back to the slow chain.
    at::Tensor qkv = (at::randn({1, s, 3 * heads * hd}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor q = qkv.chunk(3, -1)[0].reshape({1, s, heads, hd});
    at::Tensor k = qkv.chunk(3, -1)[1].reshape({1, s, heads, hd});
    // The DiT's pe layout: [1, S, 1, 64, 2, 2] fp32 (the ops fixture carries the heads dim
    // instead, which is why the fallback path exists).
    at::Tensor pe = at::randn({1, s, 1, hd / 2, 2, 2}, at::TensorOptions().dtype(at::kFloat))
                        .to(at::kCUDA);
    at::Tensor q_scale = (at::rand({hd}) * 0.1).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor k_scale = (at::rand({hd}) * 0.1).to(at::kBFloat16).to(at::kCUDA);

    for (const bool strided : {false, true}) {
      at::Tensor qi = strided ? q : q.contiguous();
      at::Tensor ki = strided ? k : k.contiguous();
      at::Tensor q_norm = at::rms_norm(qi, {hd}, q_scale, eps);
      at::Tensor k_norm = at::rms_norm(ki, {hd}, k_scale, eps);
      at::Tensor want_q = draw::apply_rope1(q_norm, pe);
      at::Tensor want_k = draw::apply_rope1(k_norm, pe);

      auto [got_q, got_k] = draw::rms_rope(qi, ki, pe, q_scale, k_scale, eps);
      CHECK(at::equal(got_q, want_q));
      CHECK(at::equal(got_k, want_k));
      // The outputs are dense like the ATen chain's; the SDPA slices downstream would
      // otherwise see a different layout.
      CHECK(got_q.is_contiguous());
      CHECK(got_k.is_contiguous());
    }
  }
}

TEST_CASE("the fused adaln kernel is bitwise the ATen chain at the sampler's shapes") {
  if (!at::cuda::is_available()) return;
  for (const int64_t m : {4148, 8250}) {
    at::Tensor x = (at::randn({1, m, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor scale = (at::rand({1, 1, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor shift = (at::rand({1, 1, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor want = at::layer_norm(x, {4096}, {}, {}, 1e-6) * (1 + scale) + shift;
    at::Tensor got = draw::adaln(x, scale, shift, 1e-6);
    CHECK(at::equal(got, want));
  }
  // prefix shapes run the same kernel on fewer rows
  for (const int64_t p : {4154, 52}) {
    at::Tensor x = (at::randn({1, p, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor scale = (at::rand({1, 1, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor shift = (at::rand({1, 1, 4096}) * 2).to(at::kBFloat16).to(at::kCUDA);
    at::Tensor want = at::layer_norm(x, {4096}, {}, {}, 1e-6) * (1 + scale) + shift;
    CHECK(at::equal(draw::adaln(x, scale, shift, 1e-6), want));
  }
}

TEST_CASE("zero_centered_rms matches ZeroCenteredRMSNorm (weight is scale - 1)") {
  const auto &f = ops_fixture();
  at::Tensor got = draw::zero_centered_rms(drawtest::A(f.load("zc_x")), drawtest::A(f.load("zc_weight")), 1e-6);
  at::Tensor want = drawtest::A(f.load("zc_out"));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(drawtest::rel_err(got, want, 1e-6) <= 1e-6);

  // The +1 is the whole point of the "zero centered" variant: dropping it changes the scale.
  at::Tensor no_plus_one = at::rms_norm(drawtest::A(f.load("zc_x")).to(at::kFloat), {512},
                                        drawtest::A(f.load("zc_weight")).to(at::kFloat), 1e-6)
                               .to(at::kBFloat16);
  CHECK_GT(drawtest::rel_err(no_plus_one, want, 1e-6), 1e-3);
}

TEST_CASE("vae_rms_norm matches wan/vae.py:50-61 in both gamma layouts") {
  const auto &f = ops_fixture();
  at::Tensor got4 = draw::vae_rms_norm(drawtest::A(f.load("vae_x4")), drawtest::A(f.load("vae_gamma4")), 64);
  at::Tensor want4 = drawtest::A(f.load("vae_out4"));
  CHECK(sizes(got4) == sizes(want4));
  CHECK(drawtest::rel_err(got4, want4, 1e-3) <= 1e-3);

  at::Tensor got5 = draw::vae_rms_norm(drawtest::A(f.load("vae_x5")), drawtest::A(f.load("vae_gamma5")), 64);
  at::Tensor want5 = drawtest::A(f.load("vae_out5"));
  CHECK(sizes(got5) == sizes(want5));
  CHECK(drawtest::rel_err(got5, want5, 1e-3) <= 1e-3);

  // F.normalize works along the channel axis, so with gamma=1 every spatial position ends
  // up with a channel vector of norm sqrt(dim); the whole tensor's Frobenius norm is then
  // sqrt(dim) * sqrt(H*W).
  at::Tensor unit = draw::vae_rms_norm(drawtest::A(f.load("vae_x4")), at::ones_like(drawtest::A(f.load("vae_gamma4"))), 64);
  const double want_norm = std::sqrt(64.0) * std::sqrt(8.0 * 8.0);
  CHECK(std::abs(unit.norm().item<double>() - want_norm) < 1e-3);
}

TEST_CASE("rms_norm_fp32 runs in the input dtype with the weight cast") {
  const auto &f = ops_fixture();
  at::Tensor got = draw::rms_norm_fp32(drawtest::A(f.load("zc_x")), drawtest::A(f.load("zc_weight")), 1e-6);
  CHECK(sizes(got) == std::vector<int64_t>({1, 16, 512}));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got, at::rms_norm(drawtest::A(f.load("zc_x")), {512}, drawtest::A(f.load("zc_weight")), 1e-6)));
  // Not the same as the zero-centered variant.
  CHECK_FALSE(at::equal(got, drawtest::A(f.load("zc_out"))));
}

TEST_CASE("the ported reductions are bitwise the ATen walks") {
  if (!at::cuda::is_available()) return;
  at::manual_seed(7);
  // std: the LCM clip shape (global-reduce arm: 12.6M elements, vec2 welford)
  // and a small odd-tail form (vectorization off).
  for (const auto shape : {std::vector<int64_t>{1, 3, 2048, 2048},
                           std::vector<int64_t>{7, 33}}) {
    at::Tensor x = at::randn(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    at::Tensor got = drawtest::A(drawtest::D(x).std());
    at::Tensor want = x.std();
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // var_mean over the last dim (kitchen_gn stats): warp-split and
  // output-spread arms both exercise.
  for (const auto shape : {std::vector<int64_t>{48, 8, 1152}, std::vector<int64_t>{2, 3, 17},
                           std::vector<int64_t>{512, 32, 2048}}) {
    at::Tensor x = at::randn(shape, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    auto [gv, gm] = draw::var_mean(drawtest::D(x), draw::IntArrayRef(std::vector<int64_t>{-1}),
                                   false, false);
    auto [wv, wm] = at::var_mean(x, at::IntArrayRef{-1}, false, false);
    CHECK(at::equal(drawtest::A(gv), wv));
    CHECK(at::equal(drawtest::A(gm), wm));
  }
  // norm(2, 1, keepdim) on [1, C, T, H, W]: the vae_rms_norm channel form,
  // bf16 and fp32, with C both warp-split and output-spread.
  for (const auto shape : {std::vector<int64_t>{1, 128, 1, 32, 32},
                           std::vector<int64_t>{1, 512, 1, 16, 16},
                           std::vector<int64_t>{1, 96, 1, 24, 24}}) {
    for (const auto dt : {at::kBFloat16, at::kFloat}) {
      at::Tensor x = at::randn(shape, at::TensorOptions().dtype(dt).device(at::kCUDA));
      at::Tensor got = drawtest::A(draw::norm(drawtest::D(x), 1, true));
      at::Tensor want = x.norm(2, 1, true);
      CHECK(sizes(got) == sizes(want));
      CHECK(at::equal(got, want));
    }
  }
  // Exact integer / comparison reductions.
  at::Tensor keep = at::randint(0, 2, {2048}, at::TensorOptions().dtype(at::kBool).device(at::kCUDA));
  at::Tensor gsum = drawtest::A(draw::sum(drawtest::D(keep)));
  CHECK_EQ(gsum.item<int64_t>(), keep.sum().item<int64_t>());
  at::Tensor sig = at::randn({17}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  CHECK_EQ(drawtest::A(draw::argmin(drawtest::D(sig))).item<int64_t>(),
           sig.argmin().item<int64_t>());
  at::Tensor sig_cpu = at::linspace(1.0, 0.0, 33);
  sig_cpu[17] = -1.0;
  CHECK_EQ(drawtest::A(draw::argmin(drawtest::D(sig_cpu))).item<int64_t>(),
           sig_cpu.argmin().item<int64_t>());
}
