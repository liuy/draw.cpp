// Step 4: the shared math primitives, checked against the functions ComfyUI calls
// (tests/fixtures/ops.safetensors, from tools/align/dump_ops.py).
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "reduce.h"
#include "safetensors.h"

namespace {

const draw::SafeFile &ops_fixture() {
  static const draw::SafeFile f(drawtest::fixture_path("ops.safetensors"));
  return f;
}

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("timestep_embedding matches flux layers.py:29-48") {
  const auto &f = ops_fixture();
  // The production embedding runs on the CUDA sigma tensor; the CPU fp32
  // transcendental bits (Sleef + wheel codegen) are not ours to reproduce.
  at::Tensor got = drawtest::A(draw::timestep_embedding(drawtest::D(drawtest::A(f.load("t")).to(at::kCUDA)), 256).cpu());
  at::Tensor want = drawtest::A(f.load("timestep_emb_cuda"));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(at::equal(got, want));
  // sigma=0 must land on cos(0)=1 / sin(0)=0, which is what pins time_factor's placement.
  CHECK_EQ(got[2][0].item<double>(), 1.0);
  CHECK_EQ(got[2][128].item<double>(), 0.0);
}

TEST_CASE("embed_nd matches EmbedND(dim=128, theta=10000, axes_dim=[16,56,56])") {
  const auto &f = ops_fixture();
  at::Tensor got = drawtest::A(draw::embed_nd(drawtest::D(drawtest::A(f.load("ids")).to(at::kCUDA)), {16, 56, 56}, 10000).cpu());
  at::Tensor want = drawtest::A(f.load("embed_nd_cuda"));
  CHECK(sizes(got) == std::vector<int64_t>({1, 1, 16, 64, 2, 2}));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(at::equal(got, want));

  if (at::cuda::is_available()) {
    at::Tensor gc = draw::embed_nd(drawtest::A(f.load("ids")).to(at::kCUDA), {16, 56, 56}, 10000).cpu();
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
  if (!at::cuda::is_available()) return;
  // The production rms_rope runs on the CUDA tensors; the CPU-activation leg
  // died with the unlink (the wheel's CPU rms_norm vectorized bits are not
  // ours to carry).
  auto [q, k] = draw::rms_rope(drawtest::D(drawtest::A(f.load("q")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("k")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("pe")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("q_scale")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("k_scale")).to(at::kCUDA)), 1e-6);
  at::Tensor want_q = drawtest::A(f.load("rms_rope_q_cuda")), want_k = drawtest::A(f.load("rms_rope_k_cuda"));
  at::Tensor q_at = drawtest::A(q).cpu(), k_at = drawtest::A(k).cpu();
  CHECK(sizes(q_at) == sizes(want_q));
  CHECK_EQ(drawtest::dtype_str(q_at.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  // 1e-3: same dtype, same ops, but the rms_norm kernel's reduction order is not promised.
  CHECK(drawtest::rel_err(q_at, want_q, 1e-3) <= 1e-3);
  CHECK(drawtest::rel_err(k_at, want_k, 1e-3) <= 1e-3);
  // q and k use different scales; sharing one would make the outputs equal.
  CHECK_FALSE(at::equal(q_at, k_at));
  auto [q2, k2] = draw::rms_rope(drawtest::D(drawtest::A(f.load("q")).to(at::kCUDA)),
                                 drawtest::D(drawtest::A(f.load("k")).to(at::kCUDA)),
                                 drawtest::D(drawtest::A(f.load("pe")).to(at::kCUDA)),
                                 drawtest::D(drawtest::A(f.load("q_scale")).to(at::kCUDA)),
                                 drawtest::D(drawtest::A(f.load("q_scale")).to(at::kCUDA)), 1e-6);
  CHECK_FALSE(at::equal(drawtest::A(k2).cpu(), want_k));
}
TEST_CASE("apply_rope1 trims the frequency table for a short segment") {
  const auto &f = ops_fixture();
  at::Tensor pe = drawtest::A(f.load("pe")).to(at::kCUDA);  // [1, 1, 16, 64, 2, 2]
  at::Tensor q = drawtest::A(f.load("q")).to(at::kCUDA);    // [1, 4, 16, 128]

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
  at::Tensor got = drawtest::A(draw::adaln(drawtest::D(drawtest::A(f.load("adaln_x")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("adaln_scale")).to(at::kCUDA)),
                               drawtest::D(drawtest::A(f.load("adaln_shift")).to(at::kCUDA)), 1e-6).cpu());
  at::Tensor want = drawtest::A(f.load("adaln_cuda"));
  CHECK(sizes(got) == sizes(want));
  CHECK(drawtest::rel_err(got, want, 1e-3) <= 1e-3);

  // shift=0 and scale=0 must reduce to a plain layer norm, which is the norm_out path.
  at::Tensor zero_scale = at::zeros_like(drawtest::A(f.load("adaln_scale"))).to(at::kCUDA);
  at::Tensor plain = drawtest::A(draw::adaln(drawtest::D(drawtest::A(f.load("adaln_x")).to(at::kCUDA)),
                                             drawtest::D(zero_scale), drawtest::D(zero_scale), 1e-6).cpu());
  CHECK(drawtest::rel_err(plain, at::layer_norm(drawtest::A(f.load("adaln_x")).to(at::kCUDA).cpu(), {512}, {}, {}, 1e-6), 1e-6) <= 1e-6);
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
  at::Tensor got = drawtest::A(draw::zero_centered_rms(drawtest::D(drawtest::A(f.load("zc_x")).to(at::kCUDA)),
                                           drawtest::D(drawtest::A(f.load("zc_weight")).to(at::kCUDA)),
                                           1e-6).cpu());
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
  at::Tensor got4 = drawtest::A(draw::vae_rms_norm(drawtest::D(drawtest::A(f.load("vae_x4")).to(at::kCUDA)), drawtest::D(drawtest::A(f.load("vae_gamma4")).to(at::kCUDA)), 64).cpu());
  at::Tensor want4 = drawtest::A(f.load("vae_out4"));
  CHECK(sizes(got4) == sizes(want4));
  CHECK(drawtest::rel_err(got4, want4, 1e-3) <= 1e-3);

  at::Tensor got5 = drawtest::A(draw::vae_rms_norm(drawtest::D(drawtest::A(f.load("vae_x5")).to(at::kCUDA)), drawtest::D(drawtest::A(f.load("vae_gamma5")).to(at::kCUDA)), 64).cpu());
  at::Tensor want5 = drawtest::A(f.load("vae_out5"));
  CHECK(sizes(got5) == sizes(want5));
  CHECK(drawtest::rel_err(got5, want5, 1e-3) <= 1e-3);

  // F.normalize works along the channel axis, so with gamma=1 every spatial position ends
  // up with a channel vector of norm sqrt(dim); the whole tensor's Frobenius norm is then
  // sqrt(dim) * sqrt(H*W).
  at::Tensor unit = drawtest::A(draw::vae_rms_norm(drawtest::D(drawtest::A(f.load("vae_x4")).to(at::kCUDA)), drawtest::D(at::ones_like(drawtest::A(f.load("vae_gamma4"))).to(at::kCUDA)), 64).cpu());
  const double want_norm = std::sqrt(64.0) * std::sqrt(8.0 * 8.0);
  CHECK(std::abs(unit.norm().item<double>() - want_norm) < 1e-3);
}

TEST_CASE("rms_norm_fp32 runs in the input dtype with the weight cast") {
  const auto &f = ops_fixture();
  at::Tensor xref = drawtest::A(f.load("zc_x")).to(at::kCUDA);
  at::Tensor wref = drawtest::A(f.load("zc_weight")).to(at::kCUDA);
  at::Tensor got = drawtest::A(draw::rms_norm_fp32(drawtest::D(xref), drawtest::D(wref), 1e-6).cpu());
  CHECK(sizes(got) == std::vector<int64_t>({1, 16, 512}));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got, at::rms_norm(xref, {512}, wref, 1e-6).cpu()));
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
  // mean over dim 0 of the [rows, C, M] strided form (the avg_down walk):
  // at::mean(2) of the (b, out_dim, C, 1, H, W) contiguous tensor. rows both
  // single and multi (the row-pitch decode in byte_row_start).
  for (const auto shape : {std::vector<int64_t>{1, 48, 3, 1, 24, 24},
                           std::vector<int64_t>{2, 48, 3, 1, 8, 8},
                           std::vector<int64_t>{2, 16, 4, 1, 32, 32}}) {
    at::Tensor p =
        at::randn(shape, at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA));
    const int64_t b = shape[0], od = shape[1], c = shape[2], h = shape[4], w = shape[5];
    at::Tensor got = drawtest::A(
        draw::reduce_mean_strided(drawtest::D(p), c, h * w, h * w, b * od));
    got = got.view({b, od, 1, h, w});
    at::Tensor want = p.mean(2);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // The vec4 gate refuses a non-multiple-of-4 M rather than misreducing.
  at::Tensor odd = at::randn({1, 2, 3, 1, 5, 5}, at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA));
  bool threw = false;
  try {
    (void)draw::reduce_mean_strided(drawtest::D(odd), 3, 20, 20, 2);
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw);
}

TEST_CASE("aminmax over the last dim and nonzero are bitwise the ATen walks") {
  if (!at::cuda::is_available()) return;
  at::manual_seed(13);
  // aminmax over the last dim: the quant scale form (rows x 4096 fp32), a
  // bf16 multi-row form (widen-exactly path), and a small odd tail.
  for (const auto &[shape, dt] :
       {std::make_pair(std::vector<int64_t>{4096, 4096}, at::kFloat),
        std::make_pair(std::vector<int64_t>{2, 48, 256}, at::kBFloat16),
        std::make_pair(std::vector<int64_t>{7, 33}, at::kFloat)}) {
    at::Tensor x = at::randn(shape, at::TensorOptions().dtype(dt).device(at::kCUDA));
    auto [gmn, gmx] = draw::reduce_aminmax_lastdim(x);
    auto [wmn, wmx] = at::aminmax(x, /*dim=*/-1, /*keepdim=*/true);
    CHECK(sizes(gmn) == sizes(wmn));
    CHECK(sizes(gmx) == sizes(wmx));
    CHECK(at::equal(gmn, wmn));
    CHECK(at::equal(gmx, wmx));
  }
  // NaN propagates into both outputs (ATen's MinMaxOps isnan selection); the
  // compare is bitwise (int-viewed) because at::equal treats NaN != NaN.
  {
    at::Tensor x = at::randn({4, 16}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    x[2][5] = std::numeric_limits<float>::quiet_NaN();
    auto [gmn, gmx] = draw::reduce_aminmax_lastdim(x);
    auto [wmn, wmx] = at::aminmax(x, -1, true);
    CHECK(at::equal(gmn.view(at::kInt), wmn.view(at::kInt)));
    CHECK(at::equal(gmx.view(at::kInt), wmx.view(at::kInt)));
    CHECK(std::isnan(wmn[2][0].item<double>()));
    CHECK(std::isnan(wmx[2][0].item<double>()));
  }
  // nonzero: value-dependent size + the D2H sync, 1-D bool CUDA (dense,
  // sparse, all-true, empty), CPU bool, output shape {n, 1} like ATen's.
  {
    auto bopts = at::TensorOptions().dtype(at::kBool).device(at::kCUDA);
    at::Tensor sparse_mask = at::zeros({6}, bopts);
    sparse_mask[1].fill_(true);
    sparse_mask[3].fill_(true);
    sparse_mask[4].fill_(true);
    for (const auto &mask : {at::ones({64}, bopts), sparse_mask, at::zeros({33}, bopts)}) {
      at::Tensor got = draw::nonzero(mask);
      at::Tensor want = at::nonzero(mask);
      (void)got; (void)want;
      CHECK(sizes(got) == sizes(want));
      CHECK(at::equal(got, want));
    }
    at::Tensor cpu_mask = at::zeros({4}, at::TensorOptions().dtype(at::kBool));
    cpu_mask[0].fill_(true);
    cpu_mask[2].fill_(true);
    CHECK(at::equal(draw::nonzero(cpu_mask), at::nonzero(cpu_mask)));
    // Outside the claim: 2-D and non-bool throw.
    CHECK_THROWS_AS(draw::nonzero(at::ones({4, 4}, bopts)), std::runtime_error);
    CHECK_THROWS_AS(draw::nonzero(at::randn({16}, at::TensorOptions().dtype(at::kFloat)
                                                       .device(at::kCUDA))),
                    std::runtime_error);
  }
}

TEST_CASE("the copy family is bitwise the ATen walk") {
  if (!at::cuda::is_available()) return;
  at::manual_seed(11);
  const auto opts_f = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  const auto opts_b = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  // casts, both directions, contiguous and channels-last (Preserve layout)
  at::Tensor x = at::randn({2, 3, 8, 8}, opts_f);
  at::Tensor xcl = x.to(at::MemoryFormat::ChannelsLast);
  at::Tensor xb = x.to(at::kBFloat16);
  CHECK(at::equal(drawtest::A(drawtest::D(x).to(draw::DType::BFloat16)), xb.to(at::kBFloat16)));
  CHECK(at::equal(drawtest::A(drawtest::D(xb).to(draw::DType::Float)), xb.to(at::kFloat)));
  at::Tensor got_cl = drawtest::A(drawtest::D(xcl).to(draw::DType::BFloat16));
  at::Tensor want_cl = xcl.to(at::kBFloat16);
  CHECK(at::equal(got_cl, want_cl));
  CHECK(got_cl.is_contiguous(at::MemoryFormat::ChannelsLast) ==
        want_cl.is_contiguous(at::MemoryFormat::ChannelsLast));
  CHECK(got_cl.strides().vec() == want_cl.strides().vec());
  // CPU sides
  at::Tensor xc = x.cpu(), xbc = xb.cpu();
  CHECK(at::equal(drawtest::A(drawtest::D(xc).to(draw::DType::BFloat16)), xbc));
  CHECK(at::equal(drawtest::A(drawtest::D(xbc).to(draw::DType::Float)), xbc.to(at::kFloat)));
  // D2H cast
  CHECK(at::equal(drawtest::A(drawtest::D(xb).to(draw::DType::Float)).cpu(), xb.cpu().to(at::kFloat)));
  // The tiled-transpose arm's real shapes: multi-tile CL<->C conversions,
  // the 6-D (H,2,W,2) interleave materializations, and an int8 2-D transpose
  // (the es==1 path through the same kernel). Two kernel bugs lived ONLY
  // here: an unaligned pair-store fallback that dropped every odd run
  // element, and a non-paired store that covered half the run slots.
  for (auto &shape : {std::vector<int64_t>{1, 64, 33, 65}, {1, 128, 1, 130, 1026},
                      {1, 576, 15, 2, 256, 2}}) {
    at::Tensor t = at::rand(at::IntArrayRef(shape), opts_b) * 100.0;
    if (shape.size() == 4) {
      at::Tensor tcl = t.to(at::MemoryFormat::ChannelsLast);
      at::Tensor c1 = at::empty(at::IntArrayRef(shape), opts_b);
      drawtest::D(c1).copy_(drawtest::D(tcl));
      CHECK(at::equal(c1, t));
      at::Tensor c2 = at::empty(at::IntArrayRef(shape), opts_b).to(at::MemoryFormat::ChannelsLast);
      drawtest::D(c2).copy_(drawtest::D(t));
      CHECK(at::equal(c2, t));
    } else {
      at::Tensor c3 = at::empty(at::IntArrayRef(shape), opts_b);
      drawtest::D(c3).copy_(drawtest::D(t));
      CHECK(at::equal(c3, t.contiguous()));
    }
  }
  {
    at::Tensor u = at::rand({1, 64, 32, 64}, opts_b) * 100.0;
    at::Tensor uv = u.view({1, 64, 32, 1, 64, 1}).expand({1, 64, 32, 2, 64, 2});
    at::Tensor uc = at::empty({1, 64, 32, 2, 64, 2}, opts_b);
    drawtest::D(uc).copy_(drawtest::D(uv));
    CHECK(at::equal(uc, uv.contiguous()));
  }
  {
    const auto opts_c = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
    at::Tensor w = at::randint(-64, 64, {1152, 4096}, opts_c);
    at::Tensor wt = at::empty({4096, 1152}, opts_c);
    drawtest::D(wt).copy_(drawtest::D(w.t()));
    CHECK(at::equal(wt, w.t().contiguous()));
  }
  // H2D cast through a strided view target
  at::Tensor dst = at::empty({2, 3, 8, 8}, opts_b).to(at::MemoryFormat::ChannelsLast);
  dst.fill_(0);
  at::Tensor dst_view = dst[1];
  at::Tensor src_view = x[1];
  draw::Tensor dsv = drawtest::D(dst_view);
  draw::Tensor ssv = drawtest::D(src_view.to(at::kBFloat16));
  dsv.copy_(ssv);
  at::Tensor want_dst = at::empty({2, 3, 8, 8}, opts_b).to(at::MemoryFormat::ChannelsLast);
  want_dst.fill_(0);
  want_dst[1].copy_(src_view.to(at::kBFloat16));
  CHECK(at::equal(dst, want_dst));
  // clone preserves strides and materializes
  at::Tensor cloned = drawtest::A(drawtest::D(xcl).clone());
  CHECK(cloned.strides().vec() == xcl.strides().vec());
  CHECK(at::equal(cloned, xcl));
  // fill / zero
  draw::Tensor f = drawtest::D(at::empty({2, 3, 8, 8}, opts_b));
  f.fill_(2.0);
  CHECK(at::equal(drawtest::A(f), at::full({2, 3, 8, 8}, 2.0, opts_b)));
  f.zero_();
  CHECK(at::equal(drawtest::A(f), at::zeros({2, 3, 8, 8}, opts_b)));
  // item reads across dtypes/devices
  at::Tensor one = at::tensor({0.25f}, opts_f);
  CHECK(drawtest::D(one).item<double>() == one.item<double>());
  at::Tensor oneb = at::tensor({0.25f}).to(opts_b);
  CHECK(drawtest::D(oneb).item<double>() == oneb.item<double>());
  at::Tensor oneh = at::tensor({2}).to(at::TensorOptions().dtype(at::kLong).device(at::kCUDA));
  CHECK(drawtest::D(oneh).item<int64_t>() == 2);
}

TEST_CASE("cpu half conversions match c10 bit for bit") {
  // Sweep normal values, subnormals, zero, inf, and the fp32->fp16 rounding
  // boundary through both directions.
  std::vector<uint16_t> bits;
  for (uint32_t b = 0; b <= 0x7C00; b += 1) {
    bits.push_back(static_cast<uint16_t>(b));
    if (bits.size() >= 40000) break;
  }
  bits.push_back(0x7C00);   // inf
  bits.push_back(0x8000);   // -0
  bits.push_back(0x0400);   // smallest normal
  at::Tensor h = at::from_blob(bits.data(), {static_cast<int64_t>(bits.size())},
                               at::TensorOptions().dtype(at::kHalf));
  at::Tensor want = h.to(at::kFloat);
  at::Tensor got = drawtest::A(drawtest::D(h.clone()).to(draw::DType::Float));
  CHECK(at::equal(got, want));
  at::Tensor f = want.clone();
  at::Tensor got16 = drawtest::A(drawtest::D(f).to(draw::DType::Half));
  CHECK(at::equal(got16, h));
}
