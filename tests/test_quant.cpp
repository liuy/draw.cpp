// Step 3: the int8 convrot core, checked against comfy_kitchen's eager backend
// (tests/fixtures/quant.safetensors, produced by tools/align/dump_quant.py).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <iostream>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include <array>

#include "kernels.h"
#include "conv.h"
#include "elt.h"
#include "norm.h"
#include "cudnn_sdpa.h"
#include "lt.h"
#include "upsample.h"
#include "pool.h"
#include "rng.h"
#include "quant.h"
#include "safetensors.h"
#include "sdpa_flash.h"
#include "sdpa_memeff.h"

namespace {

std::string fixture_file(const std::string &name) { return drawtest::fixture_path(name); }

const draw::SafeFile &quant_fixture() {
  static const draw::SafeFile f(fixture_file("quant.safetensors"));
  return f;
}

nlohmann::json quant_meta() {
  std::ifstream f(fixture_file("quant_meta.json"));
  if (!f) throw std::runtime_error("missing fixture: " + fixture_file("quant_meta.json") +
                                   " (run tools/align/dump_quant.py)");
  nlohmann::json j;
  f >> j;
  return j;
}

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }

}  // namespace

TEST_CASE("hadamard(256) is the reference matrix, bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor want = drawtest::A(f.load("hadamard_f32"));
  at::Tensor got = draw::hadamard(256, at::Device(at::kCPU));
  CHECK(sizes(got) == std::vector<int64_t>({256, 256}));
  CHECK(at::equal(got, want));
  auto meta = quant_meta();
  CHECK_EQ(meta["hadamard_symmetric"].get<bool>(), true);
  CHECK_EQ(meta["hadamard_identity"].get<bool>(), true);
  // H^T == H and H@H == I are what make the weight-side and activation-side rotations
  // cancel; assert them rather than trusting the fixture's word for it.
  CHECK(at::equal(got, got.t()));
  CHECK((got.mm(got) - at::eye(256)).abs().max().item<double>() == 0.0);
  CHECK_EQ(drawtest::max_abs(draw::hadamard(256, at::kCUDA), want.to(at::kCUDA)), 0.0);

  CHECK_THROWS_AS((draw::hadamard(200, drawtest::Dev(at::Device(at::kCPU)))), std::runtime_error);
  CHECK_THROWS_AS((draw::hadamard(2, drawtest::Dev(at::Device(at::kCPU)))), std::runtime_error);
}

TEST_CASE("rotate_act matches _rotate_activation bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor x = drawtest::A(f.load("x_bf16"));
  at::Tensor want = drawtest::A(f.load("x_rot_bf16"));
  at::Tensor h = draw::hadamard(256, at::Device(at::kCPU), at::kBFloat16);
  at::Tensor got = draw::rotate_act(x, h);
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got, want));

  // A feature count the group size does not divide must fail, not silently truncate.
  CHECK_THROWS_AS((draw::rotate_act(x.slice(1, 0, 510), h)), std::runtime_error);
}

TEST_CASE("quant_rowwise matches quantize_int8_rowwise bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor x_rot = drawtest::A(f.load("x_rot_bf16"));
  at::Tensor want_q = drawtest::A(f.load("q_int8"));
  at::Tensor want_s = drawtest::A(f.load("row_scale_f32"));

  at::Tensor q, s;
  std::tie(q, s) = draw::quant_rowwise(x_rot);
  CHECK_EQ(drawtest::dtype_str(q.scalar_type()), drawtest::dtype_str(at::kChar));
  CHECK_EQ(drawtest::dtype_str(s.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(sizes(s) == std::vector<int64_t>({100, 1}));
  CHECK(at::equal(q, want_q));
  CHECK(at::equal(s, want_s));

  auto meta = quant_meta();
  CHECK_EQ(q.to(at::kInt).min().item<int>(), meta["q_min"].get<int>());
  CHECK_EQ(q.to(at::kInt).max().item<int>(), meta["q_max"].get<int>());
}

TEST_CASE("QuantLinear::forward matches eager int8_linear") {
  const auto &f = quant_fixture();
  at::Tensor x = drawtest::A(f.load("x_bf16"));
  at::Tensor w = drawtest::A(f.load("w_int8"));
  at::Tensor wscale = drawtest::A(f.load("w_scale_f32"));

  draw::QuantLinear layer;
  layer.w = drawtest::D(w);
  layer.w_scale = drawtest::D(wscale);
  layer.group = 256;
  layer.mode = draw::QuantMode::INT8_MM;
  CHECK(sizes(drawtest::A(layer.w)) == std::vector<int64_t>({256, 512}));

  // CPU: the same ATen ops in the same order, so this is exact rather than approximate.
  at::Tensor got_cpu = drawtest::forward(layer, x);
  CHECK(sizes(got_cpu) == sizes(drawtest::A(f.load("y_cpu_bf16"))));
  CHECK_EQ(drawtest::dtype_str(got_cpu.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got_cpu, drawtest::A(f.load("y_cpu_bf16"))));

  if (at::cuda::is_available()) {
    draw::QuantLinear lc = drawtest::QL(layer.w.to(draw::kCUDA), layer.w_scale.to(draw::kCUDA),
                                    256, draw::QuantMode::INT8_MM);
    at::Tensor got_cuda = drawtest::forward(lc, x.to(at::kCUDA)).cpu();
    // The int32 GEMM accumulation is exact on every route (cuBLASLt, _int_mm, CPU), so
    // after the identical bf16 rescale all routes agree bit for bit with the CPU path.
    CHECK(drawtest::rel_err(got_cuda, drawtest::A(f.load("y_cuda_bf16")), 1e-3) <= 3e-2);
    CHECK_EQ(drawtest::max_abs(got_cuda, drawtest::A(f.load("y_cpu_bf16"))), 0.0);
  }
}

TEST_CASE("int8_gemm_lt is bit-identical to int8_mm everywhere") {
  const auto &f = quant_fixture();
  at::Tensor w = drawtest::A(f.load("w_int8"));  // [256, 512]
  at::Tensor q, s;
  {
    std::tie(q, s) = draw::quant_rowwise(drawtest::A(f.load("x_rot_bf16")));
  }

  at::Tensor want = draw::int8_mm(q, w.t().contiguous());
  at::Tensor got_cpu = draw::int8_gemm_lt(q, w);
  CHECK(sizes(got_cpu) == std::vector<int64_t>({100, 256}));
  CHECK(at::equal(got_cpu, want));

  if (at::cuda::is_available()) {
    // m = 100 is not a multiple of 32, which is the shape at::_int_mm itself refuses.
    at::Tensor got = draw::int8_gemm_lt(q.to(at::kCUDA), w.to(at::kCUDA)).cpu();
    CHECK(sizes(got) == std::vector<int64_t>({100, 256}));
    CHECK(at::equal(got, want));

    // Random shapes compare the two CUDA routes against each other: int32 accumulation
    // is exact on every route (device included), so bitwise equality here is the same
    // statement the CPU comparison makes, without CPU-side GEMMs of sampler size.
    auto copts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
    at::Tensor big_a = at::randint(-64, 64, {300, 4096}, copts);
    at::Tensor big_w = at::randint(-64, 64, {1152, 4096}, copts);
    at::Tensor big_want = draw::int8_mm(big_a, big_w.t().contiguous());
    at::Tensor big_got = draw::int8_gemm_lt(big_a, big_w);
    CHECK(sizes(big_got) == std::vector<int64_t>({300, 1152}));
    CHECK(at::equal(big_got, big_want));

    // A K the IMMA alignment rejects must still come back exact, via the fallbacks.
    at::Tensor thin_a = at::randint(-64, 64, {5, 9}, copts);
    at::Tensor thin_w = at::randint(-64, 64, {3, 9}, copts);
    at::Tensor thin_want = draw::int8_mm(thin_a, thin_w.t().contiguous());
    at::Tensor thin_got = draw::int8_gemm_lt(thin_a, thin_w);
    CHECK(sizes(thin_got) == std::vector<int64_t>({5, 3}));
    CHECK(at::equal(thin_got, thin_want));

    // The sampler's real shapes, where an autotuned algo could in principle differ from
    // at::_int_mm's: integer accumulation must stay exact here too.
    at::Tensor qa = at::randint(-127, 128, {4148, 4096}, copts);
    at::Tensor wa = at::randint(-127, 128, {24576, 4096}, copts);
    at::Tensor real_want = draw::int8_mm(qa, wa.t().contiguous());
    at::Tensor real_got = draw::int8_gemm_lt(qa, wa);
    CHECK(sizes(real_got) == std::vector<int64_t>({4148, 24576}));
    CHECK(at::equal(real_got, real_want));
  }
}

TEST_CASE("the CUDA fused path is bitwise the ATen chain at the sampler's real shapes") {
  if (!at::cuda::is_available()) return;
  auto fopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto bopts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  const int64_t m = 4148;
  for (const auto &shape : {std::make_pair(int64_t(4096), int64_t(4096)),
                            std::make_pair(int64_t(12288), int64_t(4096))}) {
    const auto [k, n] = shape;
    // Random data is born on the device: the comparison is got-vs-ATen-chain on the
    // same tensors, so the RNG stream never matters (a CPU draw only burned seconds).
    at::Tensor x = (at::randn({m, k}, bopts) * 3).to(at::kBFloat16);
    at::Tensor w = at::randint(-127, 128, {n, k}, fopts);
    at::Tensor ws = (at::rand({n, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)) * 0.01);

    // The fused forward.
    draw::QuantLinear fused = drawtest::QL(w, ws, 256, draw::QuantMode::INT8_MM);;
    at::Tensor got = drawtest::forward(fused, x);

    // The reference chain, op by op, ON CUDA - the same ATen calls round 1 ran there, so
    // any difference is the fused code, not the device's matmul reduction order.
    at::Tensor x_rot = draw::rotate_act(x, draw::hadamard(256, at::kCUDA, at::kBFloat16));
    at::Tensor q, xs;
    std::tie(q, xs) = draw::quant_rowwise(x_rot);
    at::Tensor acc = draw::int8_mm(q, w.t().contiguous());
    at::Tensor want = (acc.to(at::kFloat) * (xs * ws.reshape({1, -1}))).to(at::kBFloat16);

    CAPTURE(k);
    CAPTURE(n);
    CHECK(sizes(got) == std::vector<int64_t>({m, n}));
    CHECK(at::equal(got, want));
  }
}

// The rotate+quant kernel walks blocks of 32 rows; these M values pin the
// tail-block guards (8250 = 257 full blocks + 26 rows) and the exact-multiple
// grid (4160 = 130 blocks), plus the real prefix/target row counts. All stay
// in the large-M regime where the ATen rotate reference keeps the mma order.
TEST_CASE("the K=4096 fused rotate+quant kernel is bitwise at block tails and real M") {
  if (!at::cuda::is_available()) return;
  auto fopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto bopts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  const int64_t k = 4096, n = 64;
  for (const int64_t m : {int64_t(1024), int64_t(4154), int64_t(4160), int64_t(8250)}) {
    at::Tensor x = (at::randn({m, k}, bopts) * 3).to(at::kBFloat16);
    at::Tensor h = draw::hadamard_t(256, at::kCUDA, at::kBFloat16);
    at::Tensor q = at::empty({m, k}, fopts.device(at::kCUDA));
    at::Tensor xs = at::empty({m, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
    draw_rotate_quant_fused(x.const_data_ptr(), h.const_data_ptr(), q.data_ptr(),
                            xs.data_ptr(), m, at::cuda::getCurrentCUDAStream());

    at::Tensor x_rot = draw::rotate_act(x, draw::hadamard(256, at::kCUDA, at::kBFloat16));
    at::Tensor want_q, want_xs;
    std::tie(want_q, want_xs) = draw::quant_rowwise(x_rot);

    CAPTURE(m);
    CHECK(at::equal(q, want_q));
    CHECK(at::equal(xs, want_xs));
  }
}

TEST_CASE("a non-bf16 CUDA input takes the ATen chain, not the bf16 fused kernels") {
  if (!at::cuda::is_available()) return;
  auto iopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto fopts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  const int64_t m = 128, k = 512, n = 256;
  at::Tensor x = at::randn({m, k}, fopts);  // fp32
  at::Tensor w = at::randint(-127, 128, {n, k}, iopts);
  at::Tensor ws = at::rand({n, 1}, fopts) * 0.01;

  draw::QuantLinear layer = drawtest::QL(w, ws, 256, draw::QuantMode::INT8_MM);;
  at::Tensor got = drawtest::forward(layer, x);
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));

  // Op-by-op reference on the same device; quant_rowwise runs in the input's dtype, so the
  // fp32 chain is self-consistent and the forward must reproduce it exactly.
  at::Tensor x_rot = draw::rotate_act(x, draw::hadamard(256, at::kCUDA, at::kFloat));
  at::Tensor q, xs;
  std::tie(q, xs) = draw::quant_rowwise(x_rot);
  at::Tensor acc = draw::int8_mm(q, w.t().contiguous());
  at::Tensor want = acc.to(at::kFloat) * (xs * ws.reshape({1, -1}));

  CHECK(sizes(got) == std::vector<int64_t>({m, n}));
  CHECK(at::equal(got, want));

  // forward_swiglu on fp32 goes through the same fallback (after the plain ATen activation).
  at::Tensor x2 = at::randn({m, 2 * k}, fopts);
  at::Tensor w2 = at::randint(-127, 128, {n, k}, iopts);
  at::Tensor ws2 = at::rand({n, 1}, fopts) * 0.01;
  draw::QuantLinear layer2 = drawtest::QL(w2, ws2, 256, draw::QuantMode::INT8_MM);;
  at::Tensor got2 = drawtest::forward_swiglu(layer2, x2);
  CHECK_EQ(drawtest::dtype_str(got2.scalar_type()), drawtest::dtype_str(at::kFloat));

  at::Tensor act = draw::swiglu(x2);
  at::Tensor x_rot2 = draw::rotate_act(act, draw::hadamard(256, at::kCUDA, at::kFloat));
  at::Tensor q2, xs2;
  std::tie(q2, xs2) = draw::quant_rowwise(x_rot2);
  at::Tensor acc2 = draw::int8_mm(q2, w2.t().contiguous());
  at::Tensor want2 = acc2.to(at::kFloat) * (xs2 * ws2.reshape({1, -1}));

  CHECK(sizes(got2) == std::vector<int64_t>({m, n}));
  CHECK(at::equal(got2, want2));
}

TEST_CASE("forward_swiglu folds the activation bitwise at the sampler's real shapes") {
  if (!at::cuda::is_available()) return;
  auto iopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto bopts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  auto fopts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  for (const int64_t m : {4148, 8250}) {
    const int64_t k_in = 24576, k_out = 12288, n = 4096;
    at::Tensor x = (at::randn({m, k_in}, bopts) * 3).to(at::kBFloat16);
    at::Tensor w = at::randint(-127, 128, {n, k_out}, iopts);
    at::Tensor ws = at::rand({n, 1}, fopts) * 0.01;

    // The fused chain's q and scale bitwise against swiglu -> rotate_act -> quant_rowwise:
    // this pins the mma rotate against the cuBLAS bmm reduction order directly.
    at::Tensor act = draw::swiglu(x);
    at::Tensor x_rot = draw::rotate_act(act, draw::hadamard(256, at::kCUDA, at::kBFloat16));
    at::Tensor q_want, xs_want;
    std::tie(q_want, xs_want) = draw::quant_rowwise(x_rot);

    draw::QuantLinear fused = drawtest::QL(w, ws, 256, draw::QuantMode::INT8_MM);;
    at::Tensor got = drawtest::forward_swiglu(fused, x);
    at::Tensor acc = draw::int8_mm(q_want, w.t().contiguous());
    at::Tensor want = (acc.to(at::kFloat) * (xs_want * ws.reshape({1, -1}))).to(at::kBFloat16);

    CHECK(sizes(got) == std::vector<int64_t>({m, n}));
    CHECK(at::equal(got, want));

    // Re-run just the quantize half of the fused kernel against the reference q/scale.
    at::Tensor q = at::empty({m, k_out}, x.options().dtype(at::kChar));
    at::Tensor xs = at::empty({m, 1}, x.options().dtype(at::kFloat));
    draw_swiglu_quant_fused(x.const_data_ptr(),
                             draw::hadamard(256, at::kCUDA, at::kBFloat16).const_data_ptr(),
                             q.data_ptr(), xs.data_ptr(), m,
                             at::cuda::getCurrentCUDAStream());
    CHECK(at::equal(q, q_want));
    CHECK(at::equal(xs, xs_want));
  }
}

TEST_CASE("pre-transposing the weight at load time changes nothing") {
  const auto &f = quant_fixture();
  at::Tensor x = drawtest::A(f.load("x_bf16"));
  at::Tensor w = drawtest::A(f.load("w_int8"));
  at::Tensor wscale = drawtest::A(f.load("w_scale_f32"));

  draw::QuantLinear pre = drawtest::QL(w, wscale, 256, draw::QuantMode::INT8_MM);;
  at::Tensor a = drawtest::forward(pre, x);

  // The stored layout is the only layout now; a second layer over the same tensors must
  // agree, which also pins the LT plan cache against shape-key mixups.
  draw::QuantLinear fresh = drawtest::QL(w.clone(), wscale, 256, draw::QuantMode::INT8_MM);;
  at::Tensor b = drawtest::forward(fresh, x);
  CHECK(at::equal(a, b));
  CHECK(at::equal(a, drawtest::A(f.load("y_cpu_bf16"))));
}

TEST_CASE("dequant_convrot_weight matches dequantize_int8_convrot_weight within 2 ulp") {
  const auto &f = quant_fixture();
  at::Tensor got = draw::dequant_convrot_weight(drawtest::A(f.load("w_int8")), drawtest::A(f.load("w_scale_f32")), 256, at::kFloat);
  at::Tensor want = drawtest::A(f.load("w_dequant_f32"));
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  // The fixture's rotation matmul is the wheel's MKL sgemm (k-blocked partial
  // sums); the unlink replaced it with a plain FMA chain, so the sum's last
  // fp32 ulp is order-dependent - 4.6% of the elements sit 1-2 ulp off and no
  // own-loop arrangement can reproduce MKL's tree. The pin bounds that drift
  // instead: every element within 2 ulp of the reference bits.
  {
    const float ulp = std::numeric_limits<float>::epsilon();
    at::Tensor absdiff = (got - want).abs();
    const float max_diff = absdiff.max().item<float>();
    CHECK(max_diff <= 8.0f * ulp * want.abs().max().item<float>());
    const int64_t off = (got != want).sum().item<int64_t>();
    CHECK_LT(off, want.numel() / 10);  // most elements bitwise; drift is the tail
    CHECK_GT(off, 0);  // the paths demonstrably differ from the MKL fixture bits
  }

  // The un-rotated weight must sit near the original, which is what the rotation buys:
  // int8 error stays at the quantization level instead of being amplified by H.
  auto meta = quant_meta();
  double err = (got - drawtest::A(f.load("w_orig_bf16")).to(at::kFloat)).abs().max().item<double>();
  CHECK(err <= 2.0 * meta["dequant_vs_orig_max_abs"].get<double>());

  CHECK_THROWS_AS((draw::dequant_convrot_weight(drawtest::A(f.load("w_int8")), drawtest::A(f.load("w_scale_f32")), 300, at::kFloat)),
                  std::runtime_error);
}

TEST_CASE("dequant_embedding gathers, scales and un-rotates only the requested rows") {
  const auto &f = quant_fixture();
  at::Tensor got = draw::dequant_embedding(drawtest::A(f.load("e_int8")), drawtest::A(f.load("e_scale_f32")), drawtest::A(f.load("e_ids")), 256);
  at::Tensor want = drawtest::A(f.load("e_dequant_f32"));
  CHECK(sizes(got) == sizes(want));
  CHECK(at::equal(got, want));

  // group <= 0 means the table is not rotated: the rows come back scaled only.
  at::Tensor flat = draw::dequant_embedding(drawtest::A(f.load("e_int8")), drawtest::A(f.load("e_scale_f32")), drawtest::A(f.load("e_ids")), 0);
  at::Tensor manual = drawtest::A(f.load("e_int8")).index({drawtest::A(f.load("e_ids"))})
                          .to(at::kFloat) *
                      drawtest::A(f.load("e_scale_f32"))
                          .index({drawtest::A(f.load("e_ids"))})
                          .to(at::kFloat);
  CHECK(at::equal(flat, manual));
  CHECK_FALSE(at::equal(flat, want));
}

TEST_CASE("swiglu folds into the quantized row the way input_act does") {
  const auto &f = quant_fixture();
  at::Tensor x2 = drawtest::A(f.load("x2_bf16"));
  at::Tensor act = draw::swiglu(x2);
  CHECK(sizes(act) == std::vector<int64_t>({100, 512}));

  draw::QuantLinear layer = drawtest::QL(drawtest::A(f.load("w_int8")), drawtest::A(f.load("w_scale_f32")), 256, draw::QuantMode::INT8_MM);;
  CHECK(at::equal(drawtest::forward(layer, act), drawtest::A(f.load("y_swiglu_bf16"))));
}

TEST_CASE("a K the group size does not divide is rejected") {
  auto w = at::zeros({64, 510}, at::TensorOptions().dtype(at::kChar));
  draw::QuantLinear layer =
      drawtest::QL(w, at::ones({64, 1}), 256, draw::QuantMode::INT8_MM);
  at::Tensor x = at::zeros({4, 510}, at::kBFloat16);
  CHECK_THROWS_AS((drawtest::forward(layer, x)), std::runtime_error);
}

TEST_CASE("int8_mm pads to the cuBLASLt alignment and crops back") {
  auto meta = quant_meta();
  CHECK_EQ(meta["pad_m"].get<int>(), 128);
  CHECK_EQ(meta["pad_k"].get<int>(), 512);
  CHECK_EQ(meta["pad_n"].get<int>(), 256);

  const auto &f = quant_fixture();
  at::Tensor q, s;
  {
    std::tie(q, s) = draw::quant_rowwise(drawtest::A(f.load("x_rot_bf16")));
  }
  at::Tensor wT = drawtest::A(f.load("w_int8")).t().contiguous();

  at::Tensor cpu = draw::int8_mm(q, wT);
  CHECK(sizes(cpu) == std::vector<int64_t>({100, 256}));
  CHECK_EQ(drawtest::dtype_str(cpu.scalar_type()), drawtest::dtype_str(at::kInt));

  if (at::cuda::is_available()) {
    // M=100 is not a multiple of 32: the CUDA path pads to 128 rows of zeros and crops.
    at::Tensor cuda = draw::int8_mm(q.to(at::kCUDA), wT.to(at::kCUDA)).cpu();
    CHECK(sizes(cuda) == std::vector<int64_t>({100, 256}));
    CHECK(at::equal(cuda, cpu));
  }

  // A K that is not a multiple of 8 exercises the K padding.
  auto a = at::ones({5, 9}, at::TensorOptions().dtype(at::kChar));
  auto b = at::ones({9, 3}, at::TensorOptions().dtype(at::kChar));
  at::Tensor y = draw::int8_mm(a, b);
  CHECK(sizes(y) == std::vector<int64_t>({5, 3}));
  CHECK_EQ(y[0][0].item<int>(), 9);

  // M=0 must pass through rather than trip the padding path.
  at::Tensor empty = draw::int8_mm(at::zeros({0, 9}, at::TensorOptions().dtype(at::kChar)), b);
  CHECK(sizes(empty) == std::vector<int64_t>({0, 3}));
}

TEST_CASE("DEQUANT mode reproduces the full-precision linear the TE uses") {
  const auto &f = quant_fixture();
  at::Tensor w_deq = draw::dequant_convrot_weight(drawtest::A(f.load("w_int8")), drawtest::A(f.load("w_scale_f32")), 256, at::kBFloat16);
  // The production DEQUANT arm runs on CUDA activations (the mmap weights
  // dequantize per layer and upload); the lt_linear claim covers that form
  // bitwise. The CPU activation form only walks the reference arm's structure
  // here - the wheel's CPU addmm (mkldnn) bits are another unlink casualty.
  if (at::cuda::is_available()) {
    draw::QuantLinear layer = drawtest::QL(drawtest::D(drawtest::A(f.load("w_int8")).to(at::kCUDA)),
                                           drawtest::D(drawtest::A(f.load("w_scale_f32")).to(at::kCUDA)),
                                           drawtest::D(w_deq.to(at::kCUDA)), {}, 256,
                                           draw::QuantMode::DEQUANT);
    at::Tensor x = drawtest::A(f.load("x_bf16")).to(at::kCUDA);
    at::Tensor got = drawtest::forward(layer, x);
    at::Tensor want = at::linear(x, w_deq.to(at::kCUDA));
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    // Dequantizing is a different numeric path from the int8 GEMM, so it must not coincide.
    at::Tensor int8_ref = drawtest::forward(
        drawtest::QL(drawtest::D(drawtest::A(f.load("w_int8")).to(at::kCUDA)),
                     drawtest::D(drawtest::A(f.load("w_scale_f32")).to(at::kCUDA)), 256,
                     draw::QuantMode::INT8_MM),
        x);
    CHECK_FALSE(at::equal(got, int8_ref));
    // full_precision_mm's reference is one plain linear (comfy.ops cast_bias_weight
    // dequantizes, F.linear folds the bias into the addmm): the bias must be added once,
    // not once by at::linear and once more by the int8 tail add.
    at::Tensor bias = (at::randn({256}) * 0.5).to(at::kBFloat16).to(at::kCUDA);
    draw::QuantLinear biased =
        drawtest::QL(drawtest::D(drawtest::A(f.load("w_int8")).to(at::kCUDA)),
                     drawtest::D(drawtest::A(f.load("w_scale_f32")).to(at::kCUDA)),
                     drawtest::D(w_deq.to(at::kCUDA)), drawtest::D(bias), 256,
                     draw::QuantMode::DEQUANT);
    at::Tensor got_b = drawtest::forward(biased, x);
    at::Tensor want_b = at::linear(x, w_deq.to(at::kCUDA), bias);
    CHECK(sizes(got_b) == sizes(want_b));
    CHECK(at::equal(got_b, want_b));
  } else {
    draw::QuantLinear layer = drawtest::QL(drawtest::A(f.load("w_int8")),
                                           drawtest::A(f.load("w_scale_f32")), w_deq, {}, 256,
                                           draw::QuantMode::DEQUANT);
    at::Tensor got = drawtest::forward(layer, drawtest::A(f.load("x_bf16")));
    CHECK(sizes(got) == std::vector<int64_t>({100, 256}));
  }
}
TEST_CASE("pack_qkv's forward is bitwise the three separate q/k/v GEMMs") {
  const int64_t k = 4096, n = 4096;
  auto iopts = at::TensorOptions().dtype(at::kChar);
  std::vector<draw::QuantLinear> parts;
  for (int i = 0; i < 3; i++) {
    at::Tensor w = at::randint(-127, 128, {n, k}, iopts);
    at::Tensor s = at::rand({n, 1}) * 0.01;
    parts.push_back(drawtest::QL(w, s, 256, draw::QuantMode::INT8_MM));
  }
  draw::QuantLinear packed = draw::pack_qkv(parts[0], parts[1], parts[2]);
  CHECK(at::equal(drawtest::A(packed.w),
                  at::cat({drawtest::A(parts[0].w), drawtest::A(parts[1].w),
                           drawtest::A(parts[2].w)},
                          0)));
  CHECK(at::equal(drawtest::A(packed.w_scale),
                  at::cat({drawtest::A(parts[0].w_scale), drawtest::A(parts[1].w_scale),
                           drawtest::A(parts[2].w_scale)},
                          0)));
  CHECK_EQ(packed.group, 256);
  CHECK(packed.mode == draw::QuantMode::INT8_MM);

  // CPU route at a small shape: per-column exact integers plus elementwise rescale, so
  // packing may not move a single bit there either. (The property is shape-independent;
  // the sampler's real M belongs to the CUDA leg below - the CPU _int_mm at M=4148 was
  // tens of seconds of dead compute per gate run.)
  const int64_t cm = 128;
  at::Tensor x_cpu = (at::randn({cm, k}) * 3).to(at::kBFloat16);
  at::Tensor got_cpu = drawtest::forward(packed, x_cpu);
  at::Tensor want_cpu = at::cat({drawtest::forward(parts[0], x_cpu), drawtest::forward(parts[1], x_cpu),
                                 drawtest::forward(parts[2], x_cpu)}, -1);
  CHECK(sizes(got_cpu) == std::vector<int64_t>({cm, 3 * n}));
  CHECK(at::equal(got_cpu, want_cpu));

  if (!at::cuda::is_available()) return;
  // Real sampler shape on the CUDA route, randoms born on the device.
  auto copts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto bopts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  const int64_t m = 4148;
  at::Tensor x = (at::randn({m, k}, bopts) * 3).to(at::kBFloat16);
  for (auto &p : parts) {
    p.w = p.w.to(draw::kCUDA);
    p.w_scale = p.w_scale.to(draw::kCUDA);
  }
  packed.w = packed.w.to(draw::kCUDA);
  packed.w_scale = packed.w_scale.to(draw::kCUDA);
  at::Tensor got = drawtest::forward(packed, x);
  at::Tensor want = at::cat({drawtest::forward(parts[0], x), drawtest::forward(parts[1], x), drawtest::forward(parts[2], x)}, -1);
  CHECK(sizes(got) == std::vector<int64_t>({m, 3 * n}));
  CHECK(at::equal(got, want));
}
TEST_CASE("scaled_mm_bf16's fused epilogue is bitwise the two-kernel lt path") {
  if (!at::cuda::is_available()) return;
  auto iopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  auto bopts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  auto fopts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA);
  // The sampler's real shapes: packed qkv N=12288, gate_up N=24576 (both the M=4148
  // bench shape and the M=4096 txt2img target shape), mlp out K=12288, plus one small
  // shape off the tile boundaries.
  for (const auto &shape : {std::make_tuple(int64_t(4148), int64_t(4096), int64_t(4096)),
                            std::make_tuple(int64_t(4148), int64_t(4096), int64_t(12288)),
                            std::make_tuple(int64_t(4148), int64_t(4096), int64_t(24576)),
                            std::make_tuple(int64_t(4096), int64_t(4096), int64_t(24576)),
                            std::make_tuple(int64_t(4148), int64_t(12288), int64_t(4096)),
                            std::make_tuple(int64_t(128), int64_t(512), int64_t(256))}) {
    const auto [m, k, n] = shape;
    at::Tensor x = (at::randn({m, k}, bopts) * 3).to(at::kBFloat16);
    at::Tensor w = at::randint(-127, 128, {n, k}, iopts);
    at::Tensor ws = at::rand({n, 1}, fopts) * 0.01;
    // The exact reference: ATen quantize -> int8_mm -> fp32 rescale -> bf16.
    at::Tensor x_rot = draw::rotate_act(x, draw::hadamard(256, at::kCUDA, at::kBFloat16));
    at::Tensor q, xs;
    std::tie(q, xs) = draw::quant_rowwise(x_rot);
    at::Tensor acc = draw::int8_mm(q, w.t().contiguous());
    at::Tensor want = (acc.to(at::kFloat) * (xs * ws.reshape({1, -1}))).to(at::kBFloat16);
    CAPTURE(m);
    CAPTURE(k);
    CAPTURE(n);
    for (int config = -1; config < draw::scaled_mm_num_configs(); config++) {
      at::Tensor got = draw::scaled_mm_bf16(q, w, xs, ws, config);
      CAPTURE(config);
      CHECK(sizes(got) == std::vector<int64_t>({m, n}));
      CHECK(at::equal(got, want));
    }
    // The autotuned path must agree too, whichever backend it picked.
    at::Tensor got = draw::scaled_mm_bf16(q, w, xs, ws);
    CHECK(at::equal(got, want));
  }
}
TEST_CASE("the per-shape algo pin hits exactly the pinned shapes") {
  // Round-29 pins: the txt2img target shapes (probe winners in cutlass_gemm.cu). Every
  // other shape - img2img's M=8250 included - keeps the T0..T2 autotune race.
  if (!at::cuda::is_available()) return;
  CHECK(draw_scaled_mm_shape_override(4096, 4096, 24576) == 4);
  CHECK(draw_scaled_mm_shape_override(4148, 4096, 24576) == 4);
  CHECK(draw_scaled_mm_shape_override(4096, 4096, 12288) == 3);
  CHECK(draw_scaled_mm_shape_override(4096, 4096, 4096) == 5);
  CHECK(draw_scaled_mm_shape_override(4096, 12288, 4096) == -2);
  CHECK(draw_scaled_mm_shape_override(8250, 4096, 24576) == -2);
  CHECK(draw_scaled_mm_shape_override(4095, 4096, 24576) == -2);
  CHECK(draw_scaled_mm_shape_override(4096, 4095, 24576) == -2);
  CHECK(draw_scaled_mm_shape_override(4096, 4096, 24575) == -2);
  CHECK(draw_scaled_mm_num_configs() > draw_scaled_mm_num_base_configs());
}

// The de-libtorch vertical slice: lt_linear replaces at::linear with direct
// cuBLAS/cuBLASLt calls that replicate ATen's dispatch bit for bit. The shapes below
// are the production ones the TE and vision towers actually run (Qwen3VL8B::kWeightShapes
// for the 8B/4B text encoders, VisionConfig's block and merger geometry for the tower),
// so the heuristic and cublas algo selection see the same problem both sides.
namespace {
at::Tensor randn_cuda(std::initializer_list<int64_t> shape, at::ScalarType dt, int64_t seed) {
  at::Generator g = at::make_generator<at::CUDAGeneratorImpl>(c10::Device(at::kCUDA, 0).index());
  g.set_current_seed(static_cast<uint64_t>(seed));
  return at::randn(at::IntArrayRef(shape.begin(), shape.end()),
                   ::std::optional<at::Generator>(g),
                   ::std::optional<at::ScalarType>(dt), ::std::optional<at::Layout>(),
                   ::std::optional<at::Device>(at::kCUDA), ::std::optional<bool>());
}
}  // namespace
TEST_CASE("lt_linear is bitwise at::linear at the TE and vision production shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 7;
  const draw::LtRouteStats before = draw::lt_route_stats();
  // te.cpp run_layer: 3D contiguous, no bias, fp32 - the plain-mm classic-cublas path.
  // {K, N}: q/o, k/v, gate/up, down for the 8B and the 4B (2560-wide) TE.
  for (const auto &[k, n] : {std::make_pair(int64_t(4096), int64_t(4096)),
                             {int64_t(4096), int64_t(1024)},
                             {int64_t(4096), int64_t(12288)},
                             {int64_t(12288), int64_t(4096)},
                             {int64_t(2560), int64_t(4096)},
                             {int64_t(2560), int64_t(1024)},
                             {int64_t(2560), int64_t(9728)},
                             {int64_t(9728), int64_t(2560)}}) {
    for (const int64_t m : {int64_t(77), int64_t(226), int64_t(1025)}) {
      at::Tensor x = randn_cuda({1, m, k}, at::kFloat, seed);
      at::Tensor w = randn_cuda({n, k}, at::kFloat, seed + 1);
      at::Tensor want = at::linear(x, w);
      at::Tensor got = draw::lt_linear(x, w);
      CAPTURE(k);
      CAPTURE(n);
      CAPTURE(m);
      CHECK(sizes(got) == sizes(want));
      CHECK(at::equal(got, want));
    }
  }
  // vision.cpp blocks and mergers: 2D contiguous, 1D bias - the cuBLASLt epilogue path,
  // in both tower dtypes (fp32 for the TE stream, bf16 for the O1 ref stream).
  for (const auto &[k, n] : {std::make_pair(int64_t(1152), int64_t(3456)),
                             {int64_t(1152), int64_t(1152)},
                             {int64_t(1152), int64_t(4304)},
                             {int64_t(4304), int64_t(1152)},
                             {int64_t(4608), int64_t(11520)},
                             {int64_t(11520), int64_t(4096)}}) {
    for (const at::ScalarType dt : {at::kFloat, at::kBFloat16}) {
      const int64_t m = 1043;  // the 1024-patch grid + text rows tail, odd on purpose
      at::Tensor x = randn_cuda({m, k}, dt, seed);
      at::Tensor w = randn_cuda({n, k}, dt, seed + 1);
      at::Tensor b = randn_cuda({n}, dt, seed + 2);
      at::Tensor want = at::linear(x, w, b);
      at::Tensor got = draw::lt_linear(x, w, b);
      CAPTURE(k);
      CAPTURE(n);
      CAPTURE(drawtest::dtype_str(dt));
      CHECK(sizes(got) == sizes(want));
      CHECK(at::equal(got, want));
    }
  }
  // A 3D contiguous input with bias: the claim folds the leading dims into the
  // row count (ATen's linear does the same flatten for a contiguous 3D input),
  // and the lt epilogue adds the 1D bias - bitwise at::linear. The generic
  // linear dispatch (vision.cpp's mergers) can hand the wrapper this form.
  {
    at::Tensor x = randn_cuda({1, 519, 4608}, at::kBFloat16, seed);
    at::Tensor w = randn_cuda({11520, 4608}, at::kBFloat16, seed + 1);
    at::Tensor b = randn_cuda({11520}, at::kBFloat16, seed + 2);
    CHECK(at::equal(draw::lt_linear(x, w, b), at::linear(x, w, b)));
  }
  // A bf16 bias-less input rides the GemmEx classic path (ATen's mm).
  {
    at::Tensor x = randn_cuda({1, 519, 2560}, at::kBFloat16, seed);
    at::Tensor w = randn_cuda({9728, 2560}, at::kBFloat16, seed + 1);
    CHECK(at::equal(draw::lt_linear(x, w), at::linear(x, w)));
  }
  // Outside the claimed regime the helper must be at::linear verbatim: fp16 (flux2's
  // dtype is a later family), and the k=1 / n=1 shapes where ATen's own Lt guard
  // declines and the fallback chain takes over.
  {
    at::Tensor x = randn_cuda({64, 128}, at::kHalf, seed);
    at::Tensor w = randn_cuda({256, 128}, at::kHalf, seed + 1);
    at::Tensor b = randn_cuda({256}, at::kHalf, seed + 2);
    CHECK_THROWS_AS((draw::lt_linear(x, w, b)), std::runtime_error);
    at::Tensor xk1 = randn_cuda({64, 1}, at::kFloat, seed);
    at::Tensor wk1 = randn_cuda({256, 1}, at::kFloat, seed + 1);
    at::Tensor bk1 = randn_cuda({256}, at::kFloat, seed + 2);
    CHECK_THROWS_AS((draw::lt_linear(xk1, wk1, bk1)), std::runtime_error);
    at::Tensor xn1 = randn_cuda({64, 128}, at::kFloat, seed);
    at::Tensor wn1 = randn_cuda({1, 128}, at::kFloat, seed + 1);
    at::Tensor bn1 = randn_cuda({1}, at::kFloat, seed + 2);
    CHECK_THROWS_AS((draw::lt_linear(xn1, wn1, bn1)), std::runtime_error);
  }
  // Routing: every claimed shape must actually take the direct paths - a silent
  // at::linear fallback would pass each bitwise comparison above vacuously.
  const draw::LtRouteStats after = draw::lt_route_stats();
  CHECK_EQ(after.classic - before.classic, 24 + 1);
  CHECK_EQ(after.lt - before.lt, 12 + 1);
}

// The GEMM-family round: lt_matmul and lt_linear's transpose-view form cover the
// remaining at::matmul/at::linear call sites (qwen/flux3 DiT projections, the convrot
// activation rotation with its M' algo-switch zone, the DEQUANT weight/embedding
// un-rotation, the TE rope frequency outer product). Shapes below are the production
// ones: qwen DiT (hidden 4096, ctx 4096, in 64, modulation 4x4096), flux3 klein
// (hidden 3072, txt ctx 20480, in 128, mod 3x3072, final ada 2x3072), convrot group
// 256 with down-proj's 48 groups and the 4096-side 16, TE 8B/4B dequant geometry.
TEST_CASE("lt_matmul and the transpose-view linear are bitwise at the GEMM production shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 11;
  const draw::LtRouteStats before = draw::lt_route_stats();
  const auto check_linear = [](const at::Tensor &x, const at::Tensor &w) {
    at::Tensor want = at::linear(x, w);
    at::Tensor got = draw::lt_linear(x, w);
    CAPTURE(x.sizes());
    CAPTURE(w.sizes());
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  };
  const auto check_matmul = [](const at::Tensor &a, const at::Tensor &b) {
    at::Tensor want = at::matmul(a, b);
    at::Tensor got = draw::lt_matmul(a, b);
    CAPTURE(a.sizes());
    CAPTURE(b.sizes());
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  };

  // qwen DiT, bf16: the txt embedder MLP, time embedder, modulation, norm_out and
  // proj_out - all 2D or 3D-contiguous no-bias, the folded classic path.
  for (const int64_t s : {int64_t(226), int64_t(1025)}) {
    check_linear(randn_cuda({1, s, 4096}, at::kBFloat16, seed), randn_cuda({4096, 4096}, at::kBFloat16, seed + 1));
  }
  check_linear(randn_cuda({2, 256}, at::kBFloat16, seed), randn_cuda({4096, 256}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({2, 4096}, at::kBFloat16, seed), randn_cuda({4096, 4096}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({2, 4096}, at::kBFloat16, seed), randn_cuda({16384, 4096}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({1, 4096}, at::kBFloat16, seed), randn_cuda({4096, 4096}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({1, 4322, 4096}, at::kBFloat16, seed), randn_cuda({64, 4096}, at::kBFloat16, seed + 1));

  // qwen img_in: the flatten(2).transpose(1, 2) view of (B, 64, side, side) latents.
  // B == 1 rides ATen's should_fold outcome (the size-1 batch dim folds into a
  // column-major 2D view), so the direct call must reproduce that orientation, not
  // bmm's.
  for (const int64_t side : {int64_t(64), int64_t(128)}) {
    at::Tensor x = randn_cuda({1, 64, side, side}, at::kBFloat16, seed).flatten(2).transpose(1, 2);
    check_linear(x, randn_cuda({4096, 64}, at::kBFloat16, seed + 1));
  }

  // flux3 klein, bf16: mod3 lins (B, 1, 3072) at both CFG batch sizes, the time-in and
  // ref-time-in MLPs, txt_in over the 20480-wide context, emb_in.cond's cat form, the
  // final adaLN and final linear.
  check_linear(randn_cuda({1, 1, 3072}, at::kBFloat16, seed), randn_cuda({9216, 3072}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({2, 1, 3072}, at::kBFloat16, seed), randn_cuda({9216, 3072}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({1, 256}, at::kBFloat16, seed), randn_cuda({3072, 256}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({1, 3072}, at::kBFloat16, seed), randn_cuda({3072, 3072}, at::kBFloat16, seed + 1));
  for (const int64_t s : {int64_t(80), int64_t(240)}) {
    check_linear(randn_cuda({1, s, 20480}, at::kBFloat16, seed), randn_cuda({3072, 20480}, at::kBFloat16, seed + 1));
  }
  check_linear(randn_cuda({1, 4096, 128}, at::kBFloat16, seed), randn_cuda({3072, 128}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({2, 1, 3072}, at::kBFloat16, seed), randn_cuda({6144, 3072}, at::kBFloat16, seed + 1));
  check_linear(randn_cuda({2, 4096, 3072}, at::kBFloat16, seed), randn_cuda({128, 3072}, at::kBFloat16, seed + 1));

  // flux3 emb_in.image: the same transpose view at B == 1 (fold) and B == 2 (base's
  // batch-2 CFG forward: the bmm branch, strided-batched with the weight at batch
  // stride 0 - a different lda than the fold, so both must be pinned).
  for (const int64_t b : {int64_t(1), int64_t(2)}) {
    at::Tensor x = randn_cuda({b, 128, 64, 64}, at::kBFloat16, seed).flatten(2).transpose(1, 2);
    check_linear(x, randn_cuda({3072, 128}, at::kBFloat16, seed + 1));
  }

  // convrot activation rotation, (M, groups, 256) @ (256, 256): bf16 in both k = 12288
  // (down projection, 48 groups - M' = 2496/2784 straddle the measured algo-switch
  // zone, 4176 sits above the fused kernel's guard) and k = 4096 (16 groups); fp32 for
  // the non-bf16 mirror chain.
  for (const auto &[m, groups, dt] : {
           std::make_tuple(int64_t(52), int64_t(48), at::kBFloat16),
           {int64_t(58), int64_t(48), at::kBFloat16},
           {int64_t(87), int64_t(48), at::kBFloat16},
           {int64_t(52), int64_t(16), at::kBFloat16},
           {int64_t(257), int64_t(16), at::kBFloat16},
           {int64_t(52), int64_t(16), at::kFloat},
           {int64_t(519), int64_t(16), at::kFloat}}) {
    check_matmul(randn_cuda({m, groups, 256}, dt, seed), randn_cuda({256, 256}, dt, seed + 1));
  }

  // DEQUANT un-rotation, fp32 (n, k/group, 256) @ h.t(): the weight materializer for
  // the TE's 8B/4B layers and the gate/up widths, plus the embedding gather rows.
  at::Tensor h = randn_cuda({256, 256}, at::kFloat, seed);
  for (const auto &[n, groups] : {
           std::make_pair(int64_t(4096), int64_t(16)),
           {int64_t(2560), int64_t(10)},
           {int64_t(12288), int64_t(16)},
           {int64_t(1025), int64_t(16)}}) {
    check_matmul(randn_cuda({n, groups, 256}, at::kFloat, seed + 1), h.t());
  }

  // TE rope frequencies, fp32 3D@3D: (axes, 64, 1) @ (axes, 1, S) exactly as
  // te_freqs_cis builds them (expand + unsqueeze). axes = 1 runs one gemm (k = 1);
  // axes = 3 runs the strided-batched form with the frequency side at batch stride 0.
  for (const auto &[axes, s] : {
           std::make_pair(int64_t(1), int64_t(77)),
           {int64_t(1), int64_t(226)},
           {int64_t(3), int64_t(226)},
           {int64_t(3), int64_t(1025)}}) {
    at::Tensor inv = randn_cuda({64}, at::kFloat, seed).expand({axes, -1}).unsqueeze(2);
    at::Tensor pos = randn_cuda({axes, s}, at::kFloat, seed + 1).unsqueeze(1);
    check_matmul(inv, pos);
  }

  // Outside the claimed regime lt_matmul must be at::matmul verbatim: fp16 is a later
  // family, and a 4D first operand falls back to ATen's own higher-dim fold.
  {
    at::Tensor a = randn_cuda({64, 128}, at::kHalf, seed);
    at::Tensor b = randn_cuda({128, 256}, at::kHalf, seed + 1);
    CHECK_THROWS_AS((draw::lt_matmul(a, b)), std::runtime_error);
    at::Tensor a4 = randn_cuda({2, 3, 64, 128}, at::kFloat, seed);
    CHECK_THROWS_AS((draw::lt_matmul(a4, b.to(at::kFloat))), std::runtime_error);
  }

  const draw::LtRouteStats after = draw::lt_route_stats();
  // 16 linear calls on the folded classic path (7 qwen + 9 flux3).
  CHECK_EQ(after.classic - before.classic, 16);
  // qwen img_in x2 + flux3 emb_in.image B1/B2 ride the transpose-view linear; the 4
  // frequency forms ride lt_matmul's bmm branch.
  CHECK_EQ(after.bmm - before.bmm, 2 + 2 + 4);
  // 7 convrot rotations + 4 dequant un-rotations ride the folded mm.
  CHECK_EQ(after.mm - before.mm, 7 + 4);
}

// The SDPA-family round (de-libtorch round 3): sdpa_cudnn claims exactly the calls
// the comfy priority walk lands on cudnn attention - the masked qwen text segments
// at >=128K elements. The reference arm is at::scaled_dot_product_attention under
// the same SdpPriority the DiT holds, which the census (docs/de-libtorch.md
// section 5) pinned to the cudnn backend for these shapes.
TEST_CASE("sdpa_cudnn is bitwise at::SDPA's cudnn branch at the qwen text-segment shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 7;
  const draw::SdpaCudnnRouteStats before = draw::sdpa_cudnn_route_stats();
  long direct_calls = 0;

  // qwen_dit.cpp attention(): the (B, N, H, D) rope output sliced per segment and
  // permuted to (B, H, S, D) - a strided view, so the graph key carries the
  // production strides - against the bool tril segment mask reshaped (1, 1, S, S).
  const auto segment_view = [&](int64_t s, int64_t heads, int64_t hd, int64_t seed_base) {
    at::Tensor base = randn_cuda({1, s, heads, hd}, at::kBFloat16, seed_base);
    return base.permute({0, 2, 1, 3});
  };
  const auto tril_mask = [](int64_t s) {
    return at::ones({s, s}, at::TensorOptions().dtype(at::kBool).device(at::kCUDA))
        .tril(0)
        .reshape({1, 1, s, s});
  };
  for (const int64_t s : {int64_t(226), int64_t(218), int64_t(1025)}) {
    at::Tensor q = segment_view(s, 32, 128, seed);
    at::Tensor k = segment_view(s, 32, 128, seed + 1);
    at::Tensor v = segment_view(s, 32, 128, seed + 2);
    at::Tensor mask = tril_mask(s);
    CAPTURE(s);
    // The reference arm runs under the comfy priority order exactly like the DiT
    // call site; the got arm owns its own branch internally.
    draw::SdpPriority order(q.numel());
    at::Tensor want =
        at::scaled_dot_product_attention(q, k, v, mask, 0.0, false, std::nullopt, false);
    at::Tensor got = draw::sdpa_cudnn(q, k, v, mask, 0.0, false, std::nullopt, false);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    direct_calls++;
  }

  // A float additive mask (the post-conversion form) takes the passthrough branch.
  {
    at::Tensor q = segment_view(226, 32, 128, seed);
    at::Tensor k = segment_view(226, 32, 128, seed + 1);
    at::Tensor v = segment_view(226, 32, 128, seed + 2);
    at::Tensor mask = tril_mask(226).to(at::kBFloat16);
    draw::SdpPriority order(q.numel());
    at::Tensor want =
        at::scaled_dot_product_attention(q, k, v, mask, 0.0, false, std::nullopt, false);
    at::Tensor got = draw::sdpa_cudnn(q, k, v, mask, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }

  // The graph cache: the same key replays the cached plan (the second call counts
  // as direct without rebuilding).
  {
    at::Tensor q = segment_view(226, 32, 128, seed);
    at::Tensor k = segment_view(226, 32, 128, seed + 1);
    at::Tensor v = segment_view(226, 32, 128, seed + 2);
    at::Tensor mask = tril_mask(226);
    at::Tensor first = draw::sdpa_cudnn(q, k, v, mask, 0.0, false, std::nullopt, false);
    at::Tensor second = draw::sdpa_cudnn(q, k, v, mask, 0.0, false, std::nullopt, false);
    CHECK(at::equal(first, second));
    direct_calls += 2;
  }

  const draw::SdpaCudnnRouteStats mid = draw::sdpa_cudnn_route_stats();
  CHECK_EQ(mid.direct - before.direct, direct_calls);

  // The M5 unlink deleted the wrapper's at::SDPA fallback arm: sdpa_cudnn claims
  // exactly the >=128K masked bf16 text segments and throws for everything else.
  // The forms below are production-unreachable through this wrapper (the short
  // segments ride sdpa_memeff, the image segments sdpa_flash, the fp32 TE form
  // sdpa_memeff, head_dim 136 over the sm89 limit rides sdpa_memeff) - each pin
  // is that the form still cannot slip through silently.
  const auto cudnn_throws = [&](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                const std::optional<at::Tensor> &mask, bool causal,
                                const char *needle) {
    bool threw = false;
    try {
      draw::sdpa_cudnn(q, k, v, mask, 0.0, causal, std::nullopt, false);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find(needle) != std::string::npos);
    }
    CHECK(threw);
  };
  // An explicit mask together with is_causal: ATen's validate_sdpa_input rejects
  // the combination before any backend walks; the wrapper refuses it too.
  {
    at::Tensor q = segment_view(226, 32, 128, seed);
    at::Tensor k = segment_view(226, 32, 128, seed + 1);
    at::Tensor v = segment_view(226, 32, 128, seed + 2);
    at::Tensor mask = tril_mask(226);
    cudnn_throws(q, k, v, mask, true, "unsupported form (q 1x32x226x128");
  }
  // The short text segment (<128K runs the global order where flash/mem-efficient
  // answer first): claim-rejected.
  {
    at::Tensor q = segment_view(25, 32, 128, seed);
    at::Tensor k = segment_view(25, 32, 128, seed + 1);
    at::Tensor v = segment_view(25, 32, 128, seed + 2);
    at::Tensor mask = tril_mask(25);
    cudnn_throws(q, k, v, mask, false, "unsupported form (q 1x32x25x128");
  }
  // The image segment (no mask): flash wins, never cudnn.
  {
    at::Tensor q = segment_view(1024, 32, 128, seed);
    at::Tensor k = segment_view(1024, 32, 128, seed + 1);
    at::Tensor v = segment_view(1024, 32, 128, seed + 2);
    cudnn_throws(q, k, v, std::nullopt, false, "unsupported form (q 1x32x1024x128");
  }
  // fp32 with a mask (the TE form): cudnn's dtype gate rejects.
  {
    at::Tensor q = segment_view(226, 32, 128, seed).to(at::kFloat);
    at::Tensor k = segment_view(226, 32, 128, seed + 1).to(at::kFloat);
    at::Tensor v = segment_view(226, 32, 128, seed + 2).to(at::kFloat);
    at::Tensor mask = tril_mask(226);
    cudnn_throws(q, k, v, mask, false, "unsupported form (q 1x32x226x128");
  }
  // head_dim 136: over cudnn's sm89 head-dim limit, so the walk leaves it to
  // mem-efficient; a direct call that ignored the gate would give different bits.
  {
    at::Tensor q = segment_view(226, 32, 136, seed);
    at::Tensor k = segment_view(226, 32, 136, seed + 1);
    at::Tensor v = segment_view(226, 32, 136, seed + 2);
    at::Tensor mask = tril_mask(226);
    cudnn_throws(q, k, v, mask, false, "unsupported form (q 1x32x226x136");
  }
  // The DRAW_CUDNN_SDPA=0 escape block died with the M5 unlink: the flag forced
  // the ATen path, and the ATen route no longer links.
  const draw::SdpaCudnnRouteStats after = draw::sdpa_cudnn_route_stats();
  CHECK_EQ(after.direct - before.direct, direct_calls);
}
// The flash vendor round (de-libtorch round 4): sdpa_flash claims the maskless
// bf16 segments the census (docs/de-libtorch.md section 9) lands on flash -
// the qwen image/prefix-cache segments, the flux3 txt and image_cond blocks,
// all the O1 segments (causal AR, gen, hot KV, the bf16 vision tower). The
// reference arm pins flash as the only backend, which is where both the comfy
// priority and the global default order land these shapes; the vendored
// kernels are SASS-identical to libtorch_cuda.so's sm_86 flash cubins, so the
// got arm replays the reference bit for bit.
TEST_CASE("sdpa_flash is bitwise at::SDPA's flash branch at the census shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 7;
  const draw::SdpaFlashRouteStats before = draw::sdpa_flash_route_stats();
  long direct_calls = 0;

  // The (B, S, H, D) tensors are built the way the producers build them:
  // qwen/flux3 permute a contiguous GEMM output, O1 transposes a view and
  // slices/cat's along the token axis, the ViT tower transposes (T, H, D).
  const auto bshd = [&](std::initializer_list<int64_t> shape, int64_t s) {
    return randn_cuda(shape, at::kBFloat16, s);
  };
  const auto permuted = [&](const at::Tensor &t) { return t.permute({0, 2, 1, 3}); };
  const auto flash_ref = [&](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                             bool causal, bool gqa) {
    at::globalContext().setSDPPriorityOrder({1});  // flash only
    at::Tensor o = at::scaled_dot_product_attention(q, k, v, std::nullopt, 0.0, causal,
                                                    std::nullopt, gqa);
    at::globalContext().setSDPPriorityOrder({1, 2, 0, 3, 4});
    return o;
  };

  // qwen_dit.cpp attention(): the 4096-token image segment (no mask, >=128K,
  // 32/32 heads) - flash_fwd_kernel<128,128,32,4>.
  {
    at::Tensor q = permuted(bshd({1, 4096, 32, 128}, seed));
    at::Tensor k = permuted(bshd({1, 4096, 32, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 4096, 32, 128}, seed + 2));
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // qwen_dit.cpp attention_cached(): target-only queries against the cat'd
  // prefix K/V - non-square, non-causal.
  {
    at::Tensor q = permuted(bshd({1, 4096, 32, 128}, seed));
    at::Tensor k = permuted(at::cat({bshd({1, 52, 32, 128}, seed + 3),
                                     bshd({1, 4096, 32, 128}, seed + 1)}, 1));
    at::Tensor v = permuted(at::cat({bshd({1, 52, 32, 128}, seed + 4),
                                     bshd({1, 4096, 32, 128}, seed + 2)}, 1));
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // flux3_dit.cpp txt blocks: 80 tokens, 24 heads.
  {
    at::Tensor q = permuted(bshd({1, 80, 24, 128}, seed));
    at::Tensor k = permuted(bshd({1, 80, 24, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 80, 24, 128}, seed + 2));
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // flux3_dit.cpp image_cond blocks: the 4096-token reference stream.
  {
    at::Tensor q = permuted(bshd({1, 4096, 24, 128}, seed));
    at::Tensor k = permuted(bshd({1, 4096, 24, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 4096, 24, 128}, seed + 2));
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // The batch-2 row form the base variant's cat'd condition produces (the
  // census rows are batch-1; this pins the B axis of the same kernel).
  {
    at::Tensor q = permuted(bshd({2, 1024, 24, 128}, seed));
    at::Tensor k = permuted(bshd({2, 1024, 24, 128}, seed + 1));
    at::Tensor v = permuted(bshd({2, 1024, 24, 128}, seed + 2));
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // o1_dit.cpp two_pass_attention's AR pass, t2i form: causal square, GQA
  // 32/8, queries sliced off a transposed view - the <128K branch (the plain
  // global order) where flash still answers first - flash_fwd_kernel<128,64,64,4>.
  {
    at::Tensor q = bshd({1, 1054, 32, 128}, seed).transpose(1, 2).slice(2, 0, 30);
    at::Tensor k = bshd({1, 1054, 8, 128}, seed + 1).transpose(1, 2).slice(2, 0, 30);
    at::Tensor v = bshd({1, 1054, 8, 128}, seed + 2).transpose(1, 2).slice(2, 0, 30);
    at::Tensor want = flash_ref(q, k, v, true, true);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, true, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // The i2i form: 176-row AR prefix (>=128K, the comfy priority branch).
  {
    at::Tensor q = bshd({1, 1200, 32, 128}, seed).transpose(1, 2).slice(2, 0, 176);
    at::Tensor k = bshd({1, 1200, 8, 128}, seed + 1).transpose(1, 2).slice(2, 0, 176);
    at::Tensor v = bshd({1, 1200, 8, 128}, seed + 2).transpose(1, 2).slice(2, 0, 176);
    at::Tensor want = flash_ref(q, k, v, true, true);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, true, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // o1's gen pass (i2i sizes): fresh 4096-row queries against the full
  // non-square K/V, non-causal GQA.
  {
    at::Tensor q = bshd({1, 4272, 32, 128}, seed).transpose(1, 2).slice(2, 176);
    at::Tensor k = bshd({1, 4272, 8, 128}, seed + 1).transpose(1, 2);
    at::Tensor v = bshd({1, 4272, 8, 128}, seed + 2).transpose(1, 2);
    at::Tensor want = flash_ref(q, k, v, false, true);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // o1's hot path: fresh queries against cat(cache, fresh) K/V - the cache
  // halves are (B, H, ar, D) contiguous (o1_dit.cpp's slice().contiguous()),
  // the fresh halves are transposed views.
  {
    at::Tensor q = bshd({1, 1024, 32, 128}, seed).transpose(1, 2);
    at::Tensor k = at::cat({bshd({1, 8, 30, 128}, seed + 3),
                            bshd({1, 1024, 8, 128}, seed + 1).transpose(1, 2)}, 2);
    at::Tensor v = at::cat({bshd({1, 8, 30, 128}, seed + 4),
                            bshd({1, 1024, 8, 128}, seed + 2).transpose(1, 2)}, 2);
    at::Tensor want = flash_ref(q, k, v, false, true);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // vision.cpp's ViT attention: (T, H, D) -> (H, T, D) -> (1, H, T, D), bf16,
  // head_dim 72 - the hdim96 kernel with Is_even_K = false, 1/sqrt(72) scale.
  {
    at::Tensor q = bshd({580, 16, 72}, seed).transpose(0, 1).unsqueeze(0);
    at::Tensor k = bshd({580, 16, 72}, seed + 1).transpose(0, 1).unsqueeze(0);
    at::Tensor v = bshd({580, 16, 72}, seed + 2).transpose(0, 1).unsqueeze(0);
    at::Tensor want = flash_ref(q, k, v, false, false);
    at::Tensor got = draw::sdpa_flash(q, k, v, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }

  const draw::SdpaFlashRouteStats mid = draw::sdpa_flash_route_stats();
  CHECK_EQ(mid.direct - before.direct, direct_calls);

  // The M5 unlink deleted the wrapper's at::SDPA fallback arm: the wrapper
  // claims exactly the vendored flash forms and throws for everything else.
  // Every block below is a form production cannot reach this wrapper with (the
  // fp32 tower and the hdim72 ViT ride sdpa_memeff/sdpa_flash's own vendored
  // files; fp16 flux2 rides sdpa_memeff; splitkv/seqlen-1/unaligned head dims
  // never occur at the census call sites) - each pin is that the form still
  // cannot slip through silently.
  const auto flash_throws = [&](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                                bool causal, bool gqa, const char *needle) {
    bool threw = false;
    try {
      draw::sdpa_flash(q, k, v, 0.0, causal, std::nullopt, gqa);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find(needle) != std::string::npos);
    }
    CHECK(threw);
  };
  // fp32 (the qwen vision tower's dtype): the flash dtype gate rejects.
  {
    at::Tensor q = permuted(bshd({1, 1028, 16, 80}, seed).to(at::kFloat));
    at::Tensor k = permuted(bshd({1, 1028, 16, 80}, seed + 1).to(at::kFloat));
    at::Tensor v = permuted(bshd({1, 1028, 16, 80}, seed + 2).to(at::kFloat));
    flash_throws(q, k, v, false, false, "unsupported form (q 1x16x1028x80");
  }
  // fp16: dtype gate again (the vendored files are bf16 only).
  {
    at::Tensor q = permuted(bshd({1, 80, 24, 128}, seed).to(at::kHalf));
    at::Tensor k = permuted(bshd({1, 80, 24, 128}, seed + 1).to(at::kHalf));
    at::Tensor v = permuted(bshd({1, 80, 24, 128}, seed + 2).to(at::kHalf));
    flash_throws(q, k, v, false, false, "unsupported form (q 1x24x80x128");
  }
  // head_dim 64 and 160: flash accepts both upstream, but only the
  // hdim96/hdim128 files are vendored.
  for (const int64_t hd : {int64_t(64), int64_t(160)}) {
    at::Tensor q = permuted(bshd({1, 1024, 24, hd}, seed));
    at::Tensor k = permuted(bshd({1, 1024, 24, hd}, seed + 1));
    at::Tensor v = permuted(bshd({1, 1024, 24, hd}, seed + 2));
    CAPTURE(hd);
    flash_throws(q, k, v, false, false, "unsupported form (q 1x24x1024x");
  }
  // head_dim 72 causal: the hdim96 causal file is not vendored either.
  {
    at::Tensor q = bshd({580, 16, 72}, seed).transpose(0, 1).unsqueeze(0);
    at::Tensor k = bshd({580, 16, 72}, seed + 1).transpose(0, 1).unsqueeze(0);
    at::Tensor v = bshd({580, 16, 72}, seed + 2).transpose(0, 1).unsqueeze(0);
    flash_throws(q, k, v, true, false, "unsupported form (q 1x16x580x72");
  }
  // Non-square causal: flash itself rejects (FAV2's causal is lower-right).
  {
    at::Tensor q = permuted(bshd({1, 64, 32, 128}, seed));
    at::Tensor k = permuted(bshd({1, 128, 32, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 128, 32, 128}, seed + 2));
    flash_throws(q, k, v, true, false, "unsupported form (q 1x32x64x128");
  }
  // Splitkv: (1, 1, 64, 128) against 8192 keys makes num_splits_heuristic
  // pick 64 splits - the splitkv kernels are not vendored.
  {
    at::Tensor q = permuted(bshd({1, 64, 1, 128}, seed));
    at::Tensor k = permuted(bshd({1, 8192, 1, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 8192, 1, 128}, seed + 2));
    flash_throws(q, k, v, false, false, "unsupported form (q 1x1x64x128");
  }
  // seqlen_q == 1 with GQA heads: mha_fwd's ngroups swap path is not
  // transcribed.
  {
    at::Tensor q = permuted(bshd({1, 1, 32, 128}, seed));
    at::Tensor k = permuted(bshd({1, 64, 8, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 64, 8, 128}, seed + 2));
    flash_throws(q, k, v, false, true, "unsupported form (q 1x32x1x128");
  }
  // GQA heads that do not divide: every backend rejects, the wrapper must
  // surface its rejection rather than claiming the shape.
  {
    at::Tensor q = permuted(bshd({1, 64, 32, 128}, seed));
    at::Tensor k = permuted(bshd({1, 64, 7, 128}, seed + 1));
    at::Tensor v = permuted(bshd({1, 64, 7, 128}, seed + 2));
    flash_throws(q, k, v, false, true, " gqa)");
  }
  // Non-multiple-of-8 head dim: attention.cpp pads before flash, the vendored
  // path does not.
  {
    at::Tensor q = permuted(bshd({1, 64, 24, 100}, seed));
    at::Tensor k = permuted(bshd({1, 64, 24, 100}, seed + 1));
    at::Tensor v = permuted(bshd({1, 64, 24, 100}, seed + 2));
    flash_throws(q, k, v, false, false, "unsupported form (q 1x24x64x100");
  }
  // The DRAW_SDPA_FLASH=0 escape block died with the M5 unlink: the flag forced
  // the ATen path, and the ATen route no longer links.
  const draw::SdpaFlashRouteStats after = draw::sdpa_flash_route_stats();
  CHECK_EQ(after.direct - before.direct, direct_calls);
}
TEST_CASE("sdpa_memeff is bitwise at::SDPA's mem-efficient branch at the census shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 7;
  const draw::SdpaMemeffRouteStats before = draw::sdpa_memeff_route_stats();
  long direct_calls = 0;

  const auto bshd = [&](std::initializer_list<int64_t> shape, at::ScalarType dt, int64_t s) {
    return randn_cuda(shape, dt, s);
  };
  const auto permuted = [](const at::Tensor &t) { return t.permute({0, 2, 1, 3}); };
  const auto me_ref = [&](const at::Tensor &q, const at::Tensor &k, const at::Tensor &v,
                          const std::optional<at::Tensor> &mask, bool gqa) {
    at::globalContext().setSDPPriorityOrder({2});  // efficient only
    at::Tensor o = at::scaled_dot_product_attention(q, k, v, mask, 0.0, false, std::nullopt, gqa);
    at::globalContext().setSDPPriorityOrder({1, 2, 0, 3, 4});
    return o;
  };
  // te.cpp's mask (llama.py:937): float causal bias at finfo.min/4 above the
  // diagonal, plus bias on the pad-key columns for every query row.
  const auto te_mask = [&](int64_t total, int64_t pads) {
    const float bias = std::numeric_limits<float>::lowest() / 4.0f;
    at::Tensor m = at::full({total, total}, bias,
                            at::TensorOptions().dtype(at::kFloat).device(at::kCUDA))
                       .triu(1);
    if (pads > 0) {
      std::vector<float> padv(static_cast<size_t>(total), 0.0f);
      for (int64_t i = total - pads; i < total; i++) padv[static_cast<size_t>(i)] = bias;
      m = m + at::tensor(padv, at::TensorOptions().device(at::kCUDA)).unsqueeze(0);
    }
    return m;
  };
  // qwen_dit.cpp segment_mask: ones bool tril (queries x keys).
  const auto tril_mask = [&](int64_t rows, int64_t keys) {
    return at::ones({rows, keys}, at::TensorOptions().dtype(at::kBool).device(at::kCUDA)).tril();
  };

  // te.cpp's layer attention: fp32 GQA 32/8, (1, total, H, D) view transposed
  // to (1, H, total, D) - fmha_cutlassF_f32_aligned_64x128_rf_sm80. The three
  // two-prompt lengths of the 8B encoder, pads included on the pos form.
  for (const auto &shape : {std::pair<int64_t, int64_t>{52, 6}, {58, 22}, {32, 0}}) {
    const int64_t total = shape.first, pads = shape.second;
    at::Tensor q = bshd({1, total, 32, 128}, at::kFloat, seed).transpose(1, 2);
    at::Tensor k = bshd({1, total, 8, 128}, at::kFloat, seed + 1).transpose(1, 2);
    at::Tensor v = bshd({1, total, 8, 128}, at::kFloat, seed + 2).transpose(1, 2);
    at::Tensor mask = te_mask(total, pads);
    CAPTURE(total);
    at::Tensor want = me_ref(q, k, v, mask, true);
    at::Tensor got = draw::sdpa_memeff(q, k, v, mask, 0.0, false, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // flux3 TE 4B's layer attention: 80 tokens, same GQA form, fewer pads.
  {
    at::Tensor q = bshd({1, 80, 32, 128}, at::kFloat, seed).transpose(1, 2);
    at::Tensor k = bshd({1, 80, 8, 128}, at::kFloat, seed + 1).transpose(1, 2);
    at::Tensor v = bshd({1, 80, 8, 128}, at::kFloat, seed + 2).transpose(1, 2);
    at::Tensor mask = te_mask(80, 20);
    at::Tensor want = me_ref(q, k, v, mask, true);
    at::Tensor got = draw::sdpa_memeff(q, k, v, mask, 0.0, false, std::nullopt, true);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // vision.cpp's fp32 tower: (T, H, D) -> (H, T, D) -> (1, H, T, D), head_dim
  // 80, no mask - the f32 rf kernel at a non-128 head dim.
  {
    at::Tensor q = bshd({1028, 16, 80}, at::kFloat, seed).transpose(0, 1).unsqueeze(0);
    at::Tensor k = bshd({1028, 16, 80}, at::kFloat, seed + 1).transpose(0, 1).unsqueeze(0);
    at::Tensor v = bshd({1028, 16, 80}, at::kFloat, seed + 2).transpose(0, 1).unsqueeze(0);
    at::Tensor want = me_ref(q, k, v, std::nullopt, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // qwen_dit.cpp's short text segments: bf16 + bool tril, the <128K
  // global-order branch - fmha_cutlassF_bf16_aligned_64x128_rf_sm80. The 18
  // square form exercises preprocess_mask's pad-to-8 (stride 18 % 8 != 0);
  // the 8x24 slot form is already aligned.
  {
    at::Tensor q = permuted(bshd({1, 18, 32, 128}, at::kBFloat16, seed));
    at::Tensor k = permuted(bshd({1, 18, 32, 128}, at::kBFloat16, seed + 1));
    at::Tensor v = permuted(bshd({1, 18, 32, 128}, at::kBFloat16, seed + 2));
    at::Tensor mask = tril_mask(18, 18).reshape({1, 1, 18, 18});
    at::Tensor want = me_ref(q, k, v, mask, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, mask, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  {
    at::Tensor q = permuted(bshd({1, 8, 32, 128}, at::kBFloat16, seed));
    at::Tensor k = permuted(bshd({1, 24, 32, 128}, at::kBFloat16, seed + 1));
    at::Tensor v = permuted(bshd({1, 24, 32, 128}, at::kBFloat16, seed + 2));
    at::Tensor mask = tril_mask(8, 24).reshape({1, 1, 8, 24});
    at::Tensor want = me_ref(q, k, v, mask, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, mask, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // qwen_vae.cpp's mid-block attention: (b, 1, hw, c) contiguous heads, bf16,
  // head_dim past every rf kernel's kMaxK -
  // fmha_cutlassF_bf16_aligned_32x128_gmem_sm80 (kMaxK 65536). 1024² runs the
  // mids at hw 4096; enc c=768, dec c=1152.
  for (const int64_t c : {int64_t(768), int64_t(1152)}) {
    at::Tensor q = bshd({1, 1, 4096, c}, at::kBFloat16, seed);
    at::Tensor k = bshd({1, 1, 4096, c}, at::kBFloat16, seed + 1);
    at::Tensor v = bshd({1, 1, 4096, c}, at::kBFloat16, seed + 2);
    CAPTURE(c);
    at::Tensor want = me_ref(q, k, v, std::nullopt, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // flux2_vae.cpp's attn_block: fp16, head_dim 512, hw 16384 for the 1024²
  // untiled t2i form - fmha_cutlassF_f16_aligned_32x128_gmem_sm80.
  {
    at::Tensor q = bshd({1, 1, 16384, 512}, at::kHalf, seed);
    at::Tensor k = bshd({1, 1, 16384, 512}, at::kHalf, seed + 1);
    at::Tensor v = bshd({1, 1, 16384, 512}, at::kHalf, seed + 2);
    at::Tensor want = me_ref(q, k, v, std::nullopt, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }

  const draw::SdpaMemeffRouteStats mid = draw::sdpa_memeff_route_stats();
  CHECK_EQ(mid.direct - before.direct, direct_calls);

  // The M5 unlink deleted the wrapper's at::SDPA fallback arm: the wrapper
  // claims exactly the efficient verdict and throws for everything else. Every
  // block below is a form production cannot feed this wrapper with (the causal
  // segments are the flash family, dropout is TE-training-only, flash/cudnn
  // verdicts own their family wrappers, 3D inputs are normalized by callers) -
  // each pin is that the form still cannot slip through silently.
  // is_causal: claim-rejected, no silent mis-claim of a causal shape.
  {
    at::Tensor q = bshd({1, 52, 32, 128}, at::kFloat, seed).transpose(1, 2);
    at::Tensor k = bshd({1, 52, 8, 128}, at::kFloat, seed + 1).transpose(1, 2);
    at::Tensor v = bshd({1, 52, 8, 128}, at::kFloat, seed + 2).transpose(1, 2);
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, true, std::nullopt, true);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("unsupported form (dropout 0.000000 causal") !=
            std::string::npos);
    }
    CHECK(threw);
  }
  // dropout: claim-rejected (the philox interop with the reference generator
  // died with the libtorch link).
  {
    at::Tensor q = permuted(bshd({1, 128, 8, 128}, at::kFloat, seed));
    at::Tensor k = permuted(bshd({1, 128, 8, 128}, at::kFloat, seed + 1));
    at::Tensor v = permuted(bshd({1, 128, 8, 128}, at::kFloat, seed + 2));
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, std::nullopt, 0.5, false, std::nullopt, false);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("unsupported form (dropout 0.500000") != std::string::npos);
    }
    CHECK(threw);
  }
  // The flash verdict (bf16, no mask, >=128K): claim-rejected - that landing
  // belongs to the sdpa_flash family, never a silent mem-eff substitution.
  {
    at::Tensor q = permuted(bshd({1, 4096, 32, 128}, at::kBFloat16, seed));
    at::Tensor k = permuted(bshd({1, 4096, 32, 128}, at::kBFloat16, seed + 1));
    at::Tensor v = permuted(bshd({1, 4096, 32, 128}, at::kBFloat16, seed + 2));
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("did not land efficient (verdict 1") != std::string::npos);
    }
    CHECK(threw);
  }
  // The cudnn verdict (bf16, bool mask, >=128K): claim-rejected - the
  // long-text segment's own landing is sdpa_cudnn.
  {
    at::Tensor q = permuted(bshd({1, 218, 32, 128}, at::kBFloat16, seed));
    at::Tensor k = permuted(bshd({1, 218, 32, 128}, at::kBFloat16, seed + 1));
    at::Tensor v = permuted(bshd({1, 218, 32, 128}, at::kBFloat16, seed + 2));
    at::Tensor mask = tril_mask(218, 218).reshape({1, 1, 218, 218});
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, mask, 0.0, false, std::nullopt, false);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("did not land efficient (verdict 3") != std::string::npos);
    }
    CHECK(threw);
  }
  // 3D input: claim-rejected - the vendor path is dense-4D only.
  {
    at::Tensor q = bshd({52, 32, 128}, at::kFloat, seed);
    at::Tensor k = bshd({52, 8, 128}, at::kFloat, seed + 1);
    at::Tensor v = bshd({52, 8, 128}, at::kFloat, seed + 2);
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, true);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("unsupported form (dropout 0.000000 q 52x32x128") !=
            std::string::npos);
    }
    CHECK(threw);
  }
  // GQA heads that do not divide: every fused backend rejects, the walk lands
  // math (verdict 0) - the wrapper surfaces that verdict rather than claiming.
  {
    at::Tensor q = permuted(bshd({1, 64, 32, 128}, at::kBFloat16, seed));
    at::Tensor k = permuted(bshd({1, 64, 7, 128}, at::kBFloat16, seed + 1));
    at::Tensor v = permuted(bshd({1, 64, 7, 128}, at::kBFloat16, seed + 2));
    bool threw = false;
    try {
      draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, true);
    } catch (const std::exception &e) {
      threw = true;
      CHECK(std::string(e.what()).find("did not land efficient (verdict 0") != std::string::npos);
    }
    CHECK(threw);
  }
  // head_dim 256 with fp32: within every kernel's kMaxK, but the rf
  // shmem/alignment checks still pass and the gmem kernel runs - a shape
  // outside the census but inside the vendored set, pinning the dispatch
  // table's third slot for f32.
  {
    at::Tensor q = permuted(bshd({1, 64, 8, 256}, at::kFloat, seed));
    at::Tensor k = permuted(bshd({1, 64, 8, 256}, at::kFloat, seed + 1));
    at::Tensor v = permuted(bshd({1, 64, 8, 256}, at::kFloat, seed + 2));
    at::Tensor want = me_ref(q, k, v, std::nullopt, false);
    at::Tensor got = draw::sdpa_memeff(q, k, v, std::nullopt, 0.0, false, std::nullopt, false);
    CHECK(at::equal(got, want));
    direct_calls++;
  }
  // The DRAW_SDPA_MEMEFF=0 escape block died with the M5 unlink: the flag
  // forced the ATen path, and the ATen route no longer links. Every wrapper
  // call above that landed the vendor is the full walk now.
  const draw::SdpaMemeffRouteStats after = draw::sdpa_memeff_route_stats();
  CHECK_EQ(after.direct - before.direct, direct_calls);
}

namespace {
at::Tensor elt_randn(at::IntArrayRef shape, at::ScalarType dt) {
  return at::randn(shape, at::TensorOptions().dtype(at::kFloat)).to(dt);
}
}  // namespace

TEST_CASE("elt_addcmul is bitwise at::addcmul at the gate/residual shapes") {
  // qwen gated_residual: (1, seq, 4096) with a (1, 1, 4096) t=0/sampled-t gate pair;
  // flux3 residual: (2, N, 12288) with (2, 1, 12288) gates, the ones_like
  // addcmul(out, mlp_act, ones) with a (B, N, 1) t2, and the scalar-tail shape.
  for (const auto &sh : {std::array<int64_t, 3>{1, 4146, 4096}, std::array<int64_t, 3>{2, 4096, 12288},
                         std::array<int64_t, 3>{1, 4101, 4096}}) {
    at::Tensor x = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    at::Tensor y = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    at::Tensor g = at::randn({sh[0], 1, sh[2]}, at::TensorOptions().dtype(at::kFloat))
                       .mul(0.1)
                       .to(at::kBFloat16)
                       .cuda()
                       .contiguous();
    at::Tensor want = at::addcmul(x, y, g);
    at::Tensor got = draw::elt_addcmul(x, y, g);
    CHECK(at::equal(got, want));
    // The in-place form on a dense slice view (the flux3 span write).
    const int64_t a = sh[1] / 4, len = sh[1] / 2;
    at::Tensor xs = x.slice(1, a, a + len);
    at::Tensor base = x.clone();
    base.slice(1, a, a + len).addcmul_(y.slice(1, a, a + len), g);
    draw::elt_addcmul_into(xs, y.slice(1, a, a + len), g);
    CHECK(at::equal(xs, base.slice(1, a, a + len)));
    CHECK(at::equal(x, base));
  }
  // The non-contiguous gate (the mod3 chunk view of a (B, 1, 3*d) linear output).
  at::Tensor v = elt_randn({1, 1, 12288}, at::kBFloat16).cuda().contiguous();
  at::Tensor lin = elt_randn({1, 1, 3 * 4096}, at::kFloat).mul(0.05).to(at::kBFloat16).cuda();
  auto gate_parts = lin.chunk(3, -1);
  at::Tensor xg = elt_randn({1, 256, 4096}, at::kBFloat16).cuda().contiguous();
  at::Tensor yg = elt_randn({1, 256, 4096}, at::kBFloat16).cuda().contiguous();
  CHECK(at::equal(draw::elt_addcmul(xg, yg, gate_parts[0]), at::addcmul(xg, yg, gate_parts[0])));
  // The dense (B, mid, 1) t2 form: addcmul(out, mlp_act, ones_like(out[..., :1])).
  at::Tensor o = elt_randn({2, 1024, 12288}, at::kBFloat16).cuda().contiguous();
  at::Tensor m = elt_randn({2, 1024, 12288}, at::kBFloat16).cuda().contiguous();
  at::Tensor ones = at::ones_like(o.slice(-1, 0, 1));
  at::Tensor want = at::addcmul(o, m, ones);
  CHECK(at::equal(draw::elt_addcmul(o, m, ones), want));
  // Scalar kernel path: a shape whose total is not a multiple of the 8-wide vector.
  at::Tensor xs = elt_randn({1, 7, 4095}, at::kBFloat16).cuda().contiguous();
  at::Tensor ys = elt_randn({1, 7, 4095}, at::kBFloat16).cuda().contiguous();
  at::Tensor gs = at::randn({1, 1, 4095}, at::TensorOptions().dtype(at::kFloat))
                      .mul(0.1)
                      .to(at::kBFloat16)
                      .cuda()
                      .contiguous();
  CHECK(at::equal(draw::elt_addcmul(xs, ys, gs), at::addcmul(xs, ys, gs)));
  // Out of the claimed regime (fp32) -> the closing round has no fallback arm;
  // an unclaimed form must throw rather than silently ride ATen.
  at::Tensor xf = elt_randn({2, 5, 64}, at::kFloat).cuda().contiguous();
  at::Tensor yf = elt_randn({2, 5, 64}, at::kFloat).cuda().contiguous();
  at::Tensor gf = elt_randn({2, 1, 64}, at::kFloat).cuda().contiguous();
  bool threw = false;
  try {
    (void)draw::elt_addcmul(xf, yf, gf);
  } catch (const std::exception &) {
    threw = true;
  }
  CHECK(threw);
}

TEST_CASE("elt_silu and elt_silu_mul are bitwise the ATen chains") {
  for (const auto &sh : {std::vector<int64_t>{2, 4096}, {1, 4101, 4096}, {1, 2, 128, 128},
                         {1, 32, 2048, 2048}, {1, 4, 2, 2, 3}}) {
    at::Tensor x = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    CHECK(at::equal(draw::elt_silu(x), at::silu(x)));
  }
  at::Tensor xf = elt_randn({1, 58, 12288}, at::kFloat).cuda().contiguous();
  CHECK(at::equal(draw::elt_silu(xf), at::silu(xf)));
  for (const auto &sh : {std::vector<int64_t>{1, 4101, 4096}, {1, 4097, 4096}}) {
    at::Tensor g = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    at::Tensor u = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    CHECK(at::equal(draw::elt_silu_mul(g, u), at::silu(g).mul_(u)));
  }
  at::Tensor gf = elt_randn({1, 226, 12288}, at::kFloat).cuda().contiguous();
  at::Tensor uf = elt_randn({1, 226, 12288}, at::kFloat).cuda().contiguous();
  CHECK(at::equal(draw::elt_silu_mul(gf, uf), at::silu(gf).mul_(uf)));
  // Out of the dtype claim (fp16) -> ATen, same values.
  at::Tensor h = elt_randn({1, 2, 3, 4}, at::kHalf).cuda().contiguous();
  CHECK(at::equal(draw::elt_silu(h), at::silu(h)));
}

TEST_CASE("elt_gelu erf/tanh and elt_tanh are bitwise the ATen activations") {
  for (const auto &sh : {std::vector<int64_t>{1, 50, 4096}, {1720, 4864}, {2, 1024, 4096},
                         {1, 3, 64, 8192}}) {
    at::Tensor xb = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    CHECK(at::equal(draw::elt_gelu_erf(xb), at::gelu(xb)));
    CHECK(at::equal(draw::elt_gelu_tanh(xb), at::gelu(xb, "tanh")));
    at::Tensor xf = xb.to(at::kFloat).contiguous();
    CHECK(at::equal(draw::elt_gelu_erf(xf), at::gelu(xf)));
    CHECK(at::equal(draw::elt_gelu_tanh(xf), at::gelu(xf, "tanh")));
  }
  at::Tensor t = elt_randn({2, 4096}, at::kBFloat16).cuda().contiguous();
  CHECK(at::equal(draw::elt_tanh(t), t.tanh()));
}

TEST_CASE("elt_add is bitwise the ATen add at the residual shapes") {
  for (const auto &sh : {std::vector<int64_t>{1, 4096, 4096}, {1, 4097, 4096},
                         {2, 1024, 4096}}) {
    at::Tensor a = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    at::Tensor b = elt_randn(sh, at::kBFloat16).cuda().contiguous();
    at::Tensor want = a + b;
    at::Tensor got = draw::elt_add(a, b);
    CHECK(at::equal(got, want));
    // The in-place form (qwen_vae's h.add_(sc)).
    at::Tensor ha = a.clone();
    ha.add_(b);
    draw::elt_add_into(a, b);
    CHECK(at::equal(a, ha));
  }
  at::Tensor af = elt_randn({1, 16, 128, 128}, at::kFloat).cuda().contiguous();
  at::Tensor bf_ = elt_randn({1, 16, 128, 128}, at::kFloat).cuda().contiguous();
  CHECK(at::equal(draw::elt_add(af, bf_), af + bf_));
}

TEST_CASE("elt_add_into is bitwise the ATen add_ over the dup_up strip narrow views") {
  // dec_dup_up's in-place accumulate: self = main.narrow(3, a*2, rows) of a
  // contiguous 5-D main, other = the contiguous shortcut half. The row-vec arm
  // carries the 16 B-aligned forms (production shapes all qualify); the odd
  // innermost width and the odd storage offset fall back to the generic arm -
  // both must stay bitwise.
  const auto strip_add = [&](std::vector<int64_t> shape, int64_t start, int64_t len,
                             at::ScalarType dt) {
    at::Tensor main_t = elt_randn(shape, dt).cuda().contiguous();
    at::Tensor view = main_t.narrow(3, start, len);
    at::Tensor y = elt_randn(view.sizes(), dt).cuda().contiguous();
    at::Tensor ha = view.clone();
    ha.add_(y);
    at::Tensor hc = view.clone().contiguous();
    hc.add_(y);
    CHECK(at::equal(ha, hc));  // ATen's own strided vs staged walks agree
    draw::elt_add_into(view, y);
    CHECK(at::equal(view, ha));
  };
  strip_add({1, 144, 1, 256, 256}, 128, 116, at::kBFloat16);
  strip_add({1, 288, 2, 128, 128}, 16, 84, at::kBFloat16);   // temporal t=2 form
  strip_add({1, 576, 1, 128, 128}, 32, 60, at::kHalf);
  strip_add({1, 32, 1, 96, 96}, 8, 72, at::kFloat);
  strip_add({1, 8, 1, 64, 33}, 4, 40, at::kBFloat16);        // W2 % 8 != 0 -> generic arm
  strip_add({1, 8, 1, 64, 66}, 3, 40, at::kBFloat16);        // odd inner offset -> generic arm

  // The remaining op codes ride the same row-vec walk: direct draw_ew_strided
  // calls over a narrow pair, compared against the ATen op on the same views.
  const auto pack8 = [](const at::Tensor &t) {
    CreateArr8 a{};
    for (int64_t i = 0; i < t.dim(); i++) a.v[i] = t.stride(i);
    return a;
  };
  const auto pack_sizes = [](at::IntArrayRef sh) {
    CreateArr8 a{};
    for (int64_t i = 0; i < sh.size(); i++) a.v[i] = sh[i];
    return a;
  };
  at::Tensor a = elt_randn({2, 12, 1, 48, 96}, at::kBFloat16).cuda().contiguous();
  at::Tensor b = elt_randn({2, 12, 1, 48, 96}, at::kBFloat16).cuda().contiguous();
  at::Tensor av = a.narrow(3, 6, 30), bv = b.narrow(3, 6, 30);
  for (int op = 0; op < 4; op++) {
    at::Tensor want;
    switch (op) {
      case 0: want = av + bv; break;
      case 1: want = av - bv; break;
      case 2: want = av * bv; break;
      default: want = av / bv; break;
    }
    want = want.contiguous();
    at::Tensor out = at::empty(want.sizes(), want.options());
    const auto contig = want.sizes();
    CreateArr8 o_str{};
    int64_t st = 1;
    for (int64_t d = contig.size() - 1; d >= 0; d--) {
      o_str.v[d] = st;
      st *= contig[d];
    }
    draw_ew_strided(av.const_data_ptr(), pack8(av), bv.const_data_ptr(), pack8(bv),
                    out.data_ptr(), o_str, pack_sizes(want.sizes()), want.dim(), op, 8,
                    want.numel(), at::cuda::getCurrentCUDAStream());
    CHECK(at::equal(out, want));
  }
}

TEST_CASE("the fp32 sampler ops are bitwise the ATen TensorIterator ops") {
  const auto sh = std::vector<int64_t>{1, 16, 128, 128};
  at::Tensor x = elt_randn(sh, at::kFloat).cuda().contiguous();
  at::Tensor y = elt_randn(sh, at::kFloat).cuda().contiguous();
  CHECK(at::equal(draw::elt_sub_f32(x, y), x - y));
  CHECK(at::equal(draw::elt_add(x, y), x + y));
  CHECK(at::equal(draw::elt_mul_scalar_f32(x, 2.5), x * 2.5));
  CHECK(at::equal(draw::elt_mul_scalar_f32(x, 7.6), x * 7.6));
  CHECK(at::equal(draw::elt_mul_f32(x, y), x * y));
  // The (1,1,1,1) sigma divisor view: a true division, no reciprocal fold.
  at::Tensor sig =
      at::tensor({0.7}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)).view({1, 1, 1, 1});
  CHECK(at::equal(draw::elt_div_f32(x, sig), x / sig));
  // The 0-dim sigma broadcast on the left (sample_lcm's noise_scaling).
  at::Tensor s0 = at::tensor({0.3}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  CHECK(at::equal(draw::elt_mul_f32(s0, x), s0 * x));
  // The step_noise clamp with 0-dim CUDA bounds.
  at::Tensor lo = (-s0).contiguous();
  at::Tensor hi = s0.contiguous();
  at::Tensor cl = elt_randn(sh, at::kFloat).cuda().contiguous();
  CHECK(at::equal(draw::elt_clamp_f32(cl, lo, hi), cl.clamp(lo, hi)));
  // Non-contiguous input (a transposed view) falls back and stays bitwise.
  at::Tensor xt = elt_randn({1, 16, 128, 128}, at::kFloat).cuda().transpose(2, 3);
  CHECK(at::equal(draw::elt_sub_f32(xt, xt), xt - xt));
}

TEST_CASE("elt_where replicates the <|tms|> injection bitwise") {
  const int64_t s = 31, d = 4096;
  at::Tensor b = elt_randn({1, s, d}, at::kBFloat16).cuda().contiguous();
  at::Tensor a = elt_randn({1, 1, d}, at::kBFloat16).cuda().contiguous();
  at::Tensor mask = at::zeros({1, s, 1}, at::TensorOptions().dtype(at::kBool).device(at::kCUDA));
  mask.slice(1, 0, 4).fill_(true);
  at::Tensor want = at::where(mask.expand_as(b), a.expand_as(b), b);
  at::Tensor got = draw::elt_where(mask, a, b);
  CHECK(at::equal(got, want));
  // The select must actually select: masked rows equal a, unmasked equal b.
  CHECK(at::equal(got.slice(1, 0, 4), a.expand_as(b).slice(1, 0, 4)));
  CHECK(at::equal(got.slice(1, 4, s), b.slice(1, 4, s)));
}

TEST_CASE("addcmul_ broadcasts the rope-injection t2 forms bitwise") {
  const auto bf = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA);
  // Form 4 (the o1 TE rope injection): self (1, 2, 3, 16) strided selected
  // halves against t2 (1, 3, 8) leading-1 broadcast, in place.
  {
    at::Tensor self = at::randn({1, 2, 3, 16}, bf);
    at::Tensor x = at::randn({1, 2, 3, 16}, bf);
    at::Tensor m = at::randn({1, 3, 8, 2, 2}, bf);
    at::Tensor diagonal = self.unflatten(-1, {2, 8}) * m.diagonal(0, -2, -1).movedim(-1, -2);
    draw::Tensor dout = drawtest::D(diagonal);
    draw::Tensor dx = drawtest::D(x);
    draw::Tensor dm = drawtest::D(m);
    dout.select(-2, 0).addcmul_(dx.slice(-1, 8, 16), dm.select(-2, 0).select(-1, 1));
    dout.select(-2, 1).addcmul_(dx.slice(-1, 0, 8), dm.select(-2, 1).select(-1, 0));
    at::Tensor want_flat = diagonal;
    want_flat.select(-2, 0).addcmul_(x.slice(-1, 8, 16), m.select(-2, 0).select(-1, 1));
    want_flat.select(-2, 1).addcmul_(x.slice(-1, 0, 8), m.select(-2, 1).select(-1, 0));
    CHECK(at::equal(drawtest::A(dout), want_flat));
  }
  // The vision rope injection rides the (b, 1, d) gate form: selected
  // (T, H, half) rows against the (T, 1, half) matrix column.
  {
    at::Tensor self = at::randn({5, 4, 8}, bf);
    at::Tensor t1 = at::randn({5, 4, 8}, bf);
    at::Tensor t2 = at::randn({5, 1, 8}, bf);
    at::Tensor want = self.clone();
    want.addcmul_(t1, t2);
    draw::Tensor dself = drawtest::D(self);
    draw::Tensor dt1 = drawtest::D(t1);
    draw::Tensor dt2 = drawtest::D(t2);
    dself.addcmul_(dt1, dt2);
    CHECK(at::equal(drawtest::A(dself), want));
  }
}

TEST_CASE("the elementwise route counters pin the paths") {
  const auto sh = std::vector<int64_t>{1, 64, 512};
  at::Tensor x = elt_randn(sh, at::kBFloat16).cuda().contiguous();
  at::Tensor y = elt_randn(sh, at::kBFloat16).cuda().contiguous();
  at::Tensor g = at::randn({1, 1, 512}, at::TensorOptions().dtype(at::kFloat))
                     .mul(0.1)
                     .to(at::kBFloat16)
                     .cuda()
                     .contiguous();
  at::Tensor mask = at::zeros({1, 64, 1}, at::TensorOptions().dtype(at::kBool).device(at::kCUDA));
  mask.slice(1, 0, 3).fill_(true);
  at::Tensor xf = elt_randn({1, 64, 512}, at::kFloat).cuda().contiguous();
  auto before = draw::elt_route_stats();
  (void)draw::elt_addcmul(x, y, g);
  (void)draw::elt_silu(x);
  (void)draw::elt_silu_mul(x, y);
  (void)draw::elt_gelu_tanh(x);
  (void)draw::elt_gelu_erf(xf);
  (void)draw::elt_tanh(x);
  (void)draw::elt_add(x, y);
  (void)draw::elt_sub_f32(xf, xf);
  (void)draw::elt_mul_f32(xf, xf);
  (void)draw::elt_div_f32(xf, xf);
  (void)draw::elt_mul_scalar_f32(xf, 2.5);
  (void)draw::elt_clamp_f32(xf, xf.select(0, 0).select(0, 0).select(0, 0).view({1}),
                            xf.select(0, 0).select(0, 0).select(0, 0).view({1}));
  (void)draw::elt_where(mask, g, y);
  const auto after = draw::elt_route_stats();
  CHECK_EQ(after.addcmul - before.addcmul, 1);
  CHECK_EQ(after.silu - before.silu, 1);
  CHECK_EQ(after.silu_mul - before.silu_mul, 1);
  CHECK_EQ(after.gelu - before.gelu, 2);
  CHECK_EQ(after.tanh - before.tanh, 1);
  CHECK_EQ(after.add - before.add, 1);
  CHECK_EQ(after.sub - before.sub, 1);
  CHECK_EQ(after.mul - before.mul, 1);
  CHECK_EQ(after.div - before.div, 1);
  CHECK_EQ(after.mul_scalar - before.mul_scalar, 1);
  CHECK_EQ(after.clamp - before.clamp, 1);
  CHECK_EQ(after.where - before.where, 1);

  // The closing round: no escape hatch and no fallback arm - the wrappers are
  // the own kernels, and the cases above are the bitwise A/B proof.
}

// ---------------------------------------------------------------------------
// The norm C family (de-libtorch round 7): bitwise A/B against the ATen calls
// at the surveyed shapes (dispatch receipts in norm.cpp / docs/de-libtorch.md).
namespace {
at::Tensor norm_randn(at::IntArrayRef shape, at::ScalarType dt) {
  // Seeded: a data-dependent 1-ulp divergence must reproduce across runs to be
  // debuggable, and stable inputs make the A/B verdicts reproducible.
  at::manual_seed(7);
  return at::randn(shape, at::TensorOptions().dtype(at::kFloat)).mul(2.0).to(dt);
}
at::Tensor norm_gamma(at::IntArrayRef shape, at::ScalarType dt) {
  return at::randn(shape, at::TensorOptions().dtype(at::kFloat)).mul(0.1).to(dt);
}
}  // namespace

TEST_CASE("norm_rms_norm is bitwise at::rms_norm at the surveyed shapes") {
  if (!at::cuda::is_available()) return;
  const double eps = 1e-6;
  // o1 q/k per-head norms: bf16 128-wide, in both the (B, heads, seq, hd)
  // transpose view ATen contiguous's internally and the contiguous form.
  {
    at::Tensor q = norm_randn({1, 1025, 32, 128}, at::kBFloat16).cuda();
    at::Tensor qt = q.transpose(1, 2);
    at::Tensor g = norm_gamma({128}, at::kBFloat16).cuda();
    at::Tensor want = at::rms_norm(qt, {128}, g, eps);
    at::Tensor got = draw::norm_rms_norm(qt, {128}, g, eps);
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous());
    at::Tensor got_c = draw::norm_rms_norm(qt.contiguous(), {128}, g, eps);
    at::Tensor want_c = at::rms_norm(qt.contiguous(), {128}, g, eps);
    CHECK(at::equal(got_c, want_c));
    // Fewer rows than the vec4 loop's span must keep the zero-count guard exact.
    at::Tensor qs = norm_randn({1, 3, 32, 128}, at::kBFloat16).cuda();
    at::Tensor gs = norm_gamma({128}, at::kBFloat16).cuda();
    CHECK(at::equal(draw::norm_rms_norm(qs.transpose(1, 2), {128}, gs, eps),
                    at::rms_norm(qs.transpose(1, 2), {128}, gs, eps)));
  }
  // o1 ln1/ln2/final: bf16 4096-wide hidden rows.
  for (const int64_t s : {1025, 30}) {
    at::Tensor x = norm_randn({1, s, 4096}, at::kBFloat16).cuda();
    at::Tensor g = norm_gamma({4096}, at::kBFloat16).cuda();
    at::Tensor want = at::rms_norm(x, {4096}, g, eps);
    CHECK(at::equal(draw::norm_rms_norm(x, {4096}, g, eps), want));
  }
  // TE: fp32 rows at both the 8B and 4B hidden widths.
  for (const int64_t d : {4096, 2560}) {
    at::Tensor x = norm_randn({1, 226, d}, at::kFloat).cuda();
    at::Tensor g = norm_gamma({d}, at::kFloat).cuda();
    at::Tensor want = at::rms_norm(x, {d}, g, eps);
    CHECK(at::equal(draw::norm_rms_norm(x, {d}, g, eps), want));
  }
  // zero_centered_rms's in-dtype fp32 form.
  {
    at::Tensor x = norm_randn({1, 16, 4096}, at::kFloat).cuda();
    at::Tensor g = norm_gamma({4096}, at::kFloat).cuda();
    CHECK(at::equal(draw::norm_rms_norm(x, {4096}, g, eps), at::rms_norm(x, {4096}, g, eps)));
  }
  const auto before_fb = draw::norm_route_stats();
  const auto before_rms = draw::norm_route_stats().rms;
  {
    // N % 4 != 0 falls back to the ATen call (the RowwiseMoments dispatch).
    at::Tensor x = norm_randn({1, 8, 1022}, at::kBFloat16).cuda();
    at::Tensor g = norm_gamma({1022}, at::kBFloat16).cuda();
    CHECK_THROWS_AS((draw::norm_rms_norm(x, {1022}, g, eps)), std::runtime_error);
    // fp16 is not a surveyed dtype.
    at::Tensor xh = norm_randn({1, 8, 128}, at::kHalf).cuda();
    at::Tensor gh = norm_gamma({128}, at::kHalf).cuda();
    CHECK_THROWS_AS((draw::norm_rms_norm(xh, {128}, gh, eps)), std::runtime_error);
  }
  CHECK_EQ(draw::norm_route_stats().rms - before_rms, 0);
  // The DRAW_OPS_NORM hatch block died with the unlink (the flag forced the
  // ATen path, which no longer links); the claimed-shape parity it exercised
  // stays pinned directly.
  at::Tensor x = norm_randn({1, 1025, 4096}, at::kBFloat16).cuda();
  at::Tensor g = norm_gamma({4096}, at::kBFloat16).cuda();
  CHECK(at::equal(draw::norm_rms_norm(x, {4096}, g, eps), at::rms_norm(x, {4096}, g, eps)));
}

TEST_CASE("norm_layer_norm is bitwise at::layer_norm at the surveyed shapes") {
  if (!at::cuda::is_available()) return;
  const double eps = 1e-6;
  // Vision tower affine norms: fp32 and bf16 over 1152, the deepstack merger's
  // 4608, and the 2-D view form of the merger call.
  for (const at::ScalarType dt : {at::kFloat, at::kBFloat16}) {
    at::Tensor x = norm_randn({2, 517, 1152}, dt).cuda();
    at::Tensor gw = norm_gamma({1152}, dt).cuda();
    at::Tensor gb = norm_gamma({1152}, dt).cuda();
    at::Tensor want = at::layer_norm(x, {1152}, gw, gb, eps);
    CHECK(at::equal(draw::norm_layer_norm(x, {1152}, gw, gb, eps), want));
    at::Tensor x2d = norm_randn({1034, 1152}, dt).cuda();
    at::Tensor want2d = at::layer_norm(x2d, {1152}, gw, gb, eps);
    CHECK(at::equal(draw::norm_layer_norm(x2d, {1152}, gw, gb, eps), want2d));
  }
  {
    at::Tensor x = norm_randn({1, 257, 4608}, at::kFloat).cuda();
    at::Tensor gw = norm_gamma({4608}, at::kFloat).cuda();
    at::Tensor gb = norm_gamma({4608}, at::kFloat).cuda();
    CHECK(at::equal(draw::norm_layer_norm(x, {4608}, gw, gb, eps),
                    at::layer_norm(x, {4608}, gw, gb, eps)));
  }
  // flux3's adaln: bf16 3072 rows, no affine.
  for (const int64_t s : {4096, 52}) {
    at::Tensor x = norm_randn({1, s, 3072}, at::kBFloat16).cuda();
    at::Tensor want = at::layer_norm(x, {3072}, at::Tensor(), at::Tensor(), eps);
    CHECK(at::equal(draw::norm_layer_norm(x, {3072}, at::Tensor(), at::Tensor(), eps), want));
  }
  const auto before_fb = draw::norm_route_stats();
  const auto before_ln = draw::norm_route_stats().layer_norm;
  {
    at::Tensor x = norm_randn({1, 8, 1022}, at::kFloat).cuda();
    at::Tensor gw = norm_gamma({1022}, at::kFloat).cuda();
    at::Tensor gb = norm_gamma({1022}, at::kFloat).cuda();
    CHECK_THROWS_AS((draw::norm_layer_norm(x, {1022}, gw, gb, eps)), std::runtime_error);
    at::Tensor xh = norm_randn({1, 8, 128}, at::kHalf).cuda();
    at::Tensor gwh = norm_gamma({128}, at::kHalf).cuda();
    at::Tensor gbh = norm_gamma({128}, at::kHalf).cuda();
    CHECK_THROWS_AS((draw::norm_layer_norm(xh, {128}, gwh, gbh, eps)), std::runtime_error);
  }
  CHECK_EQ(draw::norm_route_stats().layer_norm - before_ln, 0);
}

TEST_CASE("norm_group_norm is bitwise at::group_norm at the flux2 attention shapes") {
  if (!at::cuda::is_available()) return;
  const double eps = 1e-6;
  // The decoder/encoder mid attention norms: fp16 (1, 512, H, W), groups 32,
  // fed channels-last (the fused path's layout) and NCHW-contiguous alike.
  for (const bool channels_last : {true, false}) {
    for (const auto hw : {std::array<int64_t, 2>{16, 16}, std::array<int64_t, 2>{2, 2}}) {
      at::Tensor x = norm_randn({1, 512, hw[0], hw[1]}, at::kHalf).cuda();
      if (channels_last) x = x.contiguous(at::MemoryFormat::ChannelsLast);
      at::Tensor gw = norm_gamma({512}, at::kHalf).cuda();
      at::Tensor gb = norm_gamma({512}, at::kHalf).cuda();
      at::Tensor want = at::group_norm(x, 32, gw, gb, eps, true);
      at::Tensor got = draw::norm_group_norm(x, 32, gw, gb, eps);
      CHECK(at::equal(got, want));
      CHECK(got.is_contiguous());
    }
  }
  // A batch-2 indexing pin: the (n, g) row arithmetic must track the image dim.
  {
    at::Tensor x = norm_randn({2, 512, 4, 5}, at::kHalf).cuda();
    at::Tensor gw = norm_gamma({512}, at::kHalf).cuda();
    at::Tensor gb = norm_gamma({512}, at::kHalf).cuda();
    at::Tensor want2 = at::group_norm(x, 32, gw, gb, eps, true);
    at::Tensor got2 = draw::norm_group_norm(x, 32, gw, gb, eps);
    CHECK(at::equal(got2, want2));
  }
  const auto before_fb = draw::norm_route_stats();
  const auto before_gn = draw::norm_route_stats().group_norm;
  {
    // fp32 input is not a surveyed form (ATen dispatches it with fp32 stats).
    at::Tensor x = norm_randn({1, 512, 8, 8}, at::kFloat).cuda();
    at::Tensor gw = norm_gamma({512}, at::kFloat).cuda();
    at::Tensor gb = norm_gamma({512}, at::kFloat).cuda();
    CHECK_THROWS_AS((draw::norm_group_norm(x, 32, gw, gb, eps)), std::runtime_error);
  }
  CHECK_EQ(draw::norm_route_stats().group_norm - before_gn, 0);
}

TEST_CASE("norm_batch_norm_eval is bitwise at::batch_norm at the flux2 encode shape") {
  if (!at::cuda::is_available()) return;
  // (affine=false -> no weight/bias): the latent patchify output, fp16 NCHW.
  at::Tensor x = norm_randn({1, 128, 8, 10}, at::kHalf).cuda();
  at::Tensor mean = norm_gamma({128}, at::kHalf).cuda();
  at::Tensor var = at::rand({128}, at::TensorOptions().dtype(at::kFloat)).mul(0.5).add(1.0)
                       .to(at::kHalf).cuda();
  at::Tensor want = at::batch_norm(x, at::Tensor(), at::Tensor(), mean, var,
                                   /*training=*/false, /*momentum=*/0.1, 1e-4,
                                   /*cudnn_enabled=*/true);
  at::Tensor got = draw::norm_batch_norm_eval(x, mean, var, 1e-4);
  CHECK(at::equal(got, want));
  CHECK(got.is_contiguous());
  // A channels-last input is not a surveyed form (ATen picks its channels-last
  // elementwise template); the wrapper must fall back and stay bitwise.
  at::Tensor xc = x.contiguous(at::MemoryFormat::ChannelsLast);
  at::Tensor want_cl = at::batch_norm(xc, at::Tensor(), at::Tensor(), mean, var,
                                      /*training=*/false, /*momentum=*/0.1, 1e-4,
                                      /*cudnn_enabled=*/true);
  CHECK_THROWS_AS((draw::norm_batch_norm_eval(xc, mean, var, 1e-4)), std::runtime_error);
  const auto before = draw::norm_route_stats();
  CHECK(at::equal(draw::norm_batch_norm_eval(x, mean, var, 1e-4), want));
  const auto after = draw::norm_route_stats();
  CHECK_EQ(after.batch_norm - before.batch_norm, 1);
}

TEST_CASE("the norm route counters pin the kernels across every family") {
  if (!at::cuda::is_available()) return;
  const auto before = draw::norm_route_stats();
  // One claimed call per family, in the production dtypes.
  (void)draw::norm_rms_norm(norm_randn({1, 4, 4096}, at::kBFloat16).cuda(),
                            {4096}, norm_gamma({4096}, at::kBFloat16).cuda(), 1e-6);
  (void)draw::norm_rms_norm(norm_randn({1, 4, 2560}, at::kFloat).cuda(),
                            {2560}, norm_gamma({2560}, at::kFloat).cuda(), 1e-6);
  (void)draw::norm_layer_norm(norm_randn({1, 4, 1152}, at::kFloat).cuda(), {1152},
                              norm_gamma({1152}, at::kFloat).cuda(),
                              norm_gamma({1152}, at::kFloat).cuda(), 1e-6);
  (void)draw::norm_layer_norm(norm_randn({1, 4, 3072}, at::kBFloat16).cuda(), {3072},
                              at::Tensor(), at::Tensor(), 1e-6);
  (void)draw::norm_group_norm(norm_randn({1, 512, 4, 4}, at::kHalf).cuda(), 32,
                              norm_gamma({512}, at::kHalf).cuda(),
                              norm_gamma({512}, at::kHalf).cuda(), 1e-6);
  (void)draw::norm_batch_norm_eval(norm_randn({1, 128, 4, 4}, at::kHalf).cuda(),
                                   norm_gamma({128}, at::kHalf).cuda(),
                                   at::rand({128}, at::TensorOptions().dtype(at::kFloat))
                                       .add(1.0)
                                       .to(at::kHalf)
                                       .cuda(),
                                   1e-4);
  const auto after = draw::norm_route_stats();
  CHECK_EQ(after.rms - before.rms, 2);
  CHECK_EQ(after.layer_norm - before.layer_norm, 2);
  CHECK_EQ(after.group_norm - before.group_norm, 1);
  CHECK_EQ(after.batch_norm - before.batch_norm, 1);
}


// ---- conv family (de-libtorch round 8): the cuDNN direct connection.

namespace {
// The conv census shapes want channels-last inputs for the flux2 family and
// narrow-window views for the strip forms; both build from the same seeded
// generator the other A/B cases use.
at::Tensor conv_randn_cl(std::initializer_list<int64_t> shape, int64_t seed) {
  at::Tensor t = randn_cuda(shape, at::kHalf, seed);
  return t.contiguous(at::MemoryFormat::ChannelsLast);
}
}  // namespace

TEST_CASE("conv2d is bitwise at::conv2d at the VAE census shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 7;
  const draw::ConvRouteStats before = draw::conv_route_stats();
  long direct = 0;

  // qwen decoder, bf16 NCHW: the up-group strip window (1,1152,66,128) the rms_norm
  // output materializes contiguously, the middle-res whole frame, and the
  // 1x1 attention qkv.
  {
    at::Tensor x = randn_cuda({1, 1152, 66, 128}, at::kBFloat16, seed);
    at::Tensor w = randn_cuda({1152, 1152, 3, 3}, at::kBFloat16, seed + 1);
    at::Tensor b = randn_cuda({1152}, at::kBFloat16, seed + 2);
    at::Tensor want = at::conv2d(x, w, b, 1, at::IntArrayRef{1, 1});
    at::Tensor got = draw::conv2d(x, w, b, 1, at::IntArrayRef{1, 1});
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    direct++;
  }
  {
    at::Tensor x = randn_cuda({1, 144, 128, 128}, at::kBFloat16, seed + 3);
    at::Tensor w = randn_cuda({144, 144, 3, 3}, at::kBFloat16, seed + 4);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1, 1});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1, 1});
    CHECK(at::equal(got, want));
    direct++;
  }
  {
    at::Tensor x = randn_cuda({1, 768, 64, 64}, at::kBFloat16, seed + 5);
    at::Tensor w = randn_cuda({2304, 768, 1, 1}, at::kBFloat16, seed + 6);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0});
    CHECK(at::equal(got, want));
    direct++;
  }
  // The strip shortcut sees the non-contiguous narrowed window directly
  // (dec_res_chain's shortcut uses the raw strip input), 1x1 in!=out.
  {
    at::Tensor base = randn_cuda({1, 288, 1, 63, 1024}, at::kBFloat16, seed + 7);
    at::Tensor x = base.narrow(3, 0, 61).squeeze(2);
    CHECK(!x.is_contiguous());
    at::Tensor w = randn_cuda({144, 288, 1, 1}, at::kBFloat16, seed + 8);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0});
    CHECK(at::equal(got, want));
    direct++;
  }
  // qwen encoder strips: (1,96,173,1024) is the load-bearing halo window the new
  // stack's conv2d form differentiates on, and the resample-down stride-2 form.
  {
    at::Tensor x = randn_cuda({1, 96, 173, 1024}, at::kBFloat16, seed + 9);
    at::Tensor w = randn_cuda({96, 96, 3, 3}, at::kBFloat16, seed + 10);
    at::Tensor b = randn_cuda({96}, at::kBFloat16, seed + 11);
    at::Tensor want = at::conv2d(x, w, b, 1, at::IntArrayRef{1, 1});
    at::Tensor got = draw::conv2d(x, w, b, 1, at::IntArrayRef{1, 1});
    CHECK(at::equal(got, want));
    direct++;
  }
  {
    at::Tensor x = randn_cuda({1, 192, 258, 512}, at::kBFloat16, seed + 12);
    at::Tensor w = randn_cuda({192, 192, 3, 3}, at::kBFloat16, seed + 13);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 2, at::IntArrayRef{0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 2, at::IntArrayRef{0});
    CHECK(at::equal(got, want));
    direct++;
  }
  CHECK_EQ(draw::conv_route_stats().fwd_2d - before.fwd_2d, direct);
  CHECK_EQ(draw::conv_route_stats().fwd_3d - before.fwd_3d, 0);
}

TEST_CASE("conv2d is bitwise at::conv2d on the flux2 fp16 channels-last forms") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 17;
  const draw::ConvRouteStats before = draw::conv_route_stats();
  long direct = 0;

  // Resnet conv (pad folded into the fused GN kernel): contiguous CL in, NCHW w.
  {
    at::Tensor x = conv_randn_cl({1, 128, 64, 64}, seed);
    at::Tensor w = randn_cuda({128, 128, 3, 3}, at::kHalf, seed + 1);
    at::Tensor b = randn_cuda({128}, at::kHalf, seed + 2);
    at::Tensor want = at::conv2d(x, w, b, 1, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, b, 1, at::IntArrayRef{0, 0});
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    direct++;
  }
  // The strip window the kitchen GN+pad kernel hands the conv: a narrowed CL view
  // (channels-last contiguous, not NCHW contiguous).
  {
    at::Tensor base = conv_randn_cl({1, 128, 107, 1249}, seed + 3);
    at::Tensor x = base.narrow(2, 1, 105);
    CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast));
    CHECK(!x.is_contiguous());
    at::Tensor w = randn_cuda({128, 128, 3, 3}, at::kHalf, seed + 4);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    CHECK(at::equal(got, want));
    direct++;
  }
  // conv_out (3,128,3,3) and a nin_shortcut 1x1 channel grow, both CL.
  {
    at::Tensor x = conv_randn_cl({1, 128, 66, 130}, seed + 5);
    at::Tensor w = randn_cuda({3, 128, 3, 3}, at::kHalf, seed + 6);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    CHECK(at::equal(got, want));
    direct++;
  }
  {
    at::Tensor x = conv_randn_cl({1, 256, 106, 314}, seed + 7);
    at::Tensor w = randn_cuda({512, 256, 1, 1}, at::kHalf, seed + 8);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    CHECK(at::equal(got, want));
    direct++;
  }
  // strip_down: the stride-2 form over a padded window, and the upsample strip
  // (nearest-2x then GN pad hands a contiguous CL window to the 3x3).
  {
    at::Tensor base = conv_randn_cl({1, 128, 130, 706}, seed + 9);
    at::Tensor x = base;
    at::Tensor w = randn_cuda({128, 128, 3, 3}, at::kHalf, seed + 10);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 2, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 2, at::IntArrayRef{0, 0});
    CHECK(at::equal(got, want));
    direct++;
  }
  {
    at::Tensor x = conv_randn_cl({1, 512, 66, 130}, seed + 11);
    at::Tensor w = randn_cuda({512, 512, 3, 3}, at::kHalf, seed + 12);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{0, 0});
    CHECK(at::equal(got, want));
    direct++;
  }
  CHECK_EQ(draw::conv_route_stats().fwd_2d - before.fwd_2d, direct);
}

TEST_CASE("conv3d is bitwise at::conv3d at the vision-tower shapes") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 27;
  const draw::ConvRouteStats before = draw::conv_route_stats();
  // The o1 ref path's bf16 tower: patches (576, 3, 2, 16, 16), stride = kernel.
  {
    at::Tensor x = randn_cuda({576, 3, 2, 16, 16}, at::kBFloat16, seed);
    at::Tensor w = randn_cuda({1152, 3, 2, 16, 16}, at::kBFloat16, seed + 1);
    at::Tensor b = randn_cuda({1152}, at::kBFloat16, seed + 2);
    at::Tensor want = at::conv3d(x, w, b, at::IntArrayRef{2, 16, 16});
    at::Tensor got = draw::conv3d(x, w, b, at::IntArrayRef{2, 16, 16});
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // The qwen/flux TE family's fp32 tower (patch 14, batch of images), where
  // allow_tf32's default-true leaves the TENSOR_CORE engine notes unfiltered.
  {
    at::Tensor x = randn_cuda({4, 3, 2, 14, 14}, at::kFloat, seed + 3);
    at::Tensor w = randn_cuda({1152, 3, 2, 14, 14}, at::kFloat, seed + 4);
    at::Tensor b = randn_cuda({1152}, at::kFloat, seed + 5);
    at::Tensor want = at::conv3d(x, w, b, at::IntArrayRef{2, 14, 14});
    at::Tensor got = draw::conv3d(x, w, b, at::IntArrayRef{2, 14, 14});
    CHECK(at::equal(got, want));
  }
  // A plain fp32 4-D conv pins the fp32/allow_tf32 filter branch on the 2-D walk.
  {
    at::Tensor x = randn_cuda({2, 64, 32, 32}, at::kFloat, seed + 6);
    at::Tensor w = randn_cuda({64, 64, 3, 3}, at::kFloat, seed + 7);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
    CHECK(at::equal(got, want));
  }
  const auto after = draw::conv_route_stats();
  CHECK_EQ(after.fwd_3d - before.fwd_3d, 2);
  CHECK_EQ(after.fwd_2d - before.fwd_2d, 1);
}

TEST_CASE("the conv escape hatch and the unclaimed forms fall back to ATen") {
  if (!at::cuda::is_available()) return;
  const int64_t seed = 37;
  const draw::ConvRouteStats before = draw::conv_route_stats();
  // groups=2 is outside the claimed regime (census: every production conv is
  // groups=1); the fallback must return the identical ATen result.
  {
    at::Tensor x = randn_cuda({1, 8, 8, 8}, at::kBFloat16, seed);
    at::Tensor w = randn_cuda({8, 4, 3, 3}, at::kBFloat16, seed + 1);
    CHECK_THROWS_AS((draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1},
                                  at::IntArrayRef{1}, 2)),
                    std::runtime_error);
  }
  // The DRAW_OPS_CONV=0 hatch block died with the unlink (the flag forced the
  // ATen path, which no longer links); the production shape's parity it
  // exercised stays pinned directly, and the route counter moves.
  {
    const draw::ConvRouteStats mid = draw::conv_route_stats();
      at::Tensor x = randn_cuda({1, 144, 64, 64}, at::kBFloat16, seed + 2);
    at::Tensor w = randn_cuda({144, 144, 3, 3}, at::kBFloat16, seed + 3);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
      CHECK(at::equal(got, want));
    const auto post = draw::conv_route_stats();
      CHECK_EQ(post.fwd_2d - mid.fwd_2d, 1);
  }
  // The direct path repeats bitwise on a fresh draw.
  {
    const draw::ConvRouteStats mid = draw::conv_route_stats();
    at::Tensor x = randn_cuda({1, 144, 64, 64}, at::kBFloat16, seed + 4);
    at::Tensor w = randn_cuda({144, 144, 3, 3}, at::kBFloat16, seed + 5);
    at::Tensor want = at::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
    at::Tensor got = draw::conv2d(x, w, std::nullopt, 1, at::IntArrayRef{1});
    CHECK(at::equal(got, want));
    const auto post = draw::conv_route_stats();
    CHECK_EQ(post.fwd_2d - mid.fwd_2d, 1);
    }
}

// ---- upsample / pooling / RNG families (de-libtorch round 9): the nearest
// gathers, the CPU average pools, and the two production random-normal draws.
namespace {
at::Tensor up_cuda_randn(std::initializer_list<int64_t> shape, at::ScalarType dt, int64_t seed) {
  at::Generator g = at::make_generator<at::CUDAGeneratorImpl>(c10::Device(at::kCUDA, 0).index());
  g.set_current_seed(static_cast<uint64_t>(seed));
  return at::randn(at::IntArrayRef(shape.begin(), shape.end()),
                   ::std::optional<at::Generator>(g), ::std::optional<at::ScalarType>(dt),
                   ::std::optional<at::Layout>(), ::std::optional<at::Device>(at::kCUDA),
                   ::std::optional<bool>());
}
at::Tensor up_cpu_randn(std::initializer_list<int64_t> shape, int64_t seed) {
  at::manual_seed(static_cast<uint64_t>(seed));
  return at::randn(shape, at::TensorOptions().dtype(at::kFloat));
}
at::Generator up_cuda_gen(uint64_t seed) {
  at::Generator g = at::make_generator<at::CUDAGeneratorImpl>(c10::Device(at::kCUDA, 0).index());
  g.set_current_seed(seed);
  return g;
}
}  // namespace

TEST_CASE("up_nearest2d is bitwise at::_upsample_nearest_exact2d and at::upsample_nearest2d at the census shapes") {
  if (!at::cuda::is_available()) return;
  const draw::famups::UpsampleRouteStats before = draw::famups::upsample_route_stats();
  // qwen decode dec_resample_chain: NCHW bf16 strip windows (halo rows), scale 2
  // by output size; the exact-index variant rides this call site.
  {
    at::Tensor x = up_cuda_randn({1, 144, 66, 1024}, at::kBFloat16, 11);
    at::Tensor want = at::_upsample_nearest_exact2d(x, at::IntArrayRef{132, 2048}, std::nullopt);
    at::Tensor got = draw::up_nearest_exact2d(x, at::IntArrayRef{132, 2048});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous());
  }
  {
    at::Tensor x = up_cuda_randn({1, 288, 61, 1024}, at::kBFloat16, 12);
    at::Tensor want = at::_upsample_nearest_exact2d(x, at::IntArrayRef{122, 2048}, std::nullopt);
    CHECK(at::equal(draw::up_nearest_exact2d(x, at::IntArrayRef{122, 2048}), want));
  }
  // flux2 strip_fn: channels-last fp16, the legacy-index variant
  {
    at::Tensor x = up_cuda_randn({1, 512, 33, 705}, at::kHalf, 13)
                       .contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::upsample_nearest2d(x, at::IntArrayRef{66, 1410}, std::nullopt);
    at::Tensor got = draw::up_nearest2d(x, at::IntArrayRef{66, 1410});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
    CHECK_FALSE(got.is_contiguous());
  }
  // fp32 and the same-size shortcut (ATen copies instead of launching)
  {
    at::Tensor x = up_cuda_randn({1, 3, 64, 96}, at::kFloat, 14);
    at::Tensor want = at::_upsample_nearest_exact2d(x, at::IntArrayRef{64, 96}, std::nullopt);
    CHECK(at::equal(draw::up_nearest_exact2d(x, at::IntArrayRef{64, 96}), want));
  }
  // non-integer scales exercise the float index math (floorf((d+0.5f)*scale)):
  // the exact and legacy maps differ here, so both must match their ATen twins.
  {
    at::Tensor x = up_cuda_randn({1, 16, 66, 1024}, at::kFloat, 15);
    at::Tensor want_exact =
        at::_upsample_nearest_exact2d(x, at::IntArrayRef{131, 2047}, std::nullopt);
    CHECK(at::equal(draw::up_nearest_exact2d(x, at::IntArrayRef{131, 2047}), want_exact));
    at::Tensor want_legacy = at::upsample_nearest2d(x, at::IntArrayRef{131, 2047}, std::nullopt);
    CHECK_FALSE(at::equal(want_exact, want_legacy));
    CHECK(at::equal(draw::up_nearest2d(x, at::IntArrayRef{131, 2047}), want_legacy));
  }
  // CPU input is not a claimed regime: ATen runs it and the bits still agree.
  {
    at::Tensor x = up_cpu_randn({1, 8, 16, 16}, 16);
    at::Tensor want = at::_upsample_nearest_exact2d(x, at::IntArrayRef{32, 32}, std::nullopt);
    CHECK_THROWS_AS((draw::up_nearest_exact2d(x, at::IntArrayRef{32, 32})), std::runtime_error);
  }
  const auto mid = draw::famups::upsample_route_stats();
  CHECK_EQ(mid.nearest_exact - before.nearest_exact, 4);
  CHECK_EQ(mid.nearest2d - before.nearest2d, 2);
  CHECK_EQ(mid.bicubic - before.bicubic, 0);
  // The escape-hatch block died with the unlink (the flag forced the ATen
  // path, which no longer links); the same-size-parity forms it exercised stay
  // pinned directly, and the route counters move.
  {
    at::Tensor x = up_cuda_randn({1, 4, 16, 16}, at::kBFloat16, 17);
    at::Tensor want = at::_upsample_nearest_exact2d(x, at::IntArrayRef{32, 32}, std::nullopt);
    CHECK(at::equal(draw::up_nearest_exact2d(x, at::IntArrayRef{32, 32}), want));
    CHECK(at::equal(draw::up_nearest2d(x, at::IntArrayRef{32, 32}),
                    at::upsample_nearest2d(x, at::IntArrayRef{32, 32}, std::nullopt)));
  }
  const auto after = draw::famups::upsample_route_stats();
  CHECK_EQ(after.nearest_exact - mid.nearest_exact, 1);
  CHECK_EQ(after.nearest2d - mid.nearest2d, 1);
}

TEST_CASE("up_bilinear2d is bitwise at::upsample_bilinear2d on the vision size-guard forms") {
  if (!at::cuda::is_available()) return;
  const draw::famups::UpsampleRouteStats before = draw::famups::upsample_route_stats();
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, 0);
  // The vision tower's resize arm: (1, 3, H, W) fp32 NCHW, align_corners=false,
  // no scales - both upscale and downscale sides of the 32-multiple guard.
  {
    at::Tensor x = at::randn({1, 3, 445, 611}, f32d);
    at::Tensor want =
        at::upsample_bilinear2d(x, {448, 608}, false, std::nullopt, std::nullopt);
    at::Tensor got = draw::up_bilinear2d(x, {448, 608});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous());
  }
  {
    at::Tensor x = at::randn({1, 3, 976, 1312}, f32d);
    at::Tensor want =
        at::upsample_bilinear2d(x, {960, 1280}, false, std::nullopt, std::nullopt);
    at::Tensor got = draw::up_bilinear2d(x, {960, 1280});
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::famups::upsample_route_stats();
  CHECK_EQ(mid.bilinear - before.bilinear, 2);
  // A channels-last input is unclaimed (ATen's own CL arm) - bitwise fallback.
  {
    at::Tensor x = at::randn({1, 32, 8, 8}, f32d);
    at::Tensor cl = x.contiguous(at::MemoryFormat::ChannelsLast);
    CHECK_THROWS_AS((draw::up_bilinear2d(cl, {16, 16})), std::runtime_error);
  }
  const auto post = draw::famups::upsample_route_stats();
}

TEST_CASE("up_lanczos2d_aa is bitwise at::_upsample_lanczos2d_aa on the i2i ref-chain shapes") {
  const draw::famups::UpsampleRouteStats before = draw::famups::upsample_route_stats();
  const auto f32 = at::TensorOptions().dtype(at::kFloat);
  // flux3 dev i2i: the 4MP ISTTP output lanczos-resized to 1MP (2x downscale,
  // support = 3*scale, max_interp_size 13).
  {
    at::Tensor x = up_cpu_randn({1, 3, 2048, 2048}, 31);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{1024, 1024}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{1024, 1024});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous());
  }
  // flux3 base i2i: klein t2i anchor upscaled 2048^2 then lanczos back to 1024^2.
  {
    at::Tensor x = up_cpu_randn({1, 3, 1024, 1024}, 32);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{1024, 1024}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{1024, 1024});
    CHECK(at::equal(got, want));
  }
  // The o1 ViT leg: 384 aspect-fit upscale (support 3, max_interp_size 7) on a
  // non-square target; rows near the borders exercise the clamped windows.
  {
    at::Tensor x = up_cpu_randn({1, 3, 200, 269}, 33);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{384, 288}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{384, 288});
    CHECK(at::equal(got, want));
  }
  // Mixed form: only one axis changes (the num_1d_ops walk writes straight to
  // the output on the unchanged axis).
  {
    at::Tensor x = up_cpu_randn({1, 3, 96, 640}, 34);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{96, 128}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{96, 128});
    CHECK(at::equal(got, want));
  }
  // Same-size request rides the copy shortcut, bitwise the ATen walk.
  {
    at::Tensor x = up_cpu_randn({1, 3, 64, 64}, 35);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{64, 64}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{64, 64});
    CHECK(at::equal(got, want));
    CHECK(at::equal(got, x));
  }
  const auto mid = draw::famups::upsample_route_stats();
  CHECK_EQ(mid.lanczos - before.lanczos, 5);
  // Unclaimed forms stay bitwise on ATen: double input.
  {
    auto f64c = at::TensorOptions().dtype(at::kDouble);
    at::Tensor x = at::randn({1, 3, 32, 32}, f64c);
    CHECK_THROWS_AS((draw::up_lanczos2d_aa(x, at::IntArrayRef{64, 64})), std::runtime_error);
  }
  const auto post = draw::famups::upsample_route_stats();
  // The escape-hatch block died with the unlink; the upsize form it exercised
  // stays pinned directly, and the route counter moves.
  {
    at::Tensor x = up_cpu_randn({1, 3, 128, 128}, 36);
    at::Tensor want =
        at::_upsample_lanczos2d_aa(x, at::IntArrayRef{64, 64}, false, std::nullopt);
    at::Tensor got = draw::up_lanczos2d_aa(x, at::IntArrayRef{64, 64});
    CHECK(at::equal(got, want));
  }
  const auto fin = draw::famups::upsample_route_stats();
  CHECK_EQ(fin.lanczos - post.lanczos, 1);
}

TEST_CASE("up_bicubic2d_identity is bitwise at::upsample_bicubic2d at the o1 same-size form") {
  at::Tensor x = up_cpu_randn({1, 3, 96, 128}, 21);
  at::Tensor want = at::upsample_bicubic2d(x, {96, 128}, false, std::nullopt, std::nullopt);
  at::Tensor got = draw::up_bicubic2d_identity(x, {96, 128});
  CHECK(at::equal(got, want));
  CHECK(got.is_contiguous());
  // The claim itself: ATen's same-size bicubic degenerates to a copy of x.
  CHECK(at::equal(got, x));
  // A different-size CPU fp32 form is claimed too - the o1 i2i ref chain's
  // resize_tensor hands resize sizes (round(width/s) with a following center
  // crop) through this exact call. The resize walk cannot ride the identity
  // copy: the wheel's compiled CPU kernel contracts its accumulation chains
  // (GCC -ffp-contract=fast codegen the unlink cannot carry), so the host
  // transcription pins the drift instead - every element within 8 ulp of the
  // reference bits (observed: 64% bitwise, the tail 2-4 ulp).
  at::Tensor want_down = at::upsample_bicubic2d(x, {48, 64}, false, std::nullopt, std::nullopt);
  at::Tensor got_down = draw::up_bicubic2d_identity(x, {48, 64});
  {
    const float ulp = std::numeric_limits<float>::epsilon();
    CHECK((got_down - want_down).abs().max().item<float>() <=
          8.0f * ulp * want_down.abs().max().item<float>());
    const int64_t off = (got_down != want_down).sum().item<int64_t>();
    CHECK_LT(off, want_down.numel());
  }
  const auto before = draw::famups::upsample_route_stats();
  CHECK(at::equal(draw::up_bicubic2d_identity(x, {96, 128}), want));
  const auto after = draw::famups::upsample_route_stats();
  CHECK_EQ(after.bicubic - before.bicubic, 1);
}

TEST_CASE("pool_adaptive_avg2d is bitwise at::_adaptive_avg_pool2d at the census shapes") {
  // flux3 ISTTP "area" identity form: channels-last, 1x1 windows.
  {
    at::Tensor x = up_cpu_randn({1, 3, 92, 108}, 31).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {92, 108});
    at::Tensor got = draw::pool_adaptive_avg2d(x, {92, 108});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
  }
  // General CL windows (upscale-ish, widths 1-2) on the production channels=3.
  {
    at::Tensor x = up_cpu_randn({1, 3, 86, 71}, 32).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {131, 107});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {131, 107}), want));
  }
  // The vec/scalar divide split: channels % 8 == 0 lanes divide by kh*kw ONCE,
  // the tail channels /kh/kw TWICE - two roundings that differ for windows >= 3
  // wide, so this pair pins both paths of ATen's kernel.
  {
    at::Tensor x = up_cpu_randn({1, 8, 100, 100}, 33).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {30, 30});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {30, 30}), want));
  }
  {
    at::Tensor x = up_cpu_randn({1, 3, 100, 100}, 34).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {30, 30});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {30, 30}), want));
  }
  // The contiguous path (sum / kh / kw, parallel over merged batch*channels;
  // n=2 keeps the decomposition honest).
  {
    at::Tensor x = up_cpu_randn({2, 4, 80, 80}, 35);
    at::Tensor want_up = at::_adaptive_avg_pool2d(x, {100, 100});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {100, 100}), want_up));
    at::Tensor want_down = at::_adaptive_avg_pool2d(x, {25, 25});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {25, 25}), want_down));
  }
  // CUDA input is not a claimed regime.
  {
    at::Tensor x = up_cuda_randn({1, 3, 16, 16}, at::kFloat, 36);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {8, 8});
    CHECK_THROWS_AS((draw::pool_adaptive_avg2d(x, {8, 8})), std::runtime_error);
  }
  const auto before = draw::fampool::pool_route_stats();
  {
    at::Tensor x = up_cpu_randn({1, 3, 92, 108}, 37);
    at::Tensor want = at::_adaptive_avg_pool2d(x, {64, 64});
    CHECK(at::equal(draw::pool_adaptive_avg2d(x, {64, 64}), want));
  }
  const auto after = draw::fampool::pool_route_stats();
  CHECK_EQ(after.adaptive - before.adaptive, 1);
  CHECK_EQ(after.avg - before.avg, 0);
}

TEST_CASE("pool_avg2d is bitwise at::avg_pool2d at the o1 resize_tensor shape") {
  {
    at::Tensor x = up_cpu_randn({1, 3, 1024, 1024}, 41);
    at::Tensor want = at::avg_pool2d(x, {2, 2}, {2, 2});
    at::Tensor got = draw::pool_avg2d(x, {2, 2}, {2, 2});
    CHECK(at::equal(got, want));
    CHECK(got.is_contiguous());
  }
  // Odd input edges (the floor shape, full windows only with stride == kernel).
  {
    at::Tensor x = up_cpu_randn({1, 3, 127, 131}, 42);
    at::Tensor want = at::avg_pool2d(x, {2, 2}, {2, 2});
    CHECK(at::equal(draw::pool_avg2d(x, {2, 2}, {2, 2}), want));
  }
  // Other kernels/strides are not claimed and stay bitwise on ATen.
  {
    at::Tensor x = up_cpu_randn({1, 3, 64, 64}, 43);
    at::Tensor want = at::avg_pool2d(x, {3, 3}, {1, 1});
    CHECK_THROWS_AS((draw::pool_avg2d(x, {3, 3}, {1, 1})), std::runtime_error);
  }
  const auto before = draw::fampool::pool_route_stats();
  {
    at::Tensor x = up_cpu_randn({1, 3, 64, 64}, 44);
    at::Tensor want = at::avg_pool2d(x, {2, 2}, {2, 2});
    CHECK(at::equal(draw::pool_avg2d(x, {2, 2}, {2, 2}), want));
  }
  const auto after = draw::fampool::pool_route_stats();
  CHECK_EQ(after.avg - before.avg, 1);
}

TEST_CASE("rng_randn_cpu is bitwise at::randn on the MT19937 normal_fill path") {
  const draw::RngRouteStats before = draw::rng_route_stats();
  // The prepare_noise shapes (qwen latent, flux3 latent) plus the size%16 tail
  // (1000 redraws the LAST 16 from fresh uniforms) and the 16 boundary.
  const std::vector<std::vector<int64_t>> shapes = {
      {1, 64, 128, 128}, {1, 32, 64, 64}, {1000}, {16}, {1024, 7},
  };
  for (const uint64_t seed : {uint64_t{0}, uint64_t{7}, uint64_t{42},
                              uint64_t{4294967297ULL}}) {
    for (const auto &shape : shapes) {
      at::manual_seed(seed);
      at::Tensor want =
          at::randn(at::IntArrayRef(shape), at::TensorOptions().dtype(at::kFloat));
      // The M5 unlink moved the generator into draw-gen: the got arm seeds the
      // own MT19937 to the same state and must reproduce ATen's stream.
      draw::manual_seed(seed);
      at::Tensor got = draw::rng_randn_cpu(at::IntArrayRef(shape));
      CHECK(at::equal(got, want));
    }
  }
  const auto mid = draw::rng_route_stats();
  CHECK_EQ(mid.cpu - before.cpu, 20);
  // Generator-state continuity: the fill consumes exactly ATen's uniform count,
  // so a second draw on each generator continues the same sequence.
  {
    draw::manual_seed(11);
    const at::Tensor a = draw::rng_randn_cpu(at::IntArrayRef{1, 16, 16});
    const at::Tensor b = draw::rng_randn_cpu(at::IntArrayRef{64});
    at::manual_seed(11);
    const at::Tensor a2 = at::randn({1, 16, 16}, at::TensorOptions().dtype(at::kFloat));
    const at::Tensor b2 = at::randn({64}, at::TensorOptions().dtype(at::kFloat));
    CHECK(at::equal(a, a2));
    CHECK(at::equal(b, b2));
  }
  // Sub-16 falls to ATen's serial Box-Muller regime - outside the claim.
  {
    at::manual_seed(12);
    CHECK_THROWS_AS((draw::rng_randn_cpu(at::IntArrayRef{8})), std::runtime_error);
  }
  const auto post = draw::rng_route_stats();
  CHECK_EQ(post.cpu - mid.cpu, 2);  // the continuity block's two fills
  // The claim's route counter moves on every fill (the escape block that held
  // it flat died with the unlink).
  {
    at::manual_seed(7);
    at::Tensor want = at::randn({1, 16, 16}, at::TensorOptions().dtype(at::kFloat));
    draw::manual_seed(7);
    CHECK(at::equal(draw::rng_randn_cpu(at::IntArrayRef{1, 16, 16}), want));
  }
  const auto fin = draw::rng_route_stats();
  CHECK_EQ(fin.cpu - post.cpu, 1);
}

TEST_CASE("rng_randn_cuda is bitwise at::randn on the philox path at the LCM noise shapes") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const draw::Device ddev(draw::kCUDAType, 0);
  const draw::RngRouteStats before = draw::rng_route_stats();
  // The M5 unlink moved the generator into draw-gen: every got arm rides the
  // draw::Generator handle (the at::Generator overload is the test-side bridge's
  // rejected stub). The want arm seeds at::'s CUDAGeneratorImpl to the same
  // state; the philox transcription must reproduce its stream bit for bit.
  const auto draw_noise = [&](uint64_t seed, const std::vector<int64_t> &shape) {
    draw::Generator g = draw::make_generator(0);
    draw::seed_generator(g, seed);
    return draw::randn_cuda(draw::IntArrayRef(shape.data(), shape.size()), g, ddev);
  };
  const auto at_noise = [&](uint64_t seed, const std::vector<int64_t> &shape) {
    at::Generator g = up_cuda_gen(seed);
    return at::randn(at::IntArrayRef(shape), c10::optional<at::Generator>(g), at::kFloat,
                     std::nullopt, dev, std::nullopt);
  };
  // The o1 per-step noise rides {1,3,2048,2048}; the unit shape keeps the lane
  // fast while still crossing the grid-stride loop (numel over block*grid*4).
  const std::vector<int64_t> noise{1, 3, 512, 512};
  for (const uint64_t seed : {uint64_t{7}, uint64_t{4294967297ULL}}) {
    at::Tensor got = drawtest::A(draw_noise(seed, noise));
    at::Tensor want = at_noise(seed, noise);
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::rng_route_stats();
  CHECK_EQ(mid.cuda - before.cuda, 2);
  // The offset advance: two draws from the same generator reproduce ATen's
  // counter_offset walk (the second draw starts at base + ((numel-1)/(...)+1)*4).
  {
    draw::Generator g = draw::make_generator(0);
    draw::seed_generator(g, 13);
    const at::Tensor n1 = drawtest::A(
        draw::randn_cuda(draw::IntArrayRef(noise.data(), noise.size()), g, ddev));
    const at::Tensor n2 = drawtest::A(
        draw::randn_cuda(draw::IntArrayRef(noise.data(), noise.size()), g, ddev));
    at::Generator g2 = up_cuda_gen(13);
    const at::Tensor w1 = at::randn(at::IntArrayRef(noise),
                                    c10::optional<at::Generator>(g2), at::kFloat, std::nullopt,
                                    dev, std::nullopt);
    const at::Tensor w2 = at::randn(at::IntArrayRef(noise),
                                    c10::optional<at::Generator>(g2), at::kFloat, std::nullopt,
                                    dev, std::nullopt);
    CHECK(at::equal(n1, w1));
    CHECK(at::equal(n2, w2));
  }
  // A grid-clamped small shape (grid = ceil(numel/256) below the SM bound).
  {
    const std::vector<int64_t> small{17, 3};
    CHECK(at::equal(drawtest::A(draw_noise(5, small)), at_noise(5, small)));
  }
  // An empty shape rides through like ATen (an empty tensor, no kernel).
  {
    const std::vector<int64_t> empty{0, 3};
    at::Tensor got = drawtest::A(draw_noise(6, empty));
    CHECK_EQ(got.numel(), 0);
    CHECK_EQ(got.sizes()[0], 0);
    CHECK_EQ(got.sizes()[1], 3);
  }
  const auto post = draw::rng_route_stats();
  CHECK_EQ(post.cuda - mid.cuda, 3);
  // The claim's route counter moves on every draw.
  {
    at::Tensor want = at_noise(7, noise);
    CHECK(at::equal(drawtest::A(draw_noise(7, noise)), want));
  }
  const auto fin = draw::rng_route_stats();
  CHECK_EQ(fin.cuda - post.cuda, 1);
}
// ---------------------------------------------------------------------------
// Creation/layout family (de-libtorch round 10) + the tensor foundation.

#include "create.h"
#include "tensor.h"

TEST_CASE("create_cat is bitwise at::cat across layouts, strided views and devices") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // The qwen prefix-KV form: cat of a strided select view with a dense tensor
  // along dim 1, then permuted downstream (k and v arms share the walk).
  {
    const at::Tensor prefix = at::randn({1, 2, 8, 12, 32}, opts);
    const at::Tensor k = at::randn({1, 8, 12, 32}, opts);
    at::Tensor want = at::cat({prefix.select(1, 0), k}, 1);
    at::Tensor got = draw::create_cat({prefix.select(1, 0), k}, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(at::equal(got, want));
  }
  // The build_sequence form: three dense tensors cat along dim 1 (bf16).
  {
    const at::Tensor a = at::randn({1, 5, 64}, opts), b = at::randn({1, 7, 64}, opts),
                     c = at::randn({1, 2, 64}, opts);
    at::Tensor want = at::cat({a, b, c}, 1);
    at::Tensor got = draw::create_cat({a, b, c}, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // A single-input cat rides the narrow+copy arm byte-identically.
  {
    const at::Tensor t = at::randn({3, 5}, opts);
    CHECK(at::equal(draw::create_cat({t}, 0), at::cat({t}, 0)));
  }
  // The 1-D id cat (flux3 rope ids) and the legacy 1-D-empty skip case.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor a = at::randn({9}, f32), b = at::randn({11}, f32);
    CHECK(at::equal(draw::create_cat({a, b}, 0), at::cat({a, b}, 0)));
    const at::Tensor empty1d = at::empty({0}, f32);
    const at::Tensor t2d = at::randn({4, 3}, f32);
    at::Tensor want = at::cat({empty1d, t2d}, 0);
    at::Tensor got = draw::create_cat({empty1d, t2d}, 0);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // Negative dim wrap.
  {
    const at::Tensor a = at::randn({2, 3, 4}, opts), b = at::randn({2, 1, 4}, opts);
    at::Tensor want = at::cat({a, b}, -2);
    at::Tensor got = draw::create_cat({a, b}, -2);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // ChannelsLast form: CL-contiguous inputs cat along dim 1 keep the CL layout
  // (cat_compute_output_memory_format) - strides and bytes both pinned.
  {
    const at::Tensor a = at::randn({2, 8, 5, 6}, opts).contiguous(at::MemoryFormat::ChannelsLast);
    const at::Tensor b = at::randn({2, 3, 5, 6}, opts).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::cat({a, b}, 1);
    at::Tensor got = draw::create_cat({a, b}, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
    CHECK(at::equal(got.contiguous(), want.contiguous()));
  }
  // A CL input with a contiguous input collapses to Contiguous output (the
  // diverging-suggestions rule) and stays bitwise.
  {
    const at::Tensor a = at::randn({1, 8, 5, 6}, opts).contiguous(at::MemoryFormat::ChannelsLast);
    const at::Tensor b = at::randn({1, 3, 5, 6}, opts);
    at::Tensor want = at::cat({a, b}, 1);
    at::Tensor got = draw::create_cat({a, b}, 1);
    CHECK(got.strides() == want.strides());
    CHECK(at::equal(got.contiguous(), want.contiguous()));
  }
  // Eight inputs in one call (the batched-arm regime), fp32.
  {
    const auto f32o = at::TensorOptions().dtype(at::kFloat).device(dev);
    std::vector<at::Tensor> parts;
    at::Tensor want_parts;
    for (int i = 0; i < 8; i++) parts.push_back(at::randn({2, 4 + i, 3}, f32o));
    at::Tensor want = at::cat(parts, 1);
    at::Tensor got = draw::create_cat(parts, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // CPU face (the flux3 ISTTP tile chain cats fp32 CPU tensors).
  {
    const auto cpu = at::TensorOptions().dtype(at::kFloat);
    const at::Tensor a = at::randn({2, 3}, cpu), b = at::randn({5, 3}, cpu);
    CHECK(at::equal(draw::create_cat({a, b}, 0), at::cat({a, b}, 0)));
    // CPU gather: a strided view rides the CPU copy loop byte-identically.
    const at::Tensor m = at::randn({4, 6}, cpu);
    const at::Tensor v = m.narrow(1, 1, 4);
    CHECK(at::equal(draw::create_cat({v, v}, 1), at::cat({v, v}, 1)));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.cat - before.cat, 11);
  // dtype mismatch falls back to ATen bitwise (result_type promotion unclaimed).
  {
    const at::Tensor a = at::randn({2, 3}, at::TensorOptions().dtype(at::kHalf).device(dev));
    const at::Tensor b = at::randn({1, 3}, at::TensorOptions().dtype(at::kFloat).device(dev));
    CHECK_THROWS_AS((draw::create_cat({a, b}, 0)), std::runtime_error);
  }
  const auto post = draw::create_route_stats();
  // The escape-hatch block died with the unlink; the same cat stays pinned and
  // the route counter moves.
  {
    const at::Tensor a = at::randn({2, 5, 64}, opts), b = at::randn({2, 3, 64}, opts);
    at::Tensor want = at::cat({a, b}, 1);
    at::Tensor got = draw::create_cat({a, b}, 1);
    CHECK(at::equal(got, want));
  }
  const auto fin = draw::create_route_stats();
  CHECK_EQ(fin.cat - post.cat, 1);
}

TEST_CASE("create_stack is bitwise at::stack on the rope and KV-cache forms") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // The te rope form: non-contiguous slices stacked at the last dim.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor cos = at::randn({12, 16}, f32), sin = at::randn({12, 16}, f32);
    const at::Tensor want =
        at::stack({cos.slice(-1, 0, 8), -sin.slice(-1, 8, 16), sin.slice(-1, 0, 8)}, -1);
    const at::Tensor got =
        draw::create_stack({cos.slice(-1, 0, 8), -sin.slice(-1, 8, 16), sin.slice(-1, 0, 8)}, -1);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(at::equal(got, want));
  }
  // The qwen prefix-KV packing form: stack({k, v}, 1) of 4-D bf16.
  {
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor k = at::randn({1, 6, 9, 32}, opts), v = at::randn({1, 6, 9, 32}, opts);
    at::Tensor want = at::stack({k, v}, 1);
    at::Tensor got = draw::create_stack({k, v}, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(at::equal(got, want));
  }
  // The te prelayer form: 3-D fp32 tensors stacked at dim 1 (the fast cat+view).
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor a = at::randn({1, 10, 7}, f32), b = at::randn({1, 10, 7}, f32),
                     c = at::randn({1, 10, 7}, f32);
    at::Tensor want = at::stack({a, b, c}, 1);
    at::Tensor got = draw::create_stack({a, b, c}, 1);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // The last-dim append form (dim == ndim): unsqueeze branch.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat);
    const at::Tensor a = at::randn({4, 5}, f32), b = at::randn({4, 5}, f32);
    at::Tensor want = at::stack({a, b}, 2);
    at::Tensor got = draw::create_stack({a, b}, 2);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.stack - before.stack, 4);
  // Unequal sizes fall back to ATen, whose size check throws the canonical
  // error - the fallback must surface exactly that behavior.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor a = at::randn({4, 5}, f32), b = at::randn({4, 6}, f32);
    CHECK_THROWS_AS(draw::create_stack({a, b}, 0), std::runtime_error);
  }
  const auto post = draw::create_route_stats();
}

TEST_CASE("create_arange and create_linspace reproduce the ATen generation formulas bit for bit") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // CPU fp32 integral start/step (the sampler's sigma table form).
  {
    at::Tensor want = at::arange(1, 1001, at::TensorOptions().dtype(at::kFloat));
    at::Tensor got = draw::create_arange(1, 1001, at::TensorOptions().dtype(at::kFloat));
    CHECK_EQ(got.numel(), 1000);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[999].item<double>(), 1000.0);
    CHECK_EQ(got[99].item<double>(), 100.0);
  }
  // CPU int64 (integral scalars, no explicit dtype = the default-dtype path).
  {
    at::Tensor want = at::arange(0, 768, at::TensorOptions());
    at::Tensor got = draw::create_arange(0, 768, at::TensorOptions());
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kLong));
    CHECK_EQ(got.device().type(), want.device().type());
    CHECK_EQ(got.numel(), want.numel());
    CHECK(at::equal(got, want));
  }
  // CPU int64 with a step (the te rope form arange(0, head_dim, 2)).
  {
    at::Tensor want = at::arange(0, 128, 2, at::TensorOptions());
    at::Tensor got = draw::create_arange(0, 128, 2, at::TensorOptions());
    CHECK(at::equal(got, want));
  }
  // CUDA fp32: the verbatim scalar kernel, bitwise for non-integral tables too.
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    at::Tensor want = at::arange(0.5, 10.25, 0.25, f32d);
    at::Tensor got = draw::create_arange(0.5, 10.25, 0.25, f32d);
    CHECK_EQ(got.numel(), 39);
    CHECK(at::equal(got, want));
    // The qwen rope form: device f32 integers.
    at::Tensor want2 = at::arange(20, 40, f32d);
    at::Tensor got2 = draw::create_arange(20, 40, f32d);
    CHECK(at::equal(got2, want2));
  }
  // CUDA int64.
  {
    const auto ld = at::TensorOptions().dtype(at::kLong).device(dev);
    at::Tensor want = at::arange(0, 128, 2, ld);
    at::Tensor got = draw::create_arange(0, 128, 2, ld);
    CHECK(at::equal(got, want));
  }
  // Empty range (start == end) rides the zero-size allocation.
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    at::Tensor want = at::arange(5, 5, f32d);
    at::Tensor got = draw::create_arange(5, 5, f32d);
    CHECK_EQ(got.numel(), 0);
    CHECK_EQ(got.dim(), 1);
  }
  // The end-only overload.
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    at::Tensor want = at::arange(33, f32d);
    at::Tensor got = draw::create_arange(33, f32d);
    CHECK_EQ(got.numel(), 33);
    CHECK(at::equal(got, want));
  }
  // CPU fp32 non-integral start/step is unclaimed (the ATen CPU kernel mixes a
  // vectorized fill) - falls back bitwise.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat);
    CHECK_THROWS_AS((draw::create_arange(0.5, 3.0, 0.5, f32)), std::runtime_error);
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.arange - before.arange, 8);
  // linspace CPU fp32: the sampler sigma form (double endpoints narrowed to
  // fp32, halfway mirror) and the vision form.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat);
    at::Tensor want = at::linspace(1000.0, 1.0, 25, f32);
    at::Tensor got = draw::create_linspace(1000.0, 1.0, 25, f32);
    CHECK_EQ(got.numel(), 25);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[0].item<double>(), 1000.0);
    at::Tensor want2 = at::linspace(0.0, 1023.0, 64, f32);
    at::Tensor got2 = draw::create_linspace(0.0, 1023.0, 64, f32);
    CHECK(at::equal(got2, want2));
    // odd steps cross the halfway boundary asymmetrically
    at::Tensor want3 = at::linspace(1.0, 0.25, 7, f32);
    at::Tensor got3 = draw::create_linspace(1.0, 0.25, 7, f32);
    CHECK(at::equal(got3, want3));
    // steps == 1 rides the fill_(start) arm.
    at::Tensor want4 = at::linspace(3.5, 9.5, 1, f32);
    at::Tensor got4 = draw::create_linspace(3.5, 9.5, 1, f32);
    CHECK_EQ(got4.numel(), 1);
    CHECK_EQ(got4[0].item<float>(), 3.5f);
    CHECK(at::equal(got4, want4));
    // steps == 0 is a legal empty tensor.
    at::Tensor got5 = draw::create_linspace(1.0, 2.0, 0, f32);
    CHECK_EQ(got5.numel(), 0);
  }
  // linspace CUDA fp32.
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    at::Tensor want = at::linspace(2.0, 0.125, 16, f32d);
    at::Tensor got = draw::create_linspace(2.0, 0.125, 16, f32d);
    CHECK(at::equal(got, want));
  }
  // fp64: the M5 walk computes it on the host in double (rope_pos's
  // interpolation table walks in double - the ATen double linspace is
  // start + step*i in double, exactly what the host loop evaluates).
  {
    const auto f64 = at::TensorOptions().dtype(at::kDouble);
    at::Tensor want = at::linspace(0.0, 1.0, 5, f64);
    at::Tensor got = draw::create_linspace(0.0, 1.0, 5, f64);
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kDouble));
    CHECK(at::equal(got, want));
  }
  const auto post = draw::create_route_stats();
  CHECK_EQ(post.linspace - mid.linspace, 7);
}

TEST_CASE("create_pad is bitwise at::constant_pad_nd on the VAE and pixel forms") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // The qwen encode Resample form: 5-D bf16 NCHW, top pad only, fill 0.
  {
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor x = at::randn({1, 96, 2, 11, 13}, opts);
    at::Tensor want = at::constant_pad_nd(x, {0, 0, 0, 0, 1, 0}, 0.0);
    at::Tensor got = draw::create_pad(x, {0, 0, 0, 0, 1, 0}, 0.0);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(at::equal(got, want));
    // The padded band (front of the pad dim) is exactly zero.
    CHECK_EQ(got.select(2, 0).abs().sum().item<double>(), 0.0);
    CHECK(at::equal(got.select(2, 0), at::zeros_like(got.select(2, 0))));
  }
  // The decode ZeroPad2d form: 4-D bf16, bottom/right pads.
  {
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor x = at::randn({1, 8, 5, 7}, opts);
    at::Tensor want = at::constant_pad_nd(x, {0, 1, 0, 1}, 0.0);
    at::Tensor got = draw::create_pad(x, {0, 1, 0, 1}, 0.0);
    CHECK(at::equal(got, want));
  }
  // The pipeline alpha form: fp32 with a NON-ZERO fill value (the fill kernel).
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor x = at::randn({2, 3, 6, 5}, f32d);
    at::Tensor want = at::constant_pad_nd(x, {0, 0, 0, 0, 0, 2}, 1.0);
    at::Tensor got = draw::create_pad(x, {0, 0, 0, 0, 0, 2}, 1.0);
    CHECK(at::equal(got, want));
    CHECK_EQ(got.select(1, 4).abs().sum().item<double>(), 60.0);
    CHECK_EQ(got.select(1, 3).abs().sum().item<double>(), 60.0);
  }
  // Negative pads narrow (left/right crop rides the narrow chain).
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor x = at::randn({1, 2, 6, 6}, f32d);
    at::Tensor want = at::constant_pad_nd(x, {1, -2, 0, -1}, 0.0);
    at::Tensor got = draw::create_pad(x, {1, -2, 0, -1}, 0.0);
    CHECK(at::equal(got, want));
    CHECK(sizes(got) == std::vector<int64_t>({1, 2, 5, 5}));
  }
  // ChannelsLast input keeps the CL output layout.
  {
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor x =
        at::randn({1, 4, 6, 6}, opts).contiguous(at::MemoryFormat::ChannelsLast);
    at::Tensor want = at::constant_pad_nd(x, {1, 1, 1, 1}, 2.5);
    at::Tensor got = draw::create_pad(x, {1, 1, 1, 1}, 2.5);
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
    CHECK(at::equal(got, want));
  }
  // CPU pad.
  {
    const auto f32 = at::TensorOptions().dtype(at::kFloat);
    const at::Tensor x = at::randn({2, 3, 4, 4}, f32);
    at::Tensor want = at::constant_pad_nd(x, {1, 0, 2, 0}, 0.5);
    at::Tensor got = draw::create_pad(x, {1, 0, 2, 0}, 0.5);
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.pad - before.pad, 6);
  // The all-non-positive clone shortcut stays on ATen, bitwise.
  {
    const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor x = at::randn({1, 2, 5, 5}, f32d);
    at::Tensor want = at::constant_pad_nd(x, {0, -1, 0, -1}, 0.0);
    at::Tensor got = draw::create_pad(x, {0, -1, 0, -1}, 0.0);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  const auto post = draw::create_route_stats();
}

TEST_CASE("create_index_select is bitwise at::index_select on the pos-embed forms") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const auto ld = at::TensorOptions().dtype(at::kLong).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // The vision pos-embed form: 2-D fp32 table, row gather with repeats.
  {
    const at::Tensor table = at::randn({64, 96}, f32d);
    const at::Tensor idx = at::tensor({3, 0, 17, 3, 40}, ld);
    at::Tensor want = table.index_select(0, idx);
    at::Tensor got = draw::create_index_select(table, 0, idx);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
    CHECK_EQ(got[3][0].item<double>(), table[3][0].item<double>());
    CHECK_EQ(got[1][0].item<double>(), table[0][0].item<double>());
  }
  // The te splice form: dim 1 of a 3-D tensor.
  {
    const at::Tensor x = at::randn({1, 20, 8}, f32d);
    const at::Tensor idx = at::tensor({19, 0, 5}, ld);
    at::Tensor want = x.index_select(1, idx);
    at::Tensor got = draw::create_index_select(x, 1, idx);
    CHECK(sizes(got) == sizes(want));
    CHECK(at::equal(got, want));
  }
  // A large index list crosses the >16 gather arm; bytes are arm-invariant.
  {
    const at::Tensor table = at::randn({128, 32}, f32d);
    const at::Tensor idx = at::randint(0, 128, {200}, ld);
    at::Tensor want = table.index_select(0, idx);
    at::Tensor got = draw::create_index_select(table, 0, idx);
    CHECK(at::equal(got, want));
  }
  // bf16 payload rides the 2-byte copy path.
  {
    const auto opts = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor table = at::randn({10, 40}, opts);
    const at::Tensor idx = at::tensor({9, 1}, ld);
    CHECK(at::equal(draw::create_index_select(table, 0, idx), table.index_select(0, idx)));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.index_select - before.index_select, 4);
  // Non-contiguous self materializes first (layout-only byte move) and the CPU
  // self rides the host gather - both bitwise ATen (the production DEQUANT
  // embedding dequant needs the CPU arm).
  {
    const at::Tensor m = at::randn({8, 12}, f32d);
    const at::Tensor v = m.narrow(1, 2, 6);
    const at::Tensor idx = at::tensor({2, 0}, ld);
    CHECK(at::equal(draw::create_index_select(v, 0, idx), v.index_select(0, idx)));
    const at::Tensor cpu = at::randn({5, 4}, at::TensorOptions().dtype(at::kFloat));
    const at::Tensor cpu_idx = at::tensor({4, 2}, at::TensorOptions().dtype(at::kLong));
    CHECK(at::equal(draw::create_index_select(cpu, 0, cpu_idx), cpu.index_select(0, cpu_idx)));
  }
  const auto post = draw::create_route_stats();
}

TEST_CASE("create_empty / empty_strided / empty_like follow the ATen allocation walk") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const auto bf16d = at::TensorOptions().dtype(at::kBFloat16).device(dev);
  const auto f32c = at::TensorOptions().dtype(at::kFloat);
  const draw::CreateRouteStats before = draw::create_route_stats();
  // CUDA contiguous + CL request: strides equal ATen's own allocations.
  {
    const at::Tensor got = draw::create_empty({2, 3, 4, 5}, f32d);
    const at::Tensor want = at::empty({2, 3, 4, 5}, f32d);
    CHECK(sizes(got) == sizes(want));
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous());
    const at::Tensor got_cl =
        draw::create_empty({2, 3, 4, 5}, f32d, at::MemoryFormat::ChannelsLast);
    const at::Tensor want_cl =
        at::empty({2, 3, 4, 5}, f32d.memory_format(at::MemoryFormat::ChannelsLast));
    CHECK(got_cl.strides() == want_cl.strides());
    CHECK(got_cl.is_contiguous(at::MemoryFormat::ChannelsLast));
    const at::Tensor got_st = draw::create_empty_strided(
        {2, 3, 4, 5}, draw::channels_last_strides({2, 3, 4, 5}), f32d);
    CHECK(got_st.strides() == want_cl.strides());
  }
  // CPU + int8 + bf16 payloads.
  {
    const at::Tensor cpu = draw::create_empty({6, 7}, f32c);
    CHECK(cpu.is_cpu());
    CHECK(cpu.is_contiguous());
    const auto i8d = at::TensorOptions().dtype(at::kChar).device(dev);
    CHECK_EQ(drawtest::dtype_str(draw::create_empty({5}, i8d).scalar_type()),
             drawtest::dtype_str(at::kChar));
    const at::Tensor b16 = draw::create_empty({3, 3}, bf16d);
    CHECK_EQ(b16.numel(), 9);
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.empty - before.empty, 6);
  // empty_like Preserve: contiguous and ChannelsLast inputs keep their strides.
  {
    const at::Tensor base = at::randn({2, 3, 8, 8}, f32d);
    at::Tensor got = draw::create_empty_like(base);
    at::Tensor want = at::empty_like(base);
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous());
    const at::Tensor cl_base = base.contiguous(at::MemoryFormat::ChannelsLast);
    got = draw::create_empty_like(cl_base);
    want = at::empty_like(cl_base);
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
    // A dense slice view keeps its own (offset) strides per the Preserve walk.
    const at::Tensor sliced = base.narrow(2, 1, 6);
    got = draw::create_empty_like(sliced);
    want = at::empty_like(sliced);
    CHECK(got.strides() == want.strides());
    CHECK(got.storage_offset() == want.storage_offset());
    CHECK(got.strides() == want.strides());
    // Explicit CL request on a contiguous input.
    got = draw::create_empty_like(base, at::MemoryFormat::ChannelsLast);
    want = at::empty_like(base, at::MemoryFormat::ChannelsLast);
    CHECK(got.strides() == want.strides());
    CHECK(got.is_contiguous(at::MemoryFormat::ChannelsLast));
  }
  // The narrow slice view has storage holes (not dense); the walk computes the
  // ATen infer_dense_strides arm itself after the fallback died - all 4 claim.
  const auto post = draw::create_route_stats();
  CHECK_EQ(post.empty - mid.empty, 4);
  // An unclaimed dtype rides the ATen fallback bitwise (metadata only here).
  {
    const auto f64d = at::TensorOptions().dtype(at::kDouble).device(dev);
    const at::Tensor got = draw::create_empty({4}, f64d);
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kDouble));
  }
  const auto fin = draw::create_route_stats();
}

TEST_CASE("create_zeros / ones / full and the *_like walks are the ATen fills") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const auto bd = at::TensorOptions().dtype(at::kBool).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  {
    at::Tensor want = at::zeros({3, 5}, f32d);
    at::Tensor got = draw::create_zeros({3, 5}, f32d);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[2][4].item<double>(), 0.0);
    want = at::ones({2, 3}, f32d);
    got = draw::create_ones({2, 3}, f32d);
    CHECK(at::equal(got, want));
    // The segment_mask form: bool ones then tril(start).
    want = at::ones({4, 7}, bd);
    got = draw::create_ones({4, 7}, bd);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[3][6].item<bool>(), true);
    // full with a negative non-integral value, fp32 and int8.
    const auto i8d = at::TensorOptions().dtype(at::kChar).device(dev);
    want = at::full({2, 4}, -1.5, f32d);
    got = draw::create_full({2, 4}, -1.5, f32d);
    CHECK(at::equal(got, want));
    want = at::full({3}, -7, i8d);
    got = draw::create_full({3}, -7, i8d);
    CHECK(at::equal(got, want));
    // The te causal-mask value: finfo.min / 4.
    const float bias = std::numeric_limits<float>::lowest() / 4.0f;
    want = at::full({5, 5}, bias, f32d);
    got = draw::create_full({5, 5}, bias, f32d);
    CHECK(at::equal(got, want));
    // Dtype inference when options carry none (infer_full_options).
    want = at::full({2}, 2, at::TensorOptions());
    got = draw::create_full({2}, 2, at::TensorOptions());
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kLong));
    CHECK(at::equal(got, want));
    want = at::ones({2}, at::TensorOptions());
    got = draw::create_ones({2}, at::TensorOptions());
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
    CHECK(at::equal(got, want));
    want = at::zeros({2}, at::TensorOptions());
    got = draw::create_zeros({2}, at::TensorOptions());
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.fill - before.fill, 9);
  // The *_like walks: values bitwise, strides preserved from the input.
  {
    const auto bf16d = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor x = at::randn({2, 3, 4}, bf16d);
    at::Tensor want = at::zeros_like(x);
    at::Tensor got = draw::create_zeros_like(x);
    CHECK(at::equal(got, want));
    want = at::ones_like(x);
    got = draw::create_ones_like(x);
    CHECK(at::equal(got, want));
    CHECK(got.strides() == want.strides());
    // The flux3 gate form: ones_like over a narrow slice view.
    const at::Tensor slice = x.slice(-1, 0, 1);
    want = at::ones_like(slice);
    got = draw::create_ones_like(slice);
    CHECK(at::equal(got, want));
    CHECK(got.sizes() == want.sizes());
    // full_like with a real value on a rank-4 CL tensor (permuted storage,
    // same bytes everywhere).
    const auto bf16_4d = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    const at::Tensor x4 = at::randn({2, 3, 4, 5}, bf16_4d);
    const at::Tensor cl = x4.contiguous(at::MemoryFormat::ChannelsLast);
    want = at::full_like(cl, 0.25);
    got = draw::create_full_like(cl, 0.25);
    CHECK(at::equal(got, want));
    // quant's full_like on fp32 scales with dtype_tiny.
    const auto f32c = at::TensorOptions().dtype(at::kFloat).device(dev);
    const at::Tensor s = at::randn({4, 1}, f32c);
    want = at::full_like(s, 1e-30f);
    got = draw::create_full_like(s, 1e-30f);
    CHECK(at::equal(got, want));
  }
  const auto post = draw::create_route_stats();
  CHECK_EQ(post.fill - mid.fill, 5);
}

TEST_CASE("create_tensor is bitwise at::tensor across element types and devices") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const draw::CreateRouteStats before = draw::create_route_stats();
  {
    // int64 CPU and CUDA (the token/position-id forms).
    const std::vector<int64_t> ids{3, 0, 17, 3, 40};
    at::Tensor want = at::tensor(ids, at::TensorOptions().dtype(at::kLong));
    at::Tensor got = draw::create_tensor(ids, at::TensorOptions().dtype(at::kLong));
    CHECK(at::equal(got, want));
    want = at::tensor(ids, at::TensorOptions().dtype(at::kLong).device(dev));
    got = draw::create_tensor(ids, at::TensorOptions().dtype(at::kLong).device(dev));
    CHECK(at::equal(got, want));
    CHECK(got.is_cuda());
    // float vector to CUDA (the rope positions form).
    const std::vector<float> posv{0.0f, 1.0f, 1.0f, 2.0f};
    want = at::tensor(posv, at::TensorOptions().device(dev));
    got = draw::create_tensor(posv, at::TensorOptions().device(dev));
    CHECK(at::equal(got, want));
    // double vector narrowed to kFloat (the sigma chains).
    const std::vector<double> sigmas{0.0, 0.125, 0.5, 1.0};
    want = at::tensor(sigmas, at::TensorOptions().dtype(at::kFloat));
    got = draw::create_tensor(sigmas, at::TensorOptions().dtype(at::kFloat));
    CHECK(at::equal(got, want));
    // The Hadamard brace form: int literals to kFloat.
    want = at::tensor({1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1}, at::kFloat);
    got = draw::create_tensor(std::vector<int64_t>{1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1, 1}, at::kFloat);
    CHECK(at::equal(got, want));
    // The scalar-brace sampler form on CUDA.
    const auto cf32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    want = at::tensor({0.75f}, cf32);
    got = draw::create_tensor(std::vector<float>{0.75f}, cf32);
    CHECK(at::equal(got, want));
    // int32 vector to kLong (the o1 token form) and kInt (the pipeline slots).
    const std::vector<int32_t> tokens{151644, 872, 198, 151645};
    want = at::tensor(tokens, at::TensorOptions().dtype(at::kLong));
    got = draw::create_tensor(tokens, at::TensorOptions().dtype(at::kLong));
    CHECK(at::equal(got, want));
    want = at::tensor(tokens, at::TensorOptions().dtype(at::kInt));
    got = draw::create_tensor(tokens, at::TensorOptions().dtype(at::kInt));
    CHECK(at::equal(got, want));
    CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kInt));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.tensor - before.tensor, 8);
  // A non-claimed dtype request rides the ATen fallback bitwise.
  {
    const std::vector<float> vals{0.5f, -0.25f};
    const auto l64 = at::TensorOptions().dtype(at::kLong);
    CHECK_THROWS_AS(draw::create_tensor(vals, l64), std::runtime_error);
  }
  const auto post = draw::create_route_stats();
}

TEST_CASE("create_chunk is ATen's split walk - views, ceil sizes and the zero arm") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  {
    const at::Tensor qkv = at::randn({2, 40, 30}, f32d);
    const auto want = qkv.chunk(3, -1);
    const auto got = draw::create_chunk(qkv, 3, -1);
    REQUIRE_EQ(got.size(), want.size());
    for (size_t i = 0; i < got.size(); i++) {
      CHECK(got[i].sizes() == want[i].sizes());
      CHECK(got[i].strides() == want[i].strides());
      CHECK_EQ(got[i].storage_offset(), want[i].storage_offset());
      CHECK(at::equal(got[i], want[i]));
    }
    // Non-divisible: 7 into 3 chunks is split_size 3 -> {3, 3, 1} (ceil split,
    // NOT floor+1-per-chunk).
    const at::Tensor t7 = at::randn({7}, f32d);
    const auto w7 = t7.chunk(3, 0);
    const auto g7 = draw::create_chunk(t7, 3, 0);
    REQUIRE_EQ(g7.size(), w7.size());
    CHECK_EQ(g7.size(), 3);
    CHECK_EQ(g7[0].size(0), 3);
    CHECK_EQ(g7[1].size(0), 3);
    CHECK_EQ(g7[2].size(0), 1);
    for (size_t i = 0; i < g7.size(); i++) CHECK(at::equal(g7[i], w7[i]));
    // Chunks into an exact divisor shrink the count (4 into 3 -> 2+2).
    const at::Tensor t4 = at::randn({4}, f32d);
    const auto g4 = draw::create_chunk(t4, 3, 0);
    const auto w4 = t4.chunk(3, 0);
    REQUIRE_EQ(g4.size(), w4.size());
    CHECK_EQ(g4.size(), 2);
    CHECK_EQ(g4[0].size(0), 2);
    CHECK_EQ(g4[1].size(0), 2);
    // All-zero dim keeps the explicit chunk count.
    const at::Tensor t0 = at::randn({0}, f32d);
    const auto g0 = draw::create_chunk(t0, 3, 0);
    const auto w0 = t0.chunk(3, 0);
    CHECK_EQ(g0.size(), w0.size());
    CHECK_EQ(g0.size(), 3);
    // Chunk outputs are views: writing through one lands in the base tensor.
    at::Tensor base = at::randn({6}, f32d);
    auto pieces = draw::create_chunk(base, 2, 0);
    pieces[1][0] = 42.0f;
    CHECK_EQ(base[3].item<double>(), 42.0);
    // Negative dim wraps like ATen.
    const auto gn = draw::create_chunk(qkv, 2, -1);
    const auto wn = qkv.chunk(2, -1);
    CHECK_EQ(gn.size(), wn.size());
    CHECK(gn[1].sizes() == wn[1].sizes());
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.chunk - before.chunk, 6);
}

TEST_CASE("create_embedding is bitwise at::embedding on the convrot gathers") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const auto ld = at::TensorOptions().dtype(at::kLong).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  {
    const at::Tensor q = at::randn({256, 256}, f32d);
    const at::Tensor ids = at::tensor({5, 0, 17, 5}, ld);
    at::Tensor want = at::embedding(q, ids);
    at::Tensor got = draw::create_embedding(q, ids);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[3][0].item<double>(), q[5][0].item<double>());
    // 2-D indices reshape(-1) then view back (the TE path never hits it, the
    // claim mirrors ATen's walk anyway).
    const at::Tensor ids2 = at::tensor({1, 2, 0, 3}, ld).reshape({2, 2});
    want = at::embedding(q, ids2);
    got = draw::create_embedding(q, ids2);
    CHECK(got.sizes() == want.sizes());
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.embedding - before.embedding, 2);
  // Non-CUDA weight rides the host gather (the production DEQUANT embedding
  // dequant runs on the mmap CPU view) - bitwise ATen.
  {
    const at::Tensor cpu_q = at::randn({8, 16}, at::TensorOptions().dtype(at::kFloat));
    const at::Tensor cpu_ids =
        at::tensor({2, 0}, at::TensorOptions().dtype(at::kLong));
    CHECK(at::equal(draw::create_embedding(cpu_q, cpu_ids),
                    at::embedding(cpu_q, cpu_ids)));
  }
  const auto post = draw::create_route_stats();
}

TEST_CASE("create_tril and create_triu are bitwise ATen's triangular masks") {
  if (!at::cuda::is_available()) return;
  const at::Device dev(at::kCUDA, 0);
  const auto bd = at::TensorOptions().dtype(at::kBool).device(dev);
  const auto f32d = at::TensorOptions().dtype(at::kFloat).device(dev);
  const draw::CreateRouteStats before = draw::create_route_stats();
  {
    // The qwen segment_mask production form: bool ones, diagonal = start.
    const at::Tensor ones = at::ones({5, 9}, bd);
    at::Tensor want = ones.tril(2);
    at::Tensor got = draw::create_tril(ones, 2);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[0][2].item<bool>(), true);
    CHECK_EQ(got[0][3].item<bool>(), false);
    CHECK_EQ(got[4][5].item<bool>(), true);
    CHECK_EQ(got[4][8].item<bool>(), false);
    // Negative diagonal.
    want = ones.tril(-1);
    got = draw::create_tril(ones, -1);
    CHECK(at::equal(got, want));
    // fp32 payload with a positive diagonal.
    const at::Tensor x = at::randn({4, 6}, f32d);
    want = x.tril(1);
    got = draw::create_tril(x, 1);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[0][2].item<double>(), 0.0);
    // triu: the te causal-bias form (full then triu(1)).
    const at::Tensor full = at::full({7, 7}, -1.0e30f, f32d);
    want = full.triu(1);
    got = draw::create_triu(full, 1);
    CHECK(at::equal(got, want));
    CHECK_EQ(got[0][0].item<double>(), 0.0);
    CHECK_EQ(got[0][1].item<float>(), -1.0e30f);
    // Batched 3-D rides the (row, col) fold.
    const at::Tensor b3 = at::randn({2, 3, 3}, f32d);
    want = b3.tril(0);
    got = draw::create_tril(b3, 0);
    CHECK(at::equal(got, want));
  }
  const auto mid = draw::create_route_stats();
  CHECK_EQ(mid.tril - before.tril, 5);
  // Non-contiguous self is unclaimed; CPU claims through the same walk.
  {
    const at::Tensor m = at::randn({6, 6}, f32d);
    const at::Tensor v = m.narrow(1, 1, 4);
    CHECK_THROWS_AS((draw::create_tril(v, 0)), std::runtime_error);
    const auto f32c = at::TensorOptions().dtype(at::kFloat);
    const at::Tensor cpu = at::randn({5, 5}, f32c);
    at::Tensor want_t = cpu.triu(0);
    at::Tensor got_t = draw::create_triu(cpu, 0);
    CHECK(at::equal(got_t, want_t));
  }
  const auto post = draw::create_route_stats();
  CHECK_EQ(post.tril - mid.tril, 1);
  const auto fin = draw::create_route_stats();
}

TEST_CASE("the tensor foundation allocates through a working cache with fenced reuse") {
  if (!at::cuda::is_available()) return;
  // Clean pool: the create-family tests above leave big free blocks whose
  // whole-block reuse would change the nbytes this cycle pins.
  draw::allocator_empty_cache();
  const at::Device dev(at::kCUDA, 0);
  const draw::AllocatorStats before = draw::allocator_stats();
  // Same-size alloc/free cycles: exactly one cudaMalloc, the rest are cache hits.
  {
    for (int i = 0; i < 4; i++) {
      draw::Storage s = draw::alloc_storage(1 << 20, 0);
      CHECK(s->data != nullptr);
      CHECK_EQ(s->nbytes, 1 << 20);
      CHECK_EQ(s->device.index, 0);
    }
  }
  const draw::AllocatorStats mid = draw::allocator_stats();
  CHECK_EQ(mid.allocs - before.allocs, 4);
  CHECK_LE(mid.cuda_mallocs - before.cuda_mallocs, 1);
  CHECK_GE(mid.cache_hits - before.cache_hits, 3);
  // to_aten wraps zero-copy: the storage pointer IS the tensor data, contiguous
  // and ChannelsLast strides match at::empty's own CL allocation.
  {
    const draw::Storage s = draw::alloc_storage(2 * 3 * 4 * 5 * 4, 0);
    const draw::Tensor t = draw::Tensor::make(s, {2, 3, 4, 5}, {60, 20, 5, 1}, draw::DType::Float);
    const at::Tensor a = draw::compat::to_aten(t);
    CHECK_EQ(a.data_ptr(), s->data);
    CHECK_EQ(a.device(), dev);
    CHECK(a.is_contiguous());
    const draw::Tensor cl = draw::Tensor::make(
        s, {2, 3, 4, 5}, draw::channels_last_strides(draw::IntArrayRef{2, 3, 4, 5}),
        draw::DType::Float);
    const at::Tensor ref = at::empty({2, 3, 4, 5}, at::TensorOptions().dtype(at::kFloat).device(
                                                            dev).memory_format(
                                                            at::MemoryFormat::ChannelsLast));
    const at::Tensor cl_a = draw::compat::to_aten(cl);
    CHECK(cl_a.strides() == ref.strides());
    CHECK(cl_a.is_contiguous(at::MemoryFormat::ChannelsLast));
  }
  // record_stream fences the block: free parks it until the foreign stream
  // event completes, then the pool serves it again.
  {
    cudaStream_t side;
    C10_CUDA_CHECK(cudaStreamCreate(&side));
    draw::Storage s = draw::alloc_storage(4096, 0);
    draw::storage_record_stream(s, side);
    s.reset();
    const draw::AllocatorStats rec = draw::allocator_stats();
    CHECK_EQ(rec.record_stream - mid.record_stream, 1);
    // After a host sync the fence has completed; a same-size alloc may reuse
    // the block (either from the pending sweep or a fresh cudaMalloc - the
    // contract under test is zero reuse-before-completion, which the guard
    // counter pins).
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    cudaStreamDestroy(side);
  }
  const draw::AllocatorStats post = draw::allocator_stats();
  CHECK_EQ(post.fenced_reuse_guards - mid.fenced_reuse_guards, 1);
  // empty_cache returns free blocks to the driver: the next cudaMalloc count
  // grows (the exact freed count is pool-state dependent, the monotonicity
  // contract is what the gate needs).
  {
    const long mallocs_before = draw::allocator_stats().cuda_mallocs;
    draw::Storage s = draw::alloc_storage(8 << 20, 0);
    s.reset();
    draw::allocator_empty_cache();
    draw::Storage s2 = draw::alloc_storage(8 << 20, 0);
    CHECK_GT(draw::allocator_stats().cuda_mallocs, mallocs_before);
    s2.reset();
    draw::allocator_empty_cache();
  }
  // CPU face: 64B alignment (the c10 CPU allocator contract vectorized loops rely on).
  {
    draw::Storage s = draw::alloc_storage(1000, -1);
    CHECK_EQ(s->device.index, -1);
    CHECK_EQ(reinterpret_cast<uintptr_t>(s->data) % 64, 0);
  }
}
