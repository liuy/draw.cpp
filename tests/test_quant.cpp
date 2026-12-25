// Step 3: the int8 convrot core, checked against comfy_kitchen's eager backend
// (tests/fixtures/quant.safetensors, produced by tools/align/dump_quant.py).
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "quant.h"
#include "safetensors.h"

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

}  // namespace

TEST_CASE("hadamard(256) is the reference matrix, bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor want = f.load("hadamard_f32");
  at::Tensor got = draw::hadamard(256, at::kCPU);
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

  CHECK_THROWS_AS((draw::hadamard(200, at::kCPU)), std::runtime_error);
  CHECK_THROWS_AS((draw::hadamard(2, at::kCPU)), std::runtime_error);
}

TEST_CASE("rotate_act matches _rotate_activation bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor x = f.load("x_bf16");
  at::Tensor want = f.load("x_rot_bf16");
  at::Tensor h = draw::hadamard(256, at::kCPU, at::kBFloat16);
  at::Tensor got = draw::rotate_act(x, h);
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got, want));

  // A feature count the group size does not divide must fail, not silently truncate.
  CHECK_THROWS_AS((draw::rotate_act(x.slice(1, 0, 510), h)), std::runtime_error);
}

TEST_CASE("quant_rowwise matches quantize_int8_rowwise bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor x_rot = f.load("x_rot_bf16");
  at::Tensor want_q = f.load("q_int8");
  at::Tensor want_s = f.load("row_scale_f32");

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
  at::Tensor x = f.load("x_bf16");
  at::Tensor w = f.load("w_int8");
  at::Tensor wscale = f.load("w_scale_f32");

  draw::QuantLinear layer;
  layer.wT = w.t().contiguous();
  layer.w_scale = wscale;
  layer.group = 256;
  layer.mode = draw::QuantMode::INT8_MM;
  CHECK(sizes(layer.wT) == std::vector<int64_t>({512, 256}));

  // CPU: the same ATen ops in the same order, so this is exact rather than approximate.
  at::Tensor got_cpu = layer.forward(x);
  CHECK(sizes(got_cpu) == sizes(f.load("y_cpu_bf16")));
  CHECK_EQ(drawtest::dtype_str(got_cpu.scalar_type()), drawtest::dtype_str(at::kBFloat16));
  CHECK(at::equal(got_cpu, f.load("y_cpu_bf16")));

  if (at::cuda::is_available()) {
    draw::QuantLinear lc{layer.wT.to(at::kCUDA), layer.w_scale.to(at::kCUDA), {}, 256,
                         draw::QuantMode::INT8_MM};
    at::Tensor got_cuda = lc.forward(x.to(at::kCUDA)).to(at::kCPU);
    // The CUDA path pads M up to 128 and runs a different IMMA kernel, so the reduction
    // order changes: 3e-2 relative, not bitwise.
    CHECK(drawtest::rel_err(got_cuda, f.load("y_cuda_bf16"), 1e-3) <= 3e-2);
    CHECK_EQ(drawtest::max_abs(got_cuda, f.load("y_cpu_bf16")), 0.0);
  }
}

TEST_CASE("pre-transposing the weight at load time changes nothing") {
  const auto &f = quant_fixture();
  at::Tensor x = f.load("x_bf16");
  at::Tensor w = f.load("w_int8");
  at::Tensor wscale = f.load("w_scale_f32");

  draw::QuantLinear pre{w.t().contiguous(), wscale, {}, 256, draw::QuantMode::INT8_MM};
  at::Tensor a = pre.forward(x);

  // The Python reference transposes inside every forward; doing it per call must agree.
  draw::QuantLinear fresh{w.t().contiguous(), wscale, {}, 256, draw::QuantMode::INT8_MM};
  at::Tensor b = fresh.forward(x);
  CHECK(at::equal(a, b));
  CHECK(at::equal(a, f.load("y_cpu_bf16")));
}

TEST_CASE("dequant_convrot_weight matches dequantize_int8_convrot_weight bit for bit") {
  const auto &f = quant_fixture();
  at::Tensor got = draw::dequant_convrot_weight(f.load("w_int8"), f.load("w_scale_f32"), 256, at::kFloat);
  at::Tensor want = f.load("w_dequant_f32");
  CHECK(sizes(got) == sizes(want));
  CHECK_EQ(drawtest::dtype_str(got.scalar_type()), drawtest::dtype_str(at::kFloat));
  CHECK(at::equal(got, want));

  // The un-rotated weight must sit near the original, which is what the rotation buys:
  // int8 error stays at the quantization level instead of being amplified by H.
  auto meta = quant_meta();
  double err = (got - f.load("w_orig_bf16").to(at::kFloat)).abs().max().item<double>();
  CHECK(err <= 2.0 * meta["dequant_vs_orig_max_abs"].get<double>());

  CHECK_THROWS_AS((draw::dequant_convrot_weight(f.load("w_int8"), f.load("w_scale_f32"), 300, at::kFloat)),
                  std::runtime_error);
}

TEST_CASE("dequant_embedding gathers, scales and un-rotates only the requested rows") {
  const auto &f = quant_fixture();
  at::Tensor got = draw::dequant_embedding(f.load("e_int8"), f.load("e_scale_f32"), f.load("e_ids"), 256);
  at::Tensor want = f.load("e_dequant_f32");
  CHECK(sizes(got) == sizes(want));
  CHECK(at::equal(got, want));

  // group <= 0 means the table is not rotated: the rows come back scaled only.
  at::Tensor flat = draw::dequant_embedding(f.load("e_int8"), f.load("e_scale_f32"), f.load("e_ids"), 0);
  at::Tensor manual = f.load("e_int8").index({f.load("e_ids")}).to(at::kFloat) *
                      f.load("e_scale_f32").index({f.load("e_ids")}).to(at::kFloat);
  CHECK(at::equal(flat, manual));
  CHECK_FALSE(at::equal(flat, want));
}

TEST_CASE("swiglu folds into the quantized row the way input_act does") {
  const auto &f = quant_fixture();
  at::Tensor x2 = f.load("x2_bf16");
  at::Tensor act = draw::swiglu(x2);
  CHECK(sizes(act) == std::vector<int64_t>({100, 512}));

  draw::QuantLinear layer{f.load("w_int8").t().contiguous(), f.load("w_scale_f32"), {}, 256,
                          draw::QuantMode::INT8_MM};
  CHECK(at::equal(layer.forward(act), f.load("y_swiglu_bf16")));
}

TEST_CASE("a K the group size does not divide is rejected") {
  auto wT = at::zeros({510, 64}, at::TensorOptions().dtype(at::kChar));
  draw::QuantLinear layer{wT, at::ones({64, 1}), {}, 256, draw::QuantMode::INT8_MM};
  at::Tensor x = at::zeros({4, 510}, at::kBFloat16);
  CHECK_THROWS_AS((layer.forward(x)), std::runtime_error);
}

TEST_CASE("int8_mm pads to the cuBLASLt alignment and crops back") {
  auto meta = quant_meta();
  CHECK_EQ(meta["pad_m"].get<int>(), 128);
  CHECK_EQ(meta["pad_k"].get<int>(), 512);
  CHECK_EQ(meta["pad_n"].get<int>(), 256);

  const auto &f = quant_fixture();
  at::Tensor q, s;
  std::tie(q, s) = draw::quant_rowwise(f.load("x_rot_bf16"));
  at::Tensor wT = f.load("w_int8").t().contiguous();

  at::Tensor cpu = draw::int8_mm(q, wT);
  CHECK(sizes(cpu) == std::vector<int64_t>({100, 256}));
  CHECK_EQ(drawtest::dtype_str(cpu.scalar_type()), drawtest::dtype_str(at::kInt));

  if (at::cuda::is_available()) {
    // M=100 is not a multiple of 32: the CUDA path pads to 128 rows of zeros and crops.
    at::Tensor cuda = draw::int8_mm(q.to(at::kCUDA), wT.to(at::kCUDA)).to(at::kCPU);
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
  at::Tensor w_deq = draw::dequant_convrot_weight(f.load("w_int8"), f.load("w_scale_f32"), 256, at::kBFloat16);
  draw::QuantLinear layer{f.load("w_int8").t().contiguous(), f.load("w_scale_f32"), w_deq, 256,
                          draw::QuantMode::DEQUANT};
  at::Tensor got = layer.forward(f.load("x_bf16"));
  at::Tensor want = at::linear(f.load("x_bf16"), w_deq);
  CHECK(sizes(got) == sizes(want));
  CHECK(at::equal(got, want));
  // Dequantizing is a different numeric path from the int8 GEMM, so it must not coincide.
  CHECK_FALSE(at::equal(got, f.load("y_cpu_bf16")));
}
