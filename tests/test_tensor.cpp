// The fat Tensor's view-algebra semantics, pinned against ATen: every method the
// production call sites use is exercised on identical logical inputs and compared
// size/stride/element-wise against the ATen op's own result. A divergence here is
// the root cause class for every downstream bit-level gate - the views decide what
// the kernels see.
#include <cstdio>

#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "aten_compat.h"

using namespace drawtest;

namespace {

// Extraction anchor: the data-op cases below (factories, scalar ops, fill_)
// dispatch through the process backend, but nothing else in this suite
// references a backend_cuda symbol - without an anchor the linker skips the
// object, no static-init registration runs, and every backend-dependent case
// fails with "no backend registered". Taking the address (not calling - the
// stats surface null-derefs before the pool's lazy init) pulls backend_cuda.o
// into the closure; its static init registers the backend before main.
const void *const volatile g_backend_anchor =
    reinterpret_cast<const void *>(&draw::pool_allocated_bytes);

/** Element-level comparison of two views over the same logical values. */
void expect_same(const at::Tensor &mine, const at::Tensor &want, const std::string &what) {
  MESSAGE(what << ": mine " << mine.sizes() << "/" << mine.strides() << " want " << want.sizes()
               << "/" << want.strides());
  CHECK_EQ(mine.sizes().vec(), want.sizes().vec());
  CHECK_EQ(mine.strides().vec(), want.strides().vec());
  CHECK(mine.allclose(want));
}

}  // namespace

TEST_CASE("view matches ATen's stride computation on production shapes") {
  // The TE layer's packed views.
  {
    at::Tensor ref = at::arange(1 * 66 * 4096, at::kFloat);
    draw::Tensor t = D(ref);
    expect_same(A(t.view({1, 66, 32, 128})), ref.view({1, 66, 32, 128}), "te qkv view");
  }
  // The DiT packed-qkv chunk views (token stride 12288, non-contiguous input).
  {
    at::Tensor ref = at::arange(1 * 4146 * 12288, at::kFloat);
    draw::Tensor t = D(ref);
    draw::Tensor qkv = t.view({1, 4146, 3, 4096}).permute({0, 2, 1, 3});
    expect_same(A(qkv), ref.view({1, 4146, 3, 4096}).permute({0, 2, 1, 3}), "qkv permute");
    // chunk along the head dim of the packed layout.
    auto mine_parts = qkv.chunk(3, -1);
    auto want_parts = ref.view({1, 4146, 3, 4096}).permute({0, 2, 1, 3}).chunk(3, -1);
    for (int i = 0; i < 3; i++) {
      expect_same(A(mine_parts[static_cast<size_t>(i)]), want_parts[static_cast<size_t>(i)],
                  "qkv chunk " + std::to_string(i));
    }
  }
  // The rms_rope guard's strided q/k rows (token stride 12288 after transpose).
  {
    at::Tensor ref = at::arange(1 * 4096 * 12288, at::kFloat);
    draw::Tensor t = D(ref);
    draw::Tensor v = t.view({1, 4096, 3, 4096}).permute({0, 2, 1, 3})[0];
    expect_same(A(v), ref.view({1, 4096, 3, 4096}).permute({0, 2, 1, 3})[0], "q rows select");
    // A re-view across the non-compact batch dim is impossible for BOTH sides.
    REQUIRE_THROWS_AS((v.view({12288, 32, 128})), std::runtime_error);
    REQUIRE_THROWS_AS(ref.view({1, 4096, 3, 4096}).permute({0, 2, 1, 3})[0].view({12288, 32, 128}),
                      c10::Error);
  }
  // The split-half rope pair (last-dim 2x64 unflatten + diagonal).
  {
    at::Tensor ref = at::arange(1 * 8 * 128, at::kFloat);
    draw::Tensor t = D(ref);
    expect_same(A(t.view({8, 2, 64})), ref.view({8, 2, 64}), "split half view");
    expect_same(A(t.view({8, 2, 64})).diagonal(0, -2, -1), ref.view({8, 2, 64}).diagonal(0, -2, -1),
                "rope diagonal");
  }
  // Empty and 1-sized edge cases.
  {
    at::Tensor ref = at::arange(6, at::kFloat);
    draw::Tensor t = D(ref);
    expect_same(A(t.view({2, 3})), ref.view({2, 3}), "basic view");
    expect_same(A(t.view({3, -1})), ref.view({3, -1}), "-1 inference");
    expect_same(A(t.view({6})), ref.view({6}), "flatten view");
    expect_same(A(t.view({1, 6, 1})), ref.view({1, 6, 1}), "1-sized free dims");
    expect_same(A(t.view({2, 1, 3})), ref.view({2, 1, 3}), "1-sized inner");
    expect_same(A(t.view({1, 1, 2, 1, 3})), ref.view({1, 1, 2, 1, 3}), "many 1s");
    // ATen rejects these two; the draw view must throw the same way.
    REQUIRE_THROWS_AS((t.view({4, 2})), std::runtime_error);
    REQUIRE_THROWS_AS((t.view({3, 3})), std::runtime_error);
  }
  // A split across consecutive new dims of one old dim (the partial-consumption case).
  {
    at::Tensor ref = at::arange(12, at::kFloat).view({3, 4});
    draw::Tensor t = D(ref);
    expect_same(A(t.view({3, 2, 2})), ref.view({3, 2, 2}), "old-dim split 3x4 -> 3x2x2");
    expect_same(A(t.view({4, 3})), ref.view({4, 3}), "contiguous re-shape view");
  }
}

TEST_CASE("transpose/permute/movedim match ATen") {
  at::Tensor ref = at::arange(2 * 3 * 4, at::kFloat).view({2, 3, 4});
  draw::Tensor t = D(ref);
  expect_same(A(t.transpose(0, 2)), ref.transpose(0, 2), "transpose 0,2");
  expect_same(A(t.transpose(-1, -2)), ref.transpose(-1, -2), "negative transpose");
  expect_same(A(t.permute({1, 0, 2})), ref.permute({1, 0, 2}), "permute");
  expect_same(A(t.permute({2, 0, 1})), ref.permute({2, 0, 1}), "permute rotate");
  expect_same(A(t.movedim(1, 0)), ref.movedim(1, 0), "movedim 1->0");
  expect_same(A(t.movedim(-1, 0)), ref.movedim(-1, 0), "movedim last->0");
  expect_same(A(t.t()), ref.transpose(0, 1), "t on 2-D");
  REQUIRE_THROWS_AS((t.permute({1, 1, 0})), std::runtime_error);
}

TEST_CASE("slice/select/narrow/unsqueeze/squeeze match ATen") {
  at::Tensor ref = at::arange(2 * 5 * 7, at::kFloat).view({2, 5, 7});
  draw::Tensor t = D(ref);
  expect_same(A(t.slice(1, 1, 4)), ref.slice(1, 1, 4), "slice mid");
  expect_same(A(t.slice(1, 2)), ref.slice(1, 2), "slice to end");
  expect_same(A(t.slice(1, 0, 5, 2)), ref.slice(1, 0, 5, 2), "strided slice");
  expect_same(A(t.slice(1, 0, 5, 3)), ref.slice(1, 0, 5, 3), "strided slice 3");
  expect_same(A(t.slice(-1, -3)), ref.slice(-1, -3), "negative slice");
  expect_same(A(t.slice(1, 2, 2)), ref.slice(1, 2, 2), "empty slice");
  expect_same(A(t.select(0, 1)), ref.select(0, 1), "select");
  expect_same(A(t.select(-1, 3)), ref.select(-1, 3), "negative select");
  expect_same(A(t[1]), ref[1], "operator[]");
  expect_same(A(t.narrow(1, 1, 3)), ref.narrow(1, 1, 3), "narrow");
  expect_same(A(t.unsqueeze(0)), ref.unsqueeze(0), "unsqueeze front");
  expect_same(A(t.unsqueeze(-1)), ref.unsqueeze(-1), "unsqueeze back");
  expect_same(A(t.squeeze()), ref.squeeze(), "squeeze all");
  REQUIRE_THROWS_AS(t.select(0, 2), std::runtime_error);
  REQUIRE_THROWS_AS(t.narrow(0, 1, 5), std::runtime_error);
}

TEST_CASE("expand/flatten/unflatten/diagonal/chunk match ATen") {
  at::Tensor ref = at::arange(2 * 1 * 6, at::kFloat).view({2, 1, 6});
  draw::Tensor t = D(ref);
  expect_same(A(t.expand({2, 5, 6})), ref.expand({2, 5, 6}), "expand middle");
  expect_same(A(t.expand({3, 2, 1, 6})), ref.expand({3, 2, 1, 6}), "expand prepend");
  expect_same(A(t.expand({-1, 4, 6})), ref.expand({-1, 4, 6}), "expand keep");
  expect_same(A(t.flatten(1)), ref.flatten(1), "flatten from 1");
  expect_same(A(t.flatten(0, -1)), ref.flatten(0, -1), "flatten all");
  expect_same(A(t.unflatten(2, {2, 3})), ref.unflatten(2, {2, 3}), "unflatten");
  auto mine = t.chunk(2, 2);
  auto want = ref.chunk(2, 2);
  for (int i = 0; i < 2; i++) {
    expect_same(A(mine[static_cast<size_t>(i)]), want[static_cast<size_t>(i)], "chunk 2");
  }
  auto mine3 = t.reshape({2, 6}).chunk(4, 0);
  auto want3 = ref.reshape({2, 6}).chunk(4, 0);
  REQUIRE_EQ(mine3.size(), want3.size());
  for (size_t i = 0; i < mine3.size(); i++) {
    expect_same(A(mine3[i]), want3[i], "uneven chunk");
  }
  // expand's size check
  REQUIRE_THROWS_AS((t.expand({3, 2, 6})), std::runtime_error);
}

TEST_CASE("reshape materializes exactly like ATen when a view is impossible") {
  at::Tensor ref = at::arange(2 * 3 * 4, at::kFloat).view({2, 3, 4}).transpose(0, 1);
  draw::Tensor t = D(ref);
  const at::Tensor mine = A(t.reshape({3, 8}));
  const at::Tensor want = ref.reshape({3, 8});
  expect_same(mine, want, "reshape of transpose");
  // ATen's reshape of a non-viewable transpose returns a CONTIGUOUS tensor.
  CHECK(mine.is_contiguous());
}

TEST_CASE("contiguous/is_contiguous agree with ATen's memory-format logic") {
  at::Tensor nchw = at::arange(2 * 3 * 4 * 5, at::kFloat).view({2, 3, 4, 5});
  at::Tensor cl = nchw.contiguous(at::MemoryFormat::ChannelsLast);
  draw::Tensor t = D(cl);
  CHECK(t.is_contiguous(draw::MemoryFormat::ChannelsLast) ==
        cl.is_contiguous(at::MemoryFormat::ChannelsLast));
  CHECK(t.is_contiguous(draw::MemoryFormat::Contiguous) ==
        cl.is_contiguous(at::MemoryFormat::Contiguous));
  draw::Tensor n = D(nchw);
  CHECK(n.is_contiguous());
  CHECK(!n.is_contiguous(draw::MemoryFormat::ChannelsLast));
  CHECK(A(n.contiguous()).is_contiguous());
  CHECK(A(n.contiguous(draw::MemoryFormat::ChannelsLast)).is_contiguous(at::MemoryFormat::ChannelsLast));
  // The permuted view is neither contiguous form.
  draw::Tensor p = D(nchw.permute({0, 2, 3, 1}));
  CHECK(!p.is_contiguous());
  CHECK(!p.is_contiguous(draw::MemoryFormat::ChannelsLast));
}

TEST_CASE("item/copy_/fill_ write and read through views") {
  at::Tensor ref = at::zeros({3, 4}, at::kFloat);
  draw::Tensor t = D(ref);
  t.select(0, 1).fill_(7.0);
  t.slice(1, 2, 4).copy_(D(at::ones({3, 2}, at::kFloat)));
  at::Tensor want = at::zeros({3, 4}, at::kFloat);
  want.select(0, 1).fill_(7.0);
  want.slice(1, 2, 4).copy_(at::ones({3, 2}, at::kFloat));
  CHECK(at::equal(A(t), want));
  CHECK_EQ(t[2][3].item<double>(), want[2][3].item<double>());
}

TEST_CASE("scalar ops keep the operand kinds the call sites rely on") {
  // The sampler's scalar folds: these route to ATen's scalar paths, whose rounding
  // the sigma tables pin.
  at::Tensor ref = at::tensor({1.0f, 2.0f, 4.0f}, at::kFloat);
  draw::Tensor t = D(ref);
  CHECK(at::equal(A(t + 1.0), ref + 1.0));
  CHECK(at::equal(A(t * 0.5), ref * 0.5));
  CHECK(at::equal(A(t / 2.0), ref / 2.0));
  CHECK(at::equal(A(1.0 / t), 1.0 / ref));
  CHECK(at::equal(A(2.0 - t), 2.0 - ref));
  CHECK(at::equal(A(-t), -ref));
  auto in_place = t.clone();
  in_place.mul_(2.0);
  in_place.add_(1.0);
  in_place.div_(2.0);
  in_place.clamp_(0.0, 3.0);
  at::Tensor want_in = ref.clone();
  want_in.mul_(2.0);
  MESSAGE("step mul_:\n" << want_in);
  want_in.add_(1.0);
  MESSAGE("step add_:\n" << want_in);
  want_in.div_(2.0);
  MESSAGE("step div_:\n" << want_in);
  want_in.clamp_(0.0, 3.0);
  MESSAGE("want:\n" << want_in);
  CHECK(at::equal(A(in_place), want_in));
}

TEST_CASE("tensor factories match ATen conversions") {
  std::vector<float> fv{1.5f, 2.5f};
  CHECK(at::equal(A(draw::tensor(fv)), at::tensor(fv)));
  std::vector<double> dv{1.5, 2.5};
  CHECK(at::equal(A(draw::tensor(dv, draw::TensorOptions().dtype_(draw::kFloat))),
                  at::tensor(dv, at::kFloat)));
  std::vector<int32_t> iv{7, 8};
  CHECK(at::equal(A(draw::tensor(iv, draw::TensorOptions().dtype_(draw::kLong))),
                  at::tensor(iv, at::TensorOptions().dtype(at::kLong))));
  CHECK(at::equal(A(draw::arange(5, draw::TensorOptions().dtype_(draw::kFloat))),
                  at::arange(5, at::kFloat)));
  CHECK(at::equal(A(draw::arange(2, 9, 3, draw::TensorOptions().dtype_(draw::kFloat))),
                  at::arange(2, 9, 3, at::kFloat)));
  CHECK(at::equal(A(draw::linspace(0, 7, 4, draw::TensorOptions().dtype_(draw::kFloat))),
                  at::linspace(0, 7, 4, at::kFloat)));
  CHECK(at::equal(A(draw::zeros({2, 3}, draw::TensorOptions().dtype_(draw::kDouble))),
                  at::zeros({2, 3}, at::kDouble)));
  CHECK(at::equal(A(draw::full({2, 2}, 2.5, draw::TensorOptions().dtype_(draw::kHalf))),
                  at::full({2, 2}, 2.5, at::kHalf)));
}
