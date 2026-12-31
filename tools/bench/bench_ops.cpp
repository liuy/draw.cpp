// Op-level microbench for our fused DiT kernels (kernels.cu + the ATen chains they
// serve), CUDA-event timed with the same methodology as tools/bench/bench_kernels.py
// (warmup 10, 50 timed launches, per-call event pair, median) so the numbers are
// directly comparable with the comfy_kitchen eager/triton/native rows.
// Prints JSON rows {op, shape, impl: "ours", us} to stdout.
// Build: cmake target bench_ops (see CMakeLists.txt).
#include <algorithm>
#include <cstdio>
#include <functional>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "kernels.h"
#include "quant.h"
#include "aten_compat.h"
#include "lt.h"
#include "norm.h"
#include "elt.h"
#include "kernels.h"
#include "aten_bridge.h"
#include "quant.h"
#include "aten_compat.h"
#include "lt.h"
#include "norm.h"
#include "elt.h"
#include "kernels.h"
#include "aten_bridge.h"

namespace {

constexpr int kWarmup = 10;
constexpr int kIters = 50;
constexpr int64_t kHeads = 32, kHeadDim = 128, kDim = 4096, kMlpRaw = 24576;

double bench_us(const std::function<void()> &fn) {
  for (int i = 0; i < kWarmup; ++i) fn();
  cudaDeviceSynchronize();
  std::vector<float> times;
  times.reserve(kIters);
  for (int i = 0; i < kIters; ++i) {
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    cudaEventRecord(start);
    fn();
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    times.push_back(ms * 1000.0f);
    cudaEventDestroy(start);
    cudaEventDestroy(end);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void report(const char *op, const char *shape, double us) {
  std::printf("  {\"op\": \"%s\", \"shape\": \"%s\", \"impl\": \"ours\", \"us\": %.2f},\n", op,
              shape, us);
  std::fflush(stdout);
}

void bench_row(const char *op, const char *shape, const std::function<void()> &fn) {
  report(op, shape, bench_us(fn));
}

void bench_m(int64_t m) {
  const auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
  const char *shape = (m == 4148) ? "M=4148" : (m == 8250) ? "M=8250" : (m == 4154)
                                                                      ? "prefix=4154"
                                                                      : "prefix=52";
  const double eps = 1e-6;

  // rms_rope: draw::rms_rope = one fused norm+rope launch, the exact forward path.
  at::Tensor q = at::randn({1, m, kHeads, kHeadDim}, opts);
  at::Tensor k = at::randn_like(q);
  at::Tensor pe = at::randn({1, m, 1, kHeadDim / 2, 2, 2},
                            torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA, 0));
  at::Tensor qs = at::randn({kHeadDim}, opts);
  bench_row("rms_rope", shape, [&] { draw::rms_rope(q, k, pe, qs, qs, eps); });

  // The e2e layout: the packed-qkv GEMM's chunk(3) views are [1, m, 32, 128] with token
  // stride 12288, not contiguous - the exact tensors DiT::attention feeds. The contiguous
  // row above can pass while this one falls back to the ATen chain (the round-19 1.96
  // s/it regression), so the fused dispatch is only real if this row stays at the fused
  // kernel's time.
  {
    char shape_qkv[32];
    std::snprintf(shape_qkv, sizeof(shape_qkv), "M=%lld qkv-view", (long long)m);
    at::Tensor qkv = at::randn({1, m, 3 * kHeads * kHeadDim}, opts);
    at::Tensor qv = qkv.chunk(3, -1)[0].reshape({1, m, kHeads, kHeadDim});
    at::Tensor kv = qkv.chunk(3, -1)[1].reshape({1, m, kHeads, kHeadDim});
    bench_row("rms_rope_qkv", shape_qkv, [&] { draw::rms_rope(qv, kv, pe, qs, qs, eps); });
  }

  // adaln: draw::adaln = at::layer_norm + draw_affine_add.
  at::Tensor x = at::randn({1, m, kDim}, opts);
  at::Tensor scale = at::randn({1, 1, kDim}, opts);
  at::Tensor shift = at::randn({1, 1, kDim}, opts);
  bench_row("adaln", shape, [&] { draw::adaln(x, scale, shift, eps); });

  // swiglu chain: QuantLinear::forward_swiglu minus the GEMM (the comfy side rows exclude
  // it too) — one fused swiglu+rotate+quantize launch, allocations inside the timed region
  // exactly as the forward does them.
  at::Tensor xu = at::randn({m, kMlpRaw}, opts);
  at::Tensor h = draw::hadamard(256, x.device(), x.scalar_type());
  bench_row("swiglu_q", shape, [&] {
    at::Tensor qi = at::empty({m, kMlpRaw / 2}, x.options().dtype(at::kChar));
    at::Tensor xs = at::empty({m, 1}, x.options().dtype(at::kFloat));
    draw_swiglu_quant_fused(xu.const_data_ptr(), h.const_data_ptr(), qi.data_ptr(),
                            xs.data_ptr(), m, at::cuda::getCurrentCUDAStream());
  });
}

// int8 GEMM at the three K=4096 projection families (to_q / packed qkv / gate_up):
// int8_gemm is the pure cuBLASLt GEMM (int8_gemm_lt, the round-2 win), int8_fwd the full
// QuantLinear::forward chain (rotate + quant + GEMM + rescale) so the python side's
// eager/native int8_linear rows — same segment — have a like-for-like ours number.
// Shape strings match bench_kernels.py's f"M={m} N={n}" exactly; the merge keys on them.
void bench_gemm(int64_t m) {
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
  const auto i8 = bf16.dtype(at::kChar);
  const auto f32 = bf16.dtype(at::kFloat);
  for (int64_t n : {4096, 12288, 24576}) {
    char shape[32];
    std::snprintf(shape, sizeof(shape), "M=%lld N=%lld", (long long)m, (long long)n);
    at::Tensor q = at::randint(-128, 128, {m, kDim}, i8);
    at::Tensor w = at::randint(-128, 128, {n, kDim}, i8);
    bench_row("int8_gemm", shape, [&] { draw::int8_gemm_lt(q, w); });

    draw::QuantLinear ql;
    ql.w = draw::compat::from_aten(w);
    ql.w_scale = draw::compat::from_aten(at::rand({n, 1}, f32) * 1e-3 + 1e-4);
    ql.group = 256;
    ql.mode = draw::QuantMode::INT8_MM;
    at::Tensor x = at::randn({1, m, kDim}, bf16);
    bench_row("int8_fwd", shape, [&] { ql.forward(draw::compat::from_aten(x)); });
  }
}

}  // namespace

// The dup_up strip add (qwen vae dec_dup_up's main.narrow(3,...).add_(y)): the
// strided one-pass walk vs a contiguous add and a D2D memcpy at the same 3x
// traffic - the copy-family sanity rule (AGENTS: measured bandwidth against the
// memcpy ceiling, ~250 GB/s @4060 Ti) applied to the strided kernel.
void bench_ew_strided() {
  const auto bf16 = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
  at::Tensor main_t = at::randn({1, 144, 1, 1024, 1024}, bf16);
  at::Tensor y = at::randn({1, 144, 1, 58, 1024}, bf16);
  at::Tensor view = main_t.narrow(3, 64, 58);
  const int64_t elems = view.numel();
  const auto pack_strides = [](const at::Tensor &t) {
    CreateArr8 a{};
    for (int64_t i = 0; i < t.dim(); i++) a.v[i] = t.stride(i);
    return a;
  };
  CreateArr8 sz{};
  const auto vs = view.sizes();
  for (int64_t i = 0; i < vs.size(); i++) sz.v[i] = vs[i];
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  bench_row("ew_strided", "strip 144x58x1024 view", [&] {
    draw_ew_strided(view.const_data_ptr(), pack_strides(view), y.const_data_ptr(),
                    pack_strides(y), view.data_ptr(), pack_strides(view), sz, view.dim(), 0, 8,
                    elems, s);
  });
  bench_row("ew_strided", "memcpy 3x traffic ref", [&] {
    at::Tensor dst = at::empty({1, 144, 1, 58, 1024}, bf16);
    cudaMemcpyAsync(dst.data_ptr(), view.const_data_ptr(), elems * 2, cudaMemcpyDeviceToDevice, s);
  });
  // Isolation: out-of-place (a and out distinct buffers) - the DRAM-cold form;
  // the in-place row above rides L2 on the read-back lines.
  at::Tensor oop = at::empty({1, 144, 1, 58, 1024}, bf16);
  bench_row("ew_strided", "strip view out-of-place", [&] {
    draw_ew_strided(view.const_data_ptr(), pack_strides(view), y.const_data_ptr(),
                    pack_strides(y), oop.data_ptr(), pack_strides(oop), sz, view.dim(), 0, 8,
                    elems, s);
  });
}

int main() {
  // One JSON array; bench_kernels.py --ours-json consumes it (it drops the {} sentinel
  // that absorbs the last row's trailing comma, keeping this writer dumb).
  std::printf("[\n");
  bench_ew_strided();
  bench_m(4148);
  bench_m(8250);
  bench_gemm(4148);
  bench_gemm(8250);
  // The prefix-row adaln re-run (model.py:121): img2img pays 4154 rows, txt2img 52.
  for (int64_t p : {4154, 52}) {
    const auto opts = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA, 0);
    const char *shape = (p == 4154) ? "prefix=4154" : "prefix=52";
    at::Tensor x = at::randn({1, p, kDim}, opts);
    at::Tensor scale = at::randn({1, 1, kDim}, opts);
    at::Tensor shift = at::randn({1, 1, kDim}, opts);
    bench_row("adaln", shape, [&] { draw::adaln(x, scale, shift, 1e-6); });
  }
  std::printf("  {}\n]\n");
  return 0;
}
