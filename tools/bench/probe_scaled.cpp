// One-off probe (round 28): why does the pipeline's scaled_mm_bf16 autotune land on a
// slow CUTLASS config for (M=4096, K=4096, N=4096) when the round-27 bench measured the
// same chain at ~1.2 ms? Times every backend on that shape, cold and clock-warm.
// Build: g++ -O2 -std=c++20 -I src -I third_party/libtorch/include -I
//   third_party/libtorch/include/torch/csrc/api/include -I third_party/cutlass/include -I
//   third_party/cutlass_extensions tools/bench/probe_scaled.cpp build/libdraw_core.a -o
//   /tmp/probe_scaled -L third_party/libtorch/lib -ltorch -ltorch_cpu -ltorch_cuda -lc10
//   -lc10_cuda -lcublasLt -lcudart -Wl,-rpath,$PWD/third_party/libtorch/lib
#include <chrono>
#include <cstdio>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "kernels.h"
#include "quant.h"

using namespace draw;

namespace {
double time_config(int config, const at::Tensor &a, const at::Tensor &w,
                   const at::Tensor &xs, const at::Tensor &ws) {
  const int64_t m = a.size(0), n = w.size(0);
  at::Tensor out = at::empty({m, n}, a.options().dtype(at::kBFloat16));
  const cudaStream_t s = at::cuda::getCurrentCUDAStream();
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  auto run = [&] {
    if (config < 0) {
      at::Tensor acc = int8_gemm_lt(a, w);
      draw_rescale_int32(acc.const_data_ptr(), xs.const_data_ptr(), ws.const_data_ptr(),
                         out.data_ptr(), m * n, n, s);
      return 0;
    }
    return draw_scaled_mm(out.data_ptr(), a.const_data_ptr(), w.const_data_ptr(),
                          xs.const_data_ptr(), ws.const_data_ptr(), m, a.size(1), n, config, s);
  };
  if (run() != 0) { std::printf("  config %2d: rejected\n", config); return -1; }
  cudaEventRecord(e0, s);
  for (int i = 0; i < 5; i++) run();
  cudaEventRecord(e1, s);
  cudaEventSynchronize(e1);
  float ms = 0;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms / 5.0;
}

void spin(double seconds) {
  auto t0 = std::chrono::steady_clock::now();
  at::Tensor x = at::randn({4096, 4096}, at::kCUDA).to(at::kBFloat16);
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
    x = at::matmul(x, x).to(at::kBFloat16);
  }
  at::cuda::device_synchronize();
}
}  // namespace

int main() {
  const int64_t m = 4096, k = 4096, n = 4096;
  at::manual_seed(0);
  at::Tensor a = at::randint(-64, 64, {m, k}, at::TensorOptions().dtype(at::kChar).device(at::kCUDA));
  at::Tensor w = at::randint(-64, 64, {n, k}, at::TensorOptions().dtype(at::kChar).device(at::kCUDA));
  at::Tensor xs = at::rand({m, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)) * 0.01;
  at::Tensor ws = at::rand({n, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)) * 0.01;

  for (int round = 0; round < 2; round++) {
    if (round == 1) spin(2.0);
    std::printf("round %d (%s):\n", round, round == 0 ? "cold process" : "after 2s spin");
    std::printf("  config -1 (cuBLASLt+rescale): %.3f ms\n",
                time_config(-1, a, w, xs, ws));
    for (int c = 0; c < draw_scaled_mm_num_configs(); c++) {
      const double ms = time_config(c, a, w, xs, ws);
      if (ms >= 0) std::printf("  config %2d (CUTLASS):        %.3f ms\n", c, ms);
    }
    const at::Tensor out = scaled_mm_bf16(a, w, xs, ws);
    const double ms = time_config(-2, a, w, xs, ws);
    std::printf("  scaled_mm_bf16(-2) autotune: %.3f ms\n", ms);
  }
  return 0;
}
