// Round-29 probe: exhaustive cuBLASLt algo enumeration + our CUTLASS tile fleet for one
// int8 GEMM shape, bitwise-checked against the pipeline's current result. Extends the
// round-28 probe (which only timed our configs at one shape). The int32 accumulator of
// a CUBLAS_COMPUTE_32I matmul is exact, so every candidate should pass the bit check -
// the check exists to prove it, not to assume it.
//
// Usage: probe_scaled [m k n]...      (default: 4096 4096 24576, the gate_up GEMM).
// The first shape additionally runs the full algo-id sweep (in the clock-warm round);
// later shapes get heuristic candidates + our tile fleet only.
//
// Build: g++ -O2 -std=c++20 -I src -I third_party/libtorch/include -I
//   third_party/libtorch/include/torch/csrc/api/include -I third_party/cutlass/include -I
//   third_party/cutlass_extensions -I /usr/local/cuda/include tools/bench/probe_scaled.cpp
//   build/libdraw_core.a -o /tmp/probe_scaled -L third_party/libtorch/lib
//   -L /usr/local/cuda/lib64 -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcublasLt
//   -lcudart -Wl,-rpath,$PWD/third_party/libtorch/lib
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <torch/torch.h>

#include "kernels.h"
#include "quant.h"

#define LT_CHECK(x)                                                                  \
  do {                                                                               \
    if ((x) != CUBLAS_STATUS_SUCCESS) {                                              \
      std::printf("cublasLt error %d at %s:%d\n", (int)(x), __FILE__, __LINE__);     \
      std::exit(1);                                                                  \
    }                                                                                \
  } while (0)
#define RT_CHECK(x)                                                        \
  do {                                                                     \
    cudaError_t e_ = (x);                                                  \
    if (e_ != cudaSuccess) {                                               \
      std::printf("cuda error %s at %s:%d\n", cudaGetErrorString(e_),       \
                  __FILE__, __LINE__);                                     \
      std::exit(1);                                                        \
    }                                                                       \
  } while (0)

using namespace draw;

namespace {

constexpr size_t kWorkspace = 64ull << 20;

const char *tile_name(uint32_t id) {
  switch (id) {
    case 1: return "8x8";
    case 2: return "8x16";
    case 3: return "16x8";
    case 4: return "8x32";
    case 5: return "16x16";
    case 6: return "32x8";
    case 7: return "8x64";
    case 8: return "16x32";
    case 9: return "32x16";
    case 10: return "64x8";
    case 11: return "32x32";
    case 12: return "32x64";
    case 13: return "64x32";
    case 14: return "32x128";
    case 15: return "64x64";
    case 16: return "128x32";
    case 17: return "64x128";
    case 18: return "128x64";
    case 19: return "64x256";
    case 20: return "128x128";
    case 21: return "256x64";
    case 22: return "64x512";
    case 23: return "128x256";
    case 24: return "256x128";
    case 25: return "512x64";
    case 26: return "64x96";
    case 27: return "96x64";
    case 28: return "96x128";
    case 29: return "128x160";
    case 30: return "160x128";
    case 31: return "192x128";
    case 32: return "128x192";
    case 33: return "128x96";
    case 34: return "32x256";
    case 35: return "256x32";
    default: return "?";
  }
}

const char *stages_name(uint32_t id) {
  static const char *base[] = {"undef", "16x1", "16x2", "16x3", "16x4", "16x5", "16x6",
                               "32x1",  "32x2", "32x3", "32x4", "32x5", "32x6",
                               "64x1",  "64x2", "64x3", "64x4", "64x5", "64x6",
                               "128x1", "128x2", "128x3", "128x4", "128x5", "128x6",
                               "32x10", "8x4", "16x10", "8x5"};
  if (id == 31) return "8x3b";
  if (id >= 32 && id <= 36) return "auto";
  if (id < sizeof(base) / sizeof(base[0])) return base[id];
  return "?";
}

const char *reduction_name(uint32_t v) {
  switch (v) {
    case 0: return "none";
    case 1: return "inplace";
    case 2: return "compute";
    case 4: return "output";
    default: return "mix";
  }
}

struct LtEnv {
  cublasLtHandle_t handle = nullptr;
  void *workspace = nullptr;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t w_layout = nullptr, a_layout = nullptr, out_layout = nullptr;
};

LtEnv lt_setup(int64_t m, int64_t k, int64_t n) {
  LtEnv env;
  LT_CHECK(cublasLtCreate(&env.handle));
  RT_CHECK(cudaMalloc(&env.workspace, kWorkspace));
  LT_CHECK(cublasLtMatmulDescCreate(&env.op, CUBLAS_COMPUTE_32I, CUDA_R_32I));
  // Same column-major spelling as quant.cpp's build_plan: out[m,n] row-major = col-major
  // [n,m] = W^T_col[n,k] @ A_col[k,m].
  cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(env.op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(env.op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB)));
  LT_CHECK(cublasLtMatrixLayoutCreate(&env.w_layout, CUDA_R_8I, k, n, k));
  LT_CHECK(cublasLtMatrixLayoutCreate(&env.a_layout, CUDA_R_8I, k, m, k));
  LT_CHECK(cublasLtMatrixLayoutCreate(&env.out_layout, CUDA_R_32I, n, m, n));
  return env;
}

// 1 warm + reps timed runs of one algo; -1 if the algo declines at run time.
double lt_time(const LtEnv &env, const cublasLtMatmulAlgo_t &algo, const void *a,
               const void *w, void *acc, int reps) {
  const int32_t one = 1, zero = 0;
  cudaStream_t s = at::cuda::getCurrentCUDAStream();
  if (cublasLtMatmul(env.handle, env.op, &one, w, env.w_layout, a, env.a_layout, &zero, acc,
                     env.out_layout, acc, env.out_layout, &algo, env.workspace, kWorkspace,
                     s) != CUBLAS_STATUS_SUCCESS) {
    return -1;
  }
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0, s);
  for (int i = 0; i < reps; i++) {
    cublasLtMatmul(env.handle, env.op, &one, w, env.w_layout, a, env.a_layout, &zero, acc,
                   env.out_layout, acc, env.out_layout, &algo, env.workspace, kWorkspace, s);
  }
  cudaEventRecord(e1, s);
  cudaEventSynchronize(e1);
  float ms = 0;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms / reps;
}

struct Row {
  std::string src;
  int id = 0;
  uint32_t tile = 0, stages = 0, reduction = 0, swizzle = 0, custom = 0;
  int splitk = 1;
  float waves = -1;
  double ms = -1;
  bool bits = false;
  int64_t fmkg = 0;  // 2*m*k*n
  double tops() const { return ms > 0 ? static_cast<double>(fmkg) / (ms * 1e9) : -1; }
};

void print_row(const Row &r) {
  std::printf("  %-5s id=%2d tile=%7s st=%-6s splitk=%d red=%-7s swz=%u cust=%u waves=%5.1f"
              " %8.3f ms %6.1f TOPS %s\n",
              r.src.c_str(), r.id, tile_name(r.tile), stages_name(r.stages), r.splitk,
              reduction_name(r.reduction), r.swizzle, r.custom, r.waves, r.ms, r.tops(),
              r.bits ? "bits=ok" : "BITS=DIFF");
}

void spin(double seconds) {
  auto t0 = std::chrono::steady_clock::now();
  at::Tensor x = at::randn({4096, 4096}, at::kCUDA).to(at::kBFloat16);
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
    x = at::matmul(x, x).to(at::kBFloat16);
  }
  at::cuda::device_synchronize();
}

void run_shape(int64_t m, int64_t k, int64_t n, bool full_sweep) {
  at::manual_seed(0);
  const auto iopts = at::TensorOptions().dtype(at::kChar).device(at::kCUDA);
  at::Tensor a = at::randint(-127, 128, {m, k}, iopts);
  at::Tensor w = at::randint(-127, 128, {n, k}, iopts);
  at::Tensor xs = at::rand({m, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)) * 0.01;
  at::Tensor ws = at::rand({n, 1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA)) * 0.01;

  // The pipeline's current answer on this shape (whatever the autotune picked) is the
  // bitwise reference; the int32 accumulator reference comes from the lt path.
  const at::Tensor out_ref = scaled_mm_bf16(a, w, xs, ws);
  const at::Tensor acc_ref = int8_gemm_lt(a, w);
  const at::Tensor out_lt = at::empty({m, n}, out_ref.options());
  draw_rescale_int32(acc_ref.const_data_ptr(), xs.const_data_ptr(), ws.const_data_ptr(),
                     out_lt.data_ptr(), m * n, n, at::cuda::getCurrentCUDAStream());
  std::printf("ref check: rescale(acc_lt) == scaled_mm_bf16 autotune: %s\n",
              at::equal(out_lt, out_ref) ? "ok" : "MISMATCH");

  std::vector<Row> rows;
  Row proto;
  proto.fmkg = 2 * m * k * n;

  // --- our backends: -1 (lt GEMM + rescale, what the pipeline pays) and the CUTLASS fleet.
  auto time_pipeline_config = [&](int config, at::Tensor &out) -> double {
    const cudaStream_t s = at::cuda::getCurrentCUDAStream();
    auto run = [&]() -> bool {
      if (config < 0) {
        at::Tensor acc = int8_gemm_lt(a, w);
        draw_rescale_int32(acc.const_data_ptr(), xs.const_data_ptr(), ws.const_data_ptr(),
                           out.data_ptr(), m * n, n, s);
        return true;
      }
      return draw_scaled_mm(out.data_ptr(), a.const_data_ptr(), w.const_data_ptr(),
                            xs.const_data_ptr(), ws.const_data_ptr(), m, k, n, config, s) == 0;
    };
    if (!run()) return -1.0;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, s);
    for (int i = 0; i < 5; i++) run();
    cudaEventRecord(e1, s);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return static_cast<double>(ms) / 5.0;
  };

  std::printf("our pipeline configs (config -1 = lt GEMM + rescale; 0.. = CUTLASS fused):\n");
  for (int c = -1; c < draw_scaled_mm_num_configs(); c++) {
    at::Tensor out = at::empty({m, n}, out_ref.options());
    const double ms = time_pipeline_config(c, out);
    if (ms < 0) {
      std::printf("  config %2d: rejected\n", c);
      continue;
    }
    Row r = proto;
    r.src = "ours";
    r.id = c;
    r.ms = ms;
    r.bits = at::equal(out, out_ref);
    rows.push_back(r);
    print_row(r);
  }

  // --- cuBLASLt heuristic candidates.
  LtEnv env = lt_setup(m, k, n);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  size_t ws_bytes = kWorkspace;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                       sizeof(ws_bytes));
  const int kMaxHeur = 64;
  std::vector<cublasLtMatmulHeuristicResult_t> heur(kMaxHeur);
  int found = 0;
  LT_CHECK(cublasLtMatmulAlgoGetHeuristic(env.handle, env.op, env.w_layout, env.a_layout,
                                          env.out_layout, env.out_layout, pref, kMaxHeur,
                                          heur.data(), &found));
  std::printf("cuBLASLt heuristic candidates (%d returned):\n", found);
  at::Tensor acc = at::empty({m, n}, acc_ref.options());
  for (int i = 0; i < found; i++) {
    if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
    const double ms = lt_time(env, heur[i].algo, a.const_data_ptr(), w.const_data_ptr(),
                              acc.data_ptr(), 5);
    if (ms < 0) continue;
    Row r = proto;
    r.src = "heur";
    size_t written = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_ID, &r.id,
                                         sizeof(int), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &r.tile,
                                         sizeof(uint32_t), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &r.stages,
                                         sizeof(uint32_t), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &r.splitk,
                                         sizeof(int32_t), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                         &r.reduction, sizeof(uint32_t), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                                         &r.swizzle, sizeof(uint32_t), &written);
    cublasLtMatmulAlgoConfigGetAttribute(&heur[i].algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                                         &r.custom, sizeof(uint32_t), &written);
    r.waves = heur[i].wavesCount;
    r.ms = ms;
    r.bits = at::equal(acc, acc_ref);
    rows.push_back(r);
    print_row(r);
  }

  // --- exhaustive sweep over algo ids x tiles x stages (splitk=1; the heuristic stage
  // already surfaces splitk candidates where cuBLASLt thinks they pay).
  if (full_sweep) {
    int ids[64];
    int n_ids = 0;
    LT_CHECK(cublasLtMatmulAlgoGetIds(env.handle, CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I,
                                      CUDA_R_8I, CUDA_R_32I, CUDA_R_32I, 64, ids, &n_ids));
    std::printf("algo id sweep (%d ids):\n", n_ids);
    for (int ii = 0; ii < n_ids; ii++) {
      cublasLtMatmulAlgo_t algo;
      if (cublasLtMatmulAlgoInit(env.handle, CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_8I,
                                 CUDA_R_32I, CUDA_R_32I, ids[ii],
                                 &algo) != CUBLAS_STATUS_SUCCESS) {
        continue;
      }
      size_t written = 0;
      uint32_t tiles[128], stages[64];
      size_t n_tiles = 0, n_stages = 0;
      if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_TILE_IDS, tiles,
                                            sizeof(tiles), &written) == CUBLAS_STATUS_SUCCESS) {
        n_tiles = written / sizeof(uint32_t);
      }
      if (cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_STAGES_IDS, stages,
                                            sizeof(stages), &written) == CUBLAS_STATUS_SUCCESS) {
        n_stages = written / sizeof(uint32_t);
      }
      // No cap list = the algo is tile/stage-fixed; try the default config once.
      if (n_tiles == 0) tiles[0] = 0, n_tiles = 1;
      if (n_stages == 0) stages[0] = 0, n_stages = 1;
      int tried = 0;
      bool capped = false;
      for (size_t t = 0; t < n_tiles && !capped; t++) {
        for (size_t st = 0; st < n_stages; st++) {
          const uint32_t tile = tiles[t], stage = stages[st];
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile,
                                               sizeof(tile));
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage,
                                               sizeof(stage));
          int32_t splitk = 1;
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk,
                                               sizeof(splitk));
          uint32_t reduction = 0;  // CUBLASLT_REDUCTION_SCHEME_NONE
          cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                               &reduction, sizeof(reduction));
          cublasLtMatmulHeuristicResult_t check{};
          if (cublasLtMatmulAlgoCheck(env.handle, env.op, env.w_layout, env.a_layout,
                                      env.out_layout, env.out_layout, &algo,
                                      &check) != CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          if (check.workspaceSize > kWorkspace) continue;
          const double ms = lt_time(env, algo, a.const_data_ptr(), w.const_data_ptr(),
                                    acc.data_ptr(), 3);
          if (ms < 0) continue;
          Row r = proto;
          r.src = "sweep";
          r.id = ids[ii];
          r.tile = tile;
          r.stages = stage;
          r.splitk = splitk;
          r.waves = check.wavesCount;
          r.ms = ms;
          r.bits = at::equal(acc, acc_ref);
          rows.push_back(r);
          print_row(r);
          std::fflush(stdout);
          if (++tried >= 200) {
            capped = true;
            break;
          }
        }
      }
    }
  }
  cublasLtMatmulPreferenceDestroy(pref);

  std::sort(rows.begin(), rows.end(), [](const Row &x, const Row &y) { return x.ms < y.ms; });
  std::printf("top 10 bit-exact by time:\n");
  int shown = 0;
  for (const auto &r : rows) {
    if (r.bits) {
      print_row(r);
      if (++shown >= 10) break;
    }
  }
  int bad = 0;
  for (const auto &r : rows) bad += !r.bits;
  std::printf("%zu candidates, %d not bit-exact\n", rows.size(), bad);
}

}  // namespace

int main(int argc, char **argv) {
  std::vector<std::array<int64_t, 3>> shapes;
  for (int i = 1; i + 2 < argc; i += 3) {
    shapes.push_back({std::atoll(argv[i]), std::atoll(argv[i + 1]), std::atoll(argv[i + 2])});
  }
  if (shapes.empty()) shapes.push_back({4096, 4096, 24576});

  for (size_t si = 0; si < shapes.size(); si++) {
    const auto [m, k, n] = shapes[si];
    std::printf("\n==== shape (M=%lld, K=%lld, N=%lld)%s ====\n", static_cast<long long>(m),
                static_cast<long long>(k), static_cast<long long>(n),
                si == 0 ? " [full sweep]" : "");
    for (int round = 0; round < 2; round++) {
      if (round == 1) spin(2.0);
      std::printf("-- round %d (%s):\n", round, round == 0 ? "cold" : "after 2s spin");
      run_shape(m, k, n, si == 0 && round == 1);
    }
  }
  return 0;
}
