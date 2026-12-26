// CUTLASS int8 GEMM with the dequant folded into the epilogue: the int32
// accumulator never touches global memory, where the cuBLASLt path writes and
// re-reads a [M, N] int32 tile per GEMM. The visitor tree multiplies
// acc * (x_scale[m] * w_scale[n]) in fp32 - the same expression and rounding
// order as the ATen chain in quant.cpp, so the two backends agree bit for bit.
//
// The kernel is CUTLASS 2.x mma.sync int8 (ArchTag Sm89 runs the sm80 IMMA path
// with the satfinite m16n8k32 instruction; satfinite saturates to the s32
// destination, i.e. a no-op, which is what vLLM/TRT-LLM run in production) on
// the DefaultGemmWithVisitor + Sm80EVT architecture from vLLM's current
// csrc/quantization/w8a8/cutlass (Apache-2.0). Tile tables follow their
// sm89_int8_dispatch (also SGLang PR 10714). Layouts: A row-major [M, K], B
// "column-major [K, N]" which is exactly the stored [N, K] row-major weight,
// D row-major bf16.
#include <cuda_runtime.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm_coord.h>
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
#include <cutlass/numeric_types.h>

#include "cutlass_extensions/epilogue/broadcast_load_epilogue_c2x.hpp"

#include <map>
#include <mutex>

namespace draw {
namespace {

using ElementD = cutlass::bfloat16_t;
// int8 needs the sm80 IMMA path; sm89 runs it as-is.
using ArchTag = cutlass::arch::Sm89;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;

template <typename TileShape, typename WarpShape, int MainLoopStages>
struct FusedGemm {
  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<TileShape, WarpShape, float, 4,
                                                             1 /* epilogue stages */>;

  // out = bf16(acc * (x_scale[m] * w_scale[n])): the inner node multiplies the
  // scales together first, exactly like the ATen chain does.
  using ScaleA = cutlass::epilogue::threadblock::VisitorColOrScalarBroadcast<
      OutputTileThreadMap, float, cute::Stride<cute::Int<1>, cute::Int<0>, cute::Int<0>>>;
  using ScaleB = cutlass::epilogue::threadblock::VisitorRowOrScalarBroadcast<
      OutputTileThreadMap, float, cute::Stride<cute::Int<0>, cute::Int<1>, cute::Int<0>>>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using MulScales = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using InnerTree = cutlass::epilogue::threadblock::Sm80EVT<MulScales, ScaleA, ScaleB>;
  using OutMul = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>;
  using EvtCompute = cutlass::epilogue::threadblock::Sm80EVT<OutMul, Accum, InnerTree>;
  using D = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, ElementD, cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<int64_t, cute::Int<1>, cute::Int<0>>>;
  using EVTD = cutlass::epilogue::threadblock::Sm80EVT<D, EvtCompute>;

  using KernelType = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      int8_t, cutlass::layout::RowMajor, cutlass::ComplexTransform::kNone, 16, int8_t,
      cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 16, float,
      cutlass::layout::RowMajor, 4, int32_t, float, cutlass::arch::OpClassTensorOp, ArchTag,
      TileShape, WarpShape, InstructionShape, EVTD,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK, MainLoopStages,
      cutlass::arch::OpMultiplyAddSaturate, 1 /* epilogue stages */>::GemmKernel;
  using Op = cutlass::gemm::device::GemmUniversalAdapter<KernelType>;
};

// One shared workspace per config, grown on demand; stream-K needs it. It is
// cudaMalloc'd at autotune time, never under a graph capture, and the adapter
// zeroes the parts it uses on every initialize().
void *workspace_for(int config, size_t bytes) {
  static std::map<int, void *> buffers;
  static std::map<int, size_t> sizes;
  static std::mutex mu;
  std::lock_guard<std::mutex> lock(mu);
  auto it = buffers.find(config);
  if (it != buffers.end() && sizes[config] >= bytes) return it->second;
  if (it != buffers.end()) cudaFree(it->second);
  void *buf = nullptr;
  if (cudaMalloc(&buf, bytes) != cudaSuccess) return nullptr;
  buffers[config] = buf;
  sizes[config] = bytes;
  return buf;
}

template <typename FG>
int run_scaled_mm(void *out, const void *a, const void *w, const void *xs, const void *ws,
                  int64_t m, int64_t k, int64_t n, int config_id, cudaStream_t stream) {
  using Op = typename FG::Op;
  // CUTLASS 2.x tensor refs carry non-const pointers even for read-only operands.
  // {m, n, k}: A [M, K] row-major, B [K, N] col-major (= the [N, K] weight).
  const float *xs_p = static_cast<const float *>(xs);
  const float *ws_p = static_cast<const float *>(ws);
  typename FG::ScaleA::Arguments a_args{xs_p, true, {}};
  typename FG::ScaleB::Arguments b_args{ws_p, true, {}};
  typename FG::InnerTree::Arguments inner_args{a_args, b_args, {}};
  typename FG::EvtCompute::Arguments evt_args{{}, inner_args, {}};
  // The D row stride is a dynamic component; a default {} would leave it 0 and
  // collapse every output row onto row 0.
  typename FG::D::Arguments d_args{static_cast<ElementD *>(out),
                                   {static_cast<int64_t>(n), cute::Int<1>{}, cute::Int<0>{}}};
  typename FG::EVTD::Arguments epilogue_args{evt_args, d_args};

  typename Op::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {static_cast<int>(m), static_cast<int>(n), static_cast<int>(k)},
      1,
      epilogue_args,
      static_cast<const int8_t *>(a),
      static_cast<const int8_t *>(w),
      nullptr,
      nullptr,
      0,
      0,
      0,
      0,
      k,
      k,
      n,
      n};

  Op gemm_op;
  if (gemm_op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  const size_t bytes = Op::get_workspace_size(args);
  void *workspace = workspace_for(config_id, bytes);
  if (bytes != 0 && workspace == nullptr) return 1;
  if (gemm_op(args, workspace, stream) != cutlass::Status::kSuccess) return 2;
  return 0;
}

// The tile candidates worth timing against cuBLASLt at M = image tokens + text
// (4148 at 1024x1024). All from vLLM's sm89_int8_config_default (M > 256):
// N <= 4096 and N <= 16384 share the 128x128 tile; N in (4096, 8192] and
// N > 16384 take the 256x128 tile (SGLang PR 10714's large-M correction).
using T0 = FusedGemm<cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 5>;
using T1 = FusedGemm<cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 3>;
using T2 = FusedGemm<cutlass::gemm::GemmShape<256, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>, 4>;

}  // namespace

extern "C" int draw_scaled_mm(void *out, const void *a, const void *w, const void *xs,
                              const void *ws, int64_t m, int64_t k, int64_t n, int config,
                              cudaStream_t stream) {
  switch (config) {
    case 0:
      return run_scaled_mm<T0>(out, a, w, xs, ws, m, k, n, 0, stream);
    case 1:
      return run_scaled_mm<T1>(out, a, w, xs, ws, m, k, n, 1, stream);
    case 2:
      return run_scaled_mm<T2>(out, a, w, xs, ws, m, k, n, 2, stream);
    default:
      return 3;
  }
}

extern "C" int draw_scaled_mm_num_configs(void) { return 3; }

}  // namespace draw
