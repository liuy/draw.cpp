// The creation/layout C family (de-libtorch round 10): cat/stack, arange/
// linspace, constant_pad_nd and index_select executed by the project's own
// copy/fill/gather kernels over foundation storage (tensor.h), instead of
// ATen's TensorIterator / CatArrayBatchedCopy / RangeFactories / PadNd /
// indexSelect kernels. Round 17/11 added the creation base plane (empty/
// zeros/full/tensor/chunk/embedding/tril/triu) over the project allocator.
// The M5 closing round moved every face to the fat Tensor (draw::Tensor):
// the functions build their outputs on alloc_storage directly and the ATen
// fallback arms are gone - each claim gate now throws with the shape detail
// instead of routing to ATen (production shapes are pinned by the route
// counters and the six anchors; the two arms ATen runs in reachable shapes -
// pad's all-non-positive clone walk and empty_like's contiguous fallback for
// non-dense inputs - are implemented in place).
//
// Bit-level receipts (ATen v2.14.0):
// - cat is a pure element copy: meta::cat (TensorShape.cpp) picks the output
//   layout with cat_compute_output_memory_format (any input suggesting
//   Contiguous -> Contiguous; diverging suggestions -> Contiguous; else the
//   common non-Contiguous format) and allocates empty(sizes, mf). Every kernel
//   arm - CatArrayBatchedCopy*, the alignedK/vectorized variants, and the
//   narrow+copy_ fallback (cat_out_cuda, Shape.cu) - lands the same bytes in
//   the same slots, so bit-equality rides entirely on the output layout and
//   the logical gather order, both mirrored here. Stack is cat underneath
//   (TensorShape.cpp stack()): the wrapped_dim < ndim branch cats the raw
//   tensors along wrapped_dim and views to the stacked shape; the last-dim
//   branch unsqueezes then cats.
// - arange CPU (cpu/RangeFactoriesKernel.cpp) accumulates in accscalar_t =
//   double for fp32 and mixes a Vectorized scalar/vector fill whose vector
//   lanes re-round (float(start+step*idx) + k*step); the CUDA kernel
//   (RangeFactories.cu) is pure fp32 multiplication form: inc = xstep *
//   (float)ind, val = xstart + inc - two separate roundings, verbatim. The
//   size formula is double-precision ceil((end-start)/step) on both devices
//   (RangeUtils.h compute_arange_size). The CPU fp32 claim is restricted to
//   integral start/step (every production site), where the double and fp32
//   walkways provably agree. linspace (CPU scalar kernel, CUDA elementwise
//   kernel) is step = (end-start)/(steps-1) in scalar_t with the halfway
//   mirror: i < steps/2 ? start + step*i : end - step*(steps-i-1) -
//   scalar-only on both devices, claimed unconditionally for fp32.
// - constant_pad_nd (PadNd.cpp) = empty(new_shape, suggest_memory_format) +
//   fill_(value) + narrowed-view copy_ of the negative-pad-narrowed input;
//   all three are byte-deterministic and rebuilt here. The all-pads-
//   non-positive arm is ATen's clone shortcut (clone + narrowed copy_),
//   rebuilt over the own copy family with the same bytes.
// - index_select (Indexing.cu index_select_out_cuda_impl) = empty(newSize) +
//   a row gather (out[i,rest] = self[index[i],rest]); the small-index and
//   gather_out arms produce identical bytes, so one row-gather kernel covers
//   the claim (self CUDA contiguous, index CUDA long contiguous).
// - nonzero: TE context splice / vision rows and the o1 image-slot finder -
//   data-dependent output sizes, implemented over the own scan/scatter
//   kernels (tensor.h's free function, the backend's two-pass walk).
//
// Round 11's base plane: allocation/fill/view primitives over the foundation
// storage plus embedding (index_select walk) and tril/triu (elementwise
// mask). Their ATen receipts: empty_like (TensorFactories.cpp) Preserve =
// empty_strided(sizes, self strides) for dense non-overlapping inputs;
// full = empty + fill_ with infer_full_options; ones = full(1); zeros =
// empty + zero_; at::tensor (Utils.cpp) = CPU empty + std::copy, then .to
// (device) for CUDA; chunk/split (TensorShape.cpp) = ceil split_size +
// narrow views; embedding (Embedding.cpp) = index_select(0, indices);
// tril/triu (TriangularOps) = per-element (col - row <=> k) mask over a
// contiguous output.
#pragma once

#include <optional>
#include <vector>

#include "tensor.h"

namespace draw {

/** The at::Scalar role shrunk to what the creation claims consume: a double
 *  plus the integer/float type tag (arange's integral fast path and full's
 *  dtype inference branch on it exactly like Scalar::isIntegral). */
struct CScalar {
  double v;
  bool integral;
  CScalar(double d) : v(d), integral(false) {}
  CScalar(int64_t i) : v(static_cast<double>(i)), integral(true) {}
  CScalar(int i) : v(static_cast<double>(i)), integral(true) {}
  CScalar(size_t i) : v(static_cast<double>(i)), integral(true) {}
  CScalar(const char *) = delete;
};

/** at::cat(tensors, dim) - CUDA or CPU, one common dtype in
 *  {bf16,f16,f32,i32,i64,bool,u8}, <= 8 dims, output memory format Contiguous
 *  or ChannelsLast. Anything outside throws with the offending shape. */
Tensor create_cat(const std::vector<Tensor> &tensors, int64_t dim = 0);

/** at::stack(tensors, dim) - the cat-underneath walk (fast view branch and
 *  unsqueeze branch), same claims as create_cat. */
Tensor create_stack(const std::vector<Tensor> &tensors, int64_t dim = 0);

/** at::arange overloads (end | start,end | start,end,step). The claims:
 *  dtype fp32 or int64, any device (CUDA fp32 kernel verbatim; CPU fp32
 *  restricted to integral start/step per the vector-fill caveat above;
 *  int64 everywhere). Anything else throws. */
Tensor create_arange(CScalar end, DType dtype, Device device);
Tensor create_arange(CScalar start, CScalar end, DType dtype, Device device);
Tensor create_arange(CScalar start, CScalar end, CScalar step, DType dtype,
                     Device device);

/** at::linspace(start, end, steps, options) - fp32 CPU/CUDA (scalar-only
 *  kernels both sides), steps >= 0; other dtypes throw. */
Tensor create_linspace(CScalar start, CScalar end, int64_t steps, DType dtype,
                       Device device);
/** The 0-dim-tensor overload: ATen's own walk delegates to the scalar overload
 *  via .item() (RangeFactories.cpp linspace_out(Tensor, Tensor, ...)), so
 *  unwrapping here is the same computation. */
Tensor create_linspace(const Tensor &start, const Tensor &end, int64_t steps,
                       DType dtype, Device device);

/** at::constant_pad_nd(self, pad, value) - CUDA or CPU, dtype in
 *  {bf16,f16,f32,i64,u8,bool}, output memory format Contiguous or
 *  ChannelsLast, at least one positive pad; the all-non-positive arm rides
 *  the clone shortcut rebuild. */
Tensor create_pad(const Tensor &self, const IntArrayRef &pad, double value = 0.0);

/** at::index_select(self, dim, index) - self CUDA contiguous, index CUDA
 *  int64 contiguous 1-D, dtype in the create_cat set. */
Tensor create_index_select(const Tensor &self, int64_t dim, const Tensor &index);

// ---------------------------------------------------------------------------
// The creation base plane (round 11). The empty walk resolves the request
// exactly like ATen's TensorOptions merge: unset dtype = float, unset device
// = CPU; anything outside the claim throws.

/** at::empty(sizes, options[, memory_format]) - dtype in the claim set plus
 *  int8/double, CPU or CUDA, memory format nullopt (contiguous), Contiguous or
 *  ChannelsLast (4-D only). */
Tensor create_empty(const IntArrayRef &sizes, DType dtype = DType::Float,
                    Device device = kCPU,
                    std::optional<MemoryFormat> memory_format = std::nullopt);

/** at::empty_strided(sizes, strides, options) - the explicit-strides arm
 *  (cudnn SDPA's matching-layout output). Claims like create_empty. */
Tensor create_empty_strided(const IntArrayRef &sizes, const IntArrayRef &strides,
                            DType dtype, Device device);

/** at::empty_like(self[, memory_format]) - the Preserve walk verbatim: a dense
 *  non-overlapping input keeps its own strides (empty_strided(sizes, strides)),
 *  an explicit Contiguous/ChannelsLast request takes that layout; the
 *  infer_dense_strides arm of ATen (a contiguous output for a non-dense
 *  input) is implemented as the contiguous allocation. */
Tensor create_empty_like(const Tensor &self,
                         std::optional<MemoryFormat> memory_format = std::nullopt);

/** at::zeros/ones/full(sizes, options[, value]) = the empty walk above +
 *  fill_ with value.to<scalar_t>() (zeros rides memset(0)). */
Tensor create_zeros(const IntArrayRef &sizes, DType dtype = DType::Float,
                    Device device = kCPU);
Tensor create_ones(const IntArrayRef &sizes, DType dtype = DType::Float,
                   Device device = kCPU);
Tensor create_full(const IntArrayRef &sizes, double value, DType dtype,
                   Device device);
/** The *_like walks: empty_like + fill (zeros 0 / ones 1. / full value). */
Tensor create_zeros_like(const Tensor &self);
Tensor create_ones_like(const Tensor &self);
Tensor create_full_like(const Tensor &self, double value);

/** at::tensor overloads (values, options): at::detail::tensor_cpu is empty +
 *  std::copy (per-element T -> scalar_t conversion), tensor_backend builds it
 *  on CPU and moves it to the device. Claims: resulting dtype in {int32,
 *  int64, float32} (int64 source also double), CPU or CUDA; others throw. */
Tensor create_tensor(const std::vector<int32_t> &values, DType dtype,
                     Device device);
Tensor create_tensor(const std::vector<int64_t> &values, DType dtype,
                     Device device);
Tensor create_tensor(const std::vector<float> &values, DType dtype,
                     Device device);
Tensor create_tensor(const std::vector<double> &values, DType dtype,
                     Device device);

/** at::chunk(self, chunks, dim) - split views only (narrow), zero-copy. The
 *  ATen walk verbatim: split_size = ceil(N/chunks); the rare all-zero case
 *  keeps the explicit chunk count. */
std::vector<Tensor> create_chunk(const Tensor &self, int64_t chunks,
                                 int64_t dim = 0);

/** at::embedding(weight, indices) - Embedding.cpp: 2-D weight, 1-D indices is
 *  index_select(0, indices) (padding_idx affects only backward). Claims ride
 *  create_index_select. */
Tensor create_embedding(const Tensor &weight, const Tensor &indices);

/** at::tril/triu(self, diagonal) - TriangularOps: per element
 *  out = (col - row <=> diagonal) ? self : 0, one independent byte decision,
 *  so any elementwise kernel is bitwise the ATen one inside the claim (self
 *  CUDA/CPU contiguous, >= 2 dims, dtype in the claim set plus int8). The
 *  output is contiguous like ATen's set_output_raw_strided walk. */
Tensor create_tril(const Tensor &self, int64_t diagonal = 0);
Tensor create_triu(const Tensor &self, int64_t diagonal = 0);

/** Routing counters so tests can pin that the own kernels are actually taken
 *  (the ATen fallback counters died with the fallback arms). */
struct CreateRouteStats {
  long cat = 0;
  long stack = 0;
  long arange = 0;
  long linspace = 0;
  long pad = 0;
  long index_select = 0;
  long empty = 0;
  long fill = 0;  // zeros/ones/full and all *_like walks
  long tensor = 0;
  long chunk = 0;
  long embedding = 0;
  long tril = 0;  // tril + triu
};
const CreateRouteStats &create_route_stats();

/** DRAW_PROFILE=1 diagnostics: sync once and print the per-op profile table
 *  (claim counts, host/device ms, bytes, memcpy-vs-kernel dispatch split, per
 *  shape cat rows) to stderr. Call while the CUDA context is alive - the
 *  process-exit destructor cannot (ATen teardown order), so the sampling
 *  pipeline dumps explicitly; a no-op unless the flag was set. */
void create_profile_dump();
}  // namespace draw
