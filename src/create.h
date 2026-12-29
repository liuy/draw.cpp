// The creation/layout C family (de-libtorch round 10): cat/stack, arange/
// linspace, constant_pad_nd and index_select executed by the project's own
// copy/fill/gather kernels over foundation storage (tensor.h), instead of
// ATen's TensorIterator / CatArrayBatchedCopy / RangeFactories / PadNd /
// indexSelect kernels. Every function is bitwise the ATen call it replaces
// inside the claimed regime and falls back to that exact ATen call outside it.
// DRAW_OPS_CREATE=0 routes everything to ATen (production escape hatch, read
// per call like the other DRAW_* flags).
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
//   (RangeUtils.h compute_arange_size). The CPU fp32 claim is therefore
//   restricted to integral start/step (every production site), where the
//   double and fp32 walkways provably agree; non-integral CPU tables stay on
//   ATen. linspace (CPU scalar kernel, CUDA elementwise kernel) is
//   step = (end-start)/(steps-1) in scalar_t with the halfway mirror:
//   i < steps/2 ? start + step*i : end - step*(steps-i-1) - scalar-only on
//   both devices, claimed unconditionally for fp32.
// - constant_pad_nd (PadNd.cpp) = empty(new_shape, suggest_memory_format) +
//   fill_(value) + narrowed-view copy_ of the negative-pad-narrowed input;
//   all three are byte-deterministic and rebuilt here. The all-pads-
//   non-positive clone shortcut stays on ATen (clone layout subtleties are
//   not exercised by production).
// - index_select (Indexing.cu index_select_out_cuda_impl) = empty(newSize) +
//   a row gather (out[i,rest] = self[index[i],rest]); the small-index and
//   gather_out arms produce identical bytes, so one row-gather kernel covers
//   the claim (self CUDA contiguous, index CUDA long contiguous).
// - nonzero stays on ATen (te.cpp context splice, once per prompt - the
//   two-pass d2h scan is cold-path ATen by the round's own census ruling).
//
// Round 11 adds the creation base plane (see the functions below): the
// allocation/fill/view primitives over the foundation storage plus embedding
// (index_select walk) and tril/triu (elementwise mask). Their ATen receipts:
// empty_like (TensorFactories.cpp) Preserve = empty_strided(sizes, self
// strides) for dense non-overlapping inputs; full = empty + fill_ with
// infer_full_options; ones = full(1); zeros = empty + zero_; at::tensor
// (Utils.cpp) = CPU empty + std::copy, then .to(device) for CUDA;
// chunk/split (TensorShape.cpp) = ceil split_size + narrow views; embedding
// (Embedding.cpp) = index_select(0, indices); tril/triu (TriangularOps)
// = per-element (col - row <=> k) mask over a contiguous output.
#pragma once

#include <torch/torch.h>

namespace draw {

/** at::cat(tensors, dim) - CUDA or CPU, one common dtype in
 *  {bf16,f16,f32,i32,i64,bool,u8}, <= 8 dims, output memory format Contiguous
 *  or ChannelsLast. Shape-mismatch and zero-dim inputs fall back to ATen so
 *  its exact errors surface. */
at::Tensor create_cat(at::TensorList tensors, int64_t dim = 0);

/** at::stack(tensors, dim) - the cat-underneath walk (fast view branch and
 *  unsqueeze branch), same claims as create_cat. */
at::Tensor create_stack(at::TensorList tensors, int64_t dim = 0);

/** at::arange overloads (end | start,end | start,end,step) with options. The
 *  claims: dtype fp32 or int64, any device (CUDA fp32 kernel verbatim; CPU
 *  fp32 restricted to integral start/step per the vector-fill caveat above;
 *  int64 everywhere). Other dtypes/devices fall back to at::arange. */
at::Tensor create_arange(const at::Scalar &end,
                         const at::TensorOptions &options = at::TensorOptions());
at::Tensor create_arange(const at::Scalar &start, const at::Scalar &end,
                         const at::TensorOptions &options = at::TensorOptions());
at::Tensor create_arange(const at::Scalar &start, const at::Scalar &end,
                         const at::Scalar &step,
                         const at::TensorOptions &options = at::TensorOptions());

/** at::linspace(start, end, steps, options) - fp32 CPU/CUDA (scalar-only
 *  kernels both sides), steps >= 0; other dtypes fall back. */
at::Tensor create_linspace(const at::Scalar &start, const at::Scalar &end,
                           int64_t steps,
                           const at::TensorOptions &options = at::TensorOptions());
/** The 0-dim-tensor overload: ATen's own walk delegates to the scalar overload
 *  via .item() (RangeFactories.cpp linspace_out(Tensor, Tensor, ...)), so
 *  unwrapping here is the same computation. */
at::Tensor create_linspace(const at::Tensor &start, const at::Tensor &end,
                           int64_t steps,
                           const at::TensorOptions &options = at::TensorOptions());

/** at::constant_pad_nd(self, pad, value) - CUDA or CPU, dtype in
 *  {bf16,f16,f32,i64,u8,bool}, output memory format Contiguous or
 *  ChannelsLast, at least one positive pad (the clone shortcut arm stays on
 *  ATen). */
at::Tensor create_pad(const at::Tensor &self, at::IntArrayRef pad,
                      const at::Scalar &value = at::Scalar(0.0));

/** at::index_select(self, dim, index) - self CUDA contiguous, index CUDA
 *  int64 contiguous 1-D, dtype in the create_cat set. */
at::Tensor create_index_select(const at::Tensor &self, int64_t dim,
                               const at::Tensor &index);

// ---------------------------------------------------------------------------
// The creation base plane (de-libtorch round 11): the allocation/fill/view
// primitives and the two remaining true kernels (embedding gather, tril/triu
// mask). Allocation moves to the project's caching allocator via to_aten, so
// ATen stops seeing these tensors at all (bitwise-neutral: every output is
// fully written before use - ATen's empty does not zero and neither does ours).

/** at::empty(sizes, options[, memory_format]) - dtype in the claim set plus
 *  int8/double, CPU or CUDA, memory format nullopt (contiguous), Contiguous or
 *  ChannelsLast (4-D only). Anything else routes to at::empty. */
at::Tensor create_empty(at::IntArrayRef sizes, const at::TensorOptions &options = {},
                        std::optional<at::MemoryFormat> memory_format = std::nullopt);

/** at::empty_strided(sizes, strides, options) - the explicit-strides arm
 *  (cudnn SDPA's matching-layout output). Claims like create_empty. */
at::Tensor create_empty_strided(at::IntArrayRef sizes, at::IntArrayRef strides,
                                const at::TensorOptions &options = {});

/** at::empty_like(self[, memory_format]) - the Preserve walk verbatim: a dense
 *  non-overlapping input keeps its own strides (empty_strided(sizes, strides)),
 *  an explicit Contiguous/ChannelsLast request takes that layout; the
 *  infer_dense_strides arm of ATen stays on ATen. */
at::Tensor create_empty_like(const at::Tensor &self,
                             std::optional<at::MemoryFormat> memory_format = std::nullopt);

/** at::zeros/ones/full(sizes, options[, value]) = the empty walk above +
 *  fill_ with value.to<scalar_t>() (zeros rides memset(0); full infers the
 *  dtype from the fill value exactly like infer_full_options when options
 *  carries none). */
at::Tensor create_zeros(at::IntArrayRef sizes, const at::TensorOptions &options = {});
at::Tensor create_ones(at::IntArrayRef sizes, const at::TensorOptions &options = {});
at::Tensor create_full(at::IntArrayRef sizes, const at::Scalar &value,
                       const at::TensorOptions &options = {});
/** The *_like walks: empty_like + fill (zeros 0 / ones 1. / full value). */
at::Tensor create_zeros_like(const at::Tensor &self);
at::Tensor create_ones_like(const at::Tensor &self);
at::Tensor create_full_like(const at::Tensor &self, const at::Scalar &value);

/** at::tensor overloads (ArrayRef values, options): at::detail::tensor_cpu is
 *  empty + std::copy (per-element T -> scalar_t conversion), tensor_backend
 *  builds it on CPU and moves it to the device. Claims: 1-D, element types
 *  {int32, int64, float, double}, resulting dtype in {int32, int64, float32},
 *  CPU or CUDA; other combinations route to at::tensor. The initializer_list
 *  call sites bind through ArrayRef like ATen's own inline wrappers. */
at::Tensor create_tensor(at::ArrayRef<int32_t> values,
                         const at::TensorOptions &options = {});
at::Tensor create_tensor(at::ArrayRef<int64_t> values,
                         const at::TensorOptions &options = {});
at::Tensor create_tensor(at::ArrayRef<float> values,
                         const at::TensorOptions &options = {});
at::Tensor create_tensor(at::ArrayRef<double> values,
                         const at::TensorOptions &options = {});
/** Braced-list callers bind these exactly (ATen's own tensor(InitializerList)
 *  inline wrappers); the ArrayRef overloads above stay for vector callers. */
inline at::Tensor create_tensor(std::initializer_list<int32_t> values,
                                const at::TensorOptions &options = {}) {
  return create_tensor(at::ArrayRef<int32_t>(values), options);
}
inline at::Tensor create_tensor(std::initializer_list<int64_t> values,
                                const at::TensorOptions &options = {}) {
  return create_tensor(at::ArrayRef<int64_t>(values), options);
}
inline at::Tensor create_tensor(std::initializer_list<float> values,
                                const at::TensorOptions &options = {}) {
  return create_tensor(at::ArrayRef<float>(values), options);
}
inline at::Tensor create_tensor(std::initializer_list<double> values,
                                const at::TensorOptions &options = {}) {
  return create_tensor(at::ArrayRef<double>(values), options);
}

/** at::chunk(self, chunks, dim) - split views only (narrow), zero-copy. The
 *  ATen walk verbatim: split_size = ceil(N/chunks); the rare all-zero case
 *  keeps the explicit chunk count. Shape errors fall back so ATen raises. */
std::vector<at::Tensor> create_chunk(const at::Tensor &self, int64_t chunks,
                                     int64_t dim = 0);

/** at::embedding(weight, indices) - Embedding.cpp: 2-D weight, 1-D indices is
 *  index_select(0, indices) (padding_idx affects only backward). Claims ride
 *  create_index_select. */
at::Tensor create_embedding(const at::Tensor &weight, const at::Tensor &indices);

/** at::tril/triu(self, diagonal) - TriangularOps: per element
 *  out = (col - row <=> diagonal) ? self : 0, one independent byte decision,
 *  so any elementwise kernel is bitwise the ATen one inside the claim (self
 *  CUDA/CPU contiguous, >= 2 dims, dtype in the claim set plus int8). The
 *  output is contiguous like ATen's set_output_raw_strided walk. */
at::Tensor create_tril(const at::Tensor &self, int64_t diagonal = 0);
at::Tensor create_triu(const at::Tensor &self, int64_t diagonal = 0);

/** Routing counters so tests can pin that the own kernels are actually taken
 *  (a silent ATen fallback would pass every bitwise comparison). */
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
  long fallback = 0;  // any ATen route, including DRAW_OPS_CREATE=0
};
const CreateRouteStats &create_route_stats();

/** DRAW_PROFILE=1 diagnostics: sync once and print the per-op profile table
 *  (claim counts, host/device ms, bytes, memcpy-vs-kernel dispatch split, per
 *  shape cat rows) to stderr. Call while the CUDA context is alive - the
 *  process-exit destructor cannot (ATen teardown order), so the sampling
 *  pipeline dumps explicitly; a no-op unless the flag was set. */
void create_profile_dump();
}  // namespace draw
