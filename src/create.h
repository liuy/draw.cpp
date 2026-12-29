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

/** Routing counters so tests can pin that the own kernels are actually taken
 *  (a silent ATen fallback would pass every bitwise comparison). */
struct CreateRouteStats {
  long cat = 0;
  long stack = 0;
  long arange = 0;
  long linspace = 0;
  long pad = 0;
  long index_select = 0;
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
