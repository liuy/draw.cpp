// The copy/cast family (closing round): at::to / at::copy_ / at::clone /
// at::fill_ / at::zero_ / item reads as own walks over the foundation storage.
// Receipts (ATen v2.14.0): _to_copy = empty_strided(Preserve: a dense
// non-overlapping input keeps its strides, else infer_dense_strides) +
// copy_; copy_ moves bytes where both sides are contiguous (cudaMemcpy on
// device pairs, including the H2D/D2H sync memcpy_and_sync for blocking
// calls), gathers through a contiguous temporary across devices, and casts
// per element with c10::convert semantics (on the source device for blocking
// H2D, per the temporaries dance). The value/layout results are device-order
// independent, so the simplified structure here is bitwise the ATen one.
#pragma once

#include "tensor.h"

#include <optional>

namespace draw {

/** at::copy_(dst, src): same shape, any dtype/device pair, <= 8 dims. */
void copy_into(Tensor &dst, const Tensor &src);

/** at::to(x, options): returns x itself when nothing changes (to_will_alias). */
Tensor to_copy(const Tensor &x, std::optional<Device> device, std::optional<DType> dtype);

/** The elementwise-family output allocation: ATen's empty_like(Preserve) walk -
 *  a dense non-overlapping input keeps its own strides (a transposed view
 *  gets a transposed-strided output), else infer_dense_strides. Stride-
 *  sensitive downstream ops (the SDPA math reduction order) see the layout
 *  the ATen reference would have produced. */
Tensor ew_out_like(const Tensor &x);

/** at::clone(x[, memory_format]): always materializes. */
Tensor clone_copy(const Tensor &x, std::optional<MemoryFormat> mf);

/** at::index_put_(self[{idx}, :] = src) along dim 0 (fp32 CUDA rows, unique
 *  indices - the O1 ViT embed scatter; one byte move per row). */
void index_put_rows(Tensor &self, const Tensor &idx, const Tensor &src);

/** at::repeat(x, sizes): the tile gather over the expanded view (stride-0
 *  dims) - a pure byte move, so the copy_nd gather is bitwise ATen. */
Tensor repeat_tile(const Tensor &x, const IntArrayRef &sizes);

/** at::fill_(x, v) / at::zero_(x). */
void fill_copy(Tensor &x, double v);
void zero_copy(Tensor &x);

/** item reads: one-element device fetch + the ATen conversion to the target. */
double item_as_double(const Tensor &x);
float item_as_float(const Tensor &x);
int64_t item_as_int64(const Tensor &x);

}  // namespace draw
