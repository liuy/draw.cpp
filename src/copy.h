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

/** at::clone(x[, memory_format]): always materializes. */
Tensor clone_copy(const Tensor &x, std::optional<MemoryFormat> mf);

/** at::fill_(x, v) / at::zero_(x). */
void fill_copy(Tensor &x, double v);
void zero_copy(Tensor &x);

/** item reads: one-element device fetch + the ATen conversion to the target. */
double item_as_double(const Tensor &x);
float item_as_float(const Tensor &x);
int64_t item_as_int64(const Tensor &x);

}  // namespace draw
