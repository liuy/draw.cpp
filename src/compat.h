// The ATen interop shim for the migration boundary: zero-copy borrows between
// the platform-agnostic Tensor and at::Tensor. Only migration-boundary code
// (old-path production files, tests, bench tools) may include this - draw_core
// compile units must not (the CMake include audit enforces it). The closing
// rounds shrink this file to nothing as the ATen link is deleted.
#pragma once

#include <cuda_runtime.h>

#include <ATen/ATen.h>

#include "tensor.h"

namespace draw::compat {

/** Zero-copy at::Tensor view over the own tensor (from_blob + keep-alive).
 *  Storage-based form for the direct-connection families (their allocation
 *  path predates the fat Tensor). */
at::Tensor to_aten(const Tensor &t);
at::Tensor to_aten(const Storage &storage, at::IntArrayRef sizes, at::IntArrayRef strides,
                   at::ScalarType dtype);

/** Zero-copy own Tensor borrowing the ATen tensor's storage (the deleter holds
 *  a shared_ptr<at::Tensor>, so the view outlives the borrow safely). */
Tensor from_aten(const at::Tensor &t);

at::Device to_aten_device(Device d);
Device from_aten_device(at::Device d);
DType from_aten_dtype(at::ScalarType t);
at::ScalarType to_aten_dtype(DType t);
TensorOptions from_aten_options(const at::TensorOptions &o);

/** The backend's current CUDA stream (opaque through the platform-agnostic
 *  API; boundary code casts to cudaStream_t). */
void *current_stream();

}  // namespace draw::compat
