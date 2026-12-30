// The ATen interop shim, test-facility side (de-libtorch closing round): the
// production link no longer carries libtorch, so the zero-copy borrows live
// here - the only side that still links torch. Identical semantics to the
// pre-closing src/compat.h definitions (from_blob over the fat Tensor's
// storage, the borrow holding the ATen tensor); tests/bench are the only
// consumers.
#pragma once

#include <cuda_runtime.h>

#include <ATen/ATen.h>

#include "tensor.h"

namespace draw::compat {

inline at::Device to_aten_device(Device d) {
  if (d.is_cpu()) return {at::kCPU};
  return {at::kCUDA, static_cast<c10::DeviceIndex>(d.index >= 0 ? d.index : 0)};
}

inline Device from_aten_device(at::Device d) {
  if (d.type() == at::kCUDA) return {DeviceType::CUDA, d.index()};
  return {DeviceType::CPU, -1};
}

inline DType from_aten_dtype(at::ScalarType t) {
  switch (t) {
    case at::kByte: return DType::Byte;
    case at::kChar: return DType::Char;
    case at::kInt: return DType::Int;
    case at::kLong: return DType::Long;
    case at::kHalf: return DType::Half;
    case at::kFloat: return DType::Float;
    case at::kDouble: return DType::Double;
    case at::kBool: return DType::Bool;
    case at::kBFloat16: return DType::BFloat16;
    default: throw std::runtime_error("unsupported ATen scalar type");
  }
}

inline at::ScalarType to_aten_dtype(DType t) {
  switch (t) {
    case DType::Byte: return at::kByte;
    case DType::Char: return at::kChar;
    case DType::Int: return at::kInt;
    case DType::Long: return at::kLong;
    case DType::Half: return at::kHalf;
    case DType::Float: return at::kFloat;
    case DType::Double: return at::kDouble;
    case DType::Bool: return at::kBool;
    case DType::BFloat16: return at::kBFloat16;
  }
  throw std::runtime_error("unreachable dtype");
}

/** Zero-copy at::Tensor view over the own tensor (from_blob + keep-alive). */
inline at::Tensor to_aten(const Tensor &t) {
  if (!t.defined()) return {};
  // The view's data pointer already carries the storage offset; the keep-alive
  // holds the whole storage so any offset stays in range. Empty/0-byte tensors
  // route through empty_strided (from_blob rejects a null data pointer for
  // CUDA targets).
  if (t.numel() == 0 || t.data_ptr() == nullptr) {
    return at::empty_strided(at::IntArrayRef(t.sizes().data(), t.sizes().size()),
                             at::IntArrayRef(t.strides().data(), t.strides().size()),
                             at::TensorOptions().dtype(to_aten_dtype(t.scalar_type()))
                                 .device(to_aten_device(t.device())));
  }
  // The whole storage as a flat typed blob, then the view geometry on top: a
  // non-zero view offset must ride storage_offset - from_blob alone would fold
  // the offset into the base pointer and flatten the ATen-side offset to 0
  // (the chunk views' offset metadata).
  const int64_t esz = static_cast<int64_t>(draw::element_size(t.scalar_type()));
  at::Tensor flat = at::from_blob(
      t.storage()->data, {t.storage()->nbytes / esz},
      [storage = t.storage()](void *) mutable {},
      at::TensorOptions().dtype(to_aten_dtype(t.scalar_type())).device(to_aten_device(t.device())));
  return flat.as_strided(at::IntArrayRef(t.sizes().data(), t.sizes().size()),
                         at::IntArrayRef(t.strides().data(), t.strides().size()),
                         t.storage_offset());
}

/** Zero-copy own Tensor borrowing the ATen tensor's storage (the deleter holds
 *  a shared_ptr<at::Tensor>, so the view outlives the borrow safely). */
inline Tensor from_aten(const at::Tensor &t) {
  if (!t.defined()) return {};
  Storage s = std::make_shared<StorageImpl>();
  s->data = t.data_ptr();
  // The byte span of the view (a strided view may legally extend past
  // numel*itemsize; the deleter holds the whole ATen storage either way).
  const int64_t item = static_cast<int64_t>(t.itemsize());
  int64_t extent = 1;
  for (int64_t i = 0; i < t.dim(); i++) {
    extent += (t.sizes()[i] - 1) * std::abs(t.strides()[i]);
  }
  s->nbytes = extent * item;
  s->device = from_aten_device(t.device());
  // The handle lands before anything that can throw: the dtor frees CPU bytes
  // only when `handle` is empty, so a throw mid-construction would otherwise
  // release the borrowed ATen storage out from under the owner (the double
  // free test_tensor died of). The backend field stays unset: be() resolves
  // tb() lazily, so a host-math-only borrow works in links that never extract
  // backend_cuda.o (no registration) - failing loudly only if a data op is
  // actually reached.
  s->handle = std::shared_ptr<void>(new at::Tensor(t), [](void *p) {
    delete static_cast<at::Tensor *>(p);
  });
  return Tensor::make(std::move(s), t.sizes().vec(), t.strides().vec(),
                      from_aten_dtype(t.scalar_type()));
}

/** The backend's current CUDA stream (opaque through the platform-agnostic
 *  API; boundary code casts to cudaStream_t). */
inline void *current_stream() { return tb().current_stream(); }

}  // namespace draw::compat
