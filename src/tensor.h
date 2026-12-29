// The de-libtorch tensor foundation (round 10, implementation state per docs/
// de-libtorch.md section 2): a ref-counted byte Storage allocated through the
// project's own caching allocator, plus the to_aten shim that hands the bytes to
// ATen zero-copy via at::from_blob. Migrated creation/layout ops allocate their
// outputs here, so ATen's caching allocator stops seeing them; the strided-view
// own-Tensor class and the reverse from_aten borrow land with the closing round's
// signature switch (their consumers only exist once op signatures move).
//
// The allocator mirrors the c10 caching-allocator contract that production
// actually relies on: per-stream free lists, cudaMalloc segments rounded for
// reuse, a recordStream equivalent (blocks used on foreign streams are fenced
// with events before their block can be reused) and empty_cache. The TE
// side-stream prefetch trap (AGENTS.md cross-stream memcpy entry) is the reason
// the record_stream surface exists from day one.
//
// Allocations made inside a CUDA graph capture fall through to plain cudaMalloc,
// which poisons the capture - warmup runs the same shapes eager first so capture
// hits the pool; a pool miss latches the existing capture-failure fallback to
// eager. A capture-aware graph pool is deferred to the closing round.
#pragma once

#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace draw {

struct StorageImpl {
  void *data = nullptr;
  int64_t nbytes = 0;
  // -1 = CPU, >= 0 = CUDA device ordinal.
  int device_index = -1;
  // The stream the block was born on (CPU: nullptr). Same-stream reuse is
  // free-list cheap; foreign streams must be fenced via record_stream.
  cudaStream_t alloc_stream = nullptr;
  // Foreign-stream fences recorded by storage_record_stream (allocator-mutex
  // guarded); release_impl parks the block until they complete.
  std::vector<cudaEvent_t> fences;
  ~StorageImpl();
};
using Storage = std::shared_ptr<StorageImpl>;

/** Allocate nbytes through the caching allocator: CUDA on the current stream of
 *  device `device_index`, CPU via 64B-aligned posix_memalign (the c10 CPU
 *  allocator alignment). Throws c10::Error on cudaMalloc failure. */
Storage alloc_storage(int64_t nbytes, int device_index);

/** c10 recordStream equivalent: `stream` may still read/write the storage after
 *  the allocating stream's ordering ends. The block is event-fenced at free time
 *  and excluded from reuse until the events complete. */
void storage_record_stream(const Storage &storage, cudaStream_t stream);

/** Release every cached-but-unclaimed block whose fences have completed back to
 *  the driver. */
void allocator_empty_cache();

/** Allocator counters for the unit gate (cudaMalloc count proves the cache is
 *  actually serving, not just leaking through to the driver). */
struct AllocatorStats {
  long allocs = 0;
  long cuda_mallocs = 0;
  long cache_hits = 0;
  long record_stream = 0;
  long fenced_reuse_guards = 0;
};
const AllocatorStats &allocator_stats();

/** Zero-copy at::Tensor over storage: from_blob + keep-alive (the deleter holds
 *  the shared_ptr, so tensor death returns the block to the pool). `strides` are
 *  element units; sizes/strides must describe a view inside nbytes. Device and
 *  dtype ride the arguments - the memory format is carried by the strides
 *  themselves (ChannelsLast callers pass the CL strides). */
at::Tensor to_aten(const Storage &storage, at::IntArrayRef sizes,
                   at::IntArrayRef strides, at::ScalarType dtype);

/** Contiguous strides (element units) for `sizes`. */
std::vector<int64_t> contiguous_strides(at::IntArrayRef sizes);
/** ChannelsLast 2D strides for a 4-D `sizes` (the suggest_memory_format output
 *  layout of the cat/pad walk). */
std::vector<int64_t> channels_last_strides(at::IntArrayRef sizes);

}  // namespace draw
