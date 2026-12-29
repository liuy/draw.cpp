// The de-libtorch tensor foundation (rounds 10-11, implementation state per
// docs/de-libtorch.md section 2): a ref-counted byte Storage allocated through
// the vendored c10 CUDACachingAllocator, plus the to_aten shim that hands the
// bytes to ATen zero-copy via at::from_blob. Migrated creation/layout ops
// allocate their outputs here, so ATen's own pool stops seeing them; the
// strided-view own-Tensor class and the reverse from_aten borrow land with the
// closing round's signature switch (their consumers only exist once op
// signatures move).
//
// The allocator IS c10's (third_party/c10-alloc, pytorch v2.14.0 tag, BSD-3,
// namespace-rewritten to draw::cudapool so it coexists with the .so's own
// instance): block splitting within segments, the c10 recordStream protocol,
// the c10 OOM walk, and the graph-pool protocol (beginAllocateToPool) are all
// upstream behavior - the hand-rolled round-10 pool (whole-block first-fit,
// no splitting) fragmented against the .so's pool and produced the dual-pool
// OOM of the round-11 base-capture scenario. Coexistence: at::empty keeps
// allocating on the .so's instance (at::cuda::getCUDADeviceAllocator reads
// the .so's atomic, not the registry), so both pools live until the libtorch
// link is deleted; our OOM wrapper cross-drains the .so's pool (emptyCache)
// before failing, and allocator_empty_cache drains both (callers do the ATen
// side themselves - see ComponentStore::enter).
//
// The TE side-stream prefetch trap (AGENTS.md cross-stream memcpy entry) is
// why the record_stream surface exists: storage_record_stream is the exact
// c10 recordStream walk over the vendored instance.
//
// Allocations inside a CUDA graph capture: the vendored allocator handles
// them natively (cudaMallocMaybeCapturing runs under relaxed capture, and
// cached free blocks serve without any CUDA call), so the round-10 warmup
// dance is no longer load-bearing for capture safety. A capture-scoped graph
// pool (beginAllocateToPool on the vendored instance) remains a closing-round
// item - the protocol is vendored and unused until then.
#pragma once

#include <cuda_runtime.h>

#include <ATen/ATen.h>
#include <c10/core/Allocator.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace draw {

struct StorageImpl {
  // CUDA: the DataPtr from the vendored pool owns the block - its deleter
  // (local_raw_delete) returns it to the pool's free lists on destruction.
  // CPU: null DataPtr, bytes owned by data (posix_memalign / std::free).
  c10::DataPtr dp;
  void *data = nullptr;
  int64_t nbytes = 0;
  // -1 = CPU, >= 0 = CUDA device ordinal.
  int device_index = -1;
  // The stream the block was born on (CPU: nullptr); same-stream
  // record_stream calls are skipped like ATen call sites skip them.
  cudaStream_t alloc_stream = nullptr;
  // Set by storage_record_stream: release-time fence-guard accounting for
  // allocator_stats (the vendored allocator tracks the real stream_uses on
  // the block itself).
  bool foreign_stream_recorded = false;
  ~StorageImpl();
};
using Storage = std::shared_ptr<StorageImpl>;

/** Allocate nbytes through the vendored caching allocator: CUDA on the
 *  current stream of device `device_index` (its own OOM walk runs first; on
 *  failure the wrapper cross-drains ATen's pool and retries once), CPU via
 *  64B-aligned posix_memalign (the c10 CPU allocator alignment). Throws
 *  c10::Error on allocation failure. */
Storage alloc_storage(int64_t nbytes, int device_index);

/** c10 recordStream over the vendored instance: `stream` may still read/write
 *  the storage after the allocating stream's ordering ends. The block's
 *  stream_uses are event-fenced at free time and excluded from reuse until
 *  the events complete. */
void storage_record_stream(const Storage &storage, cudaStream_t stream);

/** The vendored pool's emptyCache: every free block is released back to the
 *  driver. Drains only this pool - ATen's is a separate instance
 *  (c10::cuda::CUDACachingAllocator::emptyCache, callers decide when). */
void allocator_empty_cache();

/** Allocator counters for the unit gate (cudaMalloc count proves the cache is
 *  actually serving, not just leaking through to the driver). cuda_mallocs
 *  sums the vendored pool's num_device_alloc across devices; cache_hits
 *  counts allocations served without device-alloc growth. */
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
