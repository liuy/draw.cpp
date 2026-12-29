// Host side of the tensor foundation: the vendored c10 allocator front end and
// the to_aten shim. The pool is third_party/c10-alloc (pytorch v2.14.0,
// namespace draw::cudapool); this file adapts the Storage interface onto it
// (allocate / recordStream / emptyCache), performs the single-pool takeover
// (pool_lazy_init stores the vendored instance into the .so's allocator
// atomic, so at::empty lands here too), and drains the dormant .so pool at
// phase boundaries and on OOM.
#include "tensor.h"

#include <ATen/cuda/CUDAContext.h>
#include <CUDACachingAllocator.h>  // the vendored draw::cudapool header

#include <c10/cuda/CUDACachingAllocator.h>  // the .so's instance: cross-drain
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/irange.h>
#include <cstdlib>
#include <mutex>

namespace draw {
namespace {

struct State {
  std::mutex mu;  // serializes lazy init and the stats counters
  AllocatorStats stats;
};

State &state() {
  static State s;
  return s;
}

draw::cudapool::CUDAAllocator *pool() { return draw::cudapool::get(); }

// The .so's own allocator instance, saved before the takeover. Post-store its
// pool only holds pre-store allocations (weights uploaded before the first
// migrated op ran); their frees park in its cache, and nothing else reaches
// it - the inline c10::cuda::CUDACachingAllocator::emptyCache() resolves
// through the swapped atomic into OUR pool. Draining it needs this saved
// pointer (phase boundaries and the OOM walk both do).
c10::cuda::CUDACachingAllocator::CUDAAllocator *aten_pool = nullptr;

/** Single-pool takeover: at::empty resolves its allocator through the .so's
 *  atomic (at::cuda::getCUDADeviceAllocator -> CUDACachingAllocator::get(),
 *  NOT the SetAllocator registry), so storing the vendored instance there
 *  makes every CUDA allocation in the process - ours and ATen's - land in the
 *  vendored pool. The alternative (two coexisting pools, ours and the .so's)
 *  was measured at ~1 GB higher peak in the flux3 base scenario: each pool
 *  caches its own churn and neither can serve the other's free blocks (the
 *  dual-pool fragmentation this round exists to remove).
 *
 *  Layout equivalence, the reason the cast is sound: the vendored
 *  CUDAAllocator interface is the verbatim upstream class - same base
 *  (c10::DeviceAllocator), same virtual declarations in the same order,
 *  compiled by the same gcc against the same c10 headers - so its vtable
 *  matches the .so's slot for slot and every virtual the .so calls
 *  (raw_alloc / free / recordStream / beginAllocateToPool / emptyCache)
 *  dispatches into the vendored implementation. Runtime canary: the full
 *  bit-level suite and the six e2e anchors; a mismatch would fail loudly,
 *  not silently. Tensors allocated before the store keep the .so's deleter
 *  and free into its (now dormant) instance, which the phase boundaries and
 *  the OOM walk drain through the saved pointer above; the graph-pool
 *  protocol and the OOM walk become process-wide single-pool semantics. */
void pool_lazy_init() {
  static bool inited = false;
  if (inited) return;
  draw::cudapool::init(c10::cuda::device_count());
  aten_pool = c10::cuda::CUDACachingAllocator::get();
  c10::cuda::CUDACachingAllocator::allocator.store(
      reinterpret_cast<c10::cuda::CUDACachingAllocator::CUDAAllocator *>(
          draw::cudapool::get()));
  inited = true;
}

/** The vendored pool's own OOM walk released this pool's cache before
 *  throwing; the dormant .so pool may still be holding pre-store frees (the
 *  t2i-then-i2i pattern: the first case's weights, cached at its scope exit),
 *  so release that too and retry once - the single-pool world the acceptance
 *  shapes were sized against would have released those blocks in the same
 *  walk. */
c10::DataPtr pool_allocate(int64_t nbytes) {
  try {
    return pool()->allocate(static_cast<size_t>(nbytes));
  } catch (const c10::OutOfMemoryError &) {
    if (aten_pool != nullptr) aten_pool->emptyCache();
    return pool()->allocate(static_cast<size_t>(nbytes));
  }
}

long pool_device_allocs() {
  long total = 0;
  if (!pool()->initialized()) return total;
  for (const auto i : c10::irange(c10::cuda::device_count())) {
    total += pool()->getDeviceStats(static_cast<c10::DeviceIndex>(i))
                 .num_device_alloc;
  }
  return total;
}

void release_impl(StorageImpl *s) {
  if (s->device_index < 0) {
    std::free(s->data);
    return;
  }
  // dp's deleter (local_raw_delete) is the whole CUDA release path: the block
  // returns to the pool's free lists, event-fenced if record_stream marked it.
  if (s->foreign_stream_recorded) state().stats.fenced_reuse_guards++;
}

}  // namespace

StorageImpl::~StorageImpl() { release_impl(this); }

Storage alloc_storage(int64_t nbytes, int device_index) {
  Storage s = std::make_shared<StorageImpl>();
  s->nbytes = nbytes;
  s->device_index = device_index;
  if (device_index < 0) {
    if (nbytes > 0) {
      void *p = nullptr;
      if (posix_memalign(&p, 64, static_cast<size_t>(nbytes)) != 0) {
        TORCH_CHECK(false, "draw CPU allocator: posix_memalign failed");
      }
      s->data = p;
    }
    return s;
  }
  {
    const std::scoped_lock lock(state().mu);
    pool_lazy_init();
  }
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  const cudaStream_t stream =
      c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index))
          .stream();
  s->alloc_stream = stream;
  const long before = pool_device_allocs();
  s->dp = pool_allocate(nbytes);
  s->data = s->dp.get();
  const long after = pool_device_allocs();
  const std::scoped_lock lock(state().mu);
  state().stats.allocs++;
  state().stats.cuda_mallocs = after;
  if (after == before) state().stats.cache_hits++;
  return s;
}

void storage_record_stream(const Storage &storage, cudaStream_t stream) {
  if (!storage || storage->device_index < 0 || !storage->dp) return;
  if (stream == storage->alloc_stream) return;
  const c10::cuda::CUDAStream cuda_stream = c10::cuda::getStreamFromExternal(
      stream, static_cast<c10::DeviceIndex>(storage->device_index));
  draw::cudapool::recordStream(storage->dp, cuda_stream);
  storage->foreign_stream_recorded = true;
  const std::scoped_lock lock(state().mu);
  state().stats.record_stream++;
}

void allocator_empty_cache() {
  draw::cudapool::emptyCache();
  // The dormant .so pool: the inline c10::cuda::CUDACachingAllocator::emptyCache()
  // resolves through the swapped atomic into the vendored pool, so the pre-store
  // frees parked there need the saved pointer. Pre-takeover calls (before any
  // migrated allocation ran) still hit the .so's instance directly.
  if (aten_pool != nullptr) aten_pool->emptyCache();
}

const AllocatorStats &allocator_stats() {
  state().stats.cuda_mallocs = pool_device_allocs();
  return state().stats;
}

at::Tensor to_aten(const Storage &storage, at::IntArrayRef sizes,
                   at::IntArrayRef strides, at::ScalarType dtype) {
  at::Device device = storage->device_index < 0
                          ? at::Device(at::kCPU)
                          : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(storage->device_index));
  if (storage->data == nullptr) {
    // from_blob introspects the pointer for CUDA targets (getDeviceFromPtr)
    // and rejects null. ATen's own 0-byte empties carry a null DataPtr with no
    // introspection and take no block from the pool - route the same way.
    // (The round-10 pool instead matched 0-byte requests against every free
    // block and returned a real pointer - cache-state-dependent behavior that
    // held a whole block hostage for an empty tensor.)
    return at::empty_strided(sizes, strides,
                             at::TensorOptions().dtype(dtype).device(device));
  }
  at::Tensor t = at::from_blob(
      storage->data, sizes, strides,
      [storage](void *) mutable {},  // keep-alive: tensor death releases the block
      at::TensorOptions().dtype(dtype).device(device));
  return t;
}

std::vector<int64_t> contiguous_strides(at::IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size());
  int64_t acc = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; i--) {
    strides[i] = acc;
    acc *= sizes[i];
  }
  return strides;
}

std::vector<int64_t> channels_last_strides(at::IntArrayRef sizes) {
  // c10 get_channels_last_strides_2d, verbatim (no zero-size special case - the
  // A/B test pins these strides against at::empty's CL allocation).
  TORCH_CHECK(sizes.size() == 4, "channels_last_strides: 4-D sizes only");
  std::vector<int64_t> strides(4);
  strides[1] = 1;
  strides[3] = strides[1] * sizes[1];
  strides[2] = strides[3] * sizes[3];
  strides[0] = strides[2] * sizes[2];
  return strides;
}

}  // namespace draw
