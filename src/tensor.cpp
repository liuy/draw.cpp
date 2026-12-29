// Host side of the tensor foundation: the caching allocator and the to_aten
// shim. Layout mirrors the c10 contract production relies on (per-stream free
// lists, rounded size buckets, event-fenced foreign-stream reuse); see tensor.h
// for the design receipts.
#include "tensor.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace draw {
namespace {

constexpr int64_t kSmallBucket = 512;
constexpr int64_t kLargeBucket = int64_t{2} * 1024 * 1024;
constexpr int64_t kLargeThreshold = int64_t{1024} * 1024;

int64_t round_size(int64_t nbytes) {
  if (nbytes <= 0) return 0;
  // c10's bucket split: small pool rounds to 512B, large pool to 2MB multiples -
  // stable buckets keep the free list exact-matched and fragmentation bounded.
  if (nbytes <= kLargeThreshold) return (nbytes + kSmallBucket - 1) / kSmallBucket * kSmallBucket;
  return (nbytes + kLargeBucket - 1) / kLargeBucket * kLargeBucket;
}

struct FreeBlock {
  void *ptr;
  int64_t size;
  cudaStream_t stream;
  std::vector<cudaEvent_t> fences;  // recorded on foreign streams at record time
};

struct AllocatorState {
  std::mutex mu;
  // key = device_index, then per-stream free lists and the pending list.
  std::unordered_map<int, std::vector<FreeBlock>> free_;
  std::unordered_map<int, std::vector<FreeBlock>> pending_;
  AllocatorStats stats;
};

AllocatorState &state() {
  static AllocatorState s;
  return s;
}

// Move every pending block whose fences have all completed back to the free
// list. Called before allocations and by empty_cache.
void sweep_pending(AllocatorState &st) {
  for (auto &[device, blocks] : st.pending_) {
    std::vector<FreeBlock> remaining;
    for (auto &b : blocks) {
      bool done = true;
      for (auto ev : b.fences) {
        if (cudaEventQuery(ev) == cudaErrorNotReady) {
          done = false;
          break;
        }
      }
      if (done) {
        for (auto ev : b.fences) cudaEventDestroy(ev);
        b.fences.clear();
        st.free_[device].push_back(b);
      } else {
        remaining.push_back(b);
      }
    }
    blocks.swap(remaining);
  }
}

void release_impl(StorageImpl *s) {
  if (s->device_index < 0) {
    std::free(s->data);
    return;
  }
  if (!s->data) return;
  AllocatorState &st = state();
  const std::scoped_lock lock(st.mu);
  FreeBlock b{s->data, s->nbytes, s->alloc_stream, std::move(s->fences)};
  if (b.fences.empty()) {
    // No foreign-stream uses recorded: reuse on the allocating stream is safe.
    st.free_[s->device_index].push_back(b);
  } else {
    st.pending_[s->device_index].push_back(b);
    st.stats.fenced_reuse_guards++;
  }
}

}  // namespace

StorageImpl::~StorageImpl() { release_impl(this); }

Storage alloc_storage(int64_t nbytes, int device_index) {
  Storage s = std::make_shared<StorageImpl>();
  s->nbytes = round_size(nbytes);
  s->device_index = device_index;
  AllocatorState &st = state();
  if (device_index < 0) {
    if (s->nbytes > 0) {
      void *p = nullptr;
      if (posix_memalign(&p, 64, s->nbytes) != 0) {
        TORCH_CHECK(false, "draw CPU allocator: posix_memalign failed");
      }
      s->data = p;
    }
    st.stats.allocs++;
    return s;
  }
  cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(device_index)).stream();
  s->alloc_stream = stream;
  {
    const std::scoped_lock lock(st.mu);
    sweep_pending(st);
    auto &free_list = st.free_[device_index];
    for (size_t i = 0; i < free_list.size(); i++) {
      // c10's per-stream pool: a block may only be reused by allocations on its
      // own stream; foreign streams must have been fenced via record_stream.
      if (free_list[i].size >= s->nbytes && free_list[i].stream == stream) {
        s->data = free_list[i].ptr;
        s->nbytes = free_list[i].size;  // keep the whole block; slack stays reusable
        free_list.erase(free_list.begin() + static_cast<std::ptrdiff_t>(i));
        st.stats.cache_hits++;
        st.stats.allocs++;
        return s;
      }
    }
  }
  if (s->nbytes > 0) {
    C10_CUDA_CHECK(cudaMalloc(&s->data, s->nbytes));
    st.stats.cuda_mallocs++;
  }
  st.stats.allocs++;
  return s;
}

void storage_record_stream(const Storage &storage, cudaStream_t stream) {
  if (!storage || storage->device_index < 0 || !storage->data) return;
  if (stream == storage->alloc_stream) return;
  AllocatorState &st = state();
  const std::scoped_lock lock(st.mu);
  cudaEvent_t ev;
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  C10_CUDA_CHECK(cudaEventRecord(ev, stream));
  storage->fences.push_back(ev);
  st.stats.record_stream++;
}

void allocator_empty_cache() {
  AllocatorState &st = state();
  const std::scoped_lock lock(st.mu);
  sweep_pending(st);
  for (auto &[device, blocks] : st.free_) {
    for (auto &b : blocks) C10_CUDA_CHECK(cudaFree(b.ptr));
    blocks.clear();
  }
}

const AllocatorStats &allocator_stats() { return state().stats; }

at::Tensor to_aten(const Storage &storage, at::IntArrayRef sizes,
                   at::IntArrayRef strides, at::ScalarType dtype) {
  at::Device device = storage->device_index < 0
                          ? at::Device(at::kCPU)
                          : at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(storage->device_index));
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
