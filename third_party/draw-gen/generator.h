// The draw.cpp generators (de-libtorch closing round): the MT19937 CPU
// generator and the Philox CUDA generator, replicating the state semantics of
// ATen's CPUGeneratorImpl / CUDAGeneratorImpl - the parts the bit-level RNG
// receipts pin - with the graph-capture branches dropped (randn inside a
// capture is thrown unsupported; capture is scoped to the DiT forward, which
// draws no noise). Engine = the vendored mt19937.h (pytorch's own file);
// philox_cuda_state returns {seed, old_offset} and advances the offset exactly
// like CUDAGeneratorState::increase. Default seed 67280421310721 =
// c10/core/GeneratorImpl.h's default_rng_seed_val.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>

#include "mt19937.h"

namespace draw {

constexpr uint64_t kDefaultRngSeed = 67280421310721ULL;

class CPUGenerator {
 public:
  explicit CPUGenerator(uint64_t seed = kDefaultRngSeed) { set_current_seed(seed); }

  // CPUGeneratorImpl::random(): the engine's next 32-bit word (the bit-level
  // contract of normal_fill's uniform_real feed).
  uint32_t random() { return engine_(); }

  uint64_t current_seed() const { return seed_; }
  void set_current_seed(uint64_t seed) {
    seed_ = seed;
    engine_ = at::mt19937(seed);
    next_float_normal_sample_.reset();
    next_double_normal_sample_.reset();
  }
  at::mt19937 &engine() { return engine_; }
  void set_engine(at::mt19937 engine) { engine_ = std::move(engine); }

  std::mutex mutex_;

 private:
  at::mt19937 engine_;
  uint64_t seed_ = kDefaultRngSeed;
  std::optional<float> next_float_normal_sample_;
  std::optional<double> next_double_normal_sample_;
};

/** The shared (seed, philox offset) pair CUDAGeneratorImpl keeps behind an
 *  intrusive_ptr: cloned generators share the state, so the offset advances
 *  jointly. */
struct CUDAGeneratorState {
  uint64_t seed_ = kDefaultRngSeed;
  std::atomic<uint64_t> philox_offset_per_thread_{0};

  void increase(uint64_t increment) {
    philox_offset_per_thread_.fetch_add(increment, std::memory_order_relaxed);
  }
};

class CUDAGenerator {
 public:
  explicit CUDAGenerator(int device_index = -1,
                         std::shared_ptr<CUDAGeneratorState> state = nullptr)
      : state_(state ? std::move(state) : std::make_shared<CUDAGeneratorState>()),
        device_index_(device_index) {}

  uint64_t current_seed() const { return state_->seed_; }
  void set_current_seed(uint64_t seed) {
    state_->seed_ = seed;
    state_->philox_offset_per_thread_.store(0, std::memory_order_relaxed);
  }
  uint64_t philox_offset_per_thread() const {
    return state_->philox_offset_per_thread_.load(std::memory_order_relaxed);
  }
  void set_philox_offset_per_thread(uint64_t offset) {
    state_->philox_offset_per_thread_.store(offset, std::memory_order_relaxed);
  }

  /** CUDAGeneratorImpl::philox_cuda_state's capture-free branch: return the
   *  (seed, offset) the kernel consumes, then advance the offset by
   *  `increment` (the pairwise-kernel launch counter). */
  std::pair<uint64_t, uint64_t> philox_cuda_state(uint64_t increment) {
    const uint64_t offset =
        state_->philox_offset_per_thread_.fetch_add(increment, std::memory_order_relaxed);
    return {state_->seed_, offset};
  }

  std::mutex mutex_;
  std::shared_ptr<CUDAGeneratorState> state_;
  int device_index_ = -1;
};

/** at::manual_seed: seeds the default CPU generator and every default CUDA
 *  generator (the ATen walk re-seeds the CUDA side through the same call). */
void manual_seed_all(uint64_t seed);

const std::shared_ptr<CPUGenerator> &default_cpu_generator();
const std::shared_ptr<CUDAGenerator> &default_cuda_generator(int device_index);
std::shared_ptr<CUDAGenerator> make_cuda_generator(int device_index);

}  // namespace draw
