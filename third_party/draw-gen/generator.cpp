#include "generator.h"

#include <array>

namespace draw {
namespace {
std::array<std::shared_ptr<CUDAGenerator>, 64> &cuda_defaults() {
  static std::array<std::shared_ptr<CUDAGenerator>, 64> s;
  return s;
}
std::mutex &cuda_defaults_mu() {
  static std::mutex m;
  return m;
}
}  // namespace

void manual_seed_all(uint64_t seed) {
  default_cpu_generator()->set_current_seed(seed);
  const std::scoped_lock lock(cuda_defaults_mu());
  for (auto &g : cuda_defaults()) {
    if (g) g->set_current_seed(seed);
  }
}

const std::shared_ptr<CPUGenerator> &default_cpu_generator() {
  static std::shared_ptr<CPUGenerator> g =
      std::make_shared<CPUGenerator>(kDefaultRngSeed);
  return g;
}

const std::shared_ptr<CUDAGenerator> &default_cuda_generator(int device_index) {
  const int idx = device_index < 0 ? 0 : device_index;
  const std::scoped_lock lock(cuda_defaults_mu());
  auto &slot = cuda_defaults()[static_cast<size_t>(idx)];
  if (!slot) slot = std::make_shared<CUDAGenerator>(idx);
  return slot;
}

std::shared_ptr<CUDAGenerator> make_cuda_generator(int device_index) {
  // torch.Generator(device=...): a fresh state (own seed/offset pair), not a
  // shared default - the o1 noise generator seeds it before first use.
  return std::make_shared<CUDAGenerator>(device_index);
}

}  // namespace draw
