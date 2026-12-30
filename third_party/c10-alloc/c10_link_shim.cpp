// The c10 link shim (de-libtorch closing round): the out-of-line c10 symbols
// the vendored pool (third_party/c10-alloc) and the flash-attn kernel objects
// used to resolve from libc10.so/libc10_cuda.so, now provided in-tree so the
// production binary links no libtorch. The vendored allocator/flash sources
// stay verbatim; this file is new code, one definition per symbol the shim's
// nm inventory lists, with the ATen semantics the allocator path actually
// exercises (device/stream management, env reads, config parse with defaults,
// check-fail exceptions). Env-unset behavior matches the reference build:
// PYTORCH_ALLOC_CONF unset => AcceleratorAllocatorConfig defaults, streams
// default to the legacy stream (StreamId 0).
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <c10/core/AllocatorConfig.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/Stream.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/core/impl/GPUTrace.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/ApproximateClock.h>
#include <c10/util/Exception.h>
#include <c10/util/Gauge.h>
#include <c10/util/Logging.h>

namespace {

// The thread-local current CUDA device/stream pair (c10's own storage): the
// streams ride raw StreamIds (-1 = unset sentinel, like ATen's own table).
constexpr int kMaxDevices = 64;
thread_local int8_t tl_current_device = -1;
thread_local std::array<int64_t, kMaxDevices> tl_current_stream_ids{};

c10::cuda::CUDAStream stream_from_id(int64_t device_index, int64_t id) {
  return c10::cuda::CUDAStream(
      c10::cuda::CUDAStream::UNCHECKED,
      c10::Stream(c10::Stream::UNSAFE,
                  c10::Device(c10::DeviceType::CUDA,
                              static_cast<c10::DeviceIndex>(device_index)),
                  c10::StreamId(id)));
}

c10::cuda::CUDAStream default_stream(c10::DeviceIndex device) {
  // The legacy default stream is handle 0; ATen's pool slot 0 wraps the same
  // value (c10::Stream ctors are inline - no .so symbols involved).
  return stream_from_id(device, 0);
}

c10::DeviceIndex resolve_device(c10::DeviceIndex device_index) {
  if (device_index >= 0) return device_index;
  if (tl_current_device < 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    tl_current_device = static_cast<int8_t>(dev);
  }
  return tl_current_device;
}

}  // namespace

namespace c10 {

// ---------------------------------------------------------------------------
// Exceptions / warnings / logging (c10/util/Exception.cpp, Logging.cpp)
// ---------------------------------------------------------------------------

Error::Error(SourceLocation source_location, std::string msg) {
  std::ostringstream oss;
  if (source_location.function != nullptr) {
    oss << msg << " Exception raised from " << source_location.function << " at "
        << (source_location.file != nullptr ? source_location.file : "") << ":"
        << source_location.line;
  } else {
    oss << msg;
  }
  what_.ensure([&] { return oss.str(); });
  what_without_backtrace_ = oss.str();
  caller_ = nullptr;
}

Error::Error(const char *file, const uint32_t line, const char *condition,
             const std::string &msg, Backtrace backtrace, const void *caller) {
  std::ostringstream oss;
  oss << (condition != nullptr && *condition != '\0'
              ? std::string(condition) + " "
              : "")
      << msg << " [file " << (file != nullptr ? file : "") << ":" << line << "]";
  what_.ensure([&] { return oss.str(); });
  what_without_backtrace_ = oss.str();
  backtrace_ = std::move(backtrace);
  caller_ = caller;
}

Error::Error(std::string msg, Backtrace backtrace, const void *caller) {
  what_.ensure([&] { return msg; });
  what_without_backtrace_ = msg;
  backtrace_ = std::move(backtrace);
  caller_ = caller;
}

const Backtrace &Error::backtrace() const { return backtrace_; }

const char *Error::what() const noexcept {
  return what_.ensure([&] { return what_without_backtrace_; }).c_str();
}

ValueError::ValueError(SourceLocation source_location, std::string msg)
    : Error(std::move(msg)) {}

OutOfMemoryError::OutOfMemoryError(SourceLocation source_location, std::string msg)
    : Error(std::move(msg)) {}

NotImplementedError::NotImplementedError(SourceLocation source_location, std::string msg)
    : Error(std::move(msg)) {}

// c10::Allocator's key function (the only out-of-line non-pure virtual):
// defining it also emits the vtable/typeinfo the vendored allocator classes
// reference. Upstream body (c10/core/Allocator.cpp): a simple DataPtr is one
// whose context is the data pointer itself, no wrapper.
bool Allocator::is_simple_data_ptr(const DataPtr &data_ptr) const {
  return data_ptr.get_context() == data_ptr.get();
}

void Error::add_context(std::string msg) {
  context_.push_back(std::move(msg));
  what_without_backtrace_ = what_without_backtrace_ + " " + context_.back();
  what_.reset();
}

Warning::Warning(warning_variant_t type, const SourceLocation &source_location,
                 std::string msg, bool verbatim)
    : type_(std::move(type)), source_location_(source_location),
      msg_(std::move(msg)), verbatim_(verbatim) {}
Warning::Warning(warning_variant_t type, SourceLocation source_location,
                 const char *msg, bool verbatim)
    : type_(std::move(type)), source_location_(source_location), msg_(msg),
      verbatim_(verbatim) {}
Warning::Warning(warning_variant_t type, SourceLocation source_location,
                 ::c10::detail::CompileTimeEmptyString msg, bool verbatim)
    : type_(std::move(type)), source_location_(source_location), msg_(),
      verbatim_(verbatim) {}
Warning::warning_variant_t Warning::type() const { return type_; }
const SourceLocation &Warning::source_location() const {
  return source_location_;
}
const std::string &Warning::msg() const { return msg_; }
bool Warning::verbatim() const { return verbatim_; }

void warn(const Warning &warning) {
  // The warning handler chain: print to stderr like the default handler does.
  std::fprintf(stderr, "%s: %s\n",
               warning.type().index() == 0 ? "UserWarning" : "DeprecationWarning",
               warning.msg().c_str());
}

namespace WarningUtils {
namespace {
std::atomic<bool> g_warn_always{false};
}
bool get_warnAlways() noexcept(true) {
  return g_warn_always.load(std::memory_order_relaxed);
}
void set_warnAlways(bool setting) noexcept(true) {
  g_warn_always.store(setting, std::memory_order_relaxed);
}
}  // namespace WarningUtils

MessageLogger::MessageLogger(SourceLocation source_location, int severity,
                             bool exit_on_fatal)
    : severity_(severity), exit_on_fatal_(exit_on_fatal),
      source_location_(source_location) {}
MessageLogger::~MessageLogger() noexcept(false) {
  // The allocator's LOG paths (config parse diagnostics): stderr like the
  // default IsGoogleLogging=false handler.
  std::fprintf(stderr, "%s\n", stream_.str().c_str());
}
std::stringstream &MessageLogger::stream() { return stream_; }

namespace detail {
[[noreturn]] void torchCheckFail(const char *func, const char *file,
                                 uint32_t line, const std::string &msg) {
  Error error(msg);
  throw error;
}
[[noreturn]] void torchCheckFail(const char *func, const char *file,
                                 uint32_t line, const char *msg) {
  Error error(msg);
  throw error;
}
[[noreturn]] void torchInternalAssertFail(const char *func, const char *file,
                                          uint32_t line, const char *condMsg,
                                          const char *userMsg) {
  std::ostringstream oss;
  oss << condMsg << (userMsg != nullptr ? std::string(" ") + userMsg : "");
  throw Error(oss.str());
}
[[noreturn]] void torchInternalAssertFail(const char *func, const char *file,
                                          uint32_t line, const char *condMsg,
                                          const std::string &userMsg) {
  std::ostringstream oss;
  oss << condMsg << (userMsg.empty() ? "" : " " + userMsg);
  throw Error(oss.str());
}

void deleteNothing(void *) {}
}  // namespace detail

namespace utils {
std::optional<bool> check_env(const char *name) {
  std::optional<std::string> env = get_env(name);
  if (!env.has_value()) return std::nullopt;
  if (env.value() == "false" || env.value() == "0" || env.value() == "OFF" ||
      env.value() == "off") {
    return false;
  }
  return true;
}
std::optional<std::string> get_env(const char *name) noexcept {
  const char *v = std::getenv(name);
  if (v == nullptr) return std::nullopt;
  return std::string(v);
}
}  // namespace utils

namespace monitor {
namespace detail {
// GaugeImpl's definition lives in the .so's Gauge.cpp upstream; the shim owns
// it now (a no-backend gauge: record is a no-op, which is exactly what the
// reference does with no backend registered).
class GaugeImpl {};
GaugeImpl &gauge_null_impl() {
  static GaugeImpl impl;
  return impl;
}
}  // namespace detail
GaugeHandle::GaugeHandle(std::string_view key)
    : impl_(detail::gauge_null_impl()) {}
void GaugeHandle::record(int64_t value) {}
}  // namespace monitor

namespace impl {
std::atomic<const PyInterpreter *> GPUTrace::gpuTraceState{nullptr};
bool GPUTrace::haveState = false;
std::array<std::atomic<const DeviceGuardImplInterface *>,
           static_cast<size_t>(DeviceType::COMPILE_TIME_MAX_DEVICE_TYPES)>
    device_guard_impl_registry{};
}  // namespace impl

std::ostream &operator<<(std::ostream &stream, DeviceType type) {
  switch (type) {
    case DeviceType::CPU: return stream << "cpu";
    case DeviceType::CUDA: return stream << "cuda";
    default: return stream << "Unknown";
  }
}
std::ostream &operator<<(std::ostream &stream, const Device &device) {
  stream << device.type() << (device.index() >= 0
                                  ? std::to_string(device.index())
                                  : std::string());
  return stream;
}

ApproximateClockToUnixTimeConverter::ApproximateClockToUnixTimeConverter() = default;
std::function<time_t(approx_time_t)>
ApproximateClockToUnixTimeConverter::makeConverter() {
  // Ticks -> unix nanoseconds: calibrate both clocks once and interpolate.
  const time_t t0 = getTime();
  const auto unix0 = std::chrono::steady_clock::now().time_since_epoch();
  return [t0, unix0](time_t ticks) -> time_t {
    const auto delta = std::chrono::steady_clock::now().time_since_epoch() - unix0;
    return t0 + std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
  };
}

// ---------------------------------------------------------------------------
// AcceleratorAllocatorConfig (c10/core/AllocatorConfig.cpp): the config
// singleton the vendored allocator consults (max_split_size, roundup
// divisions...). Production never sets PYTORCH_ALLOC_CONF, so the defaults
// are the exercised path; the parse below mirrors the source's key set so an
// explicitly configured environment still lands in the same fields.
// ---------------------------------------------------------------------------

namespace CachingAllocator {

AcceleratorAllocatorConfig::AcceleratorAllocatorConfig() {
  max_non_split_rounding_size_.store(std::numeric_limits<size_t>::max(),
                                     std::memory_order_relaxed);
}

AcceleratorAllocatorConfig &AcceleratorAllocatorConfig::instance() {
  static AcceleratorAllocatorConfig *config = [] {
    auto *c = new AcceleratorAllocatorConfig();
    std::optional<std::string> env = c10::utils::get_env("PYTORCH_ALLOC_CONF");
    if (!env.has_value()) env = c10::utils::get_env("PYTORCH_CUDA_ALLOC_CONF");
    if (env.has_value()) c->parseArgs(env.value());
    return c;
  }();
  return *config;
}

const std::unordered_set<std::string> &AcceleratorAllocatorConfig::getKeys() {
  static const std::unordered_set<std::string> keys = {
      "large_segment_size_mb", "max_split_size_mb",
      "max_non_split_rounding_mb", "garbage_collection_threshold",
      "roundup_power2_divisions", "expandable_segments",
      "pinned_use_background_threads", "pinned_max_round_size_mb",
      "pinned_max_cached_size_mb"};
  return keys;
}

size_t AcceleratorAllocatorConfig::parseLargeSegmentSize(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  large_segment_size_.store(tokenizer.toSizeT(++i) << 20, std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parseMaxSplitSize(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  const size_t size = tokenizer.toSizeT(++i);
  max_split_size_.store(size > 0 ? size << 20 : std::numeric_limits<size_t>::max(),
                        std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parseMaxNonSplitRoundingSize(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  const size_t size = tokenizer.toSizeT(++i);
  max_non_split_rounding_size_.store(
      size > 0 ? size << 20 : std::numeric_limits<size_t>::max(),
      std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parseGarbageCollectionThreshold(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  garbage_collection_threshold_.store(tokenizer.toDouble(++i),
                                      std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parseRoundUpPower2Divisions(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  ++i;  // the '[' or the single value token
  if (!tokenizer.checkToken(i, "[")) {
    roundup_power2_divisions_.push_back(tokenizer.toSizeT(i));
    return i;
  }
  while (++i < tokenizer.size() && !tokenizer.checkToken(i, "]")) {
    const size_t first = tokenizer.toSizeT(i++);
    tokenizer.checkToken(i++, ":");
    const size_t second = tokenizer.toSizeT(i);
    if (first == 0) {
      roundup_power2_divisions_.push_back(first);
      roundup_power2_divisions_.push_back(second);
    } else if (first == 1) {
      roundup_power2_divisions_.push_back(first);
      roundup_power2_divisions_.push_back(second);
    } else {
      roundup_power2_divisions_.push_back(
          static_cast<size_t>(63 - std::countl_zero(first)));
      roundup_power2_divisions_.push_back(second);
    }
  }
  return i;
}
size_t AcceleratorAllocatorConfig::parseExpandableSegments(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  use_expandable_segments_.store(tokenizer.toBool(++i), std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parsePinnedUseBackgroundThreads(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  pinned_use_background_threads_.store(tokenizer.toBool(++i),
                                       std::memory_order_relaxed);
  return i;
}
size_t AcceleratorAllocatorConfig::parsePinnedMaxRoundThreshold(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  const size_t size = tokenizer.toSizeT(++i);
  pinned_max_round_threshold_ =
      size > 0 ? size << 20 : std::numeric_limits<size_t>::max();
  return i;
}
size_t AcceleratorAllocatorConfig::parsePinnedMaxCachedSize(
    const ConfigTokenizer &tokenizer, size_t i) {
  tokenizer.checkToken(++i, ":");
  const size_t size = tokenizer.toSizeT(++i);
  pinned_max_cached_size_ =
      size > 0 ? size << 20 : std::numeric_limits<size_t>::max();
  return i;
}

void AcceleratorAllocatorConfig::parseArgs(const std::string &env) {
  const ConfigTokenizer tokenizer(env);
  size_t i = 0;
  const std::unordered_set<std::string> &keys = getKeys();
  while (i < tokenizer.size()) {
    const std::string key = tokenizer[i];
    if (key == "large_segment_size_mb") {
      i = parseLargeSegmentSize(tokenizer, i);
    } else if (key == "max_split_size_mb") {
      i = parseMaxSplitSize(tokenizer, i);
    } else if (key == "max_non_split_rounding_mb") {
      i = parseMaxNonSplitRoundingSize(tokenizer, i);
    } else if (key == "garbage_collection_threshold") {
      i = parseGarbageCollectionThreshold(tokenizer, i);
    } else if (key == "roundup_power2_divisions") {
      i = parseRoundUpPower2Divisions(tokenizer, i);
    } else if (key == "expandable_segments") {
      i = parseExpandableSegments(tokenizer, i);
    } else if (key == "pinned_use_background_threads") {
      i = parsePinnedUseBackgroundThreads(tokenizer, i);
    } else if (key == "pinned_max_round_size_mb") {
      i = parsePinnedMaxRoundThreshold(tokenizer, i);
    } else if (key == "pinned_max_cached_size_mb") {
      i = parsePinnedMaxCachedSize(tokenizer, i);
    } else if (keys.find(key) != keys.end()) {
      i = tokenizer.skipKey(i);
    } else {
      TORCH_CHECK_VALUE(false, "Unrecognized key '", key,
                        "' in allocator config.");
    }
    if (i + 1 < tokenizer.size()) tokenizer.checkToken(++i, ",");
  }
  const std::scoped_lock lock(last_allocator_settings_mutex_);
  last_allocator_settings_ = env;
}

size_t AcceleratorAllocatorConfig::roundup_power2_divisions(size_t size) {
  // The division lookup: divisions_[log2(size)] with the trailing ">= "
  // bucket. An unset config returns 0 - round_size's `divisions > 1` gate
  // then keeps the plain 512-byte rounding (the ATen default).
  const auto &divisions = instance().roundup_power2_divisions_;
  if (divisions.empty()) return 0;
  size_t log_size = static_cast<size_t>(63 - std::countl_zero(size));
  for (size_t i = 0; i + 1 < divisions.size(); i += 2) {
    if (divisions[i] == 0) {
      if (size <= (size_t{1} << (log_size))) {
        return divisions[i + 1];
      }
    } else if (divisions[i] == 1) {
      return divisions[i + 1];
    } else if (divisions[i] == log_size) {
      return divisions[i + 1];
    }
  }
  return 0;
}

void reportMemoryUsageToProfiler(void *ptr, int64_t alloc_size, size_t total_allocated,
                                 size_t total_reserved, c10::Device device) {}
void reportOutOfMemoryToProfiler(int64_t size, size_t total_allocated,
                                 size_t total_reserved, c10::Device device) {}

}  // namespace CachingAllocator

// The c10-level forwards the allocator's trace points ride.
void reportMemoryUsageToProfiler(void *ptr, int64_t alloc_size,
                                 size_t total_allocated, size_t total_reserved,
                                 c10::Device device) {}
void reportOutOfMemoryToProfiler(int64_t size, size_t total_allocated,
                                 size_t total_reserved, c10::Device device) {}

// c10::DeviceAllocator base (c10/core/CachingDeviceAllocator.h): the vtable
// anchor the vendored CUDAAllocator derives through.
DeviceAllocator::DeviceAllocator() = default;
DeviceAllocator::~DeviceAllocator() = default;

}  // namespace c10

namespace c10::cuda {

std::atomic<CUDACachingAllocator::CUDAAllocator *> CUDACachingAllocator::allocator{nullptr};

DeviceIndex device_count() noexcept {
  static DeviceIndex count = [] {
    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess) return static_cast<DeviceIndex>(0);
    return static_cast<DeviceIndex>(dev_count);
  }();
  return count;
}

cudaError_t GetDeviceCount(int *dev_count) {
  return cudaGetDeviceCount(dev_count);
}

cudaError_t GetDevice(DeviceIndex *device) {
  int dev = 0;
  const cudaError_t err = cudaGetDevice(&dev);
  if (err == cudaSuccess) {
    tl_current_device = static_cast<int8_t>(dev);
    *device = static_cast<DeviceIndex>(dev);
  }
  return err;
}

cudaError_t SetDevice(DeviceIndex device, const bool force) {
  if (device < 0 || device >= device_count()) {
    return cudaErrorInvalidDevice;
  }
  tl_current_device = device;
  return cudaSetDevice(static_cast<int>(device));
}

cudaError_t MaybeSetDevice(DeviceIndex device) {
  // The lazy primary-context touch: set only when the requested device
  // differs from the current one.
  if (device < 0) {
    DeviceIndex current = -1;
    return GetDevice(&current);
  }
  if (device == tl_current_device) return cudaSuccess;
  return SetDevice(device);
}

DeviceIndex ExchangeDevice(DeviceIndex device) {
  const DeviceIndex prev =
      tl_current_device >= 0 ? tl_current_device : resolve_device(-1);
  tl_current_device = device;
  cudaSetDevice(static_cast<int>(device));
  return prev;
}

DeviceIndex current_device() {
  DeviceIndex cur = -1;
  GetDevice(&cur);
  return cur;
}

void device_synchronize() { cudaDeviceSynchronize(); }

bool hasPrimaryContext(DeviceIndex device_index) {
  cudaDeviceProp prop{};
  return cudaGetDeviceProperties(&prop, static_cast<int>(device_index)) ==
         cudaSuccess;
}

CUDAStream getDefaultCUDAStream(DeviceIndex device_index) {
  return default_stream(resolve_device(device_index));
}

CUDAStream getCurrentCUDAStream(DeviceIndex device_index) {
  const DeviceIndex device = resolve_device(device_index);
  if (device < 0 || static_cast<size_t>(device) >= kMaxDevices) {
    return default_stream(device);
  }
  const int64_t id = tl_current_stream_ids[static_cast<size_t>(device)];
  if (id == -1) {
    return default_stream(device);
  }
  return stream_from_id(device, id);
}

void setCurrentCUDAStream(CUDAStream stream) {
  const DeviceIndex device = stream.device_index();
  if (device >= 0 && static_cast<size_t>(device) < kMaxDevices) {
    tl_current_stream_ids[static_cast<size_t>(device)] =
        static_cast<int64_t>(stream.id());
  }
}

CUDAStream getStreamFromPool(const bool isHighPriority, DeviceIndex device) {
  // The pool streams (32-per-device round robin in ATen): the vendored
  // allocator's only use is the cudaMallocAsync backend's sync helper, a
  // configuration production never takes. One lazily-created non-default
  // stream per device covers the call shape.
  static std::array<cudaStream_t, kMaxDevices> pool_streams{};
  const DeviceIndex device_index = resolve_device(device);
  if (device_index < 0 || static_cast<size_t>(device_index) >= pool_streams.size()) {
    return default_stream(device_index);
  }
  if (pool_streams[static_cast<size_t>(device_index)] == nullptr) {
    cudaStreamCreateWithFlags(&pool_streams[static_cast<size_t>(device_index)],
                              cudaStreamNonBlocking);
  }
  return stream_from_id(device_index,
                        reinterpret_cast<int64_t>(
                            pool_streams[static_cast<size_t>(device_index)]));
}

CUDAStream getStreamFromPool(const int priority, DeviceIndex device) {
  return getStreamFromPool(/*isHighPriority=*/false, device);
}

CUDAStream getStreamFromExternal(cudaStream_t stream, DeviceIndex device_index) {
  // Upstream (c10/cuda/CUDAStream.cpp): a pure wrap - the raw cudaStream_t
  // rides the StreamId verbatim and the id table is untouched, so an external
  // (capture-side or foreign) stream is never created, recorded or destroyed
  // by c10; CUDAStream::stream() resolves it back for the pool's recordStream.
  return stream_from_id(device_index, reinterpret_cast<int64_t>(stream));
}

cudaStream_t CUDAStream::stream() const {
  return reinterpret_cast<cudaStream_t>(id());
}

bool CUDAStream::query() const {
  const cudaError_t err = cudaStreamQuery(stream());
  if (err == cudaErrorNotReady) return false;
  c10_cuda_check_implementation(static_cast<int32_t>(err), __FILE__,
                                __func__, __LINE__, false);
  return true;
}

void CUDAStream::synchronize() const {
  c10_cuda_check_implementation(
      static_cast<int32_t>(cudaStreamSynchronize(stream())), __FILE__,
      __func__, __LINE__, false);
}

std::ostream &operator<<(std::ostream &stream, const CUDAStream &s) {
  return stream << "<CUDA stream " << s.id() << ">";
}

CUDAErrorLogCapture::CUDAErrorLogCapture() noexcept = default;

void c10_cuda_check_implementation(
    const int32_t err, const char *filename, const char *function_name,
    const uint32_t line_number, const bool include_device_assertions,
    CUDAErrorLogCapture *error_log) {
  (void)include_device_assertions;
  (void)error_log;
  if (err == cudaSuccess) return;
  const char *cuda_err_str = cudaGetErrorString(static_cast<cudaError_t>(err));
  std::ostringstream oss;
  oss << "CUDA error: " << cuda_err_str;
  throw c10::Error(oss.str());
}

}  // namespace c10::cuda
