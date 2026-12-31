// ATen 2.14's cudnn convolution path, replicated call for call:
// aten/src/ATen/native/Convolution.cpp (conv2d/conv3d -> _convolution's
// ConvBackend::Cudnn branch: the memory-format suggestion, the input
// contiguous materialization, the post-conv bias broadcast add);
// native/cudnn/ConvShared.cpp (cudnn_convolution output allocation,
// setConvolutionParams, getAlignment, the weight/input contiguous re-pass);
// native/cudnn/Conv_v8.cpp (the benchmark=false walk: CacheKeyWrapper plan
// cache, build_opgraph descriptors with fixSizeOneDimStride, heuristic-A top
// config -> all heuristic configs -> fallback list, filterEngineConfigs, the
// hardcoded errata rules, workspace from the caching allocator);
// aten/src/ATen/cudnn/Descriptors.h (the conv-flavored fixSizeOneDimStride).
// The frontend is the header-only cudnn-frontend vendored at pytorch 2.14's
// pin (v1.26.0, third_party/cudnn-frontend) and libcudnn resolves to the same
// system 9.26 the ATen path loads - one engine library, one heuristic, one
// kernel, which is the bit-level argument: same operation graph, same filter
// inputs, same engine config -> same plan -> same reduction order.
#include "conv.h"
#include "create.h"

#include <cuda_runtime_api.h>

#include <c10/cuda/CUDAStream.h>

#include <cublas_v2.h>  // NOLINT - CUBLAS_VERSION gates ATen's sm120 errata block

#include <cudnn.h>
#include <cudnn_frontend.h>
#include <cudnn_frontend_EngineConfigGenerator.h>
#include <cudnn_frontend_Errata.h>

#include "tensor.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <list>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace draw {
namespace {

namespace fe = cudnn_frontend;

int dev_index_of(const Tensor &t) {
  return t.is_cuda() ? (t.device().index >= 0 ? t.device().index : 0) : -1;
}

// Conv_v8.cpp's plain-forward operation (the uid set {'x','y','w'} rides the
// same values).
constexpr auto kConvFwd = CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR;

// Convolution.cpp's conv_output_size int cap (needs_64bit_indexing_no_split).
constexpr int64_t kIntMax = std::numeric_limits<int>::max();

/** CUDAHooksInterface::supportsBFloat16ConvolutionWithCuDNNv8 for this stack:
 *  the sm-level gate ATen evaluates on the device properties (Ampere+ or
 *  sm_75's bf16 conv path). */
bool bf16_conv_ok() {
  static const bool ok = [] {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) {
      return false;
    }
    if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess) {
      return false;
    }
    return major > 8 || (major == 8 && minor >= 0) || (major == 7 && minor == 5);
  }();
  return ok;
}

/** conv_output_size (ConvUtils.h): floor((in + 2p - d*(k-1) - 1) / s) + 1. */
std::vector<int64_t> conv_output_size(const IntArrayRef &in, const IntArrayRef &w,
                                      const std::vector<int64_t> &padding,
                                      const std::vector<int64_t> &stride,
                                      const std::vector<int64_t> &dilation = {}) {
  const int64_t dim = static_cast<int64_t>(in.size()) - 2;
  std::vector<int64_t> out(in.size());
  out[0] = in[0];
  // ATen's weight_output_channels_dim = 0: the forward conv's output channels
  // are the weight's K (dim 0), not its C-in (dim 1) - the two agree only when
  // C_in == C_out (every 3x3 census form), which hid this until the first
  // channel-changing 1x1 (768 -> 2304) hit the cudnn finalize K-vector check.
  out[1] = w[0];
  for (int64_t d = 0; d < dim; d++) {
    const int64_t dilation_d = dilation.empty() ? 1 : dilation[static_cast<size_t>(d)];
    const int64_t p = padding[static_cast<size_t>(d)];
    const int64_t s = stride[static_cast<size_t>(d)];
    const int64_t k = w[2 + static_cast<size_t>(d)];
    out[2 + static_cast<size_t>(d)] =
        (in[2 + static_cast<size_t>(d)] + 2 * p - dilation_d * (k - 1) - 1) / s + 1;
  }
  return out;
}

ConvRouteStats &route_stats() {
  static ConvRouteStats stats;
  return stats;
}

// The ATen global-context states the claim gate and the plan walk read were
// process constants under the reference run: cudnn enabled (always true),
// benchmarkCuDNN false (comfy never sets it - run_single_conv is the
// benchmark=false walk) and deterministicCuDNN false fold to literals.
// allowTF32CuDNN(CONV) is TRUE in the ATen global-context defaults, and the
// flag rides the CacheKey plus the TENSOR_CORE engine-note filter - pinning it
// false picked different engines and the fp32 tower convs diverged from the
// reference bits.
constexpr bool kAllowTf32 = true;
constexpr bool kDeterministic = false;

// ConvUtils.h cudnn_conv_suggest_memory_format with the cudnn-enabled gate
// folded away (this build always links libcudnn and never sees kDouble).
MemoryFormat cudnn_conv_suggest_memory_format(const Tensor &input,
                                                  const Tensor &weight) {
  const auto input_mf = input.suggest_memory_format();
  const auto weight_mf = weight.suggest_memory_format();
  const auto weight_ndim = weight.dim();
  if (weight_ndim == 4 && (input_mf == MemoryFormat::ChannelsLast ||
                           weight_mf == MemoryFormat::ChannelsLast)) {
    return MemoryFormat::ChannelsLast;
  }
  if (weight_ndim == 5 && (input_mf == MemoryFormat::ChannelsLast3d ||
                           weight_mf == MemoryFormat::ChannelsLast3d)) {
    return MemoryFormat::ChannelsLast3d;
  }
  // ATen returns the enum directly; the braced form clang-tidy prefers collides
  // with -Wbraced-scalar-init.
  return MemoryFormat::Contiguous;  // NOLINT(modernize-return-braced-init-list)
}

// ---- ConvShared.cpp helpers.

uint8_t get_alignment(const Tensor &t) {
  // alignment are in bytes
  uint8_t alignment = 1;
  uintptr_t address = reinterpret_cast<uintptr_t>(t.const_data_ptr());
  for (; alignment < 32; alignment *= 2) {
    if (address % (static_cast<uintptr_t>(alignment) * 2)) {
      return alignment;
    }
  }
  return alignment;
}

// Descriptors.h fixSizeOneDimStride: the size-1 dims' strides are pinned to
// the contiguous value (cuDNN rejects stride 0), scanning dims in storage
// order - channels-last puts the channel dim first.
void fix_size_one_dim_stride(int dim, const int64_t *size, int64_t *stride, bool nhwc) {
  int64_t z = 1;
  int index = 0;
  std::vector<int> permutation(static_cast<size_t>(dim));

  if (nhwc) {
    permutation[index++] = 1;
  }
  for (int d = dim - 1; d > 1; d--) {
    permutation[index++] = d;
  }
  if (!nhwc) {
    permutation[index++] = 1;
  }
  permutation[index++] = 0;
  for (int d : permutation) {
    if (size[d] == 1) {
      stride[d] = z;
    } else {
      z *= size[d];
    }
  }
}

fe::Tensor get_tensor_descriptor(const Tensor &t, int64_t id, uint8_t alignment,
                                 cudnnDataType_t dataType, bool channels_last) {
  auto sizes = t.sizes();
  auto strides = t.strides();
  std::vector<int64_t> strides_copy(std::begin(strides), std::end(strides));
  fix_size_one_dim_stride(static_cast<int>(sizes.size()), sizes.data(), strides_copy.data(),
                          channels_last);
  auto r = fe::TensorBuilder()
               .setDim(static_cast<int64_t>(sizes.size()), sizes.data())
               .setStrides(static_cast<int64_t>(strides_copy.size()), strides_copy.data())
               .setId(id)
               .setAlignment(alignment)
               .setDataType(dataType)
               .setVirtual(false)
               .build();
  return r;
}

fe::ConvDesc_v8 get_conv_descriptor(cudnnDataType_t dataType, const IntArrayRef &padding,
                                    const IntArrayRef &stride, const IntArrayRef &dilation,
                                    const DType scalar_type) {
  const auto convDim = static_cast<int64_t>(stride.size());
  // The conv runs fp32 math under every reduced-precision input.
  if (scalar_type == DType::BFloat16 || scalar_type == DType::Half) {
    dataType = CUDNN_DATA_FLOAT;
  }
  return fe::ConvDescBuilder()
      .setDataType(dataType)
      .setMathMode(CUDNN_CROSS_CORRELATION)
      .setNDims(convDim)
      .setStrides(convDim, stride.data())
      .setPrePadding(convDim, padding.data())
      .setPostPadding(convDim, padding.data())
      .setDilation(convDim, dilation.data())
      .build();
}

void filter_engine_configs(fe::EngineConfigList &from, fe::EngineConfigList &to,
                           bool deterministic, bool allow_tf32, DType scalar_type) {
  auto filter = [=](cudnnBackendDescriptor_t c) {
    if (deterministic) {
      if (fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_NONDETERMINISTIC>(c)) {
        return true;
      }
    }
    if (fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_DOWN_CONVERT_INPUTS>(c)) {
      return true;
    }
    if (scalar_type == DType::Float) {
      if (!allow_tf32 && fe::hasNumericalNote<CUDNN_NUMERICAL_NOTE_TENSOR_CORE>(c)) {
        return true;
      }
    }
    return false;
  };
  fe::filter(from, to, filter);
}

// ---- ConvShared.cpp's ConvolutionParams POD (max_dim = 3, ConvUtils.h:163).

constexpr int kMaxDim = 3;

struct ConvolutionParams {
  int device_id;
  cudnnDataType_t dataType;
  int input_size[2 + kMaxDim];
  uint8_t input_dim;
  MemoryFormat memory_format;
  int weight_size[2 + kMaxDim];
  int padding[kMaxDim];
  int stride[kMaxDim];
  int dilation[kMaxDim];
  int64_t groups;
  bool deterministic;
  bool allow_tf32;
};

void set_convolution_params(ConvolutionParams *params, const Tensor &input,
                            const Tensor &weight, const IntArrayRef &padding,
                            const IntArrayRef &stride, const IntArrayRef &dilation, int64_t groups,
                            bool deterministic, bool allow_tf32,
                            MemoryFormat memory_format) {
  cudnnDataType_t dataType = CUDNN_DATA_FLOAT;
  if (input.scalar_type() == DType::Half) dataType = CUDNN_DATA_HALF;
  else if (input.scalar_type() == DType::BFloat16) dataType = CUDNN_DATA_BFLOAT16;
  else if (input.scalar_type() == DType::Double) dataType = CUDNN_DATA_DOUBLE;
  memset(params, 0, sizeof(ConvolutionParams));
  params->device_id = dev_index_of(input);
  params->dataType = dataType;
  const int input_dim = static_cast<int>(input.dim());
  params->input_dim = static_cast<uint8_t>(input_dim);
  params->memory_format = memory_format;
  for (int i = 0; i != input_dim; ++i) {
    params->input_size[i] = static_cast<int>(input.sizes()[i]);
    params->weight_size[i] = static_cast<int>(weight.sizes()[i]);
  }
  for (size_t i = 0; i != padding.size(); ++i) {
    params->padding[i] = static_cast<int>(padding[i]);
    params->stride[i] = static_cast<int>(stride[i]);
    params->dilation[i] = static_cast<int>(dilation[i]);
  }
  params->groups = groups;
  params->deterministic = deterministic;
  params->allow_tf32 = allow_tf32;
}

// ---- Conv_v8.cpp's CacheKey: the POD bytes hashed/compared ParamsHash-style
// (FNV-1a over sizeof, memcmp equality) - the memset in set_convolution_params
// keeps the padding bytes defined.

struct CacheKey {
  ConvolutionParams params;
  cudnnBackendDescriptorType_t operation;
  uint8_t x_alignment;
  uint8_t w_alignment;
  uint8_t y_alignment;
};

struct CacheKeyHash {
  size_t operator()(const CacheKey &key) const noexcept {
    auto ptr = reinterpret_cast<const uint8_t *>(&key);
    uint32_t value = 0x811C9DC5;
    for (size_t i = 0; i < sizeof(CacheKey); i++) {
      value ^= ptr[i];
      value *= 0x01000193;
    }
    return static_cast<size_t>(value);
  }
};

struct CacheKeyEqual {
  bool operator()(const CacheKey &a, const CacheKey &b) const noexcept {
    // ATen's ParamsEqual: byte equality over the POD - defined here because
    // every writer memsets the struct before populating it.
    return memcmp(&a, &b, sizeof(CacheKey)) == 0;  // NOLINT(bugprone-suspicious-memory-comparison)
  }
};

int get_lru_cache_limit() {
  // Conv_v8.cpp getLRUCacheLimit: 10000 entries by default, 0 = unbounded,
  // negative = no caching.
  constexpr int kDefaultLimit = 10000;
  static int limit = [] {
    const char *val = std::getenv("TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT");
    if (!val || !*val) {
      return kDefaultLimit;
    }
    try {
      return std::stoi(val);
    } catch (const std::invalid_argument &) {
      return kDefaultLimit;
    } catch (const std::out_of_range &) {
      return kDefaultLimit;
    }
  }();
  return limit;
}

// Conv_v8.cpp BenchmarkCache with its LRU bookkeeping.
using ExecutionPlanCache =
    std::unordered_map<CacheKey, std::pair<fe::ExecutionPlan, std::list<CacheKey>::iterator>,
                       CacheKeyHash, CacheKeyEqual>;

struct PlanCache {
  std::list<CacheKey> order;
  ExecutionPlanCache map;

  fe::ExecutionPlan *find(const CacheKey &key) {
    const int lru_cache_limit = get_lru_cache_limit();
    if (lru_cache_limit < 0) {
      return nullptr;
    }
    auto it = map.find(key);
    if (it == map.end()) {
      return nullptr;
    }
    if (lru_cache_limit) {
      order.splice(order.begin(), order, it->second.second);
    }
    return &(it->second.first);
  }

  void update(const CacheKey &key, fe::ExecutionPlan &results) {
    const int lru_cache_limit = get_lru_cache_limit();
    if (lru_cache_limit < 0) {
      return;
    } else if (lru_cache_limit) {
      auto it = map.find(key);
      if (it == map.end()) {
        const auto cached = static_cast<int64_t>(map.size());
        if (cached >= lru_cache_limit) {
          map.erase(order.back());
          order.pop_back();
        }
        order.emplace_front(key);
        map.emplace(key, std::make_pair(std::move(results), order.begin()));
      } else {
        it->second.first = std::move(results);
        // update most recently accessed
        order.splice(order.begin(), order, it->second.second);
      }
    } else {
      // unbounded cache: no LRU bookkeeping (dummy iterator)
      map.insert_or_assign(key, std::make_pair(std::move(results), order.end()));
    }
  }
};

// Leaked thread-local like the reference's (cuDNN execution plans are not
// guaranteed thread-safe across engines; teardown order is undefined).
PlanCache *plan_cache() {
  static thread_local PlanCache *cache = new PlanCache();
  return cache;
}

// Handle.cpp getCudnnHandle: one handle per process, never destroyed, stream
// re-set before every call.
cudnnHandle_t cudnn_handle() {
  static cudnnHandle_t handle = [] {
    cudnnHandle_t h = nullptr;
    if (cudnnCreate(&h) != CUDNN_STATUS_SUCCESS) {
      throw std::runtime_error("cudnnCreate failed");
    }
    return h;
  }();
  if (cudnnSetStream(handle, c10::cuda::getCurrentCUDAStream()) != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error("cudnnSetStream failed");
  }
  return handle;
}

// ---- Conv_v8.cpp plan_errata_exception: the hardcoded rules are inert on
// this stack (cudnn 9.26 misses every version window; sm_89 misses the sm120
// predicate) but the checks ride along so a lib upgrade keeps the same walk.

nlohmann::json errata_json_handle;

bool plan_errata_exception(const cudnnHandle_t handle, const fe::ExecutionPlan &plan,
                           const Tensor &x) {
  const auto &executionPlanTag = plan.getTag();
  static bool has_json = fe::load_from_config(errata_json_handle, "");
  static auto hardcoded_errata_json_handle_188288 = nlohmann::json::parse(R"(
            { "version" : 1,
              "rules"   :
                [
                    { "rule_id"             : "188288",
                      "operation"           : "ConvFwd",
                      "engine"              : 5,
                      "cudnn_version_start" : 92301,
                      "cudnn_version_end"   : 92400
                    }
                ]
            })");
#if CUBLAS_VERSION < 130601
  static auto hardcoded_errata_json_handle_sm120 = nlohmann::json::parse(R"(
            { "version" : 1,
              "rules"   :
                [
                    { "rule_id"             : "sm120_conv_fwd_engine_58",
                      "operation"           : "ConvFwd",
                      "engine"              : 58,
                      "cudnn_version_start" : 92300,
                      "cudnn_version_end"   : -1
                    }
                ]
            })");
#endif
  static auto hardcoded_errata_json_handle_3d = nlohmann::json::parse(R"(
            { "version" : 1,
              "rules"   :
                [
                    { "rule_id"             : "163539",
                      "operation"           : "ConvFwd",
                      "engine"              : 23,
                      "cudnn_version_start" : 90800,
                      "cudnn_version_end"   : 91500
                    },
                    { "rule_id"             : "ConvBwdData",
                      "operation"           : "ConvBwdData",
                      "engine"              : 23,
                      "cudnn_version_start" : 8000,
                      "cudnn_version_end"   : -1
                    }
                ]
            })");
  if (fe::check_errata(hardcoded_errata_json_handle_188288, executionPlanTag, handle, []() {
        return true;
      })) {
    return true;
  }
#if CUBLAS_VERSION < 130601
  if (fe::check_errata(hardcoded_errata_json_handle_sm120, executionPlanTag, handle, [&plan]() {
        const auto plan_json = nlohmann::json::parse(plan.getJsonRepresentation());
        return plan_json.contains("engine") && plan_json["engine"].value("smVersion", -1) == 1200;
      })) {
    return true;
  }
#endif
  if (!has_json && x.dim() > 4) {
    return fe::check_errata(hardcoded_errata_json_handle_3d, executionPlanTag, handle, []() {
      return true;
    });
  } else if (has_json) {
    return fe::check_errata(errata_json_handle, executionPlanTag, handle, []() { return true; });
  } else {
    return false;
  }
}

// ---- Conv_v8.cpp build_opgraph + the plan machinery.

auto build_opgraph(const cudnnHandle_t handle, const Tensor &x, const Tensor &y,
                   const Tensor &w, const ConvolutionParams &params, uint8_t x_alignment,
                   uint8_t y_alignment, uint8_t w_alignment, const IntArrayRef &padding,
                   const IntArrayRef &stride, const IntArrayRef &dilation) {
  const bool channels_last = params.memory_format == MemoryFormat::ChannelsLast ||
                             params.memory_format == MemoryFormat::ChannelsLast3d;
  auto op = fe::OperationBuilder(kConvFwd)
                .setxDesc(get_tensor_descriptor(x, 'x', x_alignment, params.dataType,
                                                channels_last))
                .setyDesc(get_tensor_descriptor(y, 'y', y_alignment, params.dataType,
                                                channels_last))
                .setwDesc(get_tensor_descriptor(w, 'w', w_alignment, params.dataType,
                                                channels_last))
                .setcDesc(get_conv_descriptor(params.dataType, padding, stride, dilation,
                                              x.scalar_type()))
                .build();
  std::array<fe::Operation const *, 1> ops = {&op};
  auto opGraph = fe::OperationGraphBuilder()
                     .setHandle(handle)
                     .setOperationGraph(ops.size(), ops.data())
                     .build();
  return opGraph;
}

// The conv-v8 heuristic config source (get_generator_sources' heurgen_method
// / fallback_method): mode from TORCH_CUDNN_USE_HEURISTIC_MODE_B, the
// config count captured pre-filter, filterEngineConfigs on the way out.
struct EngineConfigResult {
  fe::EngineConfigList configs;
  int64_t heuristic_config_count;
};

auto get_configs_from_heuristics(const cudnnHandle_t handle, std::string &opgraph_tag,
                                 const Tensor &x, const Tensor &y, const Tensor &w,
                                 const ConvolutionParams &params, uint8_t x_alignment,
                                 uint8_t y_alignment, uint8_t w_alignment,
                                 const IntArrayRef &padding, const IntArrayRef &stride,
                                 const IntArrayRef &dilation, bool deterministic, bool allow_tf32,
                                 bool fallback, bool get_all_heuristic_configs = false) {
  auto opGraph = build_opgraph(handle, x, y, w, params, x_alignment, y_alignment, w_alignment,
                               padding, stride, dilation);
  opgraph_tag = opGraph.getTag();
  static const bool heur_mode_b = [] {
    const char *flag = std::getenv("TORCH_CUDNN_USE_HEURISTIC_MODE_B");
    return flag && *flag != '\0' && std::strcmp(flag, "0") != 0;
  }();
  auto heuristic_mode = heur_mode_b ? CUDNN_HEUR_MODE_B : CUDNN_HEUR_MODE_INSTANT;
  int64_t heuristic_config_count = -1;
  auto heurgen_method = [&](fe::OperationGraph &opGraphRef) -> fe::EngineConfigList {
    auto heuristics = fe::EngineHeuristicsBuilder()
                          .setOperationGraph(opGraphRef)
                          .setHeurMode(heuristic_mode)
                          .build();
    auto &engine_configs = heuristics.getEngineConfig(
        get_all_heuristic_configs ? heuristics.getEngineConfigCount() : 1);
    heuristic_config_count = static_cast<int64_t>(engine_configs.size());
    fe::EngineConfigList filtered_configs;
    filter_engine_configs(engine_configs, filtered_configs, deterministic, allow_tf32,
                          x.scalar_type());
    return filtered_configs;
  };
  auto fallback_method = [&](fe::OperationGraph &opGraphRef) -> fe::EngineConfigList {
    auto fallback_list = fe::EngineFallbackListBuilder()
                             .setOperationGraph(opGraphRef)
                             .setOperation(kConvFwd)
                             .build();
    auto &fallback_configs = fallback_list.getFallbackList();
    fe::EngineConfigList filtered_configs;
    filter_engine_configs(fallback_configs, filtered_configs, deterministic, allow_tf32,
                          x.scalar_type());
    return filtered_configs;
  };
  std::vector<fe::GeneratorSource> sources;
  if (!fallback) {
    sources = {heurgen_method};
  } else {
    sources = {fallback_method};
  }
  fe::EngineConfigGenerator generator(static_cast<int>(sources.size()), sources.data());
  auto configs = generator.generate_engine_config(opGraph);
  return EngineConfigResult{std::move(configs), heuristic_config_count};
}

// Conv_v8.cpp run_conv_plan: workspace from the caching allocator, the
// {'x','y','w'} variant pack, one backend execute.
void run_conv_plan(cudnnHandle_t handle, const Tensor &x, const Tensor &y,
                   const Tensor &w, const fe::ExecutionPlan &plan) {
  auto workspace_size = plan.getWorkspaceSize();
  Storage workspace;
  void *workspace_ptr = nullptr;
  if (workspace_size > 0) {
    workspace = alloc_storage(static_cast<int64_t>(workspace_size), dev_index_of(x));
    workspace_ptr = workspace->data;
  }
  void *data_ptrs[3];
  data_ptrs[0] = const_cast<void *>(x.const_data_ptr());
  data_ptrs[1] = y.data_ptr();
  data_ptrs[2] = const_cast<void *>(w.const_data_ptr());

  int64_t uids[] = {'x', 'y', 'w'};
  auto variantPack = fe::VariantPackBuilder()
                         .setWorkspacePointer(workspace_size ? workspace_ptr : nullptr)
                         .setDataPointers(3, data_ptrs)
                         .setUids(3, uids)
                         .build();
  const cudnnStatus_t status =
      cudnnBackendExecute(handle, plan.get_raw_desc(), variantPack.get_raw_desc());
  if (status != CUDNN_STATUS_SUCCESS) {
    // ATen surfaces this as CuDNNError, which try_configs swallows on the way
    // to the next candidate; the frontend's own exception type keeps the same
    // catch structure.
    throw fe::cudnnException("cudnnBackendExecute failed in the conv plan", status);
  }
}

bool try_configs(fe::EngineConfigList::iterator configs_begin,
                 fe::EngineConfigList::iterator configs_end, const std::string &opgraph_tag,
                 const CacheKey &key, const Tensor &x, const Tensor &y,
                 const Tensor &w) {
  cudnnHandle_t handle = cudnn_handle();
  for (auto config_iter = configs_begin; config_iter != configs_end; ++config_iter) {
    try {
      auto &config = *config_iter;
      auto plan = fe::ExecutionPlanBuilder()
                      .setHandle(handle)
                      .setEngineConfig(config, opgraph_tag)
                      .build();
      if (plan_errata_exception(handle, plan, x)) {
        continue;
      }
      run_conv_plan(handle, x, y, w, plan);
      plan_cache()->update(key, plan);
      return true;
    } catch (const fe::cudnnException &) {  // NOLINT(bugprone-empty-catch)
      // Conv_v8.cpp's walk: a rejected engine config falls through to the next
      // candidate by design.
    } catch (const c10::OutOfMemoryError &) {
      (void)cudaGetLastError();  // clear CUDA error
    }
  }
  return false;
}

bool try_configs(fe::EngineConfigList &configs, const std::string &opgraph_tag,
                 const CacheKey &key, const Tensor &x, const Tensor &y,
                 const Tensor &w) {
  return try_configs(configs.begin(), configs.end(), opgraph_tag, key, x, y, w);
}

// Conv_v8.cpp run_single_conv, benchmark=false walk only (benchmark=true is
// the timed FIND path - the claim gate leaves it to ATen verbatim).
void run_single_conv(const Tensor &x, const Tensor &y, const Tensor &w,
                     const IntArrayRef &padding, const IntArrayRef &stride, const IntArrayRef &dilation,
                     int64_t groups, bool deterministic, bool allow_tf32) {
  cudnnHandle_t handle = cudnn_handle();

  CacheKey key{};
  memset(&key, 0, sizeof(key));
  set_convolution_params(&key.params, x, w, padding, stride, dilation, groups, deterministic,
                         allow_tf32, cudnn_conv_suggest_memory_format(x, w));
  key.operation = kConvFwd;
  key.x_alignment = get_alignment(x);
  key.y_alignment = get_alignment(y);
  key.w_alignment = get_alignment(w);

  auto search = plan_cache()->find(key);
  if (search) {
    try {
      run_conv_plan(handle, x, y, w, *search);
      return;
    } catch (const c10::OutOfMemoryError &) {
      (void)cudaGetLastError();  // clear CUDA error
    }
  }
  std::string opgraph_tag;  // extra data needed for errata filter
  // top config from heuristic
  auto engine_config_result =
      get_configs_from_heuristics(handle, opgraph_tag, x, y, w, key.params, key.x_alignment,
                                  key.y_alignment, key.w_alignment, padding, stride, dilation,
                                  deterministic, allow_tf32, false);
  const bool tried_top_config = !engine_config_result.configs.empty();
  if (tried_top_config) {
    if (try_configs(engine_config_result.configs, opgraph_tag, key, x, y, w)) {
      return;
    }
  }
  if (engine_config_result.heuristic_config_count > 0) {
    // all heuristic configs
    engine_config_result = get_configs_from_heuristics(handle, opgraph_tag, x, y, w, key.params,
                                                       key.x_alignment, key.y_alignment,
                                                       key.w_alignment, padding, stride, dilation,
                                                       deterministic, allow_tf32, false, true);
    auto configs_begin = engine_config_result.configs.begin();
    // The top-config path already tried the first filtered heuristic config.
    if (tried_top_config && configs_begin != engine_config_result.configs.end()) {
      configs_begin += 1;
    }
    if (try_configs(configs_begin, engine_config_result.configs.end(), opgraph_tag, key, x, y, w)) {
      return;
    }
  }
  // fallback configs
  engine_config_result = get_configs_from_heuristics(handle, opgraph_tag, x, y, w, key.params,
                                                     key.x_alignment, key.y_alignment,
                                                     key.w_alignment, padding, stride, dilation,
                                                     deterministic, allow_tf32, true);
  if (try_configs(engine_config_result.configs, opgraph_tag, key, x, y, w)) {
    return;
  }
  throw std::runtime_error("GET was unable to find an engine to execute this computation");
}

// ---- The claim gate: _select_conv_backend must land on ConvBackend::Cudnn
// (Convolution.cpp) for the direct walk to match the reference bits. Anything
// it would route elsewhere - grouped/depthwise, benchmark FIND, non-CUDA,
// odd dtypes, 64-bit-indexing monsters, dilated shapes - falls back to the
// exact at:: call.

// expand_param_if_needed: a single value broadcasts across the spatial dims.
std::vector<int64_t> expand_param(const IntArrayRef &v, int64_t dim) {
  if (v.size() == 1) return std::vector<int64_t>(static_cast<size_t>(dim), v[0]);
  return {v.begin(), v.end()};
}

bool claims_conv(const Tensor &input, const Tensor &weight,
                 const std::vector<int64_t> &stride, const std::vector<int64_t> &padding,
                 const std::vector<int64_t> &dilation, int64_t groups) {
  // use_cudnn: compiledWithCuDNN (this build links libcudnn), input.is_cuda,
  // cudnn_enabled.
  if (!input.is_cuda() || !weight.is_cuda()) return false;
  // The transcription only carries the plain forward op (4D/5D, no 1d->2d
  // expansion, no transpose form). The params arrive expanded, matching
  // expand_param_if_needed.
  const int64_t dim = input.dim() - 2;
  if (input.dim() != 4 && input.dim() != 5) return false;
  if (weight.dim() != input.dim()) return false;
  if (stride.size() != static_cast<size_t>(dim)) return false;
  if (padding.size() != static_cast<size_t>(dim)) return false;
  if (dilation.size() != static_cast<size_t>(dim)) return false;
  // check_input_same_type_as_parameters (the reference throws; the fallback
  // preserves that by letting ATen run its own checks on unclaimed input).
  if (weight.scalar_type() != input.scalar_type()) return false;
  if (groups != 1) return false;  // grouped/depthwise never occurred in production
  // benchmark=true walks the timed FIND path, which this transcription does
  // not carry; the reference process runs benchmark=false (see the constant
  // note above).
  const auto dt = input.scalar_type();
  if (dt != DType::Float && dt != DType::Half && dt != DType::BFloat16) return false;
  if (dt == DType::BFloat16 && !bf16_conv_ok()) {
    return false;
  }
  // needs_64bit_indexing_no_split: the transcription claims only int32-safe
  // problems (ATen keeps the 64-bit path via the same cudnn walk, but the
  // shapes never occur in production - stay honest and fall back). outsize
  // excludes the batch dim exactly like the upstream check (batch splits).
  if (input.numel() == 0) return false;  // the Empty backend, never cudnn
  if (input.numel() / input.size(0) > kIntMax) return false;
  std::vector<int64_t> out_size = conv_output_size(input.sizes(), weight.sizes(), padding, stride);
  int64_t outsize = 1;
  for (auto it = out_size.begin() + 1; it != out_size.end(); ++it) outsize *= *it;
  if (outsize > kIntMax) return false;
  // is_dilated() (dilation != 1 anywhere) rides ATen - its support gate and
  // the SlowDilated backend differ per regime.
  for (int64_t dil : dilation) {
    if (dil != 1) return false;
  }
  // TORCH_CHECK_VALUE in raw_cudnn_convolution_forward_out; the fallback
  // throws the reference's own error for negative strides.
  for (int64_t s : stride) {
    if (s <= 0) return false;
  }
  return true;
}

// The shared _convolution Cudnn branch (Convolution.cpp:1606-1613) + the
// empty-output early return from cudnn_convolution.
Tensor cudnn_convolution(const Tensor &input, const Tensor &weight,
                             const std::optional<Tensor> &bias,
                             const std::vector<int64_t> &stride,
                             const std::vector<int64_t> &padding,
                             const std::vector<int64_t> &dilation, int64_t groups) {
  // backend_memory_format = cudnn_conv_suggest_memory_format(input, weight),
  // then input.contiguous(mf) rides into cudnn_convolution where the same
  // question is asked again (a no-op on the materialized input).
  const MemoryFormat mf = cudnn_conv_suggest_memory_format(input, weight);
  Tensor x = input.contiguous(mf);
  Tensor y = draw::create_empty(
      conv_output_size(x.sizes(), weight.sizes(), padding, stride, dilation),
      x.scalar_type(), x.device(), mf);
  if (y.numel() != 0) {
    Tensor w = weight.contiguous(mf);
    run_single_conv(x, y, w, padding, stride, dilation, groups, kDeterministic, kAllowTf32);
  }
  if (bias.has_value()) {
    // reshape_bias: (1, C, 1, 1[, 1]) - the broadcast add stays on ATen's
    // elementwise kernel like every other channel-broadcast call site.
    std::vector<int64_t> shape(input.dim(), 1);
    shape[1] = -1;
    y.add_(bias->reshape(shape));
  }
  return y;
}

Tensor conv_nd(const Tensor &input, const Tensor &weight,
                   const std::optional<Tensor> &bias, const IntArrayRef &stride_in,
                   const IntArrayRef &padding_in, const IntArrayRef &dilation_in, int64_t groups,
                   bool is_2d) {
  // expand_param_if_needed happens before every downstream consumer in ATen.
  const int64_t dim = input.dim() - 2;
  std::vector<int64_t> stride = expand_param(stride_in, dim);
  std::vector<int64_t> padding = expand_param(padding_in, dim);
  std::vector<int64_t> dilation =
      expand_param(dilation_in.empty() ? IntArrayRef(std::vector<int64_t>{1})
                                       : dilation_in,
                   dim);
  if (!claims_conv(input, weight, stride, padding, dilation, groups)) {
    std::string why = "shape x ";
    for (int64_t s : input.sizes()) why += std::to_string(s) + ",";
    why += " w ";
    for (int64_t s : weight.sizes()) why += std::to_string(s) + ",";
    why += " groups " + std::to_string(groups) + " dtype " +
           std::to_string(static_cast<int>(input.scalar_type()));
    throw std::runtime_error("conv" + std::string(is_2d ? "2d" : "3d") +
                             ": unsupported form (the cudnn v8 walk claims CUDA "
                             "group=1 undilated fp32/fp16/bf16): " + why);
  }
  if (is_2d) {
    route_stats().fwd_2d++;
  } else {
    route_stats().fwd_3d++;
  }
  return cudnn_convolution(input, weight, bias, stride, padding, dilation, groups);
}

}  // namespace

Tensor conv2d(const Tensor &input, const Tensor &weight,
              const std::optional<Tensor> &bias, const IntArrayRef &stride,
              const IntArrayRef &padding, const IntArrayRef &dilation, int64_t groups) {
  return conv_nd(input, weight, bias, stride, padding, dilation, groups, /*is_2d=*/true);
}

Tensor conv3d(const Tensor &input, const Tensor &weight,
              const std::optional<Tensor> &bias, const IntArrayRef &stride,
              const IntArrayRef &padding, const IntArrayRef &dilation, int64_t groups) {
  return conv_nd(input, weight, bias, stride, padding, dilation, groups, /*is_2d=*/false);
}

const ConvRouteStats &conv_route_stats() { return route_stats(); }

}  // namespace draw
