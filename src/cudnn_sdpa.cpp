// ATen 2.14's cudnn-attention SDPA branch, replicated call for call:
// aten/src/ATen/native/transformers/attention.cpp (the backend walk's mask handling:
// any attn_mask rejects flash, convert_boolean_attn_mask, the bias expand);
// native/transformers/cuda/sdp_utils.cpp (can_use_cudnn_attention's gate list - the
// transcription here must never accept a shape the reference would reject, or the
// direct path would produce different bits than the ATen walk); native/cudnn/MHA.cpp
// (build_graph's dense branch, the MHAParams plan-cache key, run_cudnn_SDP_fprop's
// variant pack, workspace and handle semantics); aten/src/ATen/cudnn/Handle.cpp (one
// leaked handle, stream re-set per call). The frontend is the header-only
// cudnn-frontend vendored at pytorch 2.14's pin (v1.26.0, third_party/cudnn-frontend);
// the cudnn.h consumed at build time is the reference venv's nvidia-cudnn-cu12 9.10.2
// (the exact header set the torch 2.14.0+cu126 wheel was built against), and libcudnn
// resolves to the same system 9.26 the ATen path loads - one engine library, one
// heuristic, one kernel.
#include "cudnn_sdpa.h"
#include "sdpa_claims.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include "create.h"

#include <cudnn.h>
#include <cudnn_frontend.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace draw {
namespace {

namespace fe = cudnn_frontend;

// ATen's UIDS enum (MHA.cpp:557): the values double as the variant-pack keys, so the
// operation-graph tensor IDs land numerically identical to the reference's.
enum Uids {
  Q,
  K,
  V,
  O,
  BIAS,
  SCALE,
};

// comfy.ops' small-input threshold (ops.py:74): below it the reference runs the plain
// global order, where cudnn is last and never wins.
constexpr int64_t kComfySdpaNelem = int64_t{1024} * 128;

SdpaCudnnRouteStats &route_stats() {
  static SdpaCudnnRouteStats stats;
  return stats;
}

// MHA.cpp use_ragged_in_dense: ATen only leaves the dense graph with the opt-in env
// unset; when it is set the reference builds the ragged variant instead, so the claim
// fails (production never sets it).
bool ragged_env_set() {
  const char *flag = std::getenv("TORCH_CUDNN_SDPA_AVOID_RECOMPILE");
  return flag && *flag != '\0' && std::strcmp(flag, "0") != 0;
}

// The runtime libcudnn version, cached once - ATen reads the same value through
// versionRuntimeCuDNN() for its own version gates.
long cudnn_runtime_version() {
  static const long v = static_cast<long>(cudnnGetVersion());
  return v;
}

// ---- can_use_cudnn_attention (sdp_utils.cpp:968) transcribed for the dense,
// non-paged, inference regime. Any divergence toward "accept" would let the direct
// path eat a shape the reference walks elsewhere, so each gate follows its upstream
// branch exactly.

bool check_dtypes_low_precision(const Tensor &q) {
  // sm89's dprop->major >= 8 selects the half/bfloat16 set.
  return q.scalar_type() == DType::Half || q.scalar_type() == DType::BFloat16;
}

bool check_attn_mask_shape(const Tensor &q, const Tensor &k, const Tensor &mask) {
  // requires_grad: our tensors carry no autograd, the gate folds away.
  const auto q_size = q.size(-2), kv_size = k.size(-2);
  const auto batch = q.size(0), heads = q.size(1);
  const auto compat_dim = [](int64_t mask_dim, int64_t target) {
    return mask_dim == target || mask_dim == 1;
  };
  if (!compat_dim(mask.size(-2), q_size) || !compat_dim(mask.size(-1), kv_size)) return false;
  if (mask.dim() == 2) return true;
  if (mask.dim() == 4) {
    return compat_dim(mask.size(0), batch) && compat_dim(mask.size(1), heads);
  }
  return false;
}

// check_cudnn_hardware_support: the device props cache one entry - every call in
// this process sees the same GPU.
const cudaDeviceProp *device_props() {
  static const cudaDeviceProp *props = [] {
    auto *p = new cudaDeviceProp;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceProperties(p, dev);
    return p;
  }();
  return props;
}

bool check_cudnn_hardware_support() {
  const auto *dprops = device_props();
  // sm80 <= sm <= sm121 (check_sm_version<SMVersion<8,0>, SMVersion<12,1>>).
  return (dprops->major > 8 || (dprops->major == 8 && dprops->minor >= 0)) &&
         (dprops->major < 12 || (dprops->major == 12 && dprops->minor <= 1));
}

bool check_cudnn_dropout(double dropout) {
  return dropout * 16.0 == std::floor(dropout * 16.0);
}

bool check_nonzero_sequence_lengths(const Tensor &q, const Tensor &k) {
  return q.size(-2) != 0 && k.size(-2) != 0;
}

bool check_last_dim_stride_equals_1(const Tensor &q, const Tensor &k, const Tensor &v,
                                    const std::optional<Tensor> &mask) {
  // ignore_singleton_dim=true: a size-1 head dim passes regardless of its stride.
  bool qkv = (q.stride(-1) == 1 || q.size(-1) == 1) && k.stride(-1) == 1 && v.stride(-1) == 1;
  bool mask_ok = !mask.has_value() || mask->stride(-1) == 1;
  return qkv && mask_ok;
}

bool check_batch_and_heads(const Tensor &q, const Tensor &k, const Tensor &v,
                           bool enable_gqa) {
  // check_batch_size_and_num_heads_dense<supports_gqa=true, requires_same=false,
  // supports_mqa=true>: GQA divides, non-GQA wants equal heads with an MQA escape.
  if (!(q.size(0) == k.size(0) && q.size(0) == v.size(0))) return false;
  const int64_t q_heads = q.size(-3), k_heads = k.size(-3), v_heads = v.size(-3);
  if (q_heads == k_heads && q_heads == v_heads) return true;
  if (enable_gqa) {
    return k_heads == v_heads && q_heads % k_heads == 0;
  }
  return q_heads > 0 && k_heads == 1 && v_heads == 1;
}

bool check_cudnn_tensor_shapes(const Tensor &q, const Tensor &v, double dropout) {
  if (q.size(0) > 65535 || q.size(1) > 65535) return false;
  const long version = cudnn_runtime_version();
  if (version < 8903) return false;
  if (version < 8906 && dropout != 0.0) return false;
  const int64_t d_qk = q.size(3), d_v = v.size(3);
  // sm89 is neither sm90 nor sm10x, so head_dim_limit stays 128 (MHA's
  // check_cudnn_tensor_shapes only lifts it there).
  if (d_qk > 128 || d_v > 128) return false;
  if (d_qk % 8 != 0 || d_v % 8 != 0) return false;
  if (version < 90000 && q.size(2) < 64) return false;
  if (v.size(2) == 1) return false;
  if (q.size(2) == 1 && dropout != 0.0) return false;
  return true;
}

bool can_use_cudnn_attention(const Tensor &q, const Tensor &k, const Tensor &v,
                             const std::optional<Tensor> &attn_mask, double dropout,
                             bool enable_gqa) {
  // userEnabledCuDNNSDP: the process default (comfy never turns the backend off
  // globally - it routes through the priority wrapper instead).
  if (!q.is_cuda()) return false;
  // check_for_nested_inputs: the dense path only (the experimental nested support
  // needs an env opt-in upstream and a different graph we do not build).
  // Nested tensors cannot exist in this build: no other checks needed.
  if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4)) return false;
  // deterministicAlgorithms: the reference process default is off (comfy never
  // enables it).
  if (!check_dtypes_low_precision(q)) return false;
  if (attn_mask.has_value() && !check_attn_mask_shape(q, k, *attn_mask)) return false;
  if (!check_cudnn_hardware_support()) return false;
  if (!check_cudnn_dropout(dropout)) return false;
  if (!check_nonzero_sequence_lengths(q, k)) return false;
  if (!check_last_dim_stride_equals_1(q, k, v, attn_mask)) return false;
  if (!check_batch_and_heads(q, k, v, enable_gqa)) return false;
  if (!check_cudnn_tensor_shapes(q, v, dropout)) return false;
  return true;
}

// ---- MHA.cpp helpers, verbatim.

// sdp_utils.h fixSizeOneDimStrideSDPA: a zero stride on a size-1 dim is replaced by
// the product of the strides below it - cuDNN's descriptor does not accept stride 0.
std::vector<int64_t> fix_size_one_dim_stride(const IntArrayRef &sizes,
                                             std::vector<int64_t> strides) {
  const int64_t dims = static_cast<int64_t>(sizes.size());
  for (int64_t d = 0; d < dims; d++) {
    int64_t curr_stride = strides[static_cast<size_t>(d)];
    if (sizes[d] == 1 && curr_stride == 0) {
      curr_stride = 1;
      for (int64_t d2 = d + 1; d2 < dims; d2++) {
        curr_stride *= strides[static_cast<size_t>(d2)];
      }
      strides[static_cast<size_t>(d)] = curr_stride;
    }
  }
  return strides;
}

// sdp_utils.h alloc_with_matching_layout: same-shape outputs ride empty_like (the
// qwen segment's permuted view keeps its strides), anything else builds them from
// q's fill order.
void alloc_with_matching_layout(const Tensor &q, Tensor &output,
                                const std::vector<int64_t> &shape) {
  if (std::equal(q.sizes().begin(), q.sizes().end(), shape.begin())) {
    output = create_empty_like(q);
    return;
  }
  std::vector<int64_t> fill_order(shape.size());
  std::iota(fill_order.begin(), fill_order.end(), 0);
  const auto q_strides = q.strides();
  std::ranges::stable_sort(fill_order, [&](int64_t i1, int64_t i2) {
    int64_t s1 = q_strides[static_cast<size_t>(i1)] ? q_strides[static_cast<size_t>(i1)]
                                                    : INT64_MAX;
    int64_t s2 = q_strides[static_cast<size_t>(i2)] ? q_strides[static_cast<size_t>(i2)]
                                                    : INT64_MAX;
    return s1 < s2;
  });
  std::vector<int64_t> ordered_strides(shape.size());
  int64_t current_stride = 1;
  for (const int64_t dim_idx : fill_order) {
    ordered_strides[static_cast<size_t>(dim_idx)] = current_stride;
    current_stride *= shape[static_cast<size_t>(dim_idx)];
  }
  output = create_empty_strided(shape, ordered_strides, q.scalar_type(), q.device());
}

// attention.cpp convert_boolean_attn_mask: bool masks become the query-dtype additive
// bias (0 keeps, -inf drops) before the cudnn runtime sees them.
std::optional<Tensor> convert_boolean_attn_mask(const std::optional<Tensor> &attn_mask,
                                                DType dtype) {
  if (!attn_mask.has_value()) return std::nullopt;
  if (attn_mask->scalar_type() == DType::Bool) {
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    return where(*attn_mask, full({}, 0.0, TensorOptions().dtype_(dtype).device_(
                                                     attn_mask->device())),
                 full({}, neg_inf, TensorOptions().dtype_(dtype).device_(attn_mask->device())));
  }
  return attn_mask;
}

// ---- The plan cache (MHA.cpp MHAParams + MHAGraphCache): the key carries every
// field the graph encodes, so a cache hit replays the exact plan ATen would have
// built for the same call. Thread-local and leaked like the reference's (cuDNN
// execution plans are not thread-safe; teardown order is undefined).
struct GraphKey {
  int device_id;
  int32_t data_type;
  int32_t bias_data_type;
  std::array<int, 4> q_dim, k_dim, v_dim;
  std::array<int, 4> q_stride, k_stride, v_stride;
  std::array<int, 4> bias_dim, bias_stride;
  std::array<int64_t, 4> o_dim, o_stride;
  int64_t b, h, s_q, s_kv, d_qk, d_v;
  double dropout_probability;
  bool is_causal, has_attn_bias;

  // Member-wise on purpose: the struct has padding, so a memcmp equality would
  // depend on the memset above having zeroed it.
  bool operator==(const GraphKey &o) const {
    return device_id == o.device_id && data_type == o.data_type &&
           bias_data_type == o.bias_data_type && q_dim == o.q_dim && k_dim == o.k_dim &&
           v_dim == o.v_dim && q_stride == o.q_stride && k_stride == o.k_stride &&
           v_stride == o.v_stride && bias_dim == o.bias_dim && bias_stride == o.bias_stride &&
           o_dim == o.o_dim && o_stride == o.o_stride && b == o.b && h == o.h && s_q == o.s_q &&
           s_kv == o.s_kv && d_qk == o.d_qk && d_v == o.d_v &&
           dropout_probability == o.dropout_probability && is_causal == o.is_causal &&
           has_attn_bias == o.has_attn_bias;
  }
};

struct GraphKeyHash {
  size_t operator()(const GraphKey &k) const {
    // ParamsHash: hash over the POD bytes; only bucketing, equality is what matters.
    return std::hash<std::string_view>{}(  // NOLINT(abseil-string-abseil-strings)
        std::string_view(reinterpret_cast<const char *>(&k), sizeof(k)));
  }
};

fe::DataType_t fe_dtype(DType t) {
  return t == DType::BFloat16 ? fe::DataType_t::BFLOAT16 : fe::DataType_t::HALF;
}

fe::DataType_t bias_fe_dtype(const Tensor &bias) {
  switch (bias.scalar_type()) {
    case DType::Half:
      return fe::DataType_t::HALF;
    case DType::BFloat16:
      return fe::DataType_t::BFLOAT16;
    default:
      return fe::DataType_t::FLOAT;
  }
}

void fill_layout(const Tensor &t, std::array<int, 4> &dim, std::array<int, 4> &stride) {
  std::copy(t.sizes().begin(), t.sizes().end(), dim.begin());
  std::copy(t.strides().begin(), t.strides().end(), stride.begin());
}

void fill_layout64(const Tensor &t, std::array<int64_t, 4> &dim,
                   std::array<int64_t, 4> &stride) {
  std::copy(t.sizes().begin(), t.sizes().end(), dim.begin());
  std::copy(t.strides().begin(), t.strides().end(), stride.begin());
}

GraphKey make_key(const Tensor &q, const Tensor &k, const Tensor &v,
                  const std::optional<Tensor> &bias, const Tensor &o, int64_t b,
                  int64_t h, int64_t s_q, int64_t s_kv, int64_t d_qk, int64_t d_v,
                  double dropout, bool is_causal) {
  GraphKey key{};
  std::memset(&key, 0, sizeof(key));
  int dev = 0;
  cudaGetDevice(&dev);
  key.device_id = dev;  // ATen's MHAParams keeps the int8 index type
  key.data_type = static_cast<int32_t>(fe_dtype(q.scalar_type()));
  key.bias_data_type = bias.has_value() ? static_cast<int32_t>(bias_fe_dtype(*bias)) : 0;
  fill_layout(q, key.q_dim, key.q_stride);
  fill_layout(k, key.k_dim, key.k_stride);
  fill_layout(v, key.v_dim, key.v_stride);
  if (bias.has_value()) {
    fill_layout(*bias, key.bias_dim, key.bias_stride);
    key.has_attn_bias = true;
  }
  fill_layout64(o, key.o_dim, key.o_stride);
  key.b = b;
  key.h = h;
  key.s_q = s_q;
  key.s_kv = s_kv;
  key.d_qk = d_qk;
  key.d_v = d_v;
  key.dropout_probability = dropout;
  key.is_causal = is_causal;
  return key;
}

// MHA.cpp build_graph, dense branch only (no ragged offsets, no dropout, no stats -
// the inference call form the qwen segment uses; is_causal rides the graph option).
std::unique_ptr<fe::graph::Graph> build_graph(const Tensor &q, const Tensor &k,
                                              const Tensor &v,
                                              const std::optional<Tensor> &bias,
                                              const Tensor &o, bool is_causal,
                                              cudnnHandle_t handle) {
  auto graph = std::make_unique<fe::graph::Graph>();
  graph->set_io_data_type(fe_dtype(q.scalar_type()))
      .set_intermediate_data_type(fe::DataType_t::FLOAT)
      .set_compute_data_type(fe::DataType_t::FLOAT);

  auto attn_scale = graph->tensor(fe::graph::Tensor_attributes()
                                      .set_uid(SCALE)
                                      .set_name("Attn_scale")
                                      .set_dim({1, 1, 1, 1})
                                      .set_stride({1, 1, 1, 1})
                                      .set_is_pass_by_value(true)
                                      .set_data_type(fe::DataType_t::FLOAT));
  auto opts = fe::graph::SDPA_attributes()
                  .set_name("CUDNN_SDPA")
                  .set_generate_stats(false)
                  .set_causal_mask(is_causal)
                  .set_attn_scale(attn_scale);

  auto q_ = graph->tensor(fe::graph::Tensor_attributes().set_uid(Q).set_name("Q"));
  auto k_ = graph->tensor(fe::graph::Tensor_attributes().set_uid(K).set_name("K"));
  auto v_ = graph->tensor(fe::graph::Tensor_attributes().set_uid(V).set_name("V"));
  if (bias.has_value()) {
    opts.set_bias(graph->tensor(fe::graph::Tensor_attributes()
                                    .set_uid(BIAS)
                                    .set_name("bias")
                                    .set_dim(bias->sizes().vec())
                                    .set_stride(bias->strides().vec())
                                    .set_data_type(bias_fe_dtype(*bias))));
  }

  auto [o_, stats] = graph->sdpa(q_, k_, v_, opts);
  (void)stats;  // generate_stats=false: no LSE output exists.
  o_->set_uid(O).set_output(true);
  q_->set_dim(q.sizes().vec())
      .set_stride(fix_size_one_dim_stride(q.sizes(), q.strides().vec()));
  k_->set_dim(k.sizes().vec())
      .set_stride(fix_size_one_dim_stride(k.sizes(), k.strides().vec()));
  v_->set_dim(v.sizes().vec())
      .set_stride(fix_size_one_dim_stride(v.sizes(), v.strides().vec()));
  o_->set_dim(o.sizes().vec())
      .set_stride(fix_size_one_dim_stride(o.sizes(), o.strides().vec()));

  const auto fail = [](fe::error_t err, const char *stage) {
    if (err.is_good()) return;
    throw std::runtime_error(std::string("cuDNN SDPA graph ") + stage +
                             " failed: " + err.get_message());
  };
  fail(graph->validate(), "validate");
  fail(graph->build_operation_graph(handle), "build_operation_graph");
  fail(graph->create_execution_plans({fe::HeurMode_t::A}), "create_execution_plans");
  fail(graph->check_support(handle), "check_support");
  fail(graph->build_plans(handle), "build_plans");
  return graph;
}

using GraphCache = std::unordered_map<GraphKey, std::unique_ptr<fe::graph::Graph>, GraphKeyHash>;

GraphCache &graph_cache() {
  thread_local GraphCache *cache = new GraphCache();
  return *cache;
}

// Handle.cpp getCudnnHandle: one handle per process, never destroyed (ATen leaks its
// pool handles for the same teardown-order reason), stream re-set before every call.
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

// MHA.cpp check_cudnn_sdpa_execution: errors surface as throws, not silent fallbacks
// (the reference never falls back mid-flight either).
void check_execution(fe::error_t err) {
  if (err.is_good()) return;
  throw std::runtime_error("cuDNN SDPA execution failed with error code " +
                           std::to_string(static_cast<int>(err.get_code())) + ": " +
                           err.get_message());
}

}  // namespace

// The chooser's cudnn claim: the same gates sdpa_cudnn's internal claim uses,
// packaged for select_sdp_backend's walk.
bool sdpaclaims::can_use_cudnn(const SdpParams &p) {
  return can_use_cudnn_attention(p.query, p.key, p.value, p.attn_mask, p.dropout,
                                 p.enable_gqa);
}

namespace {

// run_cudnn_SDP_fprop (MHA.cpp:1490), dense branch: output allocation, cache
// lookup/build, variant pack, workspace from the caching allocator, execute.
Tensor run_fprop(const Tensor &q, const Tensor &k, const Tensor &v,
                 const std::optional<Tensor> &bias, bool is_causal,
                 float scaling_factor) {
  if (!q.numel() || !k.numel() || !v.numel()) {
    return {};
  }
  const int64_t b = q.size(0), h = q.size(1), s_q = q.size(2);
  const int64_t s_kv = k.size(2), d_qk = q.size(3), d_v = v.size(3);
  Tensor o;
  alloc_with_matching_layout(q, o, {b, h, s_q, d_v});

  cudnnHandle_t handle = cudnn_handle();
  GraphKey key = make_key(q, k, v, bias, o, b, h, s_q, s_kv, d_qk, d_v, 0.0, is_causal);
  auto [it, fresh] = graph_cache().try_emplace(key, nullptr);
  if (fresh) {
    it->second = build_graph(q, k, v, bias, o, is_causal, handle);
  }
  const fe::graph::Graph &graph = *it->second;

  std::unordered_map<int64_t, void *> variant_pack = {
      {Q, q.data_ptr()},
      {K, k.data_ptr()},
      {V, v.data_ptr()},
      {SCALE, &scaling_factor},
      {O, o.data_ptr()}};
  if (bias.has_value()) {
    variant_pack[BIAS] = bias->data_ptr();
  }
  int64_t workspace_size = graph.get_workspace_size();
  // The allocation stays alive past execute() like ATen's; the caching allocator's
  // same-stream reuse ordering covers the kernels still in flight.
  Tensor workspace = create_empty({workspace_size > 0 ? workspace_size : 1}, DType::Byte,
                                  q.device());
  check_execution(graph.execute(handle, variant_pack, workspace.data_ptr()));
  return o;
}

}  // namespace

Tensor sdpa_cudnn(const Tensor &query, const Tensor &key, const Tensor &value,
                  const std::optional<Tensor> &attn_mask, double dropout_p, bool is_causal,
                  std::optional<double> scale, bool enable_gqa) {
  // comfy.ops.scaled_dot_product_attention owns the branch: below 128K elements the
  // global order runs, at or above it the comfy priority {flash, cudnn, efficient,
  // math} wraps the whole call (ops.py:74-118). Callers pick this wrapper exactly
  // when the census's masked >=128K segments run; the priority state itself lives in
  // the caller's routing (there is no process-global backend order to mutate).
  const bool mask_valid =
      attn_mask.has_value() && !is_causal &&  // validate_sdpa_input: mask + causal rejects
      (attn_mask->scalar_type() == DType::Bool || attn_mask->scalar_type() == DType::Float ||
       attn_mask->scalar_type() == query.scalar_type());
  const bool claim =
      !ragged_env_set() && query.numel() >= kComfySdpaNelem && mask_valid &&
      // flash rejects every mask: sdp_utils check_for_attn_mask
      query.scalar_type() == key.scalar_type() && key.scalar_type() == value.scalar_type() &&
      can_use_cudnn_attention(query, key, value, attn_mask, dropout_p, enable_gqa) &&
      dropout_p == 0.0;
  if (!claim) {
    throw std::runtime_error(
        "sdpa_cudnn: unsupported form (q " + std::to_string(query.size(0)) + "x" +
        std::to_string(query.size(1)) + "x" + std::to_string(query.size(2)) + "x" +
        std::to_string(query.size(3)) + " numel " + std::to_string(query.numel()) +
        " mask " + (attn_mask.has_value() ? "yes" : "no") + ")");
  }
  route_stats().direct++;

  // sdp::calculate_scale: the default is 1/sqrt(head_dim) in double, rounded once to
  // the float the graph consumes.
  const float scaling_factor =
      scale.has_value() ? static_cast<float>(scale.value())
                        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(query.size(-1))));
  std::optional<Tensor> bias = convert_boolean_attn_mask(attn_mask, query.scalar_type());
  if (bias.has_value()) {
    // _scaled_dot_product_cudnn_attention_cuda: 2D/3D/4D biases expand to the 4D
    // (b, h, s_q, s_kv) broadcast form before the graph sees them.
    const auto bd = bias->dim();
    if (bd == 2 || bd == 3) {
      bias = bias->expand({query.size(0), 1, query.size(-2), key.size(-2)});
    } else if (bd != 4) {
      throw std::runtime_error("cudnn SDPA expects a 2D, 3D or 4D attn_mask, got " +
                               std::to_string(bd) + "D");
    } else {
      bias = bias->expand({query.size(0), bias->size(1), query.size(-2), key.size(-2)});
    }
  }
  Tensor out = run_fprop(query, key, value, bias, is_causal, scaling_factor);
  if (!out.defined()) {
    // Zero-numel inputs are rejected by the claim above; a missing output means the
    // graph refused mid-flight - surface it, never stand down silently.
    throw std::runtime_error("sdpa_cudnn: the graph returned no output");
  }
  return out;
}

const SdpaCudnnRouteStats &sdpa_cudnn_route_stats() { return route_stats(); }

}  // namespace draw
