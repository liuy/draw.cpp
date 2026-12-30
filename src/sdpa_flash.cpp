// ATen 2.14's flash-attention SDPA branch, dense forward, replicated call for
// call. Sources transcribed (pytorch v2.14.0 = tag 2b3ec348; the venv214 wheel
// was built from 08187d9e, one test-only commit earlier - this subtree is
// identical between them):
//   aten/src/ATen/native/transformers/attention.cpp:829-843 - the walk's flash
//     branch (pad_last_dim is a no-op in the claimed regime, calculate_scale
//     from the original head dim, the output transpose);
//   aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:1047-1106 and
//     sdp_utils_cpp.h - can_use_flash_attention's gate list (the transcription
//     here must never accept a shape the reference would reject, or walk
//     elsewhere than flash);
//   aten/src/ATen/native/transformers/cuda/flash_attn/flash_api.cpp:392-577
//     (mha_fwd's dense path: set_params_fprop, the set_params_splitkv
//     heuristic, the CUDAGuard/stream semantics) with run_mha_fwd's
//     HEADDIM_SWITCH narrowed to the vendored instantiations in
//     third_party/flash-attn (the full dispatch instantiates all 24
//     head-dim x causal x dtype variants; only the census's three are
//     vendored, and every other shape must stand down to ATen).
// The kernels themselves are the vendored flash-attention .cu objects
// (BSD-3), compiled by CMakeLists.txt's FLASH_NVCC rules with the wheel's
// exact flags - verified SASS-identical to libtorch_cuda.so's sm_86 flash
// cubins (sm_89 runs those via binary compatibility, same as the reference).
#include "sdpa_flash.h"
#include "sdpa_claims.h"

#include <cuda_runtime_api.h>

#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include "create.h"

#include <cutlass/numeric_types.h>
#include <flash.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace draw {
namespace {

int dev_index_of(const Tensor &t) {
  return t.is_cuda() ? (t.device().index >= 0 ? t.device().index : 0) : -1;
}
/** The device guard role (ATen's CUDAGuard): save/set/restore the current
 *  device around the launch. */
struct Cudaguard {
  int prev = -1;
  explicit Cudaguard(int dev) { cudaGetDevice(&prev); cudaSetDevice(dev); }
  ~Cudaguard() { cudaSetDevice(prev); }
};

// The three vendored instantiations (flash_fwd_launch_template.h's sm8x
// branches): hdim128 non-causal <128,128,32,4>, hdim128 causal <128,64,64,4>,
// hdim96 non-causal <96,128,64,4> (head_dim 72 rounds up). Declared in
// flash.h, defined by the explicit instantiations in the vendored .cu files.
using FlashFwd = void (*)(pytorch_flash::Flash_fwd_params &, cudaStream_t);

FlashFwd flash_fwd_kernel_for(int head_size, bool is_causal) {
  if (head_size <= 64 || head_size > 128) return nullptr;  // hdim 32/64/192/256 not vendored
  if (head_size <= 96) {
    // run_mha_fwd_hdim96: only the sm8x non-causal branch is vendored.
    return is_causal ? nullptr
                     : &pytorch_flash::run_mha_fwd_<cutlass::bfloat16_t, 96, false>;
  }
  return is_causal ? &pytorch_flash::run_mha_fwd_<cutlass::bfloat16_t, 128, true>
                   : &pytorch_flash::run_mha_fwd_<cutlass::bfloat16_t, 128, false>;
}

SdpaFlashRouteStats &route_stats() {
  static SdpaFlashRouteStats stats;
  return stats;
}


// ---- can_use_flash_attention (sdp_utils.cpp:1047), the FULL claim the chooser
// sees. The vendor scope narrows further at the launch (the flash_fwd_kernel_for /
// splitkv / seqlen_q gates below).

// check_dtypes_flash_attention -> check_dtypes_low_precision (sm89 has no FA3,
// userEnabledFA3SDP only matters on sm90+): fp16/bf16.
bool check_dtypes_flash(const Tensor &q) {
  return q.scalar_type() == DType::BFloat16 || q.scalar_type() == DType::Half;
}

const cudaDeviceProp *device_props() {
  static const cudaDeviceProp *props = [] {
    cudaDeviceProp *p = new cudaDeviceProp;
    cudaGetDeviceProperties(p, 0);
    return p;
  }();
  return props;
}

// check_flash_attention_hardware_support: sm80 <= sm <= sm121.
bool check_flash_hardware() {
  const auto *dprops = device_props();
  return !(dprops->major < 8 || dprops->major > 12 ||
           (dprops->major == 12 && dprops->minor > 1));
}

bool check_tensor_shapes(const Tensor &q, const Tensor &k, const Tensor &v) {
  return q.dim() == 4 && k.dim() == 4 && v.dim() == 4;
}

// check_head_dim_size_flash<caller_is_meff=false>: same last dim, <= 256. No
// multiple-of-8 gate at this level - attention.cpp's flash branch pads the head
// dim afterwards (pad_last_dim); the vendored kernels skip that padding, so the
// launch claim re-adds the gate.
bool check_head_dim_size_flash(const Tensor &q, const Tensor &k, const Tensor &v) {
  const auto qd = q.size(-1), kd = k.size(-1), vd = v.size(-1);
  return qd == kd && qd == vd && qd <= 256;
}

bool check_batch_and_heads(const Tensor &q, const Tensor &k, const Tensor &v,
                           bool enable_gqa) {
  // check_batch_size_and_num_heads_dense<supports_gqa=true, requires_same=true,
  // supports_mqa=true>: GQA divides (k==v heads), non-GQA wants equal heads with
  // an MQA escape.
  if (!(q.size(0) == k.size(0) && q.size(0) == v.size(0))) return false;
  const int64_t q_heads = q.size(-3), k_heads = k.size(-3), v_heads = v.size(-3);
  if (q_heads == k_heads && q_heads == v_heads) return true;
  if (enable_gqa) {
    return k_heads == v_heads && q_heads % k_heads == 0;
  }
  // supports_mqa: q_heads > 0 with k == v == 1.
  return q_heads > 0 && k_heads == 1 && v_heads == 1;
}

}  // namespace

bool sdpaclaims::can_use_flash(const SdpParams &p) {
  const Tensor &query = p.query;
  const Tensor &key = p.key;
  const Tensor &value = p.value;
  // check_runtime_disabled_flash: the process default (comfy never turns flash off).
  // check_all_tensors_on_device + check_for_attn_mask: flash rejects any mask.
  if (!query.is_cuda() || p.attn_mask.has_value()) return false;
  if (!check_tensor_shapes(query, key, value)) return false;
  if (!check_head_dim_size_flash(query, key, value)) return false;
  if (!check_flash_hardware()) return false;
  // check_requires_grad_and_head_dim_gt192...: inference-only tensors (no
  // autograd), the gate folds away.
  // check_flash_causal_non_square_seqlens: causal is lower-right aligned in
  // FAV2, non-square is rejected.
  if (p.is_causal && query.size(-2) != key.size(-2)) return false;
  if (!check_dtypes_flash(query)) return false;
  if (!check_batch_and_heads(query, key, value, p.enable_gqa)) return false;
  // check_nonzero_sequence_lengths_dense.
  if (query.size(-2) == 0 || key.size(-2) == 0) return false;
  // check_last_dim_stride_equals_1_dense<ignore_singleton_dim=true>.
  if (!(query.stride(-1) == 1 && key.stride(-1) == 1 && value.stride(-1) == 1)) {
    if (query.size(-1) != 1) return false;
  }
  return true;
}

namespace {

// The vendor-scope launch claim: what the vendored kernel set can actually run
// beyond can_use_flash (which is ATen-exact and must stay that way - the chooser
// rides on it).
bool vendor_can_launch_flash(const Tensor &query, bool is_causal) {
  // The vendored instantiations are bf16 only.
  if (query.scalar_type() != DType::BFloat16) return false;
  // check_flash_hardware's vendor half: the sm8x traits branches are what the
  // vendored files hold (sm80 would take the <128,128,64,4> non-sm8x branch).
  const auto *dprops = device_props();
  if (!(dprops->major == 8 && dprops->minor > 0)) return false;
  // attention.cpp pads non-multiple-of-8 head dims before flash sees them; the
  // vendored path does not replicate pad_last_dim.
  if (query.size(-1) % 8 != 0) return false;
  // mha_fwd's seqlenq_ngroups_swapped reshaping (seqlen_q == 1) is not
  // transcribed.
  if (query.size(-2) == 1) return false;
  (void)is_causal;
  return true;
}

// ---- flash_api.cpp helpers, verbatim (dense, dropout-free, no alibi, no
// softcap, no local windows - exactly the inputs attention.cu's walk feeds
// mha_fwd for these segments).

auto round_multiple(int x, int m) { return (x + m - 1) / m * m; }

void set_params_fprop(pytorch_flash::Flash_fwd_params &params, size_t b, size_t seqlen_q,
                      size_t seqlen_k, size_t seqlen_q_rounded, size_t seqlen_k_rounded, size_t h,
                      size_t h_k, size_t d, size_t d_rounded, const Tensor &q,
                      const Tensor &k, const Tensor &v, const Tensor &out,
                      void *softmax_lse_d, float softmax_scale, int window_size_left,
                      int window_size_right) {
  params = {};
  params.is_bf16 = q.dtype() == DType::BFloat16;
  params.q_ptr = q.data_ptr();
  params.k_ptr = k.data_ptr();
  params.v_ptr = v.data_ptr();
  params.q_row_stride = q.stride(-3);
  params.k_row_stride = k.stride(-3);
  params.v_row_stride = v.stride(-3);
  params.q_head_stride = q.stride(-2);
  params.k_head_stride = k.stride(-2);
  params.v_head_stride = v.stride(-2);
  params.o_ptr = out.data_ptr();
  params.o_row_stride = out.stride(-3);
  params.o_head_stride = out.stride(-2);
  // Dense: cu_seqlens is null, so the batch strides ride the leading axis.
  params.q_batch_stride = q.stride(0);
  params.k_batch_stride = k.stride(0);
  params.v_batch_stride = v.stride(0);
  params.o_batch_stride = out.stride(0);
  params.cu_seqlens_q = nullptr;
  params.cu_seqlens_k = nullptr;
  params.seqused_k = nullptr;
  params.p_ptr = nullptr;
  params.softmax_lse_ptr = softmax_lse_d;
  params.b = static_cast<int>(b);
  params.h = static_cast<int>(h);
  params.h_k = static_cast<int>(h_k);
  params.h_h_k_ratio = static_cast<int>(h / h_k);
  params.seqlen_q = static_cast<int>(seqlen_q);
  params.seqlen_k = static_cast<int>(seqlen_k);
  params.seqlen_q_rounded = static_cast<int>(seqlen_q_rounded);
  params.seqlen_k_rounded = static_cast<int>(seqlen_k_rounded);
  params.d = static_cast<int>(d);
  params.d_rounded = static_cast<int>(d_rounded);
  params.softcap = 0.0;
  params.scale_softmax = softmax_scale;
  params.scale_softmax_log2 = static_cast<float>(softmax_scale * M_LOG2E);
  params.p_dropout = 1.f;
  params.p_dropout_in_uint8_t = static_cast<uint8_t>(std::floor(1.f * 255.0));
  params.rp_dropout = 1.f;
  params.scale_softmax_rp_dropout = 1.f * params.scale_softmax;
  params.is_causal = window_size_left < 0 && window_size_right == 0;
  params.window_size_left = window_size_left;
  params.window_size_right = window_size_right;
  params.is_seqlens_k_cumulative = true;
  params.unpadded_lse = false;
  params.seqlenq_ngroups_swapped = false;
}

// num_splits_heuristic (flash_api.cpp:297): identical arithmetic, so the
// splitkv decision matches the reference bit for bit on this GPU.
int num_splits_heuristic(int batch_nheads_mblocks, int num_SMs, int num_n_blocks, int max_splits) {
  if (static_cast<float>(batch_nheads_mblocks) >= 0.8f * static_cast<float>(num_SMs)) return 1;
  max_splits = std::min({max_splits, num_SMs, num_n_blocks});
  float max_efficiency = 0.f;
  std::vector<float> efficiency;
  efficiency.reserve(max_splits);
  auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
  auto is_split_eligible = [&ceildiv, &num_n_blocks](int num_splits) {
    return num_splits == 1 || ceildiv(num_n_blocks, num_splits) != ceildiv(num_n_blocks, num_splits - 1);
  };
  for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
    if (!is_split_eligible(num_splits)) {
      efficiency.push_back(0.f);
    } else {
      float n_waves = static_cast<float>(batch_nheads_mblocks * num_splits) /
                      static_cast<float>(num_SMs);
      float eff = n_waves / std::ceil(n_waves);
      if (eff > max_efficiency) max_efficiency = eff;
      efficiency.push_back(eff);
    }
  }
  for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
    if (!is_split_eligible(num_splits)) continue;
    if (efficiency[static_cast<size_t>(num_splits) - 1] >= 0.85 * max_efficiency) {
      return num_splits;
    }
  }
  return 1;
}

// The splitkv half of set_params_splitkv (flash_api.cpp:339): the accum
// allocations only exist on the num_splits > 1 branch, which the vendored
// kernel set does not cover - the claim requires 1, and anything else stands
// down to the ATen path (which runs the reference splitkv kernels).
int splitkv_num_splits(int batch_size, int num_heads, int head_size, int max_seqlen_k,
                       int max_seqlen_q, const cudaDeviceProp *dprops) {
  const int block_n = head_size <= 64 ? 256 : (head_size <= 128 ? 128 : 64);
  const int num_n_blocks = (max_seqlen_k + block_n - 1) / block_n;
  const int num_m_blocks = (max_seqlen_q + 64 - 1) / 64;
  return num_splits_heuristic(batch_size * num_heads * num_m_blocks,
                              dprops->multiProcessorCount * 2, num_n_blocks, 128);
}

}  // namespace

Tensor sdpa_flash(const Tensor &query, const Tensor &key, const Tensor &value,
                      double dropout_p, bool is_causal, std::optional<double> scale,
                      bool enable_gqa) {
  // comfy.ops.scaled_dot_product_attention owns the branch: below 128K query
  // elements the plain global order runs, at or above it the comfy priority
  // {flash, cudnn, efficient, math} wraps the whole call (ops.py:74-118).
  // Internalizing the wrapper keeps the vendored path and the chooser verdict
  // under the same order the reference holds, so callers cannot reach this
  // with the bare torch contract. Flash sits first in both orders, so a
  // shape flash accepts is flash either way.

  const auto *dprops = device_props();
  const int head_size = static_cast<int>(query.size(-1));
  const sdpaclaims::SdpParams claim_p{query, key, value, std::nullopt, dropout_p,
                                      is_causal, enable_gqa};
  FlashFwd launch =
      sdpaclaims::can_use_flash(claim_p) && dropout_p == 0.0 &&
              vendor_can_launch_flash(query, is_causal)
          ? flash_fwd_kernel_for(head_size, is_causal)
          : nullptr;
  const int64_t seqlen_q = query.size(-2), seqlen_k = key.size(-2);
  if (launch != nullptr) {
    // set_params_splitkv decides between the standard and splitkv kernels;
    // only the standard one is vendored, so any other verdict stands down.
    if (splitkv_num_splits(static_cast<int>(query.size(0)), static_cast<int>(query.size(-3)),
                           head_size, static_cast<int>(seqlen_k), static_cast<int>(seqlen_q),
                           dprops) != 1) {
      launch = nullptr;
    }
  }
  if (launch == nullptr) {
    throw std::runtime_error(
        "sdpa_flash: unsupported form (q " + std::to_string(query.size(0)) + "x" +
        std::to_string(query.size(1)) + "x" + std::to_string(query.size(2)) + "x" +
        std::to_string(query.size(3)) + " seqlen_q " + std::to_string(seqlen_q) +
        " head_size " + std::to_string(head_size) + (is_causal ? " causal" : "") +
        (enable_gqa ? " gqa" : "") + ")");
  }
  route_stats().direct++;

  // attention.cpp:829-843: the flash branch transposes to (B, S, H, D) views
  // and scales by 1/sqrt(original head dim) - the head dims here are
  // multiple-of-8, so pad_last_dim is the identity and the kernel's %8 check
  // holds by construction.
  Tensor q_t = query.transpose(1, 2);
  Tensor k_t = key.transpose(1, 2);
  Tensor v_t = value.transpose(1, 2);
  const float softmax_scale =
      scale.has_value() ? static_cast<float>(scale.value())
                        : static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_size)));

  const int batch_size = static_cast<int>(q_t.size(0));
  const int num_heads = static_cast<int>(q_t.size(2));
  const int num_heads_k = static_cast<int>(k_t.size(2));
  const int head_size_rounded = round_multiple(head_size, head_size <= 128 ? 32 : 64);
  const int seqlen_q_rounded = round_multiple(static_cast<int>(seqlen_q), 128);
  const int seqlen_k_rounded = round_multiple(static_cast<int>(seqlen_k), 128);
  // Otherwise the kernel would be launched from cuda:0.
  Cudaguard device_guard{static_cast<int>(dev_index_of(q_t))};
  Tensor out = draw::create_empty_like(q_t);
  Tensor softmax_lse =
      draw::create_empty({batch_size, num_heads, seqlen_q}, DType::Float, q_t.device());

  pytorch_flash::Flash_fwd_params params;
  set_params_fprop(params, batch_size, seqlen_q, seqlen_k, seqlen_q_rounded, seqlen_k_rounded,
                   num_heads, num_heads_k, head_size, head_size_rounded, q_t, k_t, v_t, out,
                   softmax_lse.data_ptr(), softmax_scale,
                   /*window_size_left=*/-1,
                   /*window_size_right=*/is_causal ? 0 : -1);

  launch(params, c10::cuda::getCurrentCUDAStream().stream());
  return out.transpose(1, 2);
}

const SdpaFlashRouteStats &sdpa_flash_route_stats() { return route_stats(); }

}  // namespace draw
