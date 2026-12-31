// ATen 2.14's memory-efficient SDPA branch, dense forward, replicated call for
// call. Sources transcribed (pytorch v2.14.0 = tag 2b3ec348; the venv214 wheel
// was built from 08187d9e, one test-only commit earlier - the transformers
// subtree is identical between them):
//   aten/src/ATen/native/transformers/attention.cpp:574-639 - the walk's
//     mask handling (convert_boolean_attn_mask, preprocess_mask's pad-to-8 +
//     expand) that feeds the efficient branch its additive bias;
//   aten/src/ATen/native/transformers/cuda/sdp_utils.cpp:1185-1237 -
//     select_sdp_backend's priority walk (the chooser the reference runs
//     through _fused_sdp_choice under the held priority state);
//   aten/src/ATen/native/transformers/cuda/attention.cu:1285-1401 -
//     _scaled_dot_product_efficient_attention's dense path (the batch > 65535
//     chunking never fires for these shapes);
//   aten/src/ATen/native/transformers/cuda/attention.cu:1515-2003 -
//     _efficient_attention_forward's dense CUDA path, narrowed in
//     sdpa_memeff_kernels.cu to the vendored cutlassF instantiations.
// The kernels are the vendored third_party/mem-eff-attn objects (pytorch's
// subtree, unmodified), compiled by CMakeLists.txt's MEMEFF_NVCC rules with
// the wheel's exact flags - SASS-identical to libtorch_cuda.so's sm_86
// mem_eff cubins (sm_89 runs those via binary compatibility, same as the
// reference).
#include "sdpa_memeff.h"
#include "sdpa_claims.h"

#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>

#include "create.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace draw {
namespace {

SdpaMemeffRouteStats &route_stats() {
  static SdpaMemeffRouteStats stats;
  return stats;
}

std::string shape_str(const Tensor &t) {
  std::string s;
  for (int64_t i = 0; i < t.dim(); i++) {
    s += (i ? "x" : "") + std::to_string(t.size(i));
  }
  return s;
}

// attention.cpp:579-592: bool masks become additive - 0 where the mask holds,
// -inf where it does not, in the query's dtype.
std::optional<Tensor> convert_boolean_attn_mask(const std::optional<Tensor> &attn_mask,
                                                DType dtype) {
  if (!attn_mask.has_value()) {
    return std::nullopt;
  }
  if (attn_mask->scalar_type() == DType::Bool) {
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    const TensorOptions opts = TensorOptions().dtype_(dtype).device_(attn_mask->device());
    return where(*attn_mask, full({}, 0.0, opts), full({}, neg_inf, opts));
  }
  return attn_mask;
}

// attention.cpp:600-614: every non-last stride must be a multiple of the
// mem_eff alignment (8) with a unit last stride.
bool aligned_tensor8(const Tensor &tensor) {
  constexpr int alignment = 8;
  for (int64_t i = 0; i < tensor.dim() - 1; i++) {
    if (tensor.stride(i) % alignment != 0) return false;
  }
  return tensor.stride(-1) == 1;
}

// attention.cpp:616-622: pad the last dim to a multiple of 8, then slice back
// - the slice keeps stride(-2) at the padded width, which is what makes the
// kernel's bias loads aligned.
Tensor pad_bias8(const Tensor &attn_bias) {
  constexpr int alignment = 8;
  const auto last_dim_size = attn_bias.size(-1);
  auto pad_count = alignment - (last_dim_size % alignment);
  auto padded_bias = create_pad(attn_bias, {0, pad_count});
  return padded_bias.slice(-1, 0, last_dim_size);
}

// attention.cpp:624-639: pad-if-unaligned then expand to (B, H, L_q, L_kv).
Tensor preprocess_mask(const Tensor &mask, const Tensor &query, const Tensor &key,
                       const Tensor & /*value*/) {
  Tensor result_mask = mask;
  if (!aligned_tensor8(mask)) {
    result_mask = pad_bias8(mask);
  }
  return result_mask.expand({query.size(0), query.size(1), query.size(2), key.size(2)});
}

// attention.cpp:669-679: the reference only materializes the logsumexp when
// autograd would read it back; inference tensors never do.
bool should_compute_logsumexp_with_attn_mask(const Tensor &query, const Tensor &key,
                                             const Tensor &value,
                                             const std::optional<Tensor> &attn_mask) {
  // requires_grad: our tensors carry no autograd, the gate folds away.
  (void)query;
  (void)key;
  (void)value;
  (void)attn_mask;
  return false;
}

// ---- can_use_mem_efficient_attention (sdp_utils.cpp:1098), dense regime.

// minimum_gemm_alignment (sdp_utils.cpp): sm80+ starts at 4 elements, tensor
// cores lift it to 128/bits (8 for half-width, 4 for fp32).
int64_t minimum_gemm_alignment(const Tensor &q) {
  bool is_half = q.scalar_type() == DType::Half || q.scalar_type() == DType::BFloat16;
  int64_t matmul_alignment_mn = 4;  // dprops->major >= 8 (sm80+; this build's floor)
  int64_t bits_per_scalar = is_half ? 16 : 32;
  // use_tensor_cores: sm80+ always true.
  matmul_alignment_mn = std::max(matmul_alignment_mn, 128 / bits_per_scalar);
  return matmul_alignment_mn;
}

}  // namespace

bool sdpaclaims::can_use_mem_efficient(const SdpParams &p) {
  const Tensor &query = p.query;
  const Tensor &key = p.key;
  const Tensor &value = p.value;
  // check_runtime_disabled_mem_efficient: the process default (comfy never turns
  // the backend off globally).
  // check_all_tensors_on_device: the upstream gate inspects the query only (the
  // dispatch stub guarantees the rest).
  if (!query.is_cuda()) return false;
  // check_mem_efficient_hardware_support: sm50 <= sm <= sm121.
  // (check_sm_version<SMVersion<5,0>, SMVersion<12,1>>; this build's GPU is sm89.)
  // check_tensor_shapes: 4-D dense inputs (our own check - the file-local
  // gate sdpa_flash.cpp carries is not shared).
  if (!(query.dim() == 4 && key.dim() == 4 && value.dim() == 4)) {
    return false;
  }
  // check_head_dim_size_mem_efficient: same last dim, q/v multiples of the
  // gemm alignment, positive.
  const int64_t alignment = minimum_gemm_alignment(query);
  const int64_t qd = query.size(-1), vd = value.size(-1);
  if (!(qd == key.size(-1) && qd % alignment == 0 && qd > 0 && vd % alignment == 0 &&
        vd > 0)) {
    return false;
  }
  // check_data_ptr_alignment_mem_efficient: sm80+ wants the storage offset *
  // element_size aligned to the gemm alignment bytes (the pool's base pointers
  // are >= 256B aligned, so the offset decides); empty tensors need nothing.
  const int64_t alignment_bytes = alignment * static_cast<int64_t>(query.element_size());
  const auto offset_ok = [alignment_bytes](const Tensor &t) {
    return t.numel() == 0 ||
           (t.storage_offset() * static_cast<int64_t>(t.element_size())) % alignment_bytes == 0;
  };
  if (!offset_ok(query) || !offset_ok(key) || !offset_ok(value)) return false;
  // dense constraints (has_only_dense_inputs: no nested tensors in this build).
  // check_nonzero_sequence_lengths_dense.
  if (query.size(-2) == 0 || key.size(-2) == 0) return false;
  // check_last_dim_stride_equals_1_dense<ignore_singleton_dim=false>: no
  // singleton escape here, and the mask's last stride must be unit too.
  if (!(query.stride(-1) == 1 && key.stride(-1) == 1 && value.stride(-1) == 1)) return false;
  if (p.attn_mask.has_value() && p.attn_mask->stride(-1) != 1) return false;
  // check_batch_size_and_num_heads_dense<supports_gqa=true, requires_same=true,
  // supports_mqa=true>.
  if (!(query.size(0) == key.size(0) && query.size(0) == value.size(0))) return false;
  const int64_t q_heads = query.size(-3), k_heads = key.size(-3), v_heads = value.size(-3);
  if (!(q_heads == k_heads && q_heads == v_heads)) {
    if (p.enable_gqa) {
      // check_grouped_query_attention<requires_same_num_heads=true>: k==v heads
      // and q_heads % k_heads == 0.
      if (!(k_heads == v_heads && q_heads % k_heads == 0)) return false;
    } else if (!(q_heads > 0 && k_heads == 1 && v_heads == 1)) {
      // supports_mqa: q_heads > 0 with k == v == 1.
      return false;
    }
  }
  // check_tensor_dtype: greater_than_or_equal_sm80_mem_efficient_dtypes.
  if (!(query.scalar_type() == DType::Half || query.scalar_type() == DType::Float ||
        query.scalar_type() == DType::BFloat16)) {
    return false;
  }
  return true;
}

namespace {

// select_sdp_backend (sdp_utils.cpp:1185) over the two priority states the
// comfy.ops wrapper holds (see SdpPriority in the reference wiring): >= 128K
// query elements run {flash, cudnn, efficient, math} (ops.py:71-74), below it
// the process default {flash, efficient, math, cudnn} (Context.h). The
// priority_order init's cudnn-first env branch (check_prefer_cudnn_attention)
// is never taken in the reference environment. Returns the SDPBackend enum
// value, -1 for error (the reference TORCH_CHECKs there).
int chooser(const sdpaclaims::SdpParams &p, bool comfy_order) {
  constexpr int kFlash = 1, kEfficient = 2, kCudnn = 3, kMath = 0;
  int order[4];
  if (comfy_order) {
    order[0] = kFlash;
    order[1] = kCudnn;
    order[2] = kEfficient;
    order[3] = kMath;
  } else {
    order[0] = kFlash;
    order[1] = kEfficient;
    order[2] = kMath;
    order[3] = kCudnn;
  }
  for (const int backend : order) {
    switch (backend) {
      case kFlash:
        if (sdpaclaims::can_use_flash(p)) return kFlash;
        break;
      case kCudnn:
        if (sdpaclaims::can_use_cudnn(p)) return kCudnn;
        break;
      case kEfficient:
        if (sdpaclaims::can_use_mem_efficient(p)) return kEfficient;
        break;
      case kMath:
        return kMath;  // userEnabledMathSDP: the process default.
      default:
        break;
    }
  }
  return -1;
}

}  // namespace

Tensor sdpa_memeff(const Tensor &query, const Tensor &key, const Tensor &value,
                   const std::optional<Tensor> &attn_mask, double dropout_p,
                   bool is_causal, std::optional<double> scale, bool enable_gqa) {
  // Vendor scope: dropout, is_causal and non-4D inputs stand down (the census's
  // mem_eff segments are 4D, dropout-free and masked-or-unmasked, never causal
  // - the causal segments are the flash family; the walk normalizes 3D to 4D
  // before choosing, but the transcribed launch only takes the dense 4D form).
  if (dropout_p != 0.0 || is_causal || query.dim() != 4 || key.dim() != 4 ||
      value.dim() != 4) {
    throw std::runtime_error(
        "sdpa_memeff: unsupported form (dropout " + std::to_string(dropout_p) +
        (is_causal ? " causal" : "") + " q " + shape_str(query) + ")");
  }

  // comfy.ops owns the branch: below 128K query elements the plain global order
  // runs, at or above it the comfy priority {flash, cudnn, efficient, math}
  // (ops.py:74-118).
  const sdpaclaims::SdpParams p{query, key, value, attn_mask, dropout_p,
                                is_causal, enable_gqa};
  const int verdict = chooser(p, query.numel() >= int64_t{1024} * 128);
  // The census's mem_eff call sites (TE layers, the fp32 vision tower, the qwen
  // short masked text segments, both VAEs' middle attention) all land efficient;
  // flash/cudnn/math verdicts are unreachable from production and there is no
  // ATen route left to reproduce their kernels.
  if (verdict != 2 /* efficient_attention */) {
    throw std::runtime_error(
        "sdpa_memeff: the chooser did not land efficient (verdict " +
        std::to_string(verdict) + ", q " + shape_str(query) + " mask " +
        (attn_mask.has_value() ? "yes" : "no") + ")");
  }

  // attention.cpp:847-854: the efficient branch's mask preprocessing.
  std::optional<Tensor> mask = convert_boolean_attn_mask(attn_mask, query.scalar_type());
  if (mask.has_value()) {
    mask = preprocess_mask(mask.value(), query, key, value);
  }
  const bool compute_logsumexp =
      should_compute_logsumexp_with_attn_mask(query, key, value, mask);

  // attention.cu:1313-1315: process_chunk's causal mapping (NoCustomMask here -
  // is_causal stood down above).
  constexpr int64_t kNoCustomMask = 0;  // sdp::CustomMaskType::NoCustomMask
  Tensor out = memeff::launch_efficient_forward(query, key, value, mask, dropout_p,
                                                kNoCustomMask, compute_logsumexp, scale);
  if (!out.defined()) {
    // The transcribed launchKernel checks rejected what the chooser accepted -
    // a transcription mismatch, never a silent stand-down.
    throw std::runtime_error("sdpa_memeff: no vendored kernel for the claimed shape");
  }
  route_stats().direct++;
  return out;
}

const SdpaMemeffRouteStats &sdpa_memeff_route_stats() { return route_stats(); }

}  // namespace draw
