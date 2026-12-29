// ATen 2.14's memory-efficient SDPA branch, dense forward, replicated call for
// call. Sources transcribed (pytorch v2.14.0 = tag 2b3ec348; the venv214 wheel
// was built from 08187d9e, one test-only commit earlier - the transformers
// subtree is identical between them):
//   aten/src/ATen/native/transformers/attention.cpp:574-639 - the walk's
//     mask handling (convert_boolean_attn_mask, preprocess_mask's pad-to-8 +
//     expand) that feeds the efficient branch its additive bias;
//   aten/src/ATen/native/transformers/attention.cpp:789-856 - the composite
//     walk's efficient_attention case: the backend choice (asked through
//   at::_fused_sdp_choice, the same stub call the reference makes under the
//     held priority state) and the logsumexp decision;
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

#include <ATen/SDPBackend.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/transformers/sdp_utils_cpp.h>
#include <c10/cuda/CUDAGuard.h>

#include "ops.h"
#include "create.h"

#include <cmath>
#include <limits>

namespace draw {
namespace {

SdpaMemeffRouteStats &route_stats() {
  static SdpaMemeffRouteStats stats;
  return stats;
}

bool memeff_sdpa_enabled() {
  const char *flag = std::getenv("DRAW_SDPA_MEMEFF");
  return !(flag && *flag == '0');
}

// attention.cpp:579-592: bool masks become additive - 0 where the mask holds,
// -inf where it does not, in the query's dtype.
std::optional<at::Tensor> convert_boolean_attn_mask(const std::optional<at::Tensor> &attn_mask,
                                                    caffe2::TypeMeta dtype) {
  if (!attn_mask.has_value()) {
    return std::nullopt;
  }
  if (attn_mask->dtype() == at::kBool) {
    constexpr double neg_inf = -std::numeric_limits<double>::infinity();
    return at::where(*attn_mask, 0.0,
                     at::scalar_tensor(neg_inf, at::TensorOptions()
                                                   .dtype(dtype)
                                                   .device(attn_mask->device())));
  }
  return attn_mask;
}

// attention.cpp:600-614: every non-last stride must be a multiple of the
// mem_eff alignment (8) with a unit last stride.
bool aligned_tensor8(const at::Tensor &tensor) {
  constexpr int alignment = 8;
  for (const auto i : c10::irange(tensor.dim() - 1)) {
    if (tensor.stride(i) % alignment != 0) return false;
  }
  return tensor.stride(-1) == 1;
}

// attention.cpp:616-622: pad the last dim to a multiple of 8, then slice back
// - the slice keeps stride(-2) at the padded width, which is what makes the
// kernel's bias loads aligned.
at::Tensor pad_bias8(const at::Tensor &attn_bias) {
  constexpr int alignment = 8;
  const auto last_dim_size = attn_bias.size(-1);
  auto pad_count = alignment - (last_dim_size % alignment);
  auto padded_bias = draw::create_pad(attn_bias, {0, pad_count});
  return padded_bias.slice(-1, 0, last_dim_size);
}

// attention.cpp:624-639: pad-if-unaligned then expand to (B, H, L_q, L_kv).
at::Tensor preprocess_mask(const at::Tensor &mask, const at::Tensor &query, const at::Tensor &key,
                           const at::Tensor & /*value*/) {
  at::Tensor result_mask = mask;
  if (!aligned_tensor8(mask)) {
    result_mask = pad_bias8(mask);
  }
  return result_mask.expand({query.size(0), query.size(1), query.size(2), key.size(2)});
}

// attention.cpp:669-679: the reference only materializes the logsumexp when
// autograd would read it back; inference tensors never do.
bool should_compute_logsumexp_with_attn_mask(const at::Tensor &query, const at::Tensor &key,
                                             const at::Tensor &value,
                                             const std::optional<at::Tensor> &attn_mask) {
  const bool any_inputs_require_grad = query.requires_grad() || key.requires_grad() ||
                                       value.requires_grad() ||
                                       (attn_mask.has_value() && attn_mask->requires_grad());
  return any_inputs_require_grad && at::GradMode::is_enabled();
}

}  // namespace

at::Tensor sdpa_memeff(const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
                       const std::optional<at::Tensor> &attn_mask, double dropout_p,
                       bool is_causal, std::optional<double> scale, bool enable_gqa) {
  // comfy.ops.scaled_dot_product_attention owns the branch: below 128K query
  // elements the plain global order runs, at or above it the comfy priority
  // {flash, cudnn, efficient, math} wraps the call (ops.py:74-118). The
  // wrapper holds that state for both the claim and the launch, so the
  // reference's decision and ours see the same priority list.
  const SdpPriority comfy_order(query.numel());

  // Vendor scope: dropout, is_causal and non-4D inputs stand down (the
  // census's mem_eff segments are 4D, dropout-free and masked-or-unmasked,
  // never causal - the causal segments are the flash family; the walk
  // normalizes 3D to 4D before choosing, but the transcribed launch only
  // takes the dense 4D form). DRAW_SDPA_MEMEFF=0 forces the ATen path.
  if (!memeff_sdpa_enabled() || dropout_p != 0.0 || is_causal || query.dim() != 4 ||
      key.dim() != 4 || value.dim() != 4) {
    route_stats().fallback++;
    return at::scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                            scale, enable_gqa);
  }

  // attention.cpp:813-820: the walk asks the choice stub (our call goes
  // through the dispatcher to the same _fused_sdp_choice_cuda) under the held
  // priority state, with the ORIGINAL attn_mask. Only an efficient verdict
  // proceeds; anything else falls to at::SDPA, which reproduces the
  // reference's landing (flash, cudnn, math or its errors) exactly.
  const int64_t choice =
      at::_fused_sdp_choice(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa);
  if (choice != static_cast<int64_t>(at::SDPBackend::efficient_attention)) {
    route_stats().fallback++;
    return at::scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                            scale, enable_gqa);
  }

  // attention.cpp:847-854: the efficient branch's mask preprocessing.
  auto mask = convert_boolean_attn_mask(attn_mask, query.dtype());
  if (mask.has_value()) {
    mask = preprocess_mask(mask.value(), query, key, value);
  }
  const bool compute_logsumexp =
      should_compute_logsumexp_with_attn_mask(query, key, value, mask);

  // attention.cu:1313-1315: process_chunk's causal mapping (NoCustomMask
  // here - is_causal stood down above).
  const sdp::CustomMaskType custom_mask_type = sdp::CustomMaskType::NoCustomMask;
  at::Tensor out = memeff::launch_efficient_forward(query, key, value, mask, dropout_p,
                                                    static_cast<int64_t>(custom_mask_type),
                                                    compute_logsumexp, scale);
  if (!out.defined()) {
    // The transcribed launchKernel checks rejected what ATen's chooser
    // accepted - stand down and let ATen run (or error on) the same input.
    route_stats().fallback++;
    return at::scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal,
                                            scale, enable_gqa);
  }
  route_stats().direct++;
  return out;
}

const SdpaMemeffRouteStats &sdpa_memeff_route_stats() { return route_stats(); }

}  // namespace draw
