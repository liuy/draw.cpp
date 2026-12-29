// Host side of the norm C family: guards, the escape hatch, and the ATen
// fallbacks. The numeric contracts are receipts from the ATen v2.14.0 sources;
// the dispatch archaeology below cites the exact files the guards mirror.
//
// Dispatch receipts (v2.14.0):
// - rms_norm: native/layer_norm.cpp rms_norm_symint -> channels-last / complex
//   / weight-dtype-mismatch take the mean-of-squares composite; otherwise
//   _fused_rms_norm_cuda -> RmsNormKernelImpl -> the SAME
//   LayerNormKernelImplInternal gate as LN (native/cuda/layer_norm_kernel.cu):
//   vectorized when T in {float, Half, BFloat16}, N <= 2^24, N % 4 == 0 and
//   X/Y/gamma/beta are aligned to 4*sizeof(T) bytes (8 for bf16, 16 for fp32);
//   the strided RowwiseMomentsCUDAKernel otherwise. The vectorized kernel is
//   one (32,4)-thread block per row: vec4 steps in thrx-strided order, Welford
//   (LN) or sum of squares (RMS) with -fmad FMAs, shuffle-down tree, 4-warp
//   shared combine (offsets 2,1), sigma2/N, rstd = rsqrtf(sigma2/N + eps);
//   rms applies gamma * (rstd * x), LN no-affine rstd * (x - mean), LN affine
//   gamma * (rstd * (x - mean)) + beta with the mul+add contracted to one FMA.
// - layer_norm: native/cuda/layer_norm_kernel.cu layer_norm_cuda, same gate,
//   input expect_contiguous()'d first (the wrapper's .contiguous() mirrors it).
// - group_norm: native/group_norm.cpp native_group_norm forces CUDA to NCHW
//   Contiguous (memory_format unconditionally Contiguous on CUDA), Y =
//   empty_like(Contiguous), stats stored in the input dtype with fp32 acc
//   copies; native/cuda/group_norm_kernel.cu runs RowwiseMomentsCUDAKernel
//   (WelfordOps, eps static_cast<scalar_t> - fp16-rounded for Half!), then
//   ComputeFusedParamsCUDAKernel (a = rstd*gamma; b = -a*mean + beta as a
//   -fmad FMA) and the a*x + b fma apply. threads = D*HxW < 512 ? 32 : 512,
//   BlockReduce = warp tree + shared[wid] + warp-0 tree with nf==0 guards.
// - batch_norm eval: Normalization.cpp's _select_batch_norm_backend needs
//   weight.defined() for cudnn, so the weight/bias-free eval call is Native;
//   batch_norm_cuda_out copies running_mean to fp32, batch_norm_calc_invstd =
//   rsqrtf(var + eps) in fp32 (c10::cuda::compat::rsqrt), and
//   batch_norm_transform_input_kernel (train branch reading the precomputed
//   invstd) computes static_cast<Half>(gamma*(x-mean)*invstd + beta) with
//   gamma=1, beta=0.
#include "norm.h"
#include "create.h"

#include <ATen/cuda/CUDAContext.h>

#include <cstdlib>
#include <type_traits>

#include "kernels.h"

namespace draw {
namespace {

bool norm_enabled() {
  // Per-call read (the DRAW_* convention): the escape hatch must be flippable
  // mid-process, which is how the A/B tests exercise both routes.
  const char *flag = std::getenv("DRAW_OPS_NORM");
  return !(flag && *flag == '0');
}

NormRouteStats &stats() {
  static NormRouteStats s;
  return s;
}

cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }

// The vectorized gate's alignment: 4 * sizeof(T) bytes on every claimed tensor.
bool row_aligned(const void *p, size_t bytes) {
  return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

template <typename T>
size_t vec_alignment() {
  return 4 * sizeof(T);
}

bool row_norm_claimable(const at::Tensor &x, int64_t n, const at::Tensor &w,
                        const at::Tensor &b) {
  if (!norm_enabled() || !x.is_cuda() || x.numel() == 0 || n <= 0 || n % 4 != 0 ||
      n > (int64_t{1} << 24)) {
    return false;
  }
  const bool bf16 = x.scalar_type() == at::kBFloat16;
  if (!bf16 && x.scalar_type() != at::kFloat) return false;
  // The affine tensors arrive in the call sites as either both-defined or
  // both-absent; a mixed form is not a surveyed shape, and ATen's gate needs
  // matching dtypes anyway.
  const bool affine_ok =
      (w.defined() == b.defined()) &&
      (!w.defined() || (w.scalar_type() == x.scalar_type() && w.numel() == n)) &&
      (!b.defined() || (b.scalar_type() == x.scalar_type() && b.numel() == n));
  if (!affine_ok) return false;
  // Contiguous-memory-format inputs only: ATen's rms entry would take the
  // composite chain for channels-last, and the wrapper must not claim it.
  if (x.suggest_memory_format() != at::MemoryFormat::Contiguous) return false;
  return true;
}

template <typename T>
at::Tensor run_norm_row(const at::Tensor &x, int64_t n, const at::Tensor &w,
                        const at::Tensor &b, bool rms, double eps) {
  const at::Tensor xc = x.contiguous();  // layer_norm_cuda's expect_contiguous
  const at::Tensor wc = w.defined() ? w.contiguous() : w;
  const at::Tensor bc = b.defined() ? b.contiguous() : b;
  if (!row_aligned(xc.const_data_ptr(), vec_alignment<T>()) ||
      (wc.defined() && !row_aligned(wc.const_data_ptr(), vec_alignment<T>())) ||
      (bc.defined() && !row_aligned(bc.const_data_ptr(), vec_alignment<T>()))) {
    return {};
  }
  at::Tensor out = draw::create_empty_like(xc);
  const int64_t rows = xc.numel() / n;
  if (rms) {
    if constexpr (std::is_same_v<T, at::BFloat16>) {
      draw_norm_rms_bf16(xc.const_data_ptr(), wc.defined() ? wc.const_data_ptr() : nullptr,
                         out.data_ptr(), rows, static_cast<int>(n), static_cast<float>(eps),
                         stream());
    } else {
      draw_norm_rms_f32(xc.const_data_ptr(), wc.defined() ? wc.const_data_ptr() : nullptr,
                        out.data_ptr(), rows, static_cast<int>(n), static_cast<float>(eps),
                        stream());
    }
  } else {
    if constexpr (std::is_same_v<T, at::BFloat16>) {
      draw_norm_ln_bf16(xc.const_data_ptr(), wc.defined() ? wc.const_data_ptr() : nullptr,
                        bc.defined() ? bc.const_data_ptr() : nullptr, out.data_ptr(), rows,
                        static_cast<int>(n), static_cast<float>(eps), stream());
    } else {
      draw_norm_ln_f32(xc.const_data_ptr(), wc.defined() ? wc.const_data_ptr() : nullptr,
                       bc.defined() ? bc.const_data_ptr() : nullptr, out.data_ptr(), rows,
                       static_cast<int>(n), static_cast<float>(eps), stream());
    }
  }
  return out;
}

}  // namespace

at::Tensor norm_rms_norm(const at::Tensor &x, at::IntArrayRef normalized_shape,
                         const at::Tensor &weight, double eps) {
  // Production rms calls always carry the affine weight; keep the claim
  // surface equal to the tested surface.
  if (normalized_shape.size() == 1 && weight.defined() &&
      row_norm_claimable(x, normalized_shape[0], weight, weight)) {
    at::Tensor out;
    if (x.scalar_type() == at::kBFloat16) {
      out = run_norm_row<at::BFloat16>(x, normalized_shape[0], weight, at::Tensor(),
                                       /*rms=*/true, eps);
    } else {
      out = run_norm_row<float>(x, normalized_shape[0], weight, at::Tensor(), /*rms=*/true, eps);
    }
    if (out.defined()) {
      ++stats().rms;
      return out;
    }
  }
  ++stats().fallback;
  return at::rms_norm(x, normalized_shape, weight, eps);
}

at::Tensor norm_layer_norm(const at::Tensor &x, at::IntArrayRef normalized_shape,
                           const at::Tensor &weight, const at::Tensor &bias, double eps) {
  if (normalized_shape.size() == 1 &&
      row_norm_claimable(x, normalized_shape[0], weight, bias)) {
    at::Tensor out;
    if (x.scalar_type() == at::kBFloat16) {
      out = run_norm_row<at::BFloat16>(x, normalized_shape[0], weight, bias, /*rms=*/false, eps);
    } else {
      out = run_norm_row<float>(x, normalized_shape[0], weight, bias, /*rms=*/false, eps);
    }
    if (out.defined()) {
      ++stats().layer_norm;
      return out;
    }
  }
  ++stats().fallback;
  return at::layer_norm(x, normalized_shape, weight, bias, eps);
}

at::Tensor norm_group_norm(const at::Tensor &x, int64_t groups, const at::Tensor &weight,
                           const at::Tensor &bias, double eps) {
  // The surveyed shape: fp16 4-D with fp16 affine (the flux2 attention norms).
  // Half input would make the stats mixed-dtype for fp32 weights - not a
  // surveyed form, so the affine must be fp16 to claim.
  if (norm_enabled() && x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 4 &&
      x.numel() > 0 && weight.defined() && bias.defined() &&
      weight.scalar_type() == at::kHalf && bias.scalar_type() == at::kHalf &&
      weight.numel() == x.size(1) && bias.numel() == x.size(1) && x.size(1) % groups == 0 &&
      groups > 0 && (x.size(2) * x.size(3)) > 1) {
    ++stats().group_norm;
    const int64_t n_img = x.size(0), c = x.size(1), hxw = x.size(2) * x.size(3);
    // ATen forces NCHW Contiguous on CUDA and yields an NCHW-contiguous Y.
    const at::Tensor xc = x.contiguous();
    const at::Tensor out =
        draw::create_empty(xc.sizes(), xc.options(), at::MemoryFormat::Contiguous);
    at::Tensor mean_acc = draw::create_empty({n_img * groups}, xc.options().dtype(at::kFloat));
    at::Tensor rstd_acc = draw::create_empty({n_img * groups}, xc.options().dtype(at::kFloat));
    // eps is fp16-rounded at ATen's launch site (static_cast<scalar_t>(eps)):
    // double -> float -> Half -> float, each step the same rounding as ATen's.
    const float eps_h = static_cast<float>(static_cast<at::Half>(static_cast<float>(eps)));
    draw_norm_group_norm_f16(xc.const_data_ptr(), weight.const_data_ptr(), bias.const_data_ptr(),
                             out.data_ptr(), mean_acc.data_ptr(), rstd_acc.data_ptr(), n_img,
                             static_cast<int>(c), static_cast<int>(hxw), static_cast<int>(groups),
                             eps_h, stream());
    return out;
  }
  ++stats().fallback;
  return at::group_norm(x, groups, weight, bias, eps, true);
}

at::Tensor norm_batch_norm_eval(const at::Tensor &x, const at::Tensor &running_mean,
                                const at::Tensor &running_var, double eps) {
  // The surveyed form: fp16 contiguous NCHW, fp16 running stats, no affine.
  // ATen's cudnn selector needs a defined weight, so this form is Native.
  if (norm_enabled() && x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 4 &&
      x.is_contiguous() && x.numel() > 0 && running_mean.defined() && running_var.defined() &&
      running_mean.scalar_type() == at::kHalf && running_var.scalar_type() == at::kHalf &&
      running_mean.numel() == x.size(1) && running_var.numel() == x.size(1)) {
    ++stats().batch_norm;
    at::Tensor out = draw::create_empty_like(x);
    const int c = static_cast<int>(x.size(1));
    const int hxw = static_cast<int>(x.size(2) * x.size(3));
    draw_norm_batch_norm_f16(x.const_data_ptr(), running_mean.const_data_ptr(),
                             running_var.const_data_ptr(), out.data_ptr(), x.numel(), c, hxw,
                             static_cast<float>(eps), stream());
    return out;
  }
  ++stats().fallback;
  return at::batch_norm(x, at::Tensor(), at::Tensor(), running_mean, running_var,
                        /*training=*/false, /*momentum=*/0.1, eps, /*cudnn_enabled=*/true);
}

const NormRouteStats &norm_route_stats() { return stats(); }
}  // namespace draw
