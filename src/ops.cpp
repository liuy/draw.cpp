// Ported from ComfyUI comfy/ldm/flux/{layers,math}.py, comfy/ldm/qwen_image21/model.py,
// comfy/ldm/wan/vae.py and comfy_kitchen (Apache-2.0) backends/eager/{adaln,rope}.py.
#include "ops.h"

#include <ATen/cuda/CUDAContext.h>

#include "kernels.h"
#include "norm.h"
#include "create.h"

#include <cmath>
#include <stdexcept>

namespace draw {
namespace {

// comfy/model_management.py:2034-2046: fp64 is unavailable only on MPS/XPU/DirectML/ixuca,
// none of which this build targets, so the rope math always runs on the tensor's device.
bool supports_fp64() { return true; }

}  // namespace

at::Tensor timestep_embedding(const at::Tensor &t, int dim, double max_period, double time_factor) {
  // flux/layers.py:29-48.
  at::Tensor ts = time_factor * t;
  const int64_t half = dim / 2;
  at::Tensor freqs = at::exp(-std::log(max_period) *
                             draw::create_arange(0, half, at::TensorOptions().dtype(at::kFloat).device(t.device())) /
                             static_cast<double>(half));
  at::Tensor args = ts.unsqueeze(-1).to(at::kFloat) * freqs.unsqueeze(0);
  at::Tensor embedding = draw::create_cat({at::cos(args), at::sin(args)}, -1);
  if (dim % 2) {
    embedding = draw::create_cat({embedding, draw::create_zeros_like(embedding.slice(-1, 0, 1))}, -1);
  }
  if (t.is_floating_point()) embedding = embedding.to(t.options());
  return embedding;
}

at::Tensor rope_pos(const at::Tensor &pos, int dim, int theta) {
  if (dim % 2 != 0) throw std::runtime_error("rope dim must be even, got " + std::to_string(dim));
  // flux/math.py:17-29. The whole chain runs in float64 and only the returned matrix is
  // fp32; the frequencies span many orders of magnitude, and an fp32 linspace would move
  // the low-order pairs enough to show up after 32 blocks.
  at::Device device = supports_fp64() ? pos.device() : at::Device(at::kCPU);
  const int64_t half = dim / 2;
  at::Tensor scale = draw::create_linspace(0.0, static_cast<double>(dim - 2) / dim, half,
                                  at::TensorOptions().dtype(at::kDouble).device(device));
  at::Tensor omega = 1.0 / at::pow(static_cast<double>(theta), scale);
  // einsum("...n,d->...nd") is an outer product against the frequency vector.
  at::Tensor out = pos.to(at::TensorOptions().dtype(at::kFloat).device(device)).unsqueeze(-1) * omega;
  out = draw::create_stack({at::cos(out), -at::sin(out), at::sin(out), at::cos(out)}, -1);
  std::vector<int64_t> shape = out.sizes().vec();
  shape.pop_back();  // the 4 becomes (2, 2)
  shape.push_back(2);
  shape.push_back(2);
  return out.reshape(shape).to(at::TensorOptions().dtype(at::kFloat).device(pos.device()));
}

at::Tensor embed_nd(const at::Tensor &ids, const std::vector<int> &axes_dim, int theta) {
  // flux/layers.py:19-26: one rope per position axis, concatenated along the pair axis.
  const int64_t n_axes = ids.size(-1);
  if (static_cast<size_t>(n_axes) != axes_dim.size()) {
    throw std::runtime_error("ids carry " + std::to_string(n_axes) + " axes, the config has " +
                             std::to_string(axes_dim.size()));
  }
  std::vector<at::Tensor> parts;
  parts.reserve(axes_dim.size());
  for (int64_t i = 0; i < n_axes; i++) {
    parts.push_back(rope_pos(ids.select(-1, i), axes_dim[i], theta));
  }
  return draw::create_cat(parts, -3).unsqueeze(1);
}

at::Tensor apply_rope1(const at::Tensor &x, const at::Tensor &pe) {
  // eager/rope.py:7-13.
  at::Tensor x_ = x.to(pe.scalar_type());
  std::vector<int64_t> reshaped = x_.sizes().vec();
  reshaped.pop_back();
  reshaped.push_back(-1);
  reshaped.push_back(1);
  reshaped.push_back(2);
  x_ = x_.reshape(reshaped);

  // _rope_utils.py:3-14: a segment shorter than the frequency table trims the table.
  at::Tensor freqs = pe;
  if (x.dim() > 2 && freqs.dim() > 2 && x.size(2) != 1 && freqs.size(2) > x.size(2)) {
    freqs = freqs.slice(2, 0, x.size(2));
  }

  at::Tensor x_out = freqs.select(-1, 0) * x_.select(-1, 0);
  x_out.addcmul_(freqs.select(-1, 1), x_.select(-1, 1));
  return x_out.reshape(x.sizes()).to(x.scalar_type());
}

std::pair<at::Tensor, at::Tensor> rms_rope(const at::Tensor &q, const at::Tensor &k,
                                           const at::Tensor &pe, const at::Tensor &q_scale,
                                           const at::Tensor &k_scale, double eps) {
  // eager/rope.py:110-118. F.rms_norm runs on x in its own dtype (fp32 accumulation inside
  // the kernel, bf16 result), and only the rope step upcasts to the fp32 frequency table.
  // Casting x to fp32 first would round the normalized value differently before the rotation.
  // The DiT feeds the packed-qkv chunk views (token stride 3*heads*128) here, so the fused
  // path must take strided rows too - a contiguous-only guard silently falls back to the
  // full ATen chain (rms_norm + apply_rope1), which is slower than the pre-fusion code.
  const bool fast = q.is_cuda() && pe.is_contiguous() &&
                    q_scale.is_contiguous() && k_scale.is_contiguous() &&
                    q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
                    q_scale.scalar_type() == at::kBFloat16 && k_scale.scalar_type() == at::kBFloat16 &&
                    pe.scalar_type() == at::kFloat && pe.dim() == 6 && pe.size(0) == 1 &&
                    pe.size(2) == 1 && pe.size(4) == 2 && pe.size(5) == 2 && q.dim() == 4 &&
                    q.size(0) == 1 && k.size(0) == 1 && q.sizes() == k.sizes() &&
                    q.strides() == k.strides() && q.size(3) == 128 && q.stride(3) == 1 &&
                    q.stride(2) == 128 && q.stride(1) >= q.size(2) * 128 &&
                    (q.stride(1) & 3) == 0 &&
                    pe.size(1) == q.size(1) && pe.size(3) == q.size(3) / 2;
  if (fast) {
    // One kernel replaces both rms_norms and the rotation: the ATen rms_norm reduction
    // (whose order is part of the value) runs in-register per warp, so the fused values
    // are bitwise the ATen chain with a single memory pass. The outputs are dense, like
    // the ATen chain's, so the downstream SDPA layout is unchanged.
    at::Tensor q_out = draw::create_empty(q.sizes(), q.options());
    at::Tensor k_out = draw::create_empty(k.sizes(), k.options());
    draw_rms_rope_fused(q.const_data_ptr(), k.const_data_ptr(), pe.const_data_ptr(),
                        q_scale.const_data_ptr(), k_scale.const_data_ptr(), q_out.data_ptr(),
                        k_out.data_ptr(), q.size(1) * q.size(2), q.size(2), q.stride(1),
                        static_cast<float>(eps), at::cuda::getCurrentCUDAStream());
    return {q_out, k_out};
  }
  const at::Tensor q_norm = norm_rms_norm(q, {q.size(-1)}, q_scale.to(q.scalar_type()), eps);
  const at::Tensor k_norm = norm_rms_norm(k, {k.size(-1)}, k_scale.to(k.scalar_type()), eps);
  return {apply_rope1(q_norm, pe), apply_rope1(k_norm, pe)};
}

at::Tensor adaln(const at::Tensor &x, const at::Tensor &scale, const at::Tensor &shift, double eps) {
  // eager/adaln.py:7-10.
  at::Tensor s2 = 1 + scale;
  const int64_t d = x.size(-1);
  // The fused kernel is the ATen vectorized layer_norm geometry for 4096-wide rows
  // (the DiT's hidden size); other widths keep the ATen chain, whose affine half the
  // affine_add kernel already folds bitwise.
  if (x.is_cuda() && x.is_contiguous() && s2.is_contiguous() && shift.is_contiguous() &&
      x.scalar_type() == at::kBFloat16 && s2.scalar_type() == at::kBFloat16 &&
      shift.scalar_type() == at::kBFloat16 && d == 4096) {
    at::Tensor out = draw::create_empty_like(x);
    draw_adaln_fused(x.const_data_ptr(), s2.const_data_ptr(), shift.const_data_ptr(),
                     out.data_ptr(), x.numel() / d, static_cast<float>(eps),
                     at::cuda::getCurrentCUDAStream());
    return out;
  }
  at::Tensor ln = norm_layer_norm(x, at::IntArrayRef{d}, {}, {}, eps);
  // The mul and the add are two separately rounded ATen ops; one kernel keeps that exact
  // value sequence without the two intermediate full-tensor writes.
  if (ln.is_cuda() && ln.is_contiguous() && s2.is_contiguous() && shift.is_contiguous() &&
      ln.scalar_type() == at::kBFloat16 && s2.scalar_type() == at::kBFloat16 &&
      shift.scalar_type() == at::kBFloat16) {
    at::Tensor out = draw::create_empty_like(ln);
    draw_affine_add(ln.const_data_ptr(), s2.const_data_ptr(), shift.const_data_ptr(),
                    out.data_ptr(), ln.numel(), d, at::cuda::getCurrentCUDAStream());
    return out;
  }
  return ln * s2 + shift;
}

at::Tensor zero_centered_rms(const at::Tensor &x, const at::Tensor &w, double eps) {
  // qwen_image21/model.py:23-25: the checkpoint stores scale - 1, and the norm runs in fp32.
  at::Tensor wf = w.to(at::kFloat) + 1.0;
  return norm_rms_norm(x.to(at::kFloat), {wf.size(0)}, wf, eps).to(x.scalar_type());
}

at::Tensor rms_norm_fp32(const at::Tensor &x, const at::Tensor &w, double eps) {
  return at::rms_norm(x, {w.size(0)}, w.to(x.scalar_type()), eps);
}

at::Tensor vae_rms_norm(const at::Tensor &x, const at::Tensor &gamma, double dim) {
  // wan/vae.py:50-61. F.normalize(x, dim=1) divides by max(||x||_2, 1e-12); ATen has no
  // l2_normalize, so the clamp is written out.
  at::Tensor norm = x.norm(2, 1, /*keepdim=*/true);
  return at::div(x, at::clamp_min(norm, 1e-12)) * std::sqrt(dim) * gamma.to(x.scalar_type());
}

}  // namespace draw
