// The ATen-spelled overloads of the migrated surfaces, for the ATen-typed test
// fixtures, bench tools and dump paths. Each overload borrows zero-copy through
// compat, calls the fat-Tensor function, and hands the result back as at::Tensor
// - the A/B legs stay literally the comparisons they were. Production code never
// includes this header (the draw_core audit rejects it); the closing rounds
// delete it together with the libtorch link.
#pragma once

#include <torch/torch.h>

#include "compat.h"
#include "quant.h"
#include "draw_core/sampler.h"
#include "te.h"
#include "text_encode.h"
#include "elt.h"

namespace draw {

// -- quant.h ----------------------------------------------------------------
inline at::Tensor hadamard(int n, at::Device device, at::ScalarType dtype) {
  return compat::to_aten(draw::hadamard(n, compat::from_aten_device(device),
                                        compat::from_aten_dtype(dtype)));
}
inline at::Tensor hadamard(int n, at::Device device) {
  return compat::to_aten(draw::hadamard(n, compat::from_aten_device(device)));
}
inline at::Tensor hadamard_t(int n, at::Device device, at::ScalarType dtype) {
  return compat::to_aten(draw::hadamard_t(n, compat::from_aten_device(device),
                                          compat::from_aten_dtype(dtype)));
}
inline at::Tensor rotate_act(const at::Tensor &x, const at::Tensor &h) {
  return compat::to_aten(draw::rotate_act(compat::from_aten(x), compat::from_aten(h)));
}
inline std::pair<at::Tensor, at::Tensor> quant_rowwise(const at::Tensor &x) {
  auto [q, s] = draw::quant_rowwise(compat::from_aten(x));
  return {compat::to_aten(q), compat::to_aten(s)};
}
inline at::Tensor int8_mm(const at::Tensor &a, const at::Tensor &bT) {
  return compat::to_aten(draw::int8_mm(compat::from_aten(a), compat::from_aten(bT)));
}
inline at::Tensor int8_gemm_lt(const at::Tensor &a, const at::Tensor &w) {
  return compat::to_aten(draw::int8_gemm_lt(compat::from_aten(a), compat::from_aten(w)));
}
inline at::Tensor scaled_mm_bf16(const at::Tensor &a, const at::Tensor &w,
                                 const at::Tensor &a_scale, const at::Tensor &w_scale,
                                 int config = -2) {
  return compat::to_aten(draw::scaled_mm_bf16(compat::from_aten(a), compat::from_aten(w),
                                              compat::from_aten(a_scale),
                                              compat::from_aten(w_scale), config));
}
inline at::Tensor dequant_convrot_weight(const at::Tensor &q, const at::Tensor &scale, int group,
                                         at::ScalarType out) {
  return compat::to_aten(draw::dequant_convrot_weight(compat::from_aten(q),
                                                      compat::from_aten(scale), group,
                                                      compat::from_aten_dtype(out)));
}
inline at::Tensor dequant_embedding(const at::Tensor &q, const at::Tensor &scale,
                                    const at::Tensor &ids, int group) {
  return compat::to_aten(draw::dequant_embedding(compat::from_aten(q), compat::from_aten(scale),
                                                 compat::from_aten(ids), group));
}
inline at::Tensor swiglu(const at::Tensor &x) {
  return compat::to_aten(draw::swiglu(compat::from_aten(x)));
}
// Overloads for calls whose tensor args arrive as draw:: views (SafeFile loads)
// while a dtype argument still uses the ATen spelling.
inline at::Tensor dequant_convrot_weight(const Tensor &q, const Tensor &scale, int group,
                                         at::ScalarType out) {
  return compat::to_aten(draw::dequant_convrot_weight(q, scale, group,
                                                      compat::from_aten_dtype(out)));
}

// -- te.h / text_encode.h ----------------------------------------------------
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(int64_t seq_len,
                                                                   at::Device device,
                                                                   const TEConfig &cfg) {
  auto [c, s, ns] = te_freqs_cis(seq_len, compat::from_aten_device(device), cfg);
  return {compat::to_aten(c), compat::to_aten(s), compat::to_aten(ns)};
}
inline std::tuple<at::Tensor, at::Tensor, at::Tensor> te_freqs_cis(const at::Tensor &ids,
                                                                   const TEConfig &cfg) {
  auto [c, s, ns] = te_freqs_cis(compat::from_aten(ids), cfg);
  return {compat::to_aten(c), compat::to_aten(s), compat::to_aten(ns)};
}
inline std::pair<at::Tensor, at::Tensor> te_image_inputs(int64_t seq, int64_t start,
                                                         int64_t merged_tokens,
                                                         const at::Tensor &grid,
                                                         at::Device device) {
  auto [ids, mask] = te_image_inputs(seq, start, merged_tokens, compat::from_aten(grid),
                                     compat::from_aten_device(device));
  return {compat::to_aten(ids), compat::to_aten(mask)};
}
inline at::Tensor te_slice_context(const at::Tensor &hidden, const std::vector<int32_t> &tokens) {
  return compat::to_aten(te_slice_context(compat::from_aten(hidden), tokens));
}
inline TEContext te_slice_context_with_images(const at::Tensor &hidden,
                                              const std::vector<int32_t> &tokens,
                                              const std::vector<std::pair<int64_t, int64_t>> &spans) {
  return te_slice_context_with_images(compat::from_aten(hidden), tokens, spans);
}
inline at::Tensor te_rope_matrix(const at::Tensor &cos, const at::Tensor &sin,
                                 const at::Tensor &neg_sin) {
  return compat::to_aten(te_rope_matrix(compat::from_aten(cos), compat::from_aten(sin),
                                        compat::from_aten(neg_sin)));
}
inline at::Tensor te_apply_rope_split_half1(const at::Tensor &x, const at::Tensor &m) {
  return compat::to_aten(te_apply_rope_split_half1(compat::from_aten(x), compat::from_aten(m)));
}
inline at::Tensor o1_position_ids(int64_t txt_len, int64_t h_p, int64_t w_p, at::Device device) {
  return compat::to_aten(
      o1_position_ids(txt_len, h_p, w_p, compat::from_aten_device(device)));
}
inline at::Tensor o1_position_ids_ref(int64_t txt_len, int64_t vit_gh, int64_t vit_gw,
                                      int64_t h_p, int64_t w_p, int64_t ref_hp, int64_t ref_wp,
                                      at::Device device) {
  return compat::to_aten(o1_position_ids_ref(txt_len, vit_gh, vit_gw, h_p, w_p, ref_hp, ref_wp,
                                             compat::from_aten_device(device)));
}
// -- sampler (draw_core) ------------------------------------------------------
inline at::Tensor sample(const std::function<at::Tensor(const at::Tensor &, double,
                                                        const at::Tensor &)> &denoise,
                         const at::Tensor &context_pos, const at::Tensor &context_neg,
                         const at::Tensor &noise, const std::vector<double> &sigmas, double cfg) {
  return compat::to_aten(draw::sample(
      [&denoise](const Tensor &x, double sigma, const Tensor &ctx) {
        return compat::from_aten(denoise(compat::to_aten(x), sigma, compat::to_aten(ctx)));
      },
      compat::from_aten(context_pos), compat::from_aten(context_neg),
      compat::from_aten(noise), sigmas, cfg));
}
inline at::Tensor sample_batched(
    const std::function<std::pair<at::Tensor, at::Tensor>(const at::Tensor &, double)> &denoise,
    const at::Tensor &noise, const std::vector<double> &sigmas, double cfg) {
  return compat::to_aten(draw::sample_batched(
      [&denoise](const Tensor &x, double sigma) {
        auto [c, u] = denoise(compat::to_aten(x), sigma);
        return std::make_pair(compat::from_aten(c), compat::from_aten(u));
      },
      compat::from_aten(noise), sigmas, cfg));
}
inline at::Tensor sample_lcm(
    const std::function<at::Tensor(const at::Tensor &, double)> &denoise,
    const at::Tensor &noise, const std::vector<double> &sigmas, uint64_t seed,
    double noise_scale, double clip_std, at::Device device) {
  return compat::to_aten(draw::sample_lcm(
      [&denoise](const Tensor &x, double sigma) {
        return compat::from_aten(denoise(compat::to_aten(x), sigma));
      },
      compat::from_aten(noise), sigmas, seed, noise_scale, clip_std,
      compat::from_aten_device(device)));
}

}  // namespace draw


namespace draw {
// -- elt.h (the closing round moved the family to draw::Tensor in draw::fam;
//    these adapters keep the ATen-typed A/B tests literally the comparisons
//    they were) --------------------------------------------------------------
inline at::Tensor elt_addcmul(const at::Tensor &s, const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::addcmul(compat::from_aten(s), compat::from_aten(a),
                                      compat::from_aten(b)));
}
inline void elt_addcmul_into(at::Tensor &s, const at::Tensor &a, const at::Tensor &b) {
  Tensor ts = compat::from_aten(s);
  fam::addcmul_into(ts, compat::from_aten(a), compat::from_aten(b));
}
inline at::Tensor elt_add(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::add(compat::from_aten(a), compat::from_aten(b)));
}
inline void elt_add_into(at::Tensor &s, const at::Tensor &o) {
  Tensor ts = compat::from_aten(s);
  fam::add_into(ts, compat::from_aten(o));
}
inline at::Tensor elt_sub_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::sub_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_mul_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::mul_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_div_f32(const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::div_t(compat::from_aten(a), compat::from_aten(b)));
}
inline at::Tensor elt_mul_scalar_f32(const at::Tensor &a, double s) {
  return compat::to_aten(fam::mul_scalar(compat::from_aten(a), s));
}
inline at::Tensor elt_clamp_f32(const at::Tensor &x, const at::Tensor &lo, const at::Tensor &hi) {
  return compat::to_aten(fam::clamp_t(compat::from_aten(x), compat::from_aten(lo),
                                      compat::from_aten(hi)));
}
inline at::Tensor elt_where(const at::Tensor &m, const at::Tensor &a, const at::Tensor &b) {
  return compat::to_aten(fam::where(compat::from_aten(m), compat::from_aten(a),
                                    compat::from_aten(b)));
}
inline at::Tensor elt_silu(const at::Tensor &x) {
  return compat::to_aten(fam::silu(compat::from_aten(x)));
}
inline at::Tensor elt_silu_mul(const at::Tensor &g, const at::Tensor &u) {
  return compat::to_aten(fam::silu_mul(compat::from_aten(g), compat::from_aten(u)));
}
inline at::Tensor elt_gelu_erf(const at::Tensor &x) {
  return compat::to_aten(fam::gelu_erf(compat::from_aten(x)));
}
inline at::Tensor elt_gelu_tanh(const at::Tensor &x) {
  return compat::to_aten(fam::gelu_tanh(compat::from_aten(x)));
}
inline at::Tensor elt_tanh(const at::Tensor &x) {
  return compat::to_aten(fam::tanh(compat::from_aten(x)));
}
inline fam::EltRouteStats elt_route_stats() { return fam::route_stats(); }

}  // namespace draw
