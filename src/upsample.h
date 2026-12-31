// The upsample gather family (de-libtorch round 9, closing-round face): ATen's
// two nearest-neighbor 2D upsamplers and the identity forms of bicubic2d/
// bilinear2d/lanczos2d_aa, executed by raw-ptr gather kernels and the transcribed
// CPU walks. The claims cover exactly the production forms; anything else
// throws - the closing round has no ATen fallback to hand unverifiable shapes to.
//
// Bit-level receipts (ATen v2.14.0, native/UpSampleNearest2d.cpp + cuda/
// UpSampleNearest2d.cu + cuda/UpSample.cuh):
// - nearest upsampling is a pure gather (no arithmetic), so bitwise equality
//   rides entirely on the index map and the output layout.
// - the scales are computed HOST-side in float by compute_scales_value<float>:
//   no explicit scales means (float)src_size / dst_size; the kernel maps with
//   floorf((dst + 0.5f) * scale) clamped to in-1 for _nearest_exact2d and
//   floorf(dst * scale) for nearest2d (the deprecated "buggy OpenCV" variant
//   the flux2 decode rides), both with the height1==height2 shortcut.
// - the output tensor is empty(sizes, options.memory_format(
//   input.suggest_memory_format())) per the structured meta; the NHWC gather
//   runs when input suggests ChannelsLast and channels >= 4 (output CL
//   contiguous), the NCHW gather otherwise, each after input.contiguous(mf) -
//   the same-size shortcut copies input into that output before any launch.
#pragma once
#include "tensor.h"
namespace draw::famups {
/** _upsample_nearest_exact2d(input, {oh, ow}, nullopt) - the qwen VAE decode
 *  upsample-Resample form: CUDA 4D bf16/fp16/fp32, scale-2 output sizes. */
Tensor up_nearest_exact2d(const Tensor &input, const IntArrayRef &out_size);
/** upsample_nearest2d(input, {oh, ow}, nullopt) - the flux2 strip_fn form:
 *  CUDA 4D fp16 channels-last. */
Tensor up_nearest2d(const Tensor &input, const IntArrayRef &out_size);
/** upsample_bicubic2d(input, {oh, ow}, false, nullopt, nullopt) - CPU fp32 4-D
 *  contiguous NCHW. Same-size requests ride the identity copy (the anchor's
 *  4MP-identity guard: ATen's CUDA kernel takes the same-size shortcut and the
 *  CPU kernel degenerates to zero-offset taps - proved bit-identical on the
 *  anchor). Other sizes run the general walk, a verbatim port of
 *  UpSampleKernel.cpp's upsample_non_separable_Nd_kernel_impl + HelperInterpCubic
 *  (fp32 indices/weights via guard_index_and_lambda +
 *  get_cubic_upsample_coefficients, A = -0.75, the clamped [-1..2] taps, and
 *  InterpolateNonSeparable's height-outer/width-inner fp32 accumulation). */
Tensor up_bicubic2d_identity(const Tensor &input, const IntArrayRef &out_size);
/** upsample_bilinear2d(input, {oh, ow}, false, nullopt, nullopt) - the vision
 *  tower's size-guard resample: CUDA 4-D fp32 contiguous NCHW (the generic frame
 *  arm - ATen's channels-last arm needs CL input with channels >= 16). The
 *  per-pixel kernel replicates the frame kernel's index/weight math and its
 *  -fmad contraction. Same-size requests ride the copy shortcut. */
Tensor up_bilinear2d(const Tensor &input, const IntArrayRef &out_size);
/** _upsample_lanczos2d_aa(input, {oh, ow}, false, nullopt) - the flux3/o1 i2i
 *  ref chain (common_upscale lanczos / ISTTP resize): CPU 4-D fp32 contiguous
 *  NCHW. The separable walk replicates UpSampleKernel.cpp's
 *  upsample_separable_Nd_kernel_impl + HelperInterpLanczos verbatim: fp32 weight
 *  tables with the aa window (sinc*sinc(x/3), PIL-derived), horizontal pass
 *  first (W), then vertical (H), sequential fp32 accumulation per output pixel
 *  over the clamped [xmin, xmin+xsize) taps, temp buffers contiguous fp32. */
Tensor up_lanczos2d_aa(const Tensor &input, const IntArrayRef &out_size);
/** Routing counters so tests can pin that the gather kernels are actually taken. */
struct UpsampleRouteStats {
  long nearest_exact = 0;
  long nearest2d = 0;
  long bicubic = 0;
  long bilinear = 0;
  long lanczos = 0;
};
const UpsampleRouteStats &upsample_route_stats();
}  // namespace draw::famups
