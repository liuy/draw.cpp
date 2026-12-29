// The upsample gather family (de-libtorch round 9): ATen's two nearest-neighbor
// 2D upsamplers and the identity form of bicubic2d, executed by the raw-ptr
// gather kernels in kernels.cu. Every function is bitwise the ATen call it
// replaces inside the claimed regime and falls back to that exact ATen call
// outside it. DRAW_OPS_UPSAMPLE=0 routes everything to ATen (production escape
// hatch, read per call like the other DRAW_* flags).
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
#include <torch/torch.h>
namespace draw {
/** at::_upsample_nearest_exact2d(input, {oh, ow}, nullopt) - the qwen VAE decode
 *  upsample-Resample form: CUDA 4D bf16/fp16/fp32, scale-2 output sizes. */
at::Tensor up_nearest_exact2d(const at::Tensor &input, at::IntArrayRef out_size);
/** at::upsample_nearest2d(input, {oh, ow}, nullopt) - the flux2 strip_fn form:
 *  CUDA 4D fp16 channels-last. */
at::Tensor up_nearest2d(const at::Tensor &input, at::IntArrayRef out_size);
/** at::upsample_bicubic2d(input, {oh, ow}, false, nullopt, nullopt) restricted to
 *  the identity form (output size == input size, CPU fp32, the only shape the o1
 *  ref chain can reach under its 4MP-identity guard): ATen's CUDA kernel takes an
 *  explicit same-size copy shortcut and the CPU kernel degenerates to zero-offset
 *  taps (proved bit-identical on the anchor), so a copy is bitwise there. Any
 *  other form falls back to ATen. */
at::Tensor up_bicubic2d_identity(const at::Tensor &input, at::IntArrayRef out_size);
/** at::upsample_bilinear2d(input, {oh, ow}, false, nullopt, nullopt) - the vision
 *  tower's size-guard resample: CUDA 4-D fp32 contiguous NCHW (the generic frame
 *  arm - ATen's channels-last arm needs CL input with channels >= 16). The
 *  per-pixel kernel replicates the frame kernel's index/weight math and its
 *  -fmad contraction. Same-size requests ride the ATen copy shortcut. */
at::Tensor up_bilinear2d(const at::Tensor &input, at::IntArrayRef out_size);

/** at::_upsample_lanczos2d_aa(input, {oh, ow}, false, nullopt) - the flux3/o1 i2i
 *  ref chain (common_upscale lanczos / ISTTP resize): CPU 4-D fp32 contiguous
 *  NCHW. The separable walk replicates UpSampleKernel.cpp's
 *  upsample_separable_Nd_kernel_impl + HelperInterpLanczos verbatim: fp32 weight
 *  tables with the aa window (sinc*sinc(x/3), PIL-derived), horizontal pass
 *  first (W), then vertical (H), sequential fp32 accumulation per output pixel
 *  over the clamped [xmin, xmin+xsize) taps, temp buffers contiguous fp32. */
at::Tensor up_lanczos2d_aa(const at::Tensor &input, at::IntArrayRef out_size);

/** Routing counters so tests can pin that the gather kernels are actually taken
 *  (a silent ATen fallback would pass every bitwise comparison). */
struct UpsampleRouteStats {
  long nearest_exact = 0;
  long nearest2d = 0;
  long bicubic = 0;
  long bilinear = 0;
  long lanczos = 0;
  long fallback = 0;  // any ATen route, including DRAW_OPS_UPSAMPLE=0
};
const UpsampleRouteStats &upsample_route_stats();
}  // namespace draw
