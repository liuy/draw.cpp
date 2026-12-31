// Raw CUDA entry points for the fused sampler kernels (see kernels.cu for the exactness
// contract). Plain C ABI so quant.cpp can call them without dragging nvcc into its TU;
// tensor payloads are untyped and the kernel casts to the dtype it documents.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

/** Byte-array kernel parameter for the creation family: per-dim sizes / byte
 *  strides (max 8 dims), passed by value through the launch signature. */
struct CreateArr8 {
  // 16 slots: the permuted 9-D vision preprocess reshape materializes through
  // the gather with all nine dims live.
  int64_t v[16];
};

// Copy-family rows/perms chunk their runs at 2048 elements so a long run
// splits across warps - but only for nearly-degenerate row counts (a
// row-per-warp sweep keeps the L2/TLB locality the chunking destroys).
inline constexpr int64_t kCopyChunkElems = 2048;
inline constexpr int64_t kCopyChunkMinWarps = 4096;
inline constexpr int64_t kCopyChunkMaxRows = 128;

extern "C" {

/** Per-row int8 quantization of a bf16 [rows, k] matrix, exactly replicating ATen's
 *  quant_rowwise chain. Payloads: x_bf16 bf16, q_int8 int8, scale_f32 fp32. */
void draw_quant_rowwise(const void *x_bf16, void *q_int8, void *scale_f32, int64_t rows,
                        int64_t k, cudaStream_t stream);

/** acc [rows, n] int32 * (sx[rows] * ws[n]) -> bf16, exactly replicating ATen's fp32
 *  rescale + bf16 store. Payloads: acc_i32 int32, sx/ws fp32, out_bf16 bf16. */
void draw_rescale_int32(const void *acc_i32, const void *sx, const void *ws, void *out_bf16,
                        int64_t total, int64_t n, cudaStream_t stream);

/** silu(gate)*up for rows of a bf16 [rows, 2k] [gate | up] matrix into [rows, k]; exactly
 *  the ATen silu kernel followed by its in-place mul, one pass. */
void draw_swiglu_act(const void *x_bf16, void *out_bf16, int64_t total, int64_t k,
                     cudaStream_t stream);

/** Full rms_rope in one launch: q/k bf16 [1, S, heads, 128] whose rows may be strided
 *  views of the packed qkv GEMM output (row_stride = q.stride(1) elements, dense when
 *  contiguous), per-head bf16 gamma vectors, pe fp32 [1, S, 1, 64, 2, 2] contiguous;
 *  q_out/k_out are written dense. Replicates the ATen v2.14.0 vectorized rms_norm
 *  reduction (warp shuffle-down sum of squares over vec4 lanes) in-register, then ropes
 *  the normalized values - one memory pass, bitwise the ATen chain. */
void draw_rms_rope_fused(const void *q_bf16, const void *k_bf16, const void *pe_f32,
                         const void *q_gamma, const void *k_gamma, void *q_out, void *k_out,
                         int64_t rows, int64_t heads, int64_t row_stride, float eps,
                         cudaStream_t stream);

/** adaln's mul + add (bf16 x * bf16 s + bf16 shift) in one pass, bitwise ATen. */
void draw_affine_add(const void *x_bf16, const void *s_bf16, const void *sh_bf16, void *out_bf16,
                     int64_t total, int64_t d, cudaStream_t stream);
/** Full adaln in one launch: x bf16 [rows, 4096] contiguous, s2/shift bf16 [4096].
 *  Replicates the ATen v2.14.0 vectorized layer_norm (Welford with -fmad single-rounding
 *  FMAs, warp shuffle-down tree, 4-warp shared combine) and the affine mul+add in the
 *  same pass - bitwise the ATen chain with one memory pass. */
void draw_adaln_fused(const void *x_bf16, const void *s2_bf16, const void *shift_bf16,
                      void *out_bf16, int64_t rows, float eps, cudaStream_t stream);

/** SwiGLU + Hadamard rotate + rowwise int8 quantize in one pass: x bf16 [rows, 24576]
 *  ([gate | up] of width 12288), h bf16 [256, 256], out q int8 [rows, 12288] and scale
 *  fp32 [rows]. The rotate is a bitwise copy of the ATen bmm's cuBLAS accumulation
 *  (mma.sync m16n8k16, k ascending); swiglu and quantize replicate the proven kernels'
 *  rounding sequences. 96 KiB shared per block. */
void draw_swiglu_quant_fused(const void *x_bf16, const void *h_bf16, void *q_int8,
                             void *scale_f32, int64_t rows, cudaStream_t stream);

/** Hadamard rotate + rowwise int8 quantize in one pass for the K=4096 projections
 *  (no activation): x bf16 [rows, 4096] contiguous, h bf16 [256, 256], out q int8
 *  [rows, 4096] and scale fp32 [rows]. Same mma.sync rotate (bitwise the ATen bmm's
 *  cuBLAS accumulation, k ascending) and quantize rounding sequence as the swiglu
 *  kernel's; the pure-copy A stage rides cp.async. 32 KiB shared per block. */
void draw_rotate_quant_fused(const void *x_bf16, const void *h_bf16, void *q_int8,
                             void *scale_f32, int64_t rows, cudaStream_t stream);

// ---------------------------------------------------------------------------
// The elementwise C family (de-libtorch round 6). Each kernel replicates the
// arithmetic of one ATen CUDA elementwise functor element for element; see
// elt.cpp for the exact ATen receipts and elt_route_stats() for the routing
// counters. All payloads dense row-major unless a comment says otherwise.

/** addcmul with value=1: ATen's pointwise_op_impl takes the explicit
 *  std::fma(tensor1, tensor2, self) branch - one rounding on the whole
 *  t1*t2+self expression, which mul-then-add cannot reproduce. bf16 math in
 *  fp32 (accscalar_t), one bf16 round on the store. t2 broadcasts over the
 *  middle dimension: x [B, mid, d] dense, t2 either [B, 1, d] dense
 *  (t2_dense=0, index b*d + c) or the full-length dense [B, mid, 1] form
 *  (t2_dense=1, the ones_like case). */
void draw_elt_addcmul_bf16(const void *self_bf16, const void *t1_bf16, const void *t2_bf16,
                           void *out_bf16, int64_t b, int64_t mid, int64_t d, int t2_dense,
                           cudaStream_t stream);
/** The fp32 addcmul (the vision rope injection's promoted form: result_type
 *  (bf16, fp32) = fp32, so self/t2 ride fp32 and t1 has been widened first):
 *  ATen's `self + value * (t1 * t2)` with value=1 rounds the product before
 *  the add - the explicit __fmul_rn/__fadd_rn pair pins that two-rounding
 *  order against nvcc's fma contraction. Same t2_form table as the bf16 walk
 *  (0 gate / 1 dense / 2 (B,mid,1) tail / 4 leading-1). */
void draw_elt_addcmul_f32(const void *self_f32, const void *t1_f32, const void *t2_f32,
                          void *out_f32, int64_t b, int64_t mid, int64_t d, int t2_dense,
                          cudaStream_t stream);

/** silu: ATen ActivationSiluKernel.cu = x / (1 + exp(-x)) in opmath fp32, one
 *  round on the store. */
void draw_elt_silu_bf16(const void *x_bf16, void *out_bf16, int64_t total, cudaStream_t stream);
void draw_elt_silu_f32(const void *x_f32, void *out_f32, int64_t total, cudaStream_t stream);

/** silu(gate) * up with gate/up separate tensors (the o1 llama MLP / TE MLP form):
 *  the ATen chain rounds silu to the tensor dtype before the mul, so the kernel
 *  keeps both roundings. */
void draw_elt_silu_mul_bf16(const void *gate_bf16, const void *up_bf16, void *out_bf16,
                            int64_t total, cudaStream_t stream);
void draw_elt_silu_mul_f32(const void *gate_f32, const void *up_f32, void *out_f32,
                           int64_t total, cudaStream_t stream);

/** gelu: ActivationGeluKernel.cu. erf = x*0.5*(1+erf(x*M_SQRT1_2)); tanh uses
 *  kBeta*(x + kKappa*x^3) where ATen's default -fmad contracts the inner
 *  mul+add into a single-rounding FMA - __fmaf_rn pins that. tanh selects the
 *  approximate branch when nonzero. */
void draw_elt_gelu_bf16(const void *x_bf16, void *out_bf16, int64_t total, int tanh,
                        cudaStream_t stream);
void draw_elt_gelu_f32(const void *x_f32, void *out_f32, int64_t total, int tanh,
                       cudaStream_t stream);

/** tanh in opmath fp32 (UnaryGeometricTanhKernel.cu ::tanh), one bf16 round. */
void draw_elt_tanh_bf16(const void *x_bf16, void *out_bf16, int64_t total, cudaStream_t stream);

/** Dense a + b, bf16 math in fp32, one round (TensorIterator binary add). */
void draw_elt_add_bf16(const void *a_bf16, const void *b_bf16, void *out_bf16, int64_t total,
                       cudaStream_t stream);
void draw_elt_add_f32(const void *a_f32, const void *b_f32, void *out_f32, int64_t total,
                      cudaStream_t stream);
void draw_elt_sub_f32(const void *a_f32, const void *b_f32, void *out_f32, int64_t total,
                      cudaStream_t stream);

/** a * b with either operand optionally broadcast from [1] (the 0-dim sigma /
 *  clip_val operands of the sampler), IEEE fp32 mul. da/db are 1 or total. */
void draw_elt_mul_f32(const void *a_f32, const void *b_f32, void *out_f32, int64_t total,
                      int64_t da, int64_t db, cudaStream_t stream);
/** a / b, IEEE fp32 division (DivFunctor - the divisor is a CUDA tensor, so no
 *  reciprocal fold). db is 1 (the (1,1,1,1) sigma view) or total. */
void draw_elt_div_f32(const void *a_f32, const void *b_f32, void *out_f32, int64_t total,
                      int64_t db, cudaStream_t stream);
/** a * s with s a host double converted to fp32 like ATen's scalar_value<float>. */
void draw_elt_mul_scalar_f32(const void *a_f32, double s, void *out_f32, int64_t total,
                             cudaStream_t stream);
/** min(max(x, lo), hi) with lo/hi device [1] broadcasts - the sampler's
 *  step_noise.clamp(-clip_val, clip_val). min/max only, no rounding. */
void draw_elt_clamp_ew_f32(const void *x_f32, const void *lo_f32, const void *hi_f32,
                           void *out_f32, int64_t total, cudaStream_t stream);
void draw_elt_clamp_f32(const void *x_f32, const void *lo_f32, const void *hi_f32,
                        void *out_f32, int64_t total, cudaStream_t stream);

/** where(mask, a, b): b dense [B, mid, d], a dense [B, 1, d] (b*d + c), mask
 *  dense [B, mid] bytes (i / d) - the o1 <|tms|> injection layout. Pure select. */
void draw_elt_where_bf16(const void *mask_u8, const void *a_bf16, const void *b_bf16,
                         void *out_bf16, int64_t b, int64_t mid, int64_t d,
                         cudaStream_t stream);

// ---------------------------------------------------------------------------
// Norm C family (de-libtorch round 7). The row kernels replicate the ATen
// v2.14.0 vectorized_layer_norm_kernel geometry for both LN and RMS (the two
// share layer_norm_kernel.cu); group norm and eval batch norm replicate the
// fp16 chains in GroupNormKernelImplInternal / batch_norm_cuda. Receipts in
// norm.cpp / docs/de-libtorch.md §十四.

/** RMS norm over the last dim, one block per row: bf16 x/gamma, fp32 Welford
 *  -free sum of squares (FMA chain), rstd = rsqrtf(sum/N + eps), store
 *  gamma * (rstd * x) as one bf16 round. rows x n, n % 4 == 0, n <= 2^24. */
void draw_norm_rms_bf16(const void *x_bf16, const void *gamma_bf16, void *out_bf16,
                        int64_t rows, int n, float eps, cudaStream_t stream);
void draw_norm_rms_f32(const void *x_f32, const void *gamma_f32, void *out_f32, int64_t rows,
                       int n, float eps, cudaStream_t stream);

/** Layer norm over the last dim, same geometry: Welford online sum + shuffle
 *  tree + 4-warp shared combine, sigma2/N, rstd = rsqrtf(sigma2/N + eps).
 *  Store rstd * (x - mean); with affine, gamma * inner + beta as one FMA
 *  (ATen's -fmad contraction). gamma/beta may be null. */
void draw_norm_ln_bf16(const void *x_bf16, const void *gamma_bf16, const void *beta_bf16,
                       void *out_bf16, int64_t rows, int n, float eps, cudaStream_t stream);
void draw_norm_ln_f32(const void *x_f32, const void *gamma_f32, const void *beta_f32,
                      void *out_f32, int64_t rows, int n, float eps, cudaStream_t stream);

/** fp16 4-D NCHW group norm forward, ATen's two-kernel chain: per-(n,g) block
 *  WelfordOps moments (512 threads, two-stage BlockReduce; eps pre-rounded to
 *  fp16 like ATen's static_cast<scalar_t>), then the fused a/b params and the
 *  a*x + b FMA apply with one fp16 round. mean/rstd fp32 scratch is N*G. */
void draw_norm_group_norm_f16(const void *x_f16, const void *gamma_f16, const void *beta_f16,
                              void *out_f16, void *mean_acc_f32, void *rstd_acc_f32,
                              int64_t n_img, int c, int hxw, int groups, float eps,
                              cudaStream_t stream);

/** fp16 eval batch norm elementwise: invstd = rsqrtf(var + eps) in fp32,
 *  out = fp16(fma(1.0*(x - mean), invstd, 0)) - the weight/bias-free eval
 *  chain of batch_norm_cuda (gamma=1, beta=0). x NCHW contiguous. */
void draw_norm_batch_norm_f16(const void *x_f16, const void *mean_f16, const void *var_f16,
                              void *out_f16, int64_t total, int c, int hxw, float eps,
                              cudaStream_t stream);

/** The upsample gather family (de-libtorch round 9): out = nearest gather of
 *  in. Both tensors are dense in the requested layout (elem_size 2 or 4 bytes);
 *  channels_last selects the NHWC walk (channel innermost), exact the
 *  floorf((dst+0.5f)*scale) map against floorf(dst*scale). The scales arrive
 *  host-computed in float (compute_scales_value<float>). */
void draw_upsample_nearest2d(const void *in, void *out, int64_t channels, int64_t ih,
                             int64_t iw, int64_t oh, int64_t ow, float hscale, float wscale,
                             int exact, int channels_last, int elem_size, cudaStream_t stream);
/** Philox4_32_10 normal(0,1) fill of a fp32 [numel] buffer, replicating ATen's
 *  distribution_elementwise_grid_stride_kernel with curand_normal4: block 256,
 *  grid_x from calc_execution_policy, per-thread curand_init(seed, idx, offset),
 *  grid-stride by block*grid*4, one curand_normal4 per iteration. seed/offset
 *  come from the CUDAGeneratorImpl's philox_cuda_state (counter_offset applied
 *  by the caller in rng.cpp). */
void draw_rng_normal_f32(void *out, int64_t numel, uint64_t seed, uint64_t offset,
                         uint32_t grid_x, uint32_t block_x, cudaStream_t stream);
/** Number of compiled CUTLASS tile configs for the fused-scale int8 GEMM. */
int draw_scaled_mm_num_configs(void);
/** Configs the first-call autotune race may choose from (the vLLM-table fleet). Wider
 *  tiles beyond this bound exist for the per-shape pins only, so unmeasured shapes
 *  never get steered onto them by a noisy race. */
int draw_scaled_mm_num_base_configs(void);
/** bf16 out [M,N] = (int8 a [M,K] @ int8 w [N,K]^T) * xs[m] * ws[n], the scales fp32
 *  [M] and [N] applied inside the epilogue in the ATen order acc * (xs * ws). config
 *  indexes the compiled tile set. Returns a nonzero CUTLASS status on failure. */
int draw_scaled_mm(void *out, const void *a, const void *w, const void *xs, const void *ws,
                   int64_t m, int64_t k, int64_t n, int config, cudaStream_t stream);
// ---------------------------------------------------------------------------
// Creation/layout family (de-libtorch round 10). Pure byte moves + the arange/
// linspace generation kernels; receipts in create.cpp, counters in
// create_route_stats().

/** dst[s] = src[s] over every logical position of `sizes` (<= 8 dims); both
 *  stride sets are in BYTES. Pure element copy - the cat/pad gather engine. */
void draw_create_copy_nd(const void *src, CreateArr8 src_strides, void *dst,
                         CreateArr8 dst_strides, CreateArr8 sizes, int ndim,
                         int elem_size, int64_t total, cudaStream_t stream);

/** dst[i] = the `elem_size`-byte pattern, per element (fill(0) goes through
 *  cudaMemsetAsync on the host side instead). */
void draw_create_fill(void *dst, uint64_t pattern, int elem_size, int64_t total,
                      cudaStream_t stream);
/** repeat_interleave row replication, one warp per output row (the per-row
 *  cudaMemcpyAsync loop's batch replacement). */
void draw_repeat_interleave_rows(const void *src, void *dst, int64_t row_bytes,
                                 int64_t src_rows, int64_t repeats, int64_t total_out_rows,
                                 cudaStream_t stream);

/** arange CUDA fp32: out[i] = xstart + xstep*(float)i with two named
 *  intermediates (two roundings), verbatim the RangeFactories.cu lambda. */
void draw_create_arange_f32(void *out, float xstart, float xstep, int64_t n,
                            cudaStream_t stream);
/** arange CUDA int64 (integer arithmetic). */
void draw_create_arange_i64(void *out, int64_t xstart, int64_t xstep, int64_t n,
                            cudaStream_t stream);

/** linspace CUDA fp32: step = (end-start)/(float)(steps-1) with the halfway
 *  mirror, verbatim the RangeFactories.cu lambda. */
void draw_create_linspace_f32(void *out, float scalar_start, float scalar_end,
                              int64_t steps, cudaStream_t stream);

/** index_select row gather over dense self/index/out: out[i*slice + r] =
 *  src[index[i]*slice + r]. */
void draw_create_index_select(void *out, const void *src, const void *index,
                              int64_t index_num, int64_t slice_elems, int elem_size,
                              cudaStream_t stream);

/** tril/triu mask (TriangularOps.cu value walk): out[i] = mask ? in[i] : 0
 *  with mask = (col - row >= k) for upper, (col - row <= k) for lower,
 *  col = i % w, row = (i / w) % h over the contiguous [.., h, w] view. Pure
 *  per-element decision, so the config-independent kernel is bitwise ATen. */
void draw_create_tril_triu(void *out, const void *in, int64_t total, int64_t h, int64_t w,
                           int64_t k, int upper, int elem_size, cudaStream_t stream);

/** upsample_bilinear2d generic frame kernel (UpSampleBilinear2d.cu): fp32 4-D
 *  NCHW, one thread per output pixel with the (n, c) loop inside, the four
 *  corner products in the kernel's own expression order and -fmad contraction,
 *  rheight/rwidth = (float)input/output (no scales). align_corners=false only. */
void draw_upsample_bilinear2d_f32(const void *in, void *out, int64_t batch, int64_t channels,
                                  int64_t ih, int64_t iw, int64_t oh, int64_t ow,
                                  float rheight, float rwidth, cudaStream_t stream);

// ---------------------------------------------------------------------------
// The reduction family (closing round): a verbatim port of ATen v2.14.0's
// TensorIterator gpu_reduce_kernel machinery (Reduce.cuh) restricted to the
// deterministic production forms - contiguous input, 32-bit indexing, no
// accumulation. The accumulation order (vector-width lanes, warp shuffle-down
// trees, ctas_per_output staging) is what makes fp32 Welford/norm reductions
// bit-identical, so the config math is copied, not approximated.

/** at::std over all dims, fp32 CUDA contiguous (unbiased correction, take_sqrt).
 *  num_outputs x M must equal the tensor numel. */
void draw_reduce_std_f32(const void *in, void *out, int64_t num_outputs, int64_t M,
                         double correction, int take_sqrt, cudaStream_t stream);

/** at::var_mean over the last (contiguous) dim of a fp32 CUDA contiguous
 *  [num_outputs, M]; var -> var_out, mean -> mean_out (ATen's dst order). */
void draw_reduce_varmean_f32(const void *in, void *var_out, void *mean_out,
                             int64_t num_outputs, int64_t M, double correction,
                             cudaStream_t stream);

/** at::linalg_vector_norm(2) over dim 0 of a [C, M] view (row = the channel
 *  axis, rows strided by row_stride_elems elements); covers the vae_rms_norm
 *  x.norm(2, 1, keepdim) form where M is not the fastest-reduced dim. out gets
 *  the M projected values (sqrt applied), elem_size 2 = bf16 else fp32. */
/** aminmax over the last dim: per row min/max into fp32 outs (half-width
 *  inputs widen exactly); the values are order-free, one sequential walk. */
void draw_reduce_aminmax_lastdim(const void *in, void *mn, void *mx, int64_t rows, int64_t m,
                                 int elem_size, cudaStream_t stream);
void draw_reduce_norm2(const void *in, void *out, int elem_size, int64_t C, int64_t M,
                       int64_t row_stride_elems, cudaStream_t stream);

/** Exact order-free reductions: bool -> int64 count, fp32 first-min argmin. */
/** at::mean(dim) over dim 0 of a [C, M] strided bf16 view (avg_down's block
 *  mean): fp32 accumulation, project = acc * (1/C), one bf16 round. */
/** self[0, idx[j], :] = src[0, j, :] over unique j (the O1 ViT scatter). */
void draw_index_put_rows(void *self, const void *idx, const void *src, int64_t n, int64_t hidden,
                         cudaStream_t stream);
/** The dtype-free form: elem_bytes = sizeof the row element (4 = fp32, 2 = bf16). */
void draw_index_put_rows_eb(void *self, const void *idx, const void *src, int64_t n, int64_t hidden,
                            int elem_bytes, cudaStream_t stream);
void draw_reduce_mean_strided(const void *in, void *out, int64_t C, int64_t M,
                              int64_t row_stride_elems, int64_t rows, cudaStream_t stream);
void draw_reduce_sum_bool(const void *in, void *out_i64, int64_t n, cudaStream_t stream);
void draw_reduce_argmin_f32(const void *in, void *out_i64, int64_t n, cudaStream_t stream);

/** dst[s] = cast(src[s]) over every logical position (<= 8 dims); the stride/
 *  size arrays are device-resident, byte units; src/dst elements may differ.
 *  c10::convert semantics per pair (fp32->bf16/fp16 RNE, int->float RN,
 *  float->int truncation). */
void draw_copy_cast_nd(const void *src, const int64_t *src_strides_bytes, void *dst,
                       const int64_t *dst_strides_bytes, const int64_t *sizes, int ndim,
                       int src_elem, int dst_elem, int64_t total, int src_dtype, int dst_dtype,
                       int device, cudaStream_t stream);

/** Consolidated dtype-dispatch wrappers (elem_size 2 = bf16, 4 = fp32). */
void draw_elt_silu(const void *in, void *out, int64_t n, int elem_size, cudaStream_t stream);
void draw_elt_silu_mul(const void *g, const void *u, void *out, int64_t n, int elem_size,
                       cudaStream_t stream);
void draw_elt_gelu(const void *in, void *out, int64_t n, int tanh, int elem_size,
                   cudaStream_t stream);
void draw_elt_tanh(const void *in, void *out, int64_t n, cudaStream_t stream);
void draw_elt_add(const void *a, const void *b, void *out, int64_t n, int elem_size,
                  cudaStream_t stream);
void draw_elt_add_code(const void *a, const void *b, void *out, int64_t n, int code,
                       cudaStream_t stream);
void draw_elt_where(const void *mask, const void *a, const void *b, void *out, int64_t bn,
                    int64_t rows, int64_t d, cudaStream_t stream);

/** The elementwise extension (closing round): elem_size 4 = fp32, 2 = bf16
 *  (opmath fp32, one round). Unary op codes: cos/sin/exp/sqrt/rsqrt/abs/neg/
 *  round/floor = 0..8. Scalar op codes: add/sub/mul/div/rsub/clamp_min/
 *  clamp_max/eq = 0..7 (eq writes uint8 0/1). Both are pure per-element
 *  formulas over dense buffers - in-place calls pass out == in. */
void draw_elt_unary(const void *in, void *out, int64_t n, int op, int elem_size,
                    cudaStream_t stream);
void draw_elt_scalar(const void *in, void *out, int64_t n, double s, int op, int elem_size,
                     cudaStream_t stream);

/** kitchen_gn's normalize fold: out[i] = fma(t1[i], t2[i/hw], self[i/hw]) over
 *  a dense fp32 (BT,C,H,W) as t1; the addend self and t2 ride (BT,C,1,1) -
 *  at::addcmul(shift_bc, y_dense, scale_bc), the ATen addcmul value=1
 *  single-rounding FMA branch. */
void draw_addcmul_bc_f32(const void *self, const void *t1, const void *t2, void *out,
                         int64_t total, int64_t chw, int64_t hw, cudaStream_t stream);
/** out[i] = a[i] * b[i % c] over a dense fp32 (BT,C). */
void draw_mul_col_bc_f32(const void *a, const void *b, void *out, int64_t total, int64_t c,
                         cudaStream_t stream);
/** out[i*m+j] = a[i]*b[j] over dense fp32 - at::outer's mul. */
void draw_mul_outer_f32(const void *a, const void *b, void *out, int64_t n, int64_t m,
                        cudaStream_t stream);
/** dtype-dispatched elementwise (code: 4=f32, 8=bf16, 9=f16): unary ops
 *  0..8 = cos/sin/exp/sqrt/rsqrt/abs/neg/round/floor; scalar ops 0..7 =
 *  add/sub/mul/div/rsub/clamp_min/clamp_max/eq; binary 0..3 = add/sub/mul/div
 *  with da/db in {1, n}. */
void draw_ew_unary(const void *in, void *out, int64_t n, int op, int code, cudaStream_t stream);
void draw_ew_scalar(const void *in, void *out, int64_t n, double s, int op, int code,
                    cudaStream_t stream);
void draw_ew_binary(const void *a, const void *b, void *out, int64_t n, int64_t da, int64_t db,
                    int op, int code, cudaStream_t stream);
/** out[i] = op(a[i], b[i / spatial]) - the (B,C,1...,1) gamma broadcast and the
 *  (M,1) row-scale form (op: the draw_ew_binary codes). */
void draw_ew_binary_gamma(const void *a, const void *b, void *out, int64_t n, int64_t b_numel,
                          int64_t spatial, int op, int code, cudaStream_t stream);
/** self[0, idx[j], :] += src[0, j, :] over unique j (fp32, dim-1 scatter). */
void draw_index_add_rows(void *self, const void *idx, const void *src, int64_t n, int64_t hidden,
                         cudaStream_t stream);

/** The flux2 VAE strip-body fusion (fp16, CL3d storage order; receipts in
 *  kitchen_gn.cpp): out (B,C,T,Hp,Wp) = half(silu(half(fma(in[c...], scale[
 *  (b*T+t)*C + c], shift[...])))), zero on the pad ring (left pad_l, top pad_t,
 *  right/bottom tails cut by Hp/Wp). scale/shift are (B*T, C) fp32 row-major.
 *  The value sequence is the ATen chain's: fma single rounding -> fp16 store ->
 *  silu fp32 opmath on the rounded value -> fp16 store. */
void draw_gn_f16_silu_pad(const void *in, const void *scale, const void *shift, void *out,
                          int64_t B, int64_t C, int64_t T, int64_t H, int64_t W, int64_t Hp,
                          int64_t Wp, int64_t pad_l, int64_t pad_t, int64_t total,
                          cudaStream_t stream);
/** The normless arm: pad (+ optional silu) straight into the padded CL3d output. */
void draw_silu_pad_f16(const void *in, void *out, int64_t B, int64_t C, int64_t T, int64_t H,
                       int64_t W, int64_t Hp, int64_t Wp, int64_t pad_l, int64_t pad_t, int silu,
                       int64_t total, cudaStream_t stream);
/** stats3d's gather+cast: in (B,C,T,H,W) CL3d fp16 -> out (B*T, G, (C/G)*H*W)
 *  fp32 rows in (c0, h, w) order - the permute+reshape materialization's exact
 *  element order, widened fp16->fp32. */
void draw_stats_cast_f16(const void *in, void *out, int64_t B, int64_t T, int64_t C, int64_t G,
                         int64_t H, int64_t W, int64_t total, cudaStream_t stream);
/** General strided elementwise (<= 8 dims, element-unit strides in the
 *  CreateArr8 slots): out = a (op) b over the logical index; op codes =
 *  draw_ew_binary's (0 add / 1 sub / 2 mul / 3 div); code = dtype (4/8/9).
 *  a and out may alias (per-element walk, in-place safe). */
void draw_ew_strided(const void *a, CreateArr8 a_strides, const void *b, CreateArr8 b_strides,
                     void *out, CreateArr8 out_strides, CreateArr8 sizes, int ndim, int op,
                     int code, int64_t total, cudaStream_t stream);



/** Pinned tile config for a production shape, or -2 to let the one-shot autotune race.
 *  Pins come from probe measurements (docs/bench.md per-shape table), not from the
 *  first-call race: benchmark shapes and production shapes favor different tiles. */
int draw_scaled_mm_shape_override(int64_t m, int64_t k, int64_t n);
/** where(mask, a, b) over dense same-shape operands, either side optionally a [1]
 *  broadcast (da/db are 1 or n) - the boolean-mask-to-bias conversion's 0-dim
 *  scalars. Pure select; dtype code 4=f32, 8=bf16, 9=f16. */
void draw_where_dense(const void *mask, const void *a, const void *b, void *out, int64_t n,
                      int64_t da, int64_t db, int code, cudaStream_t stream);
/** nonzero compaction: out_indices[i] = the linear index of the i-th non-zero
 *  flag byte (row-major input order, deterministic scan), out_count[0] = the
 *  total. cub::DeviceSelect::Flagged over a counting iterator - the same
 *  order-stable select ATen's nonzero_cuda walk rides. */
void draw_nonzero_flags_to_indices(const void *x, void *out_indices, void *out_count,
                                   int64_t n, void *cub_temp, size_t cub_bytes,
                                   cudaStream_t stream);
/** The cub temp-storage size query for an n-element nonzero call (host side). */
size_t draw_nonzero_temp_bytes(int64_t n, cudaStream_t stream);




}
