// The reduction family (closing round): a verbatim port of ATen v2.14.0's
// gpu_reduce_kernel machinery (aten/src/ATen/native/cuda/Reduce.cuh) restricted
// to the production forms - contiguous input, 32-bit indexing, no output
// accumulation, one reduce dim. fp32 Welford (std / var_mean) and the
// p=2 vector norm accumulate in an order the hardware picks through
// ReduceConfig; reproducing the config math and the thread/warp/cta combine
// sequence verbatim is what makes the results bit-identical, so every constant
// here mirrors the upstream source (vt0 unroll, min/max values-per-thread,
// the clamp bounds, the staging offsets). No ATen/libtorch dependency: device
// props come from the CUDA runtime, scratch memory from the project pool.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "kernels.h"
#include "tensor.h"

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxNumThreads = 512;  // mnt_wrapper: 512 for every non-complex-double dtype

constexpr int div_up(int64_t a, int64_t b) { return static_cast<int>((a + b - 1) / b); }

int last_pow2(int n) {
  n |= (n >> 1);
  n |= (n >> 2);
  n |= (n >> 4);
  n |= (n >> 8);
  n |= (n >> 16);
  return n - (n >> 1) < 1 ? 1 : n - (n >> 1);
}

// Device props cached per process: setReduceConfig reads multiProcessorCount and
// maxThreadsPerMultiProcessor on every call; the CUDA runtime answers both from
// the same attributes ATen queries.
struct DeviceProps {
  int num_mp = 0;
  int max_threads_per_mp = 0;
};

const DeviceProps &props() {
  static DeviceProps p = [] {
    DeviceProps out;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&out.num_mp, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&out.max_threads_per_mp, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    return out;
  }();
  return p;
}

// ReduceConfig verbatim (the fields and helpers the ported kernel reads).
struct ReduceConfig {
  static constexpr int BLOCK_X = 0;
  static constexpr int BLOCK_Y = 1;
  static constexpr int CTA = 2;

  int element_size_bytes;
  int num_inputs;
  int num_outputs;
  __host__ __device__ ReduceConfig(int elem_bytes, int outputs, int inputs)
      : element_size_bytes(elem_bytes), num_inputs(inputs), num_outputs(outputs) {}
  int step_input = 1;
  int step_output = 1;
  int ctas_per_output = 1;
  int input_mult[3] = {0, 0, 0};
  int output_mult[2] = {0, 0};

  int block_width;
  int block_height;
  int num_threads;

  bool vectorize_input = false;
  int output_vec_size = 1;

  __host__ __device__ void set_block_dimension(int64_t dim0, int64_t dim1) {
    const int max_num_threads = kMaxNumThreads / output_vec_size;
    int dim0_pow2 = dim0 < max_num_threads ? last_pow2(static_cast<int>(dim0)) : max_num_threads;
    int dim1_pow2 = dim1 < max_num_threads ? last_pow2(static_cast<int>(dim1)) : max_num_threads;
    block_width = dim0_pow2 < kWarpSize ? dim0_pow2 : kWarpSize;
    block_height = dim1_pow2 < max_num_threads / block_width ? dim1_pow2
                                                             : max_num_threads / block_width;
    block_width = dim0_pow2 < max_num_threads / block_height ? dim0_pow2
                                                             : max_num_threads / block_height;
    num_threads = block_width * block_height;
  }

  __host__ __device__ int split_input(int parallelism) {
    int step = step_input;
    step_input *= parallelism;
    return step;
  }

  __host__ __device__ int split_output(int parallelism) {
    int step = step_output;
    step_output *= parallelism;
    return step;
  }

  __host__ __device__ bool should_block_x_reduce() const { return input_mult[BLOCK_X] != 0; }
  __host__ __device__ bool should_block_y_reduce() const { return input_mult[BLOCK_Y] != 0; }
  __host__ __device__ bool should_global_reduce() const { return input_mult[CTA] != 0; }

  __host__ __device__ bool should_store(int output_idx) const {
    return output_idx < num_outputs && (!should_block_x_reduce() || threadIdx.x == 0) &&
           (!should_block_y_reduce() || threadIdx.y == 0);
  }

  __host__ __device__ bool should_reduce_tail() const {
    return (!should_block_y_reduce() || threadIdx.y == 0) &&
           (!should_global_reduce() || blockIdx.y == 0);
  }

  __host__ __device__ int input_idx() const {
    return (threadIdx.x * input_mult[BLOCK_X] + threadIdx.y * input_mult[BLOCK_Y] +
            blockIdx.y * input_mult[CTA]);
  }

  template <int output_vec_size>
  __host__ __device__ int output_idx() const {
    return (threadIdx.x * output_mult[BLOCK_X] + threadIdx.y * output_mult[BLOCK_Y] +
            blockIdx.x * step_output) * output_vec_size;
  }

  __host__ __device__ int shared_memory_offset(int offset) const {
    return threadIdx.x + (threadIdx.y + offset) * blockDim.x;
  }

  __host__ __device__ int staging_memory_offset(int cta2) const {
    int offset = cta2 + blockIdx.x * gridDim.y;
    if (!should_block_x_reduce()) {
      offset = threadIdx.x + offset * blockDim.x;
    }
    return offset;
  }

  __host__ __device__ int shared_memory_size() const {
    if (!should_block_y_reduce() && (!should_block_x_reduce() || block_width <= kWarpSize)) {
      return 0;
    }
    return element_size_bytes * num_threads * output_vec_size;
  }

  __host__ __device__ int64_t global_memory_size() const {
    if (!should_global_reduce()) return 0;
    int64_t size = static_cast<int64_t>(element_size_bytes) * num_outputs * ctas_per_output;
    if (!should_block_x_reduce()) size *= block().x * output_vec_size;
    return size;
  }

  __host__ __device__ int semaphore_size() const {
    if (!should_global_reduce()) return 0;
    return sizeof(int) * div_up(num_outputs / output_vec_size, step_output);
  }

  __host__ __device__ int values_per_thread() const { return div_up(num_inputs, step_input); }

  __host__ __device__ dim3 block() const { return dim3(static_cast<unsigned>(block_width), static_cast<unsigned>(block_height)); }
  __host__ __device__ dim3 grid() const {
    return dim3(static_cast<unsigned>(div_up(num_outputs / output_vec_size, step_output)),
                static_cast<unsigned>(ctas_per_output));
  }
};

// setReduceConfig verbatim for the two production layouts:
// fastest = the reduce dim is the contiguous tail (std all-reduce, var_mean
// last-dim): threads split the row, vectorized loads when the row is long.
// norm = the reduce dim strides (vae_rms_norm x.norm(2, 1)): outputs vectorize
// along the contiguous tail and threads split the (short) channel axis.
enum class Layout { Fastest, Norm };

template <int input_vec_size>
ReduceConfig set_reduce_config(int elem_bytes, int64_t num_outputs, int64_t inputs_per_output,
                               Layout layout) {
  ReduceConfig config(elem_bytes, static_cast<int>(num_outputs),
                      static_cast<int>(inputs_per_output));
  int64_t dim0;
  int64_t dim1;
  bool reduction_on_fastest_striding_dimension;
  if (layout == Layout::Fastest) {
    reduction_on_fastest_striding_dimension = true;
    dim0 = inputs_per_output;
    dim1 = num_outputs;
  } else {
    reduction_on_fastest_striding_dimension = false;
    dim0 = num_outputs;
    dim1 = inputs_per_output;
  }
  // fastest_moving_stride == sizeof(scalar_t) holds for both layouts (the
  // non-reduced tail is contiguous).
  if (reduction_on_fastest_striding_dimension && dim0 >= 128) {
    // Case 1: vectorize along input.
    config.vectorize_input = true;
    dim0 /= input_vec_size;
  } else if (!reduction_on_fastest_striding_dimension) {
    // Case 2: vectorize along output. get_output_vec_size's guards (base
    // address, shape, strides all divisible) are the claim gate on the host.
    config.output_vec_size = 4;
    dim0 /= config.output_vec_size;
  }

  config.set_block_dimension(dim0, dim1);

  const int block_width = config.block_width;
  const int block_height = config.block_height;

  if (reduction_on_fastest_striding_dimension) {
    config.input_mult[0] = config.split_input(block_width);
  } else {
    config.output_mult[0] = config.split_output(block_width);
  }

  constexpr int min_values_per_thread = 16;
  constexpr int max_values_per_thread = 256;

  const int warp_split_threshold = block_height * 16 < max_values_per_thread
                                       ? block_height * 16
                                       : max_values_per_thread;
  const bool split_across_warps = config.values_per_thread() >= warp_split_threshold;
  const int num_mp = props().num_mp;

  if (split_across_warps) {
    config.input_mult[1] = config.split_input(block_height);
  } else {
    config.output_mult[1] = config.split_output(block_height);
  }

  const int max_threads_per_mp = props().max_threads_per_mp;
  const int blocks_per_sm = max_threads_per_mp / config.num_threads;
  const int target_grid_size = num_mp * blocks_per_sm;
  const int grid = config.grid().x;
  if (config.input_mult[1] != 0 && config.values_per_thread() >= max_values_per_thread &&
      grid <= target_grid_size) {
    const int ctas_per_output1 = div_up(target_grid_size, grid);
    const int ctas_per_output2 = div_up(config.values_per_thread(), min_values_per_thread);
    const int ctas_per_output3 = div_up(config.values_per_thread(), max_values_per_thread);
    // std::clamp(ctas_per_output1, ctas_per_output3, ctas_per_output2): clamp
    // UP to ctas_per_output3 when below it (this is not a min()).
    config.ctas_per_output = ctas_per_output1 < ctas_per_output3 ? ctas_per_output3
                                                                 : ctas_per_output1;
    if (config.ctas_per_output > ctas_per_output2) config.ctas_per_output = ctas_per_output2;
    if (config.ctas_per_output > 1) {
      config.input_mult[2] = config.split_input(config.ctas_per_output);
    }
  }
  return config;
}

__device__ __forceinline__ float warp_shfl_down_f(float value, unsigned int delta) {
  return __shfl_down_sync(0xffffffff, value, delta, kWarpSize);
}

// WelfordData<WelfordOps<float, float, int32_t, pair<float,float>>> verbatim
// (SharedReduceOps.h); the arithmetic expressions are copied token for token so
// nvcc contracts the same FMAs the reference build did.
struct WelfordAcc {
  float mean;
  float m2;
  int32_t n;
  float nf;
};

struct WelfordOpsF {
  float correction;
  bool take_sqrt;

  __device__ WelfordAcc ident() const { return {}; }

  __device__ WelfordAcc reduce(WelfordAcc acc, float data) const {
    int32_t new_n = acc.n + 1;
    float new_nf = static_cast<float>(new_n);
    float delta = data - acc.mean;
    float new_mean = acc.mean + delta / new_nf;
    float new_delta = data - new_mean;
    return {new_mean, acc.m2 + delta * new_delta, new_n, new_nf};
  }

  __device__ WelfordAcc combine(WelfordAcc a, WelfordAcc b) const {
    if (a.nf == 0) return b;
    if (b.nf == 0) return a;
    float delta = b.mean - a.mean;
    float new_count = a.nf + b.nf;
    float nb_over_n = b.nf / new_count;
    return {a.mean + delta * nb_over_n, a.m2 + b.m2 + delta * delta * a.nf * nb_over_n, -1,
            new_count};
  }

  // res0 = var (or its sqrt), res1 = mean: the ATen output order.
  __device__ void project(WelfordAcc acc, float *res0, float *res1) const {
    const float mean = acc.mean;
    const float divisor = acc.nf > correction ? acc.nf - correction : 0;
    const float var = acc.m2 / divisor;
    *res0 = take_sqrt ? sqrtf(var) : var;
    *res1 = mean;
  }

  __device__ WelfordAcc warp_shfl_down(WelfordAcc acc, int offset) const {
    return {warp_shfl_down_f(acc.mean, offset), warp_shfl_down_f(acc.m2, offset),
            static_cast<float>(__shfl_down_sync(0xffffffff, acc.n, offset, kWarpSize)),
            warp_shfl_down_f(acc.nf, offset)};
  }
};

// NormTwoOps<float/float/float, apply_root> verbatim: acc + x*x (fmad-contracted
// like the reference build), project = sqrt.
struct NormTwoOpsF {
  __device__ float ident() const { return 0; }
  __device__ float reduce(float acc, float data) const { return acc + data * data; }
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ void project(float acc, float *res0, float *) const { *res0 = sqrtf(acc); }
  __device__ float warp_shfl_down(float acc, int offset) const {
    return warp_shfl_down_f(acc, offset);
  }
};

// NormTwoOps for bf16 input: the element widens exactly to the fp32
// accumulator before the square (ATen's implicit BFloat16 -> float).
struct NormTwoOpsBF16 {
  __device__ float ident() const { return 0; }
  __device__ float reduce(float acc, __nv_bfloat16 data) const {
    const float f = __bfloat162float(data);
    return acc + f * f;
  }
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ void project(float acc, float *res0, float *) const { *res0 = sqrtf(acc); }
  __device__ float warp_shfl_down(float acc, int offset) const {
    return warp_shfl_down_f(acc, offset);
  }
};
// MinMaxOps<scalar_t, scalar_t, int32_t> verbatim (SharedReduceOps.h): the
// aminmax accumulator pair with the explicit NaN propagation (a NaN on either
// side wins the selection before any compare). The identifier is ATen's
// pair(numeric_limits::upper_bound(), lower_bound()) = (+inf, -inf).
struct MinMaxAcc {
  float mn;
  float mx;
};
__device__ __forceinline__ MinMaxAcc minmax_combine(MinMaxAcc a, MinMaxAcc b) {
  const float min_val = (isnan(a.mn) || a.mn < b.mn) ? a.mn : b.mn;
  const float max_val = (isnan(a.mx) || a.mx > b.mx) ? a.mx : b.mx;
  return {min_val, max_val};
}
struct MinMaxOpsF {
  __device__ MinMaxAcc ident() const { return {__int_as_float(0x7f800000), __int_as_float(0xff800000)}; }
  __device__ MinMaxAcc reduce(MinMaxAcc acc, float data) const {
    return minmax_combine(acc, {data, data});
  }
  __device__ MinMaxAcc combine(MinMaxAcc a, MinMaxAcc b) const { return minmax_combine(a, b); }
  __device__ void project(MinMaxAcc acc, float *res0, float *res1) const {
    *res0 = acc.mn;
    *res1 = acc.mx;
  }
  __device__ MinMaxAcc warp_shfl_down(MinMaxAcc acc, int offset) const {
    return {warp_shfl_down_f(acc.mn, offset), warp_shfl_down_f(acc.mx, offset)};
  }
};
// The bf16 arm: elements widen exactly to the fp32 accumulator before the
// selection (min/max of exactly-widened values equals the widened winner, so
// the fp32 result is ATen's bf16 accumulate verbatim).
struct MinMaxOpsBF16 {
  __device__ MinMaxAcc ident() const { return {__int_as_float(0x7f800000), __int_as_float(0xff800000)}; }
  __device__ MinMaxAcc reduce(MinMaxAcc acc, __nv_bfloat16 data) const {
    const float f = __bfloat162float(data);
    return minmax_combine(acc, {f, f});
  }
  __device__ MinMaxAcc combine(MinMaxAcc a, MinMaxAcc b) const { return minmax_combine(a, b); }
  __device__ void project(MinMaxAcc acc, float *res0, float *res1) const {
    *res0 = acc.mn;
    *res1 = acc.mx;
  }
  __device__ MinMaxAcc warp_shfl_down(MinMaxAcc acc, int offset) const {
    return {warp_shfl_down_f(acc.mn, offset), warp_shfl_down_f(acc.mx, offset)};
  }
};

template <typename T>
struct Vec1 {
  T val[1];
};
template <typename T>
struct Vec2 {
  T val[2];
};
template <typename T>
struct Vec4 {
  T val[4];
};
template <typename T>
struct Vec8 {
  T val[8];
};

template <typename T, int N>
struct VecTrait;
template <typename T>
struct VecTrait<T, 1> {
  using type = Vec1<T>;
};
template <typename T>
struct VecTrait<T, 2> {
  using type = Vec2<T>;
};
template <typename T>
struct VecTrait<T, 4> {
  using type = Vec4<T>;
};
template <typename T>
struct VecTrait<T, 8> {
  using type = Vec8<T>;
};

// memory::load_vector<offset>(data, idx): reads the idx-th N-wide vector.
template <int N, typename T>
__device__ typename VecTrait<T, N>::type load_vector(const T *data, int idx) {
  typename VecTrait<T, N>::type v;
  const T *p = data + idx * N;
#pragma unroll
  for (int i = 0; i < N; i++) v.val[i] = p[i];
  return v;
}

// The ported ReduceOp::run. scalar_t = the loaded element type, arg_t = the
// accumulator, out_t = the stored element type. OPS supplies
// ident/reduce/combine/project/warp_shfl_down. element_stride: 1 = the reduce
// dim is the contiguous row tail (Fastest); >1 = the Norm layout where each
// row element sits element_stride elements apart (the channel axis of a
// [C, M] view with rows strided by M).
template <typename scalar_t, typename arg_t, typename out_t, typename OPS, int vt0,
          int input_vec_size>
struct ReduceOp {
  OPS ops;
  ReduceConfig config;
  const char *src;
  char *dst[2];
  char *cta_buf;
  int *semaphores;
  int noutputs;
  int64_t element_stride;
  // Row length in elements for the multi-row Norm form (row pitch decoding);
  // unused (0) for the Fastest layout and the single-row Norm callers.
  int64_t row_elems;

  template <int N>
  struct arg_vec_t {
    arg_t v[N];
  };

  // Byte offset of an output element's input row. Fastest: the row begins at
  // output_idx * num_inputs elements; single-row Norm: at output_idx elements;
  // multi-row Norm ([rows, C, M] input, (rows*M) outputs): output_idx splits
  // into (row, column) at the [C, M] slab pitch - per-row accumulation order
  // and the config are identical to the single-row form.
  __device__ int64_t byte_row_start(int output_idx) const {
    if (element_stride == 1) {
      return static_cast<int64_t>(output_idx) * config.num_inputs * sizeof(scalar_t);
    }
    if (row_elems > 0 && config.num_outputs > row_elems) {
      const int64_t row = output_idx / row_elems;
      const int64_t col = output_idx % row_elems;
      return (row * config.num_inputs * row_elems + col) * sizeof(scalar_t);
    }
    return static_cast<int64_t>(output_idx) * sizeof(scalar_t);
  }

  template <int output_vec_size>
  __device__ void run() const {
    extern __shared__ char shared_memory[];
    const int o_idx = config.output_idx<output_vec_size>();
    const int i_idx = config.input_idx();

    arg_vec_t<output_vec_size> value;
#pragma unroll
    for (int i = 0; i < output_vec_size; i++) value.v[i] = ops.ident();

    if (o_idx < config.num_outputs && i_idx < config.num_inputs) {
      value = thread_reduce<output_vec_size>(
          reinterpret_cast<const scalar_t *>(src) + byte_row_start(o_idx) / sizeof(scalar_t));
    }

    if (config.should_block_x_reduce()) {
      value = block_x_reduce<output_vec_size>(value, shared_memory);
    }
    if (config.should_block_y_reduce()) {
      value = block_y_reduce<output_vec_size>(value, shared_memory);
    }

    if (config.should_global_reduce()) {
      value = global_reduce<output_vec_size>(value, o_idx, shared_memory);
    } else if (config.should_store(o_idx)) {
      store<output_vec_size>(value, o_idx);
    }
  }

  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> thread_reduce(const scalar_t *data) const {
    if (config.vectorize_input) {
      return {input_vectorized_thread_reduce_impl(data)};
    }
    // The reduce dim is contiguous within a row in both layouts for the
    // ported call sites: idx walks elements with the row's own multiplier
    // already folded into element_stride==1 (Fastest) or handled by the
    // strided accessor (Norm reads idx*element_stride).
    if (element_stride == 1) {
      return thread_reduce_contig<output_vec_size>(data);
    }
    return thread_reduce_strided<output_vec_size>(data);
  }

  // input_vectorized_thread_reduce_impl verbatim (the head-alignment shift and
  // the input_vec_size lane accumulators).
  __device__ arg_t input_vectorized_thread_reduce_impl(const scalar_t *data) const {
    int64_t end = config.num_inputs;

    arg_t value = ops.ident();
    constexpr int align_bytes = alignof(scalar_t) * input_vec_size;
    constexpr int align_elements = align_bytes / static_cast<int>(sizeof(scalar_t));
    int shift = (reinterpret_cast<uint64_t>(data)) % align_bytes / sizeof(scalar_t);
    if (shift > 0) {
      data -= shift;
      end += shift;
      if (threadIdx.x >= shift && threadIdx.x < align_elements && config.should_reduce_tail()) {
        value = ops.reduce(value, data[threadIdx.x]);
      }
      end -= align_elements;
      data += align_elements;
      shift = align_elements - shift;
    }

    int idx = config.input_idx();
    const int stride = config.step_input;

    arg_t value_list[input_vec_size];
    value_list[0] = value;
#pragma unroll
    for (int i = 1; i < input_vec_size; i++) value_list[i] = ops.ident();

    while (idx * input_vec_size + input_vec_size - 1 < end) {
      const auto values_vec = load_vector<input_vec_size>(data, idx);
#pragma unroll
      for (int i = 0; i < input_vec_size; i++) {
        value_list[i] = ops.reduce(value_list[i], values_vec.val[i]);
      }
      idx += stride;
    }

    const int64_t tail_start = end - end % input_vec_size;
    if (config.should_reduce_tail()) {
      const int t_idx = static_cast<int>(tail_start) + threadIdx.x;
      if (t_idx < end) {
        value_list[0] = ops.reduce(value_list[0], data[t_idx]);
      }
    }

#pragma unroll
    for (int i = 1; i < input_vec_size; i++) value_list[0] = ops.combine(value_list[0], value_list[i]);
    return value_list[0];
  }

  // thread_reduce_impl<output_vec_size=1> over a contiguous row (the Fastest
  // layout without input vectorization).
  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> thread_reduce_contig(const scalar_t *data_) const {
    int idx = config.input_idx();
    const int end = config.num_inputs;
    const int stride = config.step_input;

    arg_vec_t<output_vec_size> value_list[vt0];
#pragma unroll
    for (int i = 0; i < vt0; i++) {
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) value_list[i].v[j] = ops.ident();
    }

    scalar_t values[vt0][output_vec_size];

    while (idx + (vt0 - 1) * stride < end) {
#pragma unroll
      for (int i = 0; i < vt0; i++) {
#pragma unroll
        for (int j = 0; j < output_vec_size; j++) {
          values[i][j] = data_[(idx + i * stride) * output_vec_size + j];
        }
      }
#pragma unroll
      for (int i = 0; i < vt0; i++) {
#pragma unroll
        for (int j = 0; j < output_vec_size; j++) {
          value_list[i].v[j] = ops.reduce(value_list[i].v[j], values[i][j]);
        }
      }
      idx += stride * vt0;
    }

    const int idx_ = idx;
#pragma unroll
    for (int i = 0; i < vt0; i++) {
      if (idx >= end) break;
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        values[i][j] = data_[(idx)*output_vec_size + j];
      }
      idx += stride;
    }
    idx = idx_;
#pragma unroll
    for (int i = 0; i < vt0; i++) {
      if (idx >= end) break;
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        value_list[i].v[j] = ops.reduce(value_list[i].v[j], values[i][j]);
      }
      idx += stride;
    }

#pragma unroll
    for (int i = 1; i < vt0; i++) {
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        value_list[0].v[j] = ops.combine(value_list[0].v[j], value_list[i].v[j]);
      }
    }
    return value_list[0];
  }

  // The Norm layout: each output element o reads input at idx * element_stride.
  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> thread_reduce_strided(const scalar_t *data_) const {
    int idx = config.input_idx();
    const int end = config.num_inputs;
    const int stride = config.step_input;

    arg_vec_t<output_vec_size> value_list[vt0];
#pragma unroll
    for (int i = 0; i < vt0; i++) {
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) value_list[i].v[j] = ops.ident();
    }

    scalar_t values[vt0][output_vec_size];

    while (idx + (vt0 - 1) * stride < end) {
#pragma unroll
      for (int i = 0; i < vt0; i++) {
#pragma unroll
        for (int j = 0; j < output_vec_size; j++) {
          values[i][j] = data_[(idx + i * stride) * element_stride + j];
        }
      }
#pragma unroll
      for (int i = 0; i < vt0; i++) {
#pragma unroll
        for (int j = 0; j < output_vec_size; j++) {
          value_list[i].v[j] = ops.reduce(value_list[i].v[j], values[i][j]);
        }
      }
      idx += stride * vt0;
    }

    const int idx_ = idx;
#pragma unroll
    for (int i = 0; i < vt0; i++) {
      if (idx >= end) break;
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        values[i][j] = data_[idx * element_stride + j];
      }
      idx += stride;
    }
    idx = idx_;
#pragma unroll
    for (int i = 0; i < vt0; i++) {
      if (idx >= end) break;
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        value_list[i].v[j] = ops.reduce(value_list[i].v[j], values[i][j]);
      }
      idx += stride;
    }

#pragma unroll
    for (int i = 1; i < vt0; i++) {
#pragma unroll
      for (int j = 0; j < output_vec_size; j++) {
        value_list[0].v[j] = ops.combine(value_list[0].v[j], value_list[i].v[j]);
      }
    }
    return value_list[0];
  }

  // block_x_reduce verbatim: shared-memory halves down to one warp, then the
  // shuffle-down tree.
  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> block_x_reduce(arg_vec_t<output_vec_size> value,
                                                       char *shared_memory) const {
    int dim_x = blockDim.x;
    arg_vec_t<output_vec_size> *shared =
        reinterpret_cast<arg_vec_t<output_vec_size> *>(shared_memory);
    if (dim_x > kWarpSize) {
      const int address_base = threadIdx.x + threadIdx.y * blockDim.x;
      shared[address_base] = value;
      for (int offset = dim_x / 2; offset >= kWarpSize; offset >>= 1) {
        __syncthreads();
        if (threadIdx.x < offset && threadIdx.x + offset < blockDim.x) {
          arg_vec_t<output_vec_size> other = shared[address_base + offset];
#pragma unroll
          for (int i = 0; i < output_vec_size; i++) {
            value.v[i] = ops.combine(value.v[i], other.v[i]);
          }
          shared[address_base] = value;
        }
      }
      dim_x = kWarpSize;
    }

    __syncthreads();
    for (int offset = dim_x >> 1; offset > 0; offset >>= 1) {
#pragma unroll
      for (int i = 0; i < output_vec_size; i++) {
        arg_t other = ops.warp_shfl_down(value.v[i], offset);
        value.v[i] = ops.combine(value.v[i], other);
      }
    }
    return value;
  }

  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> block_y_reduce(arg_vec_t<output_vec_size> value,
                                                       char *shared_memory) const {
    arg_vec_t<output_vec_size> *shared =
        reinterpret_cast<arg_vec_t<output_vec_size> *>(shared_memory);
    shared[config.shared_memory_offset(0)] = value;
    for (int offset = blockDim.y / 2; offset > 0; offset >>= 1) {
      __syncthreads();
      if (threadIdx.y < offset && threadIdx.y + offset < blockDim.y) {
        arg_vec_t<output_vec_size> other = shared[config.shared_memory_offset(offset)];
#pragma unroll
        for (int i = 0; i < output_vec_size; i++) {
          value.v[i] = ops.combine(value.v[i], other.v[i]);
        }
        shared[config.shared_memory_offset(0)] = value;
      }
    }
    return value;
  }

  __device__ bool mark_block_finished() const {
    __shared__ bool is_last_block_done_shared;

    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      const int prev_blocks_finished = atomicAdd(&semaphores[blockIdx.x], 1);
      is_last_block_done_shared = (prev_blocks_finished == gridDim.y - 1);
    }

    __syncthreads();

    return is_last_block_done_shared;
  }

  // global_reduce verbatim (the CUDA arm): stage per-cta partials, the last
  // block folds them and finishes through the block trees.
  template <int output_vec_size>
  __device__ arg_vec_t<output_vec_size> global_reduce(arg_vec_t<output_vec_size> value,
                                                      int o_idx, char *shared_memory) const {
    arg_vec_t<output_vec_size> *reduce_buffer =
        reinterpret_cast<arg_vec_t<output_vec_size> *>(cta_buf);

    const bool should_store = config.should_store(o_idx);
    if (should_store) {
      const int offset = config.staging_memory_offset(blockIdx.y);
      reduce_buffer[offset] = value;
    }

    __threadfence();
    __syncthreads();
    const bool is_last_block_done = mark_block_finished();

    if (is_last_block_done) {
      __threadfence();
#pragma unroll
      for (int i = 0; i < output_vec_size; i++) value.v[i] = ops.ident();
      if (config.should_block_x_reduce()) {
        int input_offset = threadIdx.x + threadIdx.y * blockDim.x;
        const int step = blockDim.x * blockDim.y;
        for (; input_offset < config.ctas_per_output; input_offset += step) {
          const int idx = config.staging_memory_offset(input_offset);
          const arg_vec_t<output_vec_size> next = reduce_buffer[idx];
#pragma unroll
          for (int i = 0; i < output_vec_size; i++) {
            value.v[i] = ops.combine(value.v[i], next.v[i]);
          }
        }
      } else {
        int input_offset = threadIdx.y;
        const int step = blockDim.y;
        for (; input_offset < config.ctas_per_output; input_offset += step) {
          const int idx = config.staging_memory_offset(input_offset);
          const arg_vec_t<output_vec_size> next = reduce_buffer[idx];
#pragma unroll
          for (int i = 0; i < output_vec_size; i++) {
            value.v[i] = ops.combine(value.v[i], next.v[i]);
          }
        }
      }
      value = block_y_reduce<output_vec_size>(value, shared_memory);
      if (config.should_block_x_reduce()) {
        value = block_x_reduce<output_vec_size>(value, shared_memory);
      }
      if (should_store) {
        store<output_vec_size>(value, o_idx);
      }
    }

    return value;
  }

  template <int output_vec_size>
  __device__ void store(arg_vec_t<output_vec_size> value, int o_idx) const {
#pragma unroll
    for (int i = 0; i < output_vec_size; i++) {
      float res0, res1;
      ops.project(value.v[i], &res0, &res1);
      if (noutputs >= 1) {
        store_one(dst[0], byte_out_offset(o_idx + i), res0);
      }
      if (noutputs >= 2) {
        store_one(dst[1], byte_out_offset(o_idx + i), res1);
      }
    }
  }

  // The out_t store: fp32 is the value itself; the bf16 arm takes ATen's
  // `*res = x` conversion (c10::BFloat16(float), round-to-nearest-even).
  __device__ void store_one(char *base, int64_t off, float v) const {
    if constexpr (sizeof(out_t) == 2) {
      const __nv_bfloat16 h = __float2bfloat16(v);
      *reinterpret_cast<uint16_t *>(base + off) = *reinterpret_cast<const uint16_t *>(&h);
    } else {
      *reinterpret_cast<float *>(base + off) = v;
    }
  }

  __device__ int64_t byte_out_offset(int o) const {
    return static_cast<int64_t>(o) * sizeof(out_t);
  }
};

template <typename scalar_t, typename arg_t, typename out_t, typename OPS, int vt0,
          int input_vec_size, int output_vec_size>
__global__ void reduce_kernel(ReduceOp<scalar_t, arg_t, out_t, OPS, vt0, input_vec_size> red) {
  red.template run<output_vec_size>();
}

// The launch: config + the kernel instantiation per output_vec_size -
// launch_reduce_kernel verbatim. Scratch rides the project pool via
// alloc_storage (draw_base, torch-free): the kernel runs on the same stream
// the pool associates with the block, so the host-side free after launch is
// the standard caching-allocator stream-ordering safety.
template <typename scalar_t, typename arg_t, typename out_t, typename OPS, int vt0,
          int input_vec_size>
void launch(const ReduceConfig &config, const void *src, char *dst0, char *dst1,
            int64_t element_stride, int noutputs, OPS ops, cudaStream_t stream,
            int64_t row_elems = 0) {
  char *cta_buf = nullptr;
  int *semaphores = nullptr;
  const int64_t gmem = config.global_memory_size();
  draw::Storage buf_store, sem_store;
  if (config.should_global_reduce()) {
    buf_store = draw::alloc_storage(gmem, 0);
    sem_store = draw::alloc_storage(config.semaphore_size(), 0);
    cta_buf = static_cast<char *>(buf_store->data);
    semaphores = static_cast<int *>(sem_store->data);
    cudaMemsetAsync(semaphores, 0, config.semaphore_size(), stream);
  }

  ReduceOp<scalar_t, arg_t, out_t, OPS, vt0, input_vec_size> red{
      ops, config, static_cast<const char *>(src), {dst0, dst1}, cta_buf, semaphores, noutputs,
      element_stride, row_elems};

  const dim3 block = config.block();
  const dim3 grid = config.grid();
  const int shared_memory = config.shared_memory_size();

  switch (config.output_vec_size) {
    case 4:
      reduce_kernel<scalar_t, arg_t, out_t, OPS, vt0, input_vec_size, 4>
          <<<grid, block, shared_memory, stream>>>(red);
      break;
    case 2:
      reduce_kernel<scalar_t, arg_t, out_t, OPS, vt0, input_vec_size, 2>
          <<<grid, block, shared_memory, stream>>>(red);
      break;
    default:
      reduce_kernel<scalar_t, arg_t, out_t, OPS, vt0, input_vec_size, 1>
          <<<grid, block, shared_memory, stream>>>(red);
  }
}

}  // namespace

extern "C" {

void draw_reduce_std_f32(const void *in, void *out, int64_t num_outputs, int64_t M,
                         double correction, int take_sqrt, cudaStream_t stream) {
  // element_size_bytes = sizeof(WelfordAcc) = 16, like ATen's sizeof(arg_t).
  ReduceConfig config = set_reduce_config<2>(16, num_outputs, M, Layout::Fastest);
  WelfordOpsF ops{static_cast<float>(correction), take_sqrt != 0};
  launch<float, WelfordAcc, float, WelfordOpsF, 2, 2>(config, in, static_cast<char *>(out),
                                                      nullptr, 1, 1, ops, stream);
}

void draw_reduce_varmean_f32(const void *in, void *var_out, void *mean_out, int64_t num_outputs,
                             int64_t M, double correction, cudaStream_t stream) {
  ReduceConfig config = set_reduce_config<2>(16, num_outputs, M, Layout::Fastest);
  WelfordOpsF ops{static_cast<float>(correction), false};
  launch<float, WelfordAcc, float, WelfordOpsF, 2, 2>(config, in, static_cast<char *>(var_out),
                                                      static_cast<char *>(mean_out), 1, 2, ops,
                                                      stream);
}

void draw_reduce_norm2(const void *in, void *out, int elem_size, int64_t C, int64_t M,
                       int64_t row_stride_elems, cudaStream_t stream) {
  if (elem_size == 2) {
    // acc_t float, so element_size_bytes = 4.
    ReduceConfig config = set_reduce_config<4>(4, M, C, Layout::Norm);
    launch<__nv_bfloat16, float, uint16_t, NormTwoOpsBF16, 4, 4>(
        config, in, static_cast<char *>(out), nullptr, row_stride_elems, 1, NormTwoOpsBF16{},
        stream);
  } else {
    ReduceConfig config = set_reduce_config<4>(4, M, C, Layout::Norm);
    launch<float, float, float, NormTwoOpsF, 4, 4>(config, in, static_cast<char *>(out), nullptr,
                                                   row_stride_elems, 1, NormTwoOpsF{}, stream);
  }
}
// ATen's aminmax over the last (contiguous) dim: gpu_reduce_kernel defaults
// vt0=4 / input_vec_size=4; the fp32 out pair is dst0=mn dst1=mx (ATen's
// thrust::pair order). element_size_bytes = sizeof(MinMaxAcc) = 8.
void draw_reduce_aminmax_lastdim(const void *in, void *mn, void *mx, int64_t rows, int64_t m,
                                 int elem_size, cudaStream_t stream) {
  if (elem_size == 4) {
    ReduceConfig config = set_reduce_config<4>(8, rows, m, Layout::Fastest);
    launch<float, MinMaxAcc, float, MinMaxOpsF, 4, 4>(config, in, static_cast<char *>(mn),
                                                      static_cast<char *>(mx), 1, 2, MinMaxOpsF{},
                                                      stream);
  } else {
    ReduceConfig config = set_reduce_config<4>(8, rows, m, Layout::Fastest);
    launch<__nv_bfloat16, MinMaxAcc, float, MinMaxOpsBF16, 4, 4>(config, in,
                                                                 static_cast<char *>(mn),
                                                                 static_cast<char *>(mx), 1, 2,
                                                                 MinMaxOpsBF16{}, stream);
  }
}

// Integer and comparison reductions: order-free exactness. The bool sum adds
// 0/1 counts (int64, no overflow at tensor sizes); the argmin keeps the first
// minimal index - ATen's documented tie semantics - over exact comparisons.
__global__ void sum_bool_kernel(const uint8_t *x, int64_t n, unsigned long long *out) {
  int64_t acc = 0;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    acc += x[i] ? 1 : 0;
  }
  if (acc != 0) atomicAdd(out, static_cast<unsigned long long>(acc));
}

__global__ void argmin_f32_kernel(const float *x, int64_t n, int64_t *out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int64_t best = 0;
  float bv = x[0];
  for (int64_t i = 1; i < n; i++) {
    if (x[i] < bv) {
      bv = x[i];
      best = i;
    }
  }
  *out = best;
}

void draw_reduce_sum_bool(const void *in, void *out_i64, int64_t n, cudaStream_t stream) {
  cudaMemsetAsync(out_i64, 0, sizeof(int64_t), stream);
  const int blocks = static_cast<int>((n + 255) / 256);
  sum_bool_kernel<<<blocks < 1024 ? blocks : 1024, 256, 0, stream>>>(
      static_cast<const uint8_t *>(in), n, static_cast<unsigned long long *>(out_i64));
}

void draw_reduce_argmin_f32(const void *in, void *out_i64, int64_t n, cudaStream_t stream) {
  argmin_f32_kernel<<<1, 32, 0, stream>>>(static_cast<const float *>(in), n,
                                          static_cast<int64_t *>(out_i64));
}

}  // extern "C"

// MeanOps (SharedReduceOps.h): acc + value in fp32, project = acc * factor -
// the factor folds num_output/numel so a dim reduction divides by the reduce
// length exactly the way ATen's mean_kernel_impl does (ReduceMomentKernel.cu).
struct MeanOpsF {
  float factor;
  __device__ float ident() const { return 0; }
  __device__ float reduce(float acc, float data) const { return acc + data; }
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ void project(float acc, float *res0, float *) const { *res0 = acc * factor; }
  __device__ float warp_shfl_down(float acc, int offset) const {
    return warp_shfl_down_f(acc, offset);
  }
};

struct MeanOpsBF16 {
  float factor;
  __device__ float ident() const { return 0; }
  __device__ float reduce(float acc, __nv_bfloat16 data) const {
    return acc + __bfloat162float(data);
  }
  __device__ float combine(float a, float b) const { return a + b; }
  __device__ void project(float acc, float *res0, float *) const { *res0 = acc * factor; }
  __device__ float warp_shfl_down(float acc, int offset) const {
    return warp_shfl_down_f(acc, offset);
  }
};

// at::mean over dim 0 of the [C, M] strided view (the avg_down form): bf16 in
// and out, the ATen bf16 instantiation uses vt0=4 with input_vec_size=8.
void draw_reduce_mean_strided(const void *in, void *out, int64_t C, int64_t M,
                              int64_t row_stride_elems, int64_t rows, cudaStream_t stream) {
  ReduceConfig config = set_reduce_config<4>(4, M * rows, C, Layout::Norm);
  MeanOpsBF16 ops{static_cast<float>(1.0 / static_cast<double>(C))};
  launch<__nv_bfloat16, float, uint16_t, MeanOpsBF16, 4, 8>(
      config, in, static_cast<char *>(out), nullptr, row_stride_elems, 1, ops, stream, M);
}
