#include "copy.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <ranges>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "kernels.h"

namespace draw {
namespace {

cudaStream_t stream() { return static_cast<cudaStream_t>(current_stream()); }

int dtype_index(DType t) {
  switch (t) {
    case DType::Byte: return 0;
    case DType::Char: return 1;
    case DType::Int: return 2;
    case DType::Long: return 3;
    case DType::Half: return 4;
    case DType::Float: return 5;
    case DType::Double: return 6;
    case DType::Bool: return 7;
    case DType::BFloat16: return 8;
  }
  throw std::runtime_error("copy: unknown dtype");
}


// c10::Half(float): the F16C hardware conversion where the reference build
// fp16 -> fp32 widening, verbatim torch/headeronly Half.h
// fp16_ieee_to_fp32_value (the hardware _cvtsh_ss path the F16C reference
// The host cast walk (one element), matching the device convert_element table.
void host_convert(void *dst, const void *src, int sd, int dd) {
  double dv = 0;
  int64_t iv = 0;
  bool is_int = false;
  switch (sd) {
    case 0: iv = *static_cast<const uint8_t *>(src); is_int = true; break;
    case 1: {
        // sign-extend through the unsigned form (bugprone-signed-char-misuse)
        // sign-extend the stored byte through its bit pattern
        const uint8_t u = *static_cast<const uint8_t *>(src);
        iv = (u & 0x80u) != 0 ? static_cast<int64_t>(u) - 0x100LL : static_cast<int64_t>(u);
        is_int = true;
        break;
      }
    case 2: iv = *static_cast<const int32_t *>(src); is_int = true; break;
    case 3: iv = *static_cast<const int64_t *>(src); is_int = true; break;
    case 4: dv = host_f16_to_f32(*static_cast<const uint16_t *>(src)); break;
    case 5: dv = *static_cast<const float *>(src); break;
    case 6: dv = *static_cast<const double *>(src); break;
    case 7: iv = *static_cast<const bool *>(src) ? 1 : 0; is_int = true; break;
    case 8: dv = host_bf16_to_f32(*static_cast<const uint16_t *>(src)); break;
    default: return;
  }
  switch (dd) {
    case 0: *static_cast<uint8_t *>(dst) = static_cast<uint8_t>(is_int ? iv : static_cast<int64_t>(dv)); break;
    case 1: *static_cast<int8_t *>(dst) = static_cast<int8_t>(is_int ? iv : static_cast<int64_t>(dv)); break;
    case 2: *static_cast<int32_t *>(dst) = static_cast<int32_t>(is_int ? iv : static_cast<int64_t>(dv)); break;
    case 3: *static_cast<int64_t *>(dst) = is_int ? iv : static_cast<int64_t>(dv); break;
    case 4: *static_cast<uint16_t *>(dst) = host_f32_to_f16(is_int ? static_cast<float>(iv) : static_cast<float>(dv)); break;
    case 5: *static_cast<float *>(dst) = is_int ? static_cast<float>(iv) : static_cast<float>(dv); break;
    case 6: *static_cast<double *>(dst) = is_int ? static_cast<double>(iv) : dv; break;
    case 7:   *static_cast<bool *>(dst) = (is_int ? iv != 0 : dv != 0) ? static_cast<uint8_t>(1)
                                                            : static_cast<uint8_t>(0); break;
    case 8: *static_cast<uint16_t *>(dst) = host_f32_to_bf16(is_int ? static_cast<float>(iv) : static_cast<float>(dv)); break;
    default: break;
  }
}

// _compute_non_overlapping_and_dense verbatim (c10/core/Contiguity.h): size-1
// dims sort last and the walk returns true when it reaches them - their
// strides are unconstrained.
bool dense_non_overlapping(const Tensor &x) {
  const int64_t dim = x.dim();
  if (dim == 1) return x.size(0) < 2 || x.stride(0) == 1;
  std::vector<int64_t> perm(static_cast<size_t>(dim));
  for (int64_t i = 0; i < dim; i++) perm[static_cast<size_t>(i)] = i;
  std::ranges::sort(perm, [&](int64_t a, int64_t b) {
    if (x.size(a) < 2) return false;
    if (x.size(b) < 2) return true;
    return x.stride(a) < x.stride(b);
  });
  int64_t require_stride = 1;
  for (int64_t i = 0; i < dim; i++) {
    const int64_t size_i = x.size(perm[static_cast<size_t>(i)]);
    if (size_i < 2) return true;
    if (x.stride(perm[static_cast<size_t>(i)]) != require_stride) return false;
    require_stride *= size_i;
  }
  return true;
}

std::vector<int64_t> infer_dense_strides(const IntArrayRef &sizes, const IntArrayRef &strides) {
  const int64_t ndim = static_cast<int64_t>(sizes.size());
  if (ndim == 0) return {};
  if (ndim == 1) return {1};
  std::vector<int64_t> perm(ndim);
  for (int64_t i = 0; i < ndim; i++) perm[static_cast<size_t>(ndim - 1 - i)] = i;
  const auto should_swap = [&](int64_t dim0, int64_t dim1) {
    const int64_t s0 = strides[static_cast<size_t>(dim0)];
    const int64_t s1 = strides[static_cast<size_t>(dim1)];
    if (s0 == 0 || s1 == 0) return 0;
    if (s0 < s1) return -1;
    if (s0 > s1) return 1;
    if (sizes[static_cast<size_t>(dim0)] > sizes[static_cast<size_t>(dim1)]) return 1;
    return 0;
  };
  for (int64_t i = 1; i < ndim; i++) {
    int64_t dim1 = i;
    for (int64_t j = 1; j <= i; j++) {
      const int64_t dim0 = i - j;
      const int cmp = should_swap(perm[static_cast<size_t>(dim0)], perm[static_cast<size_t>(dim1)]);
      if (cmp > 0) {
        std::swap(perm[static_cast<size_t>(dim0)], perm[static_cast<size_t>(dim1)]);
        dim1 = dim0;
      } else if (cmp < 0) {
        break;
      }
    }
  }
  std::vector<int64_t> out(ndim);
  int64_t curr = 1;
  for (int64_t i = 0; i < ndim; i++) {
    const int64_t idx = perm[static_cast<size_t>(i)];
    out[static_cast<size_t>(idx)] = curr;
    if (sizes[static_cast<size_t>(idx)] > 1) curr *= sizes[static_cast<size_t>(idx)];
  }
  return out;
}

CreateArr8 pack8(const std::vector<int64_t> &v) {
  CreateArr8 a;
  for (size_t i = 0; i < 16; i++) a.v[i] = i < v.size() ? v[i] : 0;
  return a;
}

void host_copy_loop(const Tensor &src, Tensor &dst);

// Strided gather onto the contiguous staging buffer (device or host arm).
void gather_contiguous(const Tensor &src, Tensor &staging) {
  if (src.is_cpu()) {
    host_copy_loop(src, staging);
    return;
  }
  std::vector<int64_t> sb, cs, sz;
  for (int64_t d = 0; d < src.dim(); d++) {
    sb.push_back(src.stride(d) * static_cast<int64_t>(src.element_size()));
    cs.push_back(staging.stride(d) * static_cast<int64_t>(staging.element_size()));
    sz.push_back(src.size(d));
  }
  draw_create_copy_nd(src.const_data_ptr(), pack8(sb), staging.data_ptr(), pack8(cs), pack8(sz),
                      static_cast<int>(src.dim()), static_cast<int>(src.element_size()),
                      src.numel(), stream());
}

// Scatter a contiguous staging buffer into the (possibly strided) dst view.
void scatter_from_contiguous(const Tensor &staging, Tensor &dst) {
  if (dst.is_cpu()) {
    host_copy_loop(staging, dst);
    return;
  }
  std::vector<int64_t> sb, db, sz;
  for (int64_t d = 0; d < dst.dim(); d++) {
    sb.push_back(staging.stride(d) * static_cast<int64_t>(staging.element_size()));
    db.push_back(dst.stride(d) * static_cast<int64_t>(dst.element_size()));
    sz.push_back(dst.size(d));
  }
  draw_create_copy_nd(staging.const_data_ptr(), pack8(sb), dst.data_ptr(), pack8(db), pack8(sz),
                      static_cast<int>(dst.dim()), static_cast<int>(dst.element_size()),
                      dst.numel(), stream());
}

void host_copy_loop(const Tensor &src, Tensor &dst) {
  const int64_t total = dst.numel();
  const uint8_t *sp = static_cast<const uint8_t *>(src.const_data_ptr());
  uint8_t *dp = static_cast<uint8_t *>(dst.data_ptr());
  const int sd = dtype_index(src.scalar_type());
  const int dd = dtype_index(dst.scalar_type());
  const int se = static_cast<int>(src.element_size());
  const int de = static_cast<int>(dst.element_size());
  for (int64_t linear = 0; linear < total; linear++) {
    int64_t so = 0, dof = 0;
    int64_t rest = linear;
    for (int64_t d = dst.dim() - 1; d >= 0; d--) {
      const int64_t i = rest % dst.size(d);
      rest /= dst.size(d);
      so += i * src.stride(d) * se;
      dof += i * dst.stride(d) * de;
    }
    host_convert(dp + dof, sp + so, sd, dd);
  }
}

void memcpy_pipes(const Tensor &dst, const Tensor &src) {
  const int64_t nbytes = dst.numel() * static_cast<int64_t>(dst.element_size());
  if (!dst.is_cuda() && !src.is_cuda()) {
    std::memcpy(dst.data_ptr(), src.const_data_ptr(), static_cast<size_t>(nbytes));
    return;
  }
  const cudaMemcpyKind kind = dst.is_cuda() && src.is_cuda() ? cudaMemcpyDeviceToDevice
                              : dst.is_cuda()                ? cudaMemcpyHostToDevice
                                                             : cudaMemcpyDeviceToHost;
  cudaMemcpyAsync(dst.data_ptr(), src.const_data_ptr(), static_cast<size_t>(nbytes), kind,
                  stream());
  // ATen's copy_device_to_device keeps D2D on the stream (async - the launch
  // order IS the ordering); only the host-crossing kinds block (Copy.cu's
  // memcpy_and_sync, whose callers dereference the bytes on the host right
  // after). Syncing D2D too serialized the whole VAE strip loop: 391 drains
  // per decode, each stalling the host until the stream emptied.
  cudaStreamSynchronize(stream());
}


bool pattern_is_zero(DType t, uint64_t p) {
  switch (element_size(t)) {
    case 1: return (p & 0xFFu) == 0;
    case 2: return (p & 0xFFFFu) == 0;
    case 4: return (p & 0xFFFFFFFFu) == 0;
    default: return p == 0;
  }
}

}  // namespace


// c10::BFloat16(float): RNE on the upper half word (util/BFloat16.h).
uint16_t host_f32_to_bf16(float v) {
  const uint32_t bits = *reinterpret_cast<const uint32_t *>(&v);
  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
    uint16_t out = static_cast<uint16_t>(bits >> 16);
    out |= 0x0040;
    return out;
  }
  const uint32_t rounding_bias = ((bits >> 16) & 1) + 0x7FFF;
  return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}


// uses it, else the verbatim software converter (torch/headeronly Half.h).
uint16_t host_f32_to_f16(float v) {
#if defined(__F16C__)
  return static_cast<uint16_t>(_cvtss_sh(v, _MM_FROUND_TO_NEAREST_INT));
#else
  constexpr uint32_t scale_to_inf_bits = UINT32_C(239) << 23;
  constexpr uint32_t scale_to_zero_bits = UINT32_C(17) << 23;
  float scale_to_inf, scale_to_zero;
  std::memcpy(&scale_to_inf, &scale_to_inf_bits, sizeof(scale_to_inf));
  std::memcpy(&scale_to_zero, &scale_to_zero_bits, sizeof(scale_to_zero));
  float base = (std::fabs(v) * scale_to_inf) * scale_to_zero;
  const uint32_t w = *reinterpret_cast<const uint32_t *>(&v);
  const uint32_t shl1_w = w + w;
  const uint32_t sign = w & UINT32_C(0x80000000);
  uint32_t bias = shl1_w & UINT32_C(0xFF000000);
  if (bias < UINT32_C(0x71000000)) bias = UINT32_C(0x71000000);
  float bf;
  const uint32_t bb = (bias >> 1) + UINT32_C(0x07800000);
  std::memcpy(&bf, &bb, sizeof(bf));
  base = bf + base;
  const uint32_t bits = *reinterpret_cast<const uint32_t *>(&base);
  const uint32_t exp_bits = (bits >> 13) & UINT32_C(0x00007C00);
  const uint32_t mantissa_bits = bits & UINT32_C(0x00000FFF);
  const uint32_t nonsign = exp_bits + mantissa_bits;
  return static_cast<uint16_t>((sign >> 16) |
                               (shl1_w > UINT32_C(0xFF000000) ? UINT16_C(0x7E00) : nonsign));
#endif
}


// build takes is IEEE-equal to this software walk).
float host_f16_to_f32(uint16_t bits) {
  const uint32_t w = static_cast<uint32_t>(bits) << 16;
  const uint32_t sign = w & UINT32_C(0x80000000);
  const uint32_t two_w = w + w;
  constexpr uint32_t exp_offset = UINT32_C(0xE0) << 23;
  constexpr uint32_t scale_bits = UINT32_C(15) << 23;
  float exp_scale_val = 0;
  std::memcpy(&exp_scale_val, &scale_bits, sizeof(exp_scale_val));
  const float exp_scale = exp_scale_val;
  const uint32_t norm_bits = (two_w >> 4) + exp_offset;
  float normalized_value;
  std::memcpy(&normalized_value, &norm_bits, sizeof(normalized_value));
  normalized_value *= exp_scale;
  constexpr uint32_t magic_mask = UINT32_C(126) << 23;
  constexpr float magic_bias = 0.5f;
  const uint32_t denorm_bits = (two_w >> 17) | magic_mask;
  float denormalized_value;
  std::memcpy(&denormalized_value, &denorm_bits, sizeof(denormalized_value));
  denormalized_value -= magic_bias;
  constexpr uint32_t denormalized_cutoff = UINT32_C(1) << 27;
  float dv = denormalized_value, nv = normalized_value;
  const uint32_t dv_bits = *reinterpret_cast<const uint32_t *>(&dv);
  const uint32_t nv_bits = *reinterpret_cast<const uint32_t *>(&nv);
  const uint32_t result =
      sign | (two_w < denormalized_cutoff ? dv_bits : nv_bits);
  float out;
  std::memcpy(&out, &result, sizeof(out));
  return out;
}

uint64_t fill_pattern(DType t, double v) {
  switch (t) {
    case DType::Byte: { auto x = static_cast<uint8_t>(v); uint64_t p; std::memcpy(&p, &x, 1); return p; }
    case DType::Char: { auto x = static_cast<int8_t>(v); uint64_t p; std::memcpy(&p, &x, 1); return p; }
    case DType::Int: { auto x = static_cast<int32_t>(v); uint64_t p; std::memcpy(&p, &x, 4); return p; }
    case DType::Long: { auto x = static_cast<int64_t>(v); uint64_t p; std::memcpy(&p, &x, 8); return p; }
    case DType::Half: { const uint16_t b = host_f32_to_f16(static_cast<float>(v)); uint64_t p; std::memcpy(&p, &b, 2); return p; }
    case DType::Float: { auto x = static_cast<float>(v); uint64_t p; std::memcpy(&p, &x, 4); return p; }
    case DType::Double: { uint64_t p; std::memcpy(&p, &v, 8); return p; }
    case DType::Bool: { uint8_t x = v != 0 ? 1 : 0; uint64_t p; std::memcpy(&p, &x, 1); return p; }
    case DType::BFloat16: { const uint16_t b = host_f32_to_bf16(static_cast<float>(v)); uint64_t p; std::memcpy(&p, &b, 2); return p; }
  }
  throw std::runtime_error("fill: unknown dtype");
}

void copy_into(Tensor &dst, const Tensor &src) {
  if (dst.numel() == 0) return;
  if (dst.dim() > 16) throw std::runtime_error("copy_into: > 16 dims");
  // at::copy_ broadcasts src against dst (TensorIterator's right-aligned
  // rules); a differing shape rides the expand view into the gather kernels.
  Tensor src_view = src;
  if (src.dim() != dst.dim() || [&] {
        for (int64_t d = 0; d < dst.dim(); d++) {
          if (src_view.size(d) != dst.size(d)) return true;
        }
        return false;
      }()) {
    src_view = src;
    while (src_view.dim() < dst.dim()) src_view = src_view.unsqueeze(0);
    for (int64_t d = 0; d < dst.dim(); d++) {
      if (src_view.size(d) != dst.size(d) && src_view.size(d) != 1) {
        throw std::runtime_error("copy_into: shape mismatch");
      }
    }
    src_view = src_view.expand(dst.sizes());
  }
  const bool same_dtype = dst.scalar_type() == src_view.scalar_type();
  // Byte pipes: same dtype, both logically contiguous.
  if (same_dtype && dst.is_contiguous() && src_view.is_contiguous()) {
    memcpy_pipes(dst, src_view);
    return;
  }
  // The CL pair: both sides channels-last laid out (H-narrowed strip windows
  // included - the c10 size-1 dims skip their stride check), so the flat
  // memories are two same-length runs and the copy is a raw D2D pipe on the
  // stream, without memcpy_pipes' sync (the per-strip drains judgment).
  if (same_dtype && dst.is_cuda() && src_view.is_cuda() &&
      dst.storage() != src_view.storage() &&
      ((dst.dim() == 4 && dst.is_contiguous(MemoryFormat::ChannelsLast) &&
        src_view.is_contiguous(MemoryFormat::ChannelsLast)) ||
       (dst.dim() == 5 && dst.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        src_view.is_contiguous(MemoryFormat::ChannelsLast3d)))) {
    cudaMemcpyAsync(dst.data_ptr(), src_view.const_data_ptr(),
                    static_cast<size_t>(dst.numel() * dst.element_size()),
                    cudaMemcpyDeviceToDevice, stream());
    return;
  }
  if (same_dtype) {
    if (dst.is_cuda() && src_view.is_cuda() && dst.device() == src_view.device() &&
        dst.storage() != src_view.storage()) {
      // One direct strided pass: dst[s] = src[s] for every logical position,
      // bitwise the staging dance's bytes without its three extra trips
      // (gather + memcpy + scatter through a contiguous buffer). Same-storage
      // views keep the staging path below - a direct in-place permute would
      // race itself.
      std::vector<int64_t> sb, db, sz;
      for (int64_t d = 0; d < dst.dim(); d++) {
        sb.push_back(src_view.stride(d) * static_cast<int64_t>(src_view.element_size()));
        db.push_back(dst.stride(d) * static_cast<int64_t>(dst.element_size()));
        sz.push_back(dst.size(d));
      }
      draw_create_copy_nd(src_view.const_data_ptr(), pack8(sb), dst.data_ptr(), pack8(db),
                          pack8(sz), static_cast<int>(dst.dim()),
                          static_cast<int>(dst.element_size()), dst.numel(), stream());
      return;
    }
    // Gather into a contiguous staging pair on their own devices, memcpy,
    // scatter into a strided dst view. The gather/scatter are value-neutral
    // byte moves, so this is bitwise the ATen temporaries dance.
    Tensor stage_src = src_view.is_contiguous() ? src_view : empty(src_view.sizes(), src_view.options());
    Tensor stage_dst = dst.is_contiguous() ? dst : empty(dst.sizes(), dst.options());
    if (!src_view.is_contiguous()) gather_contiguous(src_view, stage_src);
    memcpy_pipes(stage_dst, stage_src);
    if (!dst.is_contiguous()) scatter_from_contiguous(stage_dst, dst);
    return;
  }
  if (!dst.is_cuda() && !src_view.is_cuda()) {
    host_copy_loop(src_view, dst);
    return;
  }
  if (dst.is_cuda() && src_view.is_cuda()) {
    // The cast kernel walks both sides' strides (same device, c10::convert).
    std::vector<int64_t> sb, db, sz;
    for (int64_t d = 0; d < dst.dim(); d++) {
      sb.push_back(src_view.stride(d) * static_cast<int64_t>(src_view.element_size()));
      db.push_back(dst.stride(d) * static_cast<int64_t>(dst.element_size()));
      sz.push_back(dst.size(d));
    }
    const int dev = dst.device().index >= 0 ? dst.device().index : 0;
    draw_copy_cast_nd(src_view.const_data_ptr(), sb.data(), dst.data_ptr(), db.data(), sz.data(),
                      static_cast<int>(dst.dim()), static_cast<int>(src_view.element_size()),
                      static_cast<int>(dst.element_size()), dst.numel(),
                      dtype_index(src_view.scalar_type()), dtype_index(dst.scalar_type()), dev,
                      stream());
    return;
  }

  if (!src_view.is_cuda() && dst.is_cuda()) {
    // H2D with cast: ATen casts on the CPU side, then moves the bytes.
    Tensor host_tmp = empty(src_view.sizes(), TensorOptions().dtype_(dst.scalar_type()));
    host_copy_loop(src_view, host_tmp);
    if (dst.is_contiguous()) {
      memcpy_pipes(dst, host_tmp);
    } else {
      Tensor gpu_contig = empty(dst.sizes(), dst.options());
      memcpy_pipes(gpu_contig, host_tmp);
      scatter_from_contiguous(gpu_contig, dst);
    }
    return;
  }

  // D2H with cast: move the bytes, then cast on the host.
  Tensor stage_src =
      src_view.is_contiguous() ? src_view : empty(src_view.sizes(), src_view.options());
  if (!src_view.is_contiguous()) gather_contiguous(src_view, stage_src);
  Tensor host_tmp = empty(src_view.sizes(), TensorOptions().dtype_(src_view.scalar_type()));
  memcpy_pipes(host_tmp, stage_src);
  host_copy_loop(host_tmp, dst);
}

Tensor ew_out_like(const Tensor &x) {
  std::vector<int64_t> strides = dense_non_overlapping(x)
                                     ? std::vector<int64_t>(x.strides().begin(), x.strides().end())
                                     : infer_dense_strides(x.sizes(), x.strides());
  TensorOptions opts;
  opts.dtype_(x.scalar_type()).device_(x.device());
  return empty_strided(x.sizes(), IntArrayRef(strides), opts);
}

Tensor to_copy(const Tensor &x, std::optional<Device> device, std::optional<DType> dtype) {  const Device dev = device.value_or(x.device());
  const DType dt = dtype.value_or(x.scalar_type());
  if (dev == x.device() && dt == x.scalar_type()) return x;
  // Preserve: a dense non-overlapping input keeps its own strides, else
  // infer_dense_strides (the TensorIterator layout propagation).
  std::vector<int64_t> strides =
      dense_non_overlapping(x) ? std::vector<int64_t>(x.strides().begin(), x.strides().end())
                               : infer_dense_strides(x.sizes(), x.strides());
  TensorOptions opts;
  opts.dtype_(dt).device_(dev);
  Tensor out = empty_strided(x.sizes(), IntArrayRef(strides), opts);
  Tensor dst = out;
  copy_into(dst, x);
  return out;
}

Tensor clone_copy(const Tensor &x, std::optional<MemoryFormat> mf) {
  // clone always materializes; the nullopt default is empty_like's Preserve
  // walk (a dense input keeps its own strides - probed: CL tensors, N=1
  // included, clone CL), explicit Contiguous forces the dense layout.
  std::vector<int64_t> strides;
  if (mf.has_value() && *mf == MemoryFormat::Contiguous) {
    strides = contiguous_strides(x.sizes());
  } else if (mf.has_value() && *mf == MemoryFormat::ChannelsLast && (x.dim() == 4 || x.dim() == 5)) {
    // get_channels_last_strides handles both: 4-D takes the CL2d walk, 5-D
    // the CL3d one - empty_like's explicit-CL arm passes the format straight
    // through, so a 5-D contiguous(ChannelsLast) is CL3d-strided.
    if (x.dim() == 4) {
      strides = channels_last_strides(x.sizes());
    } else {
      strides.assign(5, 0);
      strides[1] = 1;
      strides[4] = strides[1] * x.size(1);
      strides[3] = strides[4] * x.size(4);
      strides[2] = strides[3] * x.size(3);
      strides[0] = strides[2] * x.size(2);
    }
  } else if (mf.has_value() && *mf == MemoryFormat::ChannelsLast3d && x.dim() == 5) {
    strides.assign(5, 0);
    strides[1] = 1;
    strides[4] = strides[1] * x.size(1);
    strides[3] = strides[4] * x.size(4);
    strides[2] = strides[3] * x.size(3);
    strides[0] = strides[2] * x.size(2);
  } else if (dense_non_overlapping(x)) {
    strides.assign(x.strides().begin(), x.strides().end());
  } else {
    strides = infer_dense_strides(x.sizes(), x.strides());
  }
  TensorOptions opts;
  opts.dtype_(x.scalar_type()).device_(x.device());
  Tensor out = empty_strided(x.sizes(), IntArrayRef(strides), opts);
  Tensor dst = out;
  copy_into(dst, x);
  return out;
}

void index_put_rows(Tensor &self, const Tensor &idx, const Tensor &src) {
  // A pure byte move per row element, so fp32 (the TE deepstack scatter) and
  // bf16 (the O1 embeds scatter) share the walk.
  if (!self.is_cuda() ||
      (self.scalar_type() != DType::Float && self.scalar_type() != DType::BFloat16) ||
      !self.is_contiguous() || self.dim() != 2 || !idx.is_cuda() || !src.is_contiguous() ||
      src.scalar_type() != self.scalar_type() ||
      src.numel() != idx.numel() * self.size(1)) {
    throw std::runtime_error("index_put_: unsupported form (claimed: fp32/bf16 CUDA [S,H] rows)");
  }
  draw_index_put_rows_eb(self.data_ptr(), idx.const_data_ptr(), src.const_data_ptr(), idx.numel(),
                         self.size(1), static_cast<int>(self.element_size()), stream());
}

Tensor repeat_tile(const Tensor &x, const IntArrayRef &repeats) {
  // at::repeat(repeats): the arguments are per-dim TILE COUNTS, not output
  // sizes - out[i] = size[i] * repeats[i] (leading 1s prepend as needed).
  if (repeats.size() < static_cast<size_t>(x.dim())) {
    throw std::runtime_error("repeat: repeats must be >= tensor rank");
  }
  const int64_t lead = static_cast<int64_t>(repeats.size()) - x.dim();
  std::vector<int64_t> out_sizes(repeats.size(), 0);
  const int64_t n_repeat = static_cast<int64_t>(repeats.size());
  for (int64_t d = 0; d < n_repeat; d++) {
    const int64_t sz = d < lead ? 1 : x.size(d);
    out_sizes[static_cast<size_t>(d)] = sz * repeats[static_cast<size_t>(d)];
  }
  Tensor src = x;
  while (src.dim() < static_cast<int64_t>(out_sizes.size())) src = src.unsqueeze(0);
  // The effective input strides per output dim: ATen's repeat rides the
  // broadcast walk - a dim whose source size equals the output size keeps its
  // stride, a tiled dim reads with stride 0 (the expand rule; expand itself is
  // not usable here because a tiled dim with size > 1 is not an expand).
  const int64_t n_out = static_cast<int64_t>(out_sizes.size());
  std::vector<int64_t> stride_eff(out_sizes.size(), 0);
  for (int64_t d = 0; d < n_out; d++) {
    const int64_t sd = d - lead;
    if (sd >= 0 && src.size(sd) == out_sizes[static_cast<size_t>(d)]) {
      stride_eff[static_cast<size_t>(d)] = src.stride(sd);
    }
  }
  Tensor out = empty(IntArrayRef(out_sizes), x.options());
  const int64_t total = out.numel();
  if (total == 0) return out;
  if (x.is_cpu()) {
    const uint8_t *sp = static_cast<const uint8_t *>(src.const_data_ptr());
    uint8_t *dp = static_cast<uint8_t *>(out.data_ptr());
    const int se = static_cast<int>(x.element_size());
    for (int64_t linear = 0; linear < total; linear++) {
      int64_t so = 0;
      int64_t rest = linear;
      for (int64_t d = static_cast<int64_t>(out_sizes.size()) - 1; d >= 0; d--) {
        const int64_t idx = rest % out_sizes[static_cast<size_t>(d)];
        rest /= out_sizes[static_cast<size_t>(d)];
        so += idx * stride_eff[static_cast<size_t>(d)] * se;
      }
      std::memcpy(dp + linear * se, sp + so, static_cast<size_t>(se));
    }
    return out;
  }
  std::vector<int64_t> sb, db(static_cast<size_t>(out_sizes.size())), szv;
  for (int64_t d = static_cast<int64_t>(out_sizes.size()) - 1; d >= 0; d--) {
    db[static_cast<size_t>(d)] =
        d == static_cast<int64_t>(out_sizes.size()) - 1
            ? static_cast<int64_t>(x.element_size())
            : db[static_cast<size_t>(d + 1)] * out_sizes[static_cast<size_t>(d + 1)];
  }
  for (int64_t d = 0; d < n_out; d++) {
    sb.push_back(stride_eff[static_cast<size_t>(d)] * static_cast<int64_t>(x.element_size()));
    szv.push_back(out_sizes[static_cast<size_t>(d)]);
  }
  CreateArr8 s8 = pack8(sb), d8 = pack8(db), z8 = pack8(szv);
  draw_create_copy_nd(src.const_data_ptr(), s8, out.data_ptr(), d8, z8,
                      static_cast<int>(out_sizes.size()), static_cast<int>(x.element_size()),
                      total, stream());
  return out;
}

void fill_copy(Tensor &x, double v) {
  if (x.numel() == 0) return;
  const uint64_t pattern = fill_pattern(x.scalar_type(), v);
  if (x.is_cpu()) {
    const int e = static_cast<int>(x.element_size());
    uint8_t *p = static_cast<uint8_t *>(x.data_ptr());
    uint8_t bytes[8];
    for (int b = 0; b < e; b++) bytes[b] = static_cast<uint8_t>(pattern >> (8 * b));
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; i++) std::memcpy(p + i * e, bytes, static_cast<size_t>(e));
    return;
  }
  if (pattern_is_zero(x.scalar_type(), pattern)) {
    cudaMemsetAsync(x.data_ptr(), 0, static_cast<size_t>(x.numel() * x.element_size()),
                    stream());
    return;
  }
  draw_create_fill(x.data_ptr(), pattern, static_cast<int>(x.element_size()), x.numel(), stream());
}

void zero_copy(Tensor &x) { fill_copy(x, 0.0); }

namespace {
template <typename T>
T item_read(const Tensor &x) {
  if (x.numel() != 1) throw std::runtime_error("item: one element required");
  if (x.is_cpu()) {
    T v;
    std::memcpy(&v, x.const_data_ptr(), sizeof(T));
    return v;
  }
  T v;
  cudaMemcpyAsync(&v, x.const_data_ptr(), sizeof(T), cudaMemcpyDeviceToHost, stream());
  cudaStreamSynchronize(stream());
  return v;
}
}  // namespace
float host_bf16_to_f32(uint16_t bits) {
  const uint32_t out = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

double item_as_double(const Tensor &x) {
  switch (x.scalar_type()) {
    case DType::Double: return item_read<double>(x);
    case DType::Float: return static_cast<double>(item_read<float>(x));
    case DType::Half: return static_cast<double>(host_f16_to_f32(item_read<uint16_t>(x)));
    case DType::BFloat16: return static_cast<double>(host_bf16_to_f32(item_read<uint16_t>(x)));
    case DType::Long: return static_cast<double>(item_read<int64_t>(x));
    case DType::Int: return static_cast<double>(item_read<int32_t>(x));
    default: throw std::runtime_error("item<double>: unsupported dtype");
  }
}

float item_as_float(const Tensor &x) {
  switch (x.scalar_type()) {
    case DType::Float: return item_read<float>(x);
    case DType::Half: return host_f16_to_f32(item_read<uint16_t>(x));
    case DType::BFloat16: return host_bf16_to_f32(item_read<uint16_t>(x));
    case DType::Double: return static_cast<float>(item_read<double>(x));
    default: throw std::runtime_error("item<float>: unsupported dtype");
  }
}

int64_t item_as_int64(const Tensor &x) {
  switch (x.scalar_type()) {
    case DType::Long: return item_read<int64_t>(x);
    case DType::Int: return static_cast<int64_t>(item_read<int32_t>(x));
    case DType::Bool: return item_read<uint8_t>(x) != 0 ? 1 : 0;
    case DType::Byte: return static_cast<int64_t>(item_read<uint8_t>(x));
    case DType::Char: return static_cast<int64_t>(item_read<int8_t>(x));
    default: throw std::runtime_error("item<int64_t>: unsupported dtype");
  }
}

}  // namespace draw
