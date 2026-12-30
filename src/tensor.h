// The draw.cpp fat Tensor: the platform-agnostic tensor API (draw_core's only
// visible face). A value type over a ref-counted Storage (platform handle +
// single c10-vendored pool), shape/strides/dtype, with the view algebra as pure
// host math and every data op dispatched through the backend vtable the storage
// carries. CUDABackend (backend_cuda.cpp) is an implementation detail behind
// TensorBackend - production call sites never see CUDA, ATen or the family
// headers; future Vulkan/MLX targets implement the same vtable with zero
// draw_core changes.
//
// View-algebra semantics mirror ATen (TensorShape.cpp): view/reshape/viewability,
// slice/select/narrow clamping, expand stride-0 rules, chunk splitting, the
// diagonal stride merge, movedim's permutation - each pinned by unit tests in
// tests/test_tensor.cpp against the reference behavior. Data ops forward to the
// backend, whose CUDA implementation thin-wraps the migrated direct-connection
// families (lt/elt/norm/conv/create/upsample/pool/rng/sdpa) and, for the ops
// not yet migrated, the exact ATen call (the closing rounds swap those arms for
// own kernels and delete the ATen link).
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace draw {

// ---------------------------------------------------------------------------
// DType / Device / TensorOptions / MemoryFormat
// ---------------------------------------------------------------------------

enum class DType : uint8_t {
  Byte,
  Char,
  Int,
  Long,
  Half,
  Float,
  Double,
  Bool,
  BFloat16,
};

// ATen-mirrored spellings so converted call sites keep their shape.
inline constexpr DType kByte = DType::Byte;
inline constexpr DType kChar = DType::Char;
inline constexpr DType kInt = DType::Int;
inline constexpr DType kLong = DType::Long;
inline constexpr DType kHalf = DType::Half;
inline constexpr DType kFloat = DType::Float;
inline constexpr DType kDouble = DType::Double;
inline constexpr DType kBool = DType::Bool;
inline constexpr DType kBFloat16 = DType::BFloat16;

size_t element_size(DType t);

enum class DeviceType : uint8_t { CPU, CUDA };
inline constexpr DeviceType kCPUType = DeviceType::CPU;
inline constexpr DeviceType kCUDAType = DeviceType::CUDA;

struct Device {
  DeviceType type = DeviceType::CPU;
  int index = -1;  // -1 = the default ordinal of `type`

  constexpr Device() = default;
  constexpr Device(DeviceType t, int i = -1) : type(t), index(i) {}
  bool is_cuda() const { return type == DeviceType::CUDA; }
  bool is_cpu() const { return type == DeviceType::CPU; }
  bool operator==(const Device &o) const {
    return type == o.type && (index == o.index || index < 0 || o.index < 0);
  }
  bool operator!=(const Device &o) const { return !(*this == o); }
};
inline constexpr Device kCPU = Device(DeviceType::CPU, -1);
inline constexpr Device kCUDA = Device(DeviceType::CUDA, -1);

enum class MemoryFormat : uint8_t { Contiguous, ChannelsLast, ChannelsLast3d };

struct TensorOptions {
  DType dtype = DType::Float;
  Device device;

  TensorOptions &dtype_(DType d) {
    dtype = d;
    return *this;
  }
  TensorOptions &device_(Device d) {
    device = d;
    return *this;
  }
};

/** A borrowed int64 span: the shape/stride argument type, implicit from
 *  std::vector<int64_t> and braced lists (the ATen IntArrayRef role). */
class IntArrayRef {
 public:
  IntArrayRef(const int64_t *d, size_t n) : data_(d), n_(n) {}
  IntArrayRef(const std::vector<int64_t> &v) : data_(v.data()), n_(v.size()) {}
  template <size_t N>
  IntArrayRef(const int64_t (&a)[N]) : data_(a), n_(N) {}
  template <typename... Args>
    requires(std::is_convertible_v<Args, int64_t> && ...)  // NOLINT(modernize-use-constraints)
  IntArrayRef(Args... args) {
    auto arr = std::make_shared<std::vector<int64_t>>(
        std::initializer_list<int64_t>{static_cast<int64_t>(args)...});
    store_ = std::move(arr);
    data_ = std::static_pointer_cast<std::vector<int64_t>>(store_)->data();
    n_ = std::static_pointer_cast<std::vector<int64_t>>(store_)->size();
  }
  const int64_t *data() const { return data_; }
  size_t size() const { return n_; }
  bool empty() const { return n_ == 0; }
  int64_t operator[](size_t i) const { return data_[i]; }
  const int64_t *begin() const { return data_; }
  const int64_t *end() const { return data_ + n_; }  // NOLINT(modernize-return-braced-init-list)
  std::vector<int64_t> vec() const { return {data_, data_ + n_}; }
  bool operator==(const IntArrayRef &o) const {
    if (n_ != o.n_) return false;
    for (size_t i = 0; i < n_; i++) {
      if (data_[i] != o.data_[i]) return false;
    }
    return true;
  }
  bool operator!=(const IntArrayRef &o) const { return !(*this == o); }

 private:
  std::shared_ptr<void> store_;  // keeps braced-list storage alive
  const int64_t *data_ = nullptr;
  size_t n_ = 0;
};

// ---------------------------------------------------------------------------
// Backend interface (the vtable Tensor dispatches data ops through) and Storage
// ---------------------------------------------------------------------------

class Tensor;
class TensorBackend {
 public:
  virtual ~TensorBackend() = default;

  // Creation.
  virtual Tensor empty(const IntArrayRef& sizes, DType dtype, Device device,
                       std::optional<MemoryFormat> mf) = 0;
  virtual Tensor empty_strided(const IntArrayRef& sizes, const IntArrayRef& strides, DType dtype,
                               Device device) = 0;
  // Elementwise copy respecting both strides; same-shape same-dtype in this
  // build's call sites (the dtype-cast form rides cast()).
  virtual void copy_(Tensor &dst, const Tensor &src) = 0;
  virtual void fill_(Tensor &self, double v) = 0;
  virtual void zero_(Tensor &self) = 0;
  // Cast and/or move; at least one of the two must differ from `self`.
  virtual Tensor to(const Tensor &x, std::optional<Device> device,
                    std::optional<DType> dtype) = 0;
  virtual Tensor clone(const Tensor &x, std::optional<MemoryFormat> mf) = 0;
  virtual double item_double(const Tensor &x) = 0;
  virtual int64_t item_int64(const Tensor &x) = 0;
  virtual float item_float(const Tensor &x) = 0;

  // Elementwise.
  virtual Tensor silu(const Tensor &x) = 0;
  virtual Tensor silu_mul(const Tensor &gate, const Tensor &up) = 0;
  virtual Tensor gelu_erf(const Tensor &x) = 0;
  virtual Tensor gelu_tanh(const Tensor &x) = 0;
  virtual Tensor tanh(const Tensor &x) = 0;
  virtual Tensor cos(const Tensor &x) = 0;
  virtual Tensor sin(const Tensor &x) = 0;
  virtual Tensor exp(const Tensor &x) = 0;
  virtual Tensor sqrt(const Tensor &x) = 0;
  virtual Tensor rsqrt(const Tensor &x) = 0;
  virtual Tensor abs(const Tensor &x) = 0;
  virtual Tensor neg(const Tensor &x) = 0;
  virtual Tensor round(const Tensor &x) = 0;
  virtual Tensor floor(const Tensor &x) = 0;
  virtual Tensor pow_tt(const Tensor &base, const Tensor &exp) = 0;
  virtual Tensor pow_st(double base, const Tensor &exp) = 0;
  virtual Tensor add(const Tensor &a, const Tensor &b) = 0;
  virtual Tensor add_s(const Tensor &a, double b) = 0;
  virtual Tensor sub(const Tensor &a, const Tensor &b) = 0;
  virtual Tensor sub_s(const Tensor &a, double b) = 0;
  virtual Tensor rsub_s(const Tensor &a, double b) = 0;  // b - a
  virtual Tensor mul(const Tensor &a, const Tensor &b) = 0;
  virtual Tensor mul_s(const Tensor &a, double b) = 0;
  virtual Tensor div(const Tensor &a, const Tensor &b) = 0;
  virtual Tensor div_s(const Tensor &a, double b) = 0;
  virtual Tensor rdiv_s(const Tensor &a, double b) = 0;  // b / a
  virtual Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2) = 0;
  virtual Tensor clamp(const Tensor &x, std::optional<double> lo, std::optional<double> hi) = 0;
  virtual Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi) = 0;
  virtual Tensor clamp_min(const Tensor &x, double lo) = 0;
  virtual Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b) = 0;
  virtual Tensor eq_s(const Tensor &x, double v) = 0;

  // In-place (write through the view's storage).
  virtual void add_(Tensor &self, const Tensor &other) = 0;
  virtual void add_s_(Tensor &self, double v) = 0;
  virtual void mul_s_(Tensor &self, double v) = 0;
  virtual void div_s_(Tensor &self, double v) = 0;
  virtual void div_t_(Tensor &self, const Tensor &v) = 0;
  virtual void round_(Tensor &self) = 0;
  virtual void clamp_s_(Tensor &self, double lo, double hi) = 0;
  virtual void addcmul_(Tensor &self, const Tensor &t1, const Tensor &t2) = 0;
  virtual void index_add_(Tensor &self, int64_t dim, const Tensor &idx, const Tensor &src) = 0;

  // Reductions.
  virtual Tensor sum(const Tensor &x) = 0;
  virtual Tensor argmin(const Tensor &x) = 0;
  virtual Tensor norm_l2(const Tensor &x, int64_t dim, bool keepdim) = 0;
  virtual Tensor std(const Tensor &x) = 0;
  virtual std::pair<Tensor, Tensor> aminmax(const Tensor &x, int64_t dim, bool keepdim) = 0;
  virtual std::pair<Tensor, Tensor> var_mean(const Tensor &x, const IntArrayRef& dims, bool unbiased,
                                             bool keepdim) = 0;

  // Creation-family ops.
  virtual Tensor cat(const std::vector<Tensor> &tensors, int64_t dim) = 0;
  virtual Tensor stack(const std::vector<Tensor> &tensors, int64_t dim) = 0;
  virtual Tensor arange(double start, double end, double step, std::optional<double> end_only,
                        DType dtype, Device device) = 0;
  virtual Tensor linspace(const Tensor &start, const Tensor &end, int64_t steps, DType dtype,
                          Device device) = 0;
  virtual Tensor linspace_ss(double start, double end, int64_t steps, DType dtype,
                             Device device) = 0;
  virtual Tensor full(const IntArrayRef& sizes, double v, DType dtype, Device device) = 0;
  virtual Tensor tril(const Tensor &x, int64_t diag) = 0;
  virtual Tensor triu(const Tensor &x, int64_t diag) = 0;
  virtual Tensor index_select(const Tensor &x, int64_t dim, const Tensor &idx) = 0;
  virtual Tensor embedding(const Tensor &weight, const Tensor &idx) = 0;
  virtual Tensor constant_pad_nd(const Tensor &x, const IntArrayRef& pad, double v) = 0;
  virtual Tensor nonzero(const Tensor &x) = 0;
  virtual Tensor kron(const Tensor &a, const Tensor &b) = 0;
  virtual Tensor repeat_interleave(const Tensor &x, int64_t repeats, int64_t dim) = 0;
  virtual Tensor repeat(const Tensor &x, const IntArrayRef& sizes) = 0;

  // GEMM family.
  virtual Tensor linear(const Tensor &x, const Tensor &w, const Tensor &bias) = 0;
  virtual Tensor matmul(const Tensor &a, const Tensor &b) = 0;

  // SDPA family (the wrapper owns the comfy.ops branch and the claim gate).
  virtual Tensor sdpa_flash(const Tensor &q, const Tensor &k, const Tensor &v, double dropout_p,
                            bool is_causal, std::optional<double> scale, bool enable_gqa) = 0;
  virtual Tensor sdpa_memeff(const Tensor &q, const Tensor &k, const Tensor &v,
                             const Tensor &attn_mask, bool has_mask, double dropout_p,
                             bool is_causal, std::optional<double> scale, bool enable_gqa) = 0;
  virtual Tensor sdpa_cudnn(const Tensor &q, const Tensor &k, const Tensor &v,
                            const Tensor &attn_mask, bool has_mask, double dropout_p,
                            bool is_causal, std::optional<double> scale, bool enable_gqa) = 0;
  virtual bool kitchen_available() = 0;
  virtual Tensor kitchen_int8_attention(const Tensor &q, const Tensor &k, const Tensor &v,
                                        std::optional<double> scale) = 0;

  // Norm family.
  virtual Tensor rms_norm(const Tensor &x, const IntArrayRef& shape, const Tensor &weight,
                          double eps) = 0;
  virtual Tensor layer_norm(const Tensor &x, const IntArrayRef& shape, const Tensor &weight,
                            const Tensor &bias, double eps) = 0;
  virtual Tensor group_norm(const Tensor &x, int64_t groups, const Tensor &weight,
                            const Tensor &bias, double eps) = 0;
  virtual Tensor batch_norm_eval(const Tensor &x, const Tensor &mean, const Tensor &var,
                                 double eps) = 0;

  // Conv family.
  virtual Tensor conv2d(const Tensor &x, const Tensor &w, const Tensor &bias, bool has_bias,
                        const IntArrayRef& stride, const IntArrayRef& padding, const IntArrayRef& dilation,
                        int64_t groups) = 0;
  virtual Tensor conv3d(const Tensor &x, const Tensor &w, const Tensor &bias, bool has_bias,
                        const IntArrayRef& stride, const IntArrayRef& padding, const IntArrayRef& dilation,
                        int64_t groups) = 0;

  // Upsample / pool family.
  virtual Tensor up_nearest_exact2d(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor up_nearest2d(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor up_bilinear2d(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor up_bicubic2d_identity(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor up_lanczos2d_aa(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor pool_adaptive_avg2d(const Tensor &x, const IntArrayRef& out_size) = 0;
  virtual Tensor pool_avg2d(const Tensor &x, const IntArrayRef& kernel, const IntArrayRef& stride) = 0;

  // RNG family (generator state rides the backend until the closing round
  // swaps ATen's generators for own MT19937/Philox state).
  virtual void manual_seed(uint64_t seed) = 0;
  virtual Tensor randn_cpu(const IntArrayRef& shape) = 0;
  virtual Tensor randn_cuda(const IntArrayRef& shape, void *generator, Device device) = 0;
  virtual void *make_cuda_generator(int device_index) = 0;
  virtual void seed_generator(void *generator, uint64_t seed) = 0;

  // Fused-kernel hosts - the DiT hot-path functions with own raw-ptr kernels;
  // kept behind the vtable so callers stay platform-agnostic. (The pure
  // host compositions - timestep_embedding, rope_pos - live in tensor.cpp.)
  virtual std::pair<Tensor, Tensor> rms_rope(const Tensor &q, const Tensor &k,
                                             const Tensor &pe, const Tensor &q_scale,
                                             const Tensor &k_scale, double eps) = 0;
  virtual Tensor adaln(const Tensor &x, const Tensor &scale, const Tensor &shift,
                       double eps) = 0;

  // Streams: the opaque current-stream handle (CUDA stream) the storage fence
  // protocol records against.
  virtual void *current_stream() = 0;
  virtual void record_stream(const Tensor &x, void *stream) = 0;
  virtual void empty_cache() = 0;
};

/** The process backend, created by backend_cuda.cpp on first use (draw_core
 *  never sees the concrete type; there is no second backend in this build). */
TensorBackend &tb();

/** Storage: the platform handle (a pool block, an mmap span or an allocation)
 *  plus the backend the owning tensors dispatch through. */
struct StorageImpl {
  void *data = nullptr;
  int64_t nbytes = 0;
  Device device;
  // Opaque backend stream the block was born on (nullptr = CPU / none).
  void *alloc_stream = nullptr;
  TensorBackend *backend = nullptr;
  // The deleter side of the handle (pool DataPtr, mmap Mapping, borrowed ATen
  // tensor...). Destruction returns the bytes wherever they belong.
  std::shared_ptr<void> handle;
  // Set by record_stream: release-time fence accounting for the stats surface.
  bool foreign_stream_recorded = false;
  ~StorageImpl();  // frees the CPU malloc bytes; the handle's deleter does CUDA
};
using Storage = std::shared_ptr<StorageImpl>;

// ---------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------

class Tensor {
 public:
  Tensor() = default;
  Tensor(const Tensor &) = default;
  Tensor(Tensor &&) = default;
  // ATen TensorBody.h's ref-qualified pair: an lvalue assignment rebinds the
  // handle; an rvalue assignment (a temporary view - `out.slice(...) = v`)
  // writes through the view via copy_, the idiom the model files use for
  // their in-place row splices.
  Tensor &operator=(const Tensor &) & = default;
  Tensor &operator=(Tensor &&) & = default;
  // The lvalue rebinds are default (self-assignment is the trivial rebinding
  // ATen does too); the rvalue write-throughs replicate ATen TensorBody.h's
  // unqualified copy_ calls - NOLINTs cover the self-assign/throw lint rules
  // that ATen's own operators carry.
  Tensor &operator=(const Tensor &rhs) && {  // NOLINT(bugprone-unhandled-self-assignment,bugprone-exception-escape,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    copy_(rhs);  // NOLINT(bugprone-unhandled-self-assignment,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,hicpp-avoid-c-arrays)
    return *this;
  }
  Tensor &operator=(Tensor &&rhs) && noexcept {  // NOLINT(bugprone-unhandled-self-assignment,bugprone-exception-escape,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    copy_(rhs);  // NOLINT(bugprone-unhandled-self-assignment,cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays,hicpp-avoid-c-arrays)
    return *this;
  }

  // -- metadata -------------------------------------------------------------
  bool defined() const { return storage_ != nullptr; }
  DType scalar_type() const { return dtype_; }
  DType dtype() const { return dtype_; }
  Device device() const { return defined() ? storage_->device : Device(); }
  // BY VALUE: each call wraps this tensor's own shape/stride vectors; a const&
  // here would dangle (the sweep that introduced it hung the suite).
  // IntArrayRef(sizes_) wraps the live vector (no copy); clang-tidy's
  // return-braced-init-list spell reads as a scalar braced init on IntArrayRef and
  // misfires, hence the explicit constructor spelling.
  IntArrayRef sizes() const {
    return IntArrayRef(sizes_);  // NOLINT(modernize-return-braced-init-list)
  }
  IntArrayRef strides() const {
    return IntArrayRef(strides_);  // NOLINT(modernize-return-braced-init-list)
  }
  int64_t size(int64_t d) const {
    const int64_t n = static_cast<int64_t>(sizes_.size());
    const int64_t dd = d < 0 ? d + n : d;
    if (dd < 0 || dd >= n) throw std::runtime_error("Tensor::size: dimension out of range");
    return sizes_[static_cast<size_t>(dd)];
  }
  int64_t stride(int64_t d) const {
    const int64_t n = static_cast<int64_t>(strides_.size());
    const int64_t dd = d < 0 ? d + n : d;
    if (dd < 0 || dd >= n) throw std::runtime_error("Tensor::stride: dimension out of range");
    return strides_[static_cast<size_t>(dd)];
  }
  int64_t dim() const { return static_cast<int64_t>(sizes_.size()); }
  int64_t numel() const {
    int64_t n = 1;
    for (const int64_t s : sizes_) n *= s;
    return n;
  }
  size_t element_size() const { return draw::element_size(dtype_); }
  TensorOptions options() const { return TensorOptions().dtype_(dtype_).device_(device()); }
  bool is_cuda() const { return device().is_cuda(); }
  bool is_cpu() const { return device().is_cpu(); }
  bool is_floating_point() const {
    return dtype_ == DType::Half || dtype_ == DType::Float || dtype_ == DType::Double ||
           dtype_ == DType::BFloat16;
  }
  void *data_ptr() const {
    if (!defined()) return nullptr;
    return static_cast<char *>(storage_->data) + offset_ * static_cast<int64_t>(element_size());
  }
  int64_t storage_offset() const { return offset_; }
  const void *const_data_ptr() const { return data_ptr(); }
  template <typename T>
  T *data_ptr() const {
    return reinterpret_cast<T *>(data_ptr());
  }
  template <typename T>
  const T *const_data_ptr() const {
    return reinterpret_cast<const T *>(data_ptr());
  }
  const Storage &storage() const { return storage_; }

  // -- view algebra (pure host math, zero dispatch) -------------------------
  /** at::view: throws with ATen's message when the strides cannot express it. */
  Tensor view(const IntArrayRef &sizes) const;
  /** at::reshape: view when possible, else materialize contiguous + view. */
  Tensor reshape(const IntArrayRef &sizes) const;
  Tensor transpose(int64_t d1, int64_t d2) const;
  Tensor t() const { return transpose(0, 1); }
  Tensor permute(const IntArrayRef &dims) const;
  Tensor permute(std::initializer_list<int64_t> dims) const {
    return permute(IntArrayRef(dims));
  }
  Tensor narrow(int64_t d, int64_t start, int64_t length) const;
  Tensor slice(int64_t d = 0, std::optional<int64_t> start = std::nullopt,
               std::optional<int64_t> end = std::nullopt, int64_t step = 1) const;
  Tensor select(int64_t d, int64_t index) const;
  Tensor operator[](int64_t index) const { return select(0, index); }
  Tensor unsqueeze(int64_t d) const;
  Tensor squeeze(int64_t d) const;
  Tensor squeeze() const;
  Tensor flatten(int64_t start = 0, int64_t end = -1) const;
  Tensor unflatten(int64_t d, const IntArrayRef &sizes) const;
  Tensor expand(const IntArrayRef &sizes) const;
  Tensor expand(std::initializer_list<int64_t> sizes) const {
    return expand(IntArrayRef(sizes));
  }
  Tensor movedim(int64_t src, int64_t dst) const;
  Tensor diagonal(int64_t offset = 0, int64_t dim1 = 0, int64_t dim2 = 1) const;
  /** at::chunk: views splitting `dim` into `chunks` (short tail when uneven). */
  std::vector<Tensor> chunk(int64_t chunks, int64_t dim = 0) const;
  /** at::contiguous: a view when the layout already matches, else a copy. */
  Tensor contiguous(std::optional<MemoryFormat> mf = std::nullopt) const;
  bool is_contiguous(std::optional<MemoryFormat> mf = std::nullopt) const;

  // -- data ops (dispatch to the backend) -----------------------------------
  Tensor to(Device device) const { return be().to(*this, device, std::nullopt); }
  Tensor to(DType dtype) const { return be().to(*this, std::nullopt, dtype); }
  Tensor to(Device device, DType dtype) const { return be().to(*this, device, dtype); }
  Tensor to(const TensorOptions &opts) const { return be().to(*this, opts.device, opts.dtype); }
  Tensor to(const Tensor &other) const { return to(other.options()); }
  Tensor cpu() const { return to(Device(DeviceType::CPU)); }
  Tensor clone(std::optional<MemoryFormat> mf = std::nullopt) const {
    return be().clone(*this, mf);
  }

  void copy_(const Tensor &src) const {
    Tensor &self = const_cast<Tensor &>(*this);
    be().copy_(self, src);
  }
  void fill_(double v) const {
    Tensor &self = const_cast<Tensor &>(*this);
    be().fill_(self, v);
  }
  void zero_() const {
    Tensor &self = const_cast<Tensor &>(*this);
    be().zero_(self);
  }

  template <typename T>
  T item() const;

  Tensor silu() const { return be().silu(*this); }
  Tensor gelu_erf() const { return be().gelu_erf(*this); }
  Tensor gelu_tanh() const { return be().gelu_tanh(*this); }
  Tensor tanh() const { return be().tanh(*this); }
  Tensor cos() const { return be().cos(*this); }
  Tensor sin() const { return be().sin(*this); }
  Tensor exp() const { return be().exp(*this); }
  Tensor sqrt() const { return be().sqrt(*this); }
  Tensor rsqrt() const { return be().rsqrt(*this); }
  Tensor abs() const { return be().abs(*this); }
  Tensor neg() const { return be().neg(*this); }
  Tensor round() const { return be().round(*this); }
  Tensor floor() const { return be().floor(*this); }
  Tensor sum() const { return be().sum(*this); }
  Tensor argmin() const { return be().argmin(*this); }
  Tensor std() const { return be().std(*this); }
  Tensor norm(int64_t dim, bool keepdim) const { return be().norm_l2(*this, dim, keepdim); }
  std::pair<Tensor, Tensor> aminmax(int64_t dim, bool keepdim) const {
    return be().aminmax(*this, dim, keepdim);
  }

  Tensor add(const Tensor &o) const { return be().add(*this, o); }
  Tensor add(double v) const { return be().add_s(*this, v); }
  Tensor sub(const Tensor &o) const { return be().sub(*this, o); }
  Tensor sub(double v) const { return be().sub_s(*this, v); }
  Tensor mul(const Tensor &o) const { return be().mul(*this, o); }
  Tensor mul(double v) const { return be().mul_s(*this, v); }
  Tensor div(const Tensor &o) const { return be().div(*this, o); }
  Tensor div(double v) const { return be().div_s(*this, v); }
  Tensor clamp(std::optional<double> lo, std::optional<double> hi) const {
    return be().clamp(*this, lo, hi);
  }
  Tensor clamp(double lo, double hi) const { return be().clamp(*this, lo, hi); }
  Tensor clamp_min(double lo) const { return be().clamp_min(*this, lo); }
  Tensor clamp_max(double hi) const { return be().clamp(*this, std::nullopt, hi); }
  Tensor eq(double v) const { return be().eq_s(*this, v); }
  Tensor operator==(double v) const { return eq(v); }
  Tensor operator+(const Tensor &o) const { return add(o); }
  Tensor operator+(double v) const { return add(v); }
  Tensor operator-(const Tensor &o) const { return sub(o); }
  Tensor operator-(double v) const { return sub(v); }
  Tensor operator*(const Tensor &o) const { return mul(o); }
  Tensor operator*(double v) const { return mul(v); }
  Tensor operator/(const Tensor &o) const { return div(o); }
  Tensor operator/(double v) const { return div(v); }
  friend Tensor operator-(double v, const Tensor &t) { return tb().rsub_s(t, v); }
  friend Tensor operator/(double v, const Tensor &t) { return tb().rdiv_s(t, v); }
  friend Tensor operator*(double v, const Tensor &t) { return t * v; }
  Tensor operator-() const { return neg(); }

  Tensor &add_(const Tensor &o) {
    be().add_(*this, o);
    return *this;
  }
  Tensor &add_(double v) {
    be().add_s_(*this, v);
    return *this;
  }
  Tensor &mul_(double v) {
    be().mul_s_(*this, v);
    return *this;
  }
  Tensor &div_(double v) {
    be().div_s_(*this, v);
    return *this;
  }
  Tensor &div_(const Tensor &v) {
    be().div_t_(*this, v);
    return *this;
  }
  Tensor &round_() {
    be().round_(*this);
    return *this;
  }
  Tensor &clamp_(double lo, double hi) {
    be().clamp_s_(*this, lo, hi);
    return *this;
  }
  Tensor &addcmul_(const Tensor &t1, const Tensor &t2) {
    be().addcmul_(*this, t1, t2);
    return *this;
  }
  Tensor &index_add_(int64_t dim, const Tensor &idx, const Tensor &src) {
    be().index_add_(*this, dim, idx, src);
    return *this;
  }

  // -- internals ------------------------------------------------------------
  /** The dispatch target: the storage's backend (every created storage carries
   *  the process backend; the field exists so a future multi-backend world can
   *  split without touching call sites). */
  TensorBackend &be() const {
    if (!defined()) throw std::runtime_error("Tensor op on undefined tensor");
    return storage_->backend ? *storage_->backend : tb();
  }

  static Tensor make(Storage storage, std::vector<int64_t> sizes,
                     std::vector<int64_t> strides, DType dtype, int64_t offset = 0) {
    Tensor t;
    t.storage_ = std::move(storage);
    t.sizes_ = std::move(sizes);
    t.strides_ = std::move(strides);
    t.dtype_ = dtype;
    t.offset_ = offset;
    return t;
  }

 private:
  Storage storage_;
  std::vector<int64_t> sizes_;
  std::vector<int64_t> strides_;
  DType dtype_ = DType::Float;
  // Element offset into the storage - the ATen storage_offset role. Every
  // non-zero-start view (slice/select/narrow chains) carries it; dropping it
  // would silently re-index from the storage start (wrong values + OOB writes).
  int64_t offset_ = 0;
};

template <>
double Tensor::item<double>() const;
template <>
int64_t Tensor::item<int64_t>() const;
template <>
float Tensor::item<float>() const;
template <>
bool Tensor::item<bool>() const;
template <>
int32_t Tensor::item<int32_t>() const;
template <>
int8_t Tensor::item<int8_t>() const;

// ---------------------------------------------------------------------------
// Free-function op surface (the ATen call spellings the converted call sites use)
// ---------------------------------------------------------------------------

// Creation.
Tensor empty(const IntArrayRef& sizes, const TensorOptions &opts = {},
             std::optional<MemoryFormat> mf = std::nullopt);
Tensor empty_strided(const IntArrayRef& sizes, const IntArrayRef& strides, const TensorOptions &opts = {});
Tensor empty_like(const Tensor &x, std::optional<MemoryFormat> mf = std::nullopt);
Tensor zeros(const IntArrayRef& sizes, const TensorOptions &opts = {});
Tensor ones(const IntArrayRef& sizes, const TensorOptions &opts = {});
Tensor full(const IntArrayRef& sizes, double v, const TensorOptions &opts = {});
Tensor zeros_like(const Tensor &x);
Tensor ones_like(const Tensor &x);
Tensor full_like(const Tensor &x, double v);
inline Tensor arange(int64_t end, const TensorOptions &opts = {}) {
  return tb().arange(0.0, static_cast<double>(end), 1.0, std::nullopt, opts.dtype, opts.device);
}
inline Tensor arange(int64_t start, int64_t end, const TensorOptions &opts = {}) {
  return tb().arange(static_cast<double>(start), static_cast<double>(end), 1.0, std::nullopt,
                     opts.dtype, opts.device);
}
inline Tensor arange(int64_t start, int64_t end, int64_t step, const TensorOptions &opts = {}) {
  return tb().arange(static_cast<double>(start), static_cast<double>(end),
                     static_cast<double>(step), std::nullopt, opts.dtype, opts.device);
}
inline Tensor linspace(double start, double end, int64_t steps, const TensorOptions &opts = {}) {
  return tb().linspace_ss(start, end, steps, opts.dtype, opts.device);
}
inline Tensor linspace(const Tensor &start, const Tensor &end, int64_t steps,
                       const TensorOptions &opts = {}) {
  return tb().linspace(start, end, steps, opts.dtype, opts.device);
}
inline Tensor full_like(const Tensor &x, double v, const TensorOptions &opts) {
  TensorOptions o = opts;
  if (o.device == Device()) o.device = x.device();
  return full(x.sizes(), v, o);
}
inline Tensor scalar_tensor(double v, const TensorOptions &opts = {}) {
  return full({}, v, opts);
}
Tensor tensor(std::vector<int32_t> v, const TensorOptions &opts = {});
Tensor tensor(std::vector<int64_t> v, const TensorOptions &opts = {});
Tensor tensor(std::vector<float> v, const TensorOptions &opts = {});
Tensor tensor(std::vector<double> v, const TensorOptions &opts = {});
inline Tensor tensor(std::initializer_list<int64_t> v, const TensorOptions &opts = {}) {
  return tensor(std::vector<int64_t>(v), opts);
}
inline Tensor tensor(std::initializer_list<float> v, const TensorOptions &opts = {}) {
  return tensor(std::vector<float>(v), opts);
}
inline Tensor tensor(std::initializer_list<double> v, const TensorOptions &opts = {}) {
  return tensor(std::vector<double>(v), opts);
}
inline Tensor tensor(std::initializer_list<int32_t> v, const TensorOptions &opts = {}) {
  return tensor(std::vector<int32_t>(v), opts);
}

// Layout-family ops.
Tensor cat(const std::vector<Tensor> &tensors, int64_t dim = 0);
Tensor stack(const std::vector<Tensor> &tensors, int64_t dim = 0);
Tensor index_select(const Tensor &x, int64_t dim, const Tensor &idx);
Tensor embedding(const Tensor &weight, const Tensor &idx);
Tensor constant_pad_nd(const Tensor &x, const IntArrayRef& pad, double v = 0.0);
Tensor nonzero(const Tensor &x);
Tensor kron(const Tensor &a, const Tensor &b);
Tensor tril(const Tensor &x, int64_t diag = 0);
Tensor triu(const Tensor &x, int64_t diag = 0);
Tensor repeat_interleave(const Tensor &x, int64_t repeats, int64_t dim);

// Elementwise.
Tensor silu(const Tensor &x);
Tensor silu_mul(const Tensor &gate, const Tensor &up);
Tensor gelu(const Tensor &x);                 // the erf form (ATen default)
Tensor gelu(const Tensor &x, const char *approximate);  // "tanh"
Tensor tanh(const Tensor &x);
Tensor cos(const Tensor &x);
Tensor sin(const Tensor &x);
Tensor exp(const Tensor &x);
Tensor sqrt(const Tensor &x);
Tensor rsqrt(const Tensor &x);
Tensor abs(const Tensor &x);
Tensor round(const Tensor &x);
Tensor floor(const Tensor &x);
Tensor pow(const Tensor &base, const Tensor &exponent);
Tensor pow(double base, const Tensor &exponent);
Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2);
Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b);
Tensor clamp_min(const Tensor &x, double lo);
inline Tensor add(const Tensor &a, const Tensor &b) { return a.add(b); }
inline Tensor add(const Tensor &a, double b) { return a.add(b); }
inline Tensor sub(const Tensor &a, const Tensor &b) { return a.sub(b); }
inline Tensor mul(const Tensor &a, const Tensor &b) { return a.mul(b); }
inline Tensor mul(const Tensor &a, double b) { return a.mul(b); }
inline Tensor div(const Tensor &a, const Tensor &b) { return a.div(b); }
inline Tensor rsub(const Tensor &a, double b) { return tb().rsub_s(a, b); }
inline Tensor add_s(const Tensor &a, double b) { return a.add(b); }
inline Tensor mul_s(const Tensor &a, double b) { return a.mul(b); }
inline Tensor div_s(const Tensor &a, double b) { return a.div(b); }
inline Tensor clamp_t(const Tensor &x, const Tensor &lo, const Tensor &hi) {
  return x.be().clamp_t(x, lo, hi);
}


// Reductions.
inline Tensor sum(const Tensor &x) { return x.sum(); }
inline Tensor argmin(const Tensor &x) { return x.argmin(); }
inline Tensor norm(const Tensor &x, int64_t dim, bool keepdim) { return x.norm(dim, keepdim); }
inline Tensor std(const Tensor &x) { return x.std(); }
inline std::pair<Tensor, Tensor> aminmax(const Tensor &x, int64_t dim, bool keepdim) {
  return x.aminmax(dim, keepdim);
}
std::pair<Tensor, Tensor> var_mean(const Tensor &x, const IntArrayRef& dims, bool unbiased,
                                   bool keepdim);

// GEMM.
Tensor linear(const Tensor &x, const Tensor &w, const Tensor &bias = Tensor());
Tensor matmul(const Tensor &a, const Tensor &b);

// SDPA (the wrappers inside the backend own the claim gates and the comfy.ops
// branch - callers pick the backend the reference census picks per segment).
inline Tensor sdpa_flash(const Tensor &q, const Tensor &k, const Tensor &v, double dropout_p,
                         bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return tb().sdpa_flash(q, k, v, dropout_p, is_causal, scale, enable_gqa);
}
inline Tensor sdpa_memeff(const Tensor &q, const Tensor &k, const Tensor &v,
                          const std::optional<Tensor> &attn_mask, double dropout_p,
                          bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return tb().sdpa_memeff(q, k, v, attn_mask.value_or(Tensor()), attn_mask.has_value(),
                          dropout_p, is_causal, scale, enable_gqa);
}
inline Tensor sdpa_cudnn(const Tensor &q, const Tensor &k, const Tensor &v,
                         const std::optional<Tensor> &attn_mask, double dropout_p,
                         bool is_causal, std::optional<double> scale, bool enable_gqa) {
  return tb().sdpa_cudnn(q, k, v, attn_mask.value_or(Tensor()), attn_mask.has_value(),
                         dropout_p, is_causal, scale, enable_gqa);
}
// The SAGE INT8 attention availability (the Tensor-taking call wrapper below is
// a distinct signature from kitchen_attn.h's ATen one - no ODR collision; the
// bool() form collided exactly and lives only in kitchen_attn.h).
inline bool kitchen_attention_available() { return tb().kitchen_available(); }
inline Tensor kitchen_int8_attention(const Tensor &q, const Tensor &k, const Tensor &v,
                                     std::optional<double> scale = std::nullopt) {
  return tb().kitchen_int8_attention(q, k, v, scale);
}

// Norm.
Tensor rms_norm(const Tensor &x, const IntArrayRef& normalized_shape, const Tensor &weight,
                double eps);
Tensor layer_norm(const Tensor &x, const IntArrayRef& normalized_shape, const Tensor &weight,
                  const Tensor &bias, double eps);
Tensor group_norm(const Tensor &x, int64_t groups, const Tensor &weight, const Tensor &bias,
                  double eps);
Tensor batch_norm_eval(const Tensor &x, const Tensor &running_mean, const Tensor &running_var,
                       double eps);

// Conv.
Tensor conv2d(const Tensor &x, const Tensor &w, const std::optional<Tensor> &bias,
              const IntArrayRef& stride = IntArrayRef(std::vector<int64_t>{1}),
              const IntArrayRef& padding = IntArrayRef(std::vector<int64_t>{0}),
              const IntArrayRef& dilation = IntArrayRef(std::vector<int64_t>{1}), int64_t groups = 1);
Tensor conv3d(const Tensor &x, const Tensor &w, const std::optional<Tensor> &bias,
              const IntArrayRef& stride = IntArrayRef(std::vector<int64_t>{1}),
              const IntArrayRef& padding = IntArrayRef(std::vector<int64_t>{0}),
              const IntArrayRef& dilation = IntArrayRef(std::vector<int64_t>{1}), int64_t groups = 1);

// Upsample / pool.
inline Tensor up_nearest_exact2d(const Tensor &x, const IntArrayRef& out_size) {
  return tb().up_nearest_exact2d(x, out_size);
}
inline Tensor up_nearest2d(const Tensor &x, const IntArrayRef& out_size) {
  return tb().up_nearest2d(x, out_size);
}
inline Tensor up_bilinear2d(const Tensor &x, const IntArrayRef& out_size) {
  return tb().up_bilinear2d(x, out_size);
}
inline Tensor up_bicubic2d_identity(const Tensor &x, const IntArrayRef& out_size) {
  return tb().up_bicubic2d_identity(x, out_size);
}
inline Tensor up_lanczos2d_aa(const Tensor &x, const IntArrayRef& out_size) {
  return tb().up_lanczos2d_aa(x, out_size);
}
inline Tensor pool_adaptive_avg2d(const Tensor &x, const IntArrayRef& out_size) {
  return tb().pool_adaptive_avg2d(x, out_size);
}
inline Tensor pool_avg2d(const Tensor &x, const IntArrayRef& kernel, const IntArrayRef& stride) {
  return tb().pool_avg2d(x, kernel, stride);
}

// RNG.
inline void manual_seed(uint64_t seed) { tb().manual_seed(seed); }
inline Tensor randn_cpu(const IntArrayRef& shape) { return tb().randn_cpu(shape); }

/** Opaque device-generator handle (the backend owns the state; the closing
 *  round swaps ATen's generators for own MT19937/Philox behind this token). */
struct Generator {
  void *handle = nullptr;
};
inline Generator make_generator(int device_index) {
  return Generator{tb().make_cuda_generator(device_index)};
}
inline void seed_generator(Generator g, uint64_t seed) { tb().seed_generator(g.handle, seed); }
inline Tensor randn_cuda(const IntArrayRef& shape, Generator g, Device device) {
  return tb().randn_cuda(shape, g.handle, device);
}

// Fused-kernel hosts (ops.h's DiT hot path, platform-agnostic signatures).
Tensor timestep_embedding(const Tensor &t, int dim, double max_period = 10000.0,
                          double time_factor = 1000.0);
Tensor rope_pos(const Tensor &pos, int dim, int theta);
Tensor embed_nd(const Tensor &ids, const std::vector<int> &axes_dim, int theta);
Tensor apply_rope1(const Tensor &x, const Tensor &pe);
std::pair<Tensor, Tensor> rms_rope(const Tensor &q, const Tensor &k, const Tensor &pe,
                                   const Tensor &q_scale, const Tensor &k_scale, double eps);
Tensor adaln(const Tensor &x, const Tensor &scale, const Tensor &shift, double eps);
Tensor zero_centered_rms(const Tensor &x, const Tensor &w, double eps);
Tensor rms_norm_fp32(const Tensor &x, const Tensor &w, double eps);
Tensor vae_rms_norm(const Tensor &x, const Tensor &gamma, double dim);

/** CUDA graph capture pool protocol (the ATen CUDAGraph walk): begin routes
 *  allocations made on `capture_stream` into the private pool during capture;
 *  end closes the scope; mark flips the allocator's capture state; release
 *  returns the pool id once every capture using it is destroyed. */
using MempoolId = std::pair<uint64_t, uint64_t>;
void graph_pool_begin(Device device, const MempoolId &pool, void *capture_stream);
void graph_pool_end(Device device, const MempoolId &pool);
void graph_pool_mark_capture_begin(Device device);
void graph_pool_release(Device device, const MempoolId &pool);

// Streams / pool (the fence protocol and the phase-boundary drain; opaque
// handles, the CUDA interpretation lives in the backend).
inline void *current_stream() { return tb().current_stream(); }
inline void record_stream(const Tensor &x, void *stream) { tb().record_stream(x, stream); }
inline void allocator_empty_cache() { tb().empty_cache(); }

// ---------------------------------------------------------------------------
// Foundation exports the direct-connection families still call (the pre-Tensor
// Storage interface; the closing rounds retire it together with the families).
// ---------------------------------------------------------------------------
Storage alloc_storage(int64_t nbytes, int device_index);
void storage_record_stream(const Storage &storage, void *stream);
struct AllocatorStats {
  long allocs = 0;
  long cuda_mallocs = 0;
  long cache_hits = 0;
  long record_stream = 0;
  long fenced_reuse_guards = 0;
};
const AllocatorStats &allocator_stats();
/** Release-time fence guards counted by the StorageImpl dtor (the pool's own
 *  stats live behind the backend; this crosses the layer boundary). */
long fenced_reuse_guards();
std::atomic<long> &fenced_reuse_guards_counter();
Tensor from_rodata(const void *data, const IntArrayRef &sizes, DType dtype);
std::vector<int64_t> contiguous_strides(const IntArrayRef& sizes);
std::vector<int64_t> channels_last_strides(const IntArrayRef& sizes);

}  // namespace draw
