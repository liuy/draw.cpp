// The fat Tensor's host half: view-algebra math (mirroring ATen's
// TensorShape.cpp semantics, pinned by tests/test_tensor.cpp), the item()
// scalar reads, and the free-function thunks that are not inline in the
// header. Data ops dispatch through TensorBackend (backend_cuda.cpp); this
// file carries no CUDA/ATen code so draw_base can link it standalone.
#include "tensor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <sstream>
#include <string_view>

namespace draw {

// The backend registration slot: draw_base carries no CUDA dependency, so the
// concrete TensorBackend installs itself from backend_cuda.cpp's static init.
// A CPU-only link (tokenizer, safetensors, CLI) never extracts that object and
// tb() fails loudly if anything reaches for a GPU walk without one.
namespace {
TensorBackend *g_backend = nullptr;
}  // namespace
void register_backend(TensorBackend *backend) { g_backend = backend; }
TensorBackend &tb() {
  if (g_backend == nullptr) {
    throw std::runtime_error("tb: no backend registered (CUDA backend not linked/initialized)");
  }
  return *g_backend;
}

size_t element_size(DType t) {
  switch (t) {
    case DType::Byte:
    case DType::Char:
    case DType::Bool: return 1;
    case DType::Half:
    case DType::BFloat16: return 2;
    case DType::Int:
    case DType::Float: return 4;
    case DType::Long:
    case DType::Double: return 8;
  }
  return 0;
}

// Release-time fence accounting (the recordStream guard counter the test pins);
// the CUDA pool's own stats live behind the backend, so this rides here where the
// dtor runs.
std::atomic<long> &fenced_reuse_guards_counter() {
  static std::atomic<long> counter{0};
  return counter;
}

StorageImpl::~StorageImpl() {
  // Only the CPU malloc bytes are ours to free (alloc_storage's posix_memalign).
  // Mmap spans and borrowed ATen storages carry a handle whose deleter owns the
  // bytes - freeing `data` for those would release foreign memory.
  //
  // Re-entrancy guard: the from_aten/to_aten keep-alive forms a cycle (borrowed
  // ATen tensor -> from_blob deleter -> this Storage). Destroying the handle can
  // therefore drop the last capture of *this from INSIDE our own destruction;
  // nulling `data` here makes that re-entry a no-op instead of a double free.
  if (foreign_stream_recorded) {
    fenced_reuse_guards_counter().fetch_add(1, std::memory_order_relaxed);
  }
  if (data != nullptr && device.type == DeviceType::CPU && !handle) {
    std::free(data);
  }
  data = nullptr;
}

namespace {

int64_t dim_normalize(int64_t d, int64_t n) { return d < 0 ? d + n : d; }

void dim_check(int64_t d, int64_t n, const char *what) {
  if (d < 0 || d >= n) {
    std::ostringstream os;
    os << what << ": dimension " << d << " out of range for " << n << "-D tensor";
    throw std::runtime_error(os.str());
  }
}

/** at::view's stride computation (TensorShape.cpp compute_stride): new dims are
 *  matched innermost-first against compact blocks of old dims, allowing an old
 *  dim to split across consecutive new dims. nullopt = not viewable. */
std::optional<std::vector<int64_t>> view_strides(const IntArrayRef &old_sizes,
                                                 const IntArrayRef &old_strides,
                                                 std::vector<int64_t> new_sizes) {  // NOLINT(bugprone-easily-swappable-parameters)
  const int64_t old_n = static_cast<int64_t>(old_sizes.size());
  if (old_n == 0) return std::vector<int64_t>(new_sizes.size(), 1);

  int infer = -1;
  int64_t known = 1;
  for (size_t i = 0; i < new_sizes.size(); i++) {
    if (new_sizes[i] == -1) {
      if (infer >= 0) return std::nullopt;
      infer = static_cast<int>(i);
    } else if (new_sizes[i] < 0) {
      return std::nullopt;
    } else {
      known *= new_sizes[i];
    }
  }
  int64_t old_numel = 1;
  for (const int64_t s : old_sizes) old_numel *= s;
  if (infer >= 0) {
    if (known == 0 || old_numel % known != 0) return std::nullopt;
    new_sizes[static_cast<size_t>(infer)] = old_numel / known;
  } else if (known != old_numel) {
    return std::nullopt;
  }
  if (old_numel == 0) {
    // ATen views of empty tensors take the contiguous strides.
    int64_t acc = 1;
    std::vector<int64_t> st(new_sizes.size());
    for (int64_t i = static_cast<int64_t>(new_sizes.size()) - 1; i >= 0; i--) {
      st[static_cast<size_t>(i)] = acc;
      acc *= new_sizes[static_cast<size_t>(i)];
    }
    return st;
  }

  std::vector<int64_t> strides(new_sizes.size());
  int64_t oi = old_n - 1;                      // current old dim (walking outward)
  int64_t os = old_sizes[static_cast<size_t>(oi)];   // its remaining size
  int64_t ost = old_strides[static_cast<size_t>(oi)];  // its stride
  int64_t acc = 1;                             // product of the placed new dims
  for (int64_t ni = static_cast<int64_t>(new_sizes.size()) - 1; ni >= 0; ni--) {
    const int64_t ns = new_sizes[static_cast<size_t>(ni)];
    if (ns == 1) {
      strides[static_cast<size_t>(ni)] = acc;
      continue;
    }
    int64_t prod = 1;
    int64_t inner_stride = -1;  // stride of the innermost consumed piece
    int64_t prev_size = 1;      // the previously consumed (inner) piece
    int64_t prev_stride = 0;
    bool compact = true;
    while (prod < ns) {
      if (oi < 0 || os < 0) return std::nullopt;
      if (os > 1) {
        if (prod * os > ns) {
          // Split the current old dim: the new dim takes the inner piece, the
          // outer remainder stays current for the next new dim.
          const int64_t need = ns / prod;
          if (ns % prod != 0 || need * prod != ns || need <= 1 || os % need != 0) {
            return std::nullopt;
          }
          if (inner_stride >= 0 && ost != prev_stride * prev_size) compact = false;
          inner_stride = ost;
          prev_size = need;
          prev_stride = ost;
          prod = ns;
          os /= need;
          ost *= need;
          break;
        }
        prod *= os;
        if (inner_stride >= 0 && ost != prev_stride * prev_size) compact = false;
        if (inner_stride < 0) inner_stride = ost;
        prev_size = os;
        prev_stride = ost;
      }
      do {
        oi--;
      } while (oi >= 0 && old_sizes[static_cast<size_t>(oi)] == 1);
      if (oi >= 0) {
        os = old_sizes[static_cast<size_t>(oi)];
        ost = old_strides[static_cast<size_t>(oi)];
      } else {
        os = -1;
        ost = 0;
      }
    }
    if (prod != ns || !compact) return std::nullopt;
    strides[static_cast<size_t>(ni)] = inner_stride < 0 ? acc : inner_stride;
    acc *= ns;
  }
  // Everything not consumed must be 1-sized (the current dim's remainder first).
  if (oi >= 0 && os > 1) return std::nullopt;
  for (; oi >= 0; oi--) {
    if (old_sizes[static_cast<size_t>(oi)] != 1) return std::nullopt;
  }
  return strides;
}

[[noreturn]] void throw_view(const IntArrayRef &sizes, const IntArrayRef &self_sizes) {
  std::ostringstream os;
  os << "view size is not compatible with input tensor's size and stride (use "
        ".reshape(...) or .contiguous() to view in the same memory layout); sizes ";
  for (const int64_t s : sizes) os << s << " ";
  os << "vs self ";
  for (const int64_t s : self_sizes) os << s << " ";
  throw std::runtime_error(os.str());
}

std::vector<int64_t> contig_strides(const IntArrayRef &sizes) {
  std::vector<int64_t> st(sizes.size());
  int64_t acc = 1;
  for (int64_t i = static_cast<int64_t>(sizes.size()) - 1; i >= 0; i--) {
    st[static_cast<size_t>(i)] = acc;
    acc *= sizes[static_cast<size_t>(i)];
  }
  return st;
}

}  // namespace

// -- view algebra -----------------------------------------------------------

namespace {
/** Resolve the single -1 inference (ATen semantics); nullopt on bad shapes. */
std::optional<std::vector<int64_t>> resolve_sizes(const IntArrayRef &old_sizes,
                                                 const IntArrayRef &sizes) {
  int64_t known = 1;
  int infer = -1;
  for (const int64_t s : sizes) {
    if (s == -1) {
      if (infer >= 0) return std::nullopt;
      infer = 1;
    } else if (s < 0) {
      return std::nullopt;
    } else {
      known *= s;
    }
  }
  std::vector<int64_t> resolved = sizes.vec();
  if (infer >= 0) {
    int64_t old_numel = 1;
    for (const int64_t s : old_sizes) old_numel *= s;
    if (known == 0 || old_numel % known != 0) return std::nullopt;
    const auto infer_it = std::ranges::find(resolved, -1);
    if (infer_it != resolved.end()) *infer_it = old_numel / known;
  }
  return resolved;
}
}  // namespace

Tensor Tensor::view(const IntArrayRef &sizes) const {
  if (!defined()) throw std::runtime_error("view on undefined tensor");
  // Resolve the -1 inference here so the stored sizes are the resolved ones (ATen
  // stores -1-resolved shapes; a raw -1 would poison every later metadata read).
  int64_t known = 1;
  int infer = -1;
  for (const int64_t s : sizes) {
    if (s == -1) {
      if (infer >= 0) throw_view(sizes, sizes_);
      infer = 1;
    } else if (s < 0) {
      throw_view(sizes, sizes_);
    } else {
      known *= s;
    }
  }
  std::vector<int64_t> resolved = sizes.vec();
  if (infer >= 0) {
    int64_t old_numel = 1;
    for (const int64_t s : sizes_) old_numel *= s;
    if (known == 0 || old_numel % known != 0) throw_view(sizes, sizes_);
    resolved[static_cast<size_t>([&] {
      for (size_t i = 0; i < resolved.size(); i++) {
        if (resolved[i] == -1) return static_cast<int64_t>(i);
      }
      return static_cast<int64_t>(-1);
    }())] = old_numel / known;
  }
  // A contiguous tensor re-interprets linearly: any numel-matching shape gets the
  // contiguous strides (ATen's compute_stride collapses the one compact chunk).
  // The greedy matcher below covers the non-contiguous views the call sites use.
  std::optional<std::vector<int64_t>> st;
  int64_t new_numel = 1;
  for (const int64_t s : resolved) new_numel *= s;
  int64_t old_numel = 1;
  for (const int64_t s : sizes_) old_numel *= s;
  if (new_numel == old_numel && is_contiguous()) {
    st = contig_strides(resolved);
  } else {
    st = view_strides(sizes_, strides_, resolved);
  }
  if (!st.has_value()) throw_view(sizes, sizes_);
  Tensor out;
  out.storage_ = storage_;
  out.sizes_ = std::move(resolved);
  out.strides_ = *std::move(st);
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  return out;
}

// ATen TensorUtils.cpp computeStride_impl verbatim: oldshape splits into
// contiguous chunks (oldstride[i] == oldshape[i+1] * oldstride[i+1] closes a
// chunk); newshape must split into the same chunk count with matching numel.
// Returns nullopt when the reshape cannot be a view (at::reshape then
// materializes through contiguous + view).
static std::optional<std::vector<int64_t>> compute_view_strides(
    const std::vector<int64_t> &oldshape, const std::vector<int64_t> &oldstride,
    const std::vector<int64_t> &newshape) {
  if (oldshape.empty()) return std::vector<int64_t>(newshape.size(), 1);
  int64_t numel = 1;
  for (const int64_t sz : oldshape) numel *= sz;
  const bool zero_numel = numel == 0;
  if (zero_numel && oldshape == newshape) return oldstride;
  std::vector<int64_t> newstride(newshape.size());
  if (zero_numel) {
    for (int64_t view_d = static_cast<int64_t>(newshape.size()) - 1; view_d >= 0; view_d--) {
      newstride[static_cast<size_t>(view_d)] =
          view_d == static_cast<int64_t>(newshape.size()) - 1
              ? 1
              : std::max<int64_t>(newshape[static_cast<size_t>(view_d + 1)], 1) *
                    newstride[static_cast<size_t>(view_d + 1)];
    }
    return newstride;
  }
  int64_t view_d = static_cast<int64_t>(newshape.size()) - 1;
  int64_t chunk_base_stride = oldstride.back();
  int64_t tensor_numel = 1;
  int64_t view_numel = 1;
  for (int64_t tensor_d = static_cast<int64_t>(oldshape.size()) - 1; tensor_d >= 0; tensor_d--) {
    tensor_numel *= oldshape[static_cast<size_t>(tensor_d)];
    if (tensor_d == 0 || (oldshape[static_cast<size_t>(tensor_d - 1)] != 1 &&
                          oldstride[static_cast<size_t>(tensor_d - 1)] !=
                              tensor_numel * chunk_base_stride)) {
      while (view_d >= 0 &&
             (view_numel < tensor_numel || newshape[static_cast<size_t>(view_d)] == 1)) {
        newstride[static_cast<size_t>(view_d)] = view_numel * chunk_base_stride;
        view_numel *= newshape[static_cast<size_t>(view_d)];
        view_d--;
      }
      if (view_numel != tensor_numel) return std::nullopt;
      if (tensor_d > 0) {
        chunk_base_stride = oldstride[static_cast<size_t>(tensor_d - 1)];
        tensor_numel = 1;
        view_numel = 1;
      }
    }
  }
  if (view_d != -1) return std::nullopt;
  return newstride;
}

Tensor Tensor::reshape(const IntArrayRef &sizes) const {
  auto resolved_opt = resolve_sizes(sizes_, sizes);
  if (!resolved_opt.has_value()) return contiguous().view(sizes);
  std::vector<int64_t> resolved = *std::move(resolved_opt);
  // at::reshape's decision is the STRICT computeStride (TensorUtils.cpp), not
  // view()'s greedy matcher: a channels-last (B,C,1,H,W) does NOT fold into
  // (B*C, H, W), it materializes - and a strided reshape result would hand
  // downstream convs a different cudnn engine (the reduction order moves).
  auto st = compute_view_strides(sizes_, strides_, resolved);
  if (st.has_value()) {
    Tensor out;
    out.storage_ = storage_;
    out.sizes_ = std::move(resolved);
    out.strides_ = *std::move(st);
    out.dtype_ = dtype_;
    out.offset_ = offset_;
    return out;
  }
  return contiguous().view(IntArrayRef(resolved));
}

Tensor Tensor::transpose(int64_t d1, int64_t d2) const {
  const int64_t n = dim();
  d1 = dim_normalize(d1, n);
  d2 = dim_normalize(d2, n);
  dim_check(d1, n, "transpose");
  dim_check(d2, n, "transpose");
  Tensor out = *this;  // copies the offset (and everything else) - swap is metadata only
  std::swap(out.sizes_[static_cast<size_t>(d1)], out.sizes_[static_cast<size_t>(d2)]);
  std::swap(out.strides_[static_cast<size_t>(d1)], out.strides_[static_cast<size_t>(d2)]);
  return out;
}

Tensor Tensor::permute(const IntArrayRef &dims) const {
  const int64_t n = dim();
  if (dims.size() != static_cast<size_t>(n)) {
    throw std::runtime_error("permute: the number of dimensions must match");
  }
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  out.sizes_.resize(static_cast<size_t>(n));
  out.strides_.resize(static_cast<size_t>(n));
  std::vector<bool> seen(static_cast<size_t>(n), false);
  for (size_t i = 0; i < dims.size(); i++) {
    const int64_t j = dim_normalize(dims[i], n);
    dim_check(j, n, "permute");
    if (seen[static_cast<size_t>(j)]) {
      throw std::runtime_error("permute: repeated dimension");
    }
    seen[static_cast<size_t>(j)] = true;
    out.sizes_[i] = sizes_[static_cast<size_t>(j)];
    out.strides_[i] = strides_[static_cast<size_t>(j)];
  }
  return out;
}

Tensor Tensor::narrow(int64_t d, int64_t start, int64_t length) const {
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "narrow");
  const int64_t size = sizes_[static_cast<size_t>(d)];
  if (start < 0) start += size;
  if (start < 0 || start > size || length < 0 || start + length > size) {
    throw std::runtime_error("narrow: the length must be smaller than the tensor dimension");
  }
  Tensor out = *this;
  out.sizes_[static_cast<size_t>(d)] = length;
  out.offset_ += start * strides_[static_cast<size_t>(d)];
  return out;
}

Tensor Tensor::slice(int64_t d, std::optional<int64_t> start, std::optional<int64_t> end,
                     int64_t step) const {
  if (step <= 0) throw std::runtime_error("slice: step must be positive");
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "slice");
  const int64_t size = sizes_[static_cast<size_t>(d)];
  int64_t start_val = start.value_or(0);
  int64_t end_val = end.value_or(size);
  if (start_val < 0) start_val += size;
  if (end_val < 0) end_val += size;
  if (start_val < 0) start_val = 0;
  else if (start_val > size) start_val = size;
  if (end_val < start_val) end_val = start_val;
  else if (end_val > size) end_val = size;
  const int64_t len = end_val - start_val;
  Tensor out = *this;
  out.sizes_[static_cast<size_t>(d)] = (len + step - 1) / step;
  out.strides_[static_cast<size_t>(d)] *= step;
  out.offset_ += start_val * strides_[static_cast<size_t>(d)];
  return out;
}

Tensor Tensor::select(int64_t d, int64_t index) const {
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "select");
  const int64_t size = sizes_[static_cast<size_t>(d)];
  if (index < 0) index += size;
  if (index < 0 || index >= size) {
    throw std::runtime_error("select: index out of range");
  }
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_ + index * strides_[static_cast<size_t>(d)];
  out.sizes_.reserve(static_cast<size_t>(n - 1));
  out.strides_.reserve(static_cast<size_t>(n - 1));
  for (int64_t i = 0; i < n; i++) {
    if (i != d) {
      out.sizes_.push_back(sizes_[static_cast<size_t>(i)]);
      out.strides_.push_back(strides_[static_cast<size_t>(i)]);
    }
  }
  return out;
}

Tensor Tensor::unsqueeze(int64_t d) const {
  const int64_t n = dim();
  if (d < 0) d += n + 1;
  if (d < 0 || d > n) throw std::runtime_error("unsqueeze: dimension out of range");
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  out.sizes_.resize(static_cast<size_t>(n + 1));
  out.strides_.resize(static_cast<size_t>(n + 1));
  int64_t src = 0;
  for (int64_t i = 0; i <= n; i++) {
    if (i == d) {
      out.sizes_[static_cast<size_t>(i)] = 1;
      out.strides_[static_cast<size_t>(i)] =
          src < n ? sizes_[static_cast<size_t>(src)] * strides_[static_cast<size_t>(src)] : 1;
    } else {
      out.sizes_[static_cast<size_t>(i)] = sizes_[static_cast<size_t>(src)];
      out.strides_[static_cast<size_t>(i)] = strides_[static_cast<size_t>(src)];
      src++;
    }
  }
  return out;
}

Tensor Tensor::squeeze(int64_t d) const {
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "squeeze");
  if (sizes_[static_cast<size_t>(d)] != 1) return *this;
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  for (int64_t i = 0; i < n; i++) {
    if (i != d) {
      out.sizes_.push_back(sizes_[static_cast<size_t>(i)]);
      out.strides_.push_back(strides_[static_cast<size_t>(i)]);
    }
  }
  return out;
}

Tensor Tensor::squeeze() const {
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  for (int64_t i = 0; i < dim(); i++) {
    if (sizes_[static_cast<size_t>(i)] != 1) {
      out.sizes_.push_back(sizes_[static_cast<size_t>(i)]);
      out.strides_.push_back(strides_[static_cast<size_t>(i)]);
    }
  }
  return out;
}

Tensor Tensor::flatten(int64_t start, int64_t end) const {
  const int64_t n = dim();
  if (start < 0) start += n;
  if (end < 0) end += n;
  dim_check(start, n, "flatten");
  dim_check(end, n, "flatten");
  if (start > end) throw std::runtime_error("flatten: start must not exceed end");
  if (start == end) return *this;
  std::vector<int64_t> shape;
  shape.reserve(static_cast<size_t>(n - (end - start)));
  for (int64_t i = 0; i < start; i++) shape.push_back(sizes_[static_cast<size_t>(i)]);
  int64_t merged = 1;
  for (int64_t i = start; i <= end; i++) merged *= sizes_[static_cast<size_t>(i)];
  shape.push_back(merged);
  for (int64_t i = end + 1; i < n; i++) shape.push_back(sizes_[static_cast<size_t>(i)]);
  return reshape(IntArrayRef(shape));
}

Tensor Tensor::unflatten(int64_t d, const IntArrayRef &sizes) const {
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "unflatten");
  int64_t product = 1;
  for (const int64_t s : sizes) product *= s;
  if (product != sizes_[static_cast<size_t>(d)]) {
    throw std::runtime_error("unflatten: the sizes must multiply to the dimension size");
  }
  std::vector<int64_t> shape;
  shape.reserve(static_cast<size_t>(n - 1 + sizes.size()));
  for (int64_t i = 0; i < d; i++) shape.push_back(sizes_[static_cast<size_t>(i)]);
  for (const int64_t s : sizes) shape.push_back(s);
  for (int64_t i = d + 1; i < n; i++) shape.push_back(sizes_[static_cast<size_t>(i)]);
  return view(IntArrayRef(shape));
}

Tensor Tensor::expand(const IntArrayRef &sizes) const {
  const int64_t n = dim();
  const int64_t m = static_cast<int64_t>(sizes.size());
  if (m < n) throw std::runtime_error("expand: the expanded size must be at least the rank");
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  out.sizes_.resize(static_cast<size_t>(m));
  out.strides_.resize(static_cast<size_t>(m));
  for (int64_t i = m - 1, j = n - 1; i >= 0; i--, j--) {
    const int64_t target = sizes[static_cast<size_t>(i)];
    if (target < 0) {
      if (j < 0) throw std::runtime_error("expand: -1 only on existing dimensions");
      out.sizes_[static_cast<size_t>(i)] = sizes_[static_cast<size_t>(j)];
      out.strides_[static_cast<size_t>(i)] = strides_[static_cast<size_t>(j)];
      continue;
    }
    if (j >= 0) {
      if (sizes_[static_cast<size_t>(j)] == target) {
        out.sizes_[static_cast<size_t>(i)] = target;
        out.strides_[static_cast<size_t>(i)] = strides_[static_cast<size_t>(j)];
        continue;
      }
      if (sizes_[static_cast<size_t>(j)] != 1) {
        throw std::runtime_error("expand: the expanded size must match the existing one (src " +
                                 std::to_string(sizes_[static_cast<size_t>(j)]) + " vs " +
                                 std::to_string(target) + " at src dim " +
                                 std::to_string(j) + ")");
      }
    }
    out.sizes_[static_cast<size_t>(i)] = target;
    out.strides_[static_cast<size_t>(i)] = 0;
  }
  return out;
}

Tensor Tensor::movedim(int64_t src, int64_t dst) const {
  const int64_t n = dim();
  src = dim_normalize(src, n);
  dst = dim_normalize(dst, n);
  dim_check(src, n, "movedim");
  dim_check(dst, n, "movedim");
  std::vector<int64_t> order;
  order.reserve(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; i++) {
    if (i != src) {
      order.push_back(i);
    }
  }
  order.insert(order.begin() + dst, src);
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_;
  out.sizes_.resize(static_cast<size_t>(n));
  out.strides_.resize(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; i++) {
    out.sizes_[static_cast<size_t>(i)] = sizes_[static_cast<size_t>(order[static_cast<size_t>(i)])];
    out.strides_[static_cast<size_t>(i)] =
        strides_[static_cast<size_t>(order[static_cast<size_t>(i)])];
  }
  return out;
}

Tensor Tensor::diagonal(int64_t offset, int64_t dim1, int64_t dim2) const {
  const int64_t n = dim();
  dim1 = dim_normalize(dim1, n);
  dim2 = dim_normalize(dim2, n);
  dim_check(dim1, n, "diagonal");
  dim_check(dim2, n, "diagonal");
  if (dim1 == dim2) throw std::runtime_error("diagonal: the dimensions must differ");
  const int64_t s1 = sizes_[static_cast<size_t>(dim1)];
  const int64_t s2 = sizes_[static_cast<size_t>(dim2)];
  const int64_t diag_size = offset >= 0 ? std::max<int64_t>(std::min(s1, s2 - offset), 0)
                                        : std::max<int64_t>(std::min(s1 + offset, s2), 0);
  Tensor out;
  out.storage_ = storage_;
  out.dtype_ = dtype_;
  out.offset_ = offset_ + (offset >= 0 ? offset * strides_[static_cast<size_t>(dim2)]
                                       : -offset * strides_[static_cast<size_t>(dim1)]);
  for (int64_t i = 0; i < n; i++) {
    if (i != dim1 && i != dim2) {
      out.sizes_.push_back(sizes_[static_cast<size_t>(i)]);
      out.strides_.push_back(strides_[static_cast<size_t>(i)]);
    }
  }
  out.sizes_.push_back(diag_size);
  out.strides_.push_back(strides_[static_cast<size_t>(dim1)] +
                         strides_[static_cast<size_t>(dim2)]);
  return out;
}

std::vector<Tensor> Tensor::chunk(int64_t chunks, int64_t d) const {
  const int64_t n = dim();
  d = dim_normalize(d, n);
  dim_check(d, n, "chunk");
  const int64_t size = sizes_[static_cast<size_t>(d)];
  if (chunks <= 0) throw std::runtime_error("chunk: chunks must be positive");
  const int64_t split = (size + chunks - 1) / chunks;
  if (split == 0) throw std::runtime_error("chunk: the dimension is too small");
  int64_t n_chunks = chunks;
  if (size % chunks != 0 || size % split != 0) n_chunks = (size + split - 1) / split;
  std::vector<Tensor> out;
  out.reserve(static_cast<size_t>(n_chunks));
  for (int64_t i = 0; i < n_chunks; i++) {
    out.push_back(narrow(d, i * split, std::min(split, size - i * split)));
  }
  return out;
}

bool Tensor::is_contiguous(std::optional<MemoryFormat> mf) const {
  if (!defined()) return false;
  const MemoryFormat fmt = mf.value_or(MemoryFormat::Contiguous);
  const int64_t n = dim();
  std::vector<int64_t> order;
  if (fmt == MemoryFormat::Contiguous) {
    for (int64_t i = n - 1; i >= 0; i--) order.push_back(i);
  } else if (fmt == MemoryFormat::ChannelsLast) {
    if (n != 4) return false;
    order = {1, 3, 2, 0};
  } else {
    if (n != 5) return false;
    order = {1, 4, 3, 2, 0};
  }
  int64_t expected = 1;
  for (const int64_t i : order) {
    if (sizes_[static_cast<size_t>(i)] != 1) {
      if (strides_[static_cast<size_t>(i)] != expected) return false;
      expected *= sizes_[static_cast<size_t>(i)];
    }
  }
  return true;
}

MemoryFormat Tensor::suggest_memory_format() const {
  // TensorImpl.cpp verbatim: dense non-overlapping only; exact CL/CL3d
  // strides otherwise fall to Contiguous.
  if (!defined() || !is_non_overlapping_and_dense()) return MemoryFormat::Contiguous;
  if (is_contiguous(MemoryFormat::Contiguous)) return MemoryFormat::Contiguous;
  if (is_contiguous(MemoryFormat::ChannelsLast)) return MemoryFormat::ChannelsLast;
  if (is_contiguous(MemoryFormat::ChannelsLast3d)) return MemoryFormat::ChannelsLast3d;
  return MemoryFormat::Contiguous;
}

bool Tensor::is_non_overlapping_and_dense() const {
  // Contiguity.h _compute_non_overlapping_and_dense verbatim: sort dims by
  // stride (size<2 dims last), then the stride chain must tile [0, numel).
  const int64_t n = dim();
  if (numel() == 0) return true;
  if (n == 1) return sizes_[0] < 2 || strides_[0] == 1;
  std::vector<int64_t> perm(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; i++) perm[static_cast<size_t>(i)] = i;
  std::sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
    if (sizes_[static_cast<size_t>(a)] < 2) return false;
    if (sizes_[static_cast<size_t>(b)] < 2) return true;
    return strides_[static_cast<size_t>(a)] < strides_[static_cast<size_t>(b)];
  });
  int64_t require_stride = 1;
  for (int64_t i = 0; i < n; i++) {
    const int64_t size_perm_i = sizes_[static_cast<size_t>(perm[static_cast<size_t>(i)])];
    if (size_perm_i < 2) return true;
    if (strides_[static_cast<size_t>(perm[static_cast<size_t>(i)])] != require_stride) {
      return false;
    }
    require_stride *= size_perm_i;
  }
  return true;
}

Tensor Tensor::contiguous(std::optional<MemoryFormat> mf) const {
  // The default argument is MemoryFormat::Contiguous - a materializing
  // contiguous() never preserves the input's dense-but-transposed layout
  // (clone(Preserve) would keep the strides and the caller's .view would
  // still fail).
  const MemoryFormat f = mf.value_or(MemoryFormat::Contiguous);
  if (is_contiguous(f)) return *this;
  return clone(f);
}

// -- item -------------------------------------------------------------------

namespace {
// item<T> converts from the element's own dtype (ATen semantics); a memcpy only
// works when T matches, so every CPU read goes through the native load + cast.
template <typename T>
T item_convert(const Tensor &t) {
  if (t.numel() != 1) throw std::runtime_error("item: one element required");
  if (!t.is_cpu()) {
    switch (t.scalar_type()) {
      case DType::Double: return static_cast<T>(t.be().item_double(t));
      case DType::Float:
      case DType::Half:
      case DType::BFloat16: return static_cast<T>(t.be().item_float(t));
      case DType::Long: return static_cast<T>(t.be().item_int64(t));
      case DType::Int: return static_cast<T>(static_cast<int32_t>(t.be().item_int64(t)));
      case DType::Bool: return static_cast<T>(t.be().item_int64(t) != 0);
      default: throw std::runtime_error("item: unsupported CUDA dtype");
    }
  }
  switch (t.scalar_type()) {
    case DType::Double: {
      double v;
      std::memcpy(&v, t.const_data_ptr(), sizeof(double));
      return static_cast<T>(v);
    }
    case DType::Float: {
      float v;
      std::memcpy(&v, t.const_data_ptr(), sizeof(float));
      return static_cast<T>(v);
    }
    case DType::Long: {
      int64_t v;
      std::memcpy(&v, t.const_data_ptr(), sizeof(int64_t));
      return static_cast<T>(v);
    }
    case DType::Int: {
      int32_t v;
      std::memcpy(&v, t.const_data_ptr(), sizeof(int32_t));
      return static_cast<T>(v);
    }
    case DType::Bool: {
      bool v;
      std::memcpy(&v, t.const_data_ptr(), sizeof(bool));
      return static_cast<T>(v);
    }
    default: throw std::runtime_error("item: unsupported CPU dtype");
  }
}
}  // namespace

template <>
double Tensor::item<double>() const {
  return item_convert<double>(*this);
}

template <>
int64_t Tensor::item<int64_t>() const {
  return item_convert<int64_t>(*this);
}

template <>
float Tensor::item<float>() const {
  return item_convert<float>(*this);
}

template <>
bool Tensor::item<bool>() const {
  return item_convert<bool>(*this);
}

template <>
int32_t Tensor::item<int32_t>() const {
  return item_convert<int32_t>(*this);
}

template <>
int8_t Tensor::item<int8_t>() const {
  return item_convert<int8_t>(*this);
}

// -- free-function thunks ---------------------------------------------------

Tensor empty(const IntArrayRef &sizes, const TensorOptions &opts, std::optional<MemoryFormat> mf) {
  return tb().empty(sizes, opts.dtype, opts.device, mf);
}
Tensor empty_strided(const IntArrayRef &sizes, const IntArrayRef &strides, const TensorOptions &opts) {
  return tb().empty_strided(sizes, strides, opts.dtype, opts.device);
}
Tensor empty_like(const Tensor &x, std::optional<MemoryFormat> mf) {
  return tb().empty(x.sizes(), x.scalar_type(), x.device(), mf);
}
Tensor zeros(const IntArrayRef &sizes, const TensorOptions &opts) {
  Tensor t = tb().empty(sizes, opts.dtype, opts.device, std::nullopt);
  t.zero_();
  return t;
}
Tensor ones(const IntArrayRef &sizes, const TensorOptions &opts) {
  return tb().full(sizes, 1.0, opts.dtype, opts.device);
}
Tensor full(const IntArrayRef &sizes, double v, const TensorOptions &opts) {
  return tb().full(sizes, v, opts.dtype, opts.device);
}
Tensor zeros_like(const Tensor &x) {
  Tensor t = tb().empty(x.sizes(), x.scalar_type(), x.device(), std::nullopt);
  t.zero_();
  return t;
}
Tensor ones_like(const Tensor &x) {
  return tb().full(x.sizes(), 1.0, x.scalar_type(), x.device());
}
Tensor full_like(const Tensor &x, double v) {
  return tb().full(x.sizes(), v, x.scalar_type(), x.device());
}

// The vector factories convert element-wise into the target dtype (exactly like
// ATen's tensor(ArrayRef<T>, options) - a byte copy would only work for the exact
// (type, dtype) pairs and silently corrupt every widening/narrowing call), fill a
// host staging buffer, and move it to the device - a device pointer can never take
// a host memcpy.
namespace {
template <typename T, typename Dst>
Tensor tensor_convert(std::vector<T> v, const TensorOptions &opts) {
  const std::vector<int64_t> shape{static_cast<int64_t>(v.size())};
  Tensor t = tb().empty(IntArrayRef(shape), opts.dtype, Device(DeviceType::CPU), std::nullopt);
  std::vector<Dst> conv(v.begin(), v.end());
  std::memcpy(t.data_ptr(), conv.data(), conv.size() * sizeof(Dst));
  return opts.device.is_cpu() ? t : t.to(opts.device);
}
}  // namespace

Tensor tensor(std::vector<int32_t> v, const TensorOptions &opts) {
  if (opts.dtype == DType::Int) return tensor_convert<int32_t, int32_t>(std::move(v), opts);
  if (opts.dtype == DType::Long) return tensor_convert<int32_t, int64_t>(std::move(v), opts);
  if (opts.dtype == DType::Float) return tensor_convert<int32_t, float>(std::move(v), opts);
  throw std::runtime_error("tensor(vector<int32_t>): unsupported target dtype");
}
Tensor tensor(std::vector<int64_t> v, const TensorOptions &opts) {
  if (opts.dtype == DType::Long) return tensor_convert<int64_t, int64_t>(std::move(v), opts);
  if (opts.dtype == DType::Int) return tensor_convert<int64_t, int32_t>(std::move(v), opts);
  if (opts.dtype == DType::Float) return tensor_convert<int64_t, float>(std::move(v), opts);
  throw std::runtime_error("tensor(vector<int64_t>): unsupported target dtype");
}
Tensor tensor(std::vector<float> v, const TensorOptions &opts) {
  if (opts.dtype == DType::Float) return tensor_convert<float, float>(std::move(v), opts);
  if (opts.dtype == DType::Double) return tensor_convert<float, double>(std::move(v), opts);
  throw std::runtime_error("tensor(vector<float>): unsupported target dtype");
}
Tensor tensor(std::vector<double> v, const TensorOptions &opts) {
  // ATen converts the values to the target dtype element-wise (double -> float
  // rounds); a byte copy would be garbage. Same CPU-staging discipline as the
  // typed converters above - a device pointer can never take a host memcpy.
  if (opts.dtype == DType::Double) return tensor_convert<double, double>(std::move(v), opts);
  if (opts.dtype == DType::Float) return tensor_convert<double, float>(std::move(v), opts);
  throw std::runtime_error("tensor(vector<double>): unsupported target dtype");
}

Tensor cat(const std::vector<Tensor> &tensors, int64_t dim) {
  return tb().cat(tensors, dim);
}
Tensor stack(const std::vector<Tensor> &tensors, int64_t dim) {
  return tb().stack(tensors, dim);
}
Tensor index_select(const Tensor &x, int64_t dim, const Tensor &idx) {
  return tb().index_select(x, dim, idx);
}
Tensor embedding(const Tensor &weight, const Tensor &idx) {
  return tb().embedding(weight, idx);
}
Tensor constant_pad_nd(const Tensor &x, const IntArrayRef &pad, double v) {
  return tb().constant_pad_nd(x, pad, v);
}
Tensor nonzero(const Tensor &x) { return tb().nonzero(x); }
Tensor kron(const Tensor &a, const Tensor &b) { return tb().kron(a, b); }
Tensor tril(const Tensor &x, int64_t diag) { return tb().tril(x, diag); }
Tensor triu(const Tensor &x, int64_t diag) { return tb().triu(x, diag); }
Tensor repeat_interleave(const Tensor &x, int64_t repeats, int64_t dim) {
  return tb().repeat_interleave(x, repeats, dim);
}

Tensor silu(const Tensor &x) { return tb().silu(x); }
Tensor silu_mul(const Tensor &gate, const Tensor &up) { return tb().silu_mul(gate, up); }
Tensor gelu(const Tensor &x) { return tb().gelu_erf(x); }
Tensor gelu(const Tensor &x, const char *approximate) {
  if (approximate != nullptr && std::string_view(approximate) == "tanh") {
    return tb().gelu_tanh(x);
  }
  return tb().gelu_erf(x);
}
Tensor tanh(const Tensor &x) { return tb().tanh(x); }
Tensor cos(const Tensor &x) { return tb().cos(x); }
Tensor sin(const Tensor &x) { return tb().sin(x); }
Tensor exp(const Tensor &x) { return tb().exp(x); }
Tensor sqrt(const Tensor &x) { return tb().sqrt(x); }
Tensor rsqrt(const Tensor &x) { return tb().rsqrt(x); }
Tensor abs(const Tensor &x) { return tb().abs(x); }
Tensor round(const Tensor &x) { return tb().round(x); }
Tensor floor(const Tensor &x) { return tb().floor(x); }
Tensor pow(const Tensor &base, const Tensor &exponent) { return tb().pow_tt(base, exponent); }
Tensor pow(double base, const Tensor &exponent) { return tb().pow_st(base, exponent); }
Tensor addcmul(const Tensor &self, const Tensor &t1, const Tensor &t2) {
  return tb().addcmul(self, t1, t2);
}
Tensor where(const Tensor &mask, const Tensor &a, const Tensor &b) {
  return tb().where(mask, a, b);
}
Tensor clamp_min(const Tensor &x, double lo) { return tb().clamp_min(x, lo); }

std::pair<Tensor, Tensor> var_mean(const Tensor &x, const IntArrayRef &dims, bool unbiased,
                                   bool keepdim) {
  return tb().var_mean(x, dims, unbiased, keepdim);
}

Tensor linear(const Tensor &x, const Tensor &w, const Tensor &bias) {
  return tb().linear(x, w, bias);
}
Tensor matmul(const Tensor &a, const Tensor &b) { return tb().matmul(a, b); }

Tensor rms_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight, double eps) {
  return tb().rms_norm(x, shape, weight, eps);
}
Tensor layer_norm(const Tensor &x, const IntArrayRef &shape, const Tensor &weight, const Tensor &bias,
                  double eps) {
  return tb().layer_norm(x, shape, weight, bias, eps);
}
Tensor group_norm(const Tensor &x, int64_t groups, const Tensor &weight, const Tensor &bias,
                  double eps) {
  return tb().group_norm(x, groups, weight, bias, eps);
}
Tensor batch_norm_eval(const Tensor &x, const Tensor &mean, const Tensor &var, double eps) {
  return tb().batch_norm_eval(x, mean, var, eps);
}


namespace {
std::vector<int64_t> one(int64_t v) { return {v}; }
}  // namespace
// Fused-kernel hosts that compose other ops host-side (ops.cpp semantics).
// flux/layers.py:29-48 (the ops.cpp body, host composition of flat ops).
Tensor timestep_embedding(const Tensor &t, int dim, double max_period, double time_factor) {
  Tensor ts = time_factor * t;
  const int64_t half = dim / 2;
  Tensor freqs = exp(-std::log(max_period) *
                     arange(0, half, TensorOptions().dtype_(kFloat).device_(t.device())) /
                     static_cast<double>(half));
  Tensor args = ts.unsqueeze(-1).to(DType::Float) * freqs.unsqueeze(0);
  Tensor embedding_ = cat({cos(args), sin(args)}, -1);
  if (dim % 2) {
    embedding_ = cat({embedding_, zeros_like(embedding_.slice(-1, 0, 1))}, -1);
  }
  if (t.is_floating_point()) embedding_ = embedding_.to(t.options());
  return embedding_;
}

// flux/math.py:17-29: fp64 throughout, fp32 only on the way out - the low-order
// rope pairs are that sensitive to the linspace dtype (ops.cpp's receipt).
Tensor rope_pos(const Tensor &pos, int dim, int theta) {
  if (dim % 2 != 0) throw std::runtime_error("rope dim must be even, got " + std::to_string(dim));
  const int64_t half = dim / 2;
  Tensor scale = linspace(0.0, static_cast<double>(dim - 2) / dim, half,
                          TensorOptions().dtype_(kDouble).device_(pos.device()));
  Tensor omega = pow(static_cast<double>(theta), scale);
  omega = 1.0 / omega;
  Tensor out = pos.to(TensorOptions().dtype_(kFloat).device_(pos.device())).unsqueeze(-1) * omega;
  out = stack({cos(out), -sin(out), sin(out), cos(out)}, -1);
  std::vector<int64_t> shape = out.sizes().vec();
  shape.pop_back();  // the 4 becomes (2, 2)
  shape.push_back(2);
  shape.push_back(2);
  return out.reshape(IntArrayRef(shape)).to(TensorOptions().dtype_(kFloat).device_(pos.device()));
}
Tensor embed_nd(const Tensor &ids, const std::vector<int> &axes_dim, int theta) {
  const size_t n_axes = static_cast<size_t>(ids.size(-1));
  if (n_axes != axes_dim.size()) {
    throw std::runtime_error("embed_nd: the ids' axes do not match the config");
  }
  std::vector<Tensor> parts;
  parts.reserve(axes_dim.size());
  for (size_t i = 0; i < n_axes; i++) {
    parts.push_back(
        rope_pos(ids.select(-1, static_cast<int64_t>(i)), axes_dim[i], theta));
  }
  return cat(parts, -3).unsqueeze(1);
}
Tensor apply_rope1(const Tensor &x, const Tensor &pe) {
  Tensor x_ = x.to(pe.scalar_type());
  std::vector<int64_t> reshaped = x.sizes().vec();
  reshaped.back() = -1;
  reshaped.push_back(1);
  reshaped.push_back(2);
  x_ = x_.reshape(IntArrayRef(reshaped));
  Tensor freqs = pe;
  if (x.dim() > 2 && freqs.dim() > 2 && x.size(2) != 1 && freqs.size(2) > x.size(2)) {
    freqs = freqs.slice(2, 0, x.size(2));
  }
  Tensor x_out = freqs.select(-1, 0) * x_.select(-1, 0);
  x_out.addcmul_(freqs.select(-1, 1), x_.select(-1, 1));
  return x_out.reshape(x.sizes()).to(x.scalar_type());
}
std::pair<Tensor, Tensor> rms_rope(const Tensor &q, const Tensor &k, const Tensor &pe,
                                   const Tensor &q_scale, const Tensor &k_scale, double eps) {
  return tb().rms_rope(q, k, pe, q_scale, k_scale, eps);
}
Tensor adaln(const Tensor &x, const Tensor &scale, const Tensor &shift, double eps) {
  return tb().adaln(x, scale, shift, eps);
}
Tensor zero_centered_rms(const Tensor &x, const Tensor &w, double eps) {
  Tensor wf = w.to(DType::Float) + 1.0;
  return rms_norm(x.to(DType::Float), IntArrayRef(one(wf.size(0))), wf, eps)
      .to(x.scalar_type());
}
Tensor rms_norm_fp32(const Tensor &x, const Tensor &w, double eps) {
  return rms_norm(x, IntArrayRef(one(w.size(0))), w.to(x.scalar_type()), eps);
}
Tensor vae_rms_norm(const Tensor &x, const Tensor &gamma, double dim) {
  Tensor n = x.norm(1, true);
  return div(x, clamp_min(n, 1e-12)) * std::sqrt(dim) * gamma.to(x.scalar_type());
}

Tensor from_rodata(const void *data, const IntArrayRef &sizes, DType dtype) {

  // A CPU storage that borrows the caller's bytes (the from_blob role for
  // .rodata constant tables); the deleter is a no-op.
  Storage s = std::make_shared<StorageImpl>();
  int64_t total = 1;
  for (const int64_t sz : sizes) total *= sz;
  s->nbytes = total * static_cast<int64_t>(element_size(dtype));
  s->device = kCPU;
  s->backend = &tb();
  s->handle = std::shared_ptr<void>(const_cast<void *>(data), [](void *) {});
  s->data = const_cast<void *>(data);
  return Tensor::make(std::move(s), sizes.vec(), contig_strides(sizes), dtype);
}

std::vector<int64_t> contiguous_strides(const IntArrayRef &sizes) { return contig_strides(sizes); }

std::vector<int64_t> channels_last_strides(const IntArrayRef &sizes) {
  // c10 get_channels_last_strides_2d, verbatim.
  if (sizes.size() != 4) throw std::runtime_error("channels_last_strides: 4-D sizes only");
  std::vector<int64_t> st(4);
  st[1] = 1;
  st[3] = st[1] * sizes[1];
  st[2] = st[3] * sizes[3];
  st[0] = st[2] * sizes[2];
  return st;
}

}  // namespace draw
