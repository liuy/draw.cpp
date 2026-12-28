#include "safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

#include <nlohmann/json.hpp>

namespace draw {
namespace {

constexpr size_t kMaxHeader = size_t{100} * 1024u * 1024u;

// nlohmann's object parser silently keeps the last of two identical keys, so a duplicate
// in the header would alias two tensor names to one view. SAX parsing sees every key.
struct DuplicateKeySax {
  using number_integer_t = int64_t;
  using number_unsigned_t = uint64_t;
  using number_float_t = double;
  using string_t = std::string;
  using binary_t = std::vector<uint8_t>;

  bool start_object(std::size_t) { levels_.emplace_back(); return true; }
  bool end_object() { levels_.pop_back(); return true; }
  bool start_array(std::size_t) { return true; }
  bool end_array() { return true; }

  bool key(string_t &k) {
    if (levels_.size() == 1 && !levels_.back().insert(k).second) duplicate = k;
    return true;
  }

  bool null() { return true; }
  bool boolean(bool) { return true; }
  bool number_integer(number_integer_t) { return true; }
  bool number_unsigned(number_unsigned_t) { return true; }
  bool number_float(number_float_t, const string_t &) { return true; }
  bool string(string_t &) { return true; }
  bool binary(binary_t &) { return true; }
  bool parse_error(std::size_t, const std::string &, const nlohmann::detail::exception &) { return false; }

  std::string duplicate;

 private:
  std::vector<std::unordered_set<std::string>> levels_;
};

at::ScalarType dtype_of(const std::string &s) {
  if (s == "F32") return at::kFloat;
  if (s == "BF16") return at::kBFloat16;
  // The flux2 VAE runs fp16, so its alignment fixtures (and its checkpoint) are F16.
  if (s == "F16") return at::kHalf;
  if (s == "I8") return at::kChar;
  if (s == "U8") return at::kByte;
  // The alignment fixtures carry index tensors, so the integer dtypes they save in are part
  // of what the reader has to understand.
  if (s == "I64") return at::kLong;
  if (s == "I32") return at::kInt;
  throw std::runtime_error("safetensors dtype " + s + " is not supported");
}

size_t element_size(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return 4;
    case at::kBFloat16:
    case at::kHalf: return 2;
    case at::kChar:
    case at::kByte: return 1;
    case at::kLong: return 8;
    case at::kInt: return 4;
    default: throw std::runtime_error("unsupported dtype");
  }
}

}  // namespace

SafeFile::~SafeFile() = default;

SafeFile::Mapping::~Mapping() {
  if (addr != nullptr) munmap(addr, len);
}

SafeFile::SafeFile(const std::string &path) : path_(path) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));

  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    throw std::runtime_error("cannot stat " + path);
  }
  const size_t file_size = static_cast<size_t>(st.st_size);
  if (file_size < 8) {
    close(fd);
    throw std::runtime_error(path + ": shorter than a safetensors header length");
  }

  void *addr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (addr == MAP_FAILED) throw std::runtime_error("cannot mmap " + path + ": " + std::strerror(errno));

  mapping_ = std::make_shared<Mapping>();
  mapping_->addr = addr;
  mapping_->len = file_size;

  uint64_t header_len = 0;
  std::memcpy(&header_len, addr, 8);
  if (header_len > kMaxHeader) {
    throw std::runtime_error(path + ": header length " + std::to_string(header_len) + " is implausible");
  }
  if (8 + header_len > file_size) {
    throw std::runtime_error(path + ": header length " + std::to_string(header_len) +
                             " runs past the file (" + std::to_string(file_size) + " bytes)");
  }
  data_start_ = 8 + static_cast<size_t>(header_len);

  const char *header = static_cast<const char *>(addr) + 8;
  DuplicateKeySax sax;
  if (!nlohmann::json::sax_parse(std::string_view(header, header_len), &sax)) {
    throw std::runtime_error(path + ": header is not valid JSON");
  }
  if (!sax.duplicate.empty()) {
    throw std::runtime_error(path + ": duplicate key " + sax.duplicate + " in header");
  }

  nlohmann::json root = nlohmann::json::parse(std::string_view(header, header_len));
  if (!root.is_object()) throw std::runtime_error(path + ": header is not a JSON object");

  const size_t data_len = file_size - data_start_;
  for (const auto &[key, meta] : root.items()) {
    if (key == "__metadata__") continue;
    if (!meta.is_object()) {
      std::string msg = path + ": entry ";
      msg += key;
      msg += " is not an object";
      throw std::runtime_error(msg);
    }
    const std::string dtype = meta.at("dtype").get<std::string>();
    SafeTensor t;
    t.key = key;
    t.dtype = dtype_of(dtype);
    t.shape = meta.at("shape").get<std::vector<int64_t>>();
    const auto offsets = meta.at("data_offsets").get<std::vector<int64_t>>();
    if (offsets.size() != 2 || offsets[0] < 0 || offsets[1] < offsets[0]) {
      std::string msg = path + ": bad data_offsets for ";
      msg += key;
      throw std::runtime_error(msg);
    }
    t.offset = static_cast<size_t>(offsets[0]);
    t.nbytes = static_cast<size_t>(offsets[1] - offsets[0]);
    if (t.offset + t.nbytes > data_len) {
      std::string msg = path + ": ";
      msg += key;
      msg += " data range [";
      msg += std::to_string(t.offset) + ", ";
      msg += std::to_string(t.offset + t.nbytes) + ") is past the data section (" +
             std::to_string(data_len) + " bytes)";
      throw std::runtime_error(msg);
    }
    int64_t count = 1;
    for (int64_t d : t.shape) count *= d;
    if (count * static_cast<int64_t>(element_size(t.dtype)) != static_cast<int64_t>(t.nbytes)) {
      std::string msg = path + ": ";
      msg += key;
      msg += " shape and byte count disagree";
      throw std::runtime_error(msg);
    }
    index_[key] = tensors_.size();
    tensors_.push_back(std::move(t));
  }
}

const SafeTensor *SafeFile::find(const std::string &key) const {
  const auto it = index_.find(key);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

at::Tensor SafeFile::load(const std::string &key) const {
  const SafeTensor *t = find(key);
  if (t == nullptr) throw std::runtime_error(path_ + ": no tensor named " + key);
  char *base = static_cast<char *>(mapping_->addr) + data_start_ + t->offset;
  std::shared_ptr<Mapping> keep = mapping_;
  return at::from_blob(base, t->shape, [keep](void *) {}, at::TensorOptions().dtype(t->dtype));
}

std::optional<std::string> SafeFile::comfy_quant(const std::string &layer) const {
  const SafeTensor *t = find(layer + ".comfy_quant");
  if (t == nullptr) return std::nullopt;
  const char *base = static_cast<const char *>(mapping_->addr) + data_start_ + t->offset;
  return std::string(base, t->nbytes);
}

namespace {

std::string_view dtype_name(at::ScalarType t) {
  switch (t) {
    case at::kFloat: return "F32";
    case at::kBFloat16: return "BF16";
    case at::kHalf: return "F16";
    case at::kChar: return "I8";
    case at::kByte: return "U8";
    case at::kLong: return "I64";
    case at::kInt: return "I32";
    case at::kShort: return "I16";
    case at::kDouble: return "F64";
    case at::kBool: return "BOOL";
    default: throw std::runtime_error(std::string("no safetensors dtype name for ") + at::toString(t));
  }
}

}  // namespace

void save_safetensors(const std::string &path, const std::map<std::string, at::Tensor> &tensors) {
  // The spec walks tensors in sorted-key order with contiguous data_offsets.
  std::vector<std::pair<std::string, at::Tensor>> items(tensors.begin(), tensors.end());
  for (auto &[key, tensor] : items) tensor = tensor.contiguous();
  nlohmann::json header = nlohmann::json::object();
  header["__metadata__"] = {{"format", "pt"}};
  size_t offset = 0;
  for (const auto &[key, tensor] : items) {
    const size_t bytes = static_cast<size_t>(tensor.numel()) * tensor.element_size();
    header[key] = {{"dtype", dtype_name(tensor.scalar_type())},
                   {"shape", tensor.sizes().vec()},
                   {"data_offsets", {offset, offset + bytes}}};
    offset += bytes;
  }
  // The header length field is uint64 and the spec pads to 8-byte alignment with spaces.
  std::string json = header.dump();
  json.resize(json.size() + (8 - json.size() % 8), ' ');
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path);
  const uint64_t len = json.size();
  out.write(reinterpret_cast<const char *>(&len), sizeof(len));
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  for (const auto &[key, tensor] : items) {
    out.write(static_cast<const char *>(tensor.const_data_ptr()),
              static_cast<std::streamsize>(tensor.numel() * tensor.element_size()));
  }
  if (!out) throw std::runtime_error("short write on " + path);
}

}  // namespace draw
