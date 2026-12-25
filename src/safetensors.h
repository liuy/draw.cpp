#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <torch/torch.h>

namespace draw {

struct SafeTensor {
  std::string key;
  at::ScalarType dtype;
  std::vector<int64_t> shape;
  size_t offset;  // byte offset from the start of the data section
  size_t nbytes;
};

// Read-only mmap of a .safetensors file. Tensors are handed out as views over the
// mapping (no copy), which is what lets a 6.8 GB DiT stay in the page cache until a
// stage actually needs it on the GPU.
class SafeFile {
 public:
  explicit SafeFile(const std::string &path);
  ~SafeFile();

  SafeFile(const SafeFile &) = delete;
  SafeFile &operator=(const SafeFile &) = delete;

  const std::vector<SafeTensor> &tensors() const { return tensors_; }
  bool has(const std::string &key) const { return index_.count(key) != 0; }
  const SafeTensor *find(const std::string &key) const;

  // A zero-copy view over the mapping. The returned tensor keeps the mapping alive
  // through its deleter, so it outlives *this.
  at::Tensor load(const std::string &key) const;

  // The `{layer}.comfy_quant` U8 blob decoded as a string (it is JSON). nullopt when the
  // layer has no quant marker, which is how a plain bf16 layer is told apart.
  std::optional<std::string> comfy_quant(const std::string &layer) const;

  size_t data_start() const { return data_start_; }
  const std::string &path() const { return path_; }

 private:
  struct Mapping {
    void *addr = nullptr;
    size_t len = 0;
    ~Mapping();
  };

  std::string path_;
  std::shared_ptr<Mapping> mapping_;
  size_t data_start_ = 0;
  std::vector<SafeTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
};

/** The write side of the format, for `draw dump`'s alignment artifacts. */
void save_safetensors(const std::string &path, const std::map<std::string, at::Tensor> &tensors);

}  // namespace draw
