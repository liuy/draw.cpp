// Shared helpers for the doctest suites: fixture location and numeric comparison.
#pragma once

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <nlohmann/json.hpp>

// c10's logging headers define CHECK(cond) as an aborting FATAL_IF, which shadows doctest's
// CHECK and turns a failed assertion into a SIGABRT with no diff. Include this header
// before doctest so doctest's macro is the one that survives.
#undef CHECK

namespace drawtest {

inline std::string fixture_dir() {
  const char *env = std::getenv("DRAW_FIXTURE_DIR");
  if (env && *env) return env;
  return "tests/fixtures";
}

inline std::string fixture_path(const std::string &name) {
  return fixture_dir() + "/" + name;
}

inline nlohmann::json load_json(const std::string &name) {
  std::ifstream f(fixture_path(name));
  if (!f) throw std::runtime_error("missing fixture: " + fixture_path(name) +
                                   " (run `make fixtures`)");
  nlohmann::json j;
  f >> j;
  return j;
}

inline std::vector<int64_t> json_ints(const nlohmann::json &j) {
  std::vector<int64_t> out;
  out.reserve(j.size());
  for (const auto &v : j) out.push_back(v.get<int64_t>());
  return out;
}

// doctest cannot stringify at::ScalarType (the enum's operator<< makes its binary
// stringify ambiguous), so dtype comparisons go through this.
inline std::string dtype_str(at::ScalarType t) { return std::string(at::toString(t)); }

// Relative error |a-b| / max(|b|, floor). The floor keeps a near-zero reference
// element from inflating the ratio when both sides agree to ~1e-8.
inline double rel_err(const at::Tensor &a, const at::Tensor &b, double floor = 1e-6) {
  at::Tensor x = a.to(at::kDouble).flatten();
  at::Tensor y = b.to(at::kDouble).flatten();
  double num = (x - y).abs().max().item<double>();
  double den = y.abs().max().item<double>();
  return num / std::max(den, floor);
}

inline double max_abs(const at::Tensor &a, const at::Tensor &b) {
  return (a.to(at::kDouble).flatten() - b.to(at::kDouble).flatten()).abs().max().item<double>();
}

// Peak-signal-to-noise of a in [0,1] against reference b, over the whole tensor.
inline double psnr(const at::Tensor &a, const at::Tensor &b) {
  double mse = (a.to(at::kDouble) - b.to(at::kDouble)).pow(2).mean().item<double>();
  if (mse <= 0.0) return 100.0;
  return 10.0 * std::log10(1.0 / mse);
}

}  // namespace drawtest
