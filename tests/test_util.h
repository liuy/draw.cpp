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

#include "aten_compat.h"
#include "aten_bridge.h"

// c10's logging headers define CHECK(cond) as an aborting FATAL_IF, which shadows doctest's
// CHECK and turns a failed assertion into a SIGABRT with no diff. Include this header
// before doctest so doctest's macro is the one that survives.
#undef CHECK

namespace drawtest {

// The production surfaces speak the fat Tensor; the fixtures and references stay
// ATen-typed. These borrow both ways, zero-copy.
inline at::Tensor A(const draw::Tensor &t) { return draw::compat::to_aten(t); }
inline draw::Tensor D(const at::Tensor &t) { return draw::compat::from_aten(t); }
inline draw::Tensor D(const draw::Tensor &t) { return t; }  // already the right type
inline draw::Device Dev(const at::Device &d) { return draw::compat::from_aten_device(d); }

// QuantLinear's fields moved to the fat Tensor; the tests assemble it from ATen
// fixtures through these builders and call it through these wrappers.
inline draw::QuantLinear QL(draw::Tensor w, draw::Tensor w_scale, int group,
                            draw::QuantMode mode) {
  draw::QuantLinear l;
  l.w = std::move(w);
  l.w_scale = std::move(w_scale);
  l.group = group;
  l.mode = mode;
  return l;
}
inline draw::QuantLinear QL(at::Tensor w, at::Tensor w_scale, int group, draw::QuantMode mode) {
  draw::QuantLinear l;
  l.w = D(std::move(w));
  l.w_scale = D(std::move(w_scale));
  l.group = group;
  l.mode = mode;
  return l;
}
inline draw::QuantLinear QL(at::Tensor w, at::Tensor w_scale, at::Tensor w_deq, at::Tensor bias,
                            int group, draw::QuantMode mode) {
  draw::QuantLinear l;
  l.w = D(std::move(w));
  l.w_scale = D(std::move(w_scale));
  l.w_deq = D(std::move(w_deq));
  l.bias = D(std::move(bias));
  l.group = group;
  l.mode = mode;
  return l;
}
inline draw::QuantLinear QL(draw::Tensor w, draw::Tensor w_scale, draw::Tensor w_deq,
                            draw::Tensor bias, int group, draw::QuantMode mode) {
  draw::QuantLinear l;
  l.w = std::move(w);
  l.w_scale = std::move(w_scale);
  l.w_deq = std::move(w_deq);
  l.bias = std::move(bias);
  l.group = group;
  l.mode = mode;
  return l;
}
inline at::Tensor forward(const draw::QuantLinear &l, const at::Tensor &x) {
  return A(l.forward(D(x)));
}
inline at::Tensor forward_swiglu(const draw::QuantLinear &l, const at::Tensor &x) {
  return A(l.forward_swiglu(D(x)));
}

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
