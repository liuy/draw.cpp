// The e2e acceptance test (plan Test Design #11): the full pipeline at the acceptance
// parameters vs ComfyUI's own output. Runs only under DRAW_E2E=1 (`make check-e2e`);
// the plain suite would pay ~2 minutes per `ctest` for nothing.
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include <nlohmann/json.hpp>
#include <stb_image_write.h>

#include "pipeline.h"
#include "safetensors.h"
#include "version.h"

namespace {

// The e2e runs against the fixture tree selected by the gate; every path below
// resolves through DRAW_FIXTURE_DIR like the doctest suites do.
std::string fixture_dir() {
  const char *env = std::getenv("DRAW_FIXTURE_DIR");
  return env && *env ? env : "tests/fixtures";
}

const std::string kBaseline = fixture_dir() + "/large/baseline.png";
const std::string kOut = fixture_dir() + "/large/draw_baseline.png";

nlohmann::json workflow_prompts() {
  std::ifstream f(fixture_dir() + "/workflow_txt2img.json");
  if (!f) throw std::runtime_error("run from the repo root (workflow fixture missing)");
  nlohmann::json wf = nlohmann::json::parse(f);
  for (const auto &[id, node] : wf.items()) {
    if (node["class_type"] == "TextEncodeQwenImage21") {
      return {{"prompt", node["inputs"]["prompt"]}, {"negative", node["inputs"]["negative_prompt"]}};
    }
  }
  throw std::runtime_error("no TextEncodeQwenImage21 node");
}

}  // namespace

int main() {
  if (std::getenv("DRAW_E2E") == nullptr) {
    std::printf("DRAW_E2E unset; skipping the e2e run\n");
    return 0;
  }
  try {
    const nlohmann::json prompts = workflow_prompts();
    // The step count comes from the fixture meta (2 for the 2-step anchor set) so the
    // anchor PNG and the binary stay in lockstep.
    const std::string meta_path = fixture_dir() + "/large/full_meta.json";
    std::ifstream meta_file(meta_path);
    if (!meta_file) throw std::runtime_error("missing fixture: " + meta_path);
    const nlohmann::json meta = nlohmann::json::parse(meta_file);
    draw::SampleParams p;
    p.prompt = prompts["prompt"];
    p.negative = prompts["negative"];
    p.width = 1024;
    p.height = 1024;
    p.steps = meta["steps"].get<int>();
    p.cfg = 2.5;
    p.seed = 42;
    const char *models = std::getenv("DRAW_MODELS_DIR");
    const std::string dir = models && *models ? models : "/home/yliu/apps/ComfyUI";
    draw::Pipeline pipeline(dir, dir + "/comfy/text_encoders/qwen25_tokenizer", draw::kCUDA);
    const draw::GenResult r = pipeline.generate(p);

    {
      std::ofstream f(kOut, std::ios::binary);
      if (!f) {
        std::fprintf(stderr, "cannot write %s\n", kOut.c_str());
        return 1;
      }
      f.write(reinterpret_cast<const char *>(r.png.data()),
              static_cast<std::streamsize>(r.png.size()));
      if (!f) {
        std::fprintf(stderr, "short write on %s\n", kOut.c_str());
        return 1;
      }
    }
    std::printf("te %.0f ms   sample %.0f ms (%.2f s/it)   vae %.0f ms   -> %s\n",
                r.te_ms, r.sample_ms, r.sample_ms / 1000.0 / p.steps, r.vae_ms,
                kOut.c_str());

    // The terminal byte-identity gate: the sampler chain is bitwise and the VAE decode +
    // PNG encoder are PIL-identical, so the emitted PNG must equal the python fixture's
    // bytes (md5 equality follows).
    {
      std::ifstream ref_file(kBaseline, std::ios::binary);
      std::ifstream got_file(kOut, std::ios::binary);
      if (!ref_file || !got_file) {
        std::fprintf(stderr, "cannot reopen %s or %s\n", kBaseline.c_str(), kOut.c_str());
        return 1;
      }
      const std::vector<char> ref_bytes((std::istreambuf_iterator<char>(ref_file)),
                                        std::istreambuf_iterator<char>());
      const std::vector<char> got_bytes((std::istreambuf_iterator<char>(got_file)),
                                        std::istreambuf_iterator<char>());
      if (ref_bytes.size() != got_bytes.size() ||
          !std::equal(ref_bytes.begin(), ref_bytes.end(), got_bytes.begin())) {
        std::fprintf(stderr,
                     "PNG bytes diverge from %s (got %zu bytes, want %zu)\n",
                     kBaseline.c_str(), got_bytes.size(), ref_bytes.size());
        return 1;
      }
      std::printf("PNG byte-identical to %s\n", kBaseline.c_str());
    }

    // No SSIM leg here: byte identity already implies SSIM 1.0, so the python round
    // trip asserted nothing (audit round 2026-12-28). tools/align/compare.py stays for
    // `make align`, the human-facing acceptance flow.
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
