// The img2img e2e acceptance (#1323): draw's reference-image pipeline vs ComfyUI's own
// ref workflow output (dump_sample.py --ref, grey1024, seed 42). PNG byte identity plus
// the sampler-latent bitwise gate; runs only under DRAW_E2E=1 like the txt2img e2e.
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include <nlohmann/json.hpp>

#include <stb_image_write.h>

#include "image.h"
#include "test_util.h"
#include "qwen_latent.h"
#include "pipeline.h"
#include "safetensors.h"

using namespace drawtest;

namespace {

std::string fixture_dir() {
  const char *env = std::getenv("DRAW_FIXTURE_DIR");
  return env && *env ? env : "tests/fixtures";
}

const std::string kBaseline = fixture_dir() + "/large/baseline_ref.png";
const std::string kOut = fixture_dir() + "/large/draw_baseline_ref.png";
const char *kRefImage = "/home/yliu/apps/ComfyUI/input/grey1024.png";
const std::string kRefLatent = fixture_dir() + "/large/fullref_latent.safetensors";

int steps_from_meta() {
  std::ifstream f(fixture_dir() + "/large/fullref_meta.json");
  if (!f) throw std::runtime_error("missing fixture: large/fullref_meta.json");
  return nlohmann::json::parse(f)["steps"].get<int>();
}

}  // namespace

int main() {
  if (std::getenv("DRAW_E2E") == nullptr) {
    std::printf("DRAW_E2E unset; skipping the e2e run\n");
    return 0;
  }
  try {
    std::ifstream probe(kBaseline);
    if (!probe) {
      std::fprintf(stderr, "missing fixture: %s (run tools/align/dump_sample.py --ref)\n",
                   kBaseline.c_str());
      return 1;
    }
    draw::SampleParams p;
    p.prompt = "动漫风格猫女头像特写，fluffy 银白色猫耳，琥珀色大眼睛，银白色长发，温柔微笑，精致脸庞，纯白色背景，高质量动漫插画";
    p.negative = "复杂背景，阴影，渐变，多个主体，文字，水印，低质量";
    p.ref_image = draw::load_png_rgb(kRefImage);
    p.width = static_cast<int>(p.ref_image.size(2));
    p.height = static_cast<int>(p.ref_image.size(1));
    p.steps = steps_from_meta();
    p.cfg = 2.5;
    p.seed = 42;
    const char *models = std::getenv("DRAW_MODELS_DIR");
    const std::string dir = models && *models ? models : "/home/yliu/apps/ComfyUI";
    draw::Pipeline pipeline(dir, dir + "/comfy/text_encoders/qwen25_tokenizer", draw::kCUDA);
    const draw::GenResult r = pipeline.generate(p);

    {
      std::ofstream f(kOut, std::ios::binary);
      if (!f) {
        std::fprintf(stderr, "cannot write %s\n", kOut);
        return 1;
      }
      f.write(reinterpret_cast<const char *>(r.png.data()),
              static_cast<std::streamsize>(r.png.size()));
    }
    std::printf("te %.0f ms   sample %.0f ms (%.2f s/it)   vae %.0f ms   -> %s\n",
                r.te_ms, r.sample_ms, r.sample_ms / 1000.0 / p.steps, r.vae_ms, kOut.c_str());

    // Terminal byte-identity gate (see test_pipeline.cpp): PNG must equal the python
    // fixture's bytes; SSIM below stays as the human-readable cross-check.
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
        std::fprintf(stderr, "PNG bytes diverge from %s (got %zu bytes, want %zu)\n",
                     kBaseline, got_bytes.size(), ref_bytes.size());
        return 1;
      }
      std::printf("PNG byte-identical to %s\n", kBaseline.c_str());
    }

    // No SSIM leg here: byte identity already implies SSIM 1.0 (audit round
    // 2026-12-28); compare.py stays available through `make align`.
    // The sampler trajectory is bitwise-reproducible: every DiT input (noise, sigmas,
    // conditioning, processed reference) matches the python run bit for bit and the Euler
    // update repeats the same op sequence. The python fixture stores the latent
    // round-tripped through process_out + renormalize (dump_sample.py:173), so the same
    // round trip is applied here before the bitwise comparison.
    {
      draw::SafeFile ref_fixture(kRefLatent);
      const at::Tensor cpu_mean =
          A(draw::QwenImage21Latent::mean(draw::kCPU, draw::DType::Float));
      const at::Tensor cpu_std = A(draw::QwenImage21Latent::std(draw::kCPU, draw::DType::Float));
      const at::Tensor round_tripped = (A(r.latent.cpu()) - cpu_mean) / cpu_std;
      if (!at::equal(round_tripped, A(ref_fixture.load("latent_raw")))) {
        const double err = (round_tripped.to(at::kFloat) - A(ref_fixture.load("latent_raw")))
                               .abs()
                               .max()
                               .item<double>();
        std::fprintf(stderr, "sampler latent diverged from the python reference (max abs %.6g)\n",
                     err);
        return 1;
      }
      std::printf("sampler latent bitwise == python reference\n");
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
