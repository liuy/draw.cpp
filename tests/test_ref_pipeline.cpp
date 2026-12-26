// The img2img e2e acceptance (#1323): draw's reference-image pipeline vs ComfyUI's own
// ref workflow output (dump_sample.py --ref, grey1024, seed 42, 25 steps). SSIM >= 0.95.
// Runs only under DRAW_E2E=1 like the txt2img e2e.
#include <cstdlib>
#include <cstdio>
#include <fstream>

#include <stb_image_write.h>

#include "image.h"
#include "pipeline.h"

namespace {

const char *kBaseline = "tests/fixtures/large/baseline_ref.png";
const char *kOut = "tests/fixtures/large/draw_baseline_ref.png";
const char *kRefImage = "/home/yliu/apps/ComfyUI/input/grey1024.png";

}  // namespace

int main() {
  if (std::getenv("DRAW_E2E") == nullptr) {
    std::printf("DRAW_E2E unset; skipping the e2e run\n");
    return 0;
  }
  try {
    std::ifstream probe(kBaseline);
    if (!probe) {
      std::fprintf(stderr, "missing fixture: %s (run tools/align/dump_sample.py --ref)\n", kBaseline);
      return 1;
    }
    draw::SampleParams p;
    p.prompt = "动漫风格猫女头像特写，fluffy 银白色猫耳，琥珀色大眼睛，银白色长发，温柔微笑，精致脸庞，纯白色背景，高质量动漫插画";
    p.negative = "复杂背景，阴影，渐变，多个主体，文字，水印，低质量";
    p.ref_image = draw::load_png_rgb(kRefImage);
    p.width = static_cast<int>(p.ref_image.size(2));
    p.height = static_cast<int>(p.ref_image.size(1));
    p.steps = 25;
    p.cfg = 2.5;
    p.seed = 42;
    const char *models = std::getenv("DRAW_MODELS_DIR");
    const std::string dir = models && *models ? models : "/home/yliu/apps/ComfyUI";
    draw::Pipeline pipeline(dir, dir + "/comfy/text_encoders/qwen25_tokenizer", at::kCUDA);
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
                r.te_ms, r.sample_ms, r.sample_ms / 1000.0 / p.steps, r.vae_ms, kOut);

    std::string py = "/home/yliu/apps/ComfyUI/venv214/bin/python";
    if (const char *env = std::getenv("DRAW_PYTHON")) py = env;
    const std::string cmd =
        std::string(py) + " tools/align/compare.py --ref " + kBaseline + " --got " + kOut +
        " --ssim 0.95";
    std::printf("+ %s\n", cmd.c_str());
    const int rc = std::system(cmd.c_str());
    if (rc != 0) {
      std::fprintf(stderr, "SSIM check failed\n");
      return 1;
    }
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
