#include <cstdio>
#include <string>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "version.h"

namespace {

void usage() {
  std::printf(
      "draw %s - Qwen-Image-2.1 image generation\n"
      "usage:\n"
      "  draw gen -p PROMPT [-n NEG] [-o out.png] [--width N] [--height N]\n"
      "             [--steps N] [--cfg F] [--seed N] [--models-dir DIR] [--device D]\n"
      "  draw info\n"
      "  draw dump {tokens,te,dit,vae,sample} --out DIR\n"
      "  draw serve [--host H --port N]\n",
      draw::kVersion);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    usage();
    return 1;
  }
  const std::string cmd = argv[1];
  if (cmd == "info") {
    std::printf("draw %s\n", draw::kVersion);
    std::printf("cuda available: %d\n", static_cast<int>(at::cuda::is_available()));
    return 0;
  }
  usage();
  return 1;
}
