// draw-server: the HTTP entry point. --port 0 binds an ephemeral port and prints
// DRAW_SERVER_PORT=<n> on stdout, which is how the e2e test finds it.
#include <cstdio>
#include <string>

#include "serve.h"

int main(int argc, char **argv) {
  std::string host = "127.0.0.1";
  std::string models = "/home/yliu/apps/ComfyUI";
  int port = 8190;
  for (int i = 1; i < argc; i++) {
    const std::string s = argv[i];
    const auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", s.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (s == "--host") host = next();
    else if (s == "--port") port = std::stoi(next());
    else if (s == "--models-dir") models = next();
    else {
      std::fprintf(stderr, "unknown option %s\n", s.c_str());
      return 2;
    }
  }
  return draw::serve(models, models + "/comfy/text_encoders/qwen25_tokenizer", host, port);
}
