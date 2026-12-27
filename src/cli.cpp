#include "cli.h"

#include <stdexcept>

namespace draw {

GenArgs parse_gen(int argc, char **argv, bool dump_mode) {
  GenArgs a;
  for (int i = 0; i < argc; i++) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
      return argv[++i];
    };
    if (s == "-p" || s == "--prompt") a.prompt = next();
    else if (s == "-n" || s == "--negative") a.negative = next();
    else if (s == "--out-dir") a.out_dir = next();
    else if (s == "-o" || s == "--out") {
      if (dump_mode) a.out_dir = next();
      else a.out = next();
    }
    else if (s == "--width") a.width = std::stoi(next());
    else if (s == "--height") a.height = std::stoi(next());
    else if (s == "--steps") a.steps = std::stoi(next());
    else if (s == "--cfg") a.cfg = std::stod(next());
    else if (s == "--seed") a.seed = std::stoll(next());
    else if (s == "--side") a.side = std::stoi(next());
    else if (s == "--models-dir") a.models = next();
    else if (s == "--ref-image") a.ref_image = next();
    else if (s == "--device") a.device = next();
    else if (s == "--cuda-graph") a.cuda_graph = true;
    else if (s == "--model") a.model = next();
    else if (s == "--png-prompt-file") a.png_prompt_file = next();
    else throw std::runtime_error("unknown option " + s);
  }
  return a;
}

std::string dump_target(int argc, char **argv) {
  if (argc < 3) throw std::runtime_error("dump needs a target: tokens, te, dit, vae or sample");
  const std::string what = argv[2];
  if (what != "tokens" && what != "te" && what != "dit" && what != "vae" && what != "sample")
    throw std::runtime_error("unknown dump target " + what);
  return what;
}

bool known_command(const std::string &cmd) {
  return cmd == "gen" || cmd == "info" || cmd == "dump" || cmd == "serve";
}

}  // namespace draw
