#include "cli.h"

#include <stdexcept>

namespace draw {

GenArgs parse_gen(int argc, char **argv, bool dump_mode) {
  GenArgs a;
  bool width_set = false, height_set = false, steps_set = false, cfg_set = false;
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
    else if (s == "--width") { a.width = std::stoi(next()); width_set = true; }
    else if (s == "--height") { a.height = std::stoi(next()); height_set = true; }
    else if (s == "--steps") { a.steps = std::stoi(next()); steps_set = true; }
    else if (s == "--cfg") { a.cfg = std::stod(next()); cfg_set = true; }
    else if (s == "--seed") a.seed = std::stoll(next());
    else if (s == "--side") a.side = std::stoi(next());
    else if (s == "--models-dir") a.models = next();
    else if (s == "--ref-image") a.ref_image = next();
    else if (s == "--device") a.device = next();
    else if (s == "--cuda-graph") a.cuda_graph = true;
    else if (s == "--model") a.model = next();
    else if (s == "--png-prompt-file") a.png_prompt_file = next();
    else if (s == "--vae-decode") a.vae_decode = next();
    else throw std::runtime_error("unknown option " + s);
  }
  // The struct's plan values are qwen21's defaults; a hidream-o1 gen that left the
  // flags out picks the official dev graph's constants instead (the usage text
  // documents them). Resolution runs after the loop so --model may sit anywhere, and
  // an explicit flag always wins - --cfg 2.5 still reaches the pipeline's own
  // rejection rather than being silently overridden. dump keeps the struct values:
  // its targets are qwen21-only (fixed weight paths) and ignore a.model.
  if (!dump_mode && a.model == "hidream-o1") {
    if (!width_set) a.width = 2048;
    if (!height_set) a.height = 2048;
    if (!steps_set) a.steps = 28;
    if (!cfg_set) a.cfg = 1.0;
  }
  // The official base workflow's diffusion subgraph: KSampler 50 steps at cfg 4.0 (real
  // CFG - the distilled 16/1.0 stays on the shared struct defaults above).
  if (!dump_mode && a.model == "flux3-klein-base") {
    if (!steps_set) a.steps = 50;
    if (!cfg_set) a.cfg = 4.0;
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
