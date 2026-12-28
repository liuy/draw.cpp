// The draw binary's argument grammar, split out of main.cpp so tests/test_cli.cpp can
// pin it: round 1's review found the dump path parsing shifted argv by one slot and
// had drifted from its own usage text, and nothing linked against main.cpp could catch it.
#pragma once

#include <string>

namespace draw {

struct GenArgs {
  std::string prompt, negative;
  // The plan's CLI values are qwen21's defaults; parse_gen swaps hidream-o1's official
  // dev graph constants (2048/2048/28/1.0) in for gen flags the command line left out.
  int width = 1024, height = 1024, steps = 25;
  double cfg = 2.5;
  long long seed = 0;
  std::string out = "draw.png", models, device = "cuda";
  std::string out_dir;    // dump target directory
  int side = 8;           // dit/vae dump latent side
  std::string ref_image;  // --ref-image path; empty means txt2img
  bool cuda_graph = false;  // --cuda-graph; opt into per-branch graph capture (VRAM costly)
  // --model flux3-klein switches the pipeline family (qwen21 stays the default).
  std::string model = "qwen21";
  // --png-prompt-file: a file whose exact bytes ride the PNG as one tEXt "prompt" chunk
  // (SaveImage embeds the workflow json; the klein anchor's md5 includes it).
  std::string png_prompt_file;
  // --vae-decode untiled|tiled|auto: the klein VAE's decode leg (sampler.h's
  // VaeDecodeMode). The string stays raw here; parse_vae_decode owns the vocabulary.
  std::string vae_decode = "auto";
};

/** Parses the option tail of `gen` (or of `dump`, with dump_mode). In dump mode -o/--out
 *  names the output directory, same as --out-dir. Throws on unknown options and on
 *  flags whose value is missing. */
GenArgs parse_gen(int argc, char **argv, bool dump_mode = false);

/** The dump target (argv[2]; the caller has already matched argv[1] == "dump"). */
std::string dump_target(int argc, char **argv);

/** True for every subcommand main() dispatches (gen / info / dump / serve, plan D6). */
bool known_command(const std::string &cmd);

}  // namespace draw
