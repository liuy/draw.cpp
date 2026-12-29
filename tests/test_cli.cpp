// The CLI grammar, pinned: round 1's review found the dump path parsing argv shifted by
// one slot (the dump command never worked), a --out/--out-dir mismatch against the usage
// text, and no serve dispatch — none of which anything linked against main.cpp could
// catch. cli.cpp holds the grammar now; these tests are the tripwire.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>



#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.h"
#include "draw_core/sampler.h"

namespace {

/** argv array pointing at stable storage for the lifetime of the returned value. */
char **argv_of(const std::vector<std::string> &args) {
  static std::vector<std::string> store;
  static std::vector<char *> ptrs;
  store = args;
  ptrs.clear();
  for (const std::string &s : store) ptrs.push_back(const_cast<char *>(s.c_str()));
  ptrs.push_back(nullptr);
  return ptrs.data();
}

}  // namespace

TEST_CASE("gen defaults are the plan's CLI values") {
  char **argv = argv_of({"draw", "gen"});
  const draw::GenArgs a = draw::parse_gen(0, argv + 2);
  CHECK_EQ(a.prompt, "");
  CHECK_EQ(a.negative, "");
  CHECK_EQ(a.width, 1024);
  CHECK_EQ(a.height, 1024);
  CHECK_EQ(a.steps, 25);
  CHECK_EQ(a.cfg, doctest::Approx(2.5));
  CHECK_EQ(a.seed, 0);
  CHECK_EQ(a.out, "draw.png");
  CHECK_EQ(a.device, "cuda");
  CHECK_EQ(a.side, 8);
  CHECK_EQ(a.out_dir, "");
}

TEST_CASE("gen flags parse into their fields") {
  char **argv = argv_of({"draw", "gen", "-p", "cat", "-n", "dog", "-o", "/tmp/x.png",
                         "--width", "512", "--height", "768", "--steps", "10", "--cfg",
                         "1.5", "--seed", "42", "--models-dir", "/m", "--device", "cpu"});
  const draw::GenArgs a = draw::parse_gen(20, argv + 2);
  CHECK_EQ(a.prompt, "cat");
  CHECK_EQ(a.negative, "dog");
  CHECK_EQ(a.out, "/tmp/x.png");
  CHECK_EQ(a.width, 512);
  CHECK_EQ(a.height, 768);
  CHECK_EQ(a.steps, 10);
  CHECK_EQ(a.cfg, doctest::Approx(1.5));
  CHECK_EQ(a.seed, 42);
  CHECK_EQ(a.models, "/m");
  CHECK_EQ(a.device, "cpu");
  CHECK_EQ(a.out_dir, "");
  CHECK_FALSE(a.cuda_graph);
}

TEST_CASE("--cuda-graph defaults off and parses as a valueless flag") {
  char **argv = argv_of({"draw", "gen", "-p", "cat", "--cuda-graph"});
  const draw::GenArgs a = draw::parse_gen(3, argv + 2);
  CHECK(a.cuda_graph);
}

TEST_CASE("--vae-decode defaults to auto and parses its three modes") {
  char **argv = argv_of({"draw", "gen", "-p", "cat"});
  CHECK_EQ(draw::parse_gen(2, argv + 2).vae_decode, "auto");

  for (const char *mode : {"untiled", "tiled", "auto"}) {
    char **one = argv_of({"draw", "gen", "-p", "cat", "--vae-decode", mode});
    CHECK_EQ(draw::parse_gen(4, one + 2).vae_decode, std::string(mode));
  }
}

TEST_CASE("parse_vae_decode maps the three modes and rejects everything else") {
  CHECK(draw::parse_vae_decode("untiled") == draw::VaeDecodeMode::Untiled);
  CHECK(draw::parse_vae_decode("tiled") == draw::VaeDecodeMode::Tiled);
  CHECK(draw::parse_vae_decode("auto") == draw::VaeDecodeMode::Auto);
  CHECK_THROWS_AS(draw::parse_vae_decode("fast"), std::runtime_error);
  CHECK_THROWS_AS(draw::parse_vae_decode(""), std::runtime_error);
}

TEST_CASE("a hidream-o1 gen resolves unset flags to the official dev graph defaults") {
  char **argv = argv_of({"draw", "gen", "--model", "hidream-o1"});
  const draw::GenArgs a = draw::parse_gen(2, argv + 2);
  CHECK_EQ(a.width, 2048);
  CHECK_EQ(a.height, 2048);
  CHECK_EQ(a.steps, 28);
  CHECK_EQ(a.cfg, doctest::Approx(1.0));
}

TEST_CASE("explicit gen flags beat the hidream-o1 family defaults") {
  // --width ahead of --model pins the resolution order too: --model may sit anywhere.
  char **argv = argv_of({"draw", "gen", "--width", "1024", "--model", "hidream-o1",
                         "--steps", "10", "--cfg", "2.5"});
  const draw::GenArgs a = draw::parse_gen(8, argv + 2);
  CHECK_EQ(a.width, 1024);
  CHECK_EQ(a.height, 2048);
  CHECK_EQ(a.steps, 10);
  CHECK_EQ(a.cfg, doctest::Approx(2.5));
}

TEST_CASE("a flux3-klein-base gen resolves unset flags to the official base defaults") {
  // The official base workflow's KSampler widget row: 50 steps at cfg 4.0 (real CFG,
  // unlike the distilled 16/1.0); the shared diffusion subgraph keeps 1024^2.
  char **argv = argv_of({"draw", "gen", "--model", "flux3-klein-base"});
  const draw::GenArgs a = draw::parse_gen(2, argv + 2);
  CHECK_EQ(a.width, 1024);
  CHECK_EQ(a.height, 1024);
  CHECK_EQ(a.steps, 50);
  CHECK_EQ(a.cfg, doctest::Approx(4.0));
}

TEST_CASE("explicit gen flags beat the flux3-klein-base family defaults") {
  char **argv = argv_of({"draw", "gen", "--model", "flux3-klein-base", "--steps", "20",
                         "--cfg", "1.0"});
  const draw::GenArgs a = draw::parse_gen(6, argv + 2);
  CHECK_EQ(a.steps, 20);
  CHECK_EQ(a.cfg, doctest::Approx(1.0));
}

TEST_CASE("dump mode keeps the qwen21 struct defaults even with --model hidream-o1") {
  char **argv = argv_of({"draw", "dump", "sample", "--model", "hidream-o1"});
  const draw::GenArgs a = draw::parse_gen(2, argv + 3, true);
  CHECK_EQ(a.width, 1024);
  CHECK_EQ(a.height, 1024);
  CHECK_EQ(a.steps, 25);
  CHECK_EQ(a.cfg, doctest::Approx(2.5));
}

TEST_CASE("dump mode routes -o/--out and --out-dir into out_dir") {
  char **argv = argv_of({"draw", "dump", "dit", "--out-dir", "/tmp/a", "--side", "16"});
  const draw::GenArgs a = draw::parse_gen(4, argv + 3, true);
  CHECK_EQ(a.out_dir, "/tmp/a");
  CHECK_EQ(a.side, 16);
  CHECK_EQ(a.out, "draw.png");  // gen's -o must not leak into dump mode

  char **alias = argv_of({"draw", "dump", "vae", "-o", "/tmp/b"});
  const draw::GenArgs b = draw::parse_gen(2, alias + 3, true);
  CHECK_EQ(b.out_dir, "/tmp/b");

  char **gen_out = argv_of({"draw", "gen", "--out", "/tmp/c.png"});
  const draw::GenArgs c = draw::parse_gen(2, gen_out + 2);
  CHECK_EQ(c.out, "/tmp/c.png");
  CHECK_EQ(c.out_dir, "");
}

TEST_CASE("dump without --out-dir is rejected") {
  char **argv = argv_of({"draw", "dump", "tokens"});
  const draw::GenArgs a = draw::parse_gen(0, argv + 3, true);
  CHECK_EQ(a.out_dir, "");
  CHECK_THROWS_AS(draw::dump_target(2, argv), std::runtime_error);
}

TEST_CASE("parse_gen rejects unknown options and dangling flags") {
  char **unknown = argv_of({"draw", "gen", "--frobnicate", "1"});
  CHECK_THROWS_AS(draw::parse_gen(2, unknown + 2), std::runtime_error);

  char **dangling = argv_of({"draw", "gen", "--seed"});
  CHECK_THROWS_AS(draw::parse_gen(1, dangling + 2), std::runtime_error);

  // dump mode keeps gen's option set: --out-dir works, --side works, junk still throws.
  char **dump_unknown = argv_of({"draw", "dump", "te", "--frobnicate", "1"});
  CHECK_THROWS_AS(draw::parse_gen(2, dump_unknown + 3, true), std::runtime_error);
}

TEST_CASE("dump_target reads argv[2] and validates the target list") {
  for (const char *what : {"tokens", "te", "dit", "vae", "sample"}) {
    char **argv = argv_of({"draw", "dump", what, "--out-dir", "/tmp/x"});
    CHECK_EQ(draw::dump_target(5, argv), std::string(what));
  }
  char **bad = argv_of({"draw", "dump", "weights"});
  CHECK_THROWS_AS(draw::dump_target(3, bad), std::runtime_error);
  char **missing = argv_of({"draw", "dump"});
  CHECK_THROWS_AS(draw::dump_target(2, missing), std::runtime_error);
}

TEST_CASE("known commands include the serve alias and nothing else") {
  CHECK(draw::known_command("gen"));
  CHECK(draw::known_command("info"));
  CHECK(draw::known_command("dump"));
  CHECK(draw::known_command("serve"));
  CHECK_FALSE(draw::known_command(""));
  CHECK_FALSE(draw::known_command("server"));
  CHECK_FALSE(draw::known_command("genx"));
}
