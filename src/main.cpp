// draw's CLI: gen / info / dump (and serve, once step 10 wires it). The real parameter
// defaults live here per plan step 6: cfg 2.5 / seed 0 for the CLI, because the sampler's
// own defaults are sentinels that must never be silently misused.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

#include <nlohmann/json.hpp>
#include <stb_image_write.h>

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include "pipeline.h"
#include "safetensors.h"
#include "te.h"
#include "text_encode.h"
#include "version.h"

namespace {

const char *kDefaultModelsDir = "/home/yliu/apps/ComfyUI";

// Same resolution as Pipeline: a dir that directly holds the three kinds, or a ComfyUI
// tree with them under models/.
std::string weights_root(const std::string &dir) {
  struct stat st = {};
  if (::stat((dir + "/diffusion_models").c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return dir;
  return dir + "/models";
}

std::string models_dir(const std::string &flag) {
  // Distribution layout first: a ./models directory ships the weights with the binaries.
  struct stat st = {};
  if (::stat("models", &st) == 0 && S_ISDIR(st.st_mode)) return "models";
  if (!flag.empty()) return flag;
  const char *env = std::getenv("DRAW_MODELS_DIR");
  return env && *env ? env : kDefaultModelsDir;
}

std::string tokenizer_dir(const std::string &models) { return models + "/comfy/text_encoders/qwen25_tokenizer"; }

std::string read_text_arg(const std::string &path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

nlohmann::json workflow_prompts() {
  // The acceptance prompts live in the txt2img workflow copy; every dump and the e2e
  // compare condition on the same text.
  std::ifstream f("tests/fixtures/workflow_txt2img.json");
  if (!f) throw std::runtime_error("run from the repo root: tests/fixtures/workflow_txt2img.json missing");
  nlohmann::json wf = nlohmann::json::parse(f);
  for (const auto &[id, node] : wf.items()) {
    if (node["class_type"] == "TextEncodeQwenImage21") {
      return {{"prompt", node["inputs"]["prompt"]}, {"negative", node["inputs"]["negative_prompt"]}};
    }
  }
  throw std::runtime_error("workflow has no TextEncodeQwenImage21 node");
}

void usage() {
  std::printf(
      "draw %s - Qwen-Image-2.1 image generation\n"
      "usage:\n"
      "  draw gen -p PROMPT [-n NEG] [-o out.png] [--width N] [--height N]\n"
      "             [--steps N] [--cfg F] [--seed N] [--models-dir DIR] [--device D]\n"
      "  draw info [--models-dir DIR]\n"
      "  draw dump {tokens,te,dit,vae,sample} --out DIR [same gen options]\n"
      "  draw serve [--host H --port N]\n",
      draw::kVersion);
}

struct GenArgs {
  std::string prompt, negative;
  int width = 1024, height = 1024, steps = 25;
  double cfg = 2.5;
  int64_t seed = 0;
  std::string out = "draw.png", models, device = "cuda";
  std::string out_dir;  // dump only
  int side = 8;         // dit dump latent side
};

GenArgs parse_gen(int argc, char **argv) {
  GenArgs a;
  for (int i = 0; i < argc; i++) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
      return argv[++i];
    };
    if (s == "-p" || s == "--prompt") a.prompt = next();
    else if (s == "-n" || s == "--negative") a.negative = next();
    else if (s == "-o" || s == "--out") a.out = next();
    else if (s == "--out-dir") a.out_dir = next();
    else if (s == "--width") a.width = std::stoi(next());
    else if (s == "--height") a.height = std::stoi(next());
    else if (s == "--steps") a.steps = std::stoi(next());
    else if (s == "--cfg") a.cfg = std::stod(next());
    else if (s == "--seed") a.seed = std::stoll(next());
    else if (s == "--side") a.side = std::stoi(next());
    else if (s == "--models-dir") a.models = next();
    else if (s == "--device") a.device = next();
    else throw std::runtime_error("unknown option " + s);
  }
  return a;
}

void cmd_info(const std::string &models) {
  std::printf("draw %s\n", draw::kVersion);
  std::printf("cuda available: %d\n", static_cast<int>(at::cuda::is_available()));
  const std::string root = weights_root(models);
  const char *files[] = {"diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                         "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                         "vae/qwen_image_2.1_vae_bf16.safetensors"};
  for (const char *f : files) {
    const std::string path = root + "/" + f;
    struct stat st = {};
    if (::stat(path.c_str(), &st) == 0) {
      std::printf("ok   %-64s %8.2f GB\n", f, static_cast<double>(st.st_size) / 1e9);
    } else {
      std::printf("MISS %s\n", path.c_str());
    }
  }
  // Architecture constants and the phased VRAM budget (plan D4).
  std::printf(
      "arch: DiT 32 blocks x (4096 inner, 32 heads x 128), TE Qwen3-VL-8B 36 layers fp32, "
      "Wan 2.2 VAE bf16\n"
      "VRAM budget (peak = one component): TE stream <3 GB, DiT ~9 GB, VAE ~3 GB\n");
}

void cmd_gen(GenArgs a) {
  draw::SampleParams p;
  p.prompt = a.prompt;
  p.negative = a.negative;
  p.width = a.width;
  p.height = a.height;
  p.steps = a.steps;
  p.cfg = a.cfg;
  p.seed = a.seed;
  draw::Pipeline pipeline(models_dir(a.models), tokenizer_dir(models_dir(a.models)),
                          at::Device(a.device == "cpu" ? at::kCPU : at::kCUDA));
  const draw::GenResult r = pipeline.generate(p);
  const std::string &path = a.out;
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + a.out);
  f.write(reinterpret_cast<const char *>(r.png.data()),
          static_cast<std::streamsize>(r.png.size()));
  if (!f) throw std::runtime_error("short write on " + a.out);
  std::printf("seed %lld  te %.0f ms  sample %.0f ms (%.2f s/it)  vae %.0f ms  -> %s\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, a.steps), r.vae_ms, a.out.c_str());
}

void cmd_dump_tokens(GenArgs a, const nlohmann::json &prompts, const std::string &models) {
  draw::Qwen2Tokenizer tok(tokenizer_dir(models));
  nlohmann::json out;
  out["positive"] = draw::tokenize_prompt(tok, prompts["prompt"]);
  out["negative"] = draw::tokenize_prompt(tok, prompts["negative"]);
  out["template"] = draw::kT2ITemplate;
  std::ofstream f(a.out_dir + "/tokens.json");
  f << out.dump(1) << "\n";
  std::printf("wrote %s/tokens.json\n", a.out_dir.c_str());
}

void cmd_dump_te(GenArgs a, const nlohmann::json &prompts, const std::string &models) {
  const std::string m = models_dir(a.models);
  draw::SafeFile wf(m + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
  draw::TEConfig cfg;
  draw::Qwen3VL8B te(cfg, at::kCUDA, wf);
  draw::Qwen2Tokenizer tok(tokenizer_dir(m));
  const auto pos_ids = draw::tokenize_prompt(tok, prompts["prompt"]);
  const auto neg_ids = draw::tokenize_prompt(tok, prompts["negative"]);
  auto pos = te.encode(pos_ids, {0, 18, 35});
  auto neg = te.encode(neg_ids);
  draw::save_safetensors(a.out_dir + "/te.safetensors",
                         {{"context_pos", draw::te_slice_context(pos.hidden, pos_ids).cpu()},
                          {"context_neg", draw::te_slice_context(neg.hidden, neg_ids).cpu()},
                          {"prelayer_pos", pos.prelayers.cpu()}});
  std::printf("wrote %s/te.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_dit(GenArgs a, const nlohmann::json &prompts, const std::string &models) {
  const std::string m = models_dir(a.models);
  draw::SafeFile tw(m + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
  draw::SafeFile dw(m + "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");
  draw::TEConfig tcfg;
  draw::Qwen3VL8B te(tcfg, at::kCUDA, tw);
  draw::Qwen2Tokenizer tok(tokenizer_dir(m));
  const auto pos_ids = draw::tokenize_prompt(tok, prompts["prompt"]);
  at::Tensor context = draw::te_slice_context(te.encode(pos_ids).hidden, pos_ids).to(at::kBFloat16);

  const int64_t side = a.side;
  draw::DiTConfig cfg;
  draw::DiT dit(cfg, at::kCUDA, dw);
  at::manual_seed(99);
  at::Tensor x = at::randn({1, 64, side, side}, at::TensorOptions().dtype(at::kFloat))
                     .to(at::kBFloat16)
                     .to(at::kCUDA);
  at::Tensor t = at::full({1}, 1.0, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  at::Tensor out = dit.forward(x, t, context);
  auto seq = dit.build_sequence(x, context, {}, {});
  draw::save_safetensors(a.out_dir + "/dit_step.safetensors",
                         {{"x", x.cpu()},
                          {"timesteps", t.cpu().to(at::kBFloat16)},
                          {"context", context.cpu()},
                          {"out", out.cpu()},
                          {"pe", seq.pe.cpu()},
                          {"hidden", seq.hidden.cpu()},
                          {"mask0", seq.segments[0].mask.to(at::kByte).cpu()}});
  std::printf("wrote %s/dit_step.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_vae(GenArgs a, const std::string &models) {
  const std::string m = models_dir(a.models);
  draw::SafeFile f(m + "/vae/qwen_image_2.1_vae_bf16.safetensors");
  draw::VAEConfig cfg;
  draw::VAE vae(cfg, at::kCUDA, f);
  at::manual_seed(42);
  at::Tensor latent = at::randn({1, 64, a.side, a.side}, at::TensorOptions().dtype(at::kFloat));
  at::Tensor image = vae.decode(latent).to(at::kFloat).cpu();
  draw::save_safetensors(a.out_dir + "/vae.safetensors",
                         {{"latent", latent}, {"image", image}});
  std::printf("wrote %s/vae.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_sample(GenArgs a, const nlohmann::json &prompts, const std::string &models) {
  draw::SampleParams p;
  p.prompt = prompts["prompt"];
  p.negative = prompts["negative"];
  p.width = a.width;
  p.height = a.height;
  p.steps = a.steps;
  p.cfg = a.cfg;
  p.seed = a.seed;
  draw::Pipeline pipeline(models_dir(a.models), tokenizer_dir(models_dir(a.models)), at::kCUDA);
  const draw::GenResult r = pipeline.generate(p);
  const std::string png = a.out_dir + "/sample.png";
  std::ofstream f(png, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + png);
  f.write(reinterpret_cast<const char *>(r.png.data()),
          static_cast<std::streamsize>(r.png.size()));
  if (!f) throw std::runtime_error("short write on " + png);
  draw::save_safetensors(a.out_dir + "/sample.safetensors",
                         {{"latent_raw", r.latent_raw.cpu()}, {"latent", r.latent.cpu()}});
  std::printf("wrote %s/sample.png, %s/sample.safetensors\n", a.out_dir.c_str(), a.out_dir.c_str());
}

void cmd_dump(int argc, char **argv) {
  if (argc < 4 || std::string(argv[2]) != "dump") throw std::runtime_error("not a dump command");
  const std::string what = argv[3];
  GenArgs a = parse_gen(argc - 4, argv + 4);
  if (a.out_dir.empty()) throw std::runtime_error("dump needs --out DIR");
  std::filesystem::create_directories(a.out_dir);
  const nlohmann::json prompts = workflow_prompts();
  const std::string m = models_dir(a.models);
  if (what == "tokens") cmd_dump_tokens(a, prompts, m);
  else if (what == "te") cmd_dump_te(a, prompts, m);
  else if (what == "dit") cmd_dump_dit(a, prompts, m);
  else if (what == "vae") cmd_dump_vae(a, m);
  else if (what == "sample") cmd_dump_sample(a, prompts, m);
  else throw std::runtime_error("unknown dump target " + what);
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      usage();
      return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "info") {
      cmd_info(models_dir(""));
      return 0;
    }
    if (cmd == "gen") {
      cmd_gen(parse_gen(argc - 2, argv + 2));
      return 0;
    }
    if (cmd == "dump") {
      cmd_dump(argc, argv);
      return 0;
    }
    if (cmd == "serve") {
      std::fprintf(stderr, "serve: not built (step 10)\n");
      return 1;
    }
    usage();
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
