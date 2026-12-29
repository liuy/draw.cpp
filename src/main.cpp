// draw's CLI: gen / info / dump / serve (one binary; the HTTP loop is plan D6).
// The real parameter defaults live here per plan step 6:
// cfg 2.5 / seed 0 for the CLI, because the sampler's own defaults are sentinels that
// must never be silently misused. The grammar itself is in cli.cpp (testable).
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

#include "cli.h"
#include "image.h"
#include "pipeline.h"
#include "compat.h"
#include "rng.h"
#include "safetensors.h"
#include "serve.h"
#include "te.h"
#include "text_encode.h"
#include "version.h"
#include "create.h"

namespace {

using draw::GenArgs;

const char *kDefaultModelsDir = "/home/yliu/apps/ComfyUI";

std::string models_dir(const std::string &flag) {
  // Explicit overrides always win (same rule as the CLI flags): a named tree is a
  // statement of intent, and the ./models staging tree this repo keeps must not
  // shadow it - that tree carries only part of the weights (the flux3/O1 downloads),
  // so a shadowed override makes the qwen21 pipeline fail to open its TE.
  if (!flag.empty()) return flag;
  const char *env = std::getenv("DRAW_MODELS_DIR");
  if (env && *env) return env;
  // Distribution layout: a ./models directory ships the weights with the binaries.
  struct stat st = {};
  if (::stat("models", &st) == 0 && S_ISDIR(st.st_mode)) return "models";
  return kDefaultModelsDir;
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
      "draw %s - Qwen-Image-2.1 / FLUX.3 Klein / HiDream-O1 image generation\n"
      "usage:\n"
      "  draw gen -p PROMPT [-n NEG] [-o out.png] [--width N] [--height N]\n"
      "             [--steps N] [--cfg F] [--seed N] [--ref-image PATH]\n"
      "             [--model qwen21|flux3-klein|flux3-klein-base|hidream-o1] [--png-prompt-file PATH]\n"
      "             [--vae-decode untiled|tiled|auto] [--models-dir DIR] [--device D] [--cuda-graph]\n"
      "  draw info [--models-dir DIR]\n"
      "  draw dump {tokens,te,dit,vae,sample} --out-dir DIR [same gen options]\n"
      "  draw serve [--host H --port N] [--models-dir DIR] [--cuda-graph]\n"
      "hidream-o1: official dev defaults --width 2048 --height 2048 --steps 28 --cfg 1.0\n"
      "flux3-klein-base: official base defaults --steps 50 --cfg 4.0\n"
      "--vae-decode (klein VAE): untiled|tiled|auto, default auto = untiled first, decode_tiled on OOM\n",
      draw::kVersion);
}

void cmd_info(const std::string &models) {
  std::printf("draw %s\n", draw::kVersion);
  std::printf("cuda available: %d\n", static_cast<int>(at::cuda::is_available()));
  const std::string root = draw::weights_root(models);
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

void cmd_gen(const GenArgs &a) {
  draw::set_cuda_graph_enabled(a.cuda_graph);
  draw::SampleParams p;
  p.prompt = a.prompt;
  p.negative = a.negative;
  p.width = a.width;
  p.height = a.height;
  p.steps = a.steps;
  p.cfg = a.cfg;
  p.seed = a.seed;
  p.vae_decode = draw::parse_vae_decode(a.vae_decode);
  if (!a.png_prompt_file.empty()) {
    // The exact bytes ride the PNG as one tEXt chunk; the klein anchor's md5 covers it.
    p.png_text = {{"prompt", read_text_arg(a.png_prompt_file)}};
  }
  if (!a.ref_image.empty()) {
    p.ref_image = draw::load_png_rgb(a.ref_image);
    p.width = static_cast<int>(p.ref_image.size(2));
    p.height = static_cast<int>(p.ref_image.size(1));
  }
  draw::Pipeline pipeline(models_dir(a.models), tokenizer_dir(models_dir(a.models)),
                          at::Device(a.device == "cpu" ? at::kCPU : at::kCUDA), a.model);
  const draw::GenResult r = pipeline.generate(p);
  const std::string &path = a.out;
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + a.out);
  f.write(reinterpret_cast<const char *>(r.png.data()),
          static_cast<std::streamsize>(r.png.size()));
  if (!f) throw std::runtime_error("short write on " + a.out);
  if (a.model == "hidream-o1") {
    // No TE/VAE weights in this family: t2i's conditioning is tokenizer-only and the
    // decode is the pixel remap; i2i adds the ref chain + ViT tower as a cond phase.
    if (r.te_ms > 0.0) {
      std::printf("seed %lld  cond %.0f ms  sample %.0f ms (%.2f s/it)  -> %s\n",
                  static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
                  r.sample_ms / 1000.0 / std::max(1, a.steps), a.out.c_str());
    } else {
      std::printf("seed %lld  sample %.0f ms (%.2f s/it)  -> %s\n",
                  static_cast<long long>(r.seed), r.sample_ms,
                  r.sample_ms / 1000.0 / std::max(1, a.steps), a.out.c_str());
    }
    return;
  }
  std::printf("seed %lld  te %.0f ms  sample %.0f ms (%.2f s/it)  vae %.0f ms  -> %s\n",
              static_cast<long long>(r.seed), r.te_ms, r.sample_ms,
              r.sample_ms / 1000.0 / std::max(1, a.steps), r.vae_ms, a.out.c_str());
}

void cmd_dump_tokens(const GenArgs &a, const nlohmann::json &prompts, const std::string &models) {
  draw::Qwen2Tokenizer tok(tokenizer_dir(models));
  nlohmann::json out;
  out["positive"] = draw::tokenize_prompt(tok, prompts["prompt"]);
  out["negative"] = draw::tokenize_prompt(tok, prompts["negative"]);
  out["template"] = draw::kT2ITemplate;
  std::ofstream f(a.out_dir + "/tokens.json");
  f << out.dump(1) << "\n";
  std::printf("wrote %s/tokens.json\n", a.out_dir.c_str());
}

void cmd_dump_te(const GenArgs &a, const nlohmann::json &prompts, const std::string &models) {
  const std::string m = models_dir(a.models);
  draw::SafeFile wf(draw::weights_root(m) + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
  draw::TEConfig cfg;
  draw::Qwen3VL8B te(cfg, draw::compat::from_aten_device(at::kCUDA), wf);
  draw::Qwen2Tokenizer tok(tokenizer_dir(m));
  const auto pos_ids = draw::tokenize_prompt(tok, prompts["prompt"]);
  const auto neg_ids = draw::tokenize_prompt(tok, prompts["negative"]);
  auto [pos, neg] = te.encode_pair(pos_ids, neg_ids, {0, 18, 35}, {});
  std::map<std::string, draw::Tensor> te_dump;
  te_dump.emplace("context_pos", draw::te_slice_context(pos.hidden, pos_ids).cpu());
  te_dump.emplace("context_neg", draw::te_slice_context(neg.hidden, neg_ids).cpu());
  te_dump.emplace("prelayer_pos", pos.prelayers.cpu());
  draw::save_safetensors(a.out_dir + "/te.safetensors", te_dump);
  std::printf("wrote %s/te.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_dit(const GenArgs &a, const nlohmann::json &prompts, const std::string &models) {
  draw::set_cuda_graph_enabled(a.cuda_graph);
  const std::string m = models_dir(a.models);
  const std::string root = draw::weights_root(m);
  draw::SafeFile tw(root + "/text_encoders/qwen3vl_8b_int8_convrot.safetensors");
  draw::SafeFile dw(root + "/diffusion_models/qwen_image_2.1_int8_convrot.safetensors");
  draw::TEConfig tcfg;
  draw::Qwen3VL8B te(tcfg, draw::compat::from_aten_device(at::kCUDA), tw);
  draw::Qwen2Tokenizer tok(tokenizer_dir(m));
  const auto pos_ids = draw::tokenize_prompt(tok, prompts["prompt"]);
  at::Tensor context = draw::compat::to_aten(draw::te_slice_context(te.encode(pos_ids).hidden,
                                                                   pos_ids))
                            .to(at::kBFloat16);

  const int64_t side = a.side;
  draw::DiTConfig cfg;
  draw::DiT dit(cfg, at::kCUDA, dw);
  at::manual_seed(99);
  at::Tensor x = draw::rng_randn_cpu({1, 64, side, side})
                     .to(at::kBFloat16)
                     .to(at::kCUDA);
  at::Tensor t = draw::create_full({1}, 1.0, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));
  at::Tensor out = dit.forward(x, t, context);
  auto seq = dit.build_sequence(x, context, {}, {});
  std::map<std::string, draw::Tensor> dit_dump;
  dit_dump.emplace("x", draw::compat::from_aten(x.cpu()));
  dit_dump.emplace("timesteps", draw::compat::from_aten(t.cpu().to(at::kBFloat16)));
  dit_dump.emplace("context", draw::compat::from_aten(context.cpu()));
  dit_dump.emplace("out", draw::compat::from_aten(out.cpu()));
  dit_dump.emplace("pe", draw::compat::from_aten(seq.pe.cpu()));
  dit_dump.emplace("hidden", draw::compat::from_aten(seq.hidden.cpu()));
  dit_dump.emplace("mask0", draw::compat::from_aten(seq.segments[0].mask.to(at::kByte).cpu()));
  draw::save_safetensors(a.out_dir + "/dit_step.safetensors", dit_dump);
  std::printf("wrote %s/dit_step.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_vae(const GenArgs &a, const std::string &models) {
  const std::string m = models_dir(a.models);
  draw::SafeFile f(draw::weights_root(m) + "/vae/qwen_image_2.1_vae_bf16.safetensors");
  draw::VAEConfig cfg;
  draw::VAE vae(cfg, at::kCUDA, f);
  at::manual_seed(42);
  at::Tensor latent = draw::rng_randn_cpu({1, 64, a.side, a.side});
  at::Tensor image = vae.decode(latent).to(at::kFloat).cpu();
  std::map<std::string, draw::Tensor> vae_dump;
  vae_dump.emplace("latent", draw::compat::from_aten(latent));
  vae_dump.emplace("image", draw::compat::from_aten(image));
  draw::save_safetensors(a.out_dir + "/vae.safetensors", vae_dump);
  std::printf("wrote %s/vae.safetensors\n", a.out_dir.c_str());
}

void cmd_dump_sample(const GenArgs &a, const nlohmann::json &prompts, const std::string &models) {
  draw::set_cuda_graph_enabled(a.cuda_graph);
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

void cmd_dump(const std::string &what, const GenArgs &a) {
  if (a.out_dir.empty()) throw std::runtime_error("dump needs --out-dir DIR");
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

void cmd_serve(int argc, char **argv) {
  std::string host = "127.0.0.1", models_flag;
  int port = 8190;
  for (int i = 0; i < argc; i++) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + s);
      return argv[++i];
    };
    if (s == "--host") host = next();
    else if (s == "--port") port = std::stoi(next());
    else if (s == "--models-dir") models_flag = next();
    else if (s == "--cuda-graph") draw::set_cuda_graph_enabled(true);
    else throw std::runtime_error("unknown option " + s);
  }
  const std::string m = models_dir(models_flag);
  draw::serve(m, tokenizer_dir(m), host, port);
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      usage();
      return 1;
    }
    const std::string cmd = argv[1];
    if (!draw::known_command(cmd)) {
      usage();
      return 1;
    }
    if (cmd == "info") {
      cmd_info(models_dir(""));
      return 0;
    }
    if (cmd == "gen") {
      cmd_gen(draw::parse_gen(argc - 2, argv + 2));
      return 0;
    }
    if (cmd == "dump") {
      cmd_dump(draw::dump_target(argc, argv), draw::parse_gen(argc - 3, argv + 3, true));
      return 0;
    }
    if (cmd == "serve") {
      cmd_serve(argc - 2, argv + 2);
      return 0;
    }
    usage();
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
