// Step 1: the mmap safetensors reader, checked against the file headers as recorded by
// tools/align/dump_weights.py (which parses the header independently, with no torch).

#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "safetensors.h"
#include "test_util.h"
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

namespace {

const char *kModels = "/home/yliu/apps/ComfyUI/models";

std::string model_path(const std::string &rel) {
  return std::string(kModels) + "/" + rel;
}

void require_weights() {
  for (const char *rel : {"diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                          "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                          "vae/qwen_image_2.1_vae_bf16.safetensors"}) {
    std::ifstream f(model_path(rel));
    if (!f) {
      FAIL("weight file missing: " << model_path(rel)
                                   << " -- the tests read ComfyUI's models in place");
    }
  }
}

std::vector<int64_t> sizes(const at::Tensor &t) { return t.sizes().vec(); }
std::vector<int64_t> sizes(const draw::Tensor &t) { return t.sizes().vec(); }
// The SafeFile loads are draw:: views; borrow into the ATen helpers above.
using drawtest::A;

std::vector<double> doubles(const at::Tensor &t) {
  at::Tensor c = t.to(at::kDouble).flatten().contiguous();
  const double *p = c.data_ptr<double>();
  return std::vector<double>(p, p + c.numel());
}

std::vector<int64_t> int64s(const nlohmann::json &j) {
  std::vector<int64_t> out;
  for (const auto &v : j) out.push_back(v.get<int64_t>());
  return out;
}

// Writes a minimal .safetensors file for the malformed-input cases.
void write_file(const std::string &path, const std::string &header_json, const std::string &data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  REQUIRE(f);
  uint64_t n = header_json.size();
  f.write(reinterpret_cast<const char *>(&n), 8);
  f.write(header_json.data(), static_cast<std::streamsize>(header_json.size()));
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
  f.close();
}

std::string tmp_path(const std::string &name) {
  std::string p = "/tmp/draw_st_" + name;
  std::remove(p.c_str());
  return p;
}

}  // namespace

TEST_CASE("the three real weight files parse and match the recorded headers") {
  require_weights();
  auto fixture = drawtest::load_json("weights.json");

  struct { const char *name; const char *rel; } files[] = {
      {"dit", "diffusion_models/qwen_image_2.1_int8_convrot.safetensors"},
      {"te", "text_encoders/qwen3vl_8b_int8_convrot.safetensors"},
      {"vae", "vae/qwen_image_2.1_vae_bf16.safetensors"},
  };
  for (const auto &fl : files) {
    draw::SafeFile sf(model_path(fl.rel));
    const auto &want = fixture[fl.name];
    CHECK_EQ(sf.tensors().size(), want["n_keys"].get<size_t>());
    // __metadata__ must not be reported as a tensor.
    CHECK_FALSE(sf.has("__metadata__"));
    for (const auto &k : want["keys"]) {
      CHECK_MESSAGE(sf.has(k.get<std::string>()), "missing key " << k.get<std::string>());
    }
  }
}

TEST_CASE("sampled shapes and dtypes match the fixture") {
  require_weights();
  auto fixture = drawtest::load_json("weights.json");
  draw::SafeFile dit(model_path("diffusion_models/qwen_image_2.1_int8_convrot.safetensors"));
  draw::SafeFile te(model_path("text_encoders/qwen3vl_8b_int8_convrot.safetensors"));
  draw::SafeFile vae(model_path("vae/qwen_image_2.1_vae_bf16.safetensors"));

  struct Entry { const char *key; draw::SafeFile *file; };
  const Entry entries[] = {
      {"dit.transformer_blocks.0.attn.to_k.weight", &dit},
      {"dit.transformer_blocks.0.attn.to_k.weight_scale", &dit},
      {"dit.transformer_blocks.0.attn.to_q.weight", &dit},
      {"dit.transformer_blocks.0.img_mlp.gate_up.weight", &dit},
      {"dit.modulation.1.weight", &dit},
      {"dit.img_in.weight", &dit},
      {"dit.txt_in.in_layer.weight", &dit},
      {"dit.txt_in.out_layer.weight", &dit},
      {"dit.txt_in.text_norm.weight", &dit},
      {"dit.time_text_embed.timestep_embedder.linear_1.weight", &dit},
      {"dit.time_text_embed.timestep_embedder.linear_2.weight", &dit},
      {"dit.norm_out.linear.weight", &dit},
      {"dit.proj_out.weight", &dit},
      {"dit.transformer_blocks.0.attn.norm_q.weight", &dit},
      {"dit.transformer_blocks.0.attn.norm_k.weight", &dit},
      {"te.model.embed_tokens.weight", &te},
      {"te.model.layers.0.self_attn.q_proj.weight", &te},
      {"te.model.layers.0.self_attn.q_norm.weight", &te},
      {"te.model.layers.0.self_attn.k_norm.weight", &te},
      {"te.model.layers.35.mlp.down_proj.weight", &te},
      {"te.model.norm.weight", &te},
      {"vae.conv2.weight", &vae},
      {"vae.decoder.conv1.weight", &vae},
      {"vae.decoder.head.0.gamma", &vae},
      {"vae.decoder.head.2.weight", &vae},
      {"vae.decoder.middle.1.to_qkv.weight", &vae},
  };
  for (const Entry &e : entries) {
    const auto &want = fixture["sample"][e.key];
    const std::string bare = strchr(e.key, '.') ? std::string(e.key + strcspn(e.key, ".") + 1) : e.key;
    INFO(e.key);
    const draw::SafeTensor *t = e.file->find(bare);
    REQUIRE(t != nullptr);
    CHECK(sizes(A(e.file->load(bare))) ==
          std::vector<int64_t>(want["shape"].get<std::vector<int64_t>>()));
    const std::string dt = want["dtype"].get<std::string>();
    at::ScalarType expect = dt == "I8"   ? at::kChar
                            : dt == "U8" ? at::kByte
                            : dt == "BF16" ? at::kBFloat16
                                           : at::kFloat;
    CHECK_EQ(drawtest::dtype_str(draw::compat::to_aten_dtype(t->dtype)),
             drawtest::dtype_str(expect));
    CHECK_EQ(drawtest::dtype_str(draw::compat::to_aten_dtype(e.file->load(bare).scalar_type())),
             drawtest::dtype_str(expect));
  }
}

TEST_CASE("tensor values match the fixture (raw byte reads, not torch)") {
  require_weights();
  auto fixture = drawtest::load_json("weights.json");
  const auto &v = fixture["values"];
  draw::SafeFile dit(model_path("diffusion_models/qwen_image_2.1_int8_convrot.safetensors"));
  draw::SafeFile te(model_path("text_encoders/qwen3vl_8b_int8_convrot.safetensors"));
  draw::SafeFile vae(model_path("vae/qwen_image_2.1_vae_bf16.safetensors"));

  at::Tensor to_k = A(dit.load("transformer_blocks.0.attn.to_k.weight")).flatten().slice(0, 0, 8);
  std::vector<int64_t> got_i8;
  for (int i = 0; i < 8; i++) got_i8.push_back(to_k[i].item<int8_t>());
  CHECK(got_i8 == int64s(v["dit.transformer_blocks.0.attn.to_k.weight_head8"]));

  at::Tensor to_k_s = A(dit.load("transformer_blocks.0.attn.to_k.weight_scale")).flatten().slice(0, 0, 4);
  CHECK(doubles(to_k_s) == v["dit.transformer_blocks.0.attn.to_k.weight_scale_head4"]
                               .get<std::vector<double>>());

  at::Tensor img_in = A(dit.load("img_in.weight")).flatten().slice(0, 0, 4);
  CHECK(doubles(img_in) == v["dit.img_in.weight_head4"].get<std::vector<double>>());

  at::Tensor conv2 = A(vae.load("conv2.weight")).flatten().slice(0, 0, 4);
  CHECK(doubles(conv2) == v["vae.conv2.weight_head4"].get<std::vector<double>>());

  at::Tensor dconv1 = A(vae.load("decoder.conv1.weight")).flatten().slice(0, 0, 4);
  CHECK(doubles(dconv1) == v["vae.decoder.conv1.weight_head4"].get<std::vector<double>>());

  at::Tensor emb = A(te.load("model.embed_tokens.weight")).flatten().slice(0, 0, 8);
  std::vector<int64_t> got_emb;
  for (int i = 0; i < 8; i++) got_emb.push_back(emb[i].item<int8_t>());
  CHECK(got_emb == int64s(v["te.model.embed_tokens.weight_head8"]));

  at::Tensor emb_s = A(te.load("model.embed_tokens.weight_scale")).flatten().slice(0, 0, 4);
  CHECK(doubles(emb_s) == v["te.model.embed_tokens.weight_scale_head4"].get<std::vector<double>>());

  at::Tensor qn = A(te.load("model.layers.0.self_attn.q_norm.weight")).flatten().slice(0, 0, 4);
  CHECK(doubles(qn) == v["te.model.layers.0.self_attn.q_norm.weight_head4"].get<std::vector<double>>());
}

TEST_CASE("comfy_quant blob decodes to the quant config JSON") {
  require_weights();
  auto fixture = drawtest::load_json("weights.json");
  draw::SafeFile dit(model_path("diffusion_models/qwen_image_2.1_int8_convrot.safetensors"));

  auto blob = dit.comfy_quant("transformer_blocks.0.attn.to_k");
  REQUIRE(blob.has_value());
  nlohmann::json parsed = nlohmann::json::parse(*blob);
  CHECK(parsed == fixture["comfy_quant"]["json"]);
  CHECK_EQ(parsed["format"].get<std::string>(), "int8_tensorwise");
  CHECK_EQ(parsed["convrot"].get<bool>(), true);
  CHECK_EQ(parsed["convrot_groupsize"].get<int>(), 256);

  // A bf16 layer has no marker at all.
  CHECK_FALSE(dit.comfy_quant("img_in").has_value());
  CHECK_FALSE(dit.comfy_quant("nope.nope").has_value());
}

TEST_CASE("quant layer census matches the fixture") {
  require_weights();
  auto fixture = drawtest::load_json("weights.json");
  draw::SafeFile dit(model_path("diffusion_models/qwen_image_2.1_int8_convrot.safetensors"));
  draw::SafeFile te(model_path("text_encoders/qwen3vl_8b_int8_convrot.safetensors"));

  int dit_quant = 0;
  for (const auto &t : dit.tensors()) {
    if (t.dtype == draw::DType::Char && t.key.size() > 6 &&
        t.key.compare(t.key.size() - 6, 6, "weight") == 0) dit_quant++;
  }
  CHECK_EQ(dit_quant, fixture["dit_quant_layers"].get<int>());

  int te_quant = 0;
  for (const auto &t : te.tensors()) {
    if (t.dtype == draw::DType::Char && t.key.size() > 6 &&
        t.key.compare(t.key.size() - 6, 6, "weight") == 0) te_quant++;
  }
  CHECK_EQ(te_quant, fixture["te_quant_layers"].get<int>());
}

TEST_CASE("malformed files are rejected, not misread") {
  // A duplicated key would silently alias two tensors to one view.
  {
    std::string p = tmp_path("dup.safetensors");
    write_file(p, R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},)"
                  R"("w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
               std::string(8, '\0'));
    CHECK_THROWS_AS((draw::SafeFile(p)), std::runtime_error);
  }
  // A header length that runs past the file (or is absurd) must not be trusted.
  {
    std::string p = tmp_path("hugehdr.safetensors");
    std::ofstream f(p, std::ios::binary);
    uint64_t n = 200ull * 1024 * 1024;
    f.write(reinterpret_cast<const char *>(&n), 8);
    f.close();
    CHECK_THROWS_AS((draw::SafeFile(p)), std::runtime_error);
  }
  // Offsets outside the data section.
  {
    std::string p = tmp_path("oob.safetensors");
    write_file(p, R"({"w":{"dtype":"F32","shape":[4],"data_offsets":[0,64]}})", std::string(8, '\0'));
    CHECK_THROWS_AS((draw::SafeFile(p)), std::runtime_error);
  }
  // A dtype the reader does not know must fail loudly rather than load garbage.
  {
    std::string p = tmp_path("badtype.safetensors");
    write_file(p, R"({"w":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}})", std::string(8, '\0'));
    CHECK_THROWS_AS((draw::SafeFile(p)), std::runtime_error);
  }
  // Missing file.
  CHECK_THROWS_AS((draw::SafeFile("/tmp/draw_st_does_not_exist.safetensors")), std::runtime_error);
  // A file shorter than the 8-byte header.
  {
    std::string p = tmp_path("tiny.safetensors");
    std::ofstream f(p, std::ios::binary);
    f.write("ab", 2);
    f.close();
    CHECK_THROWS_AS((draw::SafeFile(p)), std::runtime_error);
  }
  // Unknown key at load time.
  {
    std::string p = tmp_path("ok.safetensors");
    write_file(p, R"({"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", std::string(8, '\0'));
    draw::SafeFile sf(p);
    CHECK_EQ(sf.tensors().size(), 1u);
    CHECK_THROWS_AS(sf.load("nope"), std::runtime_error);
    at::Tensor w = A(sf.load("w"));
    CHECK(sizes(w) == std::vector<int64_t>({2}));
    CHECK_EQ(drawtest::dtype_str(w.scalar_type()), drawtest::dtype_str(at::kFloat));
  }
}

TEST_CASE("views stay valid after the SafeFile is destroyed") {
  // The pipeline hands GPU-resident tensors around while the stage that loaded them is
  // already gone; the deleter has to own the mapping.
  require_weights();
  at::Tensor held;
  {
    draw::SafeFile vae(model_path("vae/qwen_image_2.1_vae_bf16.safetensors"));
    held = A(vae.load("conv2.weight"));
  }
  CHECK(sizes(held) == std::vector<int64_t>({64, 64, 1, 1, 1}));
  auto fixture = drawtest::load_json("weights.json");
  CHECK(doubles(held.flatten().slice(0, 0, 4)) ==
        fixture["values"]["vae.conv2.weight_head4"].get<std::vector<double>>());
}
