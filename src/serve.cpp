#include "serve.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>

// The server is single-generation anyway (the mutex); a small pool also bounds the
// per-thread cuBLASLt workspaces, which the caching allocator keeps alive per thread
// (~8.5 MB each on this box — measured: memory grows 8.5 MB per distinct worker).
#define CPPHTTPLIB_THREAD_POOL_COUNT 4
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include "image.h"
#include "pipeline.h"
#include "version.h"
#include "create.h"

namespace draw {
namespace {

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

std::string timestamp() {
  std::time_t t = std::time(nullptr);
  char buf[24];
  std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&t));
  return buf;
}

void log_line(const std::string &msg) { std::fprintf(stderr, "%s %s\n", timestamp().c_str(), msg.c_str()); }

std::vector<uint8_t> base64_decode(const std::string &text) {
  static const std::string table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> out;
  out.reserve(text.size() / 4 * 3);
  int acc = 0, bits = 0;
  for (char c : text) {
    if (c == '=' || c == '\n' || c == '\r') continue;
    const size_t v = table.find(c);
    if (v == std::string::npos) throw std::runtime_error("invalid base64 character");
    acc = (acc << 6) | static_cast<int>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xff));
    }
  }
  return out;
}

std::string base64(const std::vector<uint8_t> &raw) {
  static const char *table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((raw.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 3 <= raw.size(); i += 3) {
    const uint32_t v = (raw[i] << 16) | (raw[i + 1] << 8) | raw[i + 2];
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += table[(v >> 6) & 63];
    out += table[v & 63];
  }
  if (i + 1 == raw.size()) {
    const uint32_t v = raw[i] << 16;
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += "==";
  } else if (i + 2 == raw.size()) {
    const uint32_t v = (raw[i] << 16) | (raw[i + 1] << 8);
    out += table[(v >> 18) & 63];
    out += table[(v >> 12) & 63];
    out += table[(v >> 6) & 63];
    out += '=';
  }
  return out;
}

nlohmann::json error_json(const std::string &message, const std::string &type) {
  return {{"error", {{"message", message}, {"type", type}}}};
}

int64_t allocated_bytes() {
  if (!at::cuda::is_available()) return 0;
  return static_cast<int64_t>(
      c10::cuda::CUDACachingAllocator::getDeviceStats(0).allocated_bytes[static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE)].current);
}

struct GenRequest {
  std::string prompt, negative;
  int width = 1024, height = 1024, steps = 25;
  bool explicit_size = false;  // width and/or height came in the body
  double cfg = 2.5;
  int64_t seed = -1;  // < 0: pick one from random_device
  std::vector<std::string> images;  // base64 PNGs; the first one is the reference
};

/** D6's validation table; a violation becomes a 400 with OpenAI's error shape. */
std::string validate(const GenRequest &r) {  // NOLINT(modernize-use-string-view): the
  // result flows into error_json(std::string), which would copy the view anyway
  if (r.prompt.empty()) return "prompt is required";
  if (r.width < 256 || r.width > 2048 || r.width % 16) return "width must be in [256, 2048] and a multiple of 16";
  if (r.height < 256 || r.height > 2048 || r.height % 16) return "height must be in [256, 2048] and a multiple of 16";
  if (r.steps < 1 || r.steps > 100) return "steps must be in [1, 100]";
  if (r.cfg < 1.0 || r.cfg > 20.0) return "cfg must be in [1, 20]";
  return "";
}

}  // namespace

int serve(const std::string &models_dir, const std::string &tokenizer_dir,
          const std::string &host, int port) {
  std::signal(SIGTERM, on_signal);
  std::signal(SIGINT, on_signal);

  log_line("draw serve " + std::string(kVersion) + ", weights from " + models_dir);
  Pipeline pipeline(models_dir, tokenizer_dir, at::kCUDA);
  // The caching allocator initializes lazily; /health reads stats before any generation,
  // so touch the device once or getDeviceStats throws "Invalid device argument".
  at::Tensor warm = draw::create_empty({1}, at::TensorOptions().dtype(at::kFloat).device(at::kCUDA));

  httplib::Server http;
  http.set_tcp_nodelay(true);
  // D6: the defaults would drop the connection mid-generation (~2 minutes of write time).
  http.set_read_timeout(30, 0);
  http.set_write_timeout(180, 0);
  http.set_keep_alive_timeout(20);

  // One generation at a time; the mutex is the queue, in arrival order.
  std::mutex busy;

  http.Get("/health", [&](const httplib::Request &, httplib::Response &res) {
    bool in_flight;
    {
      std::unique_lock<std::mutex> lock(busy, std::try_to_lock);
      in_flight = !lock.owns_lock();
    }
    nlohmann::json out = {
        {"status", "ok"},
        {"version", kVersion},
        {"models", {{"dit", "qwen_image_2.1_int8_convrot"},
                     {"te", "qwen3vl_8b_int8_convrot"},
                     {"vae", "qwen_image_2.1_vae_bf16"}}},
        {"busy", in_flight},
        {"memory_allocated", allocated_bytes()},
    };
    res.set_content(out.dump(), "application/json");
  });

  http.Post("/v1/images/generations", [&](const httplib::Request &req, httplib::Response &res) {
    std::unique_lock<std::mutex> lock(busy, std::try_to_lock);
    if (!lock.owns_lock()) {
      res.status = 503;
      res.set_header("Retry-After", "5");
      res.set_content(error_json("a generation is already in flight; retry later",
                                 "server_busy").dump(),
                      "application/json");
      return;
    }
    GenRequest r;
    try {
      const nlohmann::json body = nlohmann::json::parse(req.body);
      if (body.contains("prompt")) r.prompt = body["prompt"].get<std::string>();
      if (body.contains("negative_prompt")) r.negative = body["negative_prompt"].get<std::string>();
      if (body.contains("width")) {
        r.width = body["width"].get<int>();
        r.explicit_size = true;
      }
      if (body.contains("height")) {
        r.height = body["height"].get<int>();
        r.explicit_size = true;
      }
      if (body.contains("steps")) r.steps = body["steps"].get<int>();
      if (body.contains("cfg")) r.cfg = body["cfg"].get<double>();
      if (body.contains("seed")) r.seed = body["seed"].get<int64_t>();
      if (body.contains("images") && body["images"].is_array()) {
        for (const auto &img : body["images"]) {
          r.images.push_back(img.get<std::string>());
        }
      }
    } catch (const std::exception &e) {
      res.status = 400;
      res.set_content(error_json(std::string("invalid JSON body: ") + e.what(), "invalid_request_error").dump(),
                      "application/json");
      return;
    }
    const std::string invalid = validate(r);
    if (!invalid.empty()) {
      res.status = 400;
      res.set_content(error_json(invalid, "invalid_request_error").dump(), "application/json");
      return;
    }
    // An explicit seed is reproducible; the D6 default draws one per request from
    // random_device and echoes it, so the caller can replay later.
    if (r.seed < 0) {
      r.seed = static_cast<int64_t>(std::random_device{}());
    }
    SampleParams p;
    p.prompt = r.prompt;
    p.negative = r.negative;
    p.width = r.width;
    p.height = r.height;
    p.steps = r.steps;
    p.cfg = r.cfg;
    p.seed = r.seed;
    if (!r.images.empty()) {
      // ComfyUI sizes the empty latent from the resized first reference (nodes_qwen.py),
      // so the output dimensions follow images[0]; the CLI does the same (main.cpp
      // cmd_gen). An explicit size that disagrees would silently shift the edit, and a
      // reference off its target cannot be served (the lanczos resize is unported) -
      // both are rejected here, before the pipeline can turn them into a 500.
      p.ref_image = decode_png_rgb(base64_decode(r.images[0]));
      const auto [tw, th] = ref_target_size(p.ref_image.size(2), p.ref_image.size(1));
      const int64_t ref_w = p.ref_image.size(2), ref_h = p.ref_image.size(1);
      if (r.explicit_size && (r.width != tw || r.height != th)) {
        res.status = 400;
        res.set_content(error_json(
            "with images, the output size follows the reference (" + std::to_string(tw) + "x" +
                std::to_string(th) + " here); the explicit " + std::to_string(r.width) + "x" +
                std::to_string(r.height) +
                " conflicts - the empty latent is sized from the first reference (nodes_qwen.py)",
            "invalid_request_error").dump(),
            "application/json");
        return;
      }
      if (tw != ref_w || th != ref_h) {
        res.status = 400;
        res.set_content(error_json("images[0] is " + std::to_string(ref_w) + "x" +
                                       std::to_string(ref_h) + " but its resize target is " +
                                       std::to_string(tw) + "x" + std::to_string(th) +
                                       " and the lanczos resize is not implemented - pre-resize "
                                       "the reference",
                                   "invalid_request_error").dump(),
                        "application/json");
        return;
      }
      p.width = static_cast<int>(ref_w);
      p.height = static_cast<int>(ref_h);
    }

    const auto t0 = std::chrono::steady_clock::now();
    GenResult out = pipeline.generate(p);
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    nlohmann::json body = {
        {"created", std::time(nullptr)},
        {"seed", r.seed},
        {"png_base64", base64(out.png)},
        {"timings", {{"te_ms", out.te_ms},
                      {"sample_ms", out.sample_ms},
                      {"vae_ms", out.vae_ms},
                      {"total_ms", total_ms}}},
    };
    res.set_content(body.dump(), "application/json");
    // By the time this response reaches the client, generate() has released every GPU
    // component (release_all), so a /health poll right after sees the baseline again.
    log_line("POST /v1/images/generations 200 " +
             std::to_string(static_cast<int>(total_ms)) + " ms seed=" + std::to_string(r.seed) +
             " " + std::to_string(p.width) + "x" + std::to_string(p.height));
  });

  // An escaped handler exception becomes the D6 error object, not a bare 500.
  http.set_exception_handler(
      [](const httplib::Request&, httplib::Response& res, const std::exception_ptr &ep) {
        std::string message = "internal error";
        try {
          if (ep)
            std::rethrow_exception(ep);
        } catch (const std::exception &e) {
          message = e.what();
        } catch (...) {  // NOLINT(bugprone-empty-catch): non-std exceptions leave the
          // message empty on purpose; the log line still records that a handler failed.
        }
        log_line("handler exception: " + message);
        res.status = 500;
        res.set_content(error_json(message, "internal_error").dump(), "application/json");
      });

  http.set_logger([](const httplib::Request &req, const httplib::Response &res) {
    log_line(req.method + " " + req.path + " -> " + std::to_string(res.status) +
             (res.body.empty() ? "" : " " + res.body));
  });

  // bind before the loop so the port line is out before the first poll
  const int bound = port == 0 ? http.bind_to_any_port(host) : (http.bind_to_port(host, port) ? port : -1);
  if (bound < 0) {
    log_line("cannot listen on " + host + ":" + std::to_string(port));
    return 1;
  }
  std::printf("DRAW_SERVER_PORT=%d\n", bound);
  std::fflush(stdout);
  log_line("listening on http://" + host + ":" + std::to_string(bound));

  // A signal handler may only set a flag; a watchdog does the shutdown, which lets an
  // in-flight response finish instead of cutting the client off mid-body.
  std::thread watchdog([&] {
    while (!g_stop) std::this_thread::sleep_for(std::chrono::milliseconds(200));
    log_line("shutting down");
    http.stop();
  });
  const bool ran = http.listen_after_bind();
  watchdog.join();
  return ran ? 0 : 1;
}

}  // namespace draw
