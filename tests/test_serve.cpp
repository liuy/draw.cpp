// The e2e server test (plan Test Design #12 + the three scenarios): cold start via a
// fresh process, the hot path (two serial requests with the memory baseline check), and
// recovery (a 400 keeps serving; SIGTERM and restart). Runs under DRAW_E2E only.
#include <chrono>
#include <future>
#include <cstdio>
#include <cstdlib>
#include <signal.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

namespace {

constexpr const char *kServer = "build/draw";

/** A server process whose stdout (the DRAW_SERVER_PORT line) is readable and whose pid
 *  is killable; popen hides the pid, so fork and exec by hand. */
struct ServerProc {
  FILE *out = nullptr;
  pid_t pid = -1;
  int port = 0;
  int fd = -1;

  void start() {
    int fds[2];
    REQUIRE(pipe(fds) == 0);
    pid = fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
      dup2(fds[1], STDOUT_FILENO);
      close(fds[0]);
      close(fds[1]);
      freopen("/dev/null", "w", stderr);
      execl(kServer, kServer, "serve", "--port", "0", static_cast<char *>(nullptr));
      _exit(127);
    }
    close(fds[1]);
    fd = fds[0];
    char line[128];
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (std::chrono::steady_clock::now() < deadline) {
      if (fgets(line, sizeof(line), stream())) {
        if (sscanf(line, "DRAW_SERVER_PORT=%d", &port) == 1) return;
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    }
    FAIL("server did not report its port");
  }

  FILE *stream() {
    if (out == nullptr) out = ::fdopen(fd, "r");
    return out;
  }

  /// SIGTERM and reap; returns true when the server exited cleanly.
  bool term() {
    if (pid > 0) kill(pid, SIGTERM);
    int status = 0;
    waitpid(pid, &status, 0);
    pid = -1;
    if (out != nullptr) {
      fclose(out);
      out = nullptr;
    }
    if (fd >= 0) {
      close(fd);
      fd = -1;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }
};

httplib::Client client(int port) {
  httplib::Client c("127.0.0.1", port);
  c.set_read_timeout(std::chrono::seconds(300));
  c.set_write_timeout(std::chrono::seconds(300));
  c.set_connection_timeout(std::chrono::seconds(20));
  return c;
}

nlohmann::json health(int port) {
  httplib::Client c = client(port);
  const auto r = c.Get("/health");
  REQUIRE(r != nullptr);
  REQUIRE_EQ(r->status, 200);
  return nlohmann::json::parse(r->body);
}

/** A quick generation request; the assertions here are about the HTTP surface, so keep
 *  every second of GPU time paid per case to a minimum. */
// 256x256 is the smallest size D6's validation accepts ([256, 2048] and /16), and the
// plan's "64x64x4" sketch contradicts it; keep to the table, pay a little more GPU.
nlohmann::json gen_body(const nlohmann::json &seed = nlohmann::json(), int steps = 4) {
  nlohmann::json body = {{"prompt", "a red apple"}, {"width", 256}, {"height", 256}, {"steps", steps}};
  if (!seed.is_null()) body["seed"] = seed;
  return body;
}

/// A PNG buffer starts with the 8-byte signature; a decodable png_base64 therefore has it.
bool png_magic(const std::string &bytes) {
  static const unsigned char sig[8] = {137, 'P', 'N', 'G', 13, 10, 26, 10};
  if (bytes.size() < 8) return false;
  for (int i = 0; i < 8; i++) {
    if (static_cast<unsigned char>(bytes[i]) != sig[i]) return false;
  }
  return true;
}

std::string b64_decode(const std::string &in) {
  static const std::string table = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  int val = 0, bits = 0;
  for (char c : in) {
    if (c == '=') break;
    const size_t idx = table.find(c);
    if (idx == std::string::npos) continue;
    val = (val << 6) | static_cast<int>(idx);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += static_cast<char>((val >> bits) & 0xff);
    }
  }
  return out;
}

httplib::Result generate(int port, const nlohmann::json &body) {
  httplib::Client c = client(port);
  return c.Post("/v1/images/generations", body.dump(), "application/json");
}

}  // namespace

TEST_CASE("draw serve serves, phases VRAM, and recovers") {
  ServerProc server;
  server.start();

  // Cold start: /health flips to 200 once the process is up (mmaps open, no GPU work yet).
  httplib::Client c = client(server.port);
  bool up = false;
  for (int i = 0; i < 60 && !up; i++) {
    const auto r = c.Get("/health");
    up = r != nullptr && r->status == 200;
    if (!up) std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  REQUIRE(up);
  const int64_t b0 = health(server.port)["memory_allocated"].get<int64_t>();
  MESSAGE("baseline memory_allocated = " << b0);

  // Recovery, part 1: an invalid request is a 400 and the next request still works.
  {
    auto r = generate(server.port, {{"prompt", "a red apple"}, {"width", 1001}});
    REQUIRE(r != nullptr);
    CHECK_EQ(r->status, 400);
    const auto err = nlohmann::json::parse(r->body)["error"];
    CHECK(err["message"].get<std::string>().find("width") != std::string::npos);
  }

  // One request at a time: a second request while one runs gets 503 + Retry-After.
  auto slow = std::async(std::launch::async, [&] {
    return generate(server.port, gen_body(7, 12));
  });
  std::this_thread::sleep_for(std::chrono::seconds(3));  // let it take the mutex
  {
    auto r = generate(server.port, gen_body(8));
    REQUIRE(r != nullptr);
    CHECK_EQ(r->status, 503);
    CHECK_FALSE(r->get_header_value("Retry-After").empty());
    const auto err = nlohmann::json::parse(r->body)["error"];
    CHECK(err["type"].get<std::string>() == "server_busy");
  }
  {
    const auto r = slow.get();
    REQUIRE(r != nullptr);
    REQUIRE_EQ(r->status, 200);
    const auto body = nlohmann::json::parse(r->body);
    CHECK(png_magic(b64_decode(body["png_base64"].get<std::string>())));
    CHECK_EQ(body["seed"].get<int64_t>(), 7);
  }

  // Hot path: serial requests, all 200, PNGs decodable. The caching allocator keeps one
  // cuBLASLt workspace alive per worker thread (measured ~8.5 MB each, pool of 4), so
  // memory does NOT return to b0 bit for bit; the anti-leak property is that it stays
  // inside the warm-workspace envelope - an unbounded per-request leak breaks the bound
  // within these four requests, a bounded warm-up does not. Drawn seeds are echoed back
  // and must differ; an explicit seed must be reproduced.
  std::vector<std::string> bodies = {
      gen_body().dump(), gen_body().dump(), gen_body(123).dump(), gen_body().dump(),
  };
  int64_t seed_1 = -1, seed_2 = -2;
  for (int i = 0; i < static_cast<int>(bodies.size()); i++) {
    const auto r = generate(server.port, nlohmann::json::parse(bodies[i]));
    REQUIRE(r != nullptr);
    REQUIRE_EQ(r->status, 200);
    const auto body = nlohmann::json::parse(r->body);
    CHECK(png_magic(b64_decode(body["png_base64"].get<std::string>())));
    CHECK(body.contains("timings"));
    CHECK_EQ(body["timings"].size(), 4);
    if (i == 0) seed_1 = body["seed"].get<int64_t>();
    if (i == 1) {
      seed_2 = body["seed"].get<int64_t>();
      CHECK_NE(seed_1, seed_2);
    }
    if (i == 2) CHECK_EQ(body["seed"].get<int64_t>(), 123);
    const int64_t now_mem = health(server.port)["memory_allocated"].get<int64_t>();
    CHECK(now_mem <= b0 + 40 * 1024 * 1024);
    MESSAGE("request " << i << ": seed " << body["seed"].get<int64_t>() << ", mem " << now_mem
                       << " (b0 " << b0 << ")");
  }

  CHECK(server.term());

  // Recovery, part 2: SIGTERM ends the process cleanly and a fresh process serves again
  // (state rebuilt from disk, nothing survives in memory).
  ServerProc again;
  again.start();
  bool up_again = false;
  for (int i = 0; i < 60 && !up_again; i++) {
    const auto r = client(again.port).Get("/health");
    up_again = r != nullptr && r->status == 200;
    if (!up_again) std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  REQUIRE(up_again);
  CHECK(again.term());
}

int main(int argc, char **argv) {
  if (std::getenv("DRAW_E2E") == nullptr) {
    std::printf("DRAW_E2E unset; skipping the e2e run\n");
    return 0;
  }
  return doctest::Context(argc, argv).run();
}
