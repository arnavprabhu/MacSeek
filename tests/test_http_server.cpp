// Unit tests for ms::server::Server:
//   - Bounded worker pool & max_connections cap (HTTP 503 with Connection: close)
//   - Monotonic poll deadlines for stalled headers (HTTP 408), stalled bodies (HTTP 408),
//     and idle keep-alive sockets (silent close)
//   - Short SSE write deadline cancelling stalled readers and releasing gen_mu_
//   - Clean teardown (Server::stop() and ~Server()) unblocking active sockets and joining all threads
//   - Async-signal-safe wait() wakeup on SIGINT / SIGTERM
//   - Latency / throughput check on healthy streaming and non-streaming requests
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "server/http.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) {                                                                           \
      g_pass++;                                                                        \
    } else {                                                                           \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
    }                                                                                  \
  } while (0)

#define CHECK_EQ(a, b)                                                                             \
  do {                                                                                             \
    auto _a = (a);                                                                                 \
    auto _b = (b);                                                                                 \
    if (_a == _b) {                                                                                \
      g_pass++;                                                                                    \
    } else {                                                                                       \
      g_fail++;                                                                                    \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);                       \
    }                                                                                              \
  } while (0)

namespace {

enum class Send503Fault : int {
  Off = 0,
  EagainAll = 1,
  ShortWriteOnce = 2,
};

std::atomic<int> g_send_503_fault{0};
std::atomic<int> g_send_503_hits{0};
std::mutex g_short_write_mu;
std::unordered_set<int> g_short_written_fds;

using RealSendFn = ssize_t (*)(int, const void*, size_t, int);
RealSendFn get_real_send() {
  static RealSendFn fn = reinterpret_cast<RealSendFn>(::dlsym(RTLD_NEXT, "send"));
  return fn;
}

struct ScopedSend503Fault {
  explicit ScopedSend503Fault(Send503Fault mode) {
    {
      std::lock_guard<std::mutex> lk(g_short_write_mu);
      g_short_written_fds.clear();
    }
    g_send_503_hits.store(0, std::memory_order_relaxed);
    g_send_503_fault.store((int)mode, std::memory_order_release);
  }
  ~ScopedSend503Fault() {
    g_send_503_fault.store((int)Send503Fault::Off, std::memory_order_release);
    std::lock_guard<std::mutex> lk(g_short_write_mu);
    g_short_written_fds.clear();
  }
};

std::atomic<int> g_accept_fault_errno{0};
std::atomic<int> g_accept_fault_remaining{0};
std::atomic<int> g_accept_fault_hits{0};

using RealAcceptFn = int (*)(int, struct sockaddr*, socklen_t*);
RealAcceptFn get_real_accept() {
  static RealAcceptFn fn = reinterpret_cast<RealAcceptFn>(::dlsym(RTLD_NEXT, "accept"));
  return fn;
}

struct ScopedAcceptFault {
  ScopedAcceptFault(int err, int count) {
    g_accept_fault_hits.store(0, std::memory_order_relaxed);
    g_accept_fault_errno.store(err, std::memory_order_relaxed);
    g_accept_fault_remaining.store(count, std::memory_order_release);
  }
  ~ScopedAcceptFault() {
    g_accept_fault_remaining.store(0, std::memory_order_release);
    g_accept_fault_errno.store(0, std::memory_order_relaxed);
  }
};

std::atomic<int> g_poll_fault_errno{0};
std::atomic<int> g_poll_fault_remaining{0};
std::atomic<int> g_poll_fault_hits{0};

using RealPollFn = int (*)(struct pollfd*, nfds_t, int);
RealPollFn get_real_poll() {
  static RealPollFn fn = reinterpret_cast<RealPollFn>(::dlsym(RTLD_NEXT, "poll"));
  return fn;
}

struct ScopedPollFault {
  ScopedPollFault(int err, int count) {
    g_poll_fault_hits.store(0, std::memory_order_relaxed);
    g_poll_fault_errno.store(err, std::memory_order_relaxed);
    g_poll_fault_remaining.store(count, std::memory_order_release);
  }
  ~ScopedPollFault() {
    g_poll_fault_remaining.store(0, std::memory_order_release);
    g_poll_fault_errno.store(0, std::memory_order_relaxed);
  }
};

int count_open_fds() {
#if defined(__APPLE__)
  const char* dir_path = "/dev/fd";
#else
  const char* dir_path = "/proc/self/fd";
#endif
  DIR* d = ::opendir(dir_path);
  if (!d) return -1;
  int n = 0;
  while (struct dirent* e = ::readdir(d)) {
    if (e->d_name[0] != '.') n++;
  }
  ::closedir(d);
  return n;
}

bool peer_closed_within(int fd, int timeout_ms) {
  auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (true) {
    auto now = std::chrono::steady_clock::now();
    int rem = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    if (rem < 0) rem = 0;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int rc = ::poll(&pfd, 1, rem);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc == 0) return false;
    char tmp[64];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, MSG_DONTWAIT);
    if (k == 0) return true;
    if (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    if (rem == 0) return false;
  }
}

using SteadyClock = std::chrono::steady_clock;

double elapsed_ms(SteadyClock::time_point t0) {
  return std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
}

// Build a minimal in-memory GPT-2 byte-level Tokenizer (no external GGUF file required).
std::unique_ptr<tok::Tokenizer> make_test_tokenizer(bool include_image_token = true) {
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "deepseek-v3";

  // 0: BOS, 1: EOS, 2..257: single-byte tokens, 258..261: DeepSeek control/special tokens
  v.tokens.push_back("<｜begin▁of▁sentence｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<｜end▁of▁sentence｜>");
  v.types.push_back(tok::kTokControl);

  // GPT-2 byte-to-unicode mapping so every byte 0..255 is representable.
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    uint32_t cp = direct ? (uint32_t)x : (uint32_t)(256 + n++);
    std::string s;
    if (cp < 0x80) {
      s.push_back((char)cp);
    } else {
      s.push_back((char)(0xC0 | (cp >> 6)));
      s.push_back((char)(0x80 | (cp & 63)));
    }
    v.tokens.push_back(std::move(s));
    v.types.push_back(tok::kTokNormal);
  }

  v.tokens.push_back("<｜User｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<｜Assistant｜>");
  v.types.push_back(tok::kTokControl);
  v.tokens.push_back("<think>");
  v.types.push_back(tok::kTokUserDefined);
  v.tokens.push_back("</think>");
  v.types.push_back(tok::kTokUserDefined);
  if (include_image_token) {
    v.tokens.push_back("<｜deepseek_image｜>");
    v.types.push_back(tok::kTokControl);
  }

  v.bos = 0;
  v.eos = 1;

  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  if (!tk->init(std::move(v), &err)) {
    fprintf(stderr, "make_test_tokenizer failed: %s\n", err.c_str());
    return nullptr;
  }
  return tk;
}

struct Resp {
  int status = 0;
  std::string headers;
  std::string body;
};

int connect_to(int port, int rcvbuf = 0) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  if (rcvbuf > 0) {
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
  }
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
  if (::connect(fd, (sockaddr*)&a, sizeof a) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool read_resp_timeout(int fd, std::string& buf, Resp& r, int timeout_ms = 5000, bool read_body = true) {
  auto deadline = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
  auto fill = [&]() {
    while (true) {
      auto now = SteadyClock::now();
      if (now >= deadline) return false;
      int rem = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      if (rem <= 0) rem = 1;
      struct pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLIN;
      int rc = ::poll(&pfd, 1, rem);
      if (rc <= 0) {
        if (rc < 0 && errno == EINTR) continue;
        return false;
      }
      char tmp[8192];
      ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
      if (k <= 0) return false;
      buf.append(tmp, (size_t)k);
      return true;
    }
  };

  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
    if (!fill()) return false;
  }
  r.headers = buf.substr(0, he);
  r.status = r.headers.size() >= 12 ? atoi(r.headers.c_str() + 9) : 0;
  buf.erase(0, he + 4);
  std::string lh = r.headers;
  for (char& c : lh) c = (char)tolower((unsigned char)c);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos) {
        if (!fill()) return false;
      }
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2) {
        if (!fill()) return false;
      }
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  if (!read_body) {
    r.body.clear();
    return true;
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl) {
    if (!fill()) return false;
  }
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}

Resp http_req(int port, const std::string& method, const std::string& path, const std::string& body = "",
              int timeout_ms = 5000) {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  if (server::send_all(fd, req.data(), req.size(), timeout_ms)) {
    std::string buf;
    read_resp_timeout(fd, buf, r, timeout_ms);
  }
  ::close(fd);
  return r;
}

// Backend that emits a large stream of tokens until cancelled or max_tokens reached.
class FloodBackend : public server::Backend {
 public:
  explicit FloodBackend(const tok::Tokenizer& tk) : tk_(tk), tok_a_(tk.find_token("A")) {}
  std::string model_id() const override { return "flood-test"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    in_generate_.fetch_add(1, std::memory_order_relaxed);
    int limit = p.max_tokens > 0 ? p.max_tokens : 200000;
    for (int i = 0; i < limit; i++) {
      if (!emit(tok_a_)) {
        cancelled_count_.fetch_add(1, std::memory_order_relaxed);
        in_generate_.fetch_sub(1, std::memory_order_relaxed);
        return server::Finish::Cancelled;
      }
    }
    emit(tk_.eos());
    in_generate_.fetch_sub(1, std::memory_order_relaxed);
    return server::Finish::Stop;
  }

  std::atomic<int> cancelled_count_{0};
  std::atomic<int> in_generate_{0};

 private:
  const tok::Tokenizer& tk_;
  int32_t tok_a_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// Test 1: Connection cap returns HTTP 503 with Connection: close
// ---------------------------------------------------------------------------------------------------------------
void test_connection_cap_503(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 3;
  cfg.worker_threads = 2;
  cfg.header_timeout_ms = 5000;
  cfg.body_timeout_ms = 5000;
  cfg.keep_alive_timeout_ms = 5000;
  cfg.write_timeout_ms = 2000;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();

  // Hold 3 connections open (fills 2 workers + 1 queued slot = max_connections 3).
  std::vector<int> held;
  for (int i = 0; i < 3; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    held.push_back(fd);
  }
  // Give accept_loop a brief moment to accept all 3 sockets into active_fds_.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Burst of excess connections must receive HTTP 503 and Connection: close.
  int got_503 = 0;
  for (int i = 0; i < 8; i++) {
    Resp r = http_req(port, "GET", "/health", "", 2000);
    if (r.status == 503) {
      got_503++;
      CHECK(r.headers.find("Connection: close") != std::string::npos);
      CHECK(r.body.find("server busy: max connections reached") != std::string::npos);
      CHECK(r.body.find("server_error") != std::string::npos);
    }
  }
  CHECK_EQ(got_503, 8);

  // Release held sockets; server must immediately accept healthy requests again.
  for (int fd : held) ::close(fd);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  Resp ok = http_req(port, "GET", "/health", "", 2000);
  CHECK_EQ(ok.status, 200);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 2: Stalled header (408), stalled body (408), and idle keep-alive (silent close)
// ---------------------------------------------------------------------------------------------------------------
void test_read_deadlines(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 8;
  cfg.worker_threads = 4;
  cfg.header_timeout_ms = 150;
  cfg.body_timeout_ms = 150;
  cfg.keep_alive_timeout_ms = 150;
  cfg.write_timeout_ms = 1000;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 2a. Stalled partial header -> HTTP 408 within header_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    const std::string partial = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    CHECK(server::send_all(fd, partial.data(), partial.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, 408);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  // 2b. Stalled request body -> HTTP 408 within body_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    const std::string partial =
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
        "Content-Length: 100\r\n\r\n{\"prompt\":";
    CHECK(server::send_all(fd, partial.data(), partial.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, 408);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  // 2c. Idle keep-alive socket -> closes silently (EOF, no 408) within keep_alive_timeout_ms.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    const std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
    CHECK(server::send_all(fd, req.data(), req.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);

    auto t0 = SteadyClock::now();
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int rc = ::poll(&pfd, 1, 2000);
    double ms = elapsed_ms(t0);
    CHECK(rc > 0);
    char tmp[256];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK_EQ(k, (ssize_t)0);  // clean EOF, no 408 body sent
    CHECK(ms >= 100.0 && ms < 1000.0);
    ::close(fd);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 3: Slow SSE reader cancels stream & releases gen_mu_ for both chat and completions
// ---------------------------------------------------------------------------------------------------------------
void test_slow_sse_cancellation(const tok::Tokenizer& tk) {
  FloodBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 8;
  cfg.worker_threads = 4;
  cfg.header_timeout_ms = 2000;
  cfg.body_timeout_ms = 2000;
  cfg.keep_alive_timeout_ms = 2000;
  cfg.write_timeout_ms = 2000;
  cfg.sse_write_timeout_ms = 150;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  auto run_slow_case = [&](const std::string& path, const std::string& slow_body, const std::string& fast_body) {
    int prev_cancelled = be.cancelled_count_.load();

    // Slow reader: tiny receive buffer and never calls recv().
    int slow_fd = connect_to(port, 4096);
    CHECK(slow_fd >= 0);
    std::string req = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(slow_body.size()) + "\r\n\r\n" + slow_body;
    CHECK(server::send_all(slow_fd, req.data(), req.size(), 1000));

    // Wait briefly so the slow request enters be_.generate() and fills TCP buffers.
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // Second healthy request must succeed once gen_mu_ is released by the SSE write timeout.
    auto t0 = SteadyClock::now();
    Resp r2 = http_req(port, "POST", path, fast_body, 3000);
    double ms = elapsed_ms(t0);
    CHECK_EQ(r2.status, 200);
    CHECK(ms < 1500.0);
    CHECK(be.cancelled_count_.load() > prev_cancelled);

    ::close(slow_fd);
  };

  run_slow_case(
      "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"thinking_mode":"chat","max_tokens":50000})",
      R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"thinking_mode":"chat","max_tokens":4})");

  run_slow_case(
      "/v1/completions",
      R"({"prompt":"hi","stream":true,"max_tokens":50000})",
      R"({"prompt":"hi","stream":false,"max_tokens":4})");

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 4: Server::stop() and ~Server() unblock active connections & join all workers promptly
// ---------------------------------------------------------------------------------------------------------------
void test_clean_teardown(const tok::Tokenizer& tk) {
  auto run_teardown = [&](bool explicit_stop) {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 8;
    cfg.worker_threads = 4;
    cfg.header_timeout_ms = 30000;
    cfg.body_timeout_ms = 30000;
    cfg.keep_alive_timeout_ms = 30000;
    cfg.write_timeout_ms = 30000;

    std::vector<int> fds;
    double stop_ms = 0.0;
    {
      server::Server srv(tk, be, cfg);
      CHECK(srv.start());
      int port = srv.port();

      // Open 6 connections (4 active in workers + 2 queued in pending_fds_), some idle in keep-alive.
      for (int i = 0; i < 6; i++) {
        int fd = connect_to(port);
        CHECK(fd >= 0);
        if (i < 2) {
          std::string req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
          CHECK(server::send_all(fd, req.data(), req.size(), 1000));
          std::string buf;
          Resp r;
          CHECK(read_resp_timeout(fd, buf, r, 2000));
          CHECK_EQ(r.status, 200);
        }
        fds.push_back(fd);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));

      auto t0 = SteadyClock::now();
      if (explicit_stop) {
        srv.stop();
        stop_ms = elapsed_ms(t0);
      } else {
        // Let ~Server() run at scope exit.
        struct ScopeTimer {
          SteadyClock::time_point t0;
          double* out;
          ~ScopeTimer() { *out = elapsed_ms(t0); }
        } st{t0, &stop_ms};
      }
    }
    // Must complete promptly (well under the old 5-second abandonment loop).
    CHECK(stop_ms < 1000.0);
    for (int fd : fds) ::close(fd);
  };

  run_teardown(true);
  run_teardown(false);
}

// ---------------------------------------------------------------------------------------------------------------
// Test 5: Async-signal-safe wait() wakeup on SIGINT and SIGTERM
// ---------------------------------------------------------------------------------------------------------------
volatile sig_atomic_t g_test_sig = 0;
int g_test_sig_fd = -1;

void test_sig_handler(int sig) {
  g_test_sig = sig ? sig : 1;
  int fd = g_test_sig_fd;
  if (fd >= 0) {
    char b = 1;
    ssize_t ignored = ::write(fd, &b, 1);
    (void)ignored;
  }
}

void test_signal_shutdown(const tok::Tokenizer& tk) {
  for (int sig : {SIGINT, SIGTERM}) {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 2;

    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int idle_fd = connect_to(srv.port());
    CHECK(idle_fd >= 0);

    int sig_pipe[2] = {-1, -1};
    CHECK(::pipe(sig_pipe) == 0);
    fcntl(sig_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(sig_pipe[1], F_SETFL, O_NONBLOCK);
    g_test_sig = 0;
    g_test_sig_fd = sig_pipe[1];

    struct sigaction sa{};
    sa.sa_handler = test_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    struct sigaction old_sa{};
    sigaction(sig, &sa, &old_sa);

    std::thread sender([sig] {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      ::kill(::getpid(), sig);
    });

    auto t0 = SteadyClock::now();
    srv.wait(&g_test_sig, sig_pipe[0]);
    srv.stop();
    double ms = elapsed_ms(t0);

    sender.join();
    sigaction(sig, &old_sa, nullptr);
    g_test_sig_fd = -1;
    ::close(sig_pipe[0]);
    ::close(sig_pipe[1]);
    ::close(idle_fd);

    CHECK_EQ((int)g_test_sig, sig);
    CHECK(ms < 1000.0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 6: Healthy streaming and non-streaming throughput / latency sanity check
// ---------------------------------------------------------------------------------------------------------------
void test_healthy_latency(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  int fd = connect_to(port);
  CHECK(fd >= 0);
  std::string buf;

  const int N = 100;
  const std::string body_nonstream =
      R"({"messages":[{"role":"user","content":"hello world benchmark test"}],"stream":false,"thinking_mode":"chat"})";
  const std::string req_nonstream =
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body_nonstream.size()) + "\r\n\r\n" + body_nonstream;

  auto t0 = SteadyClock::now();
  for (int i = 0; i < N; i++) {
    CHECK(server::send_all(fd, req_nonstream.data(), req_nonstream.size(), 2000));
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
  }
  double nonstream_ms = elapsed_ms(t0);

  const std::string body_stream =
      R"({"messages":[{"role":"user","content":"hello world benchmark test"}],"stream":true,"thinking_mode":"chat"})";
  const std::string req_stream =
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: " +
      std::to_string(body_stream.size()) + "\r\n\r\n" + body_stream;

  auto t1 = SteadyClock::now();
  for (int i = 0; i < N; i++) {
    CHECK(server::send_all(fd, req_stream.data(), req_stream.size(), 2000));
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
    CHECK(r.body.find("[DONE]") != std::string::npos);
  }
  double stream_ms = elapsed_ms(t1);
  ::close(fd);

  fprintf(stderr, "  healthy keep-alive latency: non-stream=%.3f ms/req, stream=%.3f ms/req (%d reqs each)\n",
          nonstream_ms / N, stream_ms / N, N);
  CHECK(nonstream_ms / N < 50.0);
  CHECK(stream_ms / N < 50.0);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 7: >16 concurrent / idle keep-alive connections do not starve new requests
// ---------------------------------------------------------------------------------------------------------------
void test_keep_alive_no_starvation(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;  // default max_connections == 64, worker_threads == 64, keep_alive_timeout_ms == 30000
  cfg.port = 0;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();

  // Open 24 (>16) keep-alive connections, send one request on each, and leave them idle.
  constexpr int kIdleConns = 24;
  std::vector<int> idle_fds;
  idle_fds.reserve(kIdleConns);
  const std::string health_req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
  for (int i = 0; i < kIdleConns; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    CHECK(server::send_all(fd, health_req.data(), health_req.size(), 2000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 2000));
    CHECK_EQ(r.status, 200);
    idle_fds.push_back(fd);
  }

  // New requests must complete promptly without waiting on the 30s keep-alive timeout.
  auto t0 = SteadyClock::now();
  for (int i = 0; i < 8; i++) {
    Resp r = http_req(port, "GET", "/health", "", 2000);
    CHECK_EQ(r.status, 200);
  }
  Resp chat = http_req(
      port, "POST", "/v1/chat/completions",
      R"({"messages":[{"role":"user","content":"ping"}],"stream":false,"thinking_mode":"chat"})",
      2000);
  CHECK_EQ(chat.status, 200);
  double ms = elapsed_ms(t0);
  CHECK(ms < 1500.0);

  for (int fd : idle_fds) ::close(fd);
  srv.stop();
}

// Backend that blocks in generate() until release() is called, counting total generate() invocations.
class GateBackend : public server::Backend {
 public:
  explicit GateBackend(const tok::Tokenizer& tk) : tk_(tk), tok_a_(tk.find_token("A")) {}
  std::string model_id() const override { return "gate-test"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams&,
                          const std::function<bool(int32_t)>& emit) override {
    generate_calls_.fetch_add(1, std::memory_order_relaxed);
    {
      std::unique_lock<std::mutex> lk(mu_);
      entered_ = true;
      cv_.notify_all();
      cv_.wait(lk, [&] { return released_; });
    }
    if (!emit(tok_a_)) return server::Finish::Cancelled;
    emit(tk_.eos());
    return server::Finish::Stop;
  }

  void wait_entered() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(2000), [&] { return entered_; });
  }

  void release() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      released_ = true;
    }
    cv_.notify_all();
  }

  void reset_gate() {
    std::lock_guard<std::mutex> lk(mu_);
    entered_ = false;
    released_ = false;
    generate_calls_.store(0, std::memory_order_relaxed);
  }

  std::atomic<int> generate_calls_{0};

 private:
  const tok::Tokenizer& tk_;
  int32_t tok_a_ = 0;
  std::mutex mu_;
  std::condition_variable cv_;
  bool entered_ = false;
  bool released_ = false;
};

// ---------------------------------------------------------------------------------------------------------------
// Test 8a: Queued requests skip be_.generate() when server is stopping
// ---------------------------------------------------------------------------------------------------------------
void test_skip_prefill_on_shutdown(const tok::Tokenizer& tk) {
  auto run_case = [&](const std::string& path, const std::string& body) {
    GateBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 8;
    cfg.worker_threads = 4;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    std::thread t1([&] { (void)http_req(port, "POST", path, body, 3000); });
    be.wait_entered();
    CHECK_EQ(be.generate_calls_.load(), 1);

    // Queue a second request behind gen_mu_.
    std::thread t2([&] { (void)http_req(port, "POST", path, body, 3000); });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    // Trigger shutdown while request 2 is waiting on gen_mu_, then release request 1.
    std::thread stopper([&] { srv.stop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    be.release();

    stopper.join();
    t1.join();
    t2.join();

    // Request 2 must have observed stopping_ after acquiring gen_mu_ and skipped be_.generate().
    CHECK_EQ(be.generate_calls_.load(), 1);
  };

  run_case("/v1/chat/completions",
           R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"thinking_mode":"chat","max_tokens":4})");
  run_case("/v1/chat/completions",
           R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"thinking_mode":"chat","max_tokens":4})");
  run_case("/v1/completions", R"({"prompt":"hi","stream":false,"max_tokens":4})");
  run_case("/v1/completions", R"({"prompt":"hi","stream":true,"max_tokens":4})");
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8b: Queued streaming requests skip be_.generate() if the SSE client disconnects while waiting on gen_mu_
// ---------------------------------------------------------------------------------------------------------------
void test_skip_prefill_on_sse_disconnect(const tok::Tokenizer& tk) {
  auto run_case = [&](const std::string& path, const std::string& first_body, const std::string& stream_body) {
    GateBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 8;
    cfg.worker_threads = 4;
    cfg.sse_keepalive_ms = 20;
    cfg.sse_write_timeout_ms = 100;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    std::thread t1([&] {
      Resp r = http_req(port, "POST", path, first_body, 3000);
      CHECK_EQ(r.status, 200);
    });
    be.wait_entered();
    CHECK_EQ(be.generate_calls_.load(), 1);

    // Connect a second streaming client, wait until SSE headers arrive (so it is queued on gen_mu_), then close.
    int fd2 = connect_to(port);
    CHECK(fd2 >= 0);
    std::string req2 = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                       "Content-Type: application/json\r\nContent-Length: " +
                       std::to_string(stream_body.size()) + "\r\n\r\n" + stream_body;
    CHECK(server::send_all(fd2, req2.data(), req2.size(), 1000));
    std::string hdr_buf;
    auto deadline = SteadyClock::now() + std::chrono::milliseconds(2000);
    while (hdr_buf.find("\r\n\r\n") == std::string::npos && SteadyClock::now() < deadline) {
      struct pollfd pfd{};
      pfd.fd = fd2;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, 50) > 0) {
        char tmp[1024];
        ssize_t k = ::recv(fd2, tmp, sizeof tmp, 0);
        if (k <= 0) break;
        hdr_buf.append(tmp, (size_t)k);
      }
    }
    CHECK(hdr_buf.find("200 OK") != std::string::npos);
    ::close(fd2);

    // Give SseWriter keepalive loop time to detect the closed peer socket and mark failed_.
    std::this_thread::sleep_for(std::chrono::milliseconds(150));

    be.release();
    t1.join();
    // Wait briefly so worker 2 acquires gen_mu_ and exits via the !sse.ok() guard.
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    CHECK_EQ(be.generate_calls_.load(), 1);
    srv.stop();
  };

  run_case("/v1/chat/completions",
           R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"thinking_mode":"chat","max_tokens":4})",
           R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"thinking_mode":"chat","max_tokens":4})");
  run_case("/v1/completions", R"({"prompt":"hi","stream":false,"max_tokens":4})",
           R"({"prompt":"hi","stream":true,"max_tokens":4})");
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8c: Non-blocking 503 rejection does not stall accept_loop() against stalled peers
// ---------------------------------------------------------------------------------------------------------------
void test_nonblocking_503_stalled_peers(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 2;
  cfg.worker_threads = 2;
  cfg.header_timeout_ms = 5000;
  cfg.body_timeout_ms = 5000;
  cfg.keep_alive_timeout_ms = 5000;
  cfg.write_timeout_ms = 2000;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // Saturate max_connections.
  std::vector<int> held;
  for (int i = 0; i < 2; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    held.push_back(fd);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  // Connect stalled peers (tiny rcvbuf, never read) interleaved with normal excess requests.
  auto t0 = SteadyClock::now();
  std::vector<int> stalled;
  for (int i = 0; i < 12; i++) {
    int fd = connect_to(port, 4096);
    CHECK(fd >= 0);
    stalled.push_back(fd);
  }
  int got_503 = 0;
  for (int i = 0; i < 8; i++) {
    Resp r = http_req(port, "GET", "/health", "", 1000);
    if (r.status == 503) {
      got_503++;
      CHECK(r.headers.find("Connection: close") != std::string::npos);
      CHECK(r.body.find("server busy") != std::string::npos);
    }
  }
  double ms = elapsed_ms(t0);
  CHECK_EQ(got_503, 8);
  CHECK(ms < 1000.0);

  for (int fd : stalled) ::close(fd);
  for (int fd : held) ::close(fd);
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  Resp ok = http_req(port, "GET", "/health", "", 2000);
  CHECK_EQ(ok.status, 200);
  srv.stop();
}

// Backend that throws std::runtime_error on call 1, an int on call 2, and succeeds thereafter.
class ThrowingBackend : public server::Backend {
 public:
  explicit ThrowingBackend(const tok::Tokenizer& tk) : tk_(tk) {}
  std::string model_id() const override { return "throwing-test"; }
  server::Finish generate(const std::vector<int32_t>&, const server::GenParams&,
                          const std::function<bool(int32_t)>& emit) override {
    int n = calls_.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) throw std::runtime_error("simulated backend failure");
    if (n == 1) throw 42;
    emit(tk_.eos());
    return server::Finish::Stop;
  }

  std::atomic<int> calls_{0};

 private:
  const tok::Tokenizer& tk_;
};

// ---------------------------------------------------------------------------------------------------------------
// Test 8d: Worker exception containment prevents std::terminate() and keeps server healthy
// ---------------------------------------------------------------------------------------------------------------
void test_worker_exception_containment(const tok::Tokenizer& tk) {
  ThrowingBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 2;
  cfg.worker_threads = 1;  // single worker so we also verify the worker thread survives exceptions

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  const std::string body =
      R"({"messages":[{"role":"user","content":"hi"}],"stream":false,"thinking_mode":"chat","max_tokens":4})";

  // Call 1 throws std::runtime_error; call 2 throws int (caught by catch (...)).
  (void)http_req(port, "POST", "/v1/chat/completions", body, 2000);
  (void)http_req(port, "POST", "/v1/chat/completions", body, 2000);
  CHECK_EQ(be.calls_.load(), 2);

  // Worker must still be alive, active_fds_ cleaned up, and subsequent requests succeed.
  Resp r_ok = http_req(port, "POST", "/v1/chat/completions", body, 2000);
  CHECK_EQ(r_ok.status, 200);
  Resp h_ok = http_req(port, "GET", "/health", "", 2000);
  CHECK_EQ(h_ok.status, 200);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8: /v1/tokenize vision token expansion (dimensions + raw base64 header), response_format parity, unloaded rejection
// ---------------------------------------------------------------------------------------------------------------
class VisionTestBackend : public server::Backend {
 public:
  explicit VisionTestBackend(const tok::Tokenizer& tk)
      : tk_(tk), img_tok_id_(tk.find_token("<｜deepseek_image｜>")), tok_a_(tk.find_token("A")) {}

  std::string model_id() const override { return "vision-test"; }
  int max_context() const override { return 4096; }

  server::BackendCapabilities capabilities() const override {
    server::BackendCapabilities c;
    c.vision_loaded = true;
    c.max_images_per_request = 4;
    c.max_image_edge = 4096;
    c.max_image_pixels = 4000000ull;
    c.max_request_pixels = 6000000ull;
    c.max_image_bytes = max_image_bytes_;
    return c;
  }

  static int siglip2_tokens(int width, int height) {
    const int p = 14, r = 3, min_pixels = 295936, max_n_token = 1024;
    int w = width, h = height;
    if (w > 0 && h > 0 && (int64_t)w * (int64_t)h < (int64_t)min_pixels) {
      const double ratio = std::sqrt((double)min_pixels / ((double)w * (double)h));
      w = (int)(w * ratio);
      h = (int)(h * ratio);
    }
    int best_w = ((w + p - 1) / p) * p;
    int best_h = ((h + p - 1) / p) * p;
    auto llm_grid = [&](int bh, int bw, int& lh, int& lw) {
      lh = ((bh / p) + r - 1) / r;
      lw = ((bw / p) + r - 1) / r;
    };
    auto num_tok = [](int lh, int lw) { return lh * (lw + 1) + 2; };
    int lh = 0, lw = 0;
    llm_grid(best_h, best_w, lh, lw);
    if (num_tok(lh, lw) > max_n_token) {
      const double asp = (double)h / (double)w;
      const double max_w_f = std::sqrt((double)(max_n_token - 2) / asp + 0.25) - 0.5;
      const double max_h_f = max_w_f * asp;
      const int cell = p * r;
      if (max_w_f < 1.0) {
        best_h = ((max_n_token - 2) / 2) * cell;
        best_w = cell;
      } else if (max_h_f < 1.0) {
        best_h = cell;
        best_w = (max_n_token - 3) * cell;
      } else {
        const double beta = std::min(std::floor(max_w_f) * cell / (double)w, std::floor(max_h_f) * cell / (double)h);
        best_h = (int)std::floor((double)h * beta / p) * p;
        best_w = (int)std::floor((double)w * beta / p) * p;
      }
      llm_grid(best_h, best_w, lh, lw);
    }
    return num_tok(lh, lw);
  }

  bool inspect_image_header(const uint8_t* bytes, size_t len, int& width, int& height,
                            std::string* err, int* http_status = nullptr) const override {
    if (http_status) *http_status = 400;
    width = 0;
    height = 0;
    if (len >= 24 && memcmp(bytes, "\x89PNG\r\n\x1a\n", 8) == 0 && memcmp(bytes + 12, "IHDR", 4) == 0) {
      auto be32 = [](const uint8_t* p) -> uint32_t {
        return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
      };
      width = (int)be32(bytes + 16);
      height = (int)be32(bytes + 20);
      if (width > 0 && height > 0) return true;
    }
    if (err) *err = "unsupported or corrupted image header";
    return false;
  }

  bool count_image_tokens(int width, int height, int& out_tokens,
                          std::string* err, int* http_status = nullptr) const override {
    if (fail_count_image_tokens_) {
      if (http_status) *http_status = count_image_tokens_status_;
      if (err) *err = count_image_tokens_err_;
      return false;
    }
    if (http_status) *http_status = 400;
    if (width <= 0 || height <= 0) {
      if (err) *err = "image dimensions must be positive";
      return false;
    }
    out_tokens = siglip2_tokens(width, height);
    return true;
  }

  bool prepare_images(const std::vector<json::Value>& image_blocks,
                      const std::vector<int32_t>& raw_ids,
                      std::vector<int32_t>& expanded_ids,
                      std::vector<server::ImageAttachment>& out_atts,
                      std::string* err,
                      int* http_status = nullptr) override {
    prepare_calls_++;
    expanded_ids.clear();
    out_atts.clear();
    size_t idx = 0;
    for (int32_t id : raw_ids) {
      if (id != img_tok_id_) {
        expanded_ids.push_back(id);
        continue;
      }
      if (idx >= image_blocks.size()) {
        if (http_status) *http_status = 400;
        if (err) *err = "image placeholder mismatch";
        return false;
      }
      idx++;
      int n_tokens = siglip2_tokens(64, 64);
      expanded_ids.insert(expanded_ids.end(), (size_t)n_tokens, img_tok_id_);
    }
    return true;
  }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams&,
                          const std::function<bool(int32_t)>& emit) override {
    last_prompt_tokens_ = (int)prompt.size();
    emit(tok_a_);
    emit(tk_.eos());
    return server::Finish::Stop;
  }

  int prepare_calls_ = 0;
  int last_prompt_tokens_ = 0;
  uint64_t max_image_bytes_ = 1048576ull;
  bool fail_count_image_tokens_ = false;
  int count_image_tokens_status_ = 400;
  std::string count_image_tokens_err_ = "injected count_image_tokens failure";

 private:
  const tok::Tokenizer& tk_;
  int32_t img_tok_id_ = -1;
  int32_t tok_a_ = 0;
};

void test_tokenize_vision_and_schema(const tok::Tokenizer& tk) {
  // Minimal valid 64x64 PNG header (24 bytes: PNG signature + IHDR length/type/width=64/height=64) in base64:
  // 89 50 4E 47 0D 0A 1A 0A 00 00 00 0D 49 48 44 52 00 00 00 40 00 00 00 40
  const std::string png64_b64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABA";
  const std::string png64_data_url = "data:image/png;base64," + png64_b64;

  // 1. Unloaded vision backend rejects images in /v1/tokenize with HTTP 400.
  {
    server::EchoBackend echo_be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, echo_be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const std::string req =
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":64,"height":64}},{"type":"text","text":"hi"}]}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
    Resp r = http_req(srv.port(), "POST", "/v1/tokenize", req, 2000);
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("vision projector") != std::string::npos);
    srv.stop();
  }

  // 2. Vision-enabled backend: dimension metadata, raw base64 header, response_format parity, and limits.
  {
    VisionTestBackend vbe(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, vbe, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    // Baseline text-only count.
    const std::string text_req =
        R"({"messages":[{"role":"user","content":"describe this"}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
    Resp r_text = http_req(port, "POST", "/v1/tokenize", text_req, 2000);
    CHECK_EQ(r_text.status, 200);
    json::Value j_text;
    CHECK(json::parse(r_text.body, j_text));
    const long long text_count = j_text["count"].as_int();
    CHECK(text_count > 0);
    CHECK(j_text["image_tokens"].is_null());

    // Dimension-only multimodal request (64x64 -> 184 SigLIP2 tokens).
    const std::string dim_req =
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":64,"height":64}},{"type":"text","text":"describe this"}]}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
    Resp r_dim = http_req(port, "POST", "/v1/tokenize", dim_req, 2000);
    CHECK_EQ(r_dim.status, 200);
    json::Value j_dim;
    CHECK(json::parse(r_dim.body, j_dim));
    const long long dim_count = j_dim["count"].as_int();
    CHECK_EQ(j_dim["image_tokens"].as_int(), 184);
    CHECK_EQ(j_dim["context_max"].as_int(), 4096);
    CHECK_EQ(j_dim["remaining"].as_int(), 4096 - dim_count);
    CHECK_EQ(vbe.prepare_calls_, 0);  // must NOT call prepare_images / GPU path

    // Raw base64 PNG header inspection matches dimension metadata count exactly.
    const std::string b64_req =
        std::string(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":")") +
        png64_data_url +
        R"("}},{"type":"text","text":"describe this"}]}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
    Resp r_b64 = http_req(port, "POST", "/v1/tokenize", b64_req, 2000);
    CHECK_EQ(r_b64.status, 200);
    json::Value j_b64;
    CHECK(json::parse(r_b64.body, j_b64));
    CHECK_EQ(j_b64["count"].as_int(), dim_count);
    CHECK_EQ(j_b64["image_tokens"].as_int(), 184);
    CHECK_EQ(vbe.prepare_calls_, 0);

    // Parity with Server::handle_chat for identical multimodal + json_schema request.
    const std::string schema_str =
        R"("response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}}})";
    const std::string mm_schema_tok_req =
        std::string(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":64,"height":64}},{"type":"text","text":"describe this"}]}],"chat_template_kwargs":{"thinking_mode":"chat"},)") +
        schema_str + "}";
    Resp r_mm_schema_tok = http_req(port, "POST", "/v1/tokenize", mm_schema_tok_req, 2000);
    CHECK_EQ(r_mm_schema_tok.status, 200);
    json::Value j_mm_schema_tok;
    CHECK(json::parse(r_mm_schema_tok.body, j_mm_schema_tok));
    CHECK(j_mm_schema_tok["count"].as_int() > dim_count);

    const std::string mm_schema_chat_req =
        std::string(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":")") +
        png64_data_url +
        R"("}},{"type":"text","text":"describe this"}]}],"stream":false,"chat_template_kwargs":{"thinking_mode":"chat"},)" +
        schema_str + "}";
    Resp r_chat = http_req(port, "POST", "/v1/chat/completions", mm_schema_chat_req, 2000);
    CHECK_EQ(r_chat.status, 200);
    json::Value j_chat;
    CHECK(json::parse(r_chat.body, j_chat));
    CHECK_EQ(j_mm_schema_tok["count"].as_int(), j_chat["usage"]["prompt_tokens"].as_int());
    CHECK_EQ(j_mm_schema_tok["count"].as_int(), (long long)vbe.last_prompt_tokens_);

    // Invalid explicit dimensions return 400.
    const std::string bad_dim_req =
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":-1,"height":64}}]}]})";
    Resp r_bad_dim = http_req(port, "POST", "/v1/tokenize", bad_dim_req, 2000);
    CHECK_EQ(r_bad_dim.status, 400);

    // Oversized dimensions exceed max_image_edge -> 413.
    const std::string big_dim_req =
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":5000,"height":64}}]}]})";
    Resp r_big_dim = http_req(port, "POST", "/v1/tokenize", big_dim_req, 2000);
    CHECK_EQ(r_big_dim.status, 413);

    // return_tokens=true expands image placeholder tokens so tokens.size() == count.
    const std::string ret_tok_req =
        R"({"return_tokens":true,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":64,"height":64}},{"type":"image_url","image_url":{"width":120,"height":80}},{"type":"text","text":"compare"}]}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
    Resp r_ret_tok = http_req(port, "POST", "/v1/tokenize", ret_tok_req, 2000);
    CHECK_EQ(r_ret_tok.status, 200);
    json::Value j_ret_tok;
    CHECK(json::parse(r_ret_tok.body, j_ret_tok));
    const long long expected_img_toks = (long long)VisionTestBackend::siglip2_tokens(64, 64) +
                                        (long long)VisionTestBackend::siglip2_tokens(120, 80);
    CHECK_EQ(j_ret_tok["image_tokens"].as_int(), expected_img_toks);
    CHECK(j_ret_tok["tokens"].is_array());
    CHECK_EQ(j_ret_tok["tokens"].size(), (size_t)j_ret_tok["count"].as_int());
    const int32_t img_tok_id = tk.find_token("<｜deepseek_image｜>");
    long long expanded_img_count = 0;
    for (const auto& tv : j_ret_tok["tokens"].arr()) {
      if (tv.as_int() == (long long)img_tok_id) expanded_img_count++;
    }
    CHECK_EQ(expanded_img_count, expected_img_toks);

    // Strict base64 rejection matches VisionEncoder (non-zero trailing padding bits, bad padding, 1-char remainder).
    const std::vector<std::string> bad_b64 = {
        "AB==", "AAB=", "AAAA=", "AA=", "AAA==", "AA=A", "AA==xyz", "A",
    };
    for (const auto& bad : bad_b64) {
      const std::string bad_req =
          std::string(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,)") +
          bad + R"("}}]}]})";
      Resp r_bad = http_req(port, "POST", "/v1/tokenize", bad_req, 2000);
      CHECK_EQ(r_bad.status, 400);
    }

    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 8b: /v1/tokenize image URL security, block formats, size caps, and multimodal budget/error guards (CPU)
// ---------------------------------------------------------------------------------------------------------------
void test_tokenize_image_security_and_budgets(const tok::Tokenizer& tk) {
  // Minimal valid 64x64 PNG header (24 bytes) in base64.
  const std::string png64_b64 = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABA";
  const std::string png64_data_url = "data:image/png;base64," + png64_b64;

  auto wrap_user_block = [](const std::string& block_json) {
    return std::string(R"({"messages":[{"role":"user","content":[)") + block_json +
           R"(,{"type":"text","text":"describe"}]}],"chat_template_kwargs":{"thinking_mode":"chat"}})";
  };

  // 1. Default VisionTestBackend: URL security rejections, block format parsing, and multimodal budget guards.
  {
    VisionTestBackend vbe(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, vbe, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    // 1a. Remote http:// and https:// URLs -> 400 (SSRF protection).
    {
      Resp r_http = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"url":"http://example.com/a.png"}})"), 2000);
      CHECK_EQ(r_http.status, 400);
      CHECK(r_http.body.find("remote http(s)") != std::string::npos);

      Resp r_https = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"url":"https://example.com/a.png"}})"), 2000);
      CHECK_EQ(r_https.status, 400);
      CHECK(r_https.body.find("remote http(s)") != std::string::npos);
    }

    // 1b. Local file path -> 400.
    {
      Resp r_path = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"url":"/etc/hosts"}})"), 2000);
      CHECK_EQ(r_path.status, 400);
      CHECK(r_path.body.find("local file image paths") != std::string::npos);
    }

    // 1c. Non-;base64 data: URL and missing-comma data: URL -> 400.
    {
      Resp r_non_b64 = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"url":"data:image/png,notbase64"}})"), 2000);
      CHECK_EQ(r_non_b64.status, 400);
      CHECK(r_non_b64.body.find("unsupported data: image URL") != std::string::npos);

      Resp r_no_comma = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"url":"data:image/png;base64"}})"), 2000);
      CHECK_EQ(r_no_comma.status, 400);
      CHECK(r_no_comma.body.find("unsupported data: image URL") != std::string::npos);
    }

    // 1d. Invalid raw base64 in block["data"] -> 400.
    {
      Resp r_bad_raw = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image","data":"!!!invalid!!!"})"), 2000);
      CHECK_EQ(r_bad_raw.status, 400);
      CHECK(r_bad_raw.body.find("invalid base64 image data") != std::string::npos);
    }

    // 1e. Empty Anthropic source object -> 400.
    {
      Resp r_empty_src = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image","source":{}})"), 2000);
      CHECK_EQ(r_empty_src.status, 400);
      CHECK(r_empty_src.body.find("image.source missing data or url") != std::string::npos);
    }

    // 1f. Unrecognized image block format -> 400.
    {
      Resp r_unrec = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image"})"), 2000);
      CHECK_EQ(r_unrec.status, 400);
      CHECK(r_unrec.body.find("unrecognized image block format") != std::string::npos);
    }

    // 1g. All supported inline image block formats -> 200 with 184 image tokens.
    const std::vector<std::string> valid_blocks = {
        std::string(R"({"type":"image","data":")") + png64_b64 + R"("})",
        std::string(R"({"type":"image","source":{"type":"base64","media_type":"image/png","data":")") +
            png64_b64 + R"("}})",
        std::string(R"({"type":"image","source":{"type":"url","url":")") + png64_data_url + R"("}})",
        std::string(R"({"type":"image_url","image_url":")") + png64_data_url + R"("})",
        std::string(R"({"type":"image","url":")") + png64_data_url + R"("})",
    };
    for (const auto& blk : valid_blocks) {
      Resp r_ok = http_req(port, "POST", "/v1/tokenize", wrap_user_block(blk), 2000);
      CHECK_EQ(r_ok.status, 200);
      json::Value j_ok;
      CHECK(json::parse(r_ok.body, j_ok));
      CHECK_EQ(j_ok["image_tokens"].as_int(), 184);
    }

    // 1h. Exceeding max_images_per_request (5 > 4) -> 413.
    {
      const std::string five_imgs =
          R"({"messages":[{"role":"user","content":[)"
          R"({"type":"image_url","image_url":{"width":64,"height":64}},)"
          R"({"type":"image_url","image_url":{"width":64,"height":64}},)"
          R"({"type":"image_url","image_url":{"width":64,"height":64}},)"
          R"({"type":"image_url","image_url":{"width":64,"height":64}},)"
          R"({"type":"image_url","image_url":{"width":64,"height":64}})"
          R"(]}]})";
      Resp r_many = http_req(port, "POST", "/v1/tokenize", five_imgs, 2000);
      CHECK_EQ(r_many.status, 413);
      CHECK(r_many.body.find("too many images in request") != std::string::npos);
    }

    // 1i. Image placeholder count mismatch -> 400.
    // Literal <｜deepseek_image｜> in user text alongside an image block is rejected with 400.
    {
      const std::string lit_ph =
          R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"width":64,"height":64}},{"type":"text","text":"extra <｜deepseek_image｜>"}]}]})";
      Resp r_lit = http_req(port, "POST", "/v1/tokenize", lit_ph, 2000);
      CHECK_EQ(r_lit.status, 400);
    }
    // System message specifying both content and content_blocks is rejected with 400 by chat formatting.
    {
      const std::string both_fields_req =
          R"({"messages":[{"role":"system","content":"sys","content_blocks":[{"type":"image_url","image_url":{"width":64,"height":64}}]},{"role":"user","content":"hi"}]})";
      Resp r_both = http_req(port, "POST", "/v1/tokenize", both_fields_req, 2000);
      CHECK_EQ(r_both.status, 400);
      CHECK(r_both.body.find("both content and content_blocks") != std::string::npos);
    }
    // Tokenizer lacking <｜deepseek_image｜> passes chat formatting with 0 placeholder token IDs
    // vs 1 image block, directly exercising Server::handle_tokenize's placeholder count mismatch guard.
    {
      auto tk_no_img = make_test_tokenizer(/*include_image_token=*/false);
      CHECK(tk_no_img != nullptr);
      VisionTestBackend vbe_no_img(*tk_no_img);
      server::ServerConfig cfg_no_img;
      cfg_no_img.port = 0;
      server::Server srv_no_img(*tk_no_img, vbe_no_img, cfg_no_img);
      std::string err_no_img;
      CHECK(srv_no_img.start(&err_no_img));
      Resp r_mm = http_req(
          srv_no_img.port(), "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"width":64,"height":64}})"), 2000);
      CHECK_EQ(r_mm.status, 400);
      CHECK(r_mm.body.find("image placeholder count mismatch") != std::string::npos);
      CHECK_EQ(vbe_no_img.prepare_calls_, 0);
      srv_no_img.stop();
    }
    // Tokenizer lacking <｜deepseek_image｜> passes chat formatting with 1 image block but encodes 0
    // placeholder tokens, directly exercising Server::handle_tokenize's placeholder count mismatch guard.
    {
      auto tk_no_img = make_test_tokenizer(/*include_image_token=*/false);
      CHECK(tk_no_img != nullptr);
      VisionTestBackend vbe_no_img(*tk_no_img);
      server::ServerConfig cfg_no_img;
      cfg_no_img.port = 0;
      server::Server srv_no_img(*tk_no_img, vbe_no_img, cfg_no_img);
      std::string err_no_img;
      CHECK(srv_no_img.start(&err_no_img));
      Resp r_mm = http_req(
          srv_no_img.port(), "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"width":64,"height":64}})"), 2000);
      CHECK_EQ(r_mm.status, 400);
      CHECK(r_mm.body.find("image placeholder count mismatch") != std::string::npos);
      CHECK_EQ(vbe_no_img.prepare_calls_, 0);
      srv_no_img.stop();
    }

    // 1j. inspect_image_header failure propagation (valid base64 non-PNG bytes "hello" -> 400).
    {
      Resp r_hdr = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image","data":"aGVsbG8="})"), 2000);
      CHECK_EQ(r_hdr.status, 400);
      CHECK(r_hdr.body.find("unsupported or corrupted image header") != std::string::npos);
    }

    // 1k. Single-image max_image_pixels cap (2001x2000 = 4,002,000 > 4,000,000) -> 413.
    {
      Resp r_px = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(R"({"type":"image_url","image_url":{"width":2001,"height":2000}})"), 2000);
      CHECK_EQ(r_px.status, 413);
      CHECK(r_px.body.find("exceed vision budget") != std::string::npos);
    }

    // 1l. Aggregate max_request_pixels cap across multiple valid images (2 x 2000x2000 = 8M > 6M) -> 413.
    {
      const std::string agg_px =
          R"({"messages":[{"role":"user","content":[)"
          R"({"type":"image_url","image_url":{"width":2000,"height":2000}},)"
          R"({"type":"image_url","image_url":{"width":2000,"height":2000}})"
          R"(]}]})";
      Resp r_agg = http_req(port, "POST", "/v1/tokenize", agg_px, 2000);
      CHECK_EQ(r_agg.status, 413);
      CHECK(r_agg.body.find("total image pixels in request exceed vision budget") != std::string::npos);
    }

    CHECK_EQ(vbe.prepare_calls_, 0);
    srv.stop();
  }

  // 2. Small max_image_bytes_ (32 bytes): verify both streaming decode cap (b64_over) and
  //    pre-decode char-length cap (max_b64_chars = (32/3 + 2)*4 + 4096 = 4144) for raw base64 and data: URLs.
  {
    VisionTestBackend vbe(tk);
    vbe.max_image_bytes_ = 32ull;
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, vbe, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    // 24-byte PNG header still succeeds under 32-byte limit.
    {
      Resp r_ok = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(std::string(R"({"type":"image","data":")") + png64_b64 + R"("})"), 2000);
      CHECK_EQ(r_ok.status, 200);
    }

    const std::string b64_stream_over(48, 'A');  // 48 chars <= 4144, decodes to 36 bytes > 32 -> b64_over
    const std::string b64_char_over(4200, 'A');  // 4200 chars > 4144 -> pre-decode char-length cap

    // Raw base64 streaming decode cap -> 413.
    {
      Resp r = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(std::string(R"({"type":"image","data":")") + b64_stream_over + R"("})"), 2000);
      CHECK_EQ(r.status, 413);
      CHECK(r.body.find("exceeds compressed size limit") != std::string::npos);
    }

    // Raw base64 pre-decode char-length cap -> 413.
    {
      Resp r = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(std::string(R"({"type":"image","data":")") + b64_char_over + R"("})"), 2000);
      CHECK_EQ(r.status, 413);
      CHECK(r.body.find("exceeds compressed size limit") != std::string::npos);
    }

    // data: URL streaming decode cap -> 413.
    {
      Resp r = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(std::string(R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)") +
                          b64_stream_over + R"("}})"),
          2000);
      CHECK_EQ(r.status, 413);
      CHECK(r.body.find("exceeds compressed size limit") != std::string::npos);
    }

    // data: URL pre-decode char-length cap -> 413.
    {
      Resp r = http_req(
          port, "POST", "/v1/tokenize",
          wrap_user_block(std::string(R"({"type":"image_url","image_url":{"url":"data:image/png;base64,)") +
                          b64_char_over + R"("}})"),
          2000);
      CHECK_EQ(r.status, 413);
      CHECK(r.body.find("exceeds compressed size limit") != std::string::npos);
    }

    CHECK_EQ(vbe.prepare_calls_, 0);
    srv.stop();
  }

  // 3. count_image_tokens error status propagation: 4xx preserved (422), non-4xx clamped to 400 (500 -> 400).
  {
    VisionTestBackend vbe(tk);
    vbe.fail_count_image_tokens_ = true;
    vbe.count_image_tokens_status_ = 422;
    vbe.count_image_tokens_err_ = "unprocessable image grid";
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, vbe, cfg);
    std::string err;
    CHECK(srv.start(&err));
    Resp r_422 = http_req(
        srv.port(), "POST", "/v1/tokenize",
        wrap_user_block(R"({"type":"image_url","image_url":{"width":64,"height":64}})"), 2000);
    CHECK_EQ(r_422.status, 422);
    CHECK(r_422.body.find("unprocessable image grid") != std::string::npos);
    CHECK_EQ(vbe.prepare_calls_, 0);
    srv.stop();
  }
  {
    VisionTestBackend vbe(tk);
    vbe.fail_count_image_tokens_ = true;
    vbe.count_image_tokens_status_ = 500;
    vbe.count_image_tokens_err_ = "internal token counter error";
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, vbe, cfg);
    std::string err;
    CHECK(srv.start(&err));
    Resp r_500 = http_req(
        srv.port(), "POST", "/v1/tokenize",
        wrap_user_block(R"({"type":"image_url","image_url":{"width":64,"height":64}})"), 2000);
    CHECK_EQ(r_500.status, 400);
    CHECK(r_500.body.find("internal token counter error") != std::string::npos);
    CHECK_EQ(vbe.prepare_calls_, 0);
    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 9: Auth, bodyless routes, and method/path checks reject before reading body bytes and close connection
// ---------------------------------------------------------------------------------------------------------------
void test_header_validation_before_body_read(const tok::Tokenizer& tk) {
  std::string ui_file = "/tmp/macseek_http_srv_ui_" + std::to_string((long)getpid()) + ".html";
  const std::string ui_html = "<!doctype html><html><body>UI</body></html>";
  if (FILE* f = std::fopen(ui_file.c_str(), "wb")) {
    std::fwrite(ui_html.data(), 1, ui_html.size(), f);
    std::fclose(f);
  }
  struct UiGuard {
    std::string p;
    ~UiGuard() { std::remove(p.c_str()); }
  } ui_guard{ui_file};

  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.api_key = "test-secret-key";
  cfg.ui_path = ui_file;
  cfg.header_timeout_ms = 2000;
  cfg.body_timeout_ms = 2000;
  cfg.keep_alive_timeout_ms = 2000;
  cfg.write_timeout_ms = 2000;
  cfg.max_body_bytes = 64u << 20;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();

  auto send_headers_only_expect = [&](const std::string& raw_headers, int expected_status,
                                      bool expect_www_auth = false,
                                      const std::string& expected_allow = "",
                                      bool is_head = false) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    CHECK(server::send_all(fd, raw_headers.data(), raw_headers.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 1000, !is_head));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, expected_status);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    if (expect_www_auth) {
      CHECK(r.headers.find("WWW-Authenticate: Bearer") != std::string::npos);
    }
    if (!expected_allow.empty()) {
      CHECK(r.headers.find("Allow: " + expected_allow) != std::string::npos);
    }
    // Must reject immediately without waiting for body_timeout_ms (2000 ms).
    CHECK(ms < 1000.0);
    // Server must close the connection immediately after sending the rejection;
    // for HEAD, zero body bytes may arrive after \r\n\r\n.
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    int rc = ::poll(&pfd, 1, 1000);
    CHECK(rc > 0);
    char tmp[64];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK_EQ(k, (ssize_t)0);
    if (is_head) CHECK(buf.empty());
    ::close(fd);
  };

  // 8a. Unauthenticated requests with large Content-Length receive 401 + Connection: close immediately.
  send_headers_only_expect(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Content-Length: 67108864\r\n\r\n",
      401, /*expect_www_auth=*/true);

  send_headers_only_expect(
      "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Authorization: Bearer wrong-key\r\n"
      "Content-Length: 100000000\r\n\r\n",
      401, /*expect_www_auth=*/true);

  // HEAD unauthenticated with Content-Length > 0 returns 401 with zero body bytes.
  send_headers_only_expect(
      "HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      401, /*expect_www_auth=*/true, "", /*is_head=*/true);

  // 8b. Bodyless public and protected routes with Content-Length > 0 receive 413 + Connection: close immediately.
  const std::string auth_hdr = "Authorization: Bearer test-secret-key\r\n";
  send_headers_only_expect(
      "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      413);
  send_headers_only_expect(
      "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      413);
  send_headers_only_expect(
      "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      413, false, "", /*is_head=*/true);
  send_headers_only_expect(
      "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      413);
  send_headers_only_expect(
      "HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      413, false, "", /*is_head=*/true);
  send_headers_only_expect(
      "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      413);
  send_headers_only_expect(
      "GET /v1/stats HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      413);
  send_headers_only_expect(
      "GET /v1/props HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      413);

  // 8c. Unknown paths (404) and disallowed methods (405 with Allow) with Content-Length > 0 reject immediately.
  send_headers_only_expect(
      "POST /nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      404);
  send_headers_only_expect(
      "HEAD /nonexistent HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      404, false, "", /*is_head=*/true);
  send_headers_only_expect(
      "POST /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      405, false, "GET, HEAD, OPTIONS");
  send_headers_only_expect(
      "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      405, false, "GET, HEAD, OPTIONS");
  send_headers_only_expect(
      "POST /index.html HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 1048576\r\n\r\n",
      405, false, "GET, HEAD, OPTIONS");
  send_headers_only_expect(
      "POST /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      405, false, "GET, HEAD, OPTIONS");
  send_headers_only_expect(
      "PUT /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      405, false, "POST, OPTIONS");
  send_headers_only_expect(
      "HEAD /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      405, false, "POST, OPTIONS", /*is_head=*/true);

  // 8c-2. HEAD / and HEAD /index.html are public bodyless routes -> 200 with empty body (even with api_key set);
  // POST / and POST /index.html (bodyless) -> 405 with Allow: GET, HEAD, OPTIONS.
  for (const char* path : {"/", "/index.html"}) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string req = std::string("HEAD ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, req.data(), req.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 1000, /*read_body=*/false));
    char tmp[64];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK_EQ(k, (ssize_t)0);
    ::close(fd);
    CHECK_EQ(r.status, 200);
    CHECK(buf.empty());
    CHECK(r.headers.find("Content-Length: " + std::to_string(ui_html.size())) != std::string::npos);

    Resp pr = http_req(port, "POST", path);
    CHECK_EQ(pr.status, 405);
    CHECK(pr.headers.find("Allow: GET, HEAD, OPTIONS") != std::string::npos);
  }

  // 8d. Valid keep-alive requests (including Content-Length: 0 on GET and >64 KiB authenticated POST) stay fast.
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string buf;
    auto t0 = SteadyClock::now();

    const std::string get_cl0 =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 0\r\n\r\n";
    CHECK(server::send_all(fd, get_cl0.data(), get_cl0.size(), 1000));
    Resp r1;
    CHECK(read_resp_timeout(fd, buf, r1, 2000));
    CHECK_EQ(r1.status, 200);
    CHECK(r1.headers.find("Connection: keep-alive") != std::string::npos);

    // >64 KiB body on authenticated POST /v1/tokenize exercises buffer move/reclamation on keep-alive.
    std::string big_text(70u << 10, 'a');
    std::string big_body = R"({"content":")" + big_text + R"("})";
    std::string post_big =
        "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\n" + auth_hdr +
        "Content-Type: application/json\r\nContent-Length: " +
        std::to_string(big_body.size()) + "\r\n\r\n" + big_body;
    CHECK(server::send_all(fd, post_big.data(), post_big.size(), 2000));
    Resp r2;
    CHECK(read_resp_timeout(fd, buf, r2, 2000));
    CHECK_EQ(r2.status, 200);
    CHECK(r2.headers.find("Connection: keep-alive") != std::string::npos);

    CHECK(server::send_all(fd, get_cl0.data(), get_cl0.size(), 1000));
    Resp r3;
    CHECK(read_resp_timeout(fd, buf, r3, 2000));
    CHECK_EQ(r3.status, 200);
    CHECK(r3.headers.find("Connection: keep-alive") != std::string::npos);

    double ms = elapsed_ms(t0);
    CHECK(ms < 1500.0);
    ::close(fd);
  }

  // 8e. Disallowed Host on unknown path with large Content-Length rejects with 403 before body read (not 404).
  send_headers_only_expect(
      "POST /nonexistent HTTP/1.1\r\nHost: evil.example\r\n" + auth_hdr + "Content-Length: 1048576\r\n\r\n",
      403);
  send_headers_only_expect(
      "PUT /nonexistent HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 1048576\r\n\r\n",
      403);

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 9: Non-blocking 503 rejections under send-buffer pressure (short writes + EAGAIN backpressure)
// ---------------------------------------------------------------------------------------------------------------
void test_nonblocking_503_backpressure(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  cfg.max_connections = 8;
  cfg.worker_threads = 8;
  cfg.write_timeout_ms = 250;

  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // Fill all max_connections slots.
  std::vector<int> held;
  for (int i = 0; i < cfg.max_connections; i++) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    held.push_back(fd);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(40));

  // 8a. Short write on initial 503 ::send() must complete via POLLOUT multiplexing with exact payload.
  {
    ScopedSend503Fault fault(Send503Fault::ShortWriteOnce);
    Resp r = http_req(port, "GET", "/health", "", 2000);
    CHECK_EQ(r.status, 503);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(r.headers.find("Content-Type: application/json") != std::string::npos);
    CHECK(r.body.find("server busy: max connections reached") != std::string::npos);
    CHECK(r.body.find("server_error") != std::string::npos);
    CHECK(g_send_503_hits.load(std::memory_order_relaxed) >= 1);
  }

  // 8b. 8 excess connections hitting EAGAIN on 503 writes must not stall accept_loop for GET /health.
  {
    ScopedSend503Fault fault(Send503Fault::EagainAll);
    std::vector<int> excess;
    for (int i = 0; i < 8; i++) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      excess.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Free one slot and verify GET /health is accepted promptly (well under reject_to = 250 ms).
    ::close(held.back());
    held.pop_back();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

    auto t0 = SteadyClock::now();
    Resp ok = http_req(port, "GET", "/health", "", 2000);
    double ms = elapsed_ms(t0);
    CHECK_EQ(ok.status, 200);
    CHECK(ms < 50.0);
    CHECK(g_send_503_hits.load(std::memory_order_relaxed) >= 8);

    for (int fd : excess) ::close(fd);
  }

  for (int fd : held) ::close(fd);
  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 9: Bounded pending_rejects cap and descriptor leak cleanup under excess connection floods
// ---------------------------------------------------------------------------------------------------------------
void test_pending_rejects_bounded_no_fd_leak(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 4;
    cfg.write_timeout_ms = 120;

    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    std::vector<int> held;
    for (int i = 0; i < cfg.max_connections; i++) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      held.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    constexpr int kFlood = 16;
    std::vector<int> excess;
    {
      ScopedSend503Fault fault(Send503Fault::EagainAll);
      for (int i = 0; i < kFlood; i++) {
        int fd = connect_to(port);
        CHECK(fd >= 0);
        excess.push_back(fd);
      }
      // Give accept_loop time to accept all 16 excess connections; at most max_connections (4)
      // may remain in pending_rejects while the other 12 overflow sockets close immediately.
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      int closed_early = 0;
      for (int fd : excess) {
        if (peer_closed_within(fd, 0)) closed_early++;
      }
      CHECK(closed_early >= kFlood - cfg.max_connections);

      // After reject_to (120 ms) elapses, all remaining pending_rejects entries must expire and close.
      int closed_after_expiry = 0;
      for (int fd : excess) {
        if (peer_closed_within(fd, 350)) closed_after_expiry++;
      }
      CHECK_EQ(closed_after_expiry, kFlood);
    }

    for (int fd : excess) ::close(fd);
    for (int fd : held) ::close(fd);
    srv.stop();
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 10: Server::stop() completes in < 50 ms during active 503 backpressure and closes pending rejects
// ---------------------------------------------------------------------------------------------------------------
void test_stop_fast_during_503_backpressure(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 4;
    cfg.write_timeout_ms = 250;

    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    std::vector<int> held;
    for (int i = 0; i < cfg.max_connections; i++) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      held.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    std::vector<int> excess;
    {
      ScopedSend503Fault fault(Send503Fault::EagainAll);
      for (int i = 0; i < cfg.max_connections; i++) {
        int fd = connect_to(port);
        CHECK(fd >= 0);
        excess.push_back(fd);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));

      auto t0 = SteadyClock::now();
      srv.stop();
      double stop_ms = elapsed_ms(t0);
      CHECK(stop_ms < 50.0);

      // Every pending rejected socket must have been closed immediately by accept_loop's exit guard.
      for (int fd : excess) {
        CHECK(peer_closed_within(fd, 50));
      }
    }

    for (int fd : excess) ::close(fd);
    for (int fd : held) ::close(fd);
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 11: /v1/tokenize & /tokenize prompt byte limits and direct token ID serialization
// ---------------------------------------------------------------------------------------------------------------
class FixedContextBackend : public server::EchoBackend {
 public:
  FixedContextBackend(const tok::Tokenizer& tk, int max_ctx) : server::EchoBackend(tk), max_ctx_(max_ctx) {}
  int max_context() const override { return max_ctx_; }

 private:
  int max_ctx_ = 0;
};

void test_tokenize_limits_and_serialization(const tok::Tokenizer& tk) {
  // Part A: max_context() > 0 -> prompt_byte_limit() = min(max_body_bytes, max_ctx * 32)
  {
    constexpr int kMaxCtx = 16;  // limit = 512 bytes
    constexpr size_t kLimit = (size_t)kMaxCtx * 32;
    FixedContextBackend be(tk, kMaxCtx);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_body_bytes = 1u << 20;
    cfg.max_prompt_bytes = 4u << 20;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    // Preserved HTTP 400 validation errors
    CHECK_EQ(http_req(port, "POST", "/v1/tokenize", "{bad").status, 400);
    CHECK_EQ(http_req(port, "POST", "/v1/tokenize", "{}").status, 400);
    CHECK_EQ(http_req(port, "POST", "/v1/tokenize", R"({"content":123})").status, 400);
    CHECK_EQ(http_req(port, "POST", "/v1/tokenize",
                      R"({"content":"a","messages":[{"role":"user","content":"a"}]})")
                 .status,
             400);

    // Oversized content -> HTTP 413 with standard error_json format on both /v1/tokenize and /tokenize
    {
      json::Value req = json::Value::object();
      req.set("content", json::Value(std::string(kLimit + 1, 'a')));
      req.set("return_tokens", json::Value(true));
      for (const char* path : {"/v1/tokenize", "/tokenize"}) {
        Resp r = http_req(port, "POST", path, req.dump());
        CHECK_EQ(r.status, 413);
        json::Value j;
        std::string jerr;
        CHECK(json::parse(r.body, j, &jerr));
        CHECK(j["error"]["message"].str().find("prompt too large") != std::string::npos);
        CHECK_EQ(j["error"]["type"].str(), std::string("invalid_request_error"));
      }
    }

    // Content exactly at prompt_byte_limit() -> HTTP 200 with exact token ID parity
    {
      const std::string exact(kLimit, 'b');
      const auto expected = tk.encode(exact, true, false);
      json::Value req = json::Value::object();
      req.set("content", json::Value(exact));
      req.set("return_tokens", json::Value(true));
      Resp r = http_req(port, "POST", "/v1/tokenize", req.dump());
      CHECK_EQ(r.status, 200);
      json::Value j;
      std::string jerr;
      CHECK(json::parse(r.body, j, &jerr));
      CHECK_EQ(j["count"].as_int(), (long long)expected.size());
      CHECK_EQ(j["context_max"].as_int(), (long long)kMaxCtx);
      CHECK_EQ(j["remaining"].as_int(), 0LL);
      CHECK(j["tokens"].is_array());
      CHECK_EQ(j["tokens"].size(), expected.size());
      for (size_t i = 0; i < expected.size() && i < j["tokens"].size(); i++) {
        CHECK_EQ(j["tokens"][i].as_int(), (long long)expected[i]);
      }
    }

    // Oversized messages (formatted prompt > max_prompt) -> HTTP 413
    {
      json::Value msg = json::Value::object();
      msg.set("role", json::Value("user"));
      msg.set("content", json::Value(std::string(kLimit + 1, 'c')));
      json::Value msgs = json::Value::array();
      msgs.push_back(std::move(msg));
      json::Value req = json::Value::object();
      req.set("messages", std::move(msgs));
      req.set("return_tokens", json::Value(true));
      Resp r = http_req(port, "POST", "/v1/tokenize", req.dump());
      CHECK_EQ(r.status, 413);
      json::Value j;
      std::string jerr;
      CHECK(json::parse(r.body, j, &jerr));
      CHECK(j["error"]["message"].str().find("prompt too large") != std::string::npos);
    }

    // return_tokens: true with mixed text & special token -> exact JSON & token ID parity
    {
      const std::string text = "hello <think> world!";
      const auto expected = tk.encode(text, true, false);
      Resp r = http_req(port, "POST", "/tokenize",
                        R"({"content":"hello <think> world!","return_tokens":true})");
      CHECK_EQ(r.status, 200);
      json::Value j;
      std::string jerr;
      CHECK(json::parse(r.body, j, &jerr));
      CHECK_EQ(j["count"].as_int(), (long long)expected.size());
      CHECK_EQ(j["context_max"].as_int(), (long long)kMaxCtx);
      CHECK_EQ(j["remaining"].as_int(),
               std::max<long long>(0, (long long)kMaxCtx - (long long)expected.size()));
      CHECK(j["tokens"].is_array());
      CHECK_EQ(j["tokens"].size(), expected.size());
      for (size_t i = 0; i < expected.size() && i < j["tokens"].size(); i++) {
        CHECK_EQ(j["tokens"][i].as_int(), (long long)expected[i]);
      }
    }

    // return_tokens: false omits "tokens" key
    {
      const std::string text = "hello";
      const auto expected = tk.encode(text, true, false);
      Resp r = http_req(port, "POST", "/v1/tokenize",
                        R"({"content":"hello","return_tokens":false})");
      CHECK_EQ(r.status, 200);
      json::Value j;
      std::string jerr;
      CHECK(json::parse(r.body, j, &jerr));
      CHECK_EQ(j["count"].as_int(), (long long)expected.size());
      CHECK_EQ(j["context_max"].as_int(), (long long)kMaxCtx);
      CHECK_EQ(j["remaining"].as_int(), (long long)kMaxCtx - (long long)expected.size());
      CHECK(j.find("tokens") == nullptr);
    }

    // Empty input with return_tokens: true emits "tokens": []
    {
      Resp r = http_req(port, "POST", "/v1/tokenize",
                        R"({"content":"","return_tokens":true})");
      CHECK_EQ(r.status, 200);
      CHECK(r.body.find("\"tokens\": []") != std::string::npos);
      json::Value j;
      std::string jerr;
      CHECK(json::parse(r.body, j, &jerr));
      CHECK_EQ(j["count"].as_int(), 0LL);
      CHECK_EQ(j["context_max"].as_int(), (long long)kMaxCtx);
      CHECK_EQ(j["remaining"].as_int(), (long long)kMaxCtx);
      CHECK(j["tokens"].is_array());
      CHECK_EQ(j["tokens"].size(), (size_t)0);
    }

    srv.stop();
  }

  // Part B: max_context() <= 0 falls back to cfg_.max_prompt_bytes
  {
    server::EchoBackend be(tk);  // max_context() == 0
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_body_bytes = 1u << 20;
    cfg.max_prompt_bytes = 128;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    // 129 bytes > cfg.max_prompt_bytes (128) -> HTTP 413
    json::Value over = json::Value::object();
    over.set("content", json::Value(std::string(129, 'x')));
    Resp r_over = http_req(port, "POST", "/v1/tokenize", over.dump());
    CHECK_EQ(r_over.status, 413);

    // 128 bytes == cfg.max_prompt_bytes -> HTTP 200, context_max == 0, remaining == 0
    json::Value ok = json::Value::object();
    ok.set("content", json::Value(std::string(128, 'x')));
    ok.set("return_tokens", json::Value(true));
    Resp r_ok = http_req(port, "POST", "/v1/tokenize", ok.dump());
    CHECK_EQ(r_ok.status, 200);
    json::Value j;
    std::string jerr;
    CHECK(json::parse(r_ok.body, j, &jerr));
    CHECK_EQ(j["count"].as_int(), 128LL);
    CHECK_EQ(j["context_max"].as_int(), 0LL);
    CHECK_EQ(j["remaining"].as_int(), 0LL);
    CHECK(j["tokens"].is_array());
    CHECK_EQ(j["tokens"].size(), (size_t)128);

    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 13: HTTP security hardening (Host, Origin, LAN 0.0.0.0, Content-Type, security headers, sanitized UI errors)
// ---------------------------------------------------------------------------------------------------------------
Resp send_raw_http(int port, const std::string& raw, int timeout_ms = 5000) {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  if (server::send_all(fd, raw.data(), raw.size(), timeout_ms)) {
    std::string buf;
    read_resp_timeout(fd, buf, r, timeout_ms);
  }
  ::close(fd);
  return r;
}

std::string lower_hdrs(const std::string& s) {
  std::string out = s;
  for (char& c : out) c = (char)tolower((unsigned char)c);
  return out;
}

class CountingBackend : public server::EchoBackend {
 public:
  explicit CountingBackend(const tok::Tokenizer& tk) : EchoBackend(tk) {}
  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    generate_calls.fetch_add(1, std::memory_order_relaxed);
    return EchoBackend::generate(prompt, p, emit);
  }
  std::atomic<int> generate_calls{0};
};

void test_http_security_hardening(const tok::Tokenizer& tk) {
  const std::string ui_path = "/tmp/macseek_sec_ui_" + std::to_string((long)getpid()) + ".html";
  const std::string ui_html = "<!doctype html><html><body>MacSeek UI</body></html>";
  {
    std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
    out << ui_html;
  }

  CountingBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.ui_path = ui_path;
  cfg.max_ui_bytes = 512;
  cfg.cors_origins = {"https://allowed.example"};
  server::append_allowed_hosts(cfg.allowed_hosts, "proxy.internal, edge.example:8443");

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  auto check_baseline = [&](const std::string& hdrs) {
    std::string lh = lower_hdrs(hdrs);
    CHECK(lh.find("x-content-type-options: nosniff\r\n") != std::string::npos);
    CHECK(lh.find("x-frame-options: deny\r\n") != std::string::npos);
    CHECK(lh.find("referrer-policy: no-referrer\r\n") != std::string::npos);
    CHECK(lh.find("content-security-policy:") != std::string::npos);
  };

  // 1. Host header validation (DNS rebinding protection + duplicate/missing Host + allowed_hosts)
  {
    Resp evil = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: evil.example:8080\r\nConnection: close\r\n\r\n");
    CHECK_EQ(evil.status, 403);

    Resp wrong_port = send_raw_http(port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(wrong_port.status, 403);

    Resp dup = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(dup.status, 400);

    Resp missing_11 = send_raw_http(port, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n");
    CHECK_EQ(missing_11.status, 400);

    Resp ok_ip = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_ip.status, 200);

    Resp ok_lh = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: localhost:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_lh.status, 200);

    Resp ok_v6 = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: [::1]:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_v6.status, 200);

    Resp ok_allowed = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: proxy.internal:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_allowed.status, 200);

    // Reverse proxy Host without port and explicit host:port entry in allowed_hosts
    Resp ok_proxy_noport = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: proxy.internal\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_proxy_noport.status, 200);

    Resp ok_edge_port = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: edge.example:8443\r\nConnection: close\r\n\r\n");
    CHECK_EQ(ok_edge_port.status, 200);

    Resp bad_edge_port = send_raw_http(
        port, "GET /health HTTP/1.1\r\nHost: edge.example:9999\r\nConnection: close\r\n\r\n");
    CHECK_EQ(bad_edge_port.status, 403);
  }

  // 2. Content-Type validation on /v1/tokenize, /v1/chat/completions, /v1/completions
  {
    const std::pair<std::string, std::string> endpoints[] = {
        {"/v1/tokenize", R"({"content":"hello"})"},
        {"/v1/chat/completions", R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":false})"},
        {"/v1/completions", R"({"prompt":"hi","stream":false})"},
    };
    for (const auto& [path, body] : endpoints) {
      int calls_before = be.generate_calls.load();
      std::string req_plain = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                              "\r\nContent-Type: text/plain\r\nConnection: close\r\nContent-Length: " +
                              std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_plain = send_raw_http(port, req_plain);
      CHECK_EQ(r_plain.status, 415);
      CHECK_EQ(be.generate_calls.load(), calls_before);

      std::string req_missing = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                                "\r\nConnection: close\r\nContent-Length: " +
                                std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_missing = send_raw_http(port, req_missing);
      CHECK_EQ(r_missing.status, 415);
      CHECK_EQ(be.generate_calls.load(), calls_before);

      std::string req_ok = "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                           "\r\nContent-Type: application/json; charset=utf-8\r\nConnection: close\r\nContent-Length: " +
                           std::to_string(body.size()) + "\r\n\r\n" + body;
      Resp r_ok = send_raw_http(port, req_ok);
      CHECK_EQ(r_ok.status, 200);
    }
  }

  // 3. Origin validation on JSON POST routes (never invokes Backend::generate() on rejection)
  {
    const std::string chat_body = R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":false})";
    auto post_with_origin = [&](const std::string& path, const std::string& body, const std::string& origin_hdr,
                                const std::string& host_hdr = "") {
      std::string host = host_hdr.empty() ? ("127.0.0.1:" + std::to_string(port)) : host_hdr;
      std::string req = "POST " + path + " HTTP/1.1\r\nHost: " + host +
                        "\r\nContent-Type: application/json\r\n";
      if (!origin_hdr.empty()) req += "Origin: " + origin_hdr + "\r\n";
      req += "Connection: close\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
      return send_raw_http(port, req);
    };

    int calls_before = be.generate_calls.load();
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/completions", R"({"prompt":"hi","stream":false})", "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/tokenize", R"({"content":"hi"})", "https://evil.example").status, 403);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "null").status, 403);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://evil.example", "proxy.internal").status, 403);
    CHECK_EQ(be.generate_calls.load(), calls_before);

    // Same-origin (loopback, reverse-proxy Host) and allowlisted origins succeed
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "http://127.0.0.1:" + std::to_string(port)).status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "http://localhost:" + std::to_string(port)).status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://allowed.example").status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://proxy.internal", "proxy.internal").status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "https://edge.example:8443", "edge.example:8443").status, 200);
    CHECK_EQ(post_with_origin("/v1/chat/completions", chat_body, "").status, 200);
  }

  // 4. Security headers on HTML, JSON, SSE, and 204 OPTIONS (omitting Content-Length + preserving ACRH reflection)
  {
    Resp r_html = http_req(port, "GET", "/");
    CHECK_EQ(r_html.status, 200);
    check_baseline(r_html.headers);
    {
      std::string lh = lower_hdrs(r_html.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("script-src 'self' 'unsafe-inline'") != std::string::npos);
      CHECK(lh.find("img-src 'self' data: blob:") != std::string::npos);
      CHECK(lh.find("frame-ancestors 'none'") != std::string::npos);
    }

    Resp r_json = http_req(port, "GET", "/health");
    CHECK_EQ(r_json.status, 200);
    check_baseline(r_json.headers);
    {
      std::string lh = lower_hdrs(r_json.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }

    Resp r_sse = http_req(
        port, "POST", "/v1/chat/completions",
        R"({"messages":[{"role":"user","content":"hi"}],"thinking_mode":"chat","stream":true})");
    CHECK_EQ(r_sse.status, 200);
    check_baseline(r_sse.headers);
    {
      std::string lh = lower_hdrs(r_sse.headers);
      CHECK(lh.find("cache-control: no-cache, no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }

    // 204 OPTIONS must omit Content-Length and preserve ACRH reflection + Vary
    Resp r_opt = send_raw_http(
        port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                  "\r\nOrigin: https://allowed.example\r\n"
                  "Access-Control-Request-Headers: X-Custom-Header, Authorization\r\n"
                  "Connection: close\r\n\r\n");
    CHECK_EQ(r_opt.status, 204);
    check_baseline(r_opt.headers);
    {
      std::string lh = lower_hdrs(r_opt.headers);
      CHECK(lh.find("content-length:") == std::string::npos);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
      CHECK(lh.find("access-control-allow-origin: https://allowed.example\r\n") != std::string::npos);
      CHECK(lh.find("vary: origin, access-control-request-headers\r\n") != std::string::npos);
      CHECK(lh.find("access-control-allow-headers: x-custom-header, authorization\r\n") != std::string::npos);
    }
  }

  // 5. Sanitized UI error responses never leak ui_path or strerror(errno)
  {
    auto check_no_leak = [&](const Resp& r, int expected_status, const std::string& expected_msg) {
      CHECK_EQ(r.status, expected_status);
      CHECK(r.body.find(ui_path) == std::string::npos);
      CHECK(r.body.find(strerror(ENOENT)) == std::string::npos);
      CHECK(r.body.find(strerror(EACCES)) == std::string::npos);
      CHECK(r.body.find(expected_msg) != std::string::npos);
    };

    {
      std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
      out << std::string(1024, 'X');
    }
    check_no_leak(http_req(port, "GET", "/"), 413, "UI file exceeds maximum size");

    {
      std::ofstream out(ui_path, std::ios::binary | std::ios::trunc);
      out << "<html>ok</html>";
    }
    if (::chmod(ui_path.c_str(), 0000) == 0 && ::geteuid() != 0) {
      check_no_leak(http_req(port, "GET", "/"), 500, "failed to load UI file");
      ::chmod(ui_path.c_str(), 0600);
    }

    ::unlink(ui_path.c_str());
    check_no_leak(http_req(port, "GET", "/"), 404, "UI file not available");

    CHECK(::mkdir(ui_path.c_str(), 0700) == 0);
    check_no_leak(http_req(port, "GET", "/index.html"), 500, "failed to load UI file");
    ::rmdir(ui_path.c_str());
  }

  srv.stop();

  // 6. Wildcard LAN bind (0.0.0.0): allow same-origin LAN Origin matching Host, block cross-origin Origin
  {
    server::EchoBackend lan_be(tk);
    server::ServerConfig lan_cfg;
    lan_cfg.host = "0.0.0.0";
    lan_cfg.port = 0;
    server::Server lan_srv(tk, lan_be, lan_cfg);
    CHECK(lan_srv.start(&err));
    const int lan_port = lan_srv.port();
    CHECK(lan_port > 0);
    CHECK(!lan_srv.is_loopback());

    const std::string body = R"({"content":"lan test"})";
    const std::string lan_host = "192.168.1.50:" + std::to_string(lan_port);

    // Same-origin LAN browser request -> 200
    Resp ok_lan = send_raw_http(
        lan_port, "POST /v1/tokenize HTTP/1.1\r\nHost: " + lan_host +
                      "\r\nOrigin: http://" + lan_host +
                      "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    CHECK_EQ(ok_lan.status, 200);

    // Cross-origin request on wildcard bind -> 403
    Resp evil_lan = send_raw_http(
        lan_port, "POST /v1/tokenize HTTP/1.1\r\nHost: " + lan_host +
                      "\r\nOrigin: http://evil.example"
                      "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    CHECK_EQ(evil_lan.status, 403);

    // Different-port Origin on same LAN IP -> 403
    Resp wrong_port_lan = send_raw_http(
        lan_port, "POST /v1/tokenize HTTP/1.1\r\nHost: " + lan_host +
                      "\r\nOrigin: http://192.168.1.50:1"
                      "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
    CHECK_EQ(wrong_port_lan.status, 403);

    lan_srv.stop();
  }

  // 7. Preformatted 503 rejection response includes baseline security headers + CSP + Cache-Control
  {
    server::EchoBackend cap_be(tk);
    server::ServerConfig cap_cfg;
    cap_cfg.port = 0;
    cap_cfg.max_connections = 1;
    cap_cfg.worker_threads = 1;
    cap_cfg.header_timeout_ms = 5000;
    server::Server cap_srv(tk, cap_be, cap_cfg);
    CHECK(cap_srv.start(&err));
    const int cap_port = cap_srv.port();

    int hold_fd = connect_to(cap_port);
    CHECK(hold_fd >= 0);
    std::string partial = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n";
    CHECK(server::send_all(hold_fd, partial.data(), partial.size(), 1000));
    std::this_thread::sleep_for(std::chrono::milliseconds(40));

    Resp r503 = http_req(cap_port, "GET", "/health", "", 2000);
    CHECK_EQ(r503.status, 503);
    check_baseline(r503.headers);
    {
      std::string lh = lower_hdrs(r503.headers);
      CHECK(lh.find("cache-control: no-store\r\n") != std::string::npos);
      CHECK(lh.find("content-security-policy: default-src 'none'; frame-ancestors 'none'\r\n") != std::string::npos);
    }

    ::close(hold_fd);
    cap_srv.stop();
  }
}

void test_invalid_port_rejection(const tok::Tokenizer& tk) {
  server::EchoBackend be(tk);
  for (int bad_port : {-1, -65536, 65536, 65616}) {
    server::ServerConfig cfg;
    cfg.port = bad_port;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(!srv.start(&err));
    CHECK(err.find("invalid port") != std::string::npos);
  }
  // Ephemeral port 0 remains valid.
  {
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    CHECK(srv.port() > 0);
    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 14: Pre-body POST Origin/Content-Type validation, duplicate headers, and RFC 9110 Connection tokens
// ---------------------------------------------------------------------------------------------------------------
void test_prebody_post_validation_and_rfc_connection(const tok::Tokenizer& tk) {
  CountingBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.header_timeout_ms = 2000;
  cfg.body_timeout_ms = 2000;
  cfg.keep_alive_timeout_ms = 2000;
  cfg.write_timeout_ms = 2000;
  cfg.max_body_bytes = 64u << 20;

  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  auto send_headers_only_expect_close = [&](const std::string& raw_headers, int expected_status) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    auto t0 = SteadyClock::now();
    CHECK(server::send_all(fd, raw_headers.data(), raw_headers.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 1000));
    double ms = elapsed_ms(t0);
    CHECK_EQ(r.status, expected_status);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    // Must reject immediately before body_timeout_ms (2000 ms).
    CHECK(ms < 1000.0);
    CHECK(peer_closed_within(fd, 1000));
    ::close(fd);
  };

  // 1. Pre-body 403 (disallowed Origin) and 415 (non-JSON / missing Content-Type) with unsent bodies
  //    (both large Content-Length and Transfer-Encoding: chunked) across all ProtectedPost routes.
  const char* post_paths[] = {"/v1/tokenize", "/v1/chat/completions", "/v1/completions"};
  int calls_before = be.generate_calls.load();
  for (const char* path : post_paths) {
    const std::string p(path);
    // Disallowed Origin with large unsent Content-Length -> immediate 403 + Connection: close.
    send_headers_only_expect_close(
        "POST " + p + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
            "\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\n"
            "Content-Length: 1048576\r\n\r\n",
        403);

    // Disallowed Origin with unsent chunked body -> immediate 403 + Connection: close.
    send_headers_only_expect_close(
        "POST " + p + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
            "\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\n"
            "Transfer-Encoding: chunked\r\n\r\n",
        403);

    // Non-JSON Content-Type with large unsent Content-Length -> immediate 415 + Connection: close.
    send_headers_only_expect_close(
        "POST " + p + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
            "\r\nContent-Type: text/plain\r\nContent-Length: 1048576\r\n\r\n",
        415);

    // Missing Content-Type with unsent chunked body -> immediate 415 + Connection: close.
    send_headers_only_expect_close(
        "POST " + p + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
            "\r\nTransfer-Encoding: chunked\r\n\r\n",
        415);
  }

  // 2. Precedence: cross-origin + non-JSON POST returns 403 before 415 (and closes on unread body).
  send_headers_only_expect_close(
      "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
          "\r\nOrigin: https://evil.example\r\nContent-Type: text/plain\r\n"
          "Content-Length: 1048576\r\n\r\n",
      403);
  CHECK_EQ(be.generate_calls.load(), calls_before);

  // 3. Keep-alive reuse is preserved on 403 and 415 when Content-Length: 0 (no unread body).
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string buf;

    const std::string bad_origin_cl0 =
        "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
        "\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\nContent-Length: 0\r\n\r\n";
    CHECK(server::send_all(fd, bad_origin_cl0.data(), bad_origin_cl0.size(), 1000));
    Resp r1;
    CHECK(read_resp_timeout(fd, buf, r1, 1000));
    CHECK_EQ(r1.status, 403);
    CHECK(r1.headers.find("Connection: keep-alive") != std::string::npos);

    const std::string bad_ct_cl0 =
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
        "\r\nContent-Type: text/plain\r\nContent-Length: 0\r\n\r\n";
    CHECK(server::send_all(fd, bad_ct_cl0.data(), bad_ct_cl0.size(), 1000));
    Resp r2;
    CHECK(read_resp_timeout(fd, buf, r2, 1000));
    CHECK_EQ(r2.status, 415);
    CHECK(r2.headers.find("Connection: keep-alive") != std::string::npos);

    const std::string ok_health =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, ok_health.data(), ok_health.size(), 1000));
    Resp r3;
    CHECK(read_resp_timeout(fd, buf, r3, 1000));
    CHECK_EQ(r3.status, 200);
    CHECK(peer_closed_within(fd, 1000));
    ::close(fd);
  }

  // 4. Duplicate Origin and Authorization headers are rejected with 400 Bad Request on live server.
  {
    Resp dup_origin = send_raw_http(
        port, "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                  "\r\nOrigin: http://127.0.0.1:" + std::to_string(port) +
                  "\r\nOrigin: https://evil.example\r\nContent-Type: application/json\r\n"
                  "Content-Length: 0\r\nConnection: close\r\n\r\n");
    CHECK_EQ(dup_origin.status, 400);

    Resp dup_auth = send_raw_http(
        port, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                  "\r\nAuthorization: Bearer one\r\nauthorization: Bearer two\r\n"
                  "Connection: close\r\n\r\n");
    CHECK_EQ(dup_auth.status, 400);
  }

  // 5. RFC 9110 §7.6.1 Connection token parsing (comma-separated, OWS, case-insensitive, multi-line).
  auto expect_conn_close = [&](const std::string& raw_req) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    CHECK(server::send_all(fd, raw_req.data(), raw_req.size(), 1000));
    std::string buf;
    Resp r;
    CHECK(read_resp_timeout(fd, buf, r, 1000));
    CHECK_EQ(r.status, 200);
    CHECK(r.headers.find("Connection: close") != std::string::npos);
    CHECK(peer_closed_within(fd, 1000));
    ::close(fd);
  };

  auto expect_conn_keepalive_reusable = [&](const std::string& first_req) {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string buf;
    CHECK(server::send_all(fd, first_req.data(), first_req.size(), 1000));
    Resp r1;
    CHECK(read_resp_timeout(fd, buf, r1, 1000));
    CHECK_EQ(r1.status, 200);
    CHECK(r1.headers.find("Connection: keep-alive") != std::string::npos);

    const std::string second_req =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, second_req.data(), second_req.size(), 1000));
    Resp r2;
    CHECK(read_resp_timeout(fd, buf, r2, 1000));
    CHECK_EQ(r2.status, 200);
    CHECK(peer_closed_within(fd, 1000));
    ::close(fd);
  };

  const std::string host_line = "Host: 127.0.0.1:" + std::to_string(port) + "\r\n";

  // HTTP/1.1: close token anywhere (single-line, mixed case, or multi-line) forces close.
  expect_conn_close("GET /health HTTP/1.1\r\n" + host_line + "Connection: keep-alive, close\r\n\r\n");
  expect_conn_close("GET /health HTTP/1.1\r\n" + host_line + "Connection: upgrade, , Close \t\r\n\r\n");
  expect_conn_close("GET /health HTTP/1.1\r\n" + host_line + "Connection: keep-alive\r\nConnection: close\r\n\r\n");

  // HTTP/1.1: empty segments / other tokens without close keep connection alive.
  expect_conn_keepalive_reusable("GET /health HTTP/1.1\r\n" + host_line + "Connection: , upgrade , \t ,\r\n\r\n");

  // HTTP/1.0: keep-alive enabled only when keep-alive token is present without close.
  expect_conn_keepalive_reusable("GET /health HTTP/1.0\r\n" + host_line + "Connection: , Keep-Alive , upgrade\r\n\r\n");
  expect_conn_keepalive_reusable("GET /health HTTP/1.0\r\n" + host_line +
                                 "Connection: upgrade\r\nConnection: keep-alive\r\n\r\n");
  expect_conn_close("GET /health HTTP/1.0\r\n" + host_line + "Connection: keep-alive, close\r\n\r\n");
  expect_conn_close("GET /health HTTP/1.0\r\n" + host_line + "Connection: upgrade\r\n\r\n");

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Test 15: accept_loop recovers from transient ::accept errors (EMFILE, ENFILE, ENOBUFS, ENOMEM)
// ---------------------------------------------------------------------------------------------------------------
void test_accept_transient_errors_recovery(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 2;

    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    const int transient_errnos[] = {EMFILE, ENFILE, ENOBUFS, ENOMEM};
    for (int injected : transient_errnos) {
      ScopedAcceptFault fault(injected, 2);
      Resp r = http_req(port, "GET", "/health", "", 2000);
      CHECK_EQ(r.status, 200);
      CHECK_EQ(g_accept_fault_hits.load(std::memory_order_relaxed), 2);
    }

    srv.stop();
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 16: EMFILE on ::accept immediately closes pending_rejects sockets and recovers without FD leaks
// ---------------------------------------------------------------------------------------------------------------
void test_accept_emfile_reclaims_pending_rejects(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 2;
    cfg.worker_threads = 2;
    cfg.write_timeout_ms = 250;

    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    std::vector<int> held;
    for (int i = 0; i < cfg.max_connections; i++) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      held.push_back(fd);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    std::vector<int> excess;
    {
      ScopedSend503Fault send_fault(Send503Fault::EagainAll);
      for (int i = 0; i < cfg.max_connections; i++) {
        int fd = connect_to(port);
        CHECK(fd >= 0);
        excess.push_back(fd);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      for (int fd : excess) {
        CHECK(!peer_closed_within(fd, 0));
      }

      int trigger_fd = -1;
      {
        ScopedAcceptFault accept_fault(EMFILE, 1);
        trigger_fd = connect_to(port);
        CHECK(trigger_fd >= 0);

        auto wait_deadline = SteadyClock::now() + std::chrono::milliseconds(200);
        while (g_accept_fault_hits.load(std::memory_order_relaxed) < 1 && SteadyClock::now() < wait_deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        CHECK_EQ(g_accept_fault_hits.load(std::memory_order_relaxed), 1);

        // Both pending_rejects sockets must close immediately on EMFILE, well before the 250 ms reject_to.
        for (int fd : excess) {
          CHECK(peer_closed_within(fd, 80));
        }
      }
      if (trigger_fd >= 0) ::close(trigger_fd);
    }

    for (int fd : excess) ::close(fd);
    for (int fd : held) ::close(fd);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    // Server must resume accepting and serving healthy requests after EMFILE recovery.
    Resp ok = http_req(port, "GET", "/health", "", 2000);
    CHECK_EQ(ok.status, 200);

    srv.stop();
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 17: accept_loop recovers from transient ::poll errors (EAGAIN, ENOMEM)
// ---------------------------------------------------------------------------------------------------------------
void test_poll_transient_errors_recovery(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    const int transient_errnos[] = {EAGAIN, ENOMEM};
    for (int injected : transient_errnos) {
      server::EchoBackend be(tk);
      server::ServerConfig cfg;
      cfg.port = 0;
      cfg.max_connections = 4;
      cfg.worker_threads = 2;

      ScopedPollFault poll_fault(injected, 3);
      server::Server srv(tk, be, cfg);
      std::string err;
      CHECK(srv.start(&err));
      const int port = srv.port();

      Resp r = http_req(port, "GET", "/health", "", 2000);
      CHECK_EQ(r.status, 200);
      CHECK_EQ(g_poll_fault_hits.load(std::memory_order_relaxed), 3);

      srv.stop();
    }
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Test 18: Server::stop() wakes immediately (< 50 ms) during active ::accept backoff without busy-spinning
// ---------------------------------------------------------------------------------------------------------------
void test_stop_fast_during_accept_backoff(const tok::Tokenizer& tk) {
  const int fds_before = count_open_fds();
  {
    server::EchoBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    cfg.max_connections = 4;
    cfg.worker_threads = 2;

    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();

    int client_fd = -1;
    {
      ScopedAcceptFault accept_fault(EMFILE, 100);
      client_fd = connect_to(port);
      CHECK(client_fd >= 0);

      // Wait for 5 consecutive EMFILEs (backoffs: 10, 20, 40, 80 -> 5th sets 160 ms backoff).
      auto wait_deadline = SteadyClock::now() + std::chrono::milliseconds(1000);
      while (g_accept_fault_hits.load(std::memory_order_relaxed) < 5 && SteadyClock::now() < wait_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      CHECK(g_accept_fault_hits.load(std::memory_order_relaxed) >= 5);

      // Sleep 30 ms inside the 160 ms backoff window and confirm accept_loop is not busy-spinning.
      const int hits_at_backoff = g_accept_fault_hits.load(std::memory_order_relaxed);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      CHECK_EQ(g_accept_fault_hits.load(std::memory_order_relaxed), hits_at_backoff);

      // Stop must wake accept_loop immediately via wake_pipe_ rather than waiting for the remaining ~130 ms.
      auto t0 = SteadyClock::now();
      srv.stop();
      double stop_ms = elapsed_ms(t0);
      CHECK(stop_ms < 50.0);
    }

    if (client_fd >= 0) ::close(client_fd);
  }
  if (fds_before >= 0) {
    const int fds_after = count_open_fds();
    CHECK_EQ(fds_after, fds_before);
  }
}
}  // namespace

extern "C" int accept(int sockfd, struct sockaddr* addr, socklen_t* addrlen) {
  int rem = g_accept_fault_remaining.load(std::memory_order_acquire);
  while (rem > 0) {
    if (g_accept_fault_remaining.compare_exchange_weak(rem, rem - 1, std::memory_order_acq_rel,
                                                       std::memory_order_acquire)) {
      g_accept_fault_hits.fetch_add(1, std::memory_order_relaxed);
      errno = g_accept_fault_errno.load(std::memory_order_relaxed);
      return -1;
    }
  }
  return get_real_accept()(sockfd, addr, addrlen);
}

extern "C" int poll(struct pollfd* fds, nfds_t nfds, int timeout) {
  if (nfds >= 2) {
    int rem = g_poll_fault_remaining.load(std::memory_order_acquire);
    while (rem > 0) {
      if (g_poll_fault_remaining.compare_exchange_weak(rem, rem - 1, std::memory_order_acq_rel,
                                                         std::memory_order_acquire)) {
        g_poll_fault_hits.fetch_add(1, std::memory_order_relaxed);
        errno = g_poll_fault_errno.load(std::memory_order_relaxed);
        return -1;
      }
    }
  }
  return get_real_poll()(fds, nfds, timeout);
}

extern "C" ssize_t send(int fd, const void* buf, size_t len, int flags) {
  const int mode = g_send_503_fault.load(std::memory_order_acquire);
  if (mode != (int)Send503Fault::Off && buf && len >= 12 &&
      std::memcmp(buf, "HTTP/1.1 503", 12) == 0) {
    g_send_503_hits.fetch_add(1, std::memory_order_relaxed);
    if (mode == (int)Send503Fault::EagainAll) {
      errno = EAGAIN;
      return -1;
    }
    if (mode == (int)Send503Fault::ShortWriteOnce) {
      bool do_short = false;
      {
        std::lock_guard<std::mutex> lk(g_short_write_mu);
        do_short = g_short_written_fds.insert(fd).second;
      }
      if (do_short && len > 16) {
        return get_real_send()(fd, buf, 16, flags);
      }
    }
  }
  return get_real_send()(fd, buf, len, flags);
}

int main() {
  auto tk = make_test_tokenizer();
  if (!tk) return 1;

  test_connection_cap_503(*tk);
  test_read_deadlines(*tk);
  test_slow_sse_cancellation(*tk);
  test_clean_teardown(*tk);
  test_signal_shutdown(*tk);
  test_healthy_latency(*tk);
  test_keep_alive_no_starvation(*tk);
  test_tokenize_vision_and_schema(*tk);
  test_tokenize_image_security_and_budgets(*tk);
  test_skip_prefill_on_shutdown(*tk);
  test_skip_prefill_on_sse_disconnect(*tk);
  test_nonblocking_503_stalled_peers(*tk);
  test_worker_exception_containment(*tk);
  test_header_validation_before_body_read(*tk);
  test_nonblocking_503_backpressure(*tk);
  test_pending_rejects_bounded_no_fd_leak(*tk);
  test_stop_fast_during_503_backpressure(*tk);
  test_tokenize_limits_and_serialization(*tk);
  test_http_security_hardening(*tk);
  test_prebody_post_validation_and_rfc_connection(*tk);
  test_invalid_port_rejection(*tk);
  test_accept_transient_errors_recovery(*tk);
  test_accept_emfile_reclaims_pending_rejects(*tk);
  test_poll_transient_errors_recovery(*tk);
  test_stop_fast_during_accept_backoff(*tk);

  fprintf(stderr, "test_http_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
