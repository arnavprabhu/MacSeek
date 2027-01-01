// Standalone hermetic HTTP server E2E tests (pure CPU, no GGUF weights, mmproj, or Metal GPU required).
// Covers read_request(), HTTP/1.0 & HTTP/1.1 keep-alive, routes/CORS/405/UI/stats/props, parse_params()/parse_stop(),
// SSE & non-streaming chat completions (reasoning, DSML tool calls, malformed DSML fallback, include_usage,
// Finish::Error, client disconnect cancellation, UTF-8 hold-back, timings_json, SSE keepalive), /v1/completions prompt validation,
// EchoBackend parity, and non-GPU multimodal guard paths.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "model/ds41.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }   \
  } while (0)
#define CHECK_EQ(a, b)                                                                            \
  do {                                                                                            \
    auto _a = (a); auto _b = (b);                                                                 \
    if (_a == _b) g_pass++;                                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }    \
  } while (0)
#define CHECK_NEAR(a, b, eps)                                                                        \
  do {                                                                                               \
    double _a = (double)(a); double _b = (double)(b);                                                \
    if (std::fabs(_a - _b) <= (eps)) g_pass++;                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: |%.6f - %.6f| <= %.6f\n", __FILE__, __LINE__, _a, _b, (double)(eps)); } \
  } while (0)

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Synthetic tokenizer (matches tests/test_vision.mm pattern; 256 byte tokens + DeepSeek control/special tokens)
// ---------------------------------------------------------------------------------------------------------------
std::unique_ptr<tok::Tokenizer> make_synth_tokenizer(bool include_think_end = true) {
  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "deepseek-v3";
  vd.bos = 0;
  vd.eos = 1;
  vd.tokens.assign((size_t)ds41::kImageTokenId + 1, "");
  vd.types.assign((size_t)ds41::kImageTokenId + 1, tok::kTokUnused);
  auto set_tok = [&](int32_t id, const std::string& text, tok::TokenType ty) {
    vd.tokens[(size_t)id] = text;
    vd.types[(size_t)id] = ty;
  };
  set_tok(0, "<｜begin▁of▁sentence｜>", tok::kTokControl);
  set_tok(1, "<｜end▁of▁sentence｜>", tok::kTokControl);
  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) s += (char)cp;
    else { s += (char)(0xC0 | (cp >> 6)); s += (char)(0x80 | (cp & 63)); }
    set_tok(2 + b, s, tok::kTokNormal);
  }
  set_tok(258, "<｜System｜>", tok::kTokControl);
  set_tok(259, "<｜User｜>", tok::kTokControl);
  set_tok(260, "<｜Assistant｜>", tok::kTokControl);
  set_tok(261, "<think>", tok::kTokUserDefined);
  if (include_think_end) set_tok(262, "</think>", tok::kTokUserDefined);
  set_tok(ds41::kImageTokenId, "<｜deepseek_image｜>", tok::kTokUserDefined);
  auto tk = std::make_unique<tok::Tokenizer>();
  std::string err;
  CHECK(tk->init(std::move(vd), &err) && err.empty());
  return tk;
}

// ---------------------------------------------------------------------------------------------------------------
// Programmable MockBackend (inherits default Backend::prepare_images() -> 400 on non-empty image_blocks)
// ---------------------------------------------------------------------------------------------------------------
class MockBackend : public server::Backend {
 public:
  using CustomGenFn = std::function<server::Finish(
      const std::vector<int32_t>&, const server::GenParams&, const std::function<bool(int32_t)>&)>;

  explicit MockBackend(const tok::Tokenizer& tk, std::string id = "mock-ds41")
      : tk_(tk), id_(std::move(id)) {}

  std::string model_id() const override { return id_; }
  server::GenStats last_stats() const override { return stats; }
  std::string status_json() const override { return status; }
  int max_context() const override { return ctx; }
  server::BackendCapabilities capabilities() const override { return caps; }

  void set_reply_text(const std::string& text, server::Finish fin = server::Finish::Stop, bool append_eos = true) {
    custom_gen = nullptr;
    next_tokens = tk_.encode(text, true, false);
    if (append_eos) next_tokens.push_back(tk_.eos());
    finish_code = fin;
  }

  void set_reply_tokens(std::vector<int32_t> toks, server::Finish fin = server::Finish::Stop) {
    custom_gen = nullptr;
    next_tokens = std::move(toks);
    finish_code = fin;
  }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    last_prompt = prompt;
    last_params = p;
    call_count++;
    server::Finish ret = finish_code;
    if (custom_gen) {
      ret = custom_gen(prompt, p, emit);
    } else {
      int emitted = 0;
      for (int32_t tok : next_tokens) {
        if (p.max_tokens >= 0 && emitted >= p.max_tokens) {
          ret = server::Finish::Length;
          break;
        }
        if (!emit(tok)) {
          ret = server::Finish::Cancelled;
          break;
        }
        emitted++;
        if (tk_.is_eog(tok)) {
          ret = finish_code;
          break;
        }
      }
    }
    {
      std::lock_guard<std::mutex> lk(gen_mu);
      last_return = ret;
      completed_calls++;
      gen_cv.notify_all();
    }
    return ret;
  }

  // Configurable behavior
  server::GenStats stats{};
  server::BackendCapabilities caps{};
  std::string status = R"({"state":"idle","kv_used":42})";
  int ctx = 131072;
  std::vector<int32_t> next_tokens;
  server::Finish finish_code = server::Finish::Stop;
  CustomGenFn custom_gen;

  // Captured state
  std::vector<int32_t> last_prompt;
  server::GenParams last_params;
  int call_count = 0;
  std::mutex gen_mu;
  std::condition_variable gen_cv;
  int completed_calls = 0;
  server::Finish last_return = server::Finish::Stop;

 private:
  const tok::Tokenizer& tk_;
  std::string id_;
};

// ---------------------------------------------------------------------------------------------------------------
// Minimal HTTP/1.x client helpers
// ---------------------------------------------------------------------------------------------------------------
struct Resp {
  int status = 0;
  std::string headers;
  std::string body;
};

int connect_to(int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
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

std::string lower_copy(std::string s) {
  for (char& c : s) c = (char)tolower((unsigned char)c);
  return s;
}

bool read_resp(int fd, std::string& buf, Resp& r, bool expect_body = true) {
  auto fill = [&]() {
    char tmp[8192];
    ssize_t k;
    do { k = ::recv(fd, tmp, sizeof tmp, 0); } while (k < 0 && errno == EINTR);
    if (k <= 0) return false;
    buf.append(tmp, (size_t)k);
    return true;
  };
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos)
    if (!fill()) return false;
  r.headers = buf.substr(0, he);
  r.status = r.headers.size() >= 12 ? atoi(r.headers.c_str() + 9) : 0;
  buf.erase(0, he + 4);
  if (!expect_body) {
    r.body.clear();
    return true;
  }
  std::string lh = lower_copy(r.headers);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos)
        if (!fill()) return false;
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2)
        if (!fill()) return false;
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl)
    if (!fill()) return false;
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}

Resp http_req_hdr(int port, const std::string& method, const std::string& path,
                  const std::vector<std::pair<std::string, std::string>>& hdrs,
                  const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  for (const auto& kv : hdrs) req += kv.first + ": " + kv.second + "\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r);
  ::close(fd);
  return r;
}

Resp http_req(int port, const std::string& method, const std::string& path, const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  std::string req = method + " " + path +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  server::send_all(fd, req.data(), req.size());
  std::string buf;
  read_resp(fd, buf, r, method != "HEAD");
  ::close(fd);
  return r;
}

std::vector<json::Value> parse_sse(const std::string& body, bool* done) {
  std::vector<json::Value> ev;
  *done = false;
  size_t p = 0;
  while ((p = body.find("data: ", p)) != std::string::npos) {
    size_t e = body.find("\n\n", p);
    if (e == std::string::npos) break;
    std::string d = body.substr(p + 6, e - p - 6);
    if (d == "[DONE]") *done = true;
    else ev.push_back(json::parse_or_null(d));
    p = e + 2;
  }
  return ev;
}

bool valid_utf8(const std::string& s) { return tok::utf8_sanitize(s) == s; }

json::Value make_chat_req(const std::string& user_text, const std::string& thinking_mode = "chat", bool stream = false) {
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(user_text));
  msgs.push_back(std::move(um));
  rq.set("messages", std::move(msgs));
  rq.set("thinking_mode", json::Value(thinking_mode));
  if (stream) rq.set("stream", json::Value(true));
  return rq;
}

// Helper to run read_request() over a socketpair with a background writer thread (safe for oversized header payloads).
bool run_read_request(const std::string& wire, size_t max_body, server::HttpRequest& rq, std::string& err,
                      std::string* leftover = nullptr, int* http_status = nullptr) {
  int fds[2] = {-1, -1};
  CHECK_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  std::thread writer([&]() {
    if (!wire.empty()) server::send_all(fds[0], wire.data(), wire.size());
    ::shutdown(fds[0], SHUT_WR);
  });
  std::string buf;
  err.clear();
  bool ok = server::read_request(fds[1], buf, rq, max_body, &err, http_status);
  ::close(fds[1]);
  writer.join();
  ::close(fds[0]);
  if (leftover) *leftover = buf;
  return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// Area 1: read_request() over socketpair + HTTP/1.0 keep-alive negotiation + 413 on live Server
// ---------------------------------------------------------------------------------------------------------------
void test_read_request_and_keepalive(const tok::Tokenizer& tk) {
  // 1. Valid request: query extraction, mixed-case header normalization, body parsing, leftover preservation
  {
    server::HttpRequest rq;
    std::string err, leftover;
    std::string wire =
        "POST /v1/chat/completions?foo=bar&x=1 HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "CoNtEnT-TyPe:   application/json  \r\n"
        "X-Custom-Key:  hello world \r\n"
        "Content-Length: 11\r\n"
        "\r\n"
        "{\"ok\":true}EXTRA";
    bool ok = run_read_request(wire, 1024, rq, err, &leftover);
    CHECK(ok);
    CHECK(err.empty());
    CHECK_EQ(rq.method, std::string("POST"));
    CHECK_EQ(rq.path, std::string("/v1/chat/completions"));
    CHECK_EQ(rq.query, std::string("foo=bar&x=1"));
    CHECK_EQ(rq.version, std::string("HTTP/1.1"));
    CHECK_EQ(rq.header("content-type"), std::string("application/json"));
    CHECK_EQ(rq.header("x-custom-key"), std::string("hello world"));
    CHECK_EQ(rq.header("missing-header"), std::string(""));
    CHECK_EQ(rq.body, std::string("{\"ok\":true}"));
    CHECK_EQ(leftover, std::string("EXTRA"));
  }

  // 2. Clean EOF (empty buffer) -> returns false, err == ""
  {
    server::HttpRequest rq;
    std::string err = "sentinel";
    CHECK(!run_read_request("", 1024, rq, err));
    CHECK(err.empty());
  }

  // 3. Mid-header EOF
  {
    server::HttpRequest rq;
    std::string err;
    CHECK(!run_read_request("GET /health HTTP/1.1\r\nHost: x\r\n", 1024, rq, err));
    CHECK_EQ(err, std::string("connection closed in headers"));
  }

  // 4. Mid-body EOF
  {
    server::HttpRequest rq;
    std::string err;
    CHECK(!run_read_request("POST /x HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 20\r\n\r\n12345", 1024, rq, err));
    CHECK_EQ(err, std::string("connection closed in body"));
  }

  // 5. Oversized headers (> default 64 KiB without \r\n\r\n) -> 431
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    std::string big = "GET /health HTTP/1.1\r\nX-Big: ";
    big.append((64u << 10) + 4096, 'A');
    CHECK(!run_read_request(big, 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 431);
    CHECK_EQ(err, std::string("request header fields too large"));
  }

  // 6. Malformed request lines
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(!run_read_request("GARBAGE\r\n\r\n", 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 400);
    CHECK_EQ(err, std::string("bad request line"));
    CHECK(!run_read_request("ONLY TWO\r\n\r\n", 1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 400);
    CHECK_EQ(err, std::string("bad request line"));
  }

  // 7. Transfer-Encoding: chunked decoding (case-insensitive) + unsupported coding -> 501
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(run_read_request("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: Chunked\r\n\r\n"
                           "5\r\n{\"a\":\r\n2\r\n1}\r\n0\r\n\r\n",
                           1024, rq, err, nullptr, &status));
    CHECK(rq.chunked);
    CHECK_EQ(rq.body, std::string("{\"a\":1}"));

    CHECK(!run_read_request("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n",
                            1024, rq, err, nullptr, &status));
    CHECK_EQ(status, 501);
    CHECK_EQ(err, std::string("Transfer-Encoding not supported"));
  }

  // 8. Content-Length > max_body -> 413
  {
    server::HttpRequest rq;
    std::string err;
    int status = 0;
    CHECK(!run_read_request("POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 200\r\n\r\n",
                            100, rq, err, nullptr, &status));
    CHECK_EQ(status, 413);
    CHECK_EQ(err, std::string("body too large"));
  }

  // 9. Live Server: 413 Payload Too Large, 501 on chunked, and HTTP/1.0 keep-alive negotiation
  MockBackend be(tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_body_bytes = 64;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);

  // 413 when body exceeds max_body_bytes
  {
    std::string big_body(128, 'x');
    Resp r = http_req(port, "POST", "/v1/completions", big_body);
    CHECK_EQ(r.status, 413);
    CHECK(r.body.find("body too large") != std::string::npos);
  }

  // Chunked POST /v1/completions accepted on live server + keep-alive reuse + 413 oversized + 501 gzip
  {
    // 9a. Valid multi-chunk POST /v1/completions followed by GET /health on same keep-alive socket
    int fd = connect_to(port);
    CHECK(fd >= 0);
    const std::string p1 = "{\"prompt\":\"hi\",";
    const std::string p2 = "\"max_tokens\":4}";
    auto hex_len = [](size_t n) {
      char b[32];
      snprintf(b, sizeof b, "%zx", n);
      return std::string(b);
    };
    std::string raw = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Transfer-Encoding: chunked\r\n\r\n" +
                      hex_len(p1.size()) + "\r\n" + p1 + "\r\n" +
                      hex_len(p2.size()) + "\r\n" + p2 + "\r\n0\r\n\r\n";
    CHECK(server::send_all(fd, raw.data(), raw.size()));
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 200);
    {
      json::Value j;
      CHECK(json::parse(r.body, j));
      CHECK_EQ(j["object"].str(), std::string("text_completion"));
    }

    std::string raw2 = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, raw2.data(), raw2.size()));
    Resp r2;
    CHECK(read_resp(fd, buf, r2));
    CHECK_EQ(r2.status, 200);
    ::close(fd);
  }
  {
    // 9b. Chunked POST /v1/tokenize accepted on live server
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                      "13\r\n{\"content\":\"hello\"}\r\n0\r\n\r\n";
    CHECK(server::send_all(fd, raw.data(), raw.size()));
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 200);
    {
      json::Value j;
      CHECK(json::parse(r.body, j));
      CHECK(j["count"].as_int() > 0);
    }
    ::close(fd);
  }
  {
    // 9c. Oversized chunked POST (> max_body_bytes=64) -> 413 Payload Too Large
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string chunk40(40, 'x');
    std::string raw = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                      "28\r\n" + chunk40 + "\r\n28\r\n" + chunk40 + "\r\n0\r\n\r\n";
    CHECK(server::send_all(fd, raw.data(), raw.size()));
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 413);
    CHECK(r.body.find("body too large") != std::string::npos);
    ::close(fd);
  }
  {
    // 9d. 501 when unsupported Transfer-Encoding: gzip sent to live server
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 501);
    CHECK(r.body.find("Transfer-Encoding") != std::string::npos);
    ::close(fd);
  }

  // 431 when headers exceed default 64 KiB cap on live server
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Big: ";
    raw.append((64u << 10) + 4096, 'A');
    raw += "\r\n\r\n";
    std::thread writer([&]() { server::send_all(fd, raw.data(), raw.size()); });
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 431);
    CHECK(r.body.find("header") != std::string::npos);
    writer.join();
    ::close(fd);
  }

  // HTTP/1.0 default (no Connection header) -> Connection: close and peer closes socket
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r;
    CHECK(read_resp(fd, buf, r));
    CHECK_EQ(r.status, 200);
    CHECK(lower_copy(r.headers).find("connection: close") != std::string::npos);
    char ch = 0;
    ssize_t k = ::recv(fd, &ch, 1, 0);
    CHECK_EQ(k, 0);
    ::close(fd);
  }

  // HTTP/1.0 with Connection: keep-alive -> stays open for second request, then closes on HTTP/1.0 default
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw =
        "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
        "GET /v1/health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1));
    CHECK_EQ(r1.status, 200);
    CHECK(lower_copy(r1.headers).find("connection: keep-alive") != std::string::npos);
    CHECK(read_resp(fd, buf, r2));
    CHECK_EQ(r2.status, 200);
    CHECK(lower_copy(r2.headers).find("connection: close") != std::string::npos);
    char ch = 0;
    ssize_t k = ::recv(fd, &ch, 1, 0);
    CHECK_EQ(k, 0);
    ::close(fd);
  }

  // HTTP/1.1 keep-alive pipelined two requests on one connection
  {
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string raw =
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    server::send_all(fd, raw.data(), raw.size());
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1) && r1.status == 200);
    CHECK(lower_copy(r1.headers).find("connection: keep-alive") != std::string::npos);
    CHECK(read_resp(fd, buf, r2) && r2.status == 200);
    CHECK(lower_copy(r2.headers).find("connection: close") != std::string::npos);
    ::close(fd);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 2: HTTP routes, CORS preflight, UI serving, stats, props, aliases, and 405 Method Not Allowed
// ---------------------------------------------------------------------------------------------------------------
void test_routes_and_verbs(const tok::Tokenizer& tk) {
  MockBackend be(tk, "route-model");
  be.status = R"({"active_slots":1,"kv_cache_pct":12.5})";
  be.ctx = 65536;
  be.set_reply_text("ok");

  // 1. Server with missing/empty ui_path -> GET / and GET /index.html return 404
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.default_max_tokens = 256;
    cfg.ui_path = "";
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    // OPTIONS CORS preflight -> 204 (same-origin by default: no wildcard ACAO/ACAH, no Content-Length)
    Resp opt = http_req(port, "OPTIONS", "/v1/chat/completions");
    CHECK_EQ(opt.status, 204);
    std::string lh = lower_copy(opt.headers);
    CHECK(lh.find("access-control-allow-origin") == std::string::npos);
    CHECK(lh.find("access-control-allow-headers: *") == std::string::npos);
    CHECK(lh.find("content-length") == std::string::npos);
    CHECK(opt.body.empty());

    // Missing UI -> 404 on / and /index.html
    CHECK_EQ(http_req(port, "GET", "/").status, 404);
    CHECK_EQ(http_req(port, "GET", "/index.html").status, 404);

    // /health and /v1/health
    Resp h1 = http_req(port, "GET", "/health");
    Resp h2 = http_req(port, "GET", "/v1/health");
    CHECK_EQ(h1.status, 200);
    CHECK_EQ(h2.status, 200);
    CHECK_EQ(json::parse_or_null(h1.body)["status"].str(), std::string("ok"));
    CHECK_EQ(json::parse_or_null(h2.body)["status"].str(), std::string("ok"));

    // /v1/stats and /stats
    Resp s1 = http_req(port, "GET", "/v1/stats");
    Resp s2 = http_req(port, "GET", "/stats");
    CHECK_EQ(s1.status, 200);
    CHECK_EQ(s2.status, 200);
    CHECK_EQ(s1.body, be.status);
    CHECK_EQ(s2.body, be.status);

    // /props and /v1/props (default capabilities: vision disabled, speculation disabled)
    for (const char* path : {"/props", "/v1/props"}) {
      Resp pr = http_req(port, "GET", path);
      CHECK_EQ(pr.status, 200);
      json::Value pj = json::parse_or_null(pr.body);
      CHECK_EQ(pj["model"].str(), std::string("route-model"));
      CHECK_EQ(pj["n_ctx"].as_int(), 65536);
      CHECK_EQ(pj["default_max_tokens"].as_int(), 256);
      CHECK_EQ((size_t)pj["max_body_bytes"].as_int(), cfg.max_body_bytes);
      CHECK(pj["supported_params"].is_array());
      CHECK(pj["supported_params"].size() >= 15);
      CHECK(pj["modalities"].is_object());
      CHECK_EQ(pj["modalities"]["vision"].as_bool(true), false);
      CHECK_EQ(pj["vision_loaded"].as_bool(true), false);
      CHECK(pj.find("vision_limits") == nullptr);
      CHECK(pj["speculation"].is_object());
      CHECK_EQ(pj["speculation"]["enabled"].as_bool(true), false);
      CHECK_EQ(pj["speculation"]["spec_k"].as_int(-1), 0);
    }

    // /props and /v1/props with vision_loaded=true and spec_k=8
    {
      be.caps.vision_loaded = true;
      be.caps.spec_k = 8;
      be.caps.max_images_per_request = 4;
      be.caps.max_image_edge = 4096;
      be.caps.max_image_pixels = 16000000;
      be.caps.max_request_pixels = 32000000;
      be.caps.max_image_bytes = 20u << 20;
      for (const char* path : {"/props", "/v1/props"}) {
        Resp pr = http_req(port, "GET", path);
        CHECK_EQ(pr.status, 200);
        json::Value pj = json::parse_or_null(pr.body);
        CHECK_EQ(pj["modalities"]["vision"].as_bool(false), true);
        CHECK_EQ(pj["vision_loaded"].as_bool(false), true);
        CHECK(pj["vision_limits"].is_object());
        CHECK_EQ(pj["vision_limits"]["max_images_per_request"].as_int(), 4);
        CHECK_EQ(pj["vision_limits"]["max_image_edge"].as_int(), 4096);
        CHECK_EQ(pj["vision_limits"]["max_image_pixels"].as_int(), 16000000);
        CHECK_EQ(pj["vision_limits"]["max_request_pixels"].as_int(), 32000000);
        CHECK_EQ((size_t)pj["vision_limits"]["max_image_bytes"].as_int(), (size_t)(20u << 20));
        CHECK_EQ(pj["speculation"]["enabled"].as_bool(false), true);
        CHECK_EQ(pj["speculation"]["spec_k"].as_int(), 8);
      }
      be.caps = server::BackendCapabilities{};
    }

    // /v1/models and /models
    for (const char* path : {"/v1/models", "/models"}) {
      Resp mr = http_req(port, "GET", path);
      CHECK_EQ(mr.status, 200);
      json::Value mj = json::parse_or_null(mr.body);
      CHECK_EQ(mj["object"].str(), std::string("list"));
      CHECK_EQ(mj["data"][0]["id"].str(), std::string("route-model"));
      CHECK_EQ(mj["data"][0]["owned_by"].str(), std::string("macseek"));
    }

    // Route aliases: /chat/completions and /completions
    {
      Resp ca = http_req(port, "POST", "/chat/completions", make_chat_req("hi").dump());
      CHECK_EQ(ca.status, 200);
      CHECK_EQ(json::parse_or_null(ca.body)["choices"][0]["message"]["content"].str(), std::string("ok"));

      json::Value cr = json::Value::object();
      cr.set("prompt", json::Value("hello"));
      Resp pa = http_req(port, "POST", "/completions", cr.dump());
      CHECK_EQ(pa.status, 200);
      CHECK_EQ(json::parse_or_null(pa.body)["choices"][0]["text"].str(), std::string("ok"));
    }

    // 405 Method Not Allowed on wrong verbs, with RFC 9110 Allow header
    auto check_405 = [&](const std::string& method, const std::string& path, const std::string& expected_allow) {
      Resp r = http_req(port, method, path);
      CHECK_EQ(r.status, 405);
      std::string lh = lower_copy(r.headers);
      CHECK(lh.find("allow: " + lower_copy(expected_allow)) != std::string::npos);
    };
    for (const char* path : {"/health", "/v1/health", "/stats", "/v1/stats", "/props", "/v1/props",
                             "/v1/models", "/models"}) {
      check_405("POST", path, "GET, HEAD, OPTIONS");
    }
    for (const char* path : {"/v1/tokenize", "/tokenize", "/v1/chat/completions", "/chat/completions",
                             "/v1/completions", "/completions"}) {
      check_405("GET", path, "POST, OPTIONS");
      check_405("HEAD", path, "POST, OPTIONS");
    }

    // Pipelined HEAD /health followed by GET /v1/models on one keep-alive socket:
    // HEAD must send Content-Length and zero body bytes so keep-alive framing stays synchronized.
    {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      std::string reqs = "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
                         "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
      CHECK(server::send_all(fd, reqs.data(), reqs.size()));
      std::string buf;
      Resp r1, r2;
      CHECK(read_resp(fd, buf, r1, false));
      CHECK_EQ(r1.status, 200);
      CHECK(lower_copy(r1.headers).find("content-length: 16") != std::string::npos);
      CHECK(r1.body.empty());
      CHECK(read_resp(fd, buf, r2, true));
      CHECK_EQ(r2.status, 200);
      CHECK(r2.headers.rfind("HTTP/1.1 200 OK", 0) == 0);
      auto mj = json::parse_or_null(r2.body);
      CHECK_EQ(mj["object"].str(), std::string("list"));
      CHECK_EQ(mj["data"][0]["id"].str(), std::string("route-model"));
      ::close(fd);
    }

    // HEAD on /stats, /props, /v1/models, and error routes (/nonexistent, /v1/chat/completions):
    // verify zero body bytes on the wire and matching Content-Length.
    auto check_head_zero_body = [&](const std::string& path, int expected_status,
                                    const std::string& expected_extra_hdr = "",
                                    size_t expected_cl = 0) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      std::string req = "HEAD " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
      CHECK(server::send_all(fd, req.data(), req.size()));
      std::string buf;
      Resp r;
      CHECK(read_resp(fd, buf, r, false));
      // Drain until EOF; a compliant HEAD response must send zero bytes after \r\n\r\n.
      char tmp[1024];
      ssize_t k;
      while ((k = ::recv(fd, tmp, sizeof tmp, 0)) > 0 || (k < 0 && errno == EINTR)) {
        if (k > 0) buf.append(tmp, (size_t)k);
      }
      ::close(fd);
      CHECK_EQ(r.status, expected_status);
      CHECK(buf.empty());
      std::string lh = lower_copy(r.headers);
      size_t p = lh.find("content-length:");
      CHECK(p != std::string::npos);
      size_t cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
      if (expected_cl > 0) {
        CHECK_EQ(cl, expected_cl);
      } else {
        CHECK(cl > 0);
      }
      if (!expected_extra_hdr.empty()) {
        CHECK(lh.find(lower_copy(expected_extra_hdr)) != std::string::npos);
      }
    };
    for (const char* path : {"/health", "/v1/health", "/stats", "/v1/stats", "/props", "/v1/props",
                             "/v1/models", "/models"}) {
      Resp gr = http_req(port, "GET", path);
      CHECK_EQ(gr.status, 200);
      check_head_zero_body(path, 200, "", gr.body.size());
    }
    check_head_zero_body("/nonexistent", 404);
    check_head_zero_body("/v1/chat/completions", 405, "allow: post, options");

    // HEAD read-error paths in serve_conn() (413 oversized Content-Length, 501 Transfer-Encoding)
    // must also emit zero body bytes on the wire.
    auto check_raw_head_zero_body = [&](const std::string& raw_req, int expected_status) {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      CHECK(server::send_all(fd, raw_req.data(), raw_req.size()));
      std::string buf;
      Resp r;
      CHECK(read_resp(fd, buf, r, false));
      char tmp[1024];
      ssize_t k;
      while ((k = ::recv(fd, tmp, sizeof tmp, 0)) > 0 || (k < 0 && errno == EINTR)) {
        if (k > 0) buf.append(tmp, (size_t)k);
      }
      ::close(fd);
      CHECK_EQ(r.status, expected_status);
      CHECK(buf.empty());
      std::string lh = lower_copy(r.headers);
      size_t p = lh.find("content-length:");
      CHECK(p != std::string::npos);
      CHECK(strtoul(lh.c_str() + p + 15, nullptr, 10) > 0);
    };
    check_raw_head_zero_body(
        "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: " +
            std::to_string(cfg.max_body_bytes + 1) + "\r\nConnection: close\r\n\r\n",
        413);
    check_raw_head_zero_body(
        "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\n",
        501);
    check_raw_head_zero_body(
        "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        413);

    // 404 Not Found on unknown route
    CHECK_EQ(http_req(port, "GET", "/nonexistent").status, 404);

    srv.stop();
  }

  // 1b. Scoped CORS preflight header validation, fallback, disallowed origin, and keep-alive reuse after 204
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.ui_path = "";
    cfg.cors_origins = {"https://app.example"};
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    // Allowlisted preflight with SDK headers (x-stainless-*) + case-insensitive deduplication
    {
      Resp opt = http_req_hdr(
          port, "OPTIONS", "/v1/chat/completions",
          {{"Origin", "https://app.example"},
           {"Access-Control-Request-Headers",
            "Authorization, Content-Type, x-stainless-os, x-stainless-lang, X-Stainless-OS"}});
      CHECK_EQ(opt.status, 204);
      CHECK(opt.headers.find("Access-Control-Allow-Origin: https://app.example\r\n") != std::string::npos);
      CHECK(opt.headers.find("Vary: Origin, Access-Control-Request-Headers\r\n") != std::string::npos);
      CHECK(opt.headers.find("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n") != std::string::npos);
      CHECK(opt.headers.find(
                "Access-Control-Allow-Headers: Authorization, Content-Type, x-stainless-os, x-stainless-lang\r\n") !=
            std::string::npos);
      CHECK(lower_copy(opt.headers).find("content-length") == std::string::npos);
      CHECK(opt.body.empty());
    }

    // Malformed token filtering: drop '*', spaces, empty tokens, and keep valid tokens
    {
      Resp opt = http_req_hdr(
          port, "OPTIONS", "/v1/chat/completions",
          {{"Origin", "https://app.example"},
           {"Access-Control-Request-Headers",
            " , *, x-stainless-os, bad header, x-foo*bar, (paren), x-stainless-lang , "}});
      CHECK_EQ(opt.status, 204);
      CHECK(opt.headers.find("Vary: Origin, Access-Control-Request-Headers\r\n") != std::string::npos);
      CHECK(opt.headers.find("Access-Control-Allow-Headers: x-stainless-os, x-stainless-lang\r\n") !=
            std::string::npos);
      CHECK(opt.headers.find('*') == std::string::npos);
      CHECK(lower_copy(opt.headers).find("content-length") == std::string::npos);
    }

    // All-invalid or overlong requested headers fall back to Authorization, Content-Type
    {
      Resp inv = http_req_hdr(port, "OPTIONS", "/v1/chat/completions",
                              {{"Origin", "https://app.example"},
                               {"Access-Control-Request-Headers", "*, bad header, (invalid)"}});
      CHECK_EQ(inv.status, 204);
      CHECK(inv.headers.find("Access-Control-Allow-Headers: Authorization, Content-Type\r\n") != std::string::npos);
      CHECK(inv.headers.find('*') == std::string::npos);
      CHECK(lower_copy(inv.headers).find("content-length") == std::string::npos);

      std::string overlong(5000, 'a');
      Resp big = http_req_hdr(port, "OPTIONS", "/v1/chat/completions",
                              {{"Origin", "https://app.example"}, {"Access-Control-Request-Headers", overlong}});
      CHECK_EQ(big.status, 204);
      CHECK(big.headers.find("Access-Control-Allow-Headers: Authorization, Content-Type\r\n") != std::string::npos);
      CHECK(lower_copy(big.headers).find("content-length") == std::string::npos);
    }

    // Disallowed origin: no ACAO/ACAH/ACAM, Vary: Origin, and no Content-Length on 204
    {
      Resp bad = http_req_hdr(port, "OPTIONS", "/v1/chat/completions",
                              {{"Origin", "https://evil.example"},
                               {"Access-Control-Request-Headers", "x-stainless-os, x-stainless-lang"}});
      CHECK_EQ(bad.status, 204);
      std::string lh = lower_copy(bad.headers);
      CHECK(lh.find("access-control-allow-origin") == std::string::npos);
      CHECK(lh.find("access-control-allow-headers") == std::string::npos);
      CHECK(lh.find("access-control-allow-methods") == std::string::npos);
      CHECK(bad.headers.find("Vary: Origin\r\n") != std::string::npos);
      CHECK(lh.find("content-length") == std::string::npos);
      CHECK(bad.body.empty());
    }

    // Keep-alive reuse after 204 No Content (without Content-Length) followed by GET /health
    {
      int fd = connect_to(port);
      CHECK(fd >= 0);
      std::string raw =
          "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
          "Host: 127.0.0.1\r\n"
          "Origin: https://app.example\r\n"
          "Access-Control-Request-Headers: x-stainless-os, x-stainless-lang\r\n\r\n"
          "GET /health HTTP/1.1\r\n"
          "Host: 127.0.0.1\r\n"
          "Connection: close\r\n\r\n";
      server::send_all(fd, raw.data(), raw.size());
      std::string buf;
      Resp r1, r2;
      CHECK(read_resp(fd, buf, r1) && r1.status == 204);
      std::string lh1 = lower_copy(r1.headers);
      CHECK(lh1.find("connection: keep-alive") != std::string::npos);
      CHECK(lh1.find("content-length") == std::string::npos);
      CHECK(r1.headers.find("Access-Control-Allow-Headers: x-stainless-os, x-stainless-lang\r\n") !=
            std::string::npos);
      CHECK(r1.body.empty());

      CHECK(read_resp(fd, buf, r2) && r2.status == 200);
      CHECK(lower_copy(r2.headers).find("connection: close") != std::string::npos);
      CHECK_EQ(json::parse_or_null(r2.body)["status"].str(), std::string("ok"));
      ::close(fd);
    }

    srv.stop();
  }

  // 2. Server with valid temp ui_path -> GET/HEAD / and /index.html return 200 with HTML content
  {
    std::string ui_file = "/tmp/macseek_test_ui_" + std::to_string((long)getpid()) + ".html";
    const std::string html = "<!doctype html><html><body>MacSeek Test UI</body></html>";
    {
      std::ofstream out(ui_file, std::ios::binary);
      out << html;
    }
    struct FileGuard {
      std::string p;
      ~FileGuard() { std::remove(p.c_str()); }
    } guard{ui_file};

    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.ui_path = ui_file;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    for (const char* path : {"/", "/index.html"}) {
      Resp r = http_req(port, "GET", path);
      CHECK_EQ(r.status, 200);
      std::string lh = lower_copy(r.headers);
      CHECK(lh.find("content-type: text/html; charset=utf-8") != std::string::npos);
      CHECK(lh.find("cache-control: no-store") != std::string::npos);
      CHECK_EQ(r.body, html);

      // HEAD on / and /index.html returns 200 with matching Content-Length and zero body bytes
      int fd = connect_to(port);
      CHECK(fd >= 0);
      std::string hreq = std::string("HEAD ") + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
      CHECK(server::send_all(fd, hreq.data(), hreq.size()));
      std::string buf;
      Resp hr;
      CHECK(read_resp(fd, buf, hr, false));
      char tmp[1024];
      ssize_t k;
      while ((k = ::recv(fd, tmp, sizeof tmp, 0)) > 0 || (k < 0 && errno == EINTR)) {
        if (k > 0) buf.append(tmp, (size_t)k);
      }
      ::close(fd);
      CHECK_EQ(hr.status, 200);
      CHECK(buf.empty());
      std::string hlh = lower_copy(hr.headers);
      CHECK(hlh.find("content-type: text/html; charset=utf-8") != std::string::npos);
      CHECK(hlh.find("content-length: " + std::to_string(html.size())) != std::string::npos);
    }

    // Non-GET/HEAD to / and /index.html returns 405 with Allow header
    for (const char* path : {"/", "/index.html"}) {
      Resp pr = http_req(port, "POST", path);
      CHECK_EQ(pr.status, 405);
      CHECK(lower_copy(pr.headers).find("allow: get, head, options") != std::string::npos);
    }

    srv.stop();
  }

  // 2b. HEAD on auth-protected route without API key returns 401 with zero body bytes
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.api_key = "secret-key";
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    int port = srv.port();

    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string reqs = "HEAD /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n"
                       "HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, reqs.data(), reqs.size()));
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1, false));
    CHECK_EQ(r1.status, 401);
    CHECK(lower_copy(r1.headers).find("www-authenticate: bearer") != std::string::npos);
    CHECK(read_resp(fd, buf, r2, false));
    CHECK_EQ(r2.status, 200);
    CHECK(r2.headers.rfind("HTTP/1.1 200 OK", 0) == 0);
    ::close(fd);

    srv.stop();
  }

  // 3. Server with nonexistent ui_path -> 404
  {
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.ui_path = "/tmp/macseek_definitely_missing_ui_file.html";
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());
    CHECK_EQ(http_req(srv.port(), "GET", "/").status, 404);
    CHECK_EQ(http_req(srv.port(), "GET", "/index.html").status, 404);
    srv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 3: parse_params() and parse_stop() verified via MockBackend::last_params
// ---------------------------------------------------------------------------------------------------------------
void test_parse_params_and_stop(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.set_reply_text("alpha beta STOP1 gamma STOP2 delta");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.default_max_tokens = 321;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 1. Defaults when optional params omitted
  {
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r.status, 200);
    CHECK_EQ(be.last_params.max_tokens, 321);
    CHECK_NEAR(be.last_params.temperature, 1.0, 1e-9);
    CHECK_NEAR(be.last_params.top_p, 1.0, 1e-9);
    CHECK_EQ(be.last_params.top_k, 0);
    CHECK_NEAR(be.last_params.min_p, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.presence_penalty, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.frequency_penalty, 0.0, 1e-9);
    CHECK_NEAR(be.last_params.repetition_penalty, 1.0, 1e-9);
    CHECK_EQ(be.last_params.repeat_last_n, 64);
    CHECK(!be.last_params.has_seed);
    CHECK(!be.last_params.ignore_eos);
    CHECK(be.last_params.logit_bias.empty());
  }

  // 2. All fields populated + max_completion_tokens takes precedence over max_tokens + repetition_penalty over repeat_penalty
  {
    json::Value rq = make_chat_req("hi");
    rq.set("max_tokens", json::Value(99));
    rq.set("max_completion_tokens", json::Value(42));
    rq.set("temperature", json::Value(0.65));
    rq.set("top_p", json::Value(0.85));
    rq.set("top_k", json::Value(50));
    rq.set("min_p", json::Value(0.05));
    rq.set("presence_penalty", json::Value(0.3));
    rq.set("frequency_penalty", json::Value(0.4));
    rq.set("repetition_penalty", json::Value(1.15));
    rq.set("repeat_penalty", json::Value(1.9));
    rq.set("repeat_last_n", json::Value(128));
    rq.set("seed", json::Value(123456));
    rq.set("ignore_eos", json::Value(true));
    json::Value lb = json::Value::object();
    lb.set("10", json::Value(1.5));
    lb.set("25", json::Value(-2.25));
    rq.set("logit_bias", std::move(lb));

    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    const auto& p = be.last_params;
    CHECK_EQ(p.max_tokens, 42);
    CHECK_NEAR(p.temperature, 0.65, 1e-9);
    CHECK_NEAR(p.top_p, 0.85, 1e-9);
    CHECK_EQ(p.top_k, 50);
    CHECK_NEAR(p.min_p, 0.05, 1e-9);
    CHECK_NEAR(p.presence_penalty, 0.3, 1e-9);
    CHECK_NEAR(p.frequency_penalty, 0.4, 1e-9);
    CHECK_NEAR(p.repetition_penalty, 1.15, 1e-9);
    CHECK_EQ(p.repeat_last_n, 128);
    CHECK(p.has_seed);
    CHECK_EQ(p.seed, (uint64_t)123456);
    CHECK(p.ignore_eos);
    CHECK_EQ(p.logit_bias.size(), (size_t)2);
    auto has_bias = [&](int32_t tid, float val) {
      for (auto& kv : p.logit_bias)
        if (kv.first == tid && std::fabs(kv.second - val) < 1e-5f) return true;
      return false;
    };
    CHECK(has_bias(10, 1.5f));
    CHECK(has_bias(25, -2.25f));

    // Non-numeric logit_bias value must be rejected with HTTP 400
    json::Value bad_rq = make_chat_req("hi");
    json::Value bad_lb = json::Value::object();
    bad_lb.set("30", json::Value("not-a-number"));
    bad_rq.set("logit_bias", std::move(bad_lb));
    Resp bad_r = http_req(port, "POST", "/v1/chat/completions", bad_rq.dump());
    CHECK_EQ(bad_r.status, 400);
  }

  // 3. max_completion_tokens null -> falls back to max_tokens; repeat_penalty fallback when repetition_penalty absent
  {
    json::Value rq = make_chat_req("hi");
    rq.set("max_completion_tokens", json::Value());  // null
    rq.set("max_tokens", json::Value(77));
    rq.set("repeat_penalty", json::Value(1.25));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    CHECK_EQ(be.last_params.max_tokens, 77);
    CHECK_NEAR(be.last_params.repetition_penalty, 1.25, 1e-9);
  }

  // 3b. repetition_penalty and repeat_penalty bounds [0.01, 100.0]
  for (const char* key : {"repetition_penalty", "repeat_penalty"}) {
    for (double bad_val : {1e-50, 1e39, 0.009, 100.1}) {
      json::Value rq = make_chat_req("hi");
      rq.set(key, json::Value(bad_val));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 400);
    }
    for (double ok_val : {0.01, 100.0}) {
      json::Value rq = make_chat_req("hi");
      rq.set(key, json::Value(ok_val));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      CHECK_NEAR(be.last_params.repetition_penalty, ok_val, 1e-9);
    }
  }

  // 4. Array stop with empty-string filtering ("" must be ignored, earliest matching non-empty stop wins)
  {
    json::Value rq = make_chat_req("hi");
    json::Value stops = json::Value::array();
    stops.push_back(json::Value(""));
    stops.push_back(json::Value("STOP2"));
    stops.push_back(json::Value("STOP1"));
    stops.push_back(json::Value(""));
    rq.set("stop", std::move(stops));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("alpha beta "));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));
  }

  // 5. Empty string stop is ignored (full reply returned)
  {
    json::Value rq = make_chat_req("hi");
    rq.set("stop", json::Value(""));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("alpha beta STOP1 gamma STOP2 delta"));
  }

  // 6. n parameter validation: omitted, null, and 1 succeed; other values return HTTP 400 invalid_request_error
  {
    auto make_comp_req = [](const std::string& prompt) {
      json::Value rq = json::Value::object();
      rq.set("prompt", json::Value(prompt));
      return rq;
    };

    for (const char* path : {"/v1/chat/completions", "/v1/completions"}) {
      auto base_req = [&]() {
        return std::string(path) == "/v1/chat/completions" ? make_chat_req("hi") : make_comp_req("hi");
      };

      // Omitted n -> 200
      {
        Resp r = http_req(port, "POST", path, base_req().dump());
        CHECK_EQ(r.status, 200);
        json::Value j = json::parse_or_null(r.body);
        CHECK_EQ(j["choices"].size(), (size_t)1);
      }
      // n: null -> 200
      {
        json::Value rq = base_req();
        rq.set("n", json::Value());
        Resp r = http_req(port, "POST", path, rq.dump());
        CHECK_EQ(r.status, 200);
        json::Value j = json::parse_or_null(r.body);
        CHECK_EQ(j["choices"].size(), (size_t)1);
      }
      // n: 1 -> 200
      {
        json::Value rq = base_req();
        rq.set("n", json::Value(1));
        Resp r = http_req(port, "POST", path, rq.dump());
        CHECK_EQ(r.status, 200);
        json::Value j = json::parse_or_null(r.body);
        CHECK_EQ(j["choices"].size(), (size_t)1);
      }

      // Invalid n values -> 400 invalid_request_error
      std::vector<json::Value> bad_ns;
      bad_ns.push_back(json::Value(0));
      bad_ns.push_back(json::Value(-1));
      bad_ns.push_back(json::Value(2));
      bad_ns.push_back(json::Value(1.5));
      bad_ns.push_back(json::Value("two"));
      bad_ns.push_back(json::Value(true));
      bad_ns.push_back(json::Value::array());
      bad_ns.push_back(json::Value::object());
      for (const json::Value& bn : bad_ns) {
        json::Value rq = base_req();
        rq.set("n", bn);
        Resp r = http_req(port, "POST", path, rq.dump());
        CHECK_EQ(r.status, 400);
        json::Value j = json::parse_or_null(r.body);
        CHECK_EQ(j["error"]["type"].str(), std::string("invalid_request_error"));
        if (bn.is_int() && bn.as_int() == 2) {
          CHECK(j["error"]["message"].str().find("n=1") != std::string::npos);
        }
      }
    }
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 4: SSE streaming, reasoning_content, DSML tool calls, malformed DSML, include_usage,
//         Finish::Error, client disconnect cancellation, UTF-8 hold-back, timings_json, EchoBackend parity
// ---------------------------------------------------------------------------------------------------------------
void test_chat_streaming_and_protocol(const tok::Tokenizer& tk) {
  MockBackend be(tk, "stream-model");
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // 1. timings_json rate math (non-zero ms & zero ms)
  {
    be.stats = server::GenStats{120, 20, 500.0, 50, 250.0};
    be.set_reply_text("timed reply");
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    const json::Value& t = j["timings"];
    CHECK_EQ(t["prompt_n"].as_int(), 120);
    CHECK_EQ(t["cache_n"].as_int(), 20);
    CHECK_NEAR(t["prompt_ms"].as_double(), 500.0, 1e-9);
    CHECK_NEAR(t["prompt_per_second"].as_double(), 200.0, 1e-6);  // (120 - 20) / 0.5
    CHECK_EQ(t["predicted_n"].as_int(), 50);
    CHECK_NEAR(t["predicted_ms"].as_double(), 250.0, 1e-9);
    CHECK_NEAR(t["predicted_per_second"].as_double(), 200.0, 1e-6);  // 50 / 0.25

    // Zero ms -> 0.0 rates (no NaN/Inf)
    be.stats = server::GenStats{10, 0, 0.0, 5, 0.0};
    Resp r0 = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r0.status, 200);
    json::Value j0 = json::parse_or_null(r0.body);
    const json::Value& t0 = j0["timings"];
    CHECK_NEAR(t0["prompt_per_second"].as_double(), 0.0, 1e-9);
    CHECK_NEAR(t0["predicted_per_second"].as_double(), 0.0, 1e-9);

    // Single-token reply and sub-ms 2-token burst -> predicted_per_second must be 0.0 (no spike)
    be.stats = server::GenStats{10, 0, 20.0, 1, 0.05};
    Resp r1 = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r1.status, 200);
    json::Value j1 = json::parse_or_null(r1.body);
    const json::Value& t1 = j1["timings"];
    CHECK_EQ(t1["predicted_n"].as_int(), 1);
    CHECK_NEAR(t1["predicted_per_second"].as_double(), 0.0, 1e-9);

    be.stats = server::GenStats{10, 0, 20.0, 2, 0.05};
    Resp r2 = http_req(port, "POST", "/v1/chat/completions", make_chat_req("hi").dump());
    CHECK_EQ(r2.status, 200);
    json::Value j2 = json::parse_or_null(r2.body);
    const json::Value& t2 = j2["timings"];
    CHECK_EQ(t2["predicted_n"].as_int(), 2);
    CHECK_NEAR(t2["predicted_per_second"].as_double(), 0.0, 1e-9);
  }

  // 2. stream_options.include_usage (enabled vs omitted)
  {
    be.stats = server::GenStats{10, 0, 100.0, 5, 50.0};
    be.set_reply_text("hello");
    json::Value rq = make_chat_req("hi", "chat", true);
    json::Value so = json::Value::object();
    so.set("include_usage", json::Value(true));
    rq.set("stream_options", std::move(so));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    CHECK(lower_copy(r.headers).find("text/event-stream") != std::string::npos);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    CHECK(ev.size() >= 3);
    const json::Value& usage_ev = ev.back();
    CHECK(usage_ev["choices"].is_array() && usage_ev["choices"].size() == 0);
    CHECK(usage_ev["usage"].is_object());
    int64_t pt = usage_ev["usage"]["prompt_tokens"].as_int();
    int64_t ct = usage_ev["usage"]["completion_tokens"].as_int();
    int64_t tt = usage_ev["usage"]["total_tokens"].as_int();
    CHECK(pt > 0);
    CHECK_EQ(ct, 5);
    CHECK_EQ(tt, pt + ct);

    // Without include_usage -> no usage chunk
    json::Value rq2 = make_chat_req("hi", "chat", true);
    Resp r2 = http_req(port, "POST", "/v1/chat/completions", rq2.dump());
    CHECK_EQ(r2.status, 200);
    auto ev2 = parse_sse(r2.body, &done);
    CHECK(done);
    bool any_usage = false;
    for (const auto& e : ev2)
      if (!e["usage"].is_null()) any_usage = true;
    CHECK(!any_usage);

    // /v1/completions stream_options.include_usage (enabled vs omitted)
    {
      json::Value crq = json::Value::object();
      crq.set("prompt", json::Value("hi"));
      crq.set("stream", json::Value(true));
      json::Value cso = json::Value::object();
      cso.set("include_usage", json::Value(true));
      crq.set("stream_options", std::move(cso));
      Resp cr = http_req(port, "POST", "/v1/completions", crq.dump());
      CHECK_EQ(cr.status, 200);
      CHECK(lower_copy(cr.headers).find("text/event-stream") != std::string::npos);
      bool cdone = false;
      auto cev = parse_sse(cr.body, &cdone);
      CHECK(cdone);
      CHECK(cev.size() >= 3);
      const json::Value& cusage = cev.back();
      CHECK_EQ(cusage["object"].str(), std::string("text_completion"));
      CHECK_EQ(cusage["id"].str(), cev.front()["id"].str());
      CHECK(cusage["choices"].is_array() && cusage["choices"].size() == 0);
      CHECK(cusage["usage"].is_object());
      int64_t cpt = cusage["usage"]["prompt_tokens"].as_int();
      int64_t cct = cusage["usage"]["completion_tokens"].as_int();
      int64_t ctt = cusage["usage"]["total_tokens"].as_int();
      CHECK(cpt > 0);
      CHECK_EQ(cct, 5);
      CHECK_EQ(ctt, cpt + cct);

      Resp cr2 = http_req(port, "POST", "/v1/completions", R"({"prompt":"hi","stream":true})");
      CHECK_EQ(cr2.status, 200);
      auto cev2 = parse_sse(cr2.body, &cdone);
      CHECK(cdone);
      bool any_cusage = false;
      for (const auto& e : cev2)
        if (!e["usage"].is_null()) any_cusage = true;
      CHECK(!any_cusage);
    }

    // stream and stream_options validation + explicit null handling on both endpoints
    auto make_endpoint_req = [&](bool is_chat) {
      if (is_chat) return make_chat_req("hi", "chat", false);
      json::Value rq_c = json::Value::object();
      rq_c.set("prompt", json::Value("hi"));
      return rq_c;
    };
    for (bool is_chat : {true, false}) {
      const std::string path = is_chat ? "/v1/chat/completions" : "/v1/completions";

      auto expect_400 = [&](const json::Value& req) {
        const int before = be.call_count;
        Resp resp = http_req(port, "POST", path, req.dump());
        CHECK_EQ(resp.status, 400);
        CHECK_EQ(be.call_count, before);
      };

      // Non-boolean stream -> 400
      for (const char* bad_stream_json : {R"("true")", "1", "[]", "{}"}) {
        json::Value req = make_endpoint_req(is_chat);
        req.set("stream", json::parse_or_null(bad_stream_json));
        expect_400(req);
      }

      // stream_options without stream: true (omitted, false, null) -> 400
      for (const char* so_json : {"{}", R"({"include_usage":true})"}) {
        {
          json::Value req = make_endpoint_req(is_chat);
          req.set("stream_options", json::parse_or_null(so_json));
          expect_400(req);
        }
        {
          json::Value req = make_endpoint_req(is_chat);
          req.set("stream", json::Value(false));
          req.set("stream_options", json::parse_or_null(so_json));
          expect_400(req);
        }
        {
          json::Value req = make_endpoint_req(is_chat);
          req.set("stream", json::Value());
          req.set("stream_options", json::parse_or_null(so_json));
          expect_400(req);
        }
      }

      // Non-object stream_options with stream: true -> 400
      for (const char* bad_so_json : {R"("bad")", "1", "true", "[]"}) {
        json::Value req = make_endpoint_req(is_chat);
        req.set("stream", json::Value(true));
        req.set("stream_options", json::parse_or_null(bad_so_json));
        expect_400(req);
      }

      // Non-boolean stream_options.include_usage with stream: true -> 400
      for (const char* bad_iu_json : {R"("true")", "1", "[]", "{}"}) {
        json::Value req = make_endpoint_req(is_chat);
        req.set("stream", json::Value(true));
        json::Value bad_so = json::Value::object();
        bad_so.set("include_usage", json::parse_or_null(bad_iu_json));
        req.set("stream_options", std::move(bad_so));
        expect_400(req);
      }

      // Explicit null non-streaming cases -> 200 JSON (not SSE)
      {
        json::Value req1 = make_endpoint_req(is_chat);
        req1.set("stream", json::Value());
        Resp resp1 = http_req(port, "POST", path, req1.dump());
        CHECK_EQ(resp1.status, 200);
        CHECK(lower_copy(resp1.headers).find("application/json") != std::string::npos);

        json::Value req2 = make_endpoint_req(is_chat);
        req2.set("stream", json::Value());
        req2.set("stream_options", json::Value());
        Resp resp2 = http_req(port, "POST", path, req2.dump());
        CHECK_EQ(resp2.status, 200);
        CHECK(lower_copy(resp2.headers).find("application/json") != std::string::npos);

        json::Value req3 = make_endpoint_req(is_chat);
        req3.set("stream", json::Value(false));
        req3.set("stream_options", json::Value());
        Resp resp3 = http_req(port, "POST", path, req3.dump());
        CHECK_EQ(resp3.status, 200);
        CHECK(lower_copy(resp3.headers).find("application/json") != std::string::npos);
      }

      // Explicit null / empty / false stream_options with stream: true -> 200 SSE without usage chunk
      for (const char* ok_so_json : {"null", "{}", R"({"include_usage":null})", R"({"include_usage":false})"}) {
        json::Value req = make_endpoint_req(is_chat);
        req.set("stream", json::Value(true));
        req.set("stream_options", json::parse_or_null(ok_so_json));
        Resp resp = http_req(port, "POST", path, req.dump());
        CHECK_EQ(resp.status, 200);
        CHECK(lower_copy(resp.headers).find("text/event-stream") != std::string::npos);
        bool ok_done = false;
        auto ok_ev = parse_sse(resp.body, &ok_done);
        CHECK(ok_done);
        bool saw_usage = false;
        for (const auto& e : ok_ev)
          if (!e["usage"].is_null()) saw_usage = true;
        CHECK(!saw_usage);
      }
    }
  }

  // 3. Non-empty streaming reasoning_content deltas before </think> + content deltas after </think>
  {
    std::vector<int32_t> toks = tk.encode("step one. step two.", true, false);
    int32_t think_end = tk.find_token(chat::kThinkEnd);
    CHECK(think_end >= 0);
    toks.push_back(think_end);
    auto ans = tk.encode("final answer", true, false);
    toks.insert(toks.end(), ans.begin(), ans.end());
    toks.push_back(tk.eos());
    be.set_reply_tokens(toks);

    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("solve", "thinking", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string reasoning, content, fin;
    int n_reason_deltas = 0, n_content_deltas = 0;
    bool saw_content = false, reasoning_after_content = false;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      std::string rc = d["reasoning_content"].as_string();
      std::string c = d["content"].as_string();
      if (!rc.empty()) {
        if (saw_content) reasoning_after_content = true;
        reasoning += rc;
        n_reason_deltas++;
      }
      if (!c.empty()) {
        saw_content = true;
        content += c;
        n_content_deltas++;
      }
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(reasoning, std::string("step one. step two."));
    CHECK_EQ(content, std::string("final answer"));
    CHECK(n_reason_deltas >= 2);
    CHECK(n_content_deltas >= 2);
    CHECK(!reasoning_after_content);
    CHECK_EQ(fin, std::string("stop"));
  }

  // 4. DSML tool-call hold-back & tool_calls delta emission (streaming + non-streaming)
  {
    const std::string dsml_reply =
        "Checking...\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
        "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    be.set_reply_text(dsml_reply);

    // Streaming
    Resp rs = http_req(port, "POST", "/v1/chat/completions", make_chat_req("weather?", "chat", true).dump());
    CHECK_EQ(rs.status, 200);
    bool done = false;
    auto ev = parse_sse(rs.body, &done);
    CHECK(done);
    std::string content, fin;
    json::Value tc_delta;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, std::string("Checking..."));
    CHECK(content.find("DSML") == std::string::npos);
    CHECK(tc_delta.is_array() && tc_delta.size() == 1);
    CHECK_EQ(tc_delta[0]["index"].as_int(), 0);
    CHECK(tc_delta[0]["id"].str().rfind("call_", 0) == 0);
    CHECK_EQ(tc_delta[0]["type"].str(), std::string("function"));
    CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_weather"));
    CHECK_EQ(tc_delta[0]["function"]["arguments"].str(), std::string("{\"city\": \"Paris\", \"days\": 3}"));
    CHECK_EQ(fin, std::string("tool_calls"));

    // Non-streaming
    Resp rn = http_req(port, "POST", "/v1/chat/completions", make_chat_req("weather?", "chat", false).dump());
    CHECK_EQ(rn.status, 200);
    json::Value jn = json::parse_or_null(rn.body);
    CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("tool_calls"));
    CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("Checking..."));
    CHECK_EQ(jn["choices"][0]["message"]["tool_calls"].size(), (size_t)1);
    CHECK_EQ(jn["choices"][0]["message"]["tool_calls"][0]["function"]["name"].str(), std::string("get_weather"));
  }

  // 5. Malformed DSML fallback to plain content
  {
    const std::string bad_dsml = "Prefix\n\n<｜DSML｜ calls>\nbroken not valid dsml";
    be.set_reply_text(bad_dsml);
    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("bad dsml", "chat", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string content, fin;
    bool has_tc_delta = false;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) has_tc_delta = true;
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, bad_dsml);
    CHECK(!has_tc_delta);
    CHECK_EQ(fin, std::string("stop"));
  }

  // 5b. Thinking-mode wo_eos continuations (empty content & partial content; plain answers & DSML tool calls)
  {
    auto make_continue_req = [&](const std::string& reasoning, const std::string& partial_content, bool stream) {
      json::Value rq = json::Value::object();
      json::Value msgs = json::Value::array();
      json::Value u = json::Value::object();
      u.set("role", json::Value("user"));
      u.set("content", json::Value("Solve this"));
      msgs.push_back(std::move(u));
      json::Value a = json::Value::object();
      a.set("role", json::Value("assistant"));
      a.set("reasoning_content", json::Value(reasoning));
      a.set("content", json::Value(partial_content));
      a.set("wo_eos", json::Value(true));
      msgs.push_back(std::move(a));
      rq.set("messages", std::move(msgs));
      rq.set("stream", json::Value(stream));
      json::Value kw = json::Value::object();
      kw.set("thinking_mode", json::Value("thinking"));
      kw.set("add_generation_prompt", json::Value(false));
      rq.set("chat_template_kwargs", std::move(kw));
      return rq;
    };

    // (a) Streaming continuation from empty-content thinking turn -> streams as delta.content
    {
      be.set_reply_text("Final answer: 42.");
      Resp r = http_req(port, "POST", "/v1/chat/completions",
                        make_continue_req("Step 1. Step 2.", "", true).dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string("Final answer: 42."));
      CHECK_EQ(fin, std::string("stop"));
    }

    // (b) Streaming continuation from partial-content thinking turn with DSML tool call
    {
      const std::string dsml_cont =
          " calling tool.\n\n<｜DSML｜ calls>\n"
          "<｜DSML｜ invoke name=\"lookup\">\n"
          "<｜DSML｜ parameter name=\"q\" string=\"true\">macseek</｜DSML｜ parameter>\n"
          "</｜DSML｜ invoke>\n"
          "</｜DSML｜ calls>";
      be.set_reply_text(dsml_cont);
      Resp r = http_req(port, "POST", "/v1/chat/completions",
                        make_continue_req("Need data", "Now", true).dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      json::Value tc_delta;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string(" calling tool."));
      CHECK(content.find("DSML") == std::string::npos);
      CHECK(tc_delta.is_array() && tc_delta.size() == 1);
      CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("lookup"));
      CHECK_EQ(tc_delta[0]["function"]["arguments"].str(), std::string("{\"q\": \"macseek\"}"));
      CHECK_EQ(fin, std::string("tool_calls"));
    }

    // (c) Streaming continuation from empty-content thinking turn with DSML tool call
    {
      const std::string dsml_only =
          "\n\n<｜DSML｜ calls>\n"
          "<｜DSML｜ invoke name=\"get_time\">\n"
          "</｜DSML｜ invoke>\n"
          "</｜DSML｜ calls>";
      be.set_reply_text(dsml_only);
      Resp r = http_req(port, "POST", "/v1/chat/completions",
                        make_continue_req("Check clock", "", true).dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      json::Value tc_delta;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string(""));
      CHECK(tc_delta.is_array() && tc_delta.size() == 1);
      CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_time"));
      CHECK_EQ(tc_delta[0]["function"]["arguments"].str(), std::string("{}"));
      CHECK_EQ(fin, std::string("tool_calls"));
    }

    // (d) Non-streaming continuation: plain answer
    {
      be.set_reply_text("Plain continued reply");
      Resp r = http_req(port, "POST", "/v1/chat/completions",
                        make_continue_req("Prior thought", "", false).dump());
      CHECK_EQ(r.status, 200);
      json::Value j = json::parse_or_null(r.body);
      CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("Plain continued reply"));
      CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].str(), std::string(""));
      CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));
    }

    // (e) Non-streaming continuation: DSML tool call
    {
      const std::string dsml_reply =
          "Fetching...\n\n<｜DSML｜ calls>\n"
          "<｜DSML｜ invoke name=\"search\">\n"
          "<｜DSML｜ parameter name=\"term\" string=\"true\">deepseek</｜DSML｜ parameter>\n"
          "</｜DSML｜ invoke>\n"
          "</｜DSML｜ calls>";
      be.set_reply_text(dsml_reply);
      Resp r = http_req(port, "POST", "/v1/chat/completions",
                        make_continue_req("Need search", "", false).dump());
      CHECK_EQ(r.status, 200);
      json::Value j = json::parse_or_null(r.body);
      CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("tool_calls"));
      CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("Fetching..."));
      CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].str(), std::string(""));
      CHECK_EQ(j["choices"][0]["message"]["tool_calls"].size(), (size_t)1);
      CHECK_EQ(j["choices"][0]["message"]["tool_calls"][0]["function"]["name"].str(), std::string("search"));
      CHECK_EQ(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].str(),
               std::string("{\"term\": \"deepseek\"}"));
    }
  }

  // 5c. Leading system turns: single-system requests, system+assistant wo_eos continuations, and /v1/tokenize parity
  {
    auto make_single_sys_req = [&](const std::string& sys_text, const std::string& mode, bool stream,
                                   bool add_gen_prompt = true) {
      json::Value rq = json::Value::object();
      json::Value msgs = json::Value::array();
      json::Value s = json::Value::object();
      s.set("role", json::Value("system"));
      s.set("content", json::Value(sys_text));
      msgs.push_back(std::move(s));
      rq.set("messages", std::move(msgs));
      rq.set("stream", json::Value(stream));
      json::Value kw = json::Value::object();
      kw.set("thinking_mode", json::Value(mode));
      if (!add_gen_prompt) kw.set("add_generation_prompt", json::Value(false));
      rq.set("chat_template_kwargs", std::move(kw));
      return rq;
    };

    auto make_sys_asst_continue_req = [&](const std::string& sys_text, const std::string& reasoning,
                                          const std::string& partial_content, bool stream) {
      json::Value rq = json::Value::object();
      json::Value msgs = json::Value::array();
      json::Value s = json::Value::object();
      s.set("role", json::Value("system"));
      s.set("content", json::Value(sys_text));
      msgs.push_back(std::move(s));
      json::Value a = json::Value::object();
      a.set("role", json::Value("assistant"));
      a.set("reasoning_content", json::Value(reasoning));
      a.set("content", json::Value(partial_content));
      a.set("wo_eos", json::Value(true));
      msgs.push_back(std::move(a));
      rq.set("messages", std::move(msgs));
      rq.set("stream", json::Value(stream));
      json::Value kw = json::Value::object();
      kw.set("thinking_mode", json::Value("thinking"));
      kw.set("add_generation_prompt", json::Value(false));
      rq.set("chat_template_kwargs", std::move(kw));
      return rq;
    };

    // (a) Single-system in thinking mode: non-streaming & streaming split reasoning_content and content
    {
      std::vector<int32_t> toks = tk.encode("sys thought", true, false);
      int32_t think_end = tk.find_token(chat::kThinkEnd);
      CHECK(think_end >= 0);
      toks.push_back(think_end);
      auto ans = tk.encode("sys answer", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      // Non-streaming
      json::Value req_ns = make_single_sys_req("Answer concisely.", "thinking", false);
      Resp rn = http_req(port, "POST", "/v1/chat/completions", req_ns.dump());
      CHECK_EQ(rn.status, 200);
      json::Value jn = json::parse_or_null(rn.body);
      CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), std::string("sys thought"));
      CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("sys answer"));
      CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("stop"));

      // /v1/tokenize token count parity for single-system thinking prompt
      Resp rtok = http_req(port, "POST", "/v1/tokenize", req_ns.dump());
      CHECK_EQ(rtok.status, 200);
      json::Value jtok = json::parse_or_null(rtok.body);
      CHECK_EQ(jtok["count"].as_int(), jn["usage"]["prompt_tokens"].as_int());

      // Streaming
      Resp rs = http_req(port, "POST", "/v1/chat/completions",
                         make_single_sys_req("Answer concisely.", "thinking", true).dump());
      CHECK_EQ(rs.status, 200);
      bool done = false;
      auto ev = parse_sse(rs.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      bool saw_content = false, reasoning_after_content = false;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        std::string rc = d["reasoning_content"].as_string();
        std::string c = d["content"].as_string();
        if (!rc.empty()) {
          if (saw_content) reasoning_after_content = true;
          reasoning += rc;
        }
        if (!c.empty()) {
          saw_content = true;
          content += c;
        }
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("sys thought"));
      CHECK_EQ(content, std::string("sys answer"));
      CHECK(!reasoning_after_content);
      CHECK_EQ(fin, std::string("stop"));
    }

    // (b) Single-system in chat mode: non-streaming & streaming return content directly
    {
      be.set_reply_text("plain chat reply");
      Resp rn = http_req(port, "POST", "/v1/chat/completions",
                         make_single_sys_req("Say hello.", "chat", false).dump());
      CHECK_EQ(rn.status, 200);
      json::Value jn = json::parse_or_null(rn.body);
      CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("plain chat reply"));
      CHECK(jn["choices"][0]["message"]["reasoning_content"].is_null());

      Resp rs = http_req(port, "POST", "/v1/chat/completions",
                         make_single_sys_req("Say hello.", "chat", true).dump());
      CHECK_EQ(rs.status, 200);
      bool done = false;
      auto ev = parse_sse(rs.body, &done);
      CHECK(done);
      std::string reasoning, content;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string("plain chat reply"));
    }

    // (c) Single-system in thinking mode with add_generation_prompt=false: no <｜Assistant｜> -> expect_think_end=false
    {
      be.set_reply_text("raw continuation");
      Resp rn = http_req(port, "POST", "/v1/chat/completions",
                         make_single_sys_req("Raw prompt.", "thinking", false, /*add_gen_prompt=*/false).dump());
      CHECK_EQ(rn.status, 200);
      json::Value jn = json::parse_or_null(rn.body);
      CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("raw continuation"));
      CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), std::string(""));

      Resp rs = http_req(port, "POST", "/v1/chat/completions",
                         make_single_sys_req("Raw prompt.", "thinking", true, /*add_gen_prompt=*/false).dump());
      CHECK_EQ(rs.status, 200);
      bool done = false;
      auto ev = parse_sse(rs.body, &done);
      CHECK(done);
      std::string reasoning, content;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string("raw continuation"));
    }

    // (d) system + assistant wo_eos continuation in thinking mode (streaming + non-streaming + /v1/tokenize parity)
    {
      be.set_reply_text(" continued text");

      json::Value req_ns = make_sys_asst_continue_req("Be helpful.", "checked facts", "Start", false);
      Resp rn = http_req(port, "POST", "/v1/chat/completions", req_ns.dump());
      CHECK_EQ(rn.status, 200);
      json::Value jn = json::parse_or_null(rn.body);
      CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string(" continued text"));
      CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), std::string(""));
      CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("stop"));

      // /v1/tokenize token count parity for system + assistant continuation prompt
      Resp rtok = http_req(port, "POST", "/v1/tokenize", req_ns.dump());
      CHECK_EQ(rtok.status, 200);
      json::Value jtok = json::parse_or_null(rtok.body);
      CHECK_EQ(jtok["count"].as_int(), jn["usage"]["prompt_tokens"].as_int());

      Resp rs = http_req(port, "POST", "/v1/chat/completions",
                         make_sys_asst_continue_req("Be helpful.", "checked facts", "Start", true).dump());
      CHECK_EQ(rs.status, 200);
      bool done = false;
      auto ev = parse_sse(rs.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string(""));
      CHECK_EQ(content, std::string(" continued text"));
      CHECK_EQ(fin, std::string("stop"));
    }
  }

  // 6. Finish::Error (streaming SSE error event and non-streaming HTTP 500 JSON error)
  {
    be.set_reply_text("partial", server::Finish::Error, /*append_eos=*/false);
    Resp rn = http_req(port, "POST", "/v1/chat/completions", make_chat_req("err", "chat", false).dump());
    CHECK_EQ(rn.status, 500);
    json::Value jn = json::parse_or_null(rn.body);
    CHECK_EQ(jn["error"]["type"].as_string(), std::string("server_error"));
    CHECK(jn["error"]["message"].is_string());

    Resp rs = http_req(port, "POST", "/v1/chat/completions", make_chat_req("err", "chat", true).dump());
    CHECK_EQ(rs.status, 200);
    bool done = false;
    auto ev = parse_sse(rs.body, &done);
    CHECK(done && !ev.empty());
    CHECK_EQ(ev.back()["error"]["type"].as_string(), std::string("server_error"));
    CHECK(ev.back()["error"]["message"].is_string());
  }

  // 7. UTF-8 boundary hold-back in streaming (byte-by-byte multi-byte UTF-8 + multi-byte stop prefix hold-back)
  {
    const std::string utf8_text = "Héllo 世! 😀 done";
    be.set_reply_text(utf8_text);
    json::Value rq = make_chat_req("utf8", "chat", true);
    rq.set("stop", json::Value("世界"));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string content;
    bool all_valid_utf8 = true;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      std::string d = e["choices"][0]["delta"]["content"].as_string();
      if (!valid_utf8(d)) all_valid_utf8 = false;
      content += d;
    }
    CHECK(all_valid_utf8);
    CHECK_EQ(content, utf8_text);
  }

  // 8. Mid-stream client disconnect cancellation
  {
    std::mutex mu;
    std::condition_variable cv;
    bool started = false;
    bool client_closed = false;
    const int32_t tok_a = tk.encode("A", true, false)[0];
    int prev_completed = 0;
    {
      std::lock_guard<std::mutex> lk(be.gen_mu);
      prev_completed = be.completed_calls;
    }

    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      if (!emit(tok_a)) {
        std::lock_guard<std::mutex> lk(mu);
        started = true;
        cv.notify_all();
        return server::Finish::Cancelled;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        started = true;
        cv.notify_all();
      }
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return client_closed; });
      }
      // Emit tokens until the closed socket triggers EPIPE / ECONNRESET and emit() returns false
      server::Finish ret = server::Finish::Stop;
      for (int i = 0; i < 50000; i++) {
        if (!emit(tok_a)) {
          ret = server::Finish::Cancelled;
          break;
        }
        if ((i & 63) == 63) std::this_thread::yield();
      }
      return ret;
    };

    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string body = make_chat_req("disconnect me", "chat", true).dump();
    std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                      "Content-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(server::send_all(fd, req.data(), req.size()));

    // Wait until backend has emitted the first token, then read a few bytes and close the client socket
    {
      std::unique_lock<std::mutex> lk(mu);
      CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return started; }));
    }
    char tmp[256];
    ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
    CHECK(k > 0);
    ::close(fd);
    {
      std::lock_guard<std::mutex> lk(mu);
      client_closed = true;
      cv.notify_all();
    }

    {
      std::unique_lock<std::mutex> lk(be.gen_mu);
      CHECK(be.gen_cv.wait_for(lk, std::chrono::seconds(5),
                               [&] { return be.completed_calls > prev_completed; }));
      CHECK(be.last_return == server::Finish::Cancelled);
    }
    be.custom_gen = nullptr;
  }

  // 9. SSE keepalive comment while generation is silent (covers long prefill / buffered tool calls).
  {
    MockBackend kbe(tk);
    kbe.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                         const std::function<bool(int32_t)>& emit) {
      std::this_thread::sleep_for(std::chrono::milliseconds(180));
      emit(tk.eos());
      return server::Finish::Stop;
    };
    server::ServerConfig kcfg;
    kcfg.host = "127.0.0.1";
    kcfg.port = 0;
    kcfg.sse_keepalive_ms = 50;
    server::Server ksrv(tk, kbe, kcfg);
    CHECK(ksrv.start());
    Resp r = http_req(ksrv.port(), "POST", "/v1/chat/completions", make_chat_req("slow", "chat", true).dump());
    CHECK_EQ(r.status, 200);
    CHECK(r.body.find(": keepalive\n\n") != std::string::npos);
    bool done = false;
    parse_sse(r.body, &done);
    CHECK(done);
    ksrv.stop();

    // Disabling keepalives (sse_keepalive_ms <= 0) suppresses heartbeat comments during silence.
    kcfg.sse_keepalive_ms = 0;
    server::Server ksrv_off(tk, kbe, kcfg);
    CHECK(ksrv_off.start());
    Resp r2 = http_req(ksrv_off.port(), "POST", "/v1/chat/completions", make_chat_req("slow", "chat", true).dump());
    CHECK_EQ(r2.status, 200);
    CHECK(r2.body.find(": keepalive\n\n") == std::string::npos);
    done = false;
    parse_sse(r2.body, &done);
    CHECK(done);
    ksrv_off.stop();
  }

  // 10. Stop string spanning DSML tool-call marker (regression: must not advance ts.emitted past safe_end or throw)
  {
    const std::string reply = "Hello XYZ\n\n<｜DSML｜ calls>END";
    const std::string stop_str = "XYZ\n\n<｜DSML｜ calls>END";
    be.set_reply_text(reply);

    json::Value rqs = make_chat_req("dsml stop", "chat", true);
    rqs.set("stop", json::Value(stop_str));
    Resp rs = http_req(port, "POST", "/v1/chat/completions", rqs.dump());
    CHECK_EQ(rs.status, 200);
    bool done = false;
    auto ev = parse_sse(rs.body, &done);
    CHECK(done);
    std::string content, fin;
    bool has_tc_delta = false;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) has_tc_delta = true;
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, std::string("Hello "));
    CHECK(!has_tc_delta);
    CHECK_EQ(fin, std::string("stop"));

    json::Value rqn = make_chat_req("dsml stop", "chat", false);
    rqn.set("stop", json::Value(stop_str));
    Resp rn = http_req(port, "POST", "/v1/chat/completions", rqn.dump());
    CHECK_EQ(rn.status, 200);
    json::Value jn = json::parse_or_null(rn.body);
    CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("Hello "));
    CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("stop"));
  }

  // 11. Non-matching stop prefix before a valid DSML tool call must preserve preceding content and parse tool_calls
  {
    const std::string dsml_reply =
        "Hello XYZ\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    be.set_reply_text(dsml_reply);

    json::Value rq = make_chat_req("weather?", "chat", true);
    rq.set("stop", json::Value("XYZ\n\n<｜DSML｜ calls>NOPE"));
    Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string content, fin;
    json::Value tc_delta;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, std::string("Hello XYZ"));
    CHECK(tc_delta.is_array() && tc_delta.size() == 1);
    CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_weather"));
    CHECK_EQ(fin, std::string("tool_calls"));
  }

  // 12. Stop string spanning </think> in thinking mode
  {
    const int32_t think_end = tk.find_token(chat::kThinkEnd);
    CHECK(think_end >= 0);

    // 12a. Stop string ending at </think>
    {
      std::vector<int32_t> toks = tk.encode("reason foo", true, false);
      toks.push_back(think_end);
      auto ans = tk.encode("answer", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      json::Value rq = make_chat_req("think stop", "thinking", true);
      rq.set("stop", json::Value("foo</think>"));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("reason "));
      CHECK_EQ(content, std::string(""));
      CHECK_EQ(fin, std::string("stop"));
    }

    // 12b. Stop string spanning across </think> into content must NOT leak held reasoning tail
    {
      std::vector<int32_t> toks = tk.encode("reason foo", true, false);
      toks.push_back(think_end);
      auto ans = tk.encode("barbaz", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      json::Value rq = make_chat_req("think span stop", "thinking", true);
      rq.set("stop", json::Value("foo</think>bar"));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("reason "));
      CHECK_EQ(content, std::string(""));
      CHECK_EQ(fin, std::string("stop"));

      // Non-streaming parity
      json::Value rqn = make_chat_req("think span stop", "thinking", false);
      rqn.set("stop", json::Value("foo</think>bar"));
      Resp rn = http_req(port, "POST", "/v1/chat/completions", rqn.dump());
      CHECK_EQ(rn.status, 200);
      json::Value jn = json::parse_or_null(rn.body);
      CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), std::string("reason "));
      CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string(""));
      CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("stop"));
    }

    // 12c. Non-matching partial prefix spanning across </think> flushes held reasoning tail cleanly
    {
      std::vector<int32_t> toks = tk.encode("reason foo", true, false);
      toks.push_back(think_end);
      auto ans = tk.encode("qux", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      json::Value rq = make_chat_req("think span diverge", "thinking", true);
      rq.set("stop", json::Value("foo</think>bar"));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("reason foo"));
      CHECK_EQ(content, std::string("qux"));
      CHECK(reasoning.find(chat::kThinkEnd) == std::string::npos);
      CHECK(content.find(chat::kThinkEnd) == std::string::npos);
      CHECK_EQ(fin, std::string("stop"));
    }

    // 12d. Stop string starting at </think> ("</think>" and "</think>foo") + non-matching prefix before </think>
    {
      // stop = "</think>"
      std::vector<int32_t> toks = tk.encode("step one", true, false);
      toks.push_back(think_end);
      auto ans = tk.encode("answer", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      json::Value rq = make_chat_req("stop at think_end", "thinking", true);
      rq.set("stop", json::Value(chat::kThinkEnd));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("step one"));
      CHECK_EQ(content, std::string(""));
      CHECK_EQ(fin, std::string("stop"));

      // stop = "</think>foo"
      std::vector<int32_t> toks2 = tk.encode("thought", true, false);
      toks2.push_back(think_end);
      auto ans2 = tk.encode("foobar", true, false);
      toks2.insert(toks2.end(), ans2.begin(), ans2.end());
      toks2.push_back(tk.eos());
      be.set_reply_tokens(toks2);

      json::Value rq2 = make_chat_req("stop after think_end", "thinking", true);
      rq2.set("stop", json::Value("</think>foo"));
      Resp r2 = http_req(port, "POST", "/v1/chat/completions", rq2.dump());
      CHECK_EQ(r2.status, 200);
      bool done2 = false;
      auto ev2 = parse_sse(r2.body, &done2);
      CHECK(done2);
      std::string r2_reason, r2_content, r2_fin;
      for (const auto& e : ev2) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        r2_reason += d["reasoning_content"].as_string();
        r2_content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) r2_fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(r2_reason, std::string("thought"));
      CHECK_EQ(r2_content, std::string(""));
      CHECK_EQ(r2_fin, std::string("stop"));

      // Held-back partial stop prefix before </think> that diverges ("done</think>" with "working do")
      std::vector<int32_t> toks3 = tk.encode("working do", true, false);
      toks3.push_back(think_end);
      auto ans3 = tk.encode("final answer", true, false);
      toks3.insert(toks3.end(), ans3.begin(), ans3.end());
      toks3.push_back(tk.eos());
      be.set_reply_tokens(toks3);

      json::Value rq3 = make_chat_req("diverge before think_end", "thinking", true);
      rq3.set("stop", json::Value("done</think>"));
      Resp r3 = http_req(port, "POST", "/v1/chat/completions", rq3.dump());
      CHECK_EQ(r3.status, 200);
      bool done3 = false;
      auto ev3 = parse_sse(r3.body, &done3);
      CHECK(done3);
      std::string r3_reason, r3_content, r3_fin;
      for (const auto& e : ev3) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        r3_reason += d["reasoning_content"].as_string();
        r3_content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) r3_fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(r3_reason, std::string("working do"));
      CHECK_EQ(r3_content, std::string("final answer"));
      CHECK(r3_reason.find(chat::kThinkEnd) == std::string::npos);
      CHECK_EQ(r3_fin, std::string("stop"));
    }

    // 12e. Empty stop string array stop: [""] is ignored safely without truncating or crashing
    {
      std::vector<int32_t> toks = tk.encode("thinking", true, false);
      toks.push_back(think_end);
      auto ans = tk.encode("done", true, false);
      toks.insert(toks.end(), ans.begin(), ans.end());
      toks.push_back(tk.eos());
      be.set_reply_tokens(toks);

      json::Value rq = make_chat_req("empty stop", "thinking", true);
      json::Value stops = json::Value::array();
      stops.push_back(json::Value(""));
      rq.set("stop", std::move(stops));
      Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
      CHECK_EQ(r.status, 200);
      bool done = false;
      auto ev = parse_sse(r.body, &done);
      CHECK(done);
      std::string reasoning, content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        reasoning += d["reasoning_content"].as_string();
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(reasoning, std::string("thinking"));
      CHECK_EQ(content, std::string("done"));
      CHECK_EQ(fin, std::string("stop"));
    }

    // 12f. Decoded-text thinking delimiters: multi-token </think>, DSML tool calls, repeated <think>,
    // truncated tags at EOS, and stop strings spanning multi-token </think>
    {
      auto run_stream = [&](const std::string& prompt, const std::string& stop_str, std::string& reasoning,
                            std::string& content, std::string& fin, json::Value* tc_out = nullptr,
                            bool* reasoning_after_content = nullptr) {
        reasoning.clear();
        content.clear();
        fin.clear();
        if (tc_out) *tc_out = json::Value();
        if (reasoning_after_content) *reasoning_after_content = false;
        json::Value rq = make_chat_req(prompt, "thinking", true);
        if (!stop_str.empty()) rq.set("stop", json::Value(stop_str));
        Resp r = http_req(port, "POST", "/v1/chat/completions", rq.dump());
        CHECK_EQ(r.status, 200);
        bool done = false;
        auto ev = parse_sse(r.body, &done);
        CHECK(done);
        bool saw_content = false;
        for (const auto& e : ev) {
          if (e["choices"].size() == 0) continue;
          const json::Value& d = e["choices"][0]["delta"];
          std::string rc = d["reasoning_content"].as_string();
          std::string c = d["content"].as_string();
          if (!rc.empty()) {
            if (saw_content && reasoning_after_content) *reasoning_after_content = true;
            reasoning += rc;
          }
          if (!c.empty()) {
            saw_content = true;
            content += c;
          }
          if (tc_out && d["tool_calls"].is_array()) *tc_out = d["tool_calls"];
          if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
        }
      };

      auto check_non_stream_parity = [&](const std::string& prompt, const std::string& stop_str,
                                         const std::string& exp_reason, const std::string& exp_content,
                                         const std::string& exp_fin, const std::string& exp_tc_name = "") {
        json::Value rqn = make_chat_req(prompt, "thinking", false);
        if (!stop_str.empty()) rqn.set("stop", json::Value(stop_str));
        Resp rn = http_req(port, "POST", "/v1/chat/completions", rqn.dump());
        CHECK_EQ(rn.status, 200);
        json::Value jn = json::parse_or_null(rn.body);
        CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), exp_reason);
        CHECK_EQ(jn["choices"][0]["message"]["content"].str(), exp_content);
        CHECK_EQ(jn["choices"][0]["finish_reason"].str(), exp_fin);
        if (!exp_tc_name.empty()) {
          const json::Value& tcs = jn["choices"][0]["message"]["tool_calls"];
          CHECK(tcs.is_array() && tcs.size() == 1);
          CHECK_EQ(tcs[0]["function"]["name"].str(), exp_tc_name);
        }
      };

      // Helper: encode every byte as its normal byte token (2 + byte), guaranteeing <think> and </think>
      // are split across multiple normal tokens and never match kTokUserDefined token IDs.
      auto encode_raw_bytes = [](const std::string& s) {
        std::vector<int32_t> out;
        out.reserve(s.size());
        for (unsigned char b : s) out.push_back(2 + (int32_t)b);
        return out;
      };

      // Multi-token </think> (byte-level tokens, never emitting think_end token ID)
      {
        std::vector<int32_t> toks = encode_raw_bytes("step one. step two.</think>final answer");
        for (int32_t id : toks) CHECK(id != think_end);
        toks.push_back(tk.eos());
        be.set_reply_tokens(toks);

        std::string reasoning, content, fin;
        bool rac = false;
        run_stream("multi-token think end", "", reasoning, content, fin, nullptr, &rac);
        CHECK_EQ(reasoning, std::string("step one. step two."));
        CHECK_EQ(content, std::string("final answer"));
        CHECK(!rac);
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("multi-token think end", "", "step one. step two.", "final answer", "stop");
      }

      // Multi-token </think> followed by DSML tool calls
      {
        const std::string dsml_after_think =
            "plan tool call</think>Checking...\n\n<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>";
        std::vector<int32_t> toks = encode_raw_bytes(dsml_after_think);
        for (int32_t id : toks) CHECK(id != think_end);
        toks.push_back(tk.eos());
        be.set_reply_tokens(toks);

        std::string reasoning, content, fin;
        json::Value tc_delta;
        run_stream("multi-token think + dsml", "", reasoning, content, fin, &tc_delta);
        CHECK_EQ(reasoning, std::string("plan tool call"));
        CHECK_EQ(content, std::string("Checking..."));
        CHECK(tc_delta.is_array() && tc_delta.size() == 1);
        CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_weather"));
        CHECK_EQ(fin, std::string("tool_calls"));
        check_non_stream_parity("multi-token think + dsml", "", "plan tool call", "Checking...", "tool_calls",
                                "get_weather");
      }

      // Repeated leading <think>: single-token <think> + multi-token </think>
      {
        const int32_t think_start_id = tk.find_token(chat::kThinkStart);
        CHECK(think_start_id >= 0);
        std::vector<int32_t> toks = {think_start_id};
        auto rest = encode_raw_bytes("inner thought</think>visible answer");
        toks.insert(toks.end(), rest.begin(), rest.end());
        toks.push_back(tk.eos());
        be.set_reply_tokens(toks);

        std::string reasoning, content, fin;
        run_stream("single-token leading think", "", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("inner thought"));
        CHECK_EQ(content, std::string("visible answer"));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("single-token leading think", "", "inner thought", "visible answer", "stop");
      }

      // Repeated leading <think>: split byte-level <think> + multi-token </think>
      {
        const int32_t think_start_id = tk.find_token(chat::kThinkStart);
        std::vector<int32_t> toks = encode_raw_bytes("<think>split thought</think>split answer");
        for (int32_t id : toks) {
          CHECK(id != think_start_id);
          CHECK(id != think_end);
        }
        toks.push_back(tk.eos());
        be.set_reply_tokens(toks);

        std::string reasoning, content, fin;
        run_stream("split leading think", "", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("split thought"));
        CHECK_EQ(content, std::string("split answer"));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("split leading think", "", "split thought", "split answer", "stop");
      }

      // Stop string overlapping repeated leading <think>
      {
        // Matching stop string starting at <think>
        std::vector<int32_t> toks = encode_raw_bytes("<think>STOPrest");
        toks.push_back(tk.eos());
        be.set_reply_tokens(toks);
        std::string reasoning, content, fin;
        run_stream("stop overlaps leading think", "<think>STOP", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string(""));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("stop overlaps leading think", "<think>STOP", "", "", "stop");

        // Diverging stop prefix starting at <think>
        std::vector<int32_t> toks2 = encode_raw_bytes("<think>STOK</think>ok");
        toks2.push_back(tk.eos());
        be.set_reply_tokens(toks2);
        run_stream("stop overlaps leading think diverge", "<think>STOP", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("STOK"));
        CHECK_EQ(content, std::string("ok"));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("stop overlaps leading think diverge", "<think>STOP", "STOK", "ok", "stop");

        // Stop string overlapping tail of <think> ("k>STOP" truncates "<think>STOP" to "<thin")
        std::vector<int32_t> toks3 = encode_raw_bytes("<think>STOP");
        toks3.push_back(tk.eos());
        be.set_reply_tokens(toks3);
        run_stream("stop overlaps tail of leading think", "k>STOP", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("<thin"));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("stop overlaps tail of leading think", "k>STOP", "<thin", "", "stop");
      }

      // Truncated <think and </think at EOS must flush as reasoning_content
      {
        std::vector<int32_t> toks1 = encode_raw_bytes("<thi");
        toks1.push_back(tk.eos());
        be.set_reply_tokens(toks1);
        std::string reasoning, content, fin;
        run_stream("truncated think start", "", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("<thi"));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("truncated think start", "", "<thi", "", "stop");

        std::vector<int32_t> toks2 = encode_raw_bytes("partial </thi");
        toks2.push_back(tk.eos());
        be.set_reply_tokens(toks2);
        run_stream("truncated think end", "", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("partial </thi"));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("truncated think end", "", "partial </thi", "", "stop");
      }

      // Stop strings spanning multi-token </think>
      {
        // Ending at multi-token </think>
        std::vector<int32_t> toks1 = encode_raw_bytes("reason foo</think>answer");
        toks1.push_back(tk.eos());
        be.set_reply_tokens(toks1);
        std::string reasoning, content, fin;
        run_stream("multi-token stop end at think_end", "foo</think>", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("reason "));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("multi-token stop end at think_end", "foo</think>", "reason ", "", "stop");

        // Spanning across multi-token </think> into content
        std::vector<int32_t> toks2 = encode_raw_bytes("reason foo</think>barbaz");
        toks2.push_back(tk.eos());
        be.set_reply_tokens(toks2);
        run_stream("multi-token stop span", "foo</think>bar", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("reason "));
        CHECK_EQ(content, std::string(""));
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("multi-token stop span", "foo</think>bar", "reason ", "", "stop");

        // Diverging prefix spanning multi-token </think>
        std::vector<int32_t> toks3 = encode_raw_bytes("reason foo</think>qux");
        toks3.push_back(tk.eos());
        be.set_reply_tokens(toks3);
        run_stream("multi-token stop diverge", "foo</think>bar", reasoning, content, fin);
        CHECK_EQ(reasoning, std::string("reason foo"));
        CHECK_EQ(content, std::string("qux"));
        CHECK(reasoning.find(chat::kThinkEnd) == std::string::npos);
        CHECK(content.find(chat::kThinkEnd) == std::string::npos);
        CHECK_EQ(fin, std::string("stop"));
        check_non_stream_parity("multi-token stop diverge", "foo</think>bar", "reason foo", "qux", "stop");
      }
    }
  }

  // 13. Throwing backend must not terminate worker thread or server process
  {
    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>&) -> server::Finish {
      throw std::runtime_error("simulated backend failure");
    };
    Resp r_throw = http_req(port, "POST", "/v1/chat/completions", make_chat_req("boom", "chat", false).dump());
    CHECK_EQ(r_throw.status, 0);

    // Subsequent request on the same server must succeed normally
    be.set_reply_text("alive");
    Resp r_ok = http_req(port, "POST", "/v1/chat/completions", make_chat_req("ping", "chat", true).dump());
    CHECK_EQ(r_ok.status, 200);
    bool done = false;
    auto ev = parse_sse(r_ok.body, &done);
    CHECK(done);
    std::string content, fin;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      content += d["content"].as_string();
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(content, std::string("alive"));
    CHECK_EQ(fin, std::string("stop"));
  }

  srv.stop();

  // 14. EchoBackend parity & streaming DSML stop-string check (runs hermetically with synthetic tokenizer)
  {
    server::EchoBackend echo(tk);
    server::ServerConfig ecfg;
    ecfg.host = "127.0.0.1";
    ecfg.port = 0;
    server::Server esrv(tk, echo, ecfg);
    CHECK(esrv.start());
    int eport = esrv.port();

    const std::string text = "Héllo 世界 😀 echo";
    Resp r = http_req(eport, "POST", "/v1/chat/completions", make_chat_req(text, "thinking", false).dump());
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), text);
    CHECK_EQ(j["choices"][0]["message"]["reasoning_content"].str(), std::string(""));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));

    // Streaming stop string spanning DSML tool-call marker on EchoBackend
    {
      json::Value rqe = make_chat_req("Hello XYZ\n\n<｜DSML｜ calls>END", "chat", true);
      rqe.set("stop", json::Value("XYZ\n\n<｜DSML｜ calls>END"));
      Resp re = http_req(eport, "POST", "/v1/chat/completions", rqe.dump());
      CHECK_EQ(re.status, 200);
      bool done = false;
      auto ev = parse_sse(re.body, &done);
      CHECK(done);
      std::string content, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        const json::Value& d = e["choices"][0]["delta"];
        content += d["content"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(content, std::string("Hello "));
      CHECK_EQ(fin, std::string("stop"));
    }

    // Invalid JSON and invalid role -> 400
    CHECK_EQ(http_req(eport, "POST", "/v1/chat/completions", "{bad").status, 400);
    CHECK_EQ(http_req(eport, "POST", "/v1/chat/completions",
                      R"({"messages":[{"role":"wizard","content":"x"}]})").status, 400);

    esrv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 5: /v1/completions validation and prompt formats
// ---------------------------------------------------------------------------------------------------------------
void test_completions_validation(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.set_reply_text("completed text");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  // Invalid JSON and non-object JSON -> 400
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "{bad json").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "[1,2,3]").status, 400);

  // Invalid prompt shapes -> 400 (no backend calls)
  const int calls_before_invalid = be.call_count;
  CHECK_EQ(http_req(port, "POST", "/v1/completions", "{}").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":{"a":1}})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[67],[]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":["a",1]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[1,"a"]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[67],"a"]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":["a",[67]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[67],68]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[[67]]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[-1]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[67],[999999]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":[[67,1.5]]})").status, 400);
  CHECK_EQ(http_req(port, "POST", "/v1/completions", R"({"prompt":["hi",""]})").status, 400);
  CHECK_EQ(be.call_count, calls_before_invalid);

  // Token-ID array prompt -> 200 and exact token IDs forwarded to backend
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":[0,67,68,69]})");
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["object"].str(), std::string("text_completion"));
    CHECK_EQ(j["choices"].size(), (size_t)1);
    CHECK_EQ(j["choices"][0]["index"].as_int(), 0);
    CHECK_EQ(j["choices"][0]["text"].str(), std::string("completed text"));
    CHECK_EQ(j["usage"]["prompt_tokens"].as_int(), 4);
    std::vector<int32_t> expected = {0, 67, 68, 69};
    CHECK(be.last_prompt == expected);
  }

  // Single-string array prompt -> 200 and tokenized string forwarded to backend
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":["hello"]})");
    CHECK_EQ(r.status, 200);
    std::vector<int32_t> expected = tk.encode("hello", true, false);
    CHECK(be.last_prompt == expected);
  }

  // Multi-prompt string[] -> 200 with indexed choices, aggregated usage, and accumulated timings
  {
    std::vector<std::vector<int32_t>> seen_prompts;
    const std::vector<std::string> replies = {"out-0", "out-12"};
    be.custom_gen = [&](const std::vector<int32_t>& prompt, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      size_t idx = seen_prompts.size();
      seen_prompts.push_back(prompt);
      const std::string rep = idx < replies.size() ? replies[idx] : "extra";
      auto toks = tk.encode(rep, true, false);
      be.stats = {};
      be.stats.prompt_n = (int)prompt.size();
      be.stats.cached_n = (int)idx;
      be.stats.prompt_ms = 10.0 + (double)idx * 5.0;
      be.stats.predicted_n = (int)toks.size();
      be.stats.predicted_ms = 20.0 + (double)idx * 10.0;
      for (int32_t t : toks) {
        if (!emit(t)) return server::Finish::Cancelled;
      }
      emit(tk.eos());
      return server::Finish::Stop;
    };
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":["alpha","beta"]})");
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["object"].str(), std::string("text_completion"));
    CHECK_EQ(j["choices"].size(), (size_t)2);
    CHECK_EQ(j["choices"][0]["index"].as_int(), 0);
    CHECK_EQ(j["choices"][0]["text"].str(), std::string("out-0"));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));
    CHECK_EQ(j["choices"][1]["index"].as_int(), 1);
    CHECK_EQ(j["choices"][1]["text"].str(), std::string("out-12"));
    CHECK_EQ(j["choices"][1]["finish_reason"].str(), std::string("stop"));
    const auto enc_a = tk.encode("alpha", true, false);
    const auto enc_b = tk.encode("beta", true, false);
    const auto enc_r0 = tk.encode("out-0", true, false);
    const auto enc_r1 = tk.encode("out-12", true, false);
    CHECK_EQ(seen_prompts.size(), (size_t)2);
    CHECK(seen_prompts[0] == enc_a);
    CHECK(seen_prompts[1] == enc_b);
    const int exp_prompt_toks = (int)(enc_a.size() + enc_b.size());
    const int exp_comp_toks = (int)(enc_r0.size() + enc_r1.size());
    CHECK_EQ(j["usage"]["prompt_tokens"].as_int(), exp_prompt_toks);
    CHECK_EQ(j["usage"]["completion_tokens"].as_int(), exp_comp_toks);
    CHECK_EQ(j["usage"]["total_tokens"].as_int(), exp_prompt_toks + exp_comp_toks);
    CHECK_EQ(j["timings"]["prompt_n"].as_int(), exp_prompt_toks);
    CHECK_EQ(j["timings"]["cache_n"].as_int(), 1);
    CHECK_NEAR(j["timings"]["prompt_ms"].as_double(), 25.0, 1e-6);
    CHECK_EQ(j["timings"]["predicted_n"].as_int(), exp_comp_toks);
    CHECK_NEAR(j["timings"]["predicted_ms"].as_double(), 50.0, 1e-6);
    be.set_reply_text("completed text");
  }

  // Single-element and multi-element nested number[][] prompts -> 200
  {
    std::vector<std::vector<int32_t>> seen_prompts;
    be.custom_gen = [&](const std::vector<int32_t>& prompt, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      size_t idx = seen_prompts.size();
      seen_prompts.push_back(prompt);
      auto toks = tk.encode("tok-" + std::to_string(idx), true, false);
      for (int32_t t : toks) {
        if (!emit(t)) return server::Finish::Cancelled;
      }
      emit(tk.eos());
      return server::Finish::Stop;
    };

    Resp r1 = http_req(port, "POST", "/v1/completions", R"({"prompt":[[67,68]]})");
    CHECK_EQ(r1.status, 200);
    json::Value j1 = json::parse_or_null(r1.body);
    CHECK_EQ(j1["choices"].size(), (size_t)1);
    CHECK_EQ(j1["choices"][0]["index"].as_int(), 0);
    CHECK_EQ(j1["choices"][0]["text"].str(), std::string("tok-0"));
    CHECK_EQ(j1["usage"]["prompt_tokens"].as_int(), 2);
    CHECK(seen_prompts.size() == 1 && seen_prompts[0] == std::vector<int32_t>({67, 68}));

    seen_prompts.clear();
    Resp r2 = http_req(port, "POST", "/v1/completions", R"({"prompt":[[0,67,68],[69,70]]})");
    CHECK_EQ(r2.status, 200);
    json::Value j2 = json::parse_or_null(r2.body);
    CHECK_EQ(j2["choices"].size(), (size_t)2);
    CHECK_EQ(j2["choices"][0]["index"].as_int(), 0);
    CHECK_EQ(j2["choices"][0]["text"].str(), std::string("tok-0"));
    CHECK_EQ(j2["choices"][1]["index"].as_int(), 1);
    CHECK_EQ(j2["choices"][1]["text"].str(), std::string("tok-1"));
    CHECK_EQ(j2["usage"]["prompt_tokens"].as_int(), 5);
    CHECK_EQ(seen_prompts.size(), (size_t)2);
    CHECK(seen_prompts[0] == std::vector<int32_t>({0, 67, 68}));
    CHECK(seen_prompts[1] == std::vector<int32_t>({69, 70}));
    be.set_reply_text("completed text");
  }

  // Multi-prompt batch with stop string uses a fresh TextStream per prompt
  {
    be.set_reply_text("abcSTOPxyz");
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":["p0","p1"],"stop":"STOP"})");
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["choices"].size(), (size_t)2);
    CHECK_EQ(j["choices"][0]["text"].str(), std::string("abc"));
    CHECK_EQ(j["choices"][0]["finish_reason"].str(), std::string("stop"));
    CHECK_EQ(j["choices"][1]["text"].str(), std::string("abc"));
    CHECK_EQ(j["choices"][1]["finish_reason"].str(), std::string("stop"));
    be.set_reply_text("completed text");
  }

  // Streaming /v1/completions with max_tokens -> finish_reason: "length"
  {
    Resp r = http_req(port, "POST", "/v1/completions", R"({"prompt":"hi","stream":true,"max_tokens":4})");
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string text, fin;
    for (const auto& e : ev) {
      text += e["choices"][0]["text"].as_string();
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(text, std::string("comp"));
    CHECK_EQ(fin, std::string("length"));
  }

  // Streaming multi-prompt string[] and number[][] emit ordered index chunks and end with [DONE]
  for (const std::string& req_body : {
           std::string(R"({"prompt":["p0","p1"],"stream":true})"),
           std::string(R"({"prompt":[[67,68],[69,70]],"stream":true})"),
       }) {
    int idx_counter = 0;
    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      const std::string rep = (idx_counter++ == 0) ? "first" : "second";
      for (int32_t t : tk.encode(rep, true, false)) {
        if (!emit(t)) return server::Finish::Cancelled;
      }
      emit(tk.eos());
      return server::Finish::Stop;
    };
    Resp r = http_req(port, "POST", "/v1/completions", req_body);
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string text0, text1, fin0, fin1;
    bool seen_fin0 = false;
    bool seen_idx1_before_fin0 = false;
    for (const auto& e : ev) {
      const int idx = e["choices"][0]["index"].as_int(-1);
      const std::string t = e["choices"][0]["text"].as_string();
      const bool has_fin = e["choices"][0]["finish_reason"].is_string();
      if (idx == 0) {
        text0 += t;
        if (has_fin) {
          fin0 = e["choices"][0]["finish_reason"].str();
          seen_fin0 = true;
        }
      } else if (idx == 1) {
        if (!seen_fin0) seen_idx1_before_fin0 = true;
        text1 += t;
        if (has_fin) fin1 = e["choices"][0]["finish_reason"].str();
      } else {
        CHECK(false);
      }
    }
    CHECK(!seen_idx1_before_fin0);
    CHECK_EQ(text0, std::string("first"));
    CHECK_EQ(text1, std::string("second"));
    CHECK_EQ(fin0, std::string("stop"));
    CHECK_EQ(fin1, std::string("stop"));
  }

  // Batched streaming with stream_options.include_usage emits one trailing aggregate usage chunk
  {
    int idx_counter = 0;
    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      const std::string rep = (idx_counter++ == 0) ? "first" : "second";
      for (int32_t t : tk.encode(rep, true, false)) {
        if (!emit(t)) return server::Finish::Cancelled;
      }
      emit(tk.eos());
      return server::Finish::Stop;
    };
    Resp r = http_req(port, "POST", "/v1/completions",
                      R"({"prompt":["p0","p1"],"stream":true,"stream_options":{"include_usage":true}})");
    CHECK_EQ(r.status, 200);
    CHECK(lower_copy(r.headers).find("text/event-stream") != std::string::npos);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    CHECK(ev.size() >= 3);
    int usage_chunks = 0;
    for (size_t i = 0; i < ev.size(); ++i) {
      if (ev[i]["usage"].is_null()) {
        CHECK_EQ(ev[i]["choices"].size(), (size_t)1);
        CHECK(ev[i]["choices"][0]["index"].as_int(-1) == 0 || ev[i]["choices"][0]["index"].as_int(-1) == 1);
      } else {
        usage_chunks++;
        CHECK(i + 1 == ev.size());
        CHECK(ev[i]["choices"].is_array() && ev[i]["choices"].size() == 0);
      }
    }
    CHECK_EQ(usage_chunks, 1);
    const json::Value& usage_ev = ev.back();
    CHECK_EQ(usage_ev["object"].str(), std::string("text_completion"));
    CHECK_EQ(usage_ev["id"].str(), ev.front()["id"].str());
    const int exp_prompt_toks = (int)(tk.encode("p0", true, false).size() + tk.encode("p1", true, false).size());
    const int exp_comp_toks =
        (int)(tk.encode("first", true, false).size() + tk.encode("second", true, false).size());
    CHECK_EQ(usage_ev["usage"]["prompt_tokens"].as_int(), exp_prompt_toks);
    CHECK_EQ(usage_ev["usage"]["completion_tokens"].as_int(), exp_comp_toks);
    CHECK_EQ(usage_ev["usage"]["total_tokens"].as_int(), exp_prompt_toks + exp_comp_toks);
    const size_t usage_pos = r.body.find("\"usage\"");
    const size_t done_pos = r.body.find("data: [DONE]");
    CHECK(usage_pos != std::string::npos && done_pos != std::string::npos && usage_pos < done_pos);
    be.set_reply_text("completed text");
  }

  // Invalid stream_options with batched prompts rejects upfront (400, no backend/SSE)
  {
    const int calls_before = be.call_count;
    for (const char* req_body : {
             R"({"prompt":["p0","p1"],"stream_options":{"include_usage":true}})",
             R"({"prompt":["p0","p1"],"stream":false,"stream_options":{"include_usage":true}})",
             R"({"prompt":["p0","p1"],"stream":true,"stream_options":"bad"})",
             R"({"prompt":["p0","p1"],"stream":true,"stream_options":{"include_usage":"yes"}})",
             R"({"prompt":[[67],[68]],"stream":"true"})",
             R"({"prompt":[[67],[68]],"stream_options":{"include_usage":true}})",
         }) {
      Resp r = http_req(port, "POST", "/v1/completions", req_body);
      CHECK_EQ(r.status, 400);
      CHECK(lower_copy(r.headers).find("application/json") != std::string::npos);
      CHECK(lower_copy(r.headers).find("text/event-stream") == std::string::npos);
    }
    CHECK_EQ(be.call_count, calls_before);
  }

  // Mid-batch Finish::Error aborts remaining prompts immediately (non-streaming and streaming)
  {
    int calls = 0;
    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      int cur = calls++;
      if (cur == 0) {
        for (int32_t t : tk.encode("ok", true, false)) emit(t);
        emit(tk.eos());
        return server::Finish::Stop;
      }
      return server::Finish::Error;
    };
    Resp r_nonstream = http_req(port, "POST", "/v1/completions", R"({"prompt":["a","b","c"]})");
    CHECK_EQ(r_nonstream.status, 500);
    CHECK_EQ(calls, 2);

    calls = 0;
    Resp r_stream = http_req(port, "POST", "/v1/completions", R"({"prompt":["a","b","c"],"stream":true})");
    CHECK_EQ(r_stream.status, 200);
    CHECK_EQ(calls, 2);
    bool done = false;
    auto ev = parse_sse(r_stream.body, &done);
    CHECK(done);
    bool saw_error = false;
    for (const auto& e : ev) {
      if (e["error"].is_object()) saw_error = true;
    }
    CHECK(saw_error);
    be.set_reply_text("completed text");
  }

  srv.stop();

  // Bounded batch cap, context_length_exceeded, and prompt_byte_limit (413) validation before generation
  {
    MockBackend lbe(tk);
    lbe.set_reply_text("ok");
    lbe.ctx = 4;  // prompt_byte_limit() = 4 * 32 = 128 bytes
    server::ServerConfig lcfg;
    lcfg.host = "127.0.0.1";
    lcfg.port = 0;
    lcfg.max_completion_batch = 2;
    server::Server lsrv(tk, lbe, lcfg);
    CHECK(lsrv.start());
    int lport = lsrv.port();

    // Batch size above cap -> 400 before backend call
    CHECK_EQ(http_req(lport, "POST", "/v1/completions", R"({"prompt":["a","b","c"]})").status, 400);
    CHECK_EQ(http_req(lport, "POST", "/v1/completions", R"({"prompt":[[67],[68],[69]]})").status, 400);
    CHECK_EQ(lbe.call_count, 0);

    // Context length exceeded on second prompt -> 400 with context_length_exceeded before backend call
    {
      Resp r = http_req(lport, "POST", "/v1/completions", R"({"prompt":["a","abcd"]})");
      CHECK_EQ(r.status, 400);
      CHECK(r.body.find("context_length_exceeded") != std::string::npos);
      CHECK_EQ(lbe.call_count, 0);
    }
    {
      Resp r = http_req(lport, "POST", "/v1/completions", R"({"prompt":[[67],[67,68,69,70]]})");
      CHECK_EQ(r.status, 400);
      CHECK(r.body.find("context_length_exceeded") != std::string::npos);
      CHECK_EQ(lbe.call_count, 0);
    }

    // Oversized string prompt in batch exceeding prompt_byte_limit() -> 413 before backend call
    {
      std::string big(200, 'a');
      Resp r = http_req(lport, "POST", "/v1/completions", std::string(R"({"prompt":["ok",")") + big + R"("]})");
      CHECK_EQ(r.status, 413);
      CHECK_EQ(lbe.call_count, 0);
    }

    // Batch at exact cap and within context limit -> 200
    {
      Resp r = http_req(lport, "POST", "/v1/completions", R"({"prompt":["a","b"]})");
      CHECK_EQ(r.status, 200);
      CHECK_EQ(lbe.call_count, 2);
    }

    lsrv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 6: Non-GPU multimodal guard paths
// ---------------------------------------------------------------------------------------------------------------
void test_multimodal_guards(const tok::Tokenizer& tk) {
  // 1. Default Backend::prepare_images() over HTTP (non-empty image_blocks -> 400)
  {
    MockBackend be(tk);
    be.set_reply_text("should not run");
    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    server::Server srv(tk, be, cfg);
    CHECK(srv.start());

    std::string img_req =
        R"({"messages":[{"role":"user","content":[)"
        R"({"type":"text","text":"describe"},)"
        R"({"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}})"
        R"(]}]})";
    Resp r = http_req(srv.port(), "POST", "/v1/chat/completions", img_req);
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("mmproj") != std::string::npos);
    CHECK_EQ(be.call_count, 0);

    // Direct call to default Backend::prepare_images with empty image_blocks succeeds
    std::vector<int32_t> raw = {0, 10, 11}, expanded;
    std::vector<server::ImageAttachment> atts;
    std::string err;
    int status = 0;
    CHECK(be.prepare_images({}, raw, expanded, atts, &err, &status));
    CHECK(expanded == raw);
    CHECK(atts.empty());

    srv.stop();
  }

  // 2. slice_image_attachments() bounds checks & valid partial slicing
  {
    std::vector<ds41::VlSpan> spans;
    std::string err;
    std::vector<float> buf1(16, 1.0f);  // 4 tokens * dim 4
    std::vector<float> buf2(12, 2.0f);  // 3 tokens * dim 4

    // Empty images
    CHECK(server::slice_image_attachments({}, 0, 10, 4, spans, &err));
    CHECK(spans.empty());
    CHECK(server::slice_image_attachments({}, 0, 0, 4, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, -1, 4, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, 0, 0, spans, &err));
    CHECK(!server::slice_image_attachments({}, 0, 10, 0, spans, &err));

    server::ImageAttachment valid1;
    valid1.start = 2;
    valid1.n_tokens = 4;
    valid1.embeds = buf1.data();
    valid1.embeds_len = buf1.size();

    // Non-positive model_dim / seg_len / negative seg_off with non-empty images
    CHECK(!server::slice_image_attachments({valid1}, 0, 10, 0, spans, &err));
    CHECK(!server::slice_image_attachments({valid1}, 0, 10, -4, spans, &err));
    CHECK(!server::slice_image_attachments({valid1}, 0, -1, 4, spans, &err));
    CHECK(server::slice_image_attachments({valid1}, 0, 0, 4, spans, &err));
    CHECK(spans.empty());
    err.clear();
    CHECK(!server::slice_image_attachments({valid1}, -1, 10, 4, spans, &err));
    CHECK(!err.empty());

    // Negative cur.start
    {
      auto bad = valid1;
      bad.start = -1;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Non-positive cur.n_tokens
    {
      auto bad = valid1;
      bad.n_tokens = 0;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
      bad.n_tokens = -2;
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
    }

    // Null embeds pointer
    {
      auto bad = valid1;
      bad.embeds = nullptr;
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Short embeds_len (< n_tokens * model_dim)
    {
      auto bad = valid1;
      bad.embeds_len = 15;  // needs 4 * 4 = 16
      err.clear();
      CHECK(!server::slice_image_attachments({bad}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Overlapping spans: [2, 6) and [5, 8)
    {
      server::ImageAttachment overlap;
      overlap.start = 5;
      overlap.n_tokens = 3;
      overlap.embeds = buf2.data();
      overlap.embeds_len = buf2.size();
      err.clear();
      CHECK(!server::slice_image_attachments({valid1, overlap}, 0, 10, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Unsorted spans: [8, 11) followed by [2, 6)
    {
      server::ImageAttachment second;
      second.start = 8;
      second.n_tokens = 3;
      second.embeds = buf2.data();
      second.embeds_len = buf2.size();
      err.clear();
      CHECK(!server::slice_image_attachments({second, valid1}, 0, 12, 4, spans, &err));
      CHECK(!err.empty());
    }

    // Valid partial multi-span slice: [2, 6) and [8, 11) sliced by seg [4, 10)
    {
      server::ImageAttachment valid2;
      valid2.start = 8;
      valid2.n_tokens = 3;
      valid2.embeds = buf2.data();
      valid2.embeds_len = buf2.size();
      err.clear();
      CHECK(server::slice_image_attachments({valid1, valid2}, 4, 6, 4, spans, &err));
      CHECK(err.empty());
      CHECK_EQ(spans.size(), (size_t)2);
      CHECK_EQ(spans[0].start, 0);
      CHECK_EQ(spans[0].len, 2);
      CHECK_EQ(spans[0].embeds, buf1.data() + 2 * 4);
      CHECK_EQ(spans[0].embeds_len, (size_t)8);
      CHECK_EQ(spans[1].start, 4);
      CHECK_EQ(spans[1].len, 2);
      CHECK_EQ(spans[1].embeds, buf2.data());
      CHECK_EQ(spans[1].embeds_len, (size_t)12);
    }
  }
}

void test_absolute_form_targets(const tok::Tokenizer& tk) {
  MockBackend be(tk, "abs-model");
  be.set_reply_text("hello from proxy");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.ui_path = "";
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  int port = srv.port();
  CHECK(port > 0);
  const std::string authority = "127.0.0.1:" + std::to_string(port);

  // Absolute-form /health -> 200
  {
    Resp r = http_req(port, "GET", "http://" + authority + "/health");
    CHECK_EQ(r.status, 200);
    CHECK_EQ(json::parse_or_null(r.body)["status"].str(), std::string("ok"));
  }

  // Absolute-form /v1/models?foo=bar (https scheme) -> 200
  {
    Resp r = http_req(port, "GET", "https://" + authority + "/v1/models?foo=bar");
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK_EQ(j["object"].str(), std::string("list"));
    CHECK(j["data"].is_array() && j["data"].size() == 1);
    CHECK_EQ(j["data"][0]["id"].str(), std::string("abs-model"));
  }

  // Absolute-form /v1/chat/completions (mixed-case scheme) -> 200
  {
    std::string body = make_chat_req("hi").dump();
    Resp r = http_req(port, "POST", "HTTP://" + authority + "/v1/chat/completions", body);
    CHECK_EQ(r.status, 200);
    json::Value j = json::parse_or_null(r.body);
    CHECK(j["choices"].is_array() && j["choices"].size() == 1);
    CHECK_EQ(j["choices"][0]["message"]["content"].str(), std::string("hello from proxy"));
  }

  // Malformed absolute-form targets (including userinfo, bad port, malformed IPv6) -> 400
  const std::vector<std::string> bad_targets = {
      "http:///health",
      "http://",
      "ftp://" + authority + "/health",
      "http:/health",
      "http://user@" + authority + "/health",
      "http://127.0.0.1:99999/health",
      "http://127.0.0.1:badport/health",
      "http://[::1/health",
      "http://[invalid]/health",
  };
  for (const auto& target : bad_targets) {
    Resp r = http_req(port, "GET", target);
    CHECK_EQ(r.status, 400);
    CHECK(r.body.find("invalid request target") != std::string::npos);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 7: HTTP/1.0 unchunked SSE vs HTTP/1.1 chunked SSE framing
// ---------------------------------------------------------------------------------------------------------------
void test_http10_and_http11_sse_framing(const tok::Tokenizer& tk) {
  auto send_raw_until_eof = [](int port, const std::string& raw_req,
                               std::string& out_headers, std::string& out_raw_body, bool& eof_reached) {
    out_headers.clear();
    out_raw_body.clear();
    eof_reached = false;
    int fd = connect_to(port);
    if (fd < 0) return false;
    timeval tv{};
    tv.tv_sec = 5;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (!server::send_all(fd, raw_req.data(), raw_req.size())) {
      ::close(fd);
      return false;
    }
    std::string wire;
    char tmp[4096];
    while (true) {
      ssize_t k;
      do { k = ::recv(fd, tmp, sizeof tmp, 0); } while (k < 0 && errno == EINTR);
      if (k == 0) { eof_reached = true; break; }
      if (k < 0) break;
      wire.append(tmp, (size_t)k);
    }
    ::close(fd);
    size_t he = wire.find("\r\n\r\n");
    if (he == std::string::npos) return false;
    out_headers = wire.substr(0, he);
    out_raw_body = wire.substr(he + 4);
    return true;
  };

  auto check_unchunked_sse_body = [](const std::string& raw_body, bool allow_keepalive) {
    CHECK(!raw_body.empty());
    CHECK(raw_body.find("\r\n") == std::string::npos);
    CHECK(raw_body.find("0\r\n\r\n") == std::string::npos);
    const std::string done_tail = "data: [DONE]\n\n";
    CHECK(raw_body.size() >= done_tail.size() &&
          raw_body.compare(raw_body.size() - done_tail.size(), done_tail.size(), done_tail) == 0);
    size_t pos = 0;
    while (pos < raw_body.size()) {
      size_t end = raw_body.find("\n\n", pos);
      CHECK(end != std::string::npos);
      if (end == std::string::npos) break;
      std::string frame = raw_body.substr(pos, end - pos);
      bool ok_frame = (frame.rfind("data: ", 0) == 0) || (allow_keepalive && frame == ": keepalive");
      CHECK(ok_frame);
      pos = end + 2;
    }
  };

  MockBackend be(tk);
  be.set_reply_text("hello world");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());
  int port = srv.port();

  const std::string chat_body = make_chat_req("hi", "chat", true).dump();
  const std::string cmpl_body = R"({"prompt":"hi","stream":true})";

  // 1. HTTP/1.0 SSE on /v1/chat/completions and /v1/completions (with and without Connection: keep-alive)
  for (bool is_chat : {true, false}) {
    const std::string path = is_chat ? "/v1/chat/completions" : "/v1/completions";
    const std::string& body = is_chat ? chat_body : cmpl_body;
    for (const char* conn_hdr : {"", "Connection: keep-alive\r\n"}) {
      std::string raw_req = "POST " + path + " HTTP/1.0\r\nHost: 127.0.0.1\r\n" + std::string(conn_hdr) +
                            "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                            "\r\n\r\n" + body;
      std::string hdrs, raw_body;
      bool eof = false;
      CHECK(send_raw_until_eof(port, raw_req, hdrs, raw_body, eof));
      CHECK(eof);
      CHECK(hdrs.rfind("HTTP/1.0 200 OK\r\n", 0) == 0);
      std::string lh = lower_copy(hdrs);
      CHECK(lh.find("content-type: text/event-stream") != std::string::npos);
      CHECK(lh.find("transfer-encoding") == std::string::npos);
      CHECK(lh.find("connection: close") != std::string::npos);
      check_unchunked_sse_body(raw_body, false);

      bool done = false;
      auto ev = parse_sse(raw_body, &done);
      CHECK(done);
      std::string text, fin;
      for (const auto& e : ev) {
        if (e["choices"].size() == 0) continue;
        if (is_chat) text += e["choices"][0]["delta"]["content"].as_string();
        else text += e["choices"][0]["text"].as_string();
        if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
      }
      CHECK_EQ(text, std::string("hello world"));
      CHECK_EQ(fin, std::string("stop"));
    }
  }

  // 2. HTTP/1.0 SSE with Finish::Error mid-stream and Connection: keep-alive still closes cleanly at EOF
  be.set_reply_text("partial", server::Finish::Error, /*append_eos=*/false);
  for (bool is_chat : {true, false}) {
    const std::string path = is_chat ? "/v1/chat/completions" : "/v1/completions";
    const std::string& body = is_chat ? chat_body : cmpl_body;
    std::string raw_req = "POST " + path +
                          " HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string hdrs, raw_body;
    bool eof = false;
    CHECK(send_raw_until_eof(port, raw_req, hdrs, raw_body, eof));
    CHECK(eof);
    CHECK(hdrs.rfind("HTTP/1.0 200 OK\r\n", 0) == 0);
    std::string lh = lower_copy(hdrs);
    CHECK(lh.find("transfer-encoding") == std::string::npos);
    CHECK(lh.find("connection: close") != std::string::npos);
    check_unchunked_sse_body(raw_body, false);
    bool done = false;
    auto ev = parse_sse(raw_body, &done);
    CHECK(done && !ev.empty());
    CHECK_EQ(ev.back()["error"]["type"].as_string(), std::string("server_error"));
  }

  // 3. HTTP/1.1 SSE keeps chunked transfer encoding and supports keep-alive reuse on both endpoints
  be.set_reply_text("hello world");
  for (bool is_chat : {true, false}) {
    const std::string path = is_chat ? "/v1/chat/completions" : "/v1/completions";
    const std::string& body = is_chat ? chat_body : cmpl_body;

    // Raw wire verification with Connection: close
    std::string raw_req = "POST " + path +
                          " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
    std::string hdrs, raw_body;
    bool eof = false;
    CHECK(send_raw_until_eof(port, raw_req, hdrs, raw_body, eof));
    CHECK(eof);
    CHECK(hdrs.rfind("HTTP/1.1 200 OK\r\n", 0) == 0);
    std::string lh = lower_copy(hdrs);
    CHECK(lh.find("transfer-encoding: chunked") != std::string::npos);
    CHECK(lh.find("connection: close") != std::string::npos);
    CHECK(raw_body.find("\r\ndata: ") != std::string::npos);
    const std::string term = "0\r\n\r\n";
    CHECK(raw_body.size() >= term.size() &&
          raw_body.compare(raw_body.size() - term.size(), term.size(), term) == 0);

    // Keep-alive reuse: HTTP/1.1 chunked SSE stream followed by GET /health on the same socket
    int fd = connect_to(port);
    CHECK(fd >= 0);
    std::string ka_req = "POST " + path +
                         " HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                         "Content-Type: application/json\r\nContent-Length: " +
                         std::to_string(body.size()) + "\r\n\r\n" + body +
                         "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    CHECK(server::send_all(fd, ka_req.data(), ka_req.size()));
    std::string buf;
    Resp r1, r2;
    CHECK(read_resp(fd, buf, r1));
    CHECK_EQ(r1.status, 200);
    CHECK(lower_copy(r1.headers).find("transfer-encoding: chunked") != std::string::npos);
    CHECK(lower_copy(r1.headers).find("connection: keep-alive") != std::string::npos);
    bool done = false;
    auto ev = parse_sse(r1.body, &done);
    CHECK(done && !ev.empty());
    CHECK(read_resp(fd, buf, r2));
    CHECK_EQ(r2.status, 200);
    ::close(fd);
  }

  srv.stop();

  // 4. HTTP/1.0 SSE keepalive heartbeat comments are also emitted unchunked
  {
    MockBackend kbe(tk);
    kbe.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                         const std::function<bool(int32_t)>& emit) {
      std::this_thread::sleep_for(std::chrono::milliseconds(160));
      emit(tk.eos());
      return server::Finish::Stop;
    };
    server::ServerConfig kcfg;
    kcfg.host = "127.0.0.1";
    kcfg.port = 0;
    kcfg.sse_keepalive_ms = 50;
    server::Server ksrv(tk, kbe, kcfg);
    CHECK(ksrv.start());
    std::string raw_req = "POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\n"
                          "Content-Type: application/json\r\nContent-Length: " +
                          std::to_string(chat_body.size()) + "\r\n\r\n" + chat_body;
    std::string hdrs, raw_body;
    bool eof = false;
    CHECK(send_raw_until_eof(ksrv.port(), raw_req, hdrs, raw_body, eof));
    CHECK(eof);
    CHECK(hdrs.rfind("HTTP/1.0 200 OK\r\n", 0) == 0);
    CHECK(lower_copy(hdrs).find("transfer-encoding") == std::string::npos);
    CHECK(raw_body.find(": keepalive\n\n") != std::string::npos);
    check_unchunked_sse_body(raw_body, true);
    ksrv.stop();
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Area 8: HTTP JSON parse caps (/v1/chat/completions, /tokenize, /v1/completions)
// ---------------------------------------------------------------------------------------------------------------
void test_json_parse_caps(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.ctx = 131072;
  be.set_reply_text("ok");

  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());

  auto make_int_array = [](size_t n) {
    std::string s;
    s.reserve(n * 2 + 2);
    s += '[';
    for (size_t i = 0; i < n; i++) {
      if (i) s += ',';
      s += '2';
    }
    s += ']';
    return s;
  };
  auto make_many_keys = [](size_t n, const std::string& extra_fields) {
    std::string s = "{";
    if (!extra_fields.empty()) {
      s += extra_fields;
      s += ',';
    }
    for (size_t i = 0; i < n; i++) {
      if (i) s += ',';
      s += "\"k" + std::to_string(i) + "\":0";
    }
    s += '}';
    return s;
  };

  // /v1/chat/completions: reject > 65536 nodes and > 4096 keys with 400 before backend generation
  {
    std::string too_many_nodes =
        std::string(R"({"messages":[{"role":"user","content":"hi"}],"extra":)") + make_int_array(65537) + "}";
    Resp r1 = http_req(srv.port(), "POST", "/v1/chat/completions", too_many_nodes);
    CHECK_EQ(r1.status, 400);
    CHECK_EQ(be.call_count, 0);

    std::string too_many_keys = make_many_keys(4097, R"("messages":[{"role":"user","content":"hi"}])");
    Resp r2 = http_req(srv.port(), "POST", "/v1/chat/completions", too_many_keys);
    CHECK_EQ(r2.status, 400);
    CHECK_EQ(be.call_count, 0);

    Resp r_ok = http_req(srv.port(), "POST", "/v1/chat/completions",
                         R"({"messages":[{"role":"user","content":"hi"}]})");
    CHECK_EQ(r_ok.status, 200);
    CHECK_EQ(be.call_count, 1);
  }

  // /tokenize: reject > 65536 nodes and > 4096 keys with 400, accept valid payload with 200
  {
    std::string too_many_nodes =
        std::string(R"({"content":"hi","extra":)") + make_int_array(65537) + "}";
    Resp r1 = http_req(srv.port(), "POST", "/tokenize", too_many_nodes);
    CHECK_EQ(r1.status, 400);
    CHECK_EQ(be.call_count, 1);

    std::string too_many_keys = make_many_keys(4097, R"("content":"hi")");
    Resp r2 = http_req(srv.port(), "POST", "/tokenize", too_many_keys);
    CHECK_EQ(r2.status, 400);
    CHECK_EQ(be.call_count, 1);

    Resp r_ok = http_req(srv.port(), "POST", "/tokenize", R"({"content":"hello"})");
    CHECK_EQ(r_ok.status, 200);
    CHECK_EQ(be.call_count, 1);
  }

  // /v1/completions: reject > 4096 keys and > scaled max_nodes (ctx=131072 -> budget 135168) with 400,
  // while allowing legitimate token-ID prompt arrays > 65536 elements.
  {
    std::string too_many_keys = make_many_keys(4097, R"("prompt":"hi")");
    Resp r1 = http_req(srv.port(), "POST", "/v1/completions", too_many_keys);
    CHECK_EQ(r1.status, 400);
    CHECK_EQ(be.call_count, 1);

    std::string too_many_nodes = std::string(R"({"prompt":)") + make_int_array(136000) + "}";
    Resp r2 = http_req(srv.port(), "POST", "/v1/completions", too_many_nodes);
    CHECK_EQ(r2.status, 400);
    CHECK_EQ(be.call_count, 1);

    std::string valid_tokens = std::string(R"({"prompt":)") + make_int_array(70000) + R"(,"max_tokens":4})";
    Resp r_toks = http_req(srv.port(), "POST", "/v1/completions", valid_tokens);
    CHECK_EQ(r_toks.status, 200);
    CHECK_EQ(be.call_count, 2);
    CHECK_EQ(be.last_prompt.size(), (size_t)70000);

    Resp r_ok = http_req(srv.port(), "POST", "/v1/completions", R"({"prompt":"hello","max_tokens":4})");
    CHECK_EQ(r_ok.status, 200);
    CHECK_EQ(be.call_count, 3);
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Suite 10: Streaming thinking mode with a vocabulary lacking </think> (find_token(kThinkEnd) == -1)
// ---------------------------------------------------------------------------------------------------------------
void test_thinking_without_think_end_vocab() {
  auto tk = make_synth_tokenizer(/*include_think_end=*/false);
  CHECK_EQ(tk->find_token(chat::kThinkEnd), -1);

  MockBackend be(*tk);
  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.model_name = "mock-no-think-end";
  server::Server srv(*tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  // Streaming + non-streaming parity for plain answer + repeated leading <think>
  {
    std::vector<int32_t> toks = tk->encode("<think>no-vocab reasoning</think>no-vocab answer", false, false);
    toks.push_back(tk->eos());
    be.set_reply_tokens(toks);

    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("solve", "thinking", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string reasoning, content, fin;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      reasoning += d["reasoning_content"].as_string();
      content += d["content"].as_string();
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(reasoning, std::string("no-vocab reasoning"));
    CHECK_EQ(content, std::string("no-vocab answer"));
    CHECK_EQ(fin, std::string("stop"));

    Resp rn = http_req(port, "POST", "/v1/chat/completions", make_chat_req("solve", "thinking", false).dump());
    CHECK_EQ(rn.status, 200);
    json::Value jn = json::parse_or_null(rn.body);
    CHECK_EQ(jn["choices"][0]["message"]["reasoning_content"].str(), std::string("no-vocab reasoning"));
    CHECK_EQ(jn["choices"][0]["message"]["content"].str(), std::string("no-vocab answer"));
    CHECK_EQ(jn["choices"][0]["finish_reason"].str(), std::string("stop"));
  }

  // Streaming + non-streaming parity for DSML tool calls when </think> is absent from vocabulary
  {
    const std::string reply =
        "need weather</think>Calling tool...\n\n<｜DSML｜ calls>\n"
        "<｜DSML｜ invoke name=\"get_weather\">\n"
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>";
    std::vector<int32_t> toks = tk->encode(reply, false, false);
    toks.push_back(tk->eos());
    be.set_reply_tokens(toks);

    Resp r = http_req(port, "POST", "/v1/chat/completions", make_chat_req("weather?", "thinking", true).dump());
    CHECK_EQ(r.status, 200);
    bool done = false;
    auto ev = parse_sse(r.body, &done);
    CHECK(done);
    std::string reasoning, content, fin;
    json::Value tc_delta;
    for (const auto& e : ev) {
      if (e["choices"].size() == 0) continue;
      const json::Value& d = e["choices"][0]["delta"];
      reasoning += d["reasoning_content"].as_string();
      content += d["content"].as_string();
      if (d["tool_calls"].is_array()) tc_delta = d["tool_calls"];
      if (e["choices"][0]["finish_reason"].is_string()) fin = e["choices"][0]["finish_reason"].str();
    }
    CHECK_EQ(reasoning, std::string("need weather"));
    CHECK_EQ(content, std::string("Calling tool..."));
    CHECK(tc_delta.is_array() && tc_delta.size() == 1);
    CHECK_EQ(tc_delta[0]["function"]["name"].str(), std::string("get_weather"));
    CHECK_EQ(fin, std::string("tool_calls"));
  }

  srv.stop();
}

// ---------------------------------------------------------------------------------------------------------------
// Area 9: Empty messages rejection on /v1/chat/completions and /v1/tokenize
// ---------------------------------------------------------------------------------------------------------------
void test_empty_messages_rejection(const tok::Tokenizer& tk) {
  MockBackend be(tk);
  be.ctx = 131072;
  be.set_reply_text("should never run");

  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start());

  auto check_400_invalid = [&](const Resp& r) {
    CHECK_EQ(r.status, 400);
    json::Value j;
    CHECK(json::parse(r.body, j));
    CHECK_EQ(j["error"]["type"].str(), std::string("invalid_request_error"));
    CHECK(!j["error"]["message"].str().empty());
  };

  // POST /v1/chat/completions with empty messages: non-streaming, streaming, tools, response_format
  check_400_invalid(http_req(srv.port(), "POST", "/v1/chat/completions", R"({"messages":[]})"));
  CHECK_EQ(be.call_count, 0);

  check_400_invalid(http_req(srv.port(), "POST", "/v1/chat/completions", R"({"messages":[],"stream":true})"));
  CHECK_EQ(be.call_count, 0);

  check_400_invalid(http_req(
      srv.port(), "POST", "/v1/chat/completions",
      R"({"messages":[],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]})"));
  CHECK_EQ(be.call_count, 0);

  check_400_invalid(http_req(
      srv.port(), "POST", "/v1/chat/completions",
      R"({"messages":[],"response_format":{"type":"json_object"}})"));
  CHECK_EQ(be.call_count, 0);

  // POST /v1/tokenize rejects {"messages": []} with 400, while {"content": ""} still returns 200 with count: 0
  check_400_invalid(http_req(srv.port(), "POST", "/v1/tokenize", R"({"messages":[]})"));
  CHECK_EQ(be.call_count, 0);

  {
    Resp r = http_req(srv.port(), "POST", "/v1/tokenize", R"({"content":""})");
    CHECK_EQ(r.status, 200);
    json::Value j;
    CHECK(json::parse(r.body, j));
    CHECK_EQ(j["count"].as_int(-1), 0LL);
    CHECK_EQ(be.call_count, 0);
  }

  srv.stop();
}


// ---------------------------------------------------------------------------------------------------------------
// Area 9: SSE shutdown termination emits structured server_shutdown error event before data: [DONE]\n\n
// ---------------------------------------------------------------------------------------------------------------
void test_sse_shutdown_error_event(const tok::Tokenizer& tk) {
  auto verify_shutdown_sse = [](const Resp& r) {
    CHECK_EQ(r.status, 200);
    const std::string done_marker = "data: [DONE]\n\n";
    size_t done_pos = r.body.find(done_marker);
    CHECK(done_pos != std::string::npos);

    // Parse all SSE JSON payloads before [DONE] and verify a structured server_shutdown error event was emitted.
    bool saw_shutdown_err = false;
    bool saw_stop_finish = false;
    size_t pos = 0;
    while (pos < done_pos) {
      size_t end = r.body.find("\n\n", pos);
      if (end == std::string::npos || end > done_pos) break;
      std::string ev = r.body.substr(pos, end - pos);
      pos = end + 2;
      if (ev.rfind("data: ", 0) != 0) continue;
      std::string payload = ev.substr(6);
      if (payload == "[DONE]") break;
      json::Value j = json::parse_or_null(payload);
      if (j.is_object() && j["error"].is_object()) {
        if (j["error"]["code"].str() == "server_shutdown" &&
            j["error"]["type"].str() == "server_error" &&
            !j["error"]["message"].str().empty()) {
          saw_shutdown_err = true;
        }
      }
      if (j.is_object() && j["choices"].is_array() && j["choices"].size() > 0 &&
          j["choices"][0]["finish_reason"].is_string() &&
          j["choices"][0]["finish_reason"].str() == "stop") {
        saw_stop_finish = true;
      }
    }
    CHECK(saw_shutdown_err);
    CHECK(!saw_stop_finish);
  };

  // Case 1: Active SSE stream aborted mid-generation + queued SSE stream aborted while waiting on gen_mu_.
  const std::vector<std::pair<std::string, std::string>> endpoints = {
      {"/v1/chat/completions",
       R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"thinking_mode":"chat","max_tokens":16})"},
      {"/v1/completions", R"({"prompt":"hi","stream":true,"max_tokens":16})"},
  };

  for (const auto& [path, body] : endpoints) {
    MockBackend be(tk, "shutdown-model");
    std::mutex mu;
    std::condition_variable cv;
    bool first_entered = false;
    bool release_first = false;
    const std::vector<int32_t> tok_hi = tk.encode("partial", true, false);

    be.custom_gen = [&](const std::vector<int32_t>&, const server::GenParams&,
                        const std::function<bool(int32_t)>& emit) -> server::Finish {
      // Emit one token so active stream has partial output, then pause until server shutdown begins.
      if (!tok_hi.empty()) {
        if (!emit(tok_hi[0])) return server::Finish::Cancelled;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        first_entered = true;
      }
      cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_first; });
      }
      // Next emit observes stopping_ and returns false -> Finish::Cancelled.
      for (size_t i = 1; i < tok_hi.size(); i++) {
        if (!emit(tok_hi[i])) return server::Finish::Cancelled;
      }
      return server::Finish::Stop;
    };

    server::ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.max_connections = 8;
    cfg.worker_threads = 4;
    cfg.ui_path = "";
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    int port = srv.port();

    Resp r_active;
    std::thread t_active([&] { r_active = http_req(port, "POST", path, body); });
    {
      std::unique_lock<std::mutex> lk(mu);
      CHECK(cv.wait_for(lk, std::chrono::seconds(5), [&] { return first_entered; }));
    }

    // Queue a second SSE request behind gen_mu_. Wait until its SSE response headers arrive; this proves the
    // request body was fully read and handle_chat() reached streaming setup before shutdown begins.
    int fd_queued = connect_to(port);
    CHECK(fd_queued >= 0);
    std::string queued_req =
        "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
        "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
    CHECK(server::send_all(fd_queued, queued_req.data(), queued_req.size()));
    std::string queued_buf;
    const auto headers_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (queued_buf.find("\r\n\r\n") == std::string::npos &&
           std::chrono::steady_clock::now() < headers_deadline) {
      struct pollfd pfd{};
      pfd.fd = fd_queued;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, 50) > 0) {
        char tmp[1024];
        ssize_t k = ::recv(fd_queued, tmp, sizeof tmp, 0);
        if (k <= 0) break;
        queued_buf.append(tmp, (size_t)k);
      }
    }
    CHECK(queued_buf.find("\r\n\r\n") != std::string::npos);

    // Trigger shutdown, wait until Server::stop() has actually set stopping_, then release the active stream.
    std::thread stopper([&] { srv.stop(); });
    const auto stopping_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!srv.is_stopping() && std::chrono::steady_clock::now() < stopping_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(srv.is_stopping());
    {
      std::lock_guard<std::mutex> lk(mu);
      release_first = true;
    }
    cv.notify_all();

    stopper.join();
    t_active.join();

    Resp r_queued;
    CHECK(read_resp(fd_queued, queued_buf, r_queued));
    ::close(fd_queued);

    CHECK_EQ(be.call_count, 1);
    verify_shutdown_sse(r_active);
    verify_shutdown_sse(r_queued);
  }
}


// ---------------------------------------------------------------------------------------------------------------
// Area 9b: Server::stop() stays bounded when an active non-SSE client stalls reading a large response
// ---------------------------------------------------------------------------------------------------------------
void test_stop_bounded_with_stalled_client(const tok::Tokenizer& tk) {
  MockBackend be(tk, "stall-model");
  be.ctx = 131072;
  be.set_reply_text("ok");

  server::ServerConfig cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.max_connections = 4;
  cfg.worker_threads = 2;
  cfg.write_timeout_ms = 2000;
  server::Server srv(tk, be, cfg);
  std::string err;
  CHECK(srv.start(&err));
  const int port = srv.port();

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  int rcvbuf = 4096;
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf, sizeof rcvbuf);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  CHECK(::connect(fd, (sockaddr*)&addr, sizeof addr) == 0);

  json::Value rq = json::Value::object();
  rq.set("content", json::Value(std::string(200000, 'a')));
  rq.set("tokens", json::Value(true));
  const std::string body = rq.dump();
  const std::string req =
      "POST /v1/tokenize HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
      "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  CHECK(server::send_all(fd, req.data(), req.size(), 5000));

  // Wait until the server has begun writing the multi-megabyte response; then stop without reading it.
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  CHECK(::poll(&pfd, 1, 5000) > 0);

  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  const auto t0 = std::chrono::steady_clock::now();
  std::thread stopper([&] {
    srv.stop();
    {
      std::lock_guard<std::mutex> lk(mu);
      done = true;
    }
    cv.notify_all();
  });
  bool finished = false;
  {
    std::unique_lock<std::mutex> lk(mu);
    finished = cv.wait_for(lk, std::chrono::milliseconds(1500), [&] { return done; });
  }
  const double stop_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  CHECK(finished);
  CHECK(stop_ms < 1000.0);
  stopper.join();
  ::close(fd);
}

}  // namespace

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  auto tk = make_synth_tokenizer();
  test_read_request_and_keepalive(*tk);
  test_routes_and_verbs(*tk);
  test_absolute_form_targets(*tk);
  test_parse_params_and_stop(*tk);
  test_chat_streaming_and_protocol(*tk);
  test_completions_validation(*tk);
  test_multimodal_guards(*tk);
  test_http10_and_http11_sse_framing(*tk);
  test_json_parse_caps(*tk);
  test_sse_shutdown_error_event(*tk);
  test_stop_bounded_with_stalled_client(*tk);
  test_thinking_without_think_end_vocab();
  test_empty_messages_rejection(*tk);
  fprintf(stderr, "test_http_e2e: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
