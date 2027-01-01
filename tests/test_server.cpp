// Model-free HTTP server concurrency tests:
// - concurrent GET /v1/stats polling while generate() mutates sequence history
// - per-request timings isolation when a second request is queued on gen_mu_
// - per-request tool-call ID isolation (call_<req_id>_<idx>) for streaming and non-streaming chat
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

static int g_fail = 0, g_pass = 0;
#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }    \
  } while (0)
#define CHECK_EQ(a, b)                                                                            \
  do {                                                                                            \
    auto _a = (a); auto _b = (b);                                                                 \
    if (_a == _b) g_pass++;                                                                       \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); }     \
  } while (0)

// Build a minimal in-memory GPT-2 byte-level BPE tokenizer with DeepSeek special tokens (no GGUF needed).
static bool make_in_memory_tokenizer(tok::Tokenizer& tk, std::string* err) {
  tok::VocabData v;
  v.model = "gpt2";
  v.pre = "joyai-llm";

  int extra = 0;
  for (int b = 0; b < 256; b++) {
    bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    uint32_t cp = direct ? (uint32_t)b : (uint32_t)(256 + extra++);
    std::string s;
    if (cp < 0x80) {
      s.push_back((char)cp);
    } else {
      s.push_back((char)(0xC0 | (cp >> 6)));
      s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    v.tokens.push_back(std::move(s));
    v.types.push_back(tok::kTokNormal);
  }

  auto add_special = [&](const char* text, tok::TokenType ty) -> int32_t {
    int32_t id = (int32_t)v.tokens.size();
    v.tokens.emplace_back(text);
    v.types.push_back(ty);
    return id;
  };

  v.bos = add_special(chat::kBos, tok::kTokControl);
  v.eos = add_special(chat::kEos, tok::kTokControl);
  add_special("<｜System｜>", tok::kTokControl);
  add_special("<｜User｜>", tok::kTokControl);
  add_special("<｜Assistant｜>", tok::kTokControl);
  add_special(chat::kThinkStart, tok::kTokUserDefined);
  add_special(chat::kThinkEnd, tok::kTokUserDefined);
  add_special(chat::kDsml, tok::kTokUserDefined);

  return tk.init(std::move(v), err);
}

// ---------------------------------------------------------------------------------------------------------------
// Minimal HTTP client helpers
// ---------------------------------------------------------------------------------------------------------------

struct Resp {
  int status = 0;
  std::string headers, body;
};

static int connect_to(int port) {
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

static bool recv_more(int fd, std::string& buf) {
  char tmp[8192];
  ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
  if (k <= 0) return false;
  buf.append(tmp, (size_t)k);
  return true;
}

static bool read_resp_from_buf(int fd, std::string& buf, Resp& r) {
  size_t he;
  while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
    if (!recv_more(fd, buf)) return false;
  }
  r.headers = buf.substr(0, he);
  r.status = atoi(r.headers.c_str() + 9);
  buf.erase(0, he + 4);
  std::string lh = r.headers;
  for (char& c : lh) c = (char)tolower((unsigned char)c);
  if (lh.find("transfer-encoding: chunked") != std::string::npos) {
    r.body.clear();
    while (true) {
      size_t le;
      while ((le = buf.find("\r\n")) == std::string::npos) {
        if (!recv_more(fd, buf)) return false;
      }
      size_t n = strtoul(buf.c_str(), nullptr, 16);
      while (buf.size() < le + 2 + n + 2) {
        if (!recv_more(fd, buf)) return false;
      }
      r.body += buf.substr(le + 2, n);
      buf.erase(0, le + 2 + n + 2);
      if (n == 0) return true;
    }
  }
  size_t cl = 0;
  size_t p = lh.find("content-length:");
  if (p != std::string::npos) cl = strtoul(lh.c_str() + p + 15, nullptr, 10);
  while (buf.size() < cl) {
    if (!recv_more(fd, buf)) return false;
  }
  r.body = buf.substr(0, cl);
  buf.erase(0, cl);
  return true;
}

static bool send_http_request(int fd, const std::string& method, const std::string& path,
                              const std::string& body = "") {
  std::string req = method + " " + path +
                    " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n"
                    "Content-Length: " +
                    std::to_string(body.size()) + "\r\n\r\n" + body;
  return server::send_all(fd, req.data(), req.size());
}

static Resp http(int port, const std::string& method, const std::string& path, const std::string& body = "") {
  Resp r;
  int fd = connect_to(port);
  if (fd < 0) return r;
  if (!send_http_request(fd, method, path, body)) {
    ::close(fd);
    return r;
  }
  std::string buf;
  read_resp_from_buf(fd, buf, r);
  ::close(fd);
  return r;
}

static std::vector<json::Value> sse_events(const std::string& body, bool* done) {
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

// ---------------------------------------------------------------------------------------------------------------
// Controlled concurrency backend mirroring ModelBackend's synchronization model
// ---------------------------------------------------------------------------------------------------------------

struct ControlledBackend : public server::Backend {
  explicit ControlledBackend(const tok::Tokenizer& tk) : tok_(tk) {}

  std::string model_id() const override { return "test-sync-model"; }
  int max_context() const override { return 4096; }

  void configure_next(std::string reply_text, server::GenStats target_stats, bool pause_in_generate,
                      int extra_hist_steps = 0) {
    std::lock_guard<std::mutex> lk(cfg_mu_);
    plans_.push_back(Plan{std::move(reply_text), target_stats, pause_in_generate, extra_hist_steps});
  }

  void wait_until_in_generate(int expected_calls) {
    std::unique_lock<std::mutex> lk(gate_mu_);
    gate_cv_.wait(lk, [&] { return started_calls_ >= expected_calls; });
  }

  void release_generate() {
    {
      std::lock_guard<std::mutex> lk(gate_mu_);
      release_gen_ = true;
    }
    gate_cv_.notify_all();
  }

  void reset_gate() {
    std::lock_guard<std::mutex> lk(gate_mu_);
    release_gen_ = false;
  }

  server::Finish generate(const std::vector<int32_t>& prompt, const server::GenParams& p,
                          const std::function<bool(int32_t)>& emit) override {
    Plan plan;
    {
      std::lock_guard<std::mutex> lk(cfg_mu_);
      if (!plans_.empty()) {
        plan = std::move(plans_.front());
        plans_.erase(plans_.begin());
      }
    }

    // Mirror ModelBackend::generate(): immediately reset last_ and set prompt_n under smu_.
    {
      std::lock_guard<std::mutex> lk(smu_);
      requests_++;
      phase_ = "prefill";
      last_ = server::GenStats{};
      last_.prompt_n = (int)prompt.size();
    }

    hist_.clear();
    context_used_.store(0, std::memory_order_relaxed);
    hist_ = prompt;
    context_used_.store(hist_.size(), std::memory_order_relaxed);

    {
      std::lock_guard<std::mutex> lk(smu_);
      phase_ = "decode";
    }

    {
      std::lock_guard<std::mutex> lk(gate_mu_);
      started_calls_++;
    }
    gate_cv_.notify_all();

    if (plan.pause_in_generate) {
      std::unique_lock<std::mutex> lk(gate_mu_);
      gate_cv_.wait(lk, [&] { return release_gen_; });
    }

    // Exercise hist_ reallocations while concurrent /v1/stats polls read context_used_.
    for (int i = 0; i < plan.extra_hist_steps; i++) {
      hist_.push_back((int32_t)(i % 128));
      context_used_.store(hist_.size(), std::memory_order_relaxed);
    }

    std::vector<int32_t> out = tok_.encode(plan.reply_text, true, false);
    out.push_back(tok_.eos());

    int emitted = 0;
    server::Finish fin = server::Finish::Stop;
    for (int32_t id : out) {
      if (p.max_tokens >= 0 && emitted >= p.max_tokens) {
        fin = server::Finish::Length;
        break;
      }
      if (!emit(id)) {
        fin = server::Finish::Cancelled;
        break;
      }
      emitted++;
      hist_.push_back(id);
      context_used_.store(hist_.size(), std::memory_order_relaxed);
      if (tok_.is_eog(id)) {
        fin = server::Finish::Stop;
        break;
      }
    }

    {
      std::lock_guard<std::mutex> lk(smu_);
      last_ = plan.stats;
      phase_ = "idle";
    }
    return fin;
  }

  server::GenStats last_stats() const override {
    std::lock_guard<std::mutex> lk(smu_);
    return last_;
  }

  std::string status_json() const override {
    std::lock_guard<std::mutex> lk(smu_);
    json::Value r = json::Value::object();
    r.set("model", json::Value(model_id()));
    r.set("phase", json::Value(phase_));
    r.set("context_used", json::Value((long long)context_used_.load(std::memory_order_relaxed)));
    r.set("context_max", json::Value((long long)max_context()));
    r.set("requests", json::Value(requests_));
    json::Value l = json::Value::object();
    l.set("prompt_n", json::Value((long long)last_.prompt_n));
    l.set("cache_n", json::Value((long long)last_.cached_n));
    l.set("prompt_ms", json::Value(last_.prompt_ms));
    l.set("predicted_n", json::Value((long long)last_.predicted_n));
    l.set("predicted_ms", json::Value(last_.predicted_ms));
    r.set("last", std::move(l));
    return r.dump();
  }

 private:
  struct Plan {
    std::string reply_text;
    server::GenStats stats;
    bool pause_in_generate = false;
    int extra_hist_steps = 0;
  };

  const tok::Tokenizer& tok_;
  std::vector<int32_t> hist_;
  std::atomic<size_t> context_used_{0};

  mutable std::mutex smu_;
  server::GenStats last_;
  std::string phase_ = "idle";
  long long requests_ = 0;

  std::mutex cfg_mu_;
  std::vector<Plan> plans_;

  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  int started_calls_ = 0;
  bool release_gen_ = false;
};

static std::string make_chat_body(const std::string& user_text, bool stream) {
  json::Value rq = json::Value::object();
  json::Value msgs = json::Value::array();
  json::Value um = json::Value::object();
  um.set("role", json::Value("user"));
  um.set("content", json::Value(user_text));
  msgs.push_back(std::move(um));
  rq.set("messages", std::move(msgs));
  rq.set("thinking_mode", json::Value("chat"));
  rq.set("stream", json::Value(stream));
  return rq.dump();
}

static std::string make_tool_reply() {
  return "Checking.\n\n<｜DSML｜ calls>\n"
         "<｜DSML｜ invoke name=\"get_weather\">\n"
         "<｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n"
         "</｜DSML｜ invoke>\n"
         "<｜DSML｜ invoke name=\"get_time\">\n"
         "<｜DSML｜ parameter name=\"tz\" string=\"true\">UTC</｜DSML｜ parameter>\n"
         "</｜DSML｜ invoke>\n"
         "</｜DSML｜ calls>";
}

static std::string extract_seq_num(const std::string& id, const std::string& prefix) {
  if (!id.starts_with(prefix)) return "";
  return id.substr(prefix.size());
}

// Launch a streaming chat request and wait until its initial SSE chunk arrives.
// Because handle_chat() sends SSE headers + the initial role chunk AFTER ++req_counter_ and BEFORE locking gen_mu_,
// receiving the first SSE event deterministically proves req_counter_ has advanced and the request is queued on gen_mu_.
static void start_overlapping_stream_chat(int port, const std::string& user_text, std::thread& out_thr,
                                          Resp& out_resp, std::mutex& ready_mu, std::condition_variable& ready_cv,
                                          bool& ready_flag) {
  out_thr = std::thread([port, user_text, &out_resp, &ready_mu, &ready_cv, &ready_flag] {
    int fd = connect_to(port);
    if (fd < 0) {
      {
        std::lock_guard<std::mutex> lk(ready_mu);
        ready_flag = true;
      }
      ready_cv.notify_all();
      return;
    }
    send_http_request(fd, "POST", "/v1/chat/completions", make_chat_body(user_text, true));
    std::string buf;
    // Wait until the initial SSE role event has been received (proves ++req_counter_ already ran).
    while (buf.find("data: ") == std::string::npos || buf.find("\n\n") == std::string::npos) {
      if (!recv_more(fd, buf)) break;
    }
    {
      std::lock_guard<std::mutex> lk(ready_mu);
      ready_flag = true;
    }
    ready_cv.notify_all();
    read_resp_from_buf(fd, buf, out_resp);
    ::close(fd);
  });
  std::unique_lock<std::mutex> lk(ready_mu);
  ready_cv.wait(lk, [&] { return ready_flag; });
}

// ---------------------------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------------------------

static void test_concurrent_stats_polling(int port, ControlledBackend& be) {
  server::GenStats s{12, 0, 15.0, 200, 40.0};
  be.reset_gate();
  be.configure_next("stats polling ok", s, /*pause_in_generate=*/false, /*extra_hist_steps=*/500);

  std::atomic<bool> stop_poll{false};
  std::atomic<int> poll_ok{0};
  std::atomic<int> poll_bad{0};

  std::vector<std::thread> pollers;
  for (int i = 0; i < 4; i++) {
    pollers.emplace_back([&] {
      while (!stop_poll.load(std::memory_order_relaxed)) {
        Resp r = http(port, "GET", "/v1/stats");
        json::Value j;
        if (r.status == 200 && json::parse(r.body, j) && j.is_object() && j["context_used"].is_number() &&
            j["context_used"].as_int() >= 0) {
          poll_ok.fetch_add(1, std::memory_order_relaxed);
        } else {
          poll_bad.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  // Run several generations while pollers hammer /v1/stats.
  for (int iter = 0; iter < 5; iter++) {
    if (iter > 0) be.configure_next("stats polling ok", s, false, 500);
    Resp r = http(port, "POST", "/v1/chat/completions", make_chat_body("poll test " + std::to_string(iter), false));
    CHECK_EQ(r.status, 200);
  }

  stop_poll.store(true, std::memory_order_relaxed);
  for (auto& t : pollers) t.join();

  CHECK(poll_ok.load() > 0);
  CHECK_EQ(poll_bad.load(), 0);
}

static void test_non_streaming_chat_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{111, 11, 12.5, 42, 84.0};
  server::GenStats stats_b{222, 22, 25.0, 7, 14.0};
  be.reset_gate();
  be.configure_next(make_tool_reply(), stats_a, /*pause_in_generate=*/true);
  be.configure_next(make_tool_reply(), stats_b, /*pause_in_generate=*/false);

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http(port, "POST", "/v1/chat/completions", make_chat_body("request A", false));
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "request B", thr_b, resp_b, rmu, rcv, rready);

  // Release A while B is guaranteed to have incremented req_counter_ and be waiting on gen_mu_.
  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  json::Value ja = json::parse_or_null(resp_a.body);
  std::string seq_a = extract_seq_num(ja["id"].as_string(), "chatcmpl-");
  CHECK(!seq_a.empty());

  // Tool-call IDs must match Request A's own sequence number, not Request B's.
  const json::Value& tcs_a = ja["choices"][0]["message"]["tool_calls"];
  CHECK_EQ(tcs_a.size(), (size_t)2);
  CHECK_EQ(tcs_a[0]["id"].as_string(), "call_" + seq_a + "_0");
  CHECK_EQ(tcs_a[1]["id"].as_string(), "call_" + seq_a + "_1");

  // Timings must match Request A's GenStats, not Request B's reset/overwritten GenStats.
  const json::Value& ta = ja["timings"];
  CHECK_EQ(ta["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(ta["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(ta["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(ta["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(ta["predicted_ms"].as_double() == stats_a.predicted_ms);

  // Verify Request B also got its own distinct sequence number, tool-call IDs, and timings.
  CHECK_EQ(resp_b.status, 200);
  bool done_b = false;
  auto ev_b = sse_events(resp_b.body, &done_b);
  CHECK(done_b);
  std::string seq_b;
  std::vector<std::string> tc_ids_b;
  json::Value timings_b;
  for (const auto& e : ev_b) {
    if (seq_b.empty()) seq_b = extract_seq_num(e["id"].as_string(), "chatcmpl-");
    const json::Value& dtc = e["choices"][0]["delta"]["tool_calls"];
    if (dtc.is_array()) {
      for (const auto& tc : dtc.arr()) tc_ids_b.push_back(tc["id"].as_string());
    }
    if (e.has("timings")) timings_b = e["timings"];
  }
  CHECK(!seq_b.empty());
  CHECK(seq_a != seq_b);
  CHECK_EQ(tc_ids_b.size(), (size_t)2);
  CHECK_EQ(tc_ids_b[0], "call_" + seq_b + "_0");
  CHECK_EQ(tc_ids_b[1], "call_" + seq_b + "_1");
  CHECK_EQ(timings_b["prompt_n"].as_int(), (long long)stats_b.prompt_n);
  CHECK_EQ(timings_b["predicted_n"].as_int(), (long long)stats_b.predicted_n);
}

static void test_streaming_chat_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{333, 33, 18.0, 55, 110.0};
  server::GenStats stats_b{444, 44, 30.0, 9, 18.0};
  be.reset_gate();
  be.configure_next(make_tool_reply(), stats_a, /*pause_in_generate=*/true);
  be.configure_next("plain reply B", stats_b, /*pause_in_generate=*/false);

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http(port, "POST", "/v1/chat/completions", make_chat_body("stream A", true));
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "stream B", thr_b, resp_b, rmu, rcv, rready);

  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  bool done_a = false;
  auto ev_a = sse_events(resp_a.body, &done_a);
  CHECK(done_a);
  std::string seq_a;
  std::vector<std::string> tc_ids_a;
  json::Value timings_a;
  for (const auto& e : ev_a) {
    if (seq_a.empty()) seq_a = extract_seq_num(e["id"].as_string(), "chatcmpl-");
    const json::Value& dtc = e["choices"][0]["delta"]["tool_calls"];
    if (dtc.is_array()) {
      for (const auto& tc : dtc.arr()) tc_ids_a.push_back(tc["id"].as_string());
    }
    if (e.has("timings")) timings_a = e["timings"];
  }
  CHECK(!seq_a.empty());
  CHECK_EQ(tc_ids_a.size(), (size_t)2);
  CHECK_EQ(tc_ids_a[0], "call_" + seq_a + "_0");
  CHECK_EQ(tc_ids_a[1], "call_" + seq_a + "_1");
  CHECK_EQ(timings_a["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(timings_a["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(timings_a["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(timings_a["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(timings_a["predicted_ms"].as_double() == stats_a.predicted_ms);
}

static void test_completion_timings_isolation(int port, ControlledBackend& be, int& call_count) {
  server::GenStats stats_a{555, 55, 22.0, 66, 132.0};
  server::GenStats stats_b{666, 66, 40.0, 5, 10.0};
  be.reset_gate();
  be.configure_next("completion output A", stats_a, /*pause_in_generate=*/true);
  be.configure_next("chat output B", stats_b, /*pause_in_generate=*/false);

  json::Value cr = json::Value::object();
  cr.set("prompt", json::Value("raw prompt A"));
  cr.set("stream", json::Value(false));
  const std::string cr_body = cr.dump();

  Resp resp_a;
  std::thread thr_a([&] {
    resp_a = http(port, "POST", "/v1/completions", cr_body);
  });

  call_count++;
  be.wait_until_in_generate(call_count);

  std::mutex rmu;
  std::condition_variable rcv;
  bool rready = false;
  Resp resp_b;
  std::thread thr_b;
  start_overlapping_stream_chat(port, "overlapping chat", thr_b, resp_b, rmu, rcv, rready);

  be.release_generate();
  call_count++;

  thr_a.join();
  thr_b.join();

  CHECK_EQ(resp_a.status, 200);
  json::Value ja = json::parse_or_null(resp_a.body);
  CHECK_EQ(ja["object"].as_string(), std::string("text_completion"));
  const json::Value& ta = ja["timings"];
  CHECK_EQ(ta["prompt_n"].as_int(), (long long)stats_a.prompt_n);
  CHECK_EQ(ta["cache_n"].as_int(), (long long)stats_a.cached_n);
  CHECK_EQ(ta["predicted_n"].as_int(), (long long)stats_a.predicted_n);
  CHECK(ta["prompt_ms"].as_double() == stats_a.prompt_ms);
  CHECK(ta["predicted_ms"].as_double() == stats_a.predicted_ms);
}

static bool is_valid_api_id(const std::string& id, const std::string& prefix) {
  if (id.size() <= prefix.size() || id.size() > 40) return false;
  if (!id.starts_with(prefix)) return false;
  for (char c : id) {
    bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

static bool is_lowercase_hex(const std::string& s) {
  if (s.empty()) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

static void test_restart_id_uniqueness(const tok::Tokenizer& tk) {
  struct RunIds {
    std::string chat_id;
    std::vector<std::string> chat_call_ids;
    std::string stream_chat_id;
    std::vector<std::string> stream_call_ids;
    std::string cmpl_id;
    std::string nonce;
  };

  auto run_instance = [&]() -> RunIds {
    RunIds out;
    ControlledBackend be(tk);
    server::ServerConfig cfg;
    cfg.port = 0;
    server::Server srv(tk, be, cfg);
    std::string err;
    CHECK(srv.start(&err));
    const int port = srv.port();
    CHECK(port > 0);

    server::GenStats s{10, 0, 1.0, 5, 2.0};
    be.configure_next(make_tool_reply(), s, false);
    be.configure_next(make_tool_reply(), s, false);
    be.configure_next("completion reply", s, false);

    // 1. Non-streaming chat with tool calls
    Resp r1 = http(port, "POST", "/v1/chat/completions", make_chat_body("restart non-stream", false));
    CHECK_EQ(r1.status, 200);
    json::Value j1 = json::parse_or_null(r1.body);
    out.chat_id = j1["id"].as_string();
    CHECK(is_valid_api_id(out.chat_id, "chatcmpl-"));
    std::string suffix1 = extract_seq_num(out.chat_id, "chatcmpl-");
    CHECK_EQ(suffix1.size(), (size_t)18);  // 16 hex + "_" + "1"
    out.nonce = suffix1.substr(0, 16);
    CHECK(is_lowercase_hex(out.nonce));
    CHECK_EQ(suffix1.substr(16), std::string("_1"));
    const json::Value& tcs1 = j1["choices"][0]["message"]["tool_calls"];
    CHECK_EQ(tcs1.size(), (size_t)2);
    for (size_t i = 0; i < tcs1.size(); i++) {
      std::string cid = tcs1[i]["id"].as_string();
      CHECK(is_valid_api_id(cid, "call_"));
      CHECK_EQ(cid, "call_" + suffix1 + "_" + std::to_string(i));
      out.chat_call_ids.push_back(std::move(cid));
    }

    // 2. Streaming chat with tool calls
    Resp r2 = http(port, "POST", "/v1/chat/completions", make_chat_body("restart stream", true));
    CHECK_EQ(r2.status, 200);
    bool done = false;
    auto ev2 = sse_events(r2.body, &done);
    CHECK(done);
    for (const auto& e : ev2) {
      std::string eid = e["id"].as_string();
      if (out.stream_chat_id.empty()) out.stream_chat_id = eid;
      else CHECK_EQ(eid, out.stream_chat_id);
      const json::Value& dtc = e["choices"][0]["delta"]["tool_calls"];
      if (dtc.is_array()) {
        for (const auto& tc : dtc.arr()) out.stream_call_ids.push_back(tc["id"].as_string());
      }
    }
    CHECK(is_valid_api_id(out.stream_chat_id, "chatcmpl-"));
    std::string suffix2 = extract_seq_num(out.stream_chat_id, "chatcmpl-");
    CHECK_EQ(suffix2, out.nonce + "_2");
    CHECK_EQ(out.stream_call_ids.size(), (size_t)2);
    for (size_t i = 0; i < out.stream_call_ids.size(); i++) {
      CHECK(is_valid_api_id(out.stream_call_ids[i], "call_"));
      CHECK_EQ(out.stream_call_ids[i], "call_" + suffix2 + "_" + std::to_string(i));
    }

    // 3. Text completion
    json::Value cr = json::Value::object();
    cr.set("prompt", json::Value("restart completion"));
    cr.set("stream", json::Value(false));
    Resp r3 = http(port, "POST", "/v1/completions", cr.dump());
    CHECK_EQ(r3.status, 200);
    json::Value j3 = json::parse_or_null(r3.body);
    out.cmpl_id = j3["id"].as_string();
    CHECK(is_valid_api_id(out.cmpl_id, "cmpl-"));
    CHECK_EQ(extract_seq_num(out.cmpl_id, "cmpl-"), out.nonce + "_3");

    srv.stop();
    return out;
  };

  RunIds run1 = run_instance();
  RunIds run2 = run_instance();

  CHECK(run1.nonce != run2.nonce);

  std::unordered_set<std::string> seen;
  auto record = [&](const std::string& id) {
    CHECK(seen.insert(id).second);
  };
  record(run1.chat_id);
  record(run1.stream_chat_id);
  record(run1.cmpl_id);
  for (const auto& cid : run1.chat_call_ids) record(cid);
  for (const auto& cid : run1.stream_call_ids) record(cid);

  record(run2.chat_id);
  record(run2.stream_chat_id);
  record(run2.cmpl_id);
  for (const auto& cid : run2.chat_call_ids) record(cid);
  for (const auto& cid : run2.stream_call_ids) record(cid);

  CHECK_EQ(seen.size(), (size_t)14);
}

int main() {
  tok::Tokenizer tk;
  std::string err;
  CHECK(make_in_memory_tokenizer(tk, &err));
  if (!err.empty()) {
    fprintf(stderr, "tokenizer init error: %s\n", err.c_str());
    return 1;
  }

  ControlledBackend be(tk);
  server::ServerConfig cfg;
  cfg.port = 0;
  server::Server srv(tk, be, cfg);
  CHECK(srv.start(&err));
  const int port = srv.port();
  CHECK(port > 0);

  test_concurrent_stats_polling(port, be);
  int call_count = 5;  // 5 generations ran inside test_concurrent_stats_polling
  test_non_streaming_chat_isolation(port, be, call_count);
  test_streaming_chat_isolation(port, be, call_count);
  test_completion_timings_isolation(port, be, call_count);

  srv.stop();
  test_restart_id_uniqueness(tk);
  fprintf(stderr, "test_server: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
