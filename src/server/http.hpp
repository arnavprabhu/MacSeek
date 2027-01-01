#pragma once
// Minimal dependency-free OpenAI-compatible HTTP/1.1 server (skeleton).
//
//   GET  /v1/models             -> {"object":"list","data":[{"id":<model>,...}]}
//   GET  /health                -> {"status":"ok"}
//   POST /v1/tokenize           -> {"count":N,"context_max":M,"remaining":R,"tokens"?:[...]}
//   POST /v1/chat/completions   -> chat.completion | SSE chat.completion.chunk stream ("stream": true)
//   POST /v1/completions        -> text_completion | SSE stream
//
// Generation is delegated to a Backend (integration implements it on top of the model; EchoBackend is a dummy
// used by tests and `macseek serve --echo`). The server owns prompt formatting (ms::chat), tokenization,
// incremental detokenization (UTF-8 safe), stop strings, EOG handling and reply parsing (reasoning / tool calls).
// One generation at a time (the backend is guarded by a mutex); connections are served by a bounded fixed
// worker pool (worker_threads / max_connections, returning HTTP 503 when full) with HTTP/1.1 keep-alive and
// bounded async SseWriter chunked streaming.
#include <atomic>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

namespace ms::ds41 {
class VisionEncoder;
struct VlSpan;
}  // namespace ms::ds41

namespace ms::server {

struct ImageAttachment {
  uint64_t hash_lo = 0, hash_hi = 0;
  int start = 0;                // token offset in expanded prompt
  int n_tokens = 0;             // image span length in expanded prompt
  const float* embeds = nullptr;
  size_t embeds_len = 0;        // valid float count at `embeds`
  std::shared_ptr<const void> owner;
};

struct GenParams {
  int max_tokens = 1024;
  double temperature = 1.0;
  double top_p = 1.0;
  int top_k = 0;
  double min_p = 0.0;
  double presence_penalty = 0.0;    // OpenAI: logit -= presence * (count > 0), over generated tokens
  double frequency_penalty = 0.0;   // OpenAI: logit -= frequency * count, over generated tokens
  double repetition_penalty = 1.0;  // llama.cpp style over the last repeat_last_n tokens (prompt + generated)
  int repeat_last_n = 64;
  bool has_seed = false;
  uint64_t seed = 0;
  bool ignore_eos = false;
  std::vector<std::pair<int32_t, float>> logit_bias;
  std::vector<ImageAttachment> images;
};

// Timings of the last generate() call (llama.cpp-style "timings" object in responses).
struct GenStats {
  int prompt_n = 0;      // prompt tokens
  int cached_n = 0;      // prompt tokens reused from the cached sequence state (not recomputed)
  double prompt_ms = 0;  // prefill wall time of the remaining prompt tokens
  int predicted_n = 0;
  double predicted_ms = 0;
};

enum class Finish { Stop, Length, Cancelled, Error };

struct GenError {
  int http_status = 500;
  std::string type;
  std::string code;
  std::string message;
};

// Read-only capability snapshot reported by a Backend for GET /props and GET /v1/props.
struct BackendCapabilities {
  bool vision_loaded = false;
  int spec_k = 0;
  int max_images_per_request = 0;
  int max_image_edge = 0;
  uint64_t max_image_pixels = 0;
  uint64_t max_request_pixels = 0;
  size_t max_image_bytes = 0;
};

// Generation backend interface (integration hook).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string model_id() const = 0;
  // Continue `prompt`. Call emit(token) for every sampled token (including a final EOG token, if any); stop as
  // soon as emit returns false (client gone / stop string / limit reached) and return Cancelled. Return Stop after
  // an EOG token, Length when p.max_tokens tokens were produced.
  virtual Finish generate(const std::vector<int32_t>& prompt, const GenParams& p,
                          const std::function<bool(int32_t)>& emit) = 0;
  // Encode image blocks and expand <｜deepseek_image｜> placeholders in `raw_ids` into `expanded_ids` + `out_atts`.
  virtual bool prepare_images(const std::vector<json::Value>& image_blocks,
                              const std::vector<int32_t>& raw_ids,
                              std::vector<int32_t>& expanded_ids,
                              std::vector<ImageAttachment>& out_atts,
                              std::string* err,
                              int* http_status = nullptr) {
    if (image_blocks.empty()) { expanded_ids = raw_ids; out_atts.clear(); return true; }
    if (http_status) *http_status = 400;
    if (err) *err = "vision projector (mmproj) is not loaded on this backend";
    return false;
  }
  // Read-only CPU helpers for /v1/tokenize: inspect compressed image headers and compute exact SigLIP2
  // vision token counts without pixel decoding, Metal GPU execution, or acquiring execution locks.
  virtual bool inspect_image_header(const uint8_t* /*bytes*/, size_t /*len*/, int& width, int& height,
                                    std::string* err, int* http_status = nullptr) const {
    width = 0;
    height = 0;
    if (http_status) *http_status = 400;
    if (err) *err = "vision projector (mmproj) is not loaded on this backend";
    return false;
  }
  virtual bool count_image_tokens(int /*width*/, int /*height*/, int& out_tokens,
                                  std::string* err, int* http_status = nullptr) const {
    out_tokens = 0;
    if (http_status) *http_status = 400;
    if (err) *err = "vision projector (mmproj) is not loaded on this backend";
    return false;
  }
  virtual GenStats last_stats() const { return {}; }
  virtual GenError last_error() const { return {}; }
  // live engine state for GET /v1/stats (JSON object text); "{}" if none
  virtual std::string status_json() const { return "{}"; }
  // optional extra read-only properties merged into GET /props and GET /v1/props
  virtual json::Value props_extra() const { return json::Value(); }
  virtual int max_context() const { return 0; }
  virtual BackendCapabilities capabilities() const { return {}; }
};

// Dummy backend: replies with the text of the last user turn (the tokens between the last <｜User｜> and the next
// control token), preceded by </think> when the prompt ends in <think>, followed by EOS.
class EchoBackend : public Backend {
 public:
  explicit EchoBackend(const tok::Tokenizer& t, std::string id = "macseek-echo") : t_(t), id_(std::move(id)) {}
  std::string model_id() const override { return id_; }
  Finish generate(const std::vector<int32_t>& prompt, const GenParams& p,
                  const std::function<bool(int32_t)>& emit) override;

 private:
  const tok::Tokenizer& t_;
  std::string id_;
};

struct HttpRequest {
  std::string method, path, query, version;
  std::map<std::string, std::string> headers;  // lower-case keys
  std::string body;
  bool chunked = false;
  std::string header(const std::string& k) const {
    auto it = headers.find(k);
    return it == headers.end() ? "" : it->second;
  }
};

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 8080;  // 0 = ephemeral (see Server::port())
  std::string model_name;  // default: backend.model_id()
  int default_max_tokens = 1024;
  std::string ui_path;     // GET / serves this HTML file (read per request, bounded by max_ui_bytes); "" = no UI
  size_t max_body_bytes = 64u << 20;
  std::string api_key;  // empty = no auth; non-empty = require Authorization: Bearer <api_key>
  std::vector<std::string> cors_origins;   // empty = omit Access-Control-Allow-Origin
  std::vector<std::string> allowed_hosts;  // optional extra allowed Host values (host or host:port)
  size_t max_ui_bytes = 4u << 20;
  size_t max_prompt_bytes = 4u << 20;
  size_t max_completion_batch = 16;       // max prompts in a single /v1/completions batch request (0 = unbounded)
  size_t max_header_bytes = 64u << 10;
  size_t max_header_count = 128;
  size_t max_request_line_bytes = 8u << 10;
  int max_connections = 64;               // upper bound on active + queued connections
  int worker_threads = 64;                // fixed pool of joinable worker threads (matches max_connections)
  int header_timeout_ms = 10000;          // deadline to finish reading request headers
  int body_timeout_ms = 30000;            // deadline to finish reading request body
  int keep_alive_timeout_ms = 30000;      // idle wait between keep-alive requests
  int write_timeout_ms = 30000;           // deadline for normal response writes
  int sse_write_timeout_ms = 5000;        // short deadline for SSE chunk writes
  int sse_keepalive_ms = 10000;           // SSE comment heartbeat interval during silent stretches (<= 0 disables)
  int send_timeout_ms = 5000;             // SO_SNDTIMEO / SSE send deadline on accepted client sockets (<= 0 disables)
  size_t sse_max_queued_chunks = 1024;    // per-request async SSE queue chunk limit (0 = unbounded)
  size_t sse_max_queued_bytes = 2u << 20; // per-request async SSE queue byte limit (0 = unbounded)
};

struct ReadTimeouts {
  int idle_ms = -1;    // wait for first byte of request (-1 = use header_ms)
  int header_ms = -1;  // total deadline to finish reading headers (-1 = infinite)
  int body_ms = -1;    // total deadline to finish reading body (-1 = infinite)
};

enum class ReadError {
  None,
  Closed,
  IdleTimeout,
  Timeout,
  TooLarge,
  BadRequest,
};

class Server {
 public:
  Server(const tok::Tokenizer& t, Backend& b, ServerConfig cfg);
  ~Server();
  bool start(std::string* err = nullptr);  // bind + listen + worker pool + accept thread
  void stop();                             // shut down active sockets, join all threads
  void wait();                             // block until stop()
  void wait(const volatile sig_atomic_t* stop_flag, int wake_fd = -1);
  int port() const { return port_; }
  const std::string& host() const { return bound_host_; }
  bool is_loopback() const { return loopback_; }
  bool is_stopping() const { return stopping_.load(std::memory_order_acquire); }

 private:
  void accept_loop();
  void worker_loop();
  void serve_conn(int fd);
  void close_client_fd(int fd);
  bool handle(int fd, const HttpRequest& rq, bool& keep_alive);
  bool handle_tokenize(int fd, const HttpRequest& rq, bool keep_alive, const std::string& cors_hdrs);
  bool handle_chat(int fd, const HttpRequest& rq, bool& keep_alive, const std::string& cors_hdrs);
  bool handle_completion(int fd, const HttpRequest& rq, bool& keep_alive, const std::string& cors_hdrs);
  size_t prompt_byte_limit() const;
  std::string next_request_suffix();

  const tok::Tokenizer& tok_;
  Backend& be_;
  ServerConfig cfg_;
  std::string bound_host_;
  bool loopback_ = true;
  int listen_fd_ = -1;
  int wake_pipe_[2] = {-1, -1};
  int port_ = 0;
  int max_conns_ = 64;
  std::thread accept_thr_;
  std::vector<std::thread> workers_;
  std::deque<int> pending_fds_;
  std::unordered_set<int> active_fds_;
  std::mutex pool_mu_;
  std::condition_variable pool_cv_;
  std::atomic<bool> stopping_{false};
  std::string id_nonce_;
  std::atomic<uint64_t> req_counter_{0};
  std::mutex gen_mu_;
  std::mutex stop_mu_;
};

// Low-level helpers (exposed for tests and CLI).
inline constexpr size_t kMaxRetainedBuf = 64u << 10;
inline constexpr size_t kMaxChunkOverheadBytes = 1u << 20;
inline constexpr size_t kMaxChunkCount = 65536;

bool read_headers(int fd, std::string& buf, HttpRequest& rq, size_t& content_length, std::string* err,
                  int* http_status = nullptr,
                  size_t max_header_bytes = 64u << 10,
                  size_t max_header_count = 128,
                  size_t max_request_line_bytes = 8u << 10,
                  ReadTimeouts timeouts = {},
                  ReadError* err_kind = nullptr);
bool read_body(int fd, std::string& buf, HttpRequest& rq, size_t content_length, size_t max_body,
               std::string* err, int* http_status = nullptr,
               ReadTimeouts timeouts = {},
               ReadError* err_kind = nullptr);
bool read_request(int fd, std::string& buf, HttpRequest& rq, size_t max_body, std::string* err,
                  int* http_status = nullptr,
                  size_t max_header_bytes = 64u << 10,
                  size_t max_header_count = 128,
                  size_t max_request_line_bytes = 8u << 10,
                  ReadTimeouts timeouts = {},
                  ReadError* err_kind = nullptr);
bool send_all(int fd, const void* p, size_t n, int timeout_ms = -1);
bool constant_time_equals(std::string_view a, std::string_view b);
void append_cors_origins(std::vector<std::string>& out, std::string_view raw);
void append_allowed_hosts(std::vector<std::string>& out, std::string_view raw);

// Multimodal request preparation & bounds-checked span slicing (shared by ModelBackend and tests).
bool prepare_multimodal_images(const ds41::VisionEncoder* ve, int model_dim,
                               const std::vector<json::Value>& image_blocks,
                               const std::vector<int32_t>& raw_ids,
                               std::vector<int32_t>& expanded_ids,
                               std::vector<ImageAttachment>& out_atts,
                               std::string* err,
                               int* http_status = nullptr);

bool slice_image_attachments(const std::vector<ImageAttachment>& images,
                             int seg_off, int seg_len, int model_dim,
                             std::vector<ds41::VlSpan>& out_spans,
                             std::string* err = nullptr);

}  // namespace ms::server
