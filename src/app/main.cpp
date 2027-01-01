// macseek CLI entrypoint.
// Commands and flags are defined in src/core/cli.{hpp,cpp} (shared with tests/test_cli.cpp).
// Model-backed commands (gen, bench, logits, snapshot, profile) live in src/app/model_cmds.mm.
// -m defaults to $MACSEEK_MODEL / auto-detected split 1 (holds metadata + tokenizer).
#include <charconv>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

#include "core/cli.hpp"
#include "core/env.hpp"
#include "core/timer.hpp"
#include "server/http.hpp"
#include "tok/chat.hpp"
#include "tok/json.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;

namespace ms { std::unique_ptr<server::Backend> make_model_backend(const tok::Tokenizer& t, const std::string& id); }

namespace {

template <typename T>
bool parse_exact_int(std::string_view s, T& out) {
  if (s.empty()) return false;
  T v{};
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec != std::errc{} || ptr != s.data() + s.size()) return false;
  out = v;
  return true;
}

bool read_file(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

std::string read_stdin() {
  std::stringstream ss;
  ss << std::cin.rdbuf();
  return ss.str();
}

std::unique_ptr<tok::Tokenizer> load_tok(const cli::ParsedArgs& a) {
  std::string path = a.get("-m", tok::default_gguf_path());
  std::string err;
  Timer t;
  auto tk = tok::Tokenizer::load_from_gguf(path, &err);
  if (!tk) {
    fprintf(stderr, "error: %s\n", err.c_str());
    exit(1);
  }
  if (env_bool("MACSEEK_VERBOSE", false))
    fprintf(stderr, "tokenizer loaded in %.1f ms (%d tokens)\n", t.ms(), tk->n_vocab());
  return tk;
}

std::string input_text(const cli::ParsedArgs& a, bool* ok) {
  *ok = true;
  if (a.flag("--stdin")) return read_stdin();
  if (a.has("-f")) {
    std::string s;
    if (!read_file(a.get("-f"), s)) {
      fprintf(stderr, "error: cannot read %s\n", a.get("-f").c_str());
      *ok = false;
    }
    return s;
  }
  if (a.has("-p")) return a.get("-p");
  *ok = false;
  return "";
}

void print_ids(const std::vector<int32_t>& ids) {
  std::string s = "[";
  for (size_t i = 0; i < ids.size(); i++) {
    if (i) s += ", ";
    s += std::to_string(ids[i]);
  }
  s += "]\n";
  fwrite(s.data(), 1, s.size(), stdout);
}

int cmd_tokenize(const cli::ParsedArgs& a) {
  bool ok;
  std::string text = input_text(a, &ok);
  if (!ok) {
    fputs(cli::format_command_help(*cli::find_command("tokenize")).c_str(), stderr);
    return 2;
  }
  auto tk = load_tok(a);
  const bool special = !a.flag("--no-parse-special");
  if (a.has("--bench")) {
    int n = 1;
    std::string parse_err;
    if (!cli::parse_opt_int(a, "--bench", 1, n, 0, std::numeric_limits<int>::max(), &parse_err)) {
      fprintf(stderr, "error: %s\n", parse_err.c_str());
      return 2;
    }
    double best = 1e30;
    size_t nt = 0;
    for (int i = 0; i < std::max(1, n); i++) {
      Timer t;
      auto ids = tk->encode(text, special, a.flag("--bos"));
      best = std::min(best, t.ms());
      nt = ids.size();
    }
    printf("bytes=%zu tokens=%zu best=%.2f ms  %.1f MB/s  %.0f tok/ms\n", text.size(), nt, best,
           text.size() / best / 1e3, nt / best);
    return 0;
  }
  auto ids = tk->encode(text, special, a.flag("--bos"));
  if (a.flag("--pieces")) {
    for (int32_t id : ids) {
      std::string p(tk->piece(id));
      printf("%6d -> '%s'\n", id, p.c_str());
    }
  } else if (!a.flag("--count")) {
    print_ids(ids);
  }
  if (a.flag("--count")) printf("Total number of tokens: %zu\n", ids.size());
  return 0;
}

int cmd_detok(const cli::ParsedArgs& a) {
  std::string src;
  if (a.flag("--stdin")) src = read_stdin();
  else if (a.has("-f")) {
    if (!read_file(a.get("-f"), src)) { fprintf(stderr, "error: cannot read %s\n", a.get("-f").c_str()); return 1; }
  } else {
    for (auto& p : a.pos) src += p + " ";
  }
  std::vector<int32_t> ids;
  std::string parse_err;
  if (!cli::parse_token_ids(src, ids, &parse_err)) {
    fprintf(stderr, "error: %s\n", parse_err.c_str());
    return 2;
  }
  auto tk = load_tok(a);
  const bool special = !a.flag("--no-special");
  if (a.flag("--stream")) {
    tok::StreamDecoder dec(*tk, special);
    for (int32_t id : ids) {
      std::string s = dec.push(id);
      printf("%6d -> '%s'%s\n", id, s.c_str(), dec.pending() ? " (pending)" : "");
    }
    std::string s = dec.flush();
    if (!s.empty()) printf("flush -> '%s'\n", s.c_str());
    return 0;
  }
  std::string out = tk->decode(ids, special);
  fwrite(out.data(), 1, out.size(), stdout);
  return 0;
}

int cmd_chat_format(const cli::ParsedArgs& a) {
  std::string src;
  if (a.flag("--stdin")) src = read_stdin();
  else if (!a.has("-f") || !read_file(a.get("-f"), src)) {
    fputs(cli::format_command_help(*cli::find_command("chat-format")).c_str(), stderr);
    fprintf(stderr,
            "  REQUEST: OpenAI chat request {messages, tools, ...}, an encoding.py test case, or a bare message array\n");
    return 2;
  }
  json::Value body;
  std::string err;
  if (!json::parse(src, body, &err)) { fprintf(stderr, "error: bad JSON: %s\n", err.c_str()); return 1; }
  if (a.flag("--batch")) {  // array of request bodies -> JSON array of rendered strings / {"error": ...}
    if (!body.is_array()) { fprintf(stderr, "error: --batch expects a JSON array of requests\n"); return 1; }
    json::Value outs = json::Value::array();
    for (const json::Value& rq : body.arr()) {
      std::string out;
      if (chat::format_request(rq, out, &err)) outs.push_back(json::Value(out));
      else {
        json::Value e = json::Value::object();
        e.set("error", json::Value(err));
        outs.push_back(std::move(e));
      }
    }
    std::string s = outs.dump();
    fwrite(s.data(), 1, s.size(), stdout);
    return 0;
  }
  if (body.is_array()) {  // bare message list
    json::Value b = json::Value::object();
    b.set("messages", body);
    body = std::move(b);
  }
  // encoding.py test-case defaults: thinking_mode given at top level; CLI overrides
  if (a.has("--thinking-mode")) body.set("thinking_mode", json::Value(a.get("--thinking-mode")));
  if (a.has("--effort")) {
    std::string e = a.get("--effort");
    long long ev = 0;
    bool num = !e.empty() && e[0] != '-' && parse_exact_int(e, ev);
    body.set("reasoning_effort", num ? json::Value(ev) : json::Value(e));
  }
  if (a.flag("--no-drop-thinking")) body.set("drop_thinking", json::Value(false));
  if (a.flag("--no-gen-prompt")) body.set("add_generation_prompt", json::Value(false));
  std::string out;
  if (!chat::format_request(body, out, &err)) { fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
  if (a.flag("--ids")) {
    auto tk = load_tok(a);
    print_ids(tk->encode(out, true, false));
  } else {
    fwrite(out.data(), 1, out.size(), stdout);
  }
  return 0;
}

volatile sig_atomic_t g_stop_signal = 0;
int g_sig_wake_fd = -1;
void on_signal(int sig) {
  g_stop_signal = sig ? sig : 1;
  int fd = g_sig_wake_fd;
  if (fd >= 0) {
    char b = 1;
    ssize_t ignored = ::write(fd, &b, 1);
    (void)ignored;
  }
}

int cmd_serve(const cli::ParsedArgs& a) {
  server::ServerConfig cfg;
  cfg.host = a.get("--host", "127.0.0.1");
  std::string parse_err;
  if (!cli::parse_opt_int(a, "--port", 8080, cfg.port, 0, 65535, &parse_err)) {
    fprintf(stderr, "error: %s\n", parse_err.c_str());
    return 2;
  }
  if (a.has("--max-tokens") &&
      !cli::parse_opt_int(a, "--max-tokens", cfg.default_max_tokens, cfg.default_max_tokens, 1,
                          std::numeric_limits<int>::max(), &parse_err)) {
    fprintf(stderr, "error: %s\n", parse_err.c_str());
    return 2;
  }
  cli::apply_serve_env(a);
  auto tk = load_tok(a);
  std::unique_ptr<server::Backend> backend;
  if (a.flag("--echo")) {
    backend = std::make_unique<server::EchoBackend>(*tk, a.get("--model-id", "macseek-echo"));
  } else {
    backend = ms::make_model_backend(*tk, a.get("--model-id", "deepseek-v4.1-flash"));
  }
  if (a.has("--api-key")) {
    cfg.api_key = a.get("--api-key");
  } else if (const char* env_key = getenv("MACSEEK_API_KEY")) {
    cfg.api_key = env_key;
  }
  if (a.has("--cors-origin")) {
    for (const std::string& raw : a.get_all("--cors-origin")) server::append_cors_origins(cfg.cors_origins, raw);
  } else if (const char* env_cors = getenv("MACSEEK_CORS_ORIGINS")) {
    server::append_cors_origins(cfg.cors_origins, env_cors);
  }
  if (a.has("--allowed-hosts")) {
    for (const std::string& raw : a.get_all("--allowed-hosts")) server::append_allowed_hosts(cfg.allowed_hosts, raw);
  } else if (const char* env_hosts = getenv("MACSEEK_ALLOWED_HOSTS")) {
    server::append_allowed_hosts(cfg.allowed_hosts, env_hosts);
  }
  {
    std::string src = __FILE__;   // <repo>/src/app/main.cpp -> <repo>/web/index.html
    std::string root = src.substr(0, src.rfind("/src/app/"));
    cfg.ui_path = a.get("--ui", root + "/web/index.html");
  }
  server::Server srv(*tk, *backend, cfg);
  std::string err;
  if (!srv.start(&err)) { fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
  fprintf(stderr, "macseek: serving %s on http://%s:%d/v1%s\n", backend->model_id().c_str(), srv.host().c_str(),
          srv.port(), cfg.api_key.empty() ? "" : " (auth enabled)");
  int sig_pipe[2] = {-1, -1};
  if (::pipe(sig_pipe) == 0) {
    fcntl(sig_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(sig_pipe[1], F_SETFL, O_NONBLOCK);
    fcntl(sig_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(sig_pipe[1], F_SETFD, FD_CLOEXEC);
  }
  g_stop_signal = 0;
  g_sig_wake_fd = sig_pipe[1];
  struct sigaction sa{};
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  struct sigaction old_int{}, old_term{};
  sigaction(SIGINT, &sa, &old_int);
  sigaction(SIGTERM, &sa, &old_term);
  srv.wait(&g_stop_signal, sig_pipe[0]);
  srv.stop();
  sigaction(SIGINT, &old_int, nullptr);
  sigaction(SIGTERM, &old_term, nullptr);
  g_sig_wake_fd = -1;
  if (sig_pipe[0] >= 0) ::close(sig_pipe[0]);
  if (sig_pipe[1] >= 0) ::close(sig_pipe[1]);
  return 0;
}

}  // namespace

int cmd_gen(const ms::cli::ParsedArgs& a);
int cmd_bench(const ms::cli::ParsedArgs& a);
int cmd_logits(const ms::cli::ParsedArgs& a);
int cmd_snapshot(const ms::cli::ParsedArgs& a);
int cmd_profile(const ms::cli::ParsedArgs& a);

int main(int argc, char** argv) {
  if (argc < 2) {
    fputs(cli::format_top_help().c_str(), stderr);
    return 2;
  }
  std::string cmd = argv[1];
  if (cmd == "-h" || cmd == "--help" || cmd == "help") {
    if (cmd == "help" && argc >= 3) {
      if (const auto* sub = cli::find_command(argv[2])) {
        fputs(cli::format_command_help(*sub).c_str(), stdout);
        return 0;
      }
      fprintf(stderr, "unknown command '%s'\n", argv[2]);
      fputs(cli::format_top_help().c_str(), stderr);
      return 2;
    }
    fputs(cli::format_top_help().c_str(), stdout);
    return 0;
  }
  const cli::CommandSpec* spec = cli::find_command(cmd);
  if (!spec) {
    fprintf(stderr, "unknown command '%s'\n", cmd.c_str());
    fputs(cli::format_top_help().c_str(), stderr);
    return 2;
  }
  cli::ParsedArgs a = cli::parse_args(*spec, argc, argv, 2);
  if (a.help) {
    fputs(cli::format_command_help(*spec).c_str(), stdout);
    return 0;
  }
  if (!a.ok) {
    fprintf(stderr, "error: %s\n", a.error.c_str());
    fputs(cli::format_command_help(*spec).c_str(), stderr);
    return 2;
  }
  cli::apply_global_env(a);
  if (cmd == "tokenize") return cmd_tokenize(a);
  if (cmd == "detok") return cmd_detok(a);
  if (cmd == "chat-format") return cmd_chat_format(a);
  if (cmd == "serve") return cmd_serve(a);
  if (cmd == "gen") return cmd_gen(a);
  if (cmd == "bench") return cmd_bench(a);
  if (cmd == "logits") return cmd_logits(a);
  if (cmd == "snapshot") return cmd_snapshot(a);
  if (cmd == "profile") return cmd_profile(a);
  return 2;
}
