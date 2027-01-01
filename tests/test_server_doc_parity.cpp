// Portable CPU doc-parity test for the HTTP server, launch script, and module docs.
// Verifies that ServerConfig fields (src/server/http.hpp), routes, status codes, sampling bounds,
// timings keys (src/server/http.cpp), and tools/serve.sh env vars stay in sync with
// docs/serve.md and docs/modules/tok.md.
#include <cctype>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static int g_pass = 0, g_fail = 0;

#define CHECK_MSG(cond, fmt, ...)                                                      \
  do {                                                                                 \
    if (cond) {                                                                        \
      g_pass++;                                                                        \
    } else {                                                                           \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);     \
    }                                                                                  \
  } while (0)

#define CHECK(c) CHECK_MSG((c), "%s", #c)

static std::string repo_root() {
  std::string f = __FILE__;
  size_t pos = f.rfind("/tests/");
  return pos == std::string::npos ? "." : f.substr(0, pos);
}

static bool slurp(const std::string& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::stringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

static bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

static std::string trim(std::string s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
  return s.substr(a, b - a);
}

// Extract a brace-balanced block starting from the first '{' at or after `anchor`.
static bool extract_brace_block(const std::string& src, const std::string& anchor, std::string& out) {
  size_t pos = src.find(anchor);
  if (pos == std::string::npos) return false;
  size_t open = src.find('{', pos);
  if (open == std::string::npos) return false;
  int depth = 0;
  bool in_str = false;
  bool in_line_comment = false;
  bool in_block_comment = false;
  for (size_t i = open; i < src.size(); i++) {
    char c = src[i];
    char next = (i + 1 < src.size()) ? src[i + 1] : '\0';
    if (in_line_comment) {
      if (c == '\n') in_line_comment = false;
      continue;
    }
    if (in_block_comment) {
      if (c == '*' && next == '/') {
        in_block_comment = false;
        i++;
      }
      continue;
    }
    if (in_str) {
      if (c == '\\' && i + 1 < src.size()) {
        i++;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '/' && next == '/') {
      in_line_comment = true;
      i++;
      continue;
    }
    if (c == '/' && next == '*') {
      in_block_comment = true;
      i++;
      continue;
    }
    if (c == '"') {
      in_str = true;
      continue;
    }
    if (c == '{') {
      depth++;
    } else if (c == '}') {
      depth--;
      if (depth == 0) {
        out = src.substr(open + 1, i - open - 1);
        return true;
      }
    }
  }
  return false;
}

static std::vector<std::string> parse_server_config_fields(const std::string& http_hpp) {
  std::string block;
  if (!extract_brace_block(http_hpp, "struct ServerConfig", block)) return {};
  std::vector<std::string> fields;
  std::istringstream iss(block);
  std::string line;
  while (std::getline(iss, line)) {
    size_t cpos = line.find("//");
    if (cpos != std::string::npos) line.resize(cpos);
    line = trim(line);
    if (line.empty()) continue;
    size_t semi = line.find(';');
    if (semi == std::string::npos) continue;
    std::string decl = line.substr(0, semi);
    size_t eq = decl.find('=');
    if (eq != std::string::npos) decl.resize(eq);
    decl = trim(decl);
    if (decl.empty()) continue;
    // Extract trailing identifier (the field name).
    size_t end = decl.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(decl[end - 1]))) end--;
    size_t start = end;
    while (start > 0 && (std::isalnum(static_cast<unsigned char>(decl[start - 1])) || decl[start - 1] == '_')) {
      start--;
    }
    if (start < end) {
      fields.push_back(decl.substr(start, end - start));
    }
  }
  return fields;
}

static std::set<std::string> parse_classify_routes(const std::string& http_cpp) {
  std::string block;
  if (!extract_brace_block(http_cpp, "classify_route(", block)) return {};
  std::set<std::string> routes;
  const std::string pat = "path == \"";
  size_t pos = 0;
  while ((pos = block.find(pat, pos)) != std::string::npos) {
    size_t start = pos + pat.size();
    size_t end = block.find('"', start);
    if (end == std::string::npos) break;
    routes.insert(block.substr(start, end - start));
    pos = end + 1;
  }
  return routes;
}

static std::vector<std::string> parse_timings_keys(const std::string& http_cpp) {
  std::string block;
  if (!extract_brace_block(http_cpp, "timings_json(", block)) return {};
  std::vector<std::string> keys;
  const std::string pat = "t.set(\"";
  size_t pos = 0;
  while ((pos = block.find(pat, pos)) != std::string::npos) {
    size_t start = pos + pat.size();
    size_t end = block.find('"', start);
    if (end == std::string::npos) break;
    keys.push_back(block.substr(start, end - start));
    pos = end + 1;
  }
  return keys;
}

static std::set<int> parse_error_status_codes(const std::string& http_cpp) {
  std::string block;
  if (!extract_brace_block(http_cpp, "status_text(", block)) return {};
  std::set<int> codes;
  const std::string pat = "case ";
  size_t pos = 0;
  while ((pos = block.find(pat, pos)) != std::string::npos) {
    size_t start = pos + pat.size();
    size_t end = start;
    while (end < block.size() && std::isdigit(static_cast<unsigned char>(block[end]))) end++;
    if (end > start && end < block.size() && block[end] == ':') {
      int code = std::stoi(block.substr(start, end - start));
      if (code >= 400) codes.insert(code);
    }
    pos = end;
  }
  return codes;
}

static void test_server_config_parity(const std::string& http_hpp, const std::string& tok_md) {
  auto fields = parse_server_config_fields(http_hpp);
  CHECK_MSG(fields.size() >= 20, "expected >= 20 ServerConfig fields, parsed %zu", fields.size());
  for (const auto& field : fields) {
    const std::string backticked = "`" + field + "`";
    CHECK_MSG(contains(tok_md, backticked),
              "ServerConfig field '%s' from src/server/http.hpp is missing from docs/modules/tok.md",
              field.c_str());
  }
}

static void test_routes_parity(const std::string& http_cpp, const std::string& serve_md, const std::string& tok_md) {
  auto routes = parse_classify_routes(http_cpp);
  CHECK_MSG(routes.size() >= 10, "expected >= 10 routes in classify_route(), parsed %zu", routes.size());
  for (const auto& route : routes) {
    CHECK_MSG(contains(serve_md, route),
              "HTTP route '%s' from classify_route() is missing from docs/serve.md",
              route.c_str());
    CHECK_MSG(contains(tok_md, route),
              "HTTP route '%s' from classify_route() is missing from docs/modules/tok.md",
              route.c_str());
  }
}

static void test_timings_parity(const std::string& http_cpp, const std::string& serve_md) {
  auto keys = parse_timings_keys(http_cpp);
  CHECK_MSG(keys.size() == 7, "expected 7 timings keys in timings_json(), parsed %zu", keys.size());
  for (const auto& key : keys) {
    CHECK_MSG(contains(serve_md, key),
              "timings key '%s' from timings_json() is missing from docs/serve.md",
              key.c_str());
  }
  CHECK_MSG(contains(http_cpp, "g.predicted_n >= 2") && contains(http_cpp, "g.predicted_ms >= 1.0"),
            "expected predicted_per_second guard in src/server/http.cpp");
  CHECK_MSG(contains(serve_md, "predicted_n >= 2") && contains(serve_md, "predicted_ms >= 1.0"),
            "predicted_per_second guard (predicted_n >= 2 && predicted_ms >= 1.0) is missing from docs/serve.md");
}

static void test_sampling_bounds_parity(const std::string& http_cpp, const std::string& serve_md) {
  std::string params_block;
  CHECK_MSG(extract_brace_block(http_cpp, "parse_params(", params_block),
            "could not find parse_params() in src/server/http.cpp");

  // Confirm source bounds haven't drifted without updating this parity check.
  CHECK_MSG(contains(params_block, "parse_double_range(\"temperature\", p.temperature, 0.0, 2.0, true)"),
            "temperature bound in parse_params() changed; update docs/serve.md and parity test");
  CHECK_MSG(contains(params_block, "parse_double_range(\"top_p\", p.top_p, 0.0, 1.0, true)"),
            "top_p bound in parse_params() changed; update docs/serve.md and parity test");
  CHECK_MSG(contains(params_block, "parse_double_range(\"min_p\", p.min_p, 0.0, 1.0, true)"),
            "min_p bound in parse_params() changed; update docs/serve.md and parity test");
  CHECK_MSG(contains(params_block, "parse_double_range(\"presence_penalty\", p.presence_penalty, -2.0, 2.0, true)"),
            "presence_penalty bound in parse_params() changed; update docs/serve.md and parity test");
  CHECK_MSG(contains(params_block, "parse_double_range(\"frequency_penalty\", p.frequency_penalty, -2.0, 2.0, true)"),
            "frequency_penalty bound in parse_params() changed; update docs/serve.md and parity test");
  CHECK_MSG(contains(params_block, "d < 0.01 || d > 100.0"),
            "repetition_penalty bound in parse_params() changed; update docs/serve.md and parity test");

  // Confirm docs/serve.md documents exact bounds and does not contain stale wrong bounds.
  CHECK_MSG(contains(serve_md, "`temperature` in `[0, 2]`"),
            "docs/serve.md missing temperature bound [0, 2]");
  CHECK_MSG(contains(serve_md, "`top_p` in `[0, 1]`"),
            "docs/serve.md missing corrected top_p bound [0, 1]");
  CHECK_MSG(!contains(serve_md, "`top_p` in `(0, 1]`"),
            "docs/serve.md still contains stale wrong top_p bound (0, 1]");
  CHECK_MSG(contains(serve_md, "`min_p` in `[0, 1]`"),
            "docs/serve.md missing min_p bound [0, 1]");
  CHECK_MSG(contains(serve_md, "[-2, 2]"),
            "docs/serve.md missing presence/frequency penalty bound [-2, 2]");
  CHECK_MSG(contains(serve_md, "`repetition_penalty` in `[0.01, 100.0]`"),
            "docs/serve.md missing corrected repetition_penalty bound [0.01, 100.0]");
  CHECK_MSG(!contains(serve_md, "repetition_penalty > 0"),
            "docs/serve.md still contains stale wrong bound 'repetition_penalty > 0'");
}

static void test_status_codes_and_hardening_parity(const std::string& http_cpp,
                                                   const std::string& serve_md,
                                                   const std::string& tok_md) {
  auto codes = parse_error_status_codes(http_cpp);
  CHECK_MSG(codes.size() >= 10, "expected >= 10 error status codes in status_text(), parsed %zu", codes.size());
  for (int code : codes) {
    const std::string needle = "`" + std::to_string(code) + " ";
    CHECK_MSG(contains(serve_md, needle),
              "HTTP status code %d from status_text() is not documented in docs/serve.md",
              code);
  }

  // Key HTTP hardening, CORS, HEAD/Allow, multimodal tokenize, and SSE tokens.
  const std::vector<std::string> serve_tokens = {
      "Access-Control-Request-Headers",
      "Vary: Origin, Access-Control-Request-Headers",
      "Content-Security-Policy",
      "X-Content-Type-Options: nosniff",
      "X-Frame-Options: DENY",
      "Referrer-Policy: no-referrer",
      "Allow: GET, HEAD, OPTIONS",
      "Allow: POST, OPTIONS",
      "HTTP/1.0",
      "Transfer-Encoding: chunked",
      "image_tokens",
      "<｜deepseek_image｜>",
      "return_tokens",
      "vision_encoding",
      "$MACSEEK_API_KEY",
      "/props",
  };
  for (const auto& tok : serve_tokens) {
    CHECK_MSG(contains(serve_md, tok),
              "expected token '%s' in docs/serve.md",
              tok.c_str());
  }

  const std::vector<std::string> tok_tokens = {
      "allowed_hosts",
      "vision_encoding",
      "`vision`",
      "image_tokens",
      "<｜deepseek_image｜>",
      "Transfer-Encoding: chunked",
      "Content-Security-Policy",
      "HTTP/1.0",
  };
  for (const auto& tok : tok_tokens) {
    CHECK_MSG(contains(tok_md, tok),
              "expected token '%s' in docs/modules/tok.md",
              tok.c_str());
  }
}

static void test_serve_sh_env_parity(const std::string& serve_sh,
                                     const std::string& serve_md,
                                     const std::string& tok_md) {
  const std::vector<std::string> env_vars = {
      "MACSEEK_API_KEY",
      "MACSEEK_CORS_ORIGINS",
      "MACSEEK_ALLOWED_HOSTS",
  };
  for (const auto& env : env_vars) {
    CHECK_MSG(contains(serve_sh, "[" + env + "=...]"),
              "tools/serve.sh usage header is missing '[%s=...]'",
              env.c_str());
    CHECK_MSG(contains(serve_sh, "export " + env),
              "tools/serve.sh does not export '%s'",
              env.c_str());
    CHECK_MSG(contains(serve_md, env),
              "docs/serve.md does not document '%s'",
              env.c_str());
  }
  CHECK_MSG(contains(tok_md, "--allowed-hosts"),
            "docs/modules/tok.md does not document '--allowed-hosts'");
}

int main() {
  const std::string root = repo_root();
  std::string http_hpp, http_cpp, serve_md, tok_md, serve_sh;
  CHECK(slurp(root + "/src/server/http.hpp", http_hpp));
  CHECK(slurp(root + "/src/server/http.cpp", http_cpp));
  CHECK(slurp(root + "/docs/serve.md", serve_md));
  CHECK(slurp(root + "/docs/modules/tok.md", tok_md));
  CHECK(slurp(root + "/tools/serve.sh", serve_sh));

  if (g_fail == 0) {
    test_server_config_parity(http_hpp, tok_md);
    test_routes_parity(http_cpp, serve_md, tok_md);
    test_timings_parity(http_cpp, serve_md);
    test_sampling_bounds_parity(http_cpp, serve_md);
    test_status_codes_and_hardening_parity(http_cpp, serve_md, tok_md);
    test_serve_sh_env_parity(serve_sh, serve_md, tok_md);
  }

  printf("test_server_doc_parity: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
