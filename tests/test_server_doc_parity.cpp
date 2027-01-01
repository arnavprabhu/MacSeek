// Portable CPU doc-parity test for the HTTP server contract and launch script.
// Checks high-level invariants without coupling to C++ expression formatting:
//   - ServerConfig fields in src/server/http.hpp are documented in docs/modules/tok.md.
//   - Routes handled by classify_route() in src/server/http.cpp are documented in
//     docs/serve.md and docs/modules/tok.md.
//   - CLI flags and environment variables used by tools/serve.sh are documented in docs/serve.md.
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
    size_t semi = line.find(';');
    if (semi == std::string::npos) continue;
    std::string decl = line.substr(0, semi);
    size_t eq = decl.find('=');
    if (eq != std::string::npos) decl.resize(eq);
    decl = trim(decl);
    size_t end = decl.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(decl[end - 1]))) end--;
    size_t start = end;
    while (start > 0 && (std::isalnum(static_cast<unsigned char>(decl[start - 1])) || decl[start - 1] == '_')) {
      start--;
    }
    if (start < end) fields.push_back(decl.substr(start, end - start));
  }
  return fields;
}

static bool is_route_path(const std::string& s) {
  if (s.empty() || s[0] != '/') return false;
  for (char c : s) {
    unsigned char u = static_cast<unsigned char>(c);
    if (!(std::isalnum(u) || c == '/' || c == '-' || c == '_' || c == '.')) return false;
  }
  return true;
}

// Collect quoted route path literals inside classify_route().
static std::set<std::string> parse_routes(const std::string& http_cpp) {
  std::string block;
  if (!extract_brace_block(http_cpp, "classify_route(", block)) return {};
  std::set<std::string> routes;
  size_t pos = 0;
  while ((pos = block.find('"', pos)) != std::string::npos) {
    size_t end = block.find('"', pos + 1);
    if (end == std::string::npos) break;
    std::string value = block.substr(pos + 1, end - pos - 1);
    if (is_route_path(value)) routes.insert(value);
    pos = end + 1;
  }
  return routes;
}

static std::set<std::string> parse_exported_env_vars(const std::string& script) {
  std::set<std::string> vars;
  std::istringstream iss(script);
  std::string line;
  while (std::getline(iss, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#' || t.rfind("echo ", 0) == 0) continue;
    size_t pos = 0;
    while ((pos = t.find("export ", pos)) != std::string::npos) {
      size_t start = pos + 7;
      while (start < t.size() && std::isspace(static_cast<unsigned char>(t[start]))) start++;
      size_t end = start;
      while (end < t.size() && (std::isalnum(static_cast<unsigned char>(t[end])) || t[end] == '_')) end++;
      if (end > start) vars.insert(t.substr(start, end - start));
      pos = end;
    }
  }
  return vars;
}

static std::set<std::string> parse_cli_flags(const std::string& script) {
  std::set<std::string> flags;
  std::istringstream iss(script);
  std::string line;
  while (std::getline(iss, line)) {
    std::string t = trim(line);
    if (t.empty() || t[0] == '#') continue;
    for (size_t i = 0; i + 2 < t.size(); i++) {
      if (t[i] != '-' || t[i + 1] != '-') continue;
      size_t end = i + 2;
      while (end < t.size() &&
             (std::isalnum(static_cast<unsigned char>(t[end])) || t[end] == '-')) {
        end++;
      }
      if (end > i + 2) flags.insert(t.substr(i, end - i));
      i = end - 1;
    }
  }
  return flags;
}

int main() {
  const std::string root = repo_root();
  std::string http_hpp, http_cpp, serve_md, tok_md, serve_sh;
  CHECK(slurp(root + "/src/server/http.hpp", http_hpp));
  CHECK(slurp(root + "/src/server/http.cpp", http_cpp));
  CHECK(slurp(root + "/docs/serve.md", serve_md));
  CHECK(slurp(root + "/docs/modules/tok.md", tok_md));
  CHECK(slurp(root + "/tools/serve.sh", serve_sh));
  if (g_fail != 0) {
    printf("test_server_doc_parity: %d passed, %d failed\n", g_pass, g_fail);
    return 1;
  }

  auto fields = parse_server_config_fields(http_hpp);
  CHECK_MSG(fields.size() >= 20, "expected >= 20 ServerConfig fields, parsed %zu", fields.size());
  for (const auto& field : fields) {
    std::string backticked = "`" + field + "`";
    CHECK_MSG(contains(tok_md, backticked),
              "ServerConfig field '%s' from src/server/http.hpp is missing from docs/modules/tok.md",
              field.c_str());
  }

  auto routes = parse_routes(http_cpp);
  CHECK_MSG(routes.size() >= 10, "expected >= 10 routes in classify_route(), parsed %zu", routes.size());
  for (const auto& route : routes) {
    CHECK_MSG(contains(serve_md, route), "HTTP route '%s' from classify_route() is missing from docs/serve.md",
              route.c_str());
    CHECK_MSG(contains(tok_md, route),
              "HTTP route '%s' from classify_route() is missing from docs/modules/tok.md", route.c_str());
  }

  auto env_vars = parse_exported_env_vars(serve_sh);
  CHECK_MSG(env_vars.size() >= 2, "expected >= 2 exported env vars in tools/serve.sh, parsed %zu",
            env_vars.size());
  for (const auto& env : env_vars) {
    CHECK_MSG(contains(serve_md, env), "tools/serve.sh env var '%s' is missing from docs/serve.md",
              env.c_str());
  }

  auto flags = parse_cli_flags(serve_sh);
  CHECK_MSG(flags.size() >= 2, "expected >= 2 CLI flags in tools/serve.sh, parsed %zu", flags.size());
  for (const auto& flag : flags) {
    CHECK_MSG(contains(serve_md, flag), "tools/serve.sh CLI flag '%s' is missing from docs/serve.md",
              flag.c_str());
  }

  printf("test_server_doc_parity: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
