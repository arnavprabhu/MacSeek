// Non-GPU unit tests for the shared CLI table, parser, help renderer, serve env forwarding, and doc parity.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "core/cli.hpp"

using namespace ms;

static int g_pass = 0, g_fail = 0;

#define CHECK(c)                                                                       \
  do {                                                                                 \
    if (c) g_pass++;                                                                   \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                     \
    }                                                                                  \
  } while (0)

#define CHECK_EQ(a, b)                                                                 \
  do {                                                                                 \
    auto _a = (a);                                                                     \
    auto _b = (b);                                                                     \
    if (_a == _b) g_pass++;                                                            \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b);           \
    }                                                                                  \
  } while (0)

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

static std::string to_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

// Scoped env var saver/restorer so tests don't leak process environment state.
struct ScopedEnv {
  std::string key;
  bool had_old = false;
  std::string old_val;

  explicit ScopedEnv(const char* k) : key(k) {
    if (const char* v = getenv(k)) {
      had_old = true;
      old_val = v;
    }
    unsetenv(k);
  }
  ~ScopedEnv() {
    if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
    else unsetenv(key.c_str());
  }
};

static void test_command_table_completeness() {
  const auto& cmds = cli::commands();
  CHECK_EQ(cmds.size(), static_cast<size_t>(9));

  const std::vector<std::string> expected_cmds = {
      "tokenize", "detok", "chat-format", "serve", "gen", "bench", "logits", "snapshot", "profile",
  };
  for (const auto& name : expected_cmds) {
    CHECK(cli::find_command(name) != nullptr);
  }
  CHECK(cli::find_command("nonexistent") == nullptr);

  // Verify all 48 unique canonical flags are registered across commands + global options.
  std::set<std::string> canonical_flags;
  for (const auto& g : cli::global_options()) canonical_flags.insert(g.name);
  for (const auto& c : cmds) {
    for (const auto& o : c.options) canonical_flags.insert(o.name);
  }
  CHECK_EQ(canonical_flags.size(), static_cast<size_t>(48));
  CHECK(canonical_flags.count("--engram") == 1);
  CHECK(canonical_flags.count("--ui") == 1);
  CHECK(canonical_flags.count("--model-id") == 1);
  CHECK(canonical_flags.count("--api-key") == 1);
  CHECK(canonical_flags.count("--cors-origin") == 1);
  CHECK(canonical_flags.count("--allowed-hosts") == 1);
  CHECK(canonical_flags.count("--spec") == 1);
  CHECK(canonical_flags.count("--mmproj") == 1);
  CHECK(canonical_flags.count("-n") == 1);
  CHECK(canonical_flags.count("--n") == 1);
}

static void test_serve_flag_binding_and_env() {
  const auto* serve = cli::find_command("serve");
  CHECK(serve != nullptr);
  if (!serve) return;

  auto a = cli::parse_args(*serve, {
                                       "-m",
                                       "/models/split1.gguf",
                                       "--mmproj",
                                       "/models/mmproj.gguf",
                                       "--engram",
                                       "/models/engram.gguf",
                                       "--ui",
                                       "/tmp/custom_ui.html",
                                       "--model-id",
                                       "custom-v4.1",
                                       "--spec",
                                       "0",
                                       "--host",
                                       "0.0.0.0",
                                       "--port",
                                       "9000",
                                       "--max-tokens",
                                       "2048",
                                       "--api-key",
                                       "secret-token",
                                       "--cors-origin",
                                       "https://a.example",
                                       "--cors-origin",
                                       "https://b.example",
                                       "--allowed-hosts",
                                       "proxy.internal,api.example:8443",
                                       "--allowed-hosts",
                                       "edge.example",
                                   });
  CHECK(a.ok);
  CHECK(!a.help);
  CHECK(a.pos.empty());
  CHECK_EQ(a.get("-m"), std::string("/models/split1.gguf"));
  CHECK_EQ(a.get("--mmproj"), std::string("/models/mmproj.gguf"));
  CHECK_EQ(a.get("--engram"), std::string("/models/engram.gguf"));
  CHECK_EQ(a.get("--ui"), std::string("/tmp/custom_ui.html"));
  CHECK_EQ(a.get("--model-id"), std::string("custom-v4.1"));
  CHECK_EQ(a.get("--spec"), std::string("0"));
  CHECK_EQ(a.get("--host"), std::string("0.0.0.0"));
  CHECK_EQ(a.get("--port"), std::string("9000"));
  CHECK_EQ(a.get("--max-tokens"), std::string("2048"));
  CHECK_EQ(a.get("--api-key"), std::string("secret-token"));
  {
    auto origins = a.get_all("--cors-origin");
    CHECK_EQ(origins.size(), static_cast<size_t>(2));
    CHECK_EQ(origins[0], std::string("https://a.example"));
    CHECK_EQ(origins[1], std::string("https://b.example"));
  }
  {
    auto hosts = a.get_all("--allowed-hosts");
    CHECK_EQ(hosts.size(), static_cast<size_t>(2));
    CHECK_EQ(hosts[0], std::string("proxy.internal,api.example:8443"));
    CHECK_EQ(hosts[1], std::string("edge.example"));
  }
  CHECK(!a.flag("--echo"));

  // Verify env forwarding for non-echo serve.
  {
    ScopedEnv e_model("MACSEEK_MODEL");
    ScopedEnv e_mmproj("MACSEEK_MMPROJ");
    ScopedEnv e_engram("MACSEEK_ENGRAM");
    ScopedEnv e_spec("MACSEEK_SPEC");

    cli::apply_global_env(a);
    cli::apply_serve_env(a);

    CHECK(getenv("MACSEEK_MODEL") != nullptr);
    CHECK_EQ(std::string(getenv("MACSEEK_MODEL")), std::string("/models/split1.gguf"));
    CHECK(getenv("MACSEEK_MMPROJ") != nullptr);
    CHECK_EQ(std::string(getenv("MACSEEK_MMPROJ")), std::string("/models/mmproj.gguf"));
    CHECK(getenv("MACSEEK_ENGRAM") != nullptr);
    CHECK_EQ(std::string(getenv("MACSEEK_ENGRAM")), std::string("/models/engram.gguf"));
    CHECK(getenv("MACSEEK_SPEC") != nullptr);
    CHECK_EQ(std::string(getenv("MACSEEK_SPEC")), std::string("0"));
  }

  // Verify --echo does not overwrite MACSEEK_MODEL or MACSEEK_SPEC.
  {
    ScopedEnv e_model("MACSEEK_MODEL");
    ScopedEnv e_mmproj("MACSEEK_MMPROJ");
    ScopedEnv e_engram("MACSEEK_ENGRAM");
    ScopedEnv e_spec("MACSEEK_SPEC");

    auto echo_a = cli::parse_args(*serve, {"--echo", "--model", "/models/tok.gguf", "--spec", "0", "--engram",
                                           "/models/engram.gguf", "--mmproj", "/models/mm.gguf"});
    CHECK(echo_a.ok);
    CHECK(echo_a.flag("--echo"));
    CHECK_EQ(echo_a.get("-m"), std::string("/models/tok.gguf"));

    cli::apply_global_env(echo_a);
    cli::apply_serve_env(echo_a);

    CHECK(getenv("MACSEEK_MODEL") == nullptr);
    CHECK(getenv("MACSEEK_SPEC") == nullptr);
    CHECK(getenv("MACSEEK_ENGRAM") != nullptr);
    CHECK(getenv("MACSEEK_MMPROJ") != nullptr);
  }

  // Verify last-value-wins when tools/serve.sh defaults are overridden by trailing user flags.
  auto override_a = cli::parse_args(*serve, {"--host", "127.0.0.1", "--port", "8080", "--port", "9123"});
  CHECK(override_a.ok);
  CHECK_EQ(override_a.get("--port"), std::string("9123"));
}

static void test_aliases_inline_and_context_sensitive_flags() {
  // Alias normalization: --model -> -m, --prompt -> -p, --file -> -f
  const auto* tok = cli::find_command("tokenize");
  CHECK(tok != nullptr);
  if (tok) {
    auto a = cli::parse_args(*tok, {"--model", "a.gguf", "--prompt", "hello world", "--file=b.txt", "--count"});
    CHECK(a.ok);
    CHECK_EQ(a.get("-m"), std::string("a.gguf"));
    CHECK_EQ(a.get("-p"), std::string("hello world"));
    CHECK_EQ(a.get("-f"), std::string("b.txt"));
    CHECK(a.flag("--count"));
  }

  // --ids is boolean on chat-format, value-taking on model commands.
  const auto* cf = cli::find_command("chat-format");
  const auto* gen = cli::find_command("gen");
  const auto* bench = cli::find_command("bench");
  const auto* logits = cli::find_command("logits");
  const auto* snap = cli::find_command("snapshot");
  const auto* prof = cli::find_command("profile");
  CHECK(cf && gen && bench && logits && snap && prof);
  if (cf && gen && bench && logits && snap && prof) {
    auto a_cf = cli::parse_args(*cf, {"--file", "req.json", "--ids", "--batch", "--thinking-mode=chat"});
    CHECK(a_cf.ok);
    CHECK_EQ(a_cf.get("-f"), std::string("req.json"));
    CHECK(a_cf.flag("--ids"));
    CHECK(a_cf.flag("--batch"));
    CHECK_EQ(a_cf.get("--thinking-mode"), std::string("chat"));

    auto a_gen = cli::parse_args(*gen, {"--prompt", "hi", "--ids", "in.ids", "-n", "32", "--chat", "--spec", "4"});
    CHECK(a_gen.ok);
    CHECK_EQ(a_gen.get("-p"), std::string("hi"));
    CHECK_EQ(a_gen.get("--ids"), std::string("in.ids"));
    CHECK_EQ(a_gen.get("-n"), std::string("32"));
    CHECK(a_gen.flag("--chat"));
    CHECK_EQ(a_gen.get("--spec"), std::string("4"));

    auto a_bench = cli::parse_args(*bench, {"--ids", "c.ids", "--state", "s.bin", "--spec", "8", "--spec-bigram", "0",
                                            "--spec-byte", "1", "--warm-ctrl", "1", "--verify-exact", "4", "--verify",
                                            "8", "--save-routing", "r.bin", "--stats"});
    CHECK(a_bench.ok);
    CHECK_EQ(a_bench.get("--ids"), std::string("c.ids"));
    CHECK_EQ(a_bench.get("--spec-bigram"), std::string("0"));
    CHECK_EQ(a_bench.get("--warm-ctrl"), std::string("1"));
    CHECK(a_bench.flag("--stats"));

    auto a_logits = cli::parse_args(*logits, {"--ids", "a.ids,b.ids", "--out", "a.lg,b.lg", "--decode", "16"});
    CHECK(a_logits.ok);
    CHECK_EQ(a_logits.get("--ids"), std::string("a.ids,b.ids"));
    CHECK_EQ(a_logits.get("--out"), std::string("a.lg,b.lg"));
    CHECK_EQ(a_logits.get("--decode"), std::string("16"));

    auto a_snap = cli::parse_args(*snap, {"--ids", "c.ids", "--save", "st.bin", "--n", "4096", "--save-routing", "r"});
    CHECK(a_snap.ok);
    CHECK_EQ(a_snap.get("--n"), std::string("4096"));
    CHECK_EQ(a_snap.get("--save"), std::string("st.bin"));

    auto a_prof = cli::parse_args(*prof, {"--ids", "c.ids", "--n", "8192", "--decode", "64", "--engram", "e.gguf"});
    CHECK(a_prof.ok);
    CHECK_EQ(a_prof.get("--n"), std::string("8192"));
    CHECK_EQ(a_prof.get("--decode"), std::string("64"));
    CHECK_EQ(a_prof.get("--engram"), std::string("e.gguf"));
  }

  // detok preserves negative numeric positionals and handles -- separator.
  const auto* detok = cli::find_command("detok");
  CHECK(detok != nullptr);
  if (detok) {
    auto a = cli::parse_args(*detok, {"--no-special", "10", "-1", "20", "--", "--not-a-flag"});
    CHECK(a.ok);
    CHECK(a.flag("--no-special"));
    CHECK_EQ(a.pos.size(), static_cast<size_t>(4));
    CHECK_EQ(a.pos[1], std::string("-1"));
    CHECK_EQ(a.pos[3], std::string("--not-a-flag"));
  }
}

static void test_parse_errors() {
  const auto* serve = cli::find_command("serve");
  CHECK(serve != nullptr);
  if (!serve) return;

  for (const char* opt : {"--ui", "--model-id", "-m", "--model", "--mmproj", "--engram", "--spec", "--port"}) {
    auto a = cli::parse_args(*serve, {opt});
    CHECK(!a.ok);
    CHECK(contains(a.error, "missing value"));
  }

  auto bad_bool_val = cli::parse_args(*serve, {"--echo=1"});
  CHECK(!bad_bool_val.ok);
  CHECK(contains(bad_bool_val.error, "does not take a value"));

  auto unknown = cli::parse_args(*serve, {"--definitely-not-a-flag"});
  CHECK(!unknown.ok);
  CHECK(contains(unknown.error, "unknown option"));

  const auto* logits = cli::find_command("logits");
  CHECK(logits != nullptr);
  if (logits) {
    auto missing_ids = cli::parse_args(*logits, {"--ids"});
    CHECK(!missing_ids.ok);
    CHECK(contains(missing_ids.error, "missing value"));
  }
}

static void test_help_rendering() {
  std::string top = cli::format_top_help();
  std::string top_lo = to_lower(top);
  CHECK(!contains(top_lo, "integration hook"));
  CHECK(!contains(top_lo, "(hooks)"));
  CHECK(contains(top, "--engram"));

  for (const auto& cmd : cli::commands()) {
    CHECK(contains(top, cmd.name));

    // -h and --help parse cleanly for every subcommand.
    auto ah = cli::parse_args(cmd, {"-h"});
    CHECK(ah.ok && ah.help);
    auto ahelp = cli::parse_args(cmd, {"--help"});
    CHECK(ahelp.ok && ahelp.help);

    std::string h = cli::format_command_help(cmd);
    std::string h_lo = to_lower(h);
    CHECK(contains(h, std::string("usage: macseek ") + cmd.name));
    CHECK(contains(h, "--engram"));
    CHECK(!contains(h_lo, "integration hook"));

    for (const auto& opt : cmd.options) {
      CHECK(contains(h, opt.name));
      if (opt.alias && opt.alias[0] != '\0') CHECK(contains(h, opt.alias));
      if (opt.default_value && opt.default_value[0] != '\0') CHECK(contains(h, opt.default_value));
    }
  }
}

static void test_doc_parity() {
  const std::string root = repo_root();
  std::string tok_md, spec_md, serve_md, readme_md;
  CHECK(slurp(root + "/docs/modules/tok.md", tok_md));
  CHECK(slurp(root + "/SPEC.md", spec_md));
  CHECK(slurp(root + "/docs/serve.md", serve_md));
  CHECK(slurp(root + "/README.md", readme_md));

  // No stale hook / skeleton claims in updated docs.
  for (const auto* doc : {&tok_md, &spec_md, &serve_md, &readme_md}) {
    std::string lo = to_lower(*doc);
    CHECK(!contains(lo, "not implemented yet"));
    CHECK(!contains(lo, "integration hook"));
    CHECK(!contains(lo, "http server skeleton"));
  }
  CHECK(!contains(spec_md, "(hooks)"));

  // All 9 subcommands documented in docs/modules/tok.md and SPEC.md.
  for (const auto& cmd : cli::commands()) {
    CHECK(contains(tok_md, cmd.name));
    CHECK(contains(spec_md, cmd.name));
  }
  CHECK(contains(tok_md, "--engram"));
  CHECK(contains(spec_md, "--engram"));
  CHECK(contains(serve_md, "--engram"));

  // All serve flags documented in docs/serve.md and docs/modules/tok.md.
  const auto* serve = cli::find_command("serve");
  CHECK(serve != nullptr);
  if (serve) {
    for (const auto& opt : serve->options) {
      CHECK(contains(serve_md, opt.name));
      CHECK(contains(tok_md, opt.name));
    }
  }
}

static void test_numeric_parsers() {
  std::string err;

  // parse_int: valid values and boundaries.
  {
    int v = -999;
    CHECK(cli::parse_int("0", v, 0, 65535, &err));
    CHECK_EQ(v, 0);
    CHECK(cli::parse_int("8080", v, 0, 65535, &err));
    CHECK_EQ(v, 8080);
    CHECK(cli::parse_int("65535", v, 0, 65535, &err));
    CHECK_EQ(v, 65535);
    CHECK(cli::parse_int("-42", v, -100, 100, &err));
    CHECK_EQ(v, -42);
    CHECK(cli::parse_int("2147483647", v));
    CHECK_EQ(v, std::numeric_limits<int>::max());
    CHECK(cli::parse_int("-2147483648", v));
    CHECK_EQ(v, std::numeric_limits<int>::min());
  }

  // parse_int: malformed, out-of-range, and overflow values.
  {
    int v = 12345;
    for (const char* bad : {"", "abc", "12abc", " 10", "10 ", "+10", "10.5", "-"}) {
      err.clear();
      CHECK(!cli::parse_int(bad, v, 0, 65535, &err));
      CHECK_EQ(v, 12345);
      CHECK(!err.empty());
    }
    for (const char* oor : {"-1", "65536", "65616", "2147483648", "-2147483649", "99999999999999999999"}) {
      err.clear();
      CHECK(!cli::parse_int(oor, v, 0, 65535, &err));
      CHECK_EQ(v, 12345);
      CHECK(!err.empty());
    }
    // --max-tokens > 0 bound.
    CHECK(!cli::parse_int("0", v, 1, std::numeric_limits<int>::max(), &err));
    CHECK(!cli::parse_int("-5", v, 1, std::numeric_limits<int>::max(), &err));
    CHECK(cli::parse_int("1", v, 1, std::numeric_limits<int>::max(), &err));
    CHECK_EQ(v, 1);
  }

  // parse_opt_int: defaults and error context.
  {
    const auto* serve = cli::find_command("serve");
    CHECK(serve != nullptr);
    if (serve) {
      auto a_def = cli::parse_args(*serve, {});
      int port = -1;
      CHECK(cli::parse_opt_int(a_def, "--port", 8080, port, 0, 65535, &err));
      CHECK_EQ(port, 8080);

      auto a_zero = cli::parse_args(*serve, {"--port", "0", "--max-tokens", "256"});
      CHECK(cli::parse_opt_int(a_zero, "--port", 8080, port, 0, 65535, &err));
      CHECK_EQ(port, 0);
      int max_tok = 0;
      CHECK(cli::parse_opt_int(a_zero, "--max-tokens", 1024, max_tok, 1, std::numeric_limits<int>::max(), &err));
      CHECK_EQ(max_tok, 256);

      auto a_bad = cli::parse_args(*serve, {"--port", "65616", "--max-tokens", "0"});
      err.clear();
      CHECK(!cli::parse_opt_int(a_bad, "--port", 8080, port, 0, 65535, &err));
      CHECK(contains(err, "--port"));
      err.clear();
      CHECK(!cli::parse_opt_int(a_bad, "--max-tokens", 1024, max_tok, 1, std::numeric_limits<int>::max(), &err));
      CHECK(contains(err, "--max-tokens"));
    }
  }

  // parse_float and parse_opt_float: finite range checks.
  {
    float f = -1.f;
    CHECK(cli::parse_float("0", f, 0.f, std::numeric_limits<float>::max(), &err));
    CHECK_EQ(f, 0.f);
    CHECK(cli::parse_float("0.75", f, 0.f, std::numeric_limits<float>::max(), &err));
    CHECK(std::fabs(f - 0.75f) < 1e-6f);
    CHECK(cli::parse_float("1e-2", f, 0.f, std::numeric_limits<float>::max(), &err));
    CHECK(std::fabs(f - 0.01f) < 1e-6f);

    float prev = f;
    for (const char* bad : {"", "abc", "0.5x", " 0.5", "0.5 ", "-", "nan", "NaN", "-nan", "inf", "-inf",
                            "Infinity", "1e50", "-0.1"}) {
      err.clear();
      CHECK(!cli::parse_float(bad, f, 0.f, std::numeric_limits<float>::max(), &err));
      CHECK_EQ(f, prev);
      CHECK(!err.empty());
    }

    const auto* gen = cli::find_command("gen");
    CHECK(gen != nullptr);
    if (gen) {
      auto a_def = cli::parse_args(*gen, {"-p", "hi"});
      float temp = 1.f;
      CHECK(cli::parse_opt_float(a_def, "--temp", 0.f, temp, 0.f, std::numeric_limits<float>::max(), &err));
      CHECK_EQ(temp, 0.f);

      auto a_bad = cli::parse_args(*gen, {"-p", "hi", "--temp", "nan"});
      err.clear();
      CHECK(!cli::parse_opt_float(a_bad, "--temp", 0.f, temp, 0.f, std::numeric_limits<float>::max(), &err));
      CHECK(contains(err, "--temp"));
    }
  }

  // parse_token_ids: bare hyphens, repeated hyphens, non-numeric text, valid negatives, extremes, overflow.
  {
    std::vector<int32_t> ids;
    for (const char* hyphens : {"-", "--", "- -", "---", "foo-bar - baz"}) {
      err.clear();
      CHECK(cli::parse_token_ids(hyphens, ids, &err));
      CHECK(ids.empty());
    }

    CHECK(cli::parse_token_ids("[10, -1, 20]", ids, &err));
    CHECK_EQ(ids.size(), static_cast<size_t>(3));
    if (ids.size() == 3) {
      CHECK_EQ(ids[0], 10);
      CHECK_EQ(ids[1], -1);
      CHECK_EQ(ids[2], 20);
    }

    CHECK(cli::parse_token_ids("foo-bar 42 --7 - - 0 baz", ids, &err));
    CHECK_EQ(ids.size(), static_cast<size_t>(3));
    if (ids.size() == 3) {
      CHECK_EQ(ids[0], 42);
      CHECK_EQ(ids[1], -7);
      CHECK_EQ(ids[2], 0);
    }

    CHECK(cli::parse_token_ids("2147483647 -2147483648", ids, &err));
    CHECK_EQ(ids.size(), static_cast<size_t>(2));
    if (ids.size() == 2) {
      CHECK_EQ(ids[0], std::numeric_limits<int32_t>::max());
      CHECK_EQ(ids[1], std::numeric_limits<int32_t>::min());
    }

    for (const char* ovf : {"2147483648", "-2147483649", "99999999999999999999999999", "1 2147483648 2"}) {
      err.clear();
      CHECK(!cli::parse_token_ids(ovf, ids, &err));
      CHECK(ids.empty());
      CHECK(!err.empty());
    }
  }
}

int main() {
  test_command_table_completeness();
  test_serve_flag_binding_and_env();
  test_aliases_inline_and_context_sensitive_flags();
  test_parse_errors();
  test_help_rendering();
  test_doc_parity();
  test_numeric_parsers();
  printf("test_cli: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
