#include "core/cli.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace ms::cli {

bool ParsedArgs::flag(std::string_view name) const {
  for (const auto& f : flags) {
    if (f == name) return true;
  }
  return false;
}

bool ParsedArgs::has(std::string_view name) const {
  for (const auto& [k, v] : kv) {
    if (k == name) return true;
  }
  return false;
}

std::string ParsedArgs::get(std::string_view name, const std::string& def) const {
  for (auto it = kv.rbegin(); it != kv.rend(); ++it) {
    if (it->first == name) return it->second;
  }
  return def;
}

std::vector<std::string> ParsedArgs::get_all(std::string_view name) const {
  std::vector<std::string> out;
  for (const auto& [k, v] : kv) {
    if (k == name) out.push_back(v);
  }
  return out;
}

const std::vector<OptionSpec>& global_options() {
  static const std::vector<OptionSpec> kGlobal = {
      {"--engram", "", true, "GGUF", "", "Path to external standalone Engram GGUF (sets MACSEEK_ENGRAM)"},
  };
  return kGlobal;
}

const std::vector<CommandSpec>& commands() {
  static const std::vector<CommandSpec> kCommands = {
      {
          "tokenize",
          "Tokenize text into token IDs (llama-tokenize compatible)",
          "[-m GGUF] (-p TEXT | -f FILE | --stdin) [options]",
          {
              {"-m", "--model", true, "GGUF", "", "Path to GGUF split 1 (defaults to auto-detected model)"},
              {"-p", "--prompt", true, "TEXT", "", "Input text to tokenize"},
              {"-f", "--file", true, "FILE", "", "Read input text from FILE"},
              {"--stdin", "", false, "", "", "Read input text from stdin"},
              {"--no-parse-special", "", false, "", "", "Do not parse CONTROL special tokens in input"},
              {"--bos", "", false, "", "", "Prepend BOS token"},
              {"--pieces", "", false, "", "", "Print each token ID alongside its decoded piece"},
              {"--count", "", false, "", "", "Print total token count"},
              {"--bench", "", true, "N", "", "Benchmark tokenization over N iterations"},
          },
      },
      {
          "detok",
          "Decode token IDs back into text",
          "[-m GGUF] (IDS... | -f FILE | --stdin) [options]",
          {
              {"-m", "--model", true, "GGUF", "", "Path to GGUF split 1 (defaults to auto-detected model)"},
              {"-f", "--file", true, "FILE", "", "Read token IDs from FILE"},
              {"--stdin", "", false, "", "", "Read token IDs from stdin"},
              {"--no-special", "", false, "", "", "Omit CONTROL special tokens from decoded output"},
              {"--stream", "", false, "", "", "Decode token-by-token through StreamDecoder"},
          },
      },
      {
          "chat-format",
          "Render a chat request with the DeepSeek V4.1 template",
          "[-m GGUF] (-f REQUEST.json | --stdin) [options]",
          {
              {"-m", "--model", true, "GGUF", "", "Path to GGUF split 1 (used with --ids)"},
              {"-f", "--file", true, "FILE", "", "Read JSON chat request from FILE"},
              {"--stdin", "", false, "", "", "Read JSON chat request from stdin"},
              {"--thinking-mode", "", true, "MODE", "", "Override thinking_mode (thinking | chat)"},
              {"--effort", "", true, "LEVEL", "", "Override reasoning_effort (none|minimal|low|medium|high|xhigh|max|1-100)"},
              {"--no-drop-thinking", "", false, "", "", "Keep earlier reasoning turns (drop_thinking=false)"},
              {"--no-gen-prompt", "", false, "", "", "Omit assistant generation prompt (add_generation_prompt=false)"},
              {"--ids", "", false, "", "", "Tokenize formatted prompt and print token IDs"},
              {"--batch", "", false, "", "", "Format a JSON array of requests and emit a JSON array"},
          },
      },
      {
          "serve",
          "OpenAI-compatible HTTP server and web chat UI",
          "[options]",
          {
              {"-m", "--model", true, "GGUF", "", "Path to GGUF split 1 (sets MACSEEK_MODEL unless --echo)"},
              {"--mmproj", "", true, "PATH|none", "", "Path to multimodal vision projector GGUF, or 'none' to disable (sets MACSEEK_MMPROJ)"},
              {"--spec", "", true, "K", "8", "Speculative decoding max draft K (0 disables; sets MACSEEK_SPEC)"},
              {"--host", "", true, "HOST", "127.0.0.1", "Bind address"},
              {"--port", "", true, "PORT", "8080", "Listen port"},
              {"--max-tokens", "", true, "N", "1024", "Default max_tokens when omitted in requests"},
              {"--ui", "", true, "PATH", "web/index.html", "Path to web chat UI HTML file served at GET /"},
              {"--model-id", "", true, "ID", "deepseek-v4.1-flash", "Model ID reported by /v1/models and responses"},
              {"--api-key", "", true, "KEY", "", "Require Authorization: Bearer KEY on API routes (or MACSEEK_API_KEY)"},
              {"--cors-origin", "", true, "ORIGIN", "",
               "Allow CORS origin (repeatable or comma-separated; or MACSEEK_CORS_ORIGINS)"},
              {"--allowed-hosts", "", true, "HOST", "",
               "Allow extra Host header values (repeatable or comma-separated; or MACSEEK_ALLOWED_HOSTS)"},
              {"--echo", "", false, "", "", "Run with EchoBackend instead of loading model weights"},
          },
      },
      {
          "gen",
          "Generate text from a prompt, token ID file, or snapshot",
          "(-p TEXT | --ids FILE) [options]",
          {
              {"-p", "--prompt", true, "TEXT", "", "Prompt text to generate from"},
              {"--ids", "", true, "FILE", "", "Read binary int32 token IDs from FILE"},
              {"--chat", "", false, "", "", "Wrap prompt with DeepSeek V4.1 chat template markers"},
              {"-n", "", true, "N", "64", "Maximum number of tokens to generate"},
              {"--temp", "", true, "T", "0", "Sampling temperature (0 = greedy)"},
              {"--ignore-eos", "", false, "", "", "Do not stop on end-of-generation tokens"},
              {"--spec", "", true, "K", "8", "Speculative decoding max draft K (0 disables; defaults to MACSEEK_SPEC)"},
              {"--state", "", true, "FILE", "", "Continue generation from a saved state snapshot"},
              {"--quiet", "", false, "", "", "Suppress streaming token output to stdout"},
              {"--out", "", true, "FILE", "", "Write generated text to FILE"},
              {"--stats", "", false, "", "", "Print engine statistics to stderr"},
          },
      },
      {
          "bench",
          "Benchmark decode, prefill, and speculative verification speed",
          "--ids FILE [--state FILE] [options]",
          {
              {"--state", "", true, "FILE", "", "Load a saved state snapshot before benchmarking"},
              {"--ids", "", true, "FILE", "", "Binary int32 corpus token IDs file"},
              {"--decode", "", true, "N", "128", "Number of decode tokens to time"},
              {"--prefill", "", true, "N", "2048", "Prefill chunk size to time at snapshot depth"},
              {"--warm", "", true, "N", "8", "Number of warm-up decode tokens"},
              {"--verify-exact", "", true, "K", "0", "Verify bit-exactness of verify_step(K) (K in 2..8)"},
              {"--spec", "", true, "K", "0", "Benchmark live speculative decoding with max draft K (2..8)"},
              {"--spec-bigram", "", true, "0|1", "1", "Enable bigram tier in SpecDrafter"},
              {"--spec-byte", "", true, "0|1", "1", "Enable byte tier in SpecDrafter"},
              {"--warm-ctrl", "", true, "0|1", "0", "Run a warm n=1 control decode bracket after --spec"},
              {"--verify", "", true, "K", "0", "Time 16 consecutive K-token forward passes after decode"},
              {"--save-routing", "", true, "FILE", "", "Write MoE expert routing statistics to FILE"},
              {"--stats", "", false, "", "", "Print engine statistics to stderr"},
          },
      },
      {
          "logits",
          "Dump full per-position logits for quality gate checks",
          "--ids FILES --out FILES [options]",
          {
              {"--ids", "", true, "FILES", "", "Comma-separated list of binary int32 token ID files"},
              {"--out", "", true, "FILES", "", "Comma-separated list of output .logits files"},
              {"--decode", "", true, "K", "0", "Prefill first K tokens then teacher-force remaining via decode()"},
              {"--stats", "", false, "", "", "Print engine statistics to stderr"},
          },
      },
      {
          "snapshot",
          "Prefill a corpus and save a bit-exact model state snapshot",
          "--ids FILE --save FILE [options]",
          {
              {"--ids", "", true, "FILE", "", "Binary int32 corpus token IDs file"},
              {"--save", "", true, "FILE", "", "Output path for saved state snapshot"},
              {"--n", "", true, "N", "0", "Number of corpus tokens to prefill (0 = all)"},
              {"--save-routing", "", true, "FILE", "", "Write MoE expert routing statistics to FILE"},
          },
      },
      {
          "profile",
          "Profile prefill and decode time split and memory usage",
          "--ids FILE [options]",
          {
              {"--ids", "", true, "FILE", "", "Binary int32 corpus token IDs file"},
              {"--n", "", true, "N", "8192", "Number of corpus tokens to prefill"},
              {"--decode", "", true, "N", "64", "Number of decode tokens to profile"},
              {"--stats", "", false, "", "", "Print engine statistics to stderr"},
          },
      },
  };
  return kCommands;
}

const CommandSpec* find_command(std::string_view name) {
  for (const auto& cmd : commands()) {
    if (name == cmd.name) return &cmd;
  }
  return nullptr;
}

const OptionSpec* find_option(const CommandSpec& cmd, std::string_view token) {
  auto match = [&](const OptionSpec& o) {
    return token == o.name || (o.alias && o.alias[0] != '\0' && token == o.alias);
  };
  for (const auto& o : cmd.options) {
    if (match(o)) return &o;
  }
  for (const auto& o : global_options()) {
    if (match(o)) return &o;
  }
  return nullptr;
}

static bool is_option_like(std::string_view s) {
  return s.size() > 1 && s[0] == '-' && !(s[1] >= '0' && s[1] <= '9');
}

ParsedArgs parse_args(const CommandSpec& cmd, int argc, const char* const* argv, int start) {
  ParsedArgs res;
  res.command = cmd.name;
  bool positional_only = false;

  for (int i = start; i < argc; i++) {
    std::string s = argv[i];
    if (positional_only) {
      res.pos.push_back(std::move(s));
      continue;
    }
    if (s == "--") {
      positional_only = true;
      continue;
    }
    if (s == "-h" || s == "--help") {
      res.help = true;
      continue;
    }

    // Check inline --opt=value form for option-like tokens.
    if (is_option_like(s)) {
      size_t eq = s.find('=');
      std::string_view key = (eq == std::string::npos) ? std::string_view(s) : std::string_view(s).substr(0, eq);
      if (const OptionSpec* opt = find_option(cmd, key)) {
        if (opt->takes_value) {
          if (eq != std::string::npos) {
            res.kv.emplace_back(opt->name, s.substr(eq + 1));
          } else if (i + 1 < argc) {
            res.kv.emplace_back(opt->name, argv[++i]);
          } else {
            res.ok = false;
            res.error = "missing value for " + s;
            return res;
          }
        } else {
          if (eq != std::string::npos) {
            res.ok = false;
            res.error = "option " + std::string(key) + " does not take a value";
            return res;
          }
          res.flags.emplace_back(opt->name);
        }
        continue;
      }

      res.ok = false;
      res.error = "unknown option '" + s + "' for command '" + cmd.name + "'";
      return res;
    }

    res.pos.push_back(std::move(s));
  }
  return res;
}

ParsedArgs parse_args(const CommandSpec& cmd, int argc, char** argv, int start) {
  return parse_args(cmd, argc, const_cast<const char* const*>(argv), start);
}

ParsedArgs parse_args(const CommandSpec& cmd, const std::vector<std::string>& args) {
  std::vector<const char*> ptrs;
  ptrs.reserve(args.size());
  for (const auto& s : args) ptrs.push_back(s.c_str());
  return parse_args(cmd, static_cast<int>(ptrs.size()), ptrs.data(), 0);
}

static std::string format_option_lhs(const OptionSpec& o) {
  std::string lhs = o.name;
  if (o.alias && o.alias[0] != '\0') {
    lhs += ", ";
    lhs += o.alias;
  }
  if (o.takes_value && o.value_name && o.value_name[0] != '\0') {
    lhs += " ";
    lhs += o.value_name;
  }
  return lhs;
}

static void append_options_block(std::ostringstream& os, const std::vector<OptionSpec>& opts) {
  size_t width = 0;
  std::vector<std::string> lhs_list;
  lhs_list.reserve(opts.size());
  for (const auto& o : opts) {
    lhs_list.push_back(format_option_lhs(o));
    width = std::max(width, lhs_list.back().size());
  }
  width = std::max<size_t>(width, 20);

  for (size_t i = 0; i < opts.size(); i++) {
    const auto& o = opts[i];
    os << "  " << lhs_list[i];
    size_t pad = (width >= lhs_list[i].size()) ? (width - lhs_list[i].size() + 2) : 2;
    os << std::string(pad, ' ') << o.description;
    if (o.default_value && o.default_value[0] != '\0') {
      os << " [default: " << o.default_value << "]";
    }
    os << "\n";
  }
}

std::string format_top_help() {
  std::ostringstream os;
  os << "usage: macseek <command> [options]\n\n";
  os << "Commands:\n";
  size_t width = 0;
  for (const auto& cmd : commands()) width = std::max(width, std::string_view(cmd.name).size());
  width = std::max<size_t>(width, 12);
  for (const auto& cmd : commands()) {
    std::string_view n = cmd.name;
    os << "  " << n << std::string(width - n.size() + 2, ' ') << cmd.summary << "\n";
  }
  os << "\nGlobal options:\n";
  append_options_block(os, global_options());
  os << "\nRun 'macseek <command> --help' for command-specific options.\n";
  return os.str();
}

std::string format_command_help(const CommandSpec& cmd) {
  std::ostringstream os;
  os << "usage: macseek " << cmd.name;
  if (cmd.usage_args && cmd.usage_args[0] != '\0') os << " " << cmd.usage_args;
  os << "\n\n" << cmd.summary << "\n\nOptions:\n";
  append_options_block(os, cmd.options);
  os << "\nGlobal options:\n";
  append_options_block(os, global_options());
  return os.str();
}

void apply_global_env(const ParsedArgs& args) {
  if (args.has("--engram")) {
    setenv("MACSEEK_ENGRAM", args.get("--engram").c_str(), 1);
  }
}

void apply_serve_env(const ParsedArgs& args) {
  if (args.has("--mmproj")) {
    setenv("MACSEEK_MMPROJ", args.get("--mmproj").c_str(), 1);
  }
  if (!args.flag("--echo")) {
    if (args.has("-m")) {
      setenv("MACSEEK_MODEL", args.get("-m").c_str(), 1);
    }
    if (args.has("--spec")) {
      setenv("MACSEEK_SPEC", args.get("--spec").c_str(), 1);
    }
  }
}

bool parse_int(std::string_view s, int& out, int min_val, int max_val, std::string* err) {
  if (s.empty()) {
    if (err) *err = "expected integer, got empty string";
    return false;
  }
  int v = 0;
  auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (ec == std::errc::result_out_of_range) {
    if (err) {
      *err = "integer out of range [" + std::to_string(min_val) + ", " + std::to_string(max_val) + "]: '" +
             std::string(s) + "'";
    }
    return false;
  }
  if (ec != std::errc{} || ptr != s.data() + s.size()) {
    if (err) *err = "expected integer, got '" + std::string(s) + "'";
    return false;
  }
  if (v < min_val || v > max_val) {
    if (err) {
      *err = "integer out of range [" + std::to_string(min_val) + ", " + std::to_string(max_val) + "]: '" +
             std::string(s) + "'";
    }
    return false;
  }
  out = v;
  return true;
}

bool parse_opt_int(const ParsedArgs& args, std::string_view opt, int default_val, int& out, int min_val, int max_val,
                   std::string* err) {
  if (!args.has(opt)) {
    out = default_val;
    return true;
  }
  std::string raw = args.get(opt);
  std::string sub_err;
  if (!parse_int(raw, out, min_val, max_val, &sub_err)) {
    if (err) *err = "invalid value for " + std::string(opt) + ": " + sub_err;
    return false;
  }
  return true;
}

bool parse_float(std::string_view s, float& out, float min_val, float max_val, std::string* err) {
  if (s.empty()) {
    if (err) *err = "expected finite number, got empty string";
    return false;
  }
  if (s.find('\0') != std::string_view::npos ||
      std::isspace(static_cast<unsigned char>(s.front())) ||
      std::isspace(static_cast<unsigned char>(s.back()))) {
    if (err) *err = "expected finite number, got '" + std::string(s) + "'";
    return false;
  }
  std::string buf(s);
  errno = 0;
  char* end = nullptr;
  float v = std::strtof(buf.c_str(), &end);
  if (end != buf.c_str() + buf.size()) {
    if (err) *err = "expected finite number, got '" + std::string(s) + "'";
    return false;
  }
  if (errno == ERANGE || !std::isfinite(v)) {
    if (err) *err = "number out of finite float range: '" + std::string(s) + "'";
    return false;
  }
  if (v < min_val || v > max_val) {
    if (err) {
      std::ostringstream os;
      os << "number out of range [" << min_val << ", " << max_val << "]: '" << s << "'";
      *err = os.str();
    }
    return false;
  }
  out = v;
  return true;
}

bool parse_opt_float(const ParsedArgs& args, std::string_view opt, float default_val, float& out, float min_val,
                     float max_val, std::string* err) {
  if (!args.has(opt)) {
    out = default_val;
    return true;
  }
  std::string raw = args.get(opt);
  std::string sub_err;
  if (!parse_float(raw, out, min_val, max_val, &sub_err)) {
    if (err) *err = "invalid value for " + std::string(opt) + ": " + sub_err;
    return false;
  }
  return true;
}

bool parse_token_ids(std::string_view src, std::vector<int32_t>& out, std::string* err) {
  out.clear();
  std::string buf(src);
  const char* p = buf.c_str();
  const char* const end = p + buf.size();
  while (p < end) {
    if ((*p >= '0' && *p <= '9') || *p == '-') {
      errno = 0;
      char* e = nullptr;
      long v = std::strtol(p, &e, 10);
      if (e == p) {
        p++;
        continue;
      }
      if (errno == ERANGE ||
          v < static_cast<long>(std::numeric_limits<int32_t>::min()) ||
          v > static_cast<long>(std::numeric_limits<int32_t>::max())) {
        if (err) {
          *err = "token ID out of int32 range: '" + std::string(p, static_cast<size_t>(e - p)) + "'";
        }
        out.clear();
        return false;
      }
      out.push_back(static_cast<int32_t>(v));
      p = e;
    } else {
      p++;
    }
  }
  return true;
}

}  // namespace ms::cli
