#pragma once
// Shared declarative CLI command/flag table, parser, and help formatter.
// Pure C++20 with no Metal or GGUF dependencies so both `macseek` and non-GPU `ctest` link it directly.
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ms::cli {

struct OptionSpec {
  const char* name;           // canonical flag name, e.g. "-m", "--ui"
  const char* alias;          // optional alias, e.g. "--model", or ""
  bool takes_value;           // true if option consumes a value argument
  const char* value_name;     // placeholder in help text, e.g. "GGUF", "N", or ""
  const char* default_value;  // default shown in help text, or ""
  const char* description;    // concise one-line description
};

struct CommandSpec {
  const char* name;           // subcommand name, e.g. "serve"
  const char* summary;        // one-line description for top-level help
  const char* usage_args;     // synopsis tail for per-command help
  std::vector<OptionSpec> options;
};

struct ParsedArgs {
  std::string command;
  std::vector<std::string> pos;
  std::vector<std::pair<std::string, std::string>> kv;
  std::vector<std::string> flags;
  bool help = false;
  bool ok = true;
  std::string error;

  bool flag(std::string_view name) const;
  bool has(std::string_view name) const;
  std::string get(std::string_view name, const std::string& def = "") const;
  std::vector<std::string> get_all(std::string_view name) const;
};

// Global options accepted by every subcommand (e.g. --engram).
const std::vector<OptionSpec>& global_options();

// All operational macseek subcommands in display order.
const std::vector<CommandSpec>& commands();

// Look up a subcommand or an option (matching canonical name or alias, including global options).
const CommandSpec* find_command(std::string_view name);
const OptionSpec* find_option(const CommandSpec& cmd, std::string_view token);

// Parse argv[start..argc) according to `cmd` and `global_options()`.
ParsedArgs parse_args(const CommandSpec& cmd, int argc, const char* const* argv, int start = 2);
ParsedArgs parse_args(const CommandSpec& cmd, int argc, char** argv, int start = 2);
ParsedArgs parse_args(const CommandSpec& cmd, const std::vector<std::string>& args);

// Render top-level help and per-subcommand help directly from the command table.
std::string format_top_help();
std::string format_command_help(const CommandSpec& cmd);

// Apply environment overrides derived from parsed CLI options.
// apply_global_env: forwards --engram -> MACSEEK_ENGRAM.
// apply_serve_env:  forwards --mmproj -> MACSEEK_MMPROJ, and when --echo is not set,
//                   forwards -m/--model -> MACSEEK_MODEL and --spec -> MACSEEK_SPEC.
void apply_global_env(const ParsedArgs& args);
void apply_serve_env(const ParsedArgs& args);

// Strict numeric parsing helpers (reject empty, whitespace, trailing garbage, overflow, non-finite floats).
bool parse_int(std::string_view s, int& out,
               int min_val = std::numeric_limits<int>::min(),
               int max_val = std::numeric_limits<int>::max(),
               std::string* err = nullptr);

bool parse_opt_int(const ParsedArgs& args, std::string_view opt, int default_val, int& out,
                   int min_val = std::numeric_limits<int>::min(),
                   int max_val = std::numeric_limits<int>::max(),
                   std::string* err = nullptr);

bool parse_float(std::string_view s, float& out,
                 float min_val = -std::numeric_limits<float>::infinity(),
                 float max_val = std::numeric_limits<float>::infinity(),
                 std::string* err = nullptr);

bool parse_opt_float(const ParsedArgs& args, std::string_view opt, float default_val, float& out,
                     float min_val = -std::numeric_limits<float>::infinity(),
                     float max_val = std::numeric_limits<float>::infinity(),
                     std::string* err = nullptr);

// Extract int32 token IDs from free-form text (e.g. "[1, 2, -3]" or space-separated IDs).
// Skips non-numeric text including bare hyphens; rejects ERANGE or values outside int32_t bounds.
bool parse_token_ids(std::string_view src, std::vector<int32_t>& out, std::string* err = nullptr);

}  // namespace ms::cli
