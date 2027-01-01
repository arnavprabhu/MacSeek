// Portable CPU test verifying that backticked repository-relative paths in docs/modules/*.md exist on disk.
// Dependency-free beyond the C++20 standard library (<filesystem>).
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fails = 0;

fs::path repo_root() {
  std::string f = __FILE__;
  size_t pos = f.rfind("/tests/");
  if (pos != std::string::npos) return fs::path(f.substr(0, pos));
  return fs::path(__FILE__).parent_path().parent_path();
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool is_repo_relative_path(std::string_view token) {
  if (token.empty()) return false;
  for (unsigned char ch : token) {
    if (std::isspace(ch)) return false;
  }
  // Only inspect known repository top-level directories; skip build/, logs/, external paths, routes, etc.
  static constexpr std::array<std::string_view, 7> kPrefixes = {
      "src/", "tests/", "bench/", "docs/", "tools/", "web/", "reference/",
  };
  bool matched_prefix = false;
  for (std::string_view p : kPrefixes) {
    if (starts_with(token, p)) {
      matched_prefix = true;
      break;
    }
  }
  if (!matched_prefix) return false;

  // Skip wildcard globs, brace/pipe/slash shorthands, and template placeholders.
  if (token.find_first_of("*?{}[]|<>()") != std::string_view::npos) return false;
  if (token.find("/.") != std::string_view::npos) return false;
  return true;
}

bool is_fence_line(std::string_view line) {
  size_t i = 0;
  while (i < line.size() && i < 3 && line[i] == ' ') i++;
  return starts_with(line.substr(i), "```");
}

void check_markdown_file(const fs::path& root, const fs::path& doc_path, int& checked_paths) {
  std::ifstream in(doc_path);
  if (!in) {
    g_fails++;
    fprintf(stderr, "FAIL: unable to open %s\n", doc_path.string().c_str());
    return;
  }

  const std::string rel_doc = fs::relative(doc_path, root).generic_string();
  bool in_fence = false;
  std::string line;
  int line_no = 0;
  while (std::getline(in, line)) {
    line_no++;
    if (is_fence_line(line)) {
      in_fence = !in_fence;
      continue;
    }
    if (in_fence) continue;

    size_t pos = 0;
    while (pos < line.size()) {
      size_t open = line.find('`', pos);
      if (open == std::string::npos) break;
      size_t close = line.find('`', open + 1);
      if (close == std::string::npos) break;
      std::string_view token(line.data() + open + 1, close - open - 1);
      pos = close + 1;

      if (!is_repo_relative_path(token)) continue;
      checked_paths++;

      fs::path target = root / fs::path(std::string(token));
      std::error_code ec;
      if (!fs::exists(target, ec) || ec) {
        g_fails++;
        fprintf(stderr, "FAIL %s:%d: missing path `%.*s`\n",
                rel_doc.c_str(), line_no, (int)token.size(), token.data());
      }
    }
  }
}

}  // namespace

int main() {
  const fs::path root = repo_root();
  const fs::path modules_dir = root / "docs" / "modules";
  std::error_code ec;
  if (!fs::is_directory(modules_dir, ec) || ec) {
    fprintf(stderr, "FAIL: docs/modules directory not found at %s\n", modules_dir.string().c_str());
    return 1;
  }

  std::vector<fs::path> docs;
  for (const auto& entry : fs::directory_iterator(modules_dir, ec)) {
    if (ec) break;
    if (entry.is_regular_file() && entry.path().extension() == ".md") {
      docs.push_back(entry.path());
    }
  }
  std::sort(docs.begin(), docs.end());

  if (docs.empty()) {
    fprintf(stderr, "FAIL: no markdown files found in %s\n", modules_dir.string().c_str());
    return 1;
  }

  int checked_paths = 0;
  for (const auto& doc : docs) {
    check_markdown_file(root, doc, checked_paths);
  }

  if (checked_paths == 0) {
    fprintf(stderr, "FAIL: checked 0 repository-relative paths across %zu module docs\n", docs.size());
    return 1;
  }

  if (g_fails > 0) {
    fprintf(stderr, "test_module_docs: %d missing path(s) across %zu docs (%d paths checked)\n",
            g_fails, docs.size(), checked_paths);
    return 1;
  }

  printf("test_module_docs: OK (%zu docs, %d paths verified)\n", docs.size(), checked_paths);
  return 0;
}
