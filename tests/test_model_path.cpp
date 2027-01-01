// Pure-CPU tests for model, Engram, and vision mmproj path discovery (src/core/model_path.hpp
// and tools/model_path.py). No Metal / GPU device, Objective-C++, or real model files required.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "core/model_path.hpp"

namespace fs = std::filesystem;

namespace {

constexpr const char* kManagedEnvVars[] = {
    "HF_HUB_CACHE",
    "HF_HOME",
    "HOME",
    "MACSEEK_MODEL",
    "MACSEEK_MODEL_DIR",
    "MACSEEK_ENGRAM",
    "MACSEEK_ENGRAM_GGUF",
    "MACSEEK_MMPROJ",
};

void set_env_var(const char* name, const std::string& val) { setenv(name, val.c_str(), 1); }
void unset_env_var(const char* name) { unsetenv(name); }

struct EnvCwdGuard {
  std::vector<std::pair<std::string, std::optional<std::string>>> saved_env;
  fs::path saved_cwd;

  EnvCwdGuard() {
    std::error_code ec;
    saved_cwd = fs::current_path(ec);
    for (const char* name : kManagedEnvVars) {
      const char* val = getenv(name);
      if (val) saved_env.emplace_back(name, std::string(val));
      else saved_env.emplace_back(name, std::nullopt);
    }
    clear_all();
  }

  void clear_all() const {
    for (const char* name : kManagedEnvVars) unset_env_var(name);
  }

  ~EnvCwdGuard() {
    std::error_code ec;
    if (!saved_cwd.empty()) fs::current_path(saved_cwd, ec);
    for (const auto& [name, val] : saved_env) {
      if (val.has_value()) set_env_var(name.c_str(), *val);
      else unset_env_var(name.c_str());
    }
  }
};

struct TempDirGuard {
  fs::path root;
  explicit TempDirGuard(const std::string& tag) {
    std::error_code ec;
    root = fs::temp_directory_path(ec) / (tag + "_" + std::to_string((long long)getpid()));
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);
  }
  ~TempDirGuard() {
    std::error_code ec;
    if (!root.empty()) fs::remove_all(root, ec);
  }
};

void touch(const fs::path& p) {
  std::error_code ec;
  if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
  std::ofstream f(p);
  f << "x";
}

bool check_eq(const char* label, const std::string& got, const std::string& want) {
  if (got == want) return true;
  fprintf(stderr, "  FAIL [%s]: got '%s', expected '%s'\n", label, got.c_str(), want.c_str());
  return false;
}

bool check_true(const char* label, bool cond) {
  if (cond) return true;
  fprintf(stderr, "  FAIL [%s]\n", label);
  return false;
}

std::string run_python_model_path(const fs::path& script, int* exit_code = nullptr) {
  std::string cmd = "python3 '" + script.string() + "'";
  FILE* fp = popen(cmd.c_str(), "r");
  if (!fp) {
    if (exit_code) *exit_code = -1;
    return "";
  }
  std::string out;
  char buf[512];
  while (size_t n = fread(buf, 1, sizeof(buf), fp)) out.append(buf, n);
  int status = pclose(fp);
  if (exit_code) *exit_code = status;
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

fs::path locate_model_path_py() {
  std::error_code ec;
  fs::path from_file = fs::path(__FILE__).parent_path().parent_path() / "tools" / "model_path.py";
  if (fs::exists(from_file, ec)) return fs::canonical(from_file, ec);
  for (const char* rel : {"tools/model_path.py", "../tools/model_path.py"}) {
    fs::path p(rel);
    if (fs::exists(p, ec)) return fs::canonical(p, ec);
  }
  return from_file;
}

bool test_hf_hub_dir(const EnvCwdGuard& guard) {
  bool ok = true;
  guard.clear_all();
  set_env_var("HOME", "/fake/home");
  ok &= check_eq("HOME default", ms::hf_hub_dir(), "/fake/home/.cache/huggingface/hub");

  set_env_var("HF_HOME", "/fake/hf_home");
  ok &= check_eq("HF_HOME overrides HOME", ms::hf_hub_dir(), "/fake/hf_home/hub");

  set_env_var("HF_HUB_CACHE", "/fake/hub_cache");
  ok &= check_eq("HF_HUB_CACHE overrides HF_HOME", ms::hf_hub_dir(), "/fake/hub_cache");

  set_env_var("HF_HUB_CACHE", "");
  ok &= check_eq("empty HF_HUB_CACHE falls back to HF_HOME", ms::hf_hub_dir(), "/fake/hf_home/hub");

  set_env_var("HF_HOME", "");
  ok &= check_eq("empty HF_HOME falls back to HOME", ms::hf_hub_dir(), "/fake/home/.cache/huggingface/hub");

  printf("  %-44s %s\n", "hf_hub_dir", ok ? "ok" : "FAIL");
  return ok;
}

bool test_find_split1_in_dir(const fs::path& root) {
  bool ok = true;
  const fs::path d = root / "split1";
  std::error_code ec;
  fs::create_directories(d, ec);

  ok &= check_eq("nonexistent dir", ms::find_split1_in_dir((root / "does_not_exist").string()), "");
  ok &= check_eq("empty dir", ms::find_split1_in_dir(d.string()), "");

  // Non-model files and filtered artifacts must be ignored
  touch(d / "README.md");
  touch(d / ".gguf");
  touch(d / "mmproj-BF16.gguf");
  touch(d / "DSpark-0.5B.gguf");
  touch(d / "dspark-q4.gguf");
  ok &= check_eq("filtered files ignored", ms::find_split1_in_dir(d.string()), "");

  // Standalone integrated *Engram*.gguf falls back when alone
  const fs::path engram = d / "Model-Engram-IQ4_NL.gguf";
  touch(engram);
  ok &= check_eq("standalone Engram fallback", ms::find_split1_in_dir(d.string()), engram.string());

  // Non-Engram single file beats *Engram*.gguf even when *Engram* sorts earlier lexicographically
  const fs::path single = d / "Model-Q1_0.gguf";
  touch(single);
  ok &= check_eq("non-Engram beats Engram", ms::find_split1_in_dir(d.string()), single.string());

  // *-00001-of-*.gguf beats single files
  const fs::path split_b = d / "ZModel-00001-of-00005.gguf";
  const fs::path split_a = d / "AModel-00001-of-00002.gguf";
  touch(split_b);
  ok &= check_eq("split1 beats single", ms::find_split1_in_dir(d.string()), split_b.string());
  touch(split_a);
  ok &= check_eq("split1 sorted", ms::find_split1_in_dir(d.string()), split_a.string());

  printf("  %-44s %s\n", "find_split1_in_dir", ok ? "ok" : "FAIL");
  return ok;
}

bool test_default_model_discovery(const EnvCwdGuard& guard, const fs::path& root) {
  bool ok = true;
  const fs::path home = root / "home";
  const fs::path hub = root / "hub";
  std::error_code ec;
  fs::create_directories(home, ec);
  fs::create_directories(hub, ec);

  // 1) Fallback when nothing exists
  guard.clear_all();
  set_env_var("HOME", home.string());
  set_env_var("HF_HUB_CACHE", hub.string());
  const fs::path pinned_dir =
      hub / "models--unsloth--DeepSeek-V4.1-Flash-1017-GGUF" / "snapshots" /
      "8a6ec9cf118e785a362ea94ee123c61c70553be6" / "UD-IQ1_S";
  ok &= check_eq("missing fallback split1", ms::default_model_split1(), (pinned_dir / ms::kModelSplit1).string());
  ok &= check_eq("missing fallback dir", ms::default_model_dir(), pinned_dir.string());

  // 2) Unsloth 1017 arbitrary snapshot, then pinned snapshot wins
  const fs::path s1017_other =
      hub / "models--unsloth--DeepSeek-V4.1-Flash-1017-GGUF" / "snapshots" / "aaaa" / "UD-IQ1_S" / "Other-00001-of-00005.gguf";
  touch(s1017_other);
  ok &= check_eq("1017 unpinned snapshot", ms::default_model_split1(), s1017_other.string());
  const fs::path s1017_pinned = pinned_dir / ms::kModelSplit1;
  touch(s1017_pinned);
  ok &= check_eq("1017 pinned beats unpinned", ms::default_model_split1(), s1017_pinned.string());

  // 3) AtomicChat 1214 (integrated Engram single-file) beats Unsloth 1017
  const fs::path atomic =
      hub / "models--AtomicChat--DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF" / "snapshots" / "rev1" /
      "IQ2_XXS-Engram-Q3_K" / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K.gguf";
  touch(atomic);
  ok &= check_eq("AtomicChat 1214 beats 1017", ms::default_model_split1(), atomic.string());
  ok &= check_eq("default_model_dir tracks AtomicChat", ms::default_model_dir(), atomic.parent_path().string());

  // 4) ~/.omlx/models Unsloth 1214 beats AtomicChat 1214
  const fs::path omlx =
      home / ".omlx" / "models" / "unsloth" / "DeepSeek-V4.1-Flash-1214-GGUF" / "UD-IQ1_S" / "Omlx-00001-of-00005.gguf";
  touch(omlx);
  ok &= check_eq("omlx Unsloth 1214 beats AtomicChat", ms::default_model_split1(), omlx.string());

  // 5) HF hub Unsloth 1214 beats ~/.omlx/models
  const fs::path hf_u1214 =
      hub / "models--unsloth--DeepSeek-V4.1-Flash-1214-GGUF" / "snapshots" / "rev1" /
      "UD-IQ1_S" / "HF-00001-of-00005.gguf";
  touch(hf_u1214);
  ok &= check_eq("HF Unsloth 1214 beats omlx", ms::default_model_split1(), hf_u1214.string());

  // 6) MACSEEK_MODEL_DIR wins over all caches (populated and empty)
  const fs::path mdir_empty = root / "mdir_empty";
  fs::create_directories(mdir_empty, ec);
  set_env_var("MACSEEK_MODEL_DIR", mdir_empty.string());
  ok &= check_eq("MACSEEK_MODEL_DIR empty fallback", ms::default_model_split1(),
                 (mdir_empty / ms::kModelSplit1).string());
  ok &= check_eq("default_model_dir returns MACSEEK_MODEL_DIR", ms::default_model_dir(), mdir_empty.string());

  const fs::path mdir_model = mdir_empty / "Custom-Q1_0.gguf";
  touch(mdir_model);
  ok &= check_eq("MACSEEK_MODEL_DIR populated", ms::default_model_split1(), mdir_model.string());

  printf("  %-44s %s\n", "default_model_split1 / default_model_dir", ok ? "ok" : "FAIL");
  return ok;
}

bool test_find_engram_in_dir(const fs::path& root) {
  bool ok = true;
  const fs::path d = root / "engram_dir";
  std::error_code ec;
  fs::create_directories(d, ec);

  ok &= check_eq("nonexistent dir", ms::find_engram_in_dir((root / "missing").string()), "");
  ok &= check_eq("empty dir", ms::find_engram_in_dir(d.string()), "");

  // Non-gguf, non-engram, and split (-0000) files must be ignored
  touch(d / "Model-Q1_0.gguf");
  touch(d / "Engram-notes.txt");
  touch(d / "Model-Engram-00001-of-00002.gguf");
  ok &= check_eq("split and non-engram ignored", ms::find_engram_in_dir(d.string()), "");

  const fs::path e_b = d / "z-ENGRAM-q4.gguf";
  const fs::path e_a = d / "a-Engram-iq4.gguf";
  touch(e_b);
  ok &= check_eq("case-insensitive match", ms::find_engram_in_dir(d.string()), e_b.string());
  touch(e_a);
  ok &= check_eq("sorted match", ms::find_engram_in_dir(d.string()), e_a.string());
  ok &= check_eq("skip_name self-exclusion", ms::find_engram_in_dir(d.string(), "a-Engram-iq4.gguf"), e_b.string());

  printf("  %-44s %s\n", "find_engram_in_dir", ok ? "ok" : "FAIL");
  return ok;
}

bool test_find_engram_path(const EnvCwdGuard& guard, const fs::path& root) {
  bool ok = true;
  guard.clear_all();

  const fs::path parent = root / "engram_tree";
  const fs::path sub = parent / "sub";
  const fs::path mdir = root / "engram_mdir";
  const fs::path main_model = sub / "Model-Q1_0.gguf";
  const fs::path sub_same = sub / "Model-Engram-Same.gguf";
  const fs::path sub_nested = sub / "engram" / "Model-Engram-Nested.gguf";
  const fs::path parent_same = parent / "Model-Engram-Parent.gguf";
  const fs::path parent_nested = parent / "engram" / "Model-Engram-ParentNested.gguf";
  const fs::path mdir_engram = mdir / "Model-Engram-Mdir.gguf";

  touch(main_model);
  touch(mdir_engram);

  // 1) Explicit env overrides win over everything
  set_env_var("MACSEEK_MODEL_DIR", mdir.string());
  set_env_var("MACSEEK_ENGRAM_GGUF", "/override/engram_gguf.gguf");
  ok &= check_eq("MACSEEK_ENGRAM_GGUF override", ms::find_engram_path(main_model.string()),
                 "/override/engram_gguf.gguf");
  set_env_var("MACSEEK_ENGRAM", "/override/engram.gguf");
  ok &= check_eq("MACSEEK_ENGRAM beats MACSEEK_ENGRAM_GGUF", ms::find_engram_path(main_model.string()),
                 "/override/engram.gguf");
  unset_env_var("MACSEEK_ENGRAM");
  unset_env_var("MACSEEK_ENGRAM_GGUF");

  // 2) Fallback to MACSEEK_MODEL_DIR when model_path dir has no Engram
  ok &= check_eq("fallback to MACSEEK_MODEL_DIR", ms::find_engram_path(main_model.string()), mdir_engram.string());

  // 3) Explicit MACSEEK_MODEL_DIR beats parent dir and parent/engram (unrelated sibling cannot override)
  touch(parent_nested);
  touch(parent_same);
  ok &= check_eq("MACSEEK_MODEL_DIR beats parent", ms::find_engram_path(main_model.string()), mdir_engram.string());

  // 4) Without MACSEEK_MODEL_DIR, parent dir beats parent/engram
  unset_env_var("MACSEEK_MODEL_DIR");
  ok &= check_eq("parent dir beats parent/engram", ms::find_engram_path(main_model.string()), parent_same.string());
  std::error_code ec;
  fs::remove(parent_same, ec);
  ok &= check_eq("parent/engram fallback", ms::find_engram_path(main_model.string()), parent_nested.string());
  touch(parent_same);

  // 5) model_path's engram/ and same dir beat MACSEEK_MODEL_DIR and parent
  set_env_var("MACSEEK_MODEL_DIR", mdir.string());
  touch(sub_nested);
  ok &= check_eq("dir/engram beats MACSEEK_MODEL_DIR", ms::find_engram_path(main_model.string()), sub_nested.string());
  touch(sub_same);
  ok &= check_eq("same dir beats dir/engram", ms::find_engram_path(main_model.string()), sub_same.string());

  // 6) Basename-only model_path probes "." -> "./engram" -> MACSEEK_MODEL_DIR -> ".." -> "../engram"
  fs::current_path(sub, ec);
  ok &= check_eq("basename probes .", ms::find_engram_path("Model-Q1_0.gguf"), "./Model-Engram-Same.gguf");
  fs::remove(sub_same, ec);
  ok &= check_eq("basename probes ./engram", ms::find_engram_path("Model-Q1_0.gguf"), "./engram/Model-Engram-Nested.gguf");
  fs::remove(sub_nested, ec);
  ok &= check_eq("basename probes MACSEEK_MODEL_DIR before ..", ms::find_engram_path("Model-Q1_0.gguf"),
                 mdir_engram.string());
  unset_env_var("MACSEEK_MODEL_DIR");
  ok &= check_eq("basename probes ..", ms::find_engram_path("Model-Q1_0.gguf"), "../Model-Engram-Parent.gguf");
  fs::remove(parent_same, ec);
  ok &= check_eq("basename probes ../engram", ms::find_engram_path("Model-Q1_0.gguf"),
                 "../engram/Model-Engram-ParentNested.gguf");

  // 7) Relative single-component dir ("sub/Model-Q1_0.gguf") probes "sub" then "."
  fs::current_path(parent, ec);
  ok &= check_eq("relative subdir probes parent '.'", ms::find_engram_path("sub/Model-Q1_0.gguf"),
                 "./engram/Model-Engram-ParentNested.gguf");
  fs::current_path(guard.saved_cwd, ec);

  // 8) Self-exclusion for standalone integrated *Engram*.gguf model
  unset_env_var("MACSEEK_MODEL_DIR");
  const fs::path solo = root / "solo_integrated";
  const fs::path integrated = solo / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K.gguf";
  touch(integrated);
  ok &= check_eq("self-exclusion returns empty", ms::find_engram_path(integrated.string()), "");

  // 9) Root-level model_path ("/Model.gguf") does not crash or emit "//", falls back to MACSEEK_MODEL_DIR
  set_env_var("MACSEEK_MODEL_DIR", mdir.string());
  const std::string root_res = ms::find_engram_path("/Model.gguf");
  ok &= check_true("root path no double slash", !root_res.starts_with("//"));
  ok &= check_eq("root path fallback to MACSEEK_MODEL_DIR", root_res, mdir_engram.string());

  printf("  %-44s %s\n", "find_engram_path", ok ? "ok" : "FAIL");
  return ok;
}

bool test_find_mmproj_path(const EnvCwdGuard& guard, const fs::path& root) {
  bool ok = true;
  guard.clear_all();

  const fs::path model_dir = root / "mmproj_model";
  const fs::path mdir = root / "mmproj_mdir";
  const fs::path model_file = model_dir / "Model-Q1_0.gguf";
  const fs::path local_mmproj = model_dir / "mmproj-BF16.gguf";
  const fs::path mdir_mmproj = mdir / "MMPROJ-F16.gguf";
  const fs::path override_mmproj = root / "explicit-mmproj.gguf";

  touch(model_file);
  touch(mdir_mmproj);
  touch(override_mmproj);

  // 1) Fallback to MACSEEK_MODEL_DIR when model_path's dir has no mmproj
  set_env_var("MACSEEK_MODEL_DIR", mdir.string());
  ok &= check_eq("fallback to MACSEEK_MODEL_DIR", ms::find_mmproj_path(model_file.string()),
                 mdir_mmproj.string());

  // 2) model_path's own dir takes precedence over MACSEEK_MODEL_DIR
  touch(local_mmproj);
  ok &= check_eq("model_path dir beats MACSEEK_MODEL_DIR", ms::find_mmproj_path(model_file.string()),
                 local_mmproj.string());

  // 3) Basename-only model_path probes "." before MACSEEK_MODEL_DIR
  std::error_code ec;
  fs::current_path(model_dir, ec);
  ok &= check_eq("basename probes . before MACSEEK_MODEL_DIR", ms::find_mmproj_path("Model-Q1_0.gguf"),
                 "./mmproj-BF16.gguf");
  fs::current_path(guard.saved_cwd, ec);

  // 4) Root-level model_path ("/Model.gguf") probes "/" safely without "//" and falls back to MACSEEK_MODEL_DIR
  const std::string root_res = ms::find_mmproj_path("/Model.gguf");
  ok &= check_true("root path no double slash", !root_res.starts_with("//"));
  ok &= check_eq("root path fallback to MACSEEK_MODEL_DIR", root_res, mdir_mmproj.string());

  // 5) Empty model_path falls back to MACSEEK_MODEL_DIR
  ok &= check_eq("empty model_path uses MACSEEK_MODEL_DIR", ms::find_mmproj_path(""), mdir_mmproj.string());

  // 6) MACSEEK_MMPROJ disable tokens override everything
  for (const char* tok : {"none", "0", "off", "false", "NONE", "Off", "FALSE"}) {
    set_env_var("MACSEEK_MMPROJ", tok);
    ok &= check_eq(tok, ms::find_mmproj_path(model_file.string()), "");
  }

  // 7) MACSEEK_MMPROJ explicit path (existing vs missing)
  set_env_var("MACSEEK_MMPROJ", override_mmproj.string());
  ok &= check_eq("MACSEEK_MMPROJ existing override", ms::find_mmproj_path(model_file.string()),
                 override_mmproj.string());
  set_env_var("MACSEEK_MMPROJ", (root / "nonexistent-mmproj.gguf").string());
  ok &= check_eq("MACSEEK_MMPROJ missing returns empty", ms::find_mmproj_path(model_file.string()), "");

  printf("  %-44s %s\n", "find_mmproj_path", ok ? "ok" : "FAIL");
  return ok;
}

bool test_tools_model_path_py(const EnvCwdGuard& guard, const fs::path& root, const fs::path& script) {
  bool ok = true;
  guard.clear_all();
  std::error_code ec;
  ok &= check_true("tools/model_path.py exists", fs::exists(script, ec));
  if (!ok) return false;

  const fs::path d = root / "py_disc";
  fs::create_directories(d, ec);
  touch(d / "mmproj-BF16.gguf");
  touch(d / "DSpark-0.5B.gguf");
  const fs::path engram = d / "Model-Engram-IQ4_NL.gguf";
  const fs::path main_single = d / "Model-Q1_0.gguf";
  touch(engram);
  set_env_var("MACSEEK_MODEL_DIR", d.string());

  int rc = 0;
  // 1) Standalone integrated *Engram*.gguf works when alone
  ok &= check_eq("py standalone Engram fallback", run_python_model_path(script, &rc), engram.string());
  ok &= check_true("py exit 0 (standalone)", rc == 0);

  // 2) Non-Engram single file beats *Engram*.gguf
  touch(main_single);
  ok &= check_eq("py non-Engram beats Engram", run_python_model_path(script, &rc), main_single.string());
  ok &= check_true("py exit 0 (single)", rc == 0);

  // 3) *-00001-of-*.gguf beats single files
  const fs::path split1 = d / "ZModel-00001-of-00002.gguf";
  touch(split1);
  ok &= check_eq("py split1 beats single", run_python_model_path(script, &rc), split1.string());
  ok &= check_true("py exit 0 (split1)", rc == 0);

  printf("  %-44s %s\n", "tools/model_path.py", ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  const fs::path py_script = locate_model_path_py();
  EnvCwdGuard guard;
  TempDirGuard tmp("macseek_test_model_path");

  bool ok = true;
  ok &= test_hf_hub_dir(guard);
  ok &= test_find_split1_in_dir(tmp.root);
  ok &= test_default_model_discovery(guard, tmp.root);
  ok &= test_find_engram_in_dir(tmp.root);
  ok &= test_find_engram_path(guard, tmp.root);
  ok &= test_find_mmproj_path(guard, tmp.root);
  ok &= test_tools_model_path_py(guard, tmp.root, py_script);

  printf(ok ? "test_model_path: ALL OK\n" : "test_model_path: FAILED\n");
  return ok ? 0 : 1;
}
