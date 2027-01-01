#pragma once
// Locate a DeepSeek-V4.1-Flash GGUF (split 1 of N, e.g. 1214 GSQ-RCO 7-split or 1017 UD-IQ1_S 5-split):
//   MACSEEK_MODEL      direct path to split 1 (handled by Gguf::default_model_path)
//   MACSEEK_MODEL_DIR  directory holding *-00001-of-*.gguf (or a single .gguf)
//   otherwise the Hugging Face hub cache: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub,
//   and ~/.omlx/models, checking unsloth/DeepSeek-V4.1-Flash-1214-GGUF (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS),
//   AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF (IQ2_XXS-Engram-Q3_K, IQ2_XS-Engram-Q2_K, IQ2_XS),
//   and unsloth/DeepSeek-V4.1-Flash-1017-GGUF (UD-IQ1_S).
#include <dirent.h>
#include <sys/stat.h>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace ms {

inline constexpr const char* kModelSplit1 = "DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf";

inline std::string hf_hub_dir() {
  if (const char* e = getenv("HF_HUB_CACHE"); e && *e) return e;
  if (const char* e = getenv("HF_HOME"); e && *e) return std::string(e) + "/hub";
  const char* home = getenv("HOME");
  return std::string(home ? home : "") + "/.cache/huggingface/hub";
}

// Find the first split ("*-00001-of-*.gguf", else any non-mmproj/non-dspark "*.gguf") inside `dir`.
// Non-Engram single files are preferred over "*Engram*" files so colocated standalone Engram tables
// aren't picked ahead of the main model, while integrated single-file models (e.g. "*-IQ2_XXS-Engram-Q3_K.gguf")
// still work when no separate main model file is present.
inline std::string find_split1_in_dir(const std::string& dir) {
  DIR* d = opendir(dir.c_str());
  if (!d) return "";
  std::vector<std::string> split1, any, any_engram;
  while (dirent* ent = readdir(d)) {
    std::string n = ent->d_name;
    if (n.size() < 6 || !n.ends_with(".gguf")) continue;
    if (n.find("-00001-of-") != std::string::npos) split1.push_back(n);
    else if (n.find("mmproj") == std::string::npos && n.find("DSpark") == std::string::npos &&
             n.find("dspark") == std::string::npos) {
      std::string lo = n;
      for (char& c : lo) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
      if (lo.find("engram") != std::string::npos) any_engram.push_back(n);
      else any.push_back(n);
    }
  }
  closedir(d);
  std::sort(split1.begin(), split1.end());
  if (!split1.empty()) return dir + "/" + split1[0];
  std::sort(any.begin(), any.end());
  if (!any.empty()) return dir + "/" + any[0];
  std::sort(any_engram.begin(), any_engram.end());
  if (!any_engram.empty()) return dir + "/" + any_engram[0];
  return "";
}

inline std::string default_model_split1() {
  if (const char* e = getenv("MACSEEK_MODEL_DIR"); e && *e) {
    std::string f = find_split1_in_dir(e);
    return f.empty() ? std::string(e) + "/" + kModelSplit1 : f;
  }
  const std::string hub = hf_hub_dir();
  const char* home = getenv("HOME");
  // 1) Unsloth 1214 snapshots (HF hub cache, then ~/.omlx/models)
  static const char* kUnsloth1214Subs[] = {"UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS"};
  {
    const std::string snaps = hub + "/models--unsloth--DeepSeek-V4.1-Flash-1214-GGUF/snapshots/";
    if (DIR* dir = opendir(snaps.c_str())) {
      while (dirent* ent = readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        for (const char* sub : kUnsloth1214Subs) {
          std::string f = find_split1_in_dir(snaps + ent->d_name + "/" + sub);
          if (!f.empty()) { closedir(dir); return f; }
        }
      }
      closedir(dir);
    }
    if (home && *home) {
      const std::string omlx = std::string(home) + "/.omlx/models/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/";
      for (const char* sub : kUnsloth1214Subs) {
        std::string f = find_split1_in_dir(omlx + sub);
        if (!f.empty()) return f;
      }
    }
  }
  // 2) AtomicChat 1214 GSQ-RCO snapshots (HF hub cache, then ~/.omlx/models)
  static const char* kSubs[] = {"IQ2_XXS-Engram-Q3_K", "IQ2_XS-Engram-Q2_K", "IQ2_XS", "Q2_K-Fast"};
  {
    const std::string snaps = hub + "/models--AtomicChat--DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/snapshots/";
    if (DIR* dir = opendir(snaps.c_str())) {
      while (dirent* ent = readdir(dir)) {
        if (ent->d_name[0] == '.') continue;
        for (const char* sub : kSubs) {
          std::string f = find_split1_in_dir(snaps + ent->d_name + "/" + sub);
          if (!f.empty()) { closedir(dir); return f; }
        }
      }
      closedir(dir);
    }
    if (home && *home) {
      const std::string omlx = std::string(home) + "/.omlx/models/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/";
      for (const char* sub : kSubs) {
        std::string f = find_split1_in_dir(omlx + sub);
        if (!f.empty()) return f;
      }
    }
  }
  // 3) Unsloth 1017 UD-IQ1_S (pinned snapshot first, then any snapshot)
  const std::string snaps = hub + "/models--unsloth--DeepSeek-V4.1-Flash-1017-GGUF/snapshots/";
  const std::string pinned = snaps + "8a6ec9cf118e785a362ea94ee123c61c70553be6/UD-IQ1_S";
  if (std::string f = find_split1_in_dir(pinned); !f.empty()) return f;
  if (DIR* dir = opendir(snaps.c_str())) {
    while (dirent* ent = readdir(dir)) {
      if (ent->d_name[0] == '.') continue;
      std::string f = find_split1_in_dir(snaps + ent->d_name + "/UD-IQ1_S");
      if (!f.empty()) { closedir(dir); return f; }
    }
    closedir(dir);
  }
  return pinned + "/" + kModelSplit1;  // not found: callers report the missing file
}

inline std::string find_engram_in_dir(const std::string& dir, const std::string& skip_name = "") {
  DIR* d = opendir(dir.c_str());
  if (!d) return "";
  std::vector<std::string> hits;
  while (dirent* ent = readdir(d)) {
    std::string n = ent->d_name;
    if (n == skip_name || n.size() < 6 || !n.ends_with(".gguf")) continue;
    std::string lo = n;
    for (char& c : lo) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (lo.find("engram") != std::string::npos && lo.find("-0000") == std::string::npos) hits.push_back(n);
  }
  closedir(d);
  std::sort(hits.begin(), hits.end());
  if (hits.empty()) return "";
  return (dir.back() == '/' ? dir : dir + "/") + hits[0];
}

// Discover an external standalone Engram GGUF (e.g. ISTA-DASLab DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf)
// next to `model_path`, in `MACSEEK_MODEL_DIR`, or in `model_path`'s parent directory.
inline std::string find_engram_path(const std::string& model_path) {
  if (const char* e = getenv("MACSEEK_ENGRAM"); e && *e) return e;
  if (const char* e = getenv("MACSEEK_ENGRAM_GGUF"); e && *e) return e;
  size_t sl = model_path.rfind('/');
  const std::string model_base = sl == std::string::npos ? model_path : model_path.substr(sl + 1);
  auto probe = [&](const std::string& dir) -> std::string {
    if (std::string p = find_engram_in_dir(dir, model_base); !p.empty()) return p;
    std::string sub = (!dir.empty() && dir.back() == '/') ? (dir + "engram") : (dir + "/engram");
    if (std::string p = find_engram_in_dir(sub, model_base); !p.empty()) return p;
    return "";
  };
  std::string dir;
  if (!model_path.empty()) {
    dir = (sl == std::string::npos) ? "." : (sl == 0 ? "/" : model_path.substr(0, sl));
    if (std::string p = probe(dir); !p.empty()) return p;
  }
  if (const char* e = getenv("MACSEEK_MODEL_DIR"); e && *e) {
    if (std::string p = probe(e); !p.empty()) return p;
  }
  if (!dir.empty()) {
    if (dir == ".") {
      if (std::string p = probe(".."); !p.empty()) return p;
    } else if (dir != "/") {
      size_t sl2 = dir.rfind('/');
      if (sl2 != std::string::npos) {
        std::string parent = sl2 == 0 ? "/" : dir.substr(0, sl2);
        if (std::string p = probe(parent); !p.empty()) return p;
      } else if (dir != "..") {
        if (std::string p = probe("."); !p.empty()) return p;
      }
    }
  }
  return "";
}

inline std::string find_mmproj_in_dir(const std::string& dir) {
  if (dir.empty()) return "";
  DIR* d = opendir(dir.c_str());
  if (!d) return "";
  std::vector<std::string> cands;
  while (dirent* ent = readdir(d)) {
    std::string n = ent->d_name;
    std::string nl = n;
    for (char& c : nl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (nl.size() > 5 && nl.ends_with(".gguf") && nl.find("mmproj") != std::string::npos) {
      cands.push_back(n);
    }
  }
  closedir(d);
  std::sort(cands.begin(), cands.end());
  if (cands.empty()) return "";
  return (dir.back() == '/' ? dir : dir + "/") + cands[0];
}

// Discover mmproj*.gguf alongside `model_path` (or from $MACSEEK_MMPROJ; "none"/"0"/"off"/"false" disables).
inline std::string find_mmproj_path(const std::string& model_path) {
  if (const char* e = getenv("MACSEEK_MMPROJ"); e && *e) {
    std::string env = e;
    std::string low = env;
    for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    if (low == "none" || low == "0" || low == "off" || low == "false") return "";
    struct stat st;
    return stat(env.c_str(), &st) == 0 ? env : "";
  }
  if (!model_path.empty()) {
    size_t sl = model_path.rfind('/');
    std::string dir = (sl == std::string::npos) ? "." : (sl == 0 ? "/" : model_path.substr(0, sl));
    if (std::string p = find_mmproj_in_dir(dir); !p.empty()) return p;
  }
  if (const char* e = getenv("MACSEEK_MODEL_DIR"); e && *e) {
    if (std::string p = find_mmproj_in_dir(e); !p.empty()) return p;
  }
  return "";
}

inline std::string default_model_dir() {
  if (const char* e = getenv("MACSEEK_MODEL_DIR"); e && *e) return e;
  std::string f = default_model_split1();
  size_t s = f.find_last_of('/');
  return s == std::string::npos ? "." : f.substr(0, s);
}

}  // namespace ms
