#pragma once
// DeepSeek-V4.1-Flash-1017 hyper-parameters and the derived per-layer plan (SPEC.md §2-3).
#include <vector>

namespace ms::ds41 {

struct Config {
  int n_layers = 40, n_experts = 384, dim = 5120, vocab = 129280;
  float norm_eps = 1e-20f;
  std::vector<int> compress_ratio = std::vector<int>(40, 0);
  std::vector<int> kv_sources{2, 8, 14, 20}, index_sources{2, 8, 14, 20, 24, 28, 32, 36}, engram_layers{1, 14};

  Config() { for (int l = 2; l < 20; l++) compress_ratio[l] = 2; for (int l = 20; l < 40; l++) compress_ratio[l] = 1; }

  bool is_kv_source(int l) const { for (int s : kv_sources) if (s == l) return true; return false; }
  bool is_index_source(int l) const { for (int s : index_sources) if (s == l) return true; return false; }
  bool is_engram(int l) const { for (int s : engram_layers) if (s == l) return true; return false; }
};

}  // namespace ms::ds41
