#include "core/startup.hpp"
#include "kernels/quant.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <thread>
#include <unordered_set>

namespace ms {

namespace {

bool default_file_exists(const std::string& path) {
  if (path.empty()) return false;
  struct stat st{};
  return stat(path.c_str(), &st) == 0 && st.st_size > 0;
}

bool ends_with(const std::string& s, const char* suf) {
  const size_t slen = std::strlen(suf);
  return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

std::string sibling_metal_source(const std::string& path) {
  if (!ends_with(path, ".metallib")) return {};
  return path.substr(0, path.size() - 9) + ".metal";
}

}  // namespace

void parallel_for_bounded(size_t count, bool parallel, int max_threads, const std::function<void(size_t)>& fn) {
  if (count == 0) return;
  int workers = 1;
  if (parallel && count > 1) {
    if (max_threads > 0) {
      workers = max_threads;
    } else {
      unsigned hw = std::thread::hardware_concurrency();
      workers = std::clamp<int>(hw ? (int)hw : 4, 1, 8);
    }
    workers = (int)std::min<size_t>((size_t)workers, count);
  }
  if (workers <= 1) {
    for (size_t i = 0; i < count; i++) fn(i);
    return;
  }
  std::atomic<size_t> next{0};
  auto run_worker = [&]() {
    for (;;) {
      size_t idx = next.fetch_add(1, std::memory_order_relaxed);
      if (idx >= count) break;
      fn(idx);
    }
  };
  std::vector<std::thread> pool;
  pool.reserve((size_t)(workers - 1));
  for (int t = 0; t < workers - 1; t++) pool.emplace_back(run_worker);
  run_worker();
  for (auto& th : pool) th.join();
}

MetallibResolution resolve_metallib_path(const char* env_path, const std::string& default_metallib,
                                         const std::string& default_source, bool use_precompiled,
                                         const std::function<bool(const std::string&)>& file_exists) {
  const auto exists = [&](const std::string& p) {
    return file_exists ? file_exists(p) : default_file_exists(p);
  };

  MetallibResolution res;
  const bool has_env = env_path != nullptr && env_path[0] != '\0';
  if (has_env) {
    const std::string ep(env_path);
    const bool env_is_bin = ends_with(ep, ".metallib");
    const std::string sib = sibling_metal_source(ep);
    if (!use_precompiled && env_is_bin) {
      if (!sib.empty() && exists(sib)) {
        res.path = sib;
        res.is_binary = false;
        return res;
      }
      if (!default_source.empty() && exists(default_source)) {
        res.path = default_source;
        res.is_binary = false;
        return res;
      }
    }
    if (env_is_bin) {
      if (exists(ep)) {
        res.path = ep;
        res.is_binary = true;
        if (!sib.empty() && exists(sib)) res.fallback_source = sib;
        else if (!default_source.empty() && exists(default_source)) res.fallback_source = default_source;
        return res;
      }
      if (!sib.empty() && exists(sib)) {
        res.path = sib;
        res.is_binary = false;
        return res;
      }
      if (!default_source.empty() && exists(default_source)) {
        res.path = default_source;
        res.is_binary = false;
        return res;
      }
    }
    res.path = ep;
    res.is_binary = env_is_bin;
    return res;
  }

  // No $MACSEEK_METALLIB override: use build-time defaults.
  if (use_precompiled) {
    if (!default_metallib.empty() && ends_with(default_metallib, ".metallib") && exists(default_metallib)) {
      res.path = default_metallib;
      res.is_binary = true;
      if (!default_source.empty() && exists(default_source)) {
        res.fallback_source = default_source;
      } else {
        const std::string sib = sibling_metal_source(default_metallib);
        if (!sib.empty() && exists(sib)) res.fallback_source = sib;
      }
      return res;
    }
    if (!default_source.empty() && exists(default_source)) {
      res.path = default_source;
      res.is_binary = false;
      return res;
    }
    res.path = !default_metallib.empty() ? default_metallib : default_source;
    res.is_binary = ends_with(res.path, ".metallib");
    return res;
  }

  // MACSEEK_PRECOMPILED_METALLIB=0: force source compilation.
  if (!default_source.empty() && exists(default_source)) {
    res.path = default_source;
    res.is_binary = false;
    return res;
  }
  const std::string sib = sibling_metal_source(default_metallib);
  if (!sib.empty() && exists(sib)) {
    res.path = sib;
    res.is_binary = false;
    return res;
  }
  res.path = !default_source.empty() ? default_source : default_metallib;
  res.is_binary = ends_with(res.path, ".metallib");
  return res;
}

bool f32_all_bf16_exact(const uint32_t* src, size_t n_el) {
  uint32_t lo = 0;
  for (size_t i = 0; i < n_el; i++) lo |= (src[i] & 0xFFFFu);
  return lo == 0;
}

bool router_layers_all_bf16_exact(const uint32_t* const* layer_srcs, int n_layers, size_t n_el,
                                  bool parallel, int max_threads) {
  if (n_layers <= 0) return true;
  if (!parallel || n_layers == 1) {
    for (int l = 0; l < n_layers; l++) {
      if (!f32_all_bf16_exact(layer_srcs[l], n_el)) return false;
    }
    return true;
  }
  std::atomic<bool> ok{true};
  parallel_for_bounded((size_t)n_layers, true, max_threads, [&](size_t l) {
    if (!ok.load(std::memory_order_relaxed)) return;
    if (!f32_all_bf16_exact(layer_srcs[l], n_el)) ok.store(false, std::memory_order_relaxed);
  });
  return ok.load(std::memory_order_relaxed);
}

void f32_to_bf16_layer(const uint32_t* src, uint16_t* dst, size_t n_el) {
  for (size_t i = 0; i < n_el; i++) dst[i] = (uint16_t)(src[i] >> 16);
}

void router_f32_to_bf16(const uint32_t* const* layer_srcs, uint16_t* dst_all, int n_layers, size_t n_el,
                        bool parallel, int max_threads) {
  if (n_layers <= 0) return;
  parallel_for_bounded((size_t)n_layers, parallel, max_threads, [&](size_t l) {
    f32_to_bf16_layer(layer_srcs[l], dst_all + l * n_el, n_el);
  });
}

void bf16_to_f32_layer(const uint16_t* src, uint32_t* dst, size_t n_el) {
  for (size_t i = 0; i < n_el; i++) dst[i] = ((uint32_t)src[i]) << 16;
}

uint16_t f32_to_f16_bits(float v) {
#if defined(__FLT16_MANT_DIG__)
  return std::bit_cast<uint16_t>(static_cast<_Float16>(v));
#else
  // IEEE-754 binary32 -> binary16 round-to-nearest-even.
  const uint32_t f = std::bit_cast<uint32_t>(v);
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0) return (uint16_t)(sign | 0x7C00u);  // Inf
    return (uint16_t)(sign | 0x7E00u | (mant >> 13));  // qNaN
  }
  const int unbiased = (int)exp - 127;
  if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);  // overflow -> Inf
  if (unbiased >= -14) {
    // Normal binary16
    const uint32_t h_exp = (uint32_t)(unbiased + 15);
    const uint32_t round_bit = 0x1000u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h_mant = mant >> 13;
    if (rem > round_bit || (rem == round_bit && (h_mant & 1u))) {
      h_mant++;
      if (h_mant == 0x400u) {
        h_mant = 0;
        if (h_exp + 1 >= 31u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((h_exp + 1) << 10));
      }
    }
    return (uint16_t)(sign | (h_exp << 10) | h_mant);
  }
  if (unbiased < -25) return (uint16_t)sign;  // underflow -> +/-0
  // Subnormal binary16
  const uint32_t full_mant = mant | 0x800000u;
  const int shift = -14 - unbiased + 13;  // in [14..24]
  uint32_t h_mant = full_mant >> shift;
  const uint32_t half = 1u << (shift - 1);
  const uint32_t mask = (1u << shift) - 1u;
  const uint32_t rem = full_mant & mask;
  if (rem > half || (rem == half && (h_mant & 1u))) h_mant++;
  return (uint16_t)(sign | h_mant);
#endif
}

static inline void quantize_router_pred_block(const float* x, uint8_t* blk, bool pred_q4) {
  float amax = 0.f;
  for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
  if (pred_q4) {
    const float dd = amax / 7.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const uint16_t h = f32_to_f16_bits(dd);
    std::memcpy(blk, &h, 2);
    for (int i = 0; i < 16; i++) {
      const int q0 = std::clamp((int)std::lround(x[i] * id) + 8, 0, 15);
      const int q1 = std::clamp((int)std::lround(x[16 + i] * id) + 8, 0, 15);
      blk[2 + i] = (uint8_t)(q0 | (q1 << 4));
    }
  } else {
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const uint16_t h = f32_to_f16_bits(dd);
    std::memcpy(blk, &h, 2);
    for (int i = 0; i < 32; i++) ((int8_t*)blk)[2 + i] = (int8_t)std::lround(x[i] * id);
  }
}

void quantize_router_pred_layer(const float* src, uint8_t* dst, int rows, int cols, bool pred_q4) {
  const int nb = cols / 32;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t rb = (size_t)nb * bb;
  for (int r = 0; r < rows; r++) {
    for (int b = 0; b < nb; b++) {
      const float* x = src + (size_t)r * (size_t)cols + (size_t)b * 32;
      uint8_t* blk = dst + (size_t)r * rb + (size_t)b * bb;
      quantize_router_pred_block(x, blk, pred_q4);
    }
  }
}

void quantize_router_pred_layer_bf16(const uint16_t* src, uint8_t* dst, int rows, int cols, bool pred_q4) {
  const int nb = cols / 32;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t rb = (size_t)nb * bb;
  float x[32];
  for (int r = 0; r < rows; r++) {
    for (int b = 0; b < nb; b++) {
      const uint16_t* s = src + (size_t)r * (size_t)cols + (size_t)b * 32;
      for (int i = 0; i < 32; i++) {
        x[i] = std::bit_cast<float>(((uint32_t)s[i]) << 16);
      }
      uint8_t* blk = dst + (size_t)r * rb + (size_t)b * bb;
      quantize_router_pred_block(x, blk, pred_q4);
    }
  }
}

void router_quantize_pred(const float* const* layer_srcs, uint8_t* dst_all, int n_layers, int rows, int cols,
                          bool pred_q4, bool parallel, int max_threads) {
  if (n_layers <= 0) return;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t layer_bytes = (size_t)(cols / 32) * bb * (size_t)rows;
  parallel_for_bounded((size_t)n_layers, parallel, max_threads, [&](size_t l) {
    quantize_router_pred_layer(layer_srcs[l], dst_all + l * layer_bytes, rows, cols, pred_q4);
  });
}

void router_quantize_pred_mixed(const void* const* layer_srcs, const uint8_t* layer_is_bf16, uint8_t* dst_all,
                                int n_layers, int rows, int cols, bool pred_q4, bool parallel, int max_threads) {
  if (n_layers <= 0) return;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t layer_bytes = (size_t)(cols / 32) * bb * (size_t)rows;
  parallel_for_bounded((size_t)n_layers, parallel, max_threads, [&](size_t l) {
    uint8_t* dst = dst_all + l * layer_bytes;
    if (layer_is_bf16 && layer_is_bf16[l]) {
      quantize_router_pred_layer_bf16((const uint16_t*)layer_srcs[l], dst, rows, cols, pred_q4);
    } else {
      quantize_router_pred_layer((const float*)layer_srcs[l], dst, rows, cols, pred_q4);
    }
  });
}

// Bit-exact inline equivalent of (int)std::lround(v) for all finite float v in [-130, 130]
// (proven exhaustively across all 2,248,409,090 IEEE-754 floats in [-130, 130]; avoids 78.64M libm lround calls).
static inline int fast_lround_small(float v) {
  return (int)((double)v + (v >= 0.f ? 0.5 : -0.5));
}

static inline void quantize_router_pred_block_fast(const float* x, uint8_t* blk, bool pred_q4) {
  float amax = 0.f;
  for (int i = 0; i < 32; i++) amax = std::max(amax, std::fabs(x[i]));
  if (pred_q4) {
    const float dd = amax / 7.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const uint16_t h = f32_to_f16_bits(dd);
    std::memcpy(blk, &h, 2);
    for (int i = 0; i < 16; i++) {
      const int q0 = std::clamp(fast_lround_small(x[i] * id) + 8, 0, 15);
      const int q1 = std::clamp(fast_lround_small(x[16 + i] * id) + 8, 0, 15);
      blk[2 + i] = (uint8_t)(q0 | (q1 << 4));
    }
  } else {
    const float dd = amax / 127.f;
    const float id = dd > 0.f ? 1.f / dd : 0.f;
    const uint16_t h = f32_to_f16_bits(dd);
    std::memcpy(blk, &h, 2);
    for (int i = 0; i < 32; i++) ((int8_t*)blk)[2 + i] = (int8_t)fast_lround_small(x[i] * id);
  }
}

bool router_prepare_weights(const float* const* layer_srcs, uint16_t* bf16_dst_all, uint8_t* pred_dst_all,
                            int n_layers, int rows, int cols, bool pred_q4, bool parallel, int max_threads) {
  if (n_layers <= 0) return true;
  const int nb = cols / 32;
  const size_t bb = pred_q4 ? 18 : 34;
  const size_t rb = (size_t)nb * bb;
  const size_t layer_pred_bytes = rb * (size_t)rows;
  const size_t n_el = (size_t)rows * (size_t)cols;
  std::atomic<bool> all_bf16_exact{true};

  parallel_for_bounded((size_t)n_layers, parallel, max_threads, [&](size_t l) {
    const float* src = layer_srcs[l];
    uint16_t* bf16_dst = bf16_dst_all ? (bf16_dst_all + l * n_el) : nullptr;
    uint8_t* pred_dst = pred_dst_all ? (pred_dst_all + l * layer_pred_bytes) : nullptr;
    bool check_bf16 = all_bf16_exact.load(std::memory_order_relaxed);

    for (int r = 0; r < rows; r++) {
      if (check_bf16 && !all_bf16_exact.load(std::memory_order_relaxed)) {
        check_bf16 = false;
      }
      const size_t row_off = (size_t)r * (size_t)cols;
      for (int b = 0; b < nb; b++) {
        const size_t el_off = row_off + (size_t)b * 32;
        const float* x = src + el_off;
        if (check_bf16) {
          uint32_t u32[32];
          std::memcpy(u32, x, sizeof(u32));
          uint32_t lo = 0;
          if (bf16_dst) {
            uint16_t* dst16 = bf16_dst + el_off;
            for (int i = 0; i < 32; i++) {
              lo |= (u32[i] & 0xFFFFu);
              dst16[i] = (uint16_t)(u32[i] >> 16);
            }
          } else {
            for (int i = 0; i < 32; i++) lo |= (u32[i] & 0xFFFFu);
          }
          if (lo != 0) {
            check_bf16 = false;
            all_bf16_exact.store(false, std::memory_order_relaxed);
          }
        }
        if (pred_dst) {
          uint8_t* blk = pred_dst + (size_t)r * rb + (size_t)b * bb;
          quantize_router_pred_block_fast(x, blk, pred_q4);
        }
      }
    }
  });

  return all_bf16_exact.load(std::memory_order_relaxed);
}

const char* routed_quant_kernel_name(GType t) {
  switch (t) {
    case GType::IQ1_S: return "iq1_s";
    case GType::IQ1_M: return "iq1_m";
    case GType::IQ2_XXS: return "iq2_xxs";
    case GType::IQ2_XS: return "iq2_xs";
    case GType::IQ2_S: return "iq2_s";
    case GType::IQ3_XXS: return "iq3_xxs";
    case GType::IQ3_S: return "iq3_s";
    case GType::Q2_K: return "q2_k";
    case GType::Q3_K: return "q3_k";
    case GType::Q4_K: return "q4_k";
    case GType::MXFP4: return "mxfp4";
    case GType::Q1_0: return "q1_0";
    default: return nullptr;
  }
}

std::vector<std::string> warmup_verify_pipelines(const ExpertLayout& layout, int max_k) {
  std::vector<std::string> out;
  std::unordered_set<std::string> seen;
  auto add = [&](std::string name) {
    if (seen.insert(name).second) out.push_back(std::move(name));
  };

  const int lim = std::min(std::max(max_k, 2), 8);
  for (int nt : {2, 4, 6, 8}) {
    if (nt - 2 >= lim) continue;
    for (const char* qt : {"q6_k", "q5_k", "q8_0", "bf16", "f16", "f32"}) {
      add(std::string("q_mv_b_") + qt + "_r1_n" + std::to_string(nt));
      if (nt <= 6) add(std::string("q_mv_b_") + qt + "_r2_n" + std::to_string(nt));
    }
    for (const char* qt : {"q6_k", "q8_0"}) {
      add(std::string("q_moe_gu_s_b_") + qt + "_r1_n" + std::to_string(nt));
      add(std::string("q_moe_down_s_b_") + qt + "_r1_n" + std::to_string(nt));
      if (nt <= 6) {
        add(std::string("q_moe_gu_s_b_") + qt + "_r2_n" + std::to_string(nt));
        add(std::string("q_moe_down_s_b_") + qt + "_r2_n" + std::to_string(nt));
      }
    }
    for (const char* qt : {"q4_0", "q8_0"}) {
      if (nt == 2 || nt == 4) add(std::string("q_mvn_") + qt + "_r2_n" + std::to_string(nt));
    }
  }
  if (lim >= 5) {
    add("q_mvn_q4_0_r1_n8");
    add("q_mvn_q8_0_r1_n8");
  }

  // Derive routed expert quantization kernels directly from ExpertLayout.
  std::vector<const char*> gu_types;
  std::vector<const char*> down_types;
  auto push_unique = [](std::vector<const char*>& vec, const char* name) {
    if (!name) return;
    for (const char* cur : vec) {
      if (std::strcmp(cur, name) == 0) return;
    }
    vec.push_back(name);
  };
  for (const auto& layer : layout.layers) {
    push_unique(gu_types, routed_quant_kernel_name(layer.mat[0].type));
    push_unique(gu_types, routed_quant_kernel_name(layer.mat[1].type));
    push_unique(down_types, routed_quant_kernel_name(layer.mat[2].type));
  }
  const bool moe_gu_um8 = q::moe_gu_um8_from_env();
  for (const char* rq : gu_types) {
    add(std::string("q_moe_gu_t_r_2d_") + rq + "_r2");
    add(std::string("q_moe_gu_t_r_u1_") + rq + "_r2");
    add(std::string("q_moe_gu_t_r_u2_") + rq + "_r2");
    add(std::string("q_moe_gu_t_r_uM_") + rq + "_r1");
    if (moe_gu_um8) add(std::string("q_moe_gu_t_r_uM8_") + rq + "_r1");
  }
  for (const char* rq : down_types) {
    add(std::string("q_moe_down_t_r_b_") + rq + "_r4");
  }

  add("arch_router_fused_f32_n");
  add("arch_router_fused_bf16_n");
  add("arch_hc_step_n");
  add("arch_hc_post_pre_n");
  add("attn_idx_score_dec2_n");
  add("attn_idx_score_dec2_list_n");
  add("attn_dec_cand_union_n");
  add("attn_topk_compact");
  add("attn_topk_final");
  add("attn_topk_compact_u");
  add("attn_topk_final_u");
  return out;
}

// ---- Async slot-guarded arena prefault helpers ----

ArenaPrefaultPlan plan_arena_prefault(const std::vector<ExpertClassInfo>& classes, const ArenaPrefaultConfig& cfg) {
  ArenaPrefaultPlan plan;
  const size_t C = classes.size();
  plan.sync_slots_per_class.assign(C, 0);
  plan.async_slots_per_class.assign(C, 0);

  if (!cfg.prefault || cfg.dry_io || cfg.wired || C == 0) {
    plan.mode = ArenaPrefaultMode::Disabled;
    return plan;
  }

  if (!cfg.async) {
    plan.mode = ArenaPrefaultMode::SyncFull;
    for (size_t c = 0; c < C; c++) {
      const int n = std::max(0, classes[c].n_slots);
      plan.sync_slots_per_class[c] = n;
      plan.sync_bytes += (uint64_t)n * classes[c].slot_bytes;
      plan.total_sync_slots += (size_t)n;
    }
    return plan;
  }

  plan.mode = ArenaPrefaultMode::SyncPrefixAsyncTail;
  const int floor_slots = std::max(0, cfg.min_slots_per_class);
  uint64_t used_bytes = 0;
  uint64_t tail_bytes = 0;
  for (size_t c = 0; c < C; c++) {
    const int n = std::max(0, classes[c].n_slots);
    const int s = std::min(n, floor_slots);
    plan.sync_slots_per_class[c] = s;
    used_bytes += (uint64_t)s * classes[c].slot_bytes;
    tail_bytes += (uint64_t)(n - s) * classes[c].slot_bytes;
  }

  uint64_t rem = cfg.sync_budget_bytes > used_bytes ? (cfg.sync_budget_bytes - used_bytes) : 0;
  if (rem > 0 && tail_bytes > 0) {
    if (rem >= tail_bytes) {
      for (size_t c = 0; c < C; c++) {
        plan.sync_slots_per_class[c] = std::max(0, classes[c].n_slots);
      }
      rem = 0;
    } else {
      // Proportional initial pass weighted by each class's remaining tail bytes.
      const uint64_t initial_rem = rem;
      for (size_t c = 0; c < C; c++) {
        const int n = std::max(0, classes[c].n_slots);
        const int tail = n - plan.sync_slots_per_class[c];
        const uint64_t sb = classes[c].slot_bytes;
        if (tail <= 0 || sb == 0) continue;
        const uint64_t c_tail_bytes = (uint64_t)tail * sb;
        const uint64_t share_bytes = (uint64_t)((double)initial_rem * ((double)c_tail_bytes / (double)tail_bytes));
        const uint64_t add = std::min<uint64_t>((uint64_t)tail, std::min(share_bytes, rem) / sb);
        plan.sync_slots_per_class[c] += (int)add;
        rem -= add * sb;
      }
      // Greedy cleanup pass: assign leftover budget 1 slot at a time to lowest fill-ratio eligible class.
      while (rem > 0) {
        int best = -1;
        for (size_t c = 0; c < C; c++) {
          const int n = std::max(0, classes[c].n_slots);
          const uint64_t sb = classes[c].slot_bytes;
          if (plan.sync_slots_per_class[c] >= n || sb == 0 || sb > rem) continue;
          if (best < 0) {
            best = (int)c;
          } else {
            const uint64_t lhs = (uint64_t)plan.sync_slots_per_class[c] * (uint64_t)std::max(1, classes[best].n_slots);
            const uint64_t rhs = (uint64_t)plan.sync_slots_per_class[best] * (uint64_t)std::max(1, n);
            if (lhs < rhs) best = (int)c;
          }
        }
        if (best < 0) break;
        plan.sync_slots_per_class[best]++;
        rem -= classes[best].slot_bytes;
      }
    }
  }

  for (size_t c = 0; c < C; c++) {
    const int n = std::max(0, classes[c].n_slots);
    const int s = std::clamp(plan.sync_slots_per_class[c], 0, n);
    const int a = n - s;
    plan.sync_slots_per_class[c] = s;
    plan.async_slots_per_class[c] = a;
    plan.sync_bytes += (uint64_t)s * classes[c].slot_bytes;
    plan.async_bytes += (uint64_t)a * classes[c].slot_bytes;
    plan.total_sync_slots += (size_t)s;
    plan.total_async_slots += (size_t)a;
  }

  if (plan.total_async_slots > 0) {
    const int clamped_threads = std::clamp(cfg.bg_threads, 1, 8);
    plan.bg_threads = (int)std::min<size_t>((size_t)clamped_threads, plan.total_async_slots);
  }
  return plan;
}

PrefaultStopReason check_prefault_memory_pressure(const MemStatus& baseline, const MemStatus& current,
                                                  uint64_t headroom_bytes, uint64_t swap_slack_bytes) {
  if (current.swap_used > baseline.swap_used && (current.swap_used - baseline.swap_used) > swap_slack_bytes) {
    return PrefaultStopReason::SwapGrew;
  }
  if (headroom_bytes > 0 && current.available < headroom_bytes) {
    return PrefaultStopReason::LowAvailableMemory;
  }
  return PrefaultStopReason::None;
}

bool prefault_touch_pages(char* base, size_t bytes, size_t page_bytes, const std::atomic<bool>& cancel_flag,
                          size_t cancel_check_pages) {
  if (!base || bytes == 0 || page_bytes == 0) return !cancel_flag.load(std::memory_order_acquire);
  volatile char* p = base;
  const size_t check_every = cancel_check_pages > 0 ? cancel_check_pages : 64;
  size_t pages_since_check = 0;
  for (size_t off = 0; off < bytes; off += page_bytes) {
    if (pages_since_check >= check_every) {
      if (cancel_flag.load(std::memory_order_acquire)) return false;
      pages_since_check = 0;
    }
    p[off] = 0;
    pages_since_check++;
  }
  return !cancel_flag.load(std::memory_order_acquire);
}

void ArenaPrefaultScheduler::init(const std::vector<ExpertClassInfo>& classes, const ArenaPrefaultPlan& plan) {
  n_classes_ = (int)classes.size();
  next_class_ = 0;
  in_progress_ = 0;
  halted_ = false;
  cancelled_.store(false, std::memory_order_release);
  stats_ = ArenaPrefaultStats{};

  size_t total_slots = 0;
  for (const auto& ci : classes) total_slots += (size_t)std::max(0, ci.n_slots);
  slot_state_.assign(total_slots, SlotPrefaultState::Untouched);

  size_t base = 0;
  size_t sync_total = 0;
  size_t async_total = 0;
  for (size_t c = 0; c < classes.size(); c++) {
    const size_t n = (size_t)std::max(0, classes[c].n_slots);
    const size_t sync_n =
        c < plan.sync_slots_per_class.size() ? std::min<size_t>(n, (size_t)std::max(0, plan.sync_slots_per_class[c])) : 0;
    for (size_t i = 0; i < sync_n; i++) {
      slot_state_[base + i] = SlotPrefaultState::Touched;
    }
    sync_total += sync_n;
    async_total += (n - sync_n);
    base += n;
  }
  remaining_untouched_ = async_total;
  stats_.sync_slots_touched = sync_total;
  if (remaining_untouched_ == 0) {
    halted_ = true;
    stats_.stop_reason = PrefaultStopReason::Completed;
  }
}

bool ArenaPrefaultScheduler::claim_next_locked(std::vector<std::vector<int>>& free_lists, int& out_class,
                                               int& out_slot) {
  if (cancelled_.load(std::memory_order_acquire)) {
    if (stats_.stop_reason == PrefaultStopReason::None) stats_.stop_reason = PrefaultStopReason::Cancelled;
    return false;
  }
  if (halted_ || remaining_untouched_ == 0 || n_classes_ <= 0) {
    if (stats_.stop_reason == PrefaultStopReason::None) stats_.stop_reason = PrefaultStopReason::Completed;
    return false;
  }

  const int C = std::min(n_classes_, (int)free_lists.size());
  for (int step = 0; step < C; step++) {
    const int c = (next_class_ + step) % C;
    auto& fl = free_lists[(size_t)c];
    // Scan from the high-index end (index 0 forward); take_slot_locked pops from back() (low-index end).
    for (size_t i = 0; i < fl.size(); i++) {
      const int s = fl[i];
      if (s < 0 || (size_t)s >= slot_state_.size()) continue;
      if (slot_state_[(size_t)s] != SlotPrefaultState::Untouched) continue;
      fl.erase(fl.begin() + (ptrdiff_t)i);
      slot_state_[(size_t)s] = SlotPrefaultState::Claimed;
      in_progress_++;
      stats_.async_slots_claimed++;
      next_class_ = (c + 1) % C;
      out_class = c;
      out_slot = s;
      return true;
    }
  }

  // No untouched slots remain in free_lists: remaining untouched slot IDs are either in progress or were consumed
  // by demand/static preloads and are absent from free_lists. Finalize cleanly once no worker owns a slot.
  if (in_progress_ == 0) {
    remaining_untouched_ = 0;
    halted_ = true;
    if (stats_.stop_reason == PrefaultStopReason::None) stats_.stop_reason = PrefaultStopReason::Completed;
  }
  return false;
}

void ArenaPrefaultScheduler::release_slot_locked(std::vector<std::vector<int>>& free_lists, int cls, int slot,
                                                 bool completed) {
  if (in_progress_ > 0) in_progress_--;
  if (slot >= 0 && (size_t)slot < slot_state_.size()) {
    if (completed) {
      slot_state_[(size_t)slot] = SlotPrefaultState::Touched;
      if (remaining_untouched_ > 0) remaining_untouched_--;
      stats_.async_slots_completed++;
    } else {
      slot_state_[(size_t)slot] = SlotPrefaultState::Untouched;
    }
  }
  if (cls >= 0 && (size_t)cls < free_lists.size()) {
    // Push to back() so take_slot_locked prefers freshly prefaulted slots.
    free_lists[(size_t)cls].push_back(slot);
  }
}

bool ArenaPrefaultScheduler::check_and_record_pressure_locked(const MemStatus& baseline, const MemStatus& current,
                                                              uint64_t headroom_bytes, uint64_t swap_slack_bytes) {
  stats_.pressure_checks++;
  const PrefaultStopReason reason =
      check_prefault_memory_pressure(baseline, current, headroom_bytes, swap_slack_bytes);
  if (reason != PrefaultStopReason::None) {
    halted_ = true;
    if (stats_.stop_reason == PrefaultStopReason::None) stats_.stop_reason = reason;
    return false;
  }
  return true;
}

void ArenaPrefaultScheduler::finalize_locked() {
  if (stats_.stop_reason != PrefaultStopReason::None) return;
  if (cancelled_.load(std::memory_order_acquire)) {
    stats_.stop_reason = PrefaultStopReason::Cancelled;
  } else if (halted_ || in_progress_ == 0) {
    stats_.stop_reason = PrefaultStopReason::Completed;
  }
}

void run_arena_prefault_worker(
    ArenaPrefaultScheduler& sched, std::mutex& mu, std::condition_variable& cv,
    std::vector<std::vector<int>>& free_lists,
    const std::function<bool(int cls, int slot, const std::atomic<bool>& cancel_flag)>& touch_slot_fn,
    const MemStatus& baseline_mem, const std::function<MemStatus()>& mem_probe_fn, uint64_t headroom_bytes,
    uint64_t swap_slack_bytes, int pressure_check_interval) {
  int local_done = 0;
  for (;;) {
    int cls = -1;
    int slot = -1;
    {
      std::lock_guard<std::mutex> g(mu);
      if (!sched.claim_next_locked(free_lists, cls, slot)) {
        sched.finalize_locked();
        return;
      }
    }

    const bool completed = touch_slot_fn ? touch_slot_fn(cls, slot, sched.cancel_flag()) : !sched.is_cancelled();

    bool do_pressure_check = false;
    {
      std::lock_guard<std::mutex> g(mu);
      sched.release_slot_locked(free_lists, cls, slot, completed);
      cv.notify_all();
      if (!completed || sched.is_cancelled()) {
        sched.finalize_locked();
        return;
      }
      local_done++;
      if (mem_probe_fn && pressure_check_interval > 0 && (local_done % pressure_check_interval == 0)) {
        do_pressure_check = true;
      }
    }

    if (do_pressure_check) {
      const MemStatus current = mem_probe_fn();
      std::lock_guard<std::mutex> g(mu);
      if (!sched.check_and_record_pressure_locked(baseline_mem, current, headroom_bytes, swap_slack_bytes)) {
        sched.finalize_locked();
        cv.notify_all();
        return;
      }
    }
  }
}

}  // namespace ms
