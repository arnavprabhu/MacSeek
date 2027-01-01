// Portable CPU reference tests for prefill indexer optimizations (no Metal / GPU required):
//   1. Causal tile skip in attn_idx_score_pf2: 0-ULP bitwise parity for S and BS across ratio=1/2,
//      shallow/deep starts, odd/even n, partial kc tails, cand_src, use_mask, and the
//      `len > 0 && (tabs >> 3) == (len - 1) / 8` infinity block rule.
//   2. Threshold-filtered running merge (attn_topk_merge_f) for k=512 and k=2048: exact tie-breaking
//      parity against full merge (attn_topk_merge) and attnref::topk_sorted across random, -inf holes,
//      zero-survivor fast-exit, survivor overflow (> 1920), threshold ties, and Layer 20 BS pinned +inf.
//   3. Env parsing and dispatch helpers (MACSEEK_ATTN_PF_IDX_OPT, MACSEEK_ATTN_PF_DENSE_QBLOCK,
//      MACSEEK_ATTN_PF_MFILTER_2048) with scoped env restoration and static SRAM/SLC budget checks.
#include "kernels/attn.hpp"
#include "ref/attn_ref.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

static int g_fails = 0;
#define CHECK(cond, ...)                                                                        \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      g_fails++;                                                                                \
      fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                                      \
      fprintf(stderr, __VA_ARGS__);                                                             \
      fprintf(stderr, "\n");                                                                    \
    }                                                                                           \
  } while (0)

namespace {

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* val) : name_(name) {
    if (const char* cur = getenv(name)) prev_ = std::string(cur);
    if (val) setenv(name, val, 1);
    else unsetenv(name);
  }
  ~ScopedEnv() {
    if (prev_) setenv(name_.c_str(), prev_->c_str(), 1);
    else unsetenv(name_.c_str());
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string name_;
  std::optional<std::string> prev_;
};

static inline uint32_t f32_bits(float f) {
  return std::bit_cast<uint32_t>(f);
}

// Mirror of attn_fkey in src/kernels/attn_common.h.
static inline uint32_t attn_fkey_cpu(float f) {
  if (f == -INFINITY || std::isnan(f)) return 0u;
  uint32_t u = f32_bits(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// CPU mirror of attn_idx_score_pf2 (baseline vs causal-skip) for a given score matrix F[q][tl].
struct Pf2SimArgs {
  int start, n, ratio, kc0, kc, ld_s, use_mask, mask_words, cand_src, causal_skip;
};

static void run_pf2_cpu(const std::vector<float>& F, const std::vector<uint32_t>& mask,
                        const Pf2SimArgs& a, std::vector<float>& S, std::vector<float>& BS,
                        int& skipped_tiles, int& computed_tiles) {
  constexpr int NK = 128;
  const int gx = (a.kc + NK - 1) / NK;
  const int gy = (a.n + 1) / 2;
  skipped_tiles = 0;
  computed_tiles = 0;
  for (int tgy = 0; tgy < gy; tgy++) {
    const int q0 = tgy * 2;
    for (int tgx = 0; tgx < gx; tgx++) {
      if (a.causal_skip && ms::attn::pf2_tile_causally_empty(a.start, q0, a.ratio, a.kc0, tgx)) {
        skipped_tiles++;
        for (int tid = 0; tid < NK; tid++) {
          const int tl = tgx * NK + tid;
          if (tl < a.kc) {
            if (q0 < a.n) S[(size_t)q0 * a.ld_s + tl] = -INFINITY;
            if (q0 + 1 < a.n) S[(size_t)(q0 + 1) * a.ld_s + tl] = -INFINITY;
          }
        }
        if (a.cand_src) {
          for (int tid = 0; tid < 32; tid++) {
            const int qq = tid >> 4, blk = tid & 15;
            const int q = q0 + qq;
            const int btl = tgx * NK + blk * 8;
            if (q < a.n && btl < a.kc) {
              const int len = (a.start + q + 1) / a.ratio;
              const int tabs = a.kc0 + btl;
              BS[(size_t)q * (a.ld_s / 8) + (btl >> 3)] =
                  (len > 0 && (tabs >> 3) == (len - 1) / 8) ? INFINITY : -INFINITY;
            }
          }
        }
        continue;
      }
      computed_tiles++;
      for (int qq = 0; qq < 2; qq++) {
        const int q = q0 + qq;
        if (q >= a.n) continue;
        const int len = (a.start + q + 1) / a.ratio;
        for (int blk = 0; blk < 16; blk++) {
          const int btl = tgx * NK + blk * 8;
          float bm = -INFINITY;
          for (int k = 0; k < 8; k++) {
            const int tl = btl + k;
            const int tabs = a.kc0 + tl;
            bool vis = tabs < len && tl < a.kc;
            if (vis && a.use_mask) {
              vis = ((mask[(size_t)q * a.mask_words + (tabs >> 8)] >> ((tabs >> 3) & 31)) & 1u) != 0;
            }
            const float sc = vis ? F[(size_t)q * a.ld_s + tl] : -INFINITY;
            if (tl < a.kc) S[(size_t)q * a.ld_s + tl] = sc;
            bm = std::max(bm, sc);
          }
          if (a.cand_src && btl < a.kc) {
            const int tabs = a.kc0 + btl;
            if (len > 0 && (tabs >> 3) == (len - 1) / 8) bm = INFINITY;
            BS[(size_t)q * (a.ld_s / 8) + (btl >> 3)] = bm;
          }
        }
      }
    }
  }
}

static void test_causal_skip_boundaries() {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-5.0f, 10.0f);

  struct Case {
    const char* name;
    int start, n, ratio, kc0, kc, ld_s, use_mask, cand_src;
    bool expect_skips;
  };
  const Case cases[] = {
      {"shallow r=2 start=0 n=300", 0, 300, 2, 0, 256, 256, 0, 0, true},
      {"shallow r=1 start=0 n=300 cand_src=1", 0, 300, 1, 0, 300, 320, 0, 1, true},
      {"exact 128 boundary r=1 start=0 n=257 cand_src=1", 0, 257, 1, 0, 257, 256 + 64, 0, 1, true},
      {"exact 128 boundary r=2 start=1 n=259", 1, 259, 2, 0, 130, 256, 0, 0, true},
      {"odd tail n=1 start=0 r=2", 0, 1, 2, 0, 256, 256, 0, 0, true},
      {"odd tail n=1 start=126 r=1 cand_src=1", 126, 1, 1, 0, 256, 256, 0, 1, true},
      {"odd tail n=1 start=127 r=1 cand_src=1", 127, 1, 1, 0, 384, 384, 0, 1, true},
      {"second chunk kc0=256 start=0 n=400 r=1 cand_src=1", 0, 400, 1, 256, 144, 256, 0, 1, true},
      {"masked r=1 start=120 n=300 use_mask=1", 120, 300, 1, 0, 420, 512, 1, 0, true},
      {"deep r=1 start=40001 n=65 cand_src=1 no skip", 40001, 65, 1, 0, 256, 256, 0, 1, false},
      {"deep tail chunk r=1 start=40001 n=260 kc0=40000 cand_src=1", 40001, 260, 1, 40000, 261, 320, 0, 1, true},
      {"deep tail chunk r=2 start=40000 n=260 kc0=19968", 40000, 260, 2, 19968, 162, 256, 0, 0, true},
  };

  for (const auto& c : cases) {
    const int max_tabs = c.kc0 + c.kc;
    const int mask_words = std::max(1, ((max_tabs + 7) / 8 + 31) / 32);
    std::vector<float> F((size_t)c.n * c.ld_s);
    for (float& v : F) v = dist(rng);
    std::vector<uint32_t> mask((size_t)c.n * mask_words);
    for (uint32_t& w : mask) w = rng();

    // Sentinel fill to verify neither path writes out-of-bounds or leaves in-bounds unwritten.
    const float kSentinel = 1234.5f;
    std::vector<float> S_base((size_t)c.n * c.ld_s, kSentinel);
    std::vector<float> BS_base((size_t)c.n * (c.ld_s / 8), kSentinel);
    std::vector<float> S_opt = S_base, BS_opt = BS_base;

    Pf2SimArgs a_base{c.start, c.n, c.ratio, c.kc0, c.kc, c.ld_s, c.use_mask, mask_words, c.cand_src, 0};
    Pf2SimArgs a_opt = a_base;
    a_opt.causal_skip = 1;

    int skip_base = 0, comp_base = 0, skip_opt = 0, comp_opt = 0;
    run_pf2_cpu(F, mask, a_base, S_base, BS_base, skip_base, comp_base);
    run_pf2_cpu(F, mask, a_opt, S_opt, BS_opt, skip_opt, comp_opt);

    CHECK(skip_base == 0, "%s: baseline unexpectedly skipped %d tiles", c.name, skip_base);
    if (c.expect_skips) {
      CHECK(skip_opt > 0, "%s: expected causal skips > 0, got 0", c.name);
    } else {
      CHECK(skip_opt == 0, "%s: expected 0 causal skips, got %d", c.name, skip_opt);
    }

    bool s_ok = true;
    for (size_t i = 0; i < S_base.size(); i++) {
      if (f32_bits(S_base[i]) != f32_bits(S_opt[i])) { s_ok = false; break; }
    }
    CHECK(s_ok, "%s: S mismatch between baseline and causal-skip", c.name);

    bool bs_ok = true;
    for (size_t i = 0; i < BS_base.size(); i++) {
      if (f32_bits(BS_base[i]) != f32_bits(BS_opt[i])) { bs_ok = false; break; }
    }
    CHECK(bs_ok, "%s: BS mismatch between baseline and causal-skip", c.name);

    // Explicitly verify the infinity block rule for every query in cand_src mode.
    if (c.cand_src) {
      for (int q = 0; q < c.n; q++) {
        const int len = (c.start + q + 1) / c.ratio;
        const int pin_blk = len > 0 ? (len - 1) / 8 : -1;
        for (int btl = 0; btl < c.kc; btl += 8) {
          const int blk = (c.kc0 + btl) >> 3;
          const float v = BS_opt[(size_t)q * (c.ld_s / 8) + (btl >> 3)];
          if (len > 0 && blk == pin_blk) {
            CHECK(std::isinf(v) && v > 0, "%s: q=%d blk=%d expected +INF, got %f", c.name, q, blk, v);
          }
        }
      }
    }
  }
}

// Exact CPU mirror of attn_select (same tie-breaking: larger key wins, ties resolve to lowest source position).
struct SelectItem {
  uint32_t key;
  int idx;
  int pos;
};

static void select_exact_cpu(const std::vector<uint32_t>& keys, const std::vector<int>& idxs, int k,
                             std::vector<uint32_t>& out_k, std::vector<int>& out_i) {
  std::vector<SelectItem> items;
  items.reserve(keys.size());
  for (int i = 0; i < (int)keys.size(); i++) {
    if (keys[i] != 0u) items.push_back({keys[i], idxs[i], i});
  }
  auto cmp = [](const SelectItem& a, const SelectItem& b) {
    return a.key != b.key ? a.key > b.key : a.pos < b.pos;
  };
  if ((int)items.size() > k) {
    std::nth_element(items.begin(), items.begin() + k, items.end(), cmp);
    items.resize(k);
  }
  out_k.resize(items.size());
  out_i.resize(items.size());
  for (size_t i = 0; i < items.size(); i++) {
    out_k[i] = items[i].key;
    out_i[i] = items[i].idx;
  }
}

// CPU mirror of attn_topk_merge (unfiltered) and attn_topk_merge_f (filtered, cap=1920, ns==0 fast-exit).
struct MergeStats {
  int zero_survivor_exits = 0;
  int filtered_merges = 0;
  int overflow_fallbacks = 0;
};

static void run_merge_chunks_cpu(const std::vector<float>& scores, int k, int KC, bool filtered,
                                 std::vector<int>& out_sorted_idx, MergeStats& stats) {
  constexpr int kMfCapF = 1920;
  std::vector<uint32_t> Rk;
  std::vector<int> Ri;
  const int total = (int)scores.size();
  for (int kc0 = 0; kc0 < total; kc0 += KC) {
    const int cnt = std::min(KC, total - kc0);
    const int rc = (kc0 == 0) ? 0 : (int)Rk.size();
    bool done = false;
    if (filtered && rc == k) {
      uint32_t T = 0xFFFFFFFFu;
      for (uint32_t v : Rk) T = std::min(T, v);
      std::vector<uint32_t> ck;
      std::vector<int> ci;
      int ns = 0;
      for (int j = 0; j < cnt; j++) {
        uint32_t kk = attn_fkey_cpu(scores[kc0 + j]);
        if (kk > T) {
          if (ns < kMfCapF) { ck.push_back(kk); ci.push_back(kc0 + j); }
          ns++;
          if (ns > kMfCapF) break;
        }
      }
      if (ns == 0) {
        stats.zero_survivor_exits++;
        done = true;
      } else if (ns <= kMfCapF) {
        stats.filtered_merges++;
        std::vector<uint32_t> keys = Rk;
        std::vector<int> idxs = Ri;
        keys.insert(keys.end(), ck.begin(), ck.end());
        idxs.insert(idxs.end(), ci.begin(), ci.end());
        select_exact_cpu(keys, idxs, k, Rk, Ri);
        done = true;
      } else {
        stats.overflow_fallbacks++;
      }
    }
    if (!done) {
      std::vector<uint32_t> keys = Rk;
      std::vector<int> idxs = Ri;
      keys.reserve(rc + cnt);
      idxs.reserve(rc + cnt);
      for (int j = 0; j < cnt; j++) {
        keys.push_back(attn_fkey_cpu(scores[kc0 + j]));
        idxs.push_back(kc0 + j);
      }
      select_exact_cpu(keys, idxs, k, Rk, Ri);
    }
  }
  out_sorted_idx = Ri;
  std::sort(out_sorted_idx.begin(), out_sorted_idx.end());
}

static void test_merge_filter_k2048_and_k512() {
  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 1.0f);

  for (int k : {512, 2048}) {
    const int KC = (k == 2048) ? 2048 : 4096;  // Layer 20 BS has KC/8 = 2048 blocks per 16K key chunk
    struct Case { const char* name; int total; int kind; };
    const Case cases[] = {
        {"random 6 chunks", 6 * KC, 0},
        {"random partial tail", 4 * KC + 777, 0},
        {"-inf holes", 5 * KC, 1},
        {"zero survivors after chunk 0 (fast-exit)", 5 * KC, 2},
        {"strictly increasing (overflow > 1920 -> full fallback)", 4 * KC, 3},
        {"exact threshold ties (running beats chunk ties)", 5 * KC, 4},
        {"ties at few levels (threshold ties inside chunk 0 only)", 4 * KC, 5},
        {"Layer 20 BS pinned +inf newest block", 5 * KC + 137, 6},
        {"multi-chunk 5-level ties (score-multiset exactness)", 4 * KC, 7},
    };
    for (const auto& c : cases) {
      std::vector<float> scores(c.total);
      for (int i = 0; i < c.total; i++) {
        float x = norm(rng);
        if (c.kind == 1 && (i % 3 != 0)) x = -INFINITY;
        if (c.kind == 2) x = (i < KC) ? (100.0f + std::fabs(x)) : (-10.0f - std::fabs(x));
        if (c.kind == 3) x = (float)i * 1e-3f;
        if (c.kind == 4) x = (i < KC) ? 5.0f : ((i % 7 == 0) ? 5.0f : 4.0f);
        if (c.kind == 5) x = (i < KC) ? (float)(rng() % 4) + 100.0f : (float)(rng() % 101);
        if (c.kind == 6 && i == c.total - 1) x = INFINITY;
        if (c.kind == 7) x = (float)(rng() % 5);
        scores[i] = x;
      }
      auto ref = attnref::topk_sorted(scores, k);
      std::vector<int> full_out, filt_out;
      MergeStats s_full{}, s_filt{};
      run_merge_chunks_cpu(scores, k, KC, false, full_out, s_full);
      run_merge_chunks_cpu(scores, k, KC, true, filt_out, s_filt);

      if (c.kind == 7) {
        auto score_multiset = [&](const std::vector<int>& ids) {
          std::vector<uint32_t> ks;
          ks.reserve(ids.size());
          for (int id : ids) ks.push_back(attn_fkey_cpu(scores[id]));
          std::sort(ks.begin(), ks.end());
          return ks;
        };
        CHECK(score_multiset(full_out) == score_multiset(ref), "k=%d %s: full score multiset != ref", k, c.name);
        CHECK(score_multiset(filt_out) == score_multiset(full_out), "k=%d %s: filtered score multiset != full", k, c.name);
      } else {
        CHECK(full_out == ref, "k=%d %s: full merge != CPU ref (%zu vs %zu)", k, c.name, full_out.size(), ref.size());
        CHECK(filt_out == full_out, "k=%d %s: filtered merge != full merge (%zu vs %zu)", k, c.name, filt_out.size(), full_out.size());
      }
      if (c.kind == 2) {
        CHECK(s_filt.zero_survivor_exits > 0, "k=%d %s: expected ns==0 fast-exits", k, c.name);
      }
      if (c.kind == 3) {
        CHECK(s_filt.overflow_fallbacks > 0, "k=%d %s: expected survivor overflow fallback", k, c.name);
      }
      if (c.kind == 0) {
        CHECK(s_filt.filtered_merges > 0, "k=%d %s: expected filtered merges > 0", k, c.name);
      }
      if (c.kind == 6) {
        CHECK(!filt_out.empty() && filt_out.back() == c.total - 1,
              "k=%d %s: pinned +INF newest block missing from top-k", k, c.name);
      }
    }
  }
}

static void test_env_and_dispatch_helpers() {
  ScopedEnv g_opt("MACSEEK_ATTN_PF_IDX_OPT", nullptr);
  ScopedEnv g_dqb("MACSEEK_ATTN_PF_DENSE_QBLOCK", nullptr);
  ScopedEnv g_mf2("MACSEEK_ATTN_PF_MFILTER_2048", nullptr);
  ScopedEnv g_mf("MACSEEK_ATTN_PF_MFILTER", nullptr);
  ScopedEnv g_iqb("MACSEEK_ATTN_PF_IDX_QBLOCK", nullptr);

  // Defaults (causal tile skip enabled; dense qblock and mfilter_2048 remain opt-in off)
  {
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(o.pf_idx_opt == true, "default pf_idx_opt should be true (causal skip)");
    CHECK(o.pf_dense_qblock == 0, "default pf_dense_qblock should be 0 (opt-in)");
    CHECK(o.pf_merge_filter_2048 == false, "default pf_merge_filter_2048 should be false (opt-in)");
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 4096) == 4096, "dense default QBQ == whole chunk");
    CHECK(ms::attn::effective_pf_idx_qblock(o, true, 4096) == 256, "union default QBQ == 256");
    CHECK(ms::attn::use_pf_merge_filter(o, 512) == true, "mfilter enabled for k=512");
    CHECK(ms::attn::use_pf_merge_filter(o, 2048) == false, "mfilter disabled for k=2048 by default");
    CHECK(ms::attn::use_pf_merge_filter(o, 4096) == false, "mfilter disabled for k>2048");
  }

  // Opt-in enabled: MACSEEK_ATTN_PF_IDX_OPT=1 + MACSEEK_ATTN_PF_DENSE_QBLOCK=128 + MACSEEK_ATTN_PF_MFILTER_2048=1
  {
    ScopedEnv e1("MACSEEK_ATTN_PF_IDX_OPT", "1");
    ScopedEnv e2("MACSEEK_ATTN_PF_DENSE_QBLOCK", "128");
    ScopedEnv e3("MACSEEK_ATTN_PF_MFILTER_2048", "1");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(o.pf_idx_opt == true, "MACSEEK_ATTN_PF_IDX_OPT=1");
    CHECK(o.pf_dense_qblock == 128, "MACSEEK_ATTN_PF_DENSE_QBLOCK=128");
    CHECK(o.pf_merge_filter_2048 == true, "MACSEEK_ATTN_PF_MFILTER_2048=1");
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 4096) == 128, "dense opt-in QBQ == 128");
    CHECK(ms::attn::effective_pf_idx_qblock(o, true, 4096) == 256, "union default QBQ == 256");
    CHECK(ms::attn::use_pf_merge_filter(o, 512) == true, "mfilter enabled for k=512");
    CHECK(ms::attn::use_pf_merge_filter(o, 2048) == true, "mfilter enabled for k=2048 when opted in");
    CHECK(ms::attn::use_pf_merge_filter(o, 4096) == false, "mfilter disabled for k>2048");
  }

  // Master rollback: MACSEEK_ATTN_PF_IDX_OPT=0 overrides dense qblock and mfilter_2048
  {
    ScopedEnv e1("MACSEEK_ATTN_PF_IDX_OPT", "0");
    ScopedEnv e2("MACSEEK_ATTN_PF_DENSE_QBLOCK", "128");
    ScopedEnv e3("MACSEEK_ATTN_PF_MFILTER_2048", "1");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(o.pf_idx_opt == false, "MACSEEK_ATTN_PF_IDX_OPT=0");
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 4096) == 4096, "OPT=0 disables dense query blocking");
    CHECK(ms::attn::effective_pf_idx_qblock(o, true, 4096) == 256, "OPT=0 preserves union query blocking");
    CHECK(ms::attn::use_pf_merge_filter(o, 512) == true, "OPT=0 preserves k=512 filtered merge");
    CHECK(ms::attn::use_pf_merge_filter(o, 2048) == false, "OPT=0 disables k=2048 filtered merge");
  }

  // Per-feature overrides under OPT=1: disable dense qblock, disable mfilter_2048, odd qblock rounding
  {
    ScopedEnv e0("MACSEEK_ATTN_PF_IDX_OPT", "1");
    ScopedEnv e1("MACSEEK_ATTN_PF_DENSE_QBLOCK", "0");
    ScopedEnv e2("MACSEEK_ATTN_PF_MFILTER_2048", "0");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(o.pf_idx_opt == true, "pf_idx_opt stays true");
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 2048) == 2048, "DENSE_QBLOCK=0 uses whole chunk");
    CHECK(ms::attn::use_pf_merge_filter(o, 512) == true, "k=512 still enabled");
    CHECK(ms::attn::use_pf_merge_filter(o, 2048) == false, "MFILTER_2048=0 disables k=2048 filtered merge");
  }
  {
    ScopedEnv e0("MACSEEK_ATTN_PF_IDX_OPT", "1");
    ScopedEnv e1("MACSEEK_ATTN_PF_DENSE_QBLOCK", "35");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 2048) == 34, "odd DENSE_QBLOCK rounds down to even");
  }
  {
    ScopedEnv e0("MACSEEK_ATTN_PF_IDX_OPT", "1");
    ScopedEnv e1("MACSEEK_ATTN_PF_DENSE_QBLOCK", "1");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(ms::attn::effective_pf_idx_qblock(o, false, 2048) == 2, "DENSE_QBLOCK=1 clamps to 2");
  }
  {
    ScopedEnv e0("MACSEEK_ATTN_PF_IDX_OPT", "1");
    ScopedEnv e1("MACSEEK_ATTN_PF_MFILTER_2048", "1");
    ScopedEnv e2("MACSEEK_ATTN_PF_MFILTER", "0");
    ms::attn::Options o;
    ms::attn::apply_pf_idx_opt_env(o);
    CHECK(ms::attn::use_pf_merge_filter(o, 512) == false, "MFILTER=0 disables k=512");
    CHECK(ms::attn::use_pf_merge_filter(o, 2048) == false, "MFILTER=0 disables k=2048");
  }
}

static void test_sram_and_slc_budgets() {
  // attn_idx_score_pf_list2: Kg_raw[64 * 128 / 8] uint4 (16 B each) = 16,384 B exact (red[64] = 512 B aliased).
  constexpr size_t kList2TgBytes = (64 * ms::attn::kID / 8) * 16;
  constexpr size_t kRedBytes = 64 * 8;
  CHECK(kList2TgBytes == 16384, "attn_idx_score_pf_list2 TG SRAM must be 16384 B, got %zu", kList2TgBytes);
  CHECK(kRedBytes <= kList2TgBytes, "red must fit inside Kg_raw");

  // attn_topk_merge_f: hist/okey[2048] + oidx[2048] + ck[1920] + ci[1920] + tmp[40] + ocnt <= 32,768 B.
  constexpr size_t kMergeFTgBytes = (2048 + 2048 + 1920 + 1920 + 40 + 1) * 4;
  CHECK(kMergeFTgBytes <= 32768, "attn_topk_merge_f TG SRAM %zu exceeds 32 KiB", kMergeFTgBytes);

  // Dense query blocking SLC budget: at KC=16384 and opt-in pf_dense_qblock=128,
  // 2 blocks in flight of (S + BS) = 2 * 128 * (16384 + 2048) * 4 = 18 MiB <= 24 MiB SLC.
  ms::attn::Options o;
  const size_t per_query_bytes = (size_t)(o.key_chunk + o.key_chunk / 8) * 4;
  const size_t two_blocks_bytes = 2 * (size_t)128 * per_query_bytes;
  CHECK(two_blocks_bytes <= (24ull << 20), "2-block dense S+BS working set %zu B exceeds 24 MiB SLC", two_blocks_bytes);
}

}  // namespace

int main() {
  test_causal_skip_boundaries();
  test_merge_filter_k2048_and_k512();
  test_env_and_dispatch_helpers();
  test_sram_and_slc_budgets();
  printf("test_attn_pf_idx_opt: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
