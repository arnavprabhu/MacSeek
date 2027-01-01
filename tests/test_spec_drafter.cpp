// Pure-CPU unit tests for ms::ds41::SpecDrafter (no Metal, no GGUF model files).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include "model/spec_drafter.hpp"
#include "tok/tokenizer.hpp"

using namespace ms;
using ms::ds41::SpecDrafter;

static int g_fail = 0, g_pass = 0;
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
#define CHECK_NEAR(a, b, eps)                                                          \
  do {                                                                                 \
    double _a = (double)(a);                                                           \
    double _b = (double)(b);                                                           \
    if (std::fabs(_a - _b) <= (double)(eps)) g_pass++;                                 \
    else {                                                                             \
      g_fail++;                                                                        \
      fprintf(stderr, "FAIL %s:%d: |%s (%.6f) - %s (%.6f)| <= %.6f\n",                 \
              __FILE__, __LINE__, #a, _a, #b, _b, (double)(eps));                      \
    }                                                                                  \
  } while (0)

namespace {

// ---------------------------------------------------------------------------------------------------------------
// Synthetic GPT-2 byte-level BPE tokenizer helper (no GGUF required)
// ---------------------------------------------------------------------------------------------------------------
struct SynthTok {
  tok::Tokenizer tk;
  int32_t tok_nl = -1;
  int32_t tok_sp2 = -1;
  int32_t tok_sp3 = -1;
  int32_t tok_sp4 = -1;
  int32_t tok_sp7 = -1;
  int32_t tok_sp8 = -1;
  int32_t tok_return = -1;
  int32_t tok_sp_return = -1;
  int32_t tok_break = -1;
  int32_t tok_postal = -1;
  int32_t tok__code = -1;
  int32_t tok_Alpha = -1;
  int32_t tok_alpha = -1;
  int32_t tok__block = -1;
  int32_t tok__end = -1;
  int32_t tok_colon = -1;
  int32_t tok_rbrace = -1;
  int32_t tok_space = -1;
};

static std::string gpt2_byte_str(uint8_t b, const uint32_t b2u[256]) {
  uint32_t cp = b2u[b];
  std::string s;
  if (cp < 0x80) {
    s += (char)cp;
  } else {
    s += (char)(0xC0 | (cp >> 6));
    s += (char)(0x80 | (cp & 63));
  }
  return s;
}

static void init_synth_tokenizer(SynthTok& out) {
  uint32_t b2u[256];
  for (int x = 0, n = 0; x < 256; x++) {
    bool direct = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
    b2u[x] = direct ? (uint32_t)x : (uint32_t)(256 + n++);
  }

  tok::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "joyai-llm";

  std::unordered_map<std::string, int32_t> idx;
  auto add_tok = [&](const std::string& t) -> int32_t {
    auto it = idx.find(t);
    if (it != idx.end()) return it->second;
    int32_t id = (int32_t)vd.tokens.size();
    vd.tokens.push_back(t);
    vd.types.push_back(tok::kTokNormal);
    idx.emplace(t, id);
    return id;
  };

  // All 256 GPT-2 byte tokens required by Tokenizer::init().
  for (int b = 0; b < 256; b++) add_tok(gpt2_byte_str((uint8_t)b, b2u));

  // Build multi-byte tokens via incremental left-to-right BPE merges.
  auto add_word = [&](const std::string& raw) -> int32_t {
    std::string cur = gpt2_byte_str((uint8_t)raw[0], b2u);
    for (size_t i = 1; i < raw.size(); i++) {
      std::string nxt = gpt2_byte_str((uint8_t)raw[i], b2u);
      std::string combined = cur + nxt;
      if (idx.find(combined) == idx.end()) {
        add_tok(combined);
        vd.merges.push_back(cur + " " + nxt);
      }
      cur = std::move(combined);
    }
    return idx[cur];
  };

  // Indentation runs (2, 3, 4, 7, 8 spaces) using proper BPE pair merges
  // so repeated spaces merge into single tokens during encode().
  auto add_pair_merge = [&](const std::string& raw_a, const std::string& raw_b) {
    std::string a, b;
    for (unsigned char c : raw_a) a += gpt2_byte_str(c, b2u);
    for (unsigned char c : raw_b) b += gpt2_byte_str(c, b2u);
    std::string ab = a + b;
    if (idx.find(ab) == idx.end()) {
      add_tok(ab);
      vd.merges.push_back(a + " " + b);
    }
  };
  add_pair_merge(" ", " ");        // "  "
  add_pair_merge("  ", "  ");      // "    "
  add_pair_merge("  ", " ");       // "   "
  add_pair_merge("    ", "   ");   // "       "
  add_pair_merge("    ", "    ");  // "        "

  // Keywords and identifiers
  add_word("return");
  add_word(" return");
  add_word("break");
  add_word("postal");
  add_word("_code");
  add_word("Alpha");
  add_word("alpha");
  add_word("_block");
  add_word("_end");

  std::string err;
  bool ok = out.tk.init(std::move(vd), &err);
  if (!ok) fprintf(stderr, "Tokenizer::init failed: %s\n", err.c_str());
  CHECK(ok);

  auto find_raw = [&](const std::string& raw) -> int32_t {
    std::string enc;
    for (unsigned char c : raw) enc += gpt2_byte_str(c, b2u);
    return out.tk.find_token(enc);
  };

  out.tok_nl = find_raw("\n");
  out.tok_space = find_raw(" ");
  out.tok_sp2 = find_raw("  ");
  out.tok_sp3 = find_raw("   ");
  out.tok_sp4 = find_raw("    ");
  out.tok_sp7 = find_raw("       ");
  out.tok_sp8 = find_raw("        ");
  out.tok_return = find_raw("return");
  out.tok_sp_return = find_raw(" return");
  out.tok_break = find_raw("break");
  out.tok_postal = find_raw("postal");
  out.tok__code = find_raw("_code");
  out.tok_Alpha = find_raw("Alpha");
  out.tok_alpha = find_raw("alpha");
  out.tok__block = find_raw("_block");
  out.tok__end = find_raw("_end");
  out.tok_colon = find_raw(":");
  out.tok_rbrace = find_raw("}");

  CHECK(out.tok_nl >= 0 && out.tok_sp4 >= 0 && out.tok_sp8 >= 0);
  CHECK(out.tok_return >= 0 && out.tok_postal >= 0 && out.tok__code >= 0);
  CHECK_EQ(out.tk.piece(out.tok_sp4, false), std::string_view("    "));
  CHECK_EQ(out.tk.piece(out.tok_sp8, false), std::string_view("        "));
  CHECK_EQ(out.tk.piece(out.tok_return, false), std::string_view("return"));
  CHECK_EQ(out.tk.piece(out.tok_postal, false), std::string_view("postal"));
  CHECK_EQ(out.tk.piece(out.tok__code, false), std::string_view("_code"));
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Constructor guards, N < 2 early return, has_cur == false, reset(), reset_stats()
// ---------------------------------------------------------------------------------------------------------------
static void test_guards_and_resets() {
  // max_k clamping: < 2 clamps to 2, > 8 clamps to 8 (adaptive=false isolates the clamp from DP cost curves)
  {
    SpecDrafter::Options o_lo;
    o_lo.max_k = 0;
    o_lo.adaptive = false;
    SpecDrafter d_lo(o_lo, nullptr);

    SpecDrafter::Options o_hi;
    o_hi.max_k = 32;
    o_hi.adaptive = false;
    SpecDrafter d_hi(o_hi, nullptr);

    const std::vector<int32_t> seq = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        99,
        10, 11, 12, 13, 14, 15, 16, 17
    };
    d_lo.observe(seq.data(), (int)seq.size(), false);
    d_hi.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = -1;
    int k_lo = d_lo.propose(17, out, tier, probs);
    CHECK_EQ(k_lo, 2);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[0], 17);
    CHECK_EQ(out[1], 18);

    int k_hi = d_hi.propose(17, out, tier, probs);
    CHECK_EQ(k_hi, 8);
    CHECK_EQ(tier, 1);
    for (int i = 0; i < 8; i++) CHECK_EQ(out[i], 17 + i);
  }

  // N < 2 early returns
  {
    SpecDrafter d;
    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 7;

    // N == 0
    int k0 = d.propose(42, out, tier, probs);
    CHECK_EQ(k0, 1);
    CHECK_EQ(tier, 0);
    CHECK_EQ(out[0], 42);
    CHECK_NEAR(probs[0], 1.0f, 1e-6f);

    // N == 1
    d.observe_one(42, true);
    tier = 7;
    int k1 = d.propose(42, out, tier, probs);
    CHECK_EQ(k1, 1);
    CHECK_EQ(tier, 0);
    CHECK_EQ(out[0], 42);
  }

  // has_cur == false (cur_tok not yet appended to hist_)
  {
    SpecDrafter d;
    const std::vector<int32_t> seq = {
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
        555,
        100, 101, 102, 103, 104  // 105 not yet observed (L=6 match with cur_tok=105)
    };
    d.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(105, out, tier);
    CHECK(k >= 4);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[0], 105);
    CHECK_EQ(out[1], 106);
    CHECK_EQ(out[2], 107);
  }

  // reset_stats() vs reset()
  {
    SpecDrafter d;
    const std::vector<int32_t> seq = {
        10, 11, 12, 13, 200, 201, 202,
        99,
        10, 11, 12, 13, 300, 301, 302,
        88,
        10, 11, 12, 13
    };
    d.observe(seq.data(), (int)seq.size(), false);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 0;
    int k = d.propose(13, out, tier, probs);
    CHECK(k >= 2);
    d.record_step(k, k, 60.0, tier, probs);
    d.record_c2_check(out[1] == 200 ? 300 : 200);
    CHECK(d.tier_props(tier) > 0);
    CHECK(d.tier_hits(tier) > 0);
    CHECK_EQ(d.c2_checks(), 1L);
    CHECK_EQ(d.c2_hits(), 1L);
    CHECK(d.cost_ms(k) != 50.5f || k != 2);

    // reset_stats() clears stats/costs/c2, but preserves history & tables
    d.reset_stats();
    CHECK_EQ(d.tier_props(tier), 0L);
    CHECK_EQ(d.tier_hits(tier), 0L);
    CHECK_EQ(d.c2_checks(), 0L);
    CHECK_EQ(d.c2_hits(), 0L);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    int tier2 = 0;
    int k2 = d.propose(13, out, tier2);
    CHECK(k2 >= 2);
    CHECK_EQ(tier2, 1);

    // reset() clears history, tables, and stats
    d.reset();
    int tier3 = 9;
    int k3 = d.propose(13, out, tier3);
    CHECK_EQ(k3, 1);
    CHECK_EQ(tier3, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Token-only tiers: Tier 1 (S4+), Tier 2 (S3+), Tier 3 (Tri), Tier 4 (Bi), Tier 7 (Rare-IDF)
// ---------------------------------------------------------------------------------------------------------------
static void test_token_only_tiers() {
  // Tier 1 (S4+) with mark_prompt_end() 2.5x online weighting & c2 runner-up tracking
  {
    SpecDrafter d;
    // Prompt occurrence: [10..15] -> [100, 101, 102, 103]
    const std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 100, 101, 102, 103, 777};
    d.observe(prompt.data(), (int)prompt.size(), false);
    d.mark_prompt_end();
    // Online occurrence: [10..15] -> [200, 201, 202, 203] (2.5x weight)
    const std::vector<int32_t> online = {10, 11, 12, 13, 14, 15, 200, 201, 202, 203, 888, 10, 11, 12, 13, 14, 15};
    d.observe(online.data(), (int)online.size(), true);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(15, out, tier);
    CHECK(k >= 3);
    CHECK_EQ(tier, 1);
    CHECK_EQ(out[1], 200);
    CHECK_EQ(out[2], 201);
    if (k >= 4) CHECK_EQ(out[3], 202);

    // Runner-up c2_cand_ should be 100 (from prompt)
    d.record_c2_check(999);  // miss
    CHECK_EQ(d.c2_checks(), 1L);
    CHECK_EQ(d.c2_hits(), 0L);
    d.record_c2_check(100);  // hit
    CHECK_EQ(d.c2_checks(), 2L);
    CHECK_EQ(d.c2_hits(), 1L);
  }

  // Tier 2 (S3+): weak single prompt-only 3-gram rejected; online or consensus 3-gram accepted with cap_k <= 4
  {
    SpecDrafter::Options o;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Single prompt-only L=3 match (different 4th-back token 1 vs 2)
    const std::vector<int32_t> p1 = {1, 20, 21, 22, 30, 31, 32, 33, 34, 2, 20, 21, 22};
    d.observe(p1.data(), (int)p1.size(), false);
    d.mark_prompt_end();

    int32_t out[8] = {};
    int tier = 0;
    // Prompt-only single occurrence: strong_s3 == false -> len_prior = 0.30 < 0.44 -> rejected
    int k_weak = d.propose(22, out, tier);
    CHECK_EQ(k_weak, 1);
    CHECK_EQ(tier, 0);

    // Now add an online L=3 occurrence after prompt_end_
    const std::vector<int32_t> gen = {3, 40, 41, 42, 50, 51, 52, 53, 54, 4, 40, 41, 42};
    d.observe(gen.data(), (int)gen.size(), true);
    int k_s3 = d.propose(42, out, tier);
    CHECK(k_s3 >= 2 && k_s3 <= 4);  // cap_k = min(max_k, 4)
    CHECK_EQ(tier, 2);
    CHECK_EQ(out[1], 50);
  }

  // Tier 3: Margin-tagged trigrams (forced > neutral > ambiguous) + trigram c2 runner-up
  {
    auto run_trigram = [](float margin, int32_t& out_next, float& out_p1, int& out_tier, long& c2_hit) {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.adaptive = false;  // inspect raw margin-tagged probabilities directly
      SpecDrafter d(o, nullptr);

      // Observe (A=500, B=501) -> C=502 4 times with distinct preceding tokens so no S4 match
      // (for ambig margin, w=1 -> cnt=4 < 6 so ambiguous penalty *0.62 still applies while reach >= 0.40)
      for (int rep = 0; rep < 4; rep++) {
        d.observe_one(10 + rep, true, -1.f);
        d.observe_one(500, true, -1.f);
        d.observe_one(501, true, -1.f);
        d.observe_one(502, true, margin);
      }

      // Add a runner-up continuation 503 with lower weight (offline w=1) so c2_cand_ == 503
      d.observe_one(30, false, -1.f);
      d.observe_one(500, false, -1.f);
      d.observe_one(501, false, -1.f);
      d.observe_one(503, false, -1.f);

      // Query (500, 501)
      d.observe_one(40, true, -1.f);
      d.observe_one(500, true, -1.f);
      d.observe_one(501, true, -1.f);

      int32_t out[8] = {};
      float probs[8] = {};
      int k = d.propose(501, out, out_tier, probs);
      CHECK(k >= 2);
      out_next = out[1];
      out_p1 = probs[1];
      d.record_c2_check(503);
      c2_hit = d.c2_hits();
    };

    int32_t n_f = 0, n_n = 0, n_a = 0;
    float p_f = 0.f, p_n = 0.f, p_a = 0.f;
    int t_f = 0, t_n = 0, t_a = 0;
    long c2_f = 0, c2_n = 0, c2_a = 0;

    run_trigram(2.0f, n_f, p_f, t_f, c2_f);   // forced (>= 1.6)
    run_trigram(1.2f, n_n, p_n, t_n, c2_n);   // neutral [0.9, 1.6)
    run_trigram(0.3f, n_a, p_a, t_a, c2_a);   // ambiguous (< 0.9, cnt < 6)

    CHECK_EQ(t_f, 3);
    CHECK_EQ(t_n, 3);
    CHECK_EQ(t_a, 3);
    CHECK_EQ(n_f, 502);
    CHECK_EQ(n_n, 502);
    CHECK_EQ(n_a, 502);
    CHECK(p_f > p_n);
    CHECK(p_n > p_a);
    CHECK_EQ(c2_f, 1L);
    CHECK_EQ(c2_n, 1L);
    CHECK_EQ(c2_a, 1L);
  }

  // Tier 4: Forced bigrams vs ambiguous bigrams
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Forced bigram: 600 -> 601 (online + margin 2.0 -> w=4, fw=4 on a single step; do 2 steps -> cnt=8, fw=8)
    for (int i = 0; i < 2; i++) {
      d.observe_one(10 + i, true, -1.f);
      d.observe_one(600, true, -1.f);
      d.observe_one(601, true, 2.0f);
    }
    // Ambiguous bigram: 700 -> 701 (online + margin 0.2 -> w=1, aw=1; 5 times -> cnt=5, forced=0, ambig=5)
    for (int i = 0; i < 5; i++) {
      d.observe_one(30 + i, true, -1.f);
      d.observe_one(700, true, -1.f);
      d.observe_one(701, true, 0.2f);
    }

    int32_t out[8] = {};
    int tier = 0;
    d.observe_one(99, true, -1.f);
    d.observe_one(600, true, -1.f);
    int k_f = d.propose(600, out, tier);
    CHECK(k_f >= 2);
    CHECK_EQ(tier, 4);
    CHECK_EQ(out[1], 601);

    d.observe_one(98, true, -1.f);
    d.observe_one(700, true, -1.f);
    int k_a = d.propose(700, out, tier);
    CHECK_EQ(k_a, 1);
    CHECK_EQ(tier, 0);
  }

  // Tier 7: Rare-IDF trigram and Rare-IDF bigram fallbacks (tok == nullptr)
  {
    // Rare-IDF trigram: unique 1-occurrence (cnt == 1 == total, ambig == 0) after rare token (u1 <= 5)
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_bigram = false;
    o.use_resync = false;
    SpecDrafter d_tri(o, nullptr);

    d_tri.observe_one(1, false, -1.f);
    d_tri.observe_one(800, false, -1.f);
    d_tri.observe_one(801, false, -1.f);
    d_tri.observe_one(802, false, -1.f);
    // Query with different preceding token so S4 doesn't match; u1(801) == 2 <= 5
    d_tri.observe_one(2, false, -1.f);
    d_tri.observe_one(800, false, -1.f);
    d_tri.observe_one(801, false, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d_tri.propose(801, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], 802);

    // Rare-IDF bigram: tok == nullptr -> plen = 4; needs u1 in [1..4], cnt == total, obs >= 2, ambig == 0, cnt < 4
    SpecDrafter::Options o2;
    o2.min_suffix = 4;
    o2.use_trigram = false;
    o2.use_resync = false;
    SpecDrafter d_bi(o2, nullptr);

    d_bi.observe_one(10, false, -1.f);
    d_bi.observe_one(900, false, -1.f);
    d_bi.observe_one(901, false, -1.f);  // offline w=1 -> obs=1, cnt=1, total=1
    d_bi.observe_one(11, false, -1.f);
    d_bi.observe_one(900, false, -1.f);
    d_bi.observe_one(901, false, -1.f);  // 2nd sighting -> obs=2, cnt=2, total=2 (< 4 so Tier 4 won't fire)
    d_bi.observe_one(12, false, -1.f);
    d_bi.observe_one(900, false, -1.f);  // u1(900) == 3 <= 4

    int k2 = d_bi.propose(900, out, tier);
    CHECK(k2 >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], 901);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Tier 5: 2-token resync cursor advancement, staleness <= 18, and expiry > 38
// ---------------------------------------------------------------------------------------------------------------
static void test_resync_cursor() {
  SpecDrafter::Options o;
  o.use_trigram = false;
  o.use_bigram = false;
  o.use_rare = false;
  SpecDrafter d(o, nullptr);

  // Build a long template in history:
  // [1000..1005] followed by a divergence point (2000), then resync anchor (1010, 1011) -> 1012, 1013, 1014,
  // and later anchors every few tokens so we can test staleness at 18 and 19.
  std::vector<int32_t> tmpl;
  for (int i = 0; i < 60; i++) tmpl.push_back(1000 + i);
  d.observe(tmpl.data(), (int)tmpl.size(), false);
  d.mark_prompt_end();

  // Trigger Tier 1 (S4+) on [1000..1005] (L=6 -> strong DP acceptance)
  const int32_t prefix[6] = {1000, 1001, 1002, 1003, 1004, 1005};
  d.observe(prefix, 6, true);

  int32_t out[8] = {};
  float probs[8] = {};
  int tier = 0;
  int k = d.propose(1005, out, tier, probs);
  CHECK(k >= 4);
  CHECK_EQ(tier, 1);
  CHECK_EQ(out[1], 1006);

  // Accept 2 tokens (keep = 2): cursor_pos_ = last_prop_pos_ + 1 = 7 (index of 1007), cursor_stale_ = 0
  d.record_step(k, 2, 45.0, tier, probs);
  d.observe_one(1006, true);

  // Now diverge with 9999, then emit 2-token anchor (1008, 1009) which is within cursor_pos_ + [0..16]
  d.observe_one(9999, true);
  d.observe_one(1008, true);
  d.observe_one(1009, true);

  int k_rs = d.propose(1009, out, tier, probs);
  CHECK(k_rs >= 2 && k_rs <= 5);
  CHECK_EQ(tier, 5);
  CHECK_EQ(out[1], 1010);
  if (k_rs >= 3) CHECK_EQ(out[2], 1011);

  // Re-lock cursor at index of 1011 (last_prop_pos_ = 10, keep = 2 -> cursor_pos_ = 11, cursor_stale_ = 0)
  d.record_step(k_rs, 2, 45.0, tier, probs);
  d.observe_one(1010, true);

  // Advance cursor_stale_ to exactly 18 via 18 non-matching steps (each does cursor_pos_ += 1, cursor_stale_ += 1)
  // cursor_pos_ moves from 11 to 29, cursor_stale_ = 18 (still <= 18 -> Tier 5 must still fire!).
  for (int s = 0; s < 18; s++) {
    d.observe_one(5000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  // Anchor (1031, 1032) is at index 31..32, within cursor_pos_(29) + [0..16]
  d.observe_one(1031, true);
  d.observe_one(1032, true);
  int k_18 = d.propose(1032, out, tier, probs);
  CHECK(k_18 >= 2);
  CHECK_EQ(tier, 5);
  CHECK_EQ(out[1], 1033);

  // Re-lock cursor via keep = 2, then advance cursor_stale_ to 19 (> 18 -> Tier 5 must NOT fire!)
  d.record_step(k_18, 2, 45.0, tier, probs);  // cursor_pos_ = 34, cursor_stale_ = 0
  d.observe_one(1033, true);
  for (int s = 0; s < 19; s++) {
    d.observe_one(6000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  // cursor_pos_ = 53, cursor_stale_ = 19 (> 18)
  d.observe_one(1054, true);
  d.observe_one(1055, true);
  int k_19 = d.propose(1055, out, tier, probs);
  CHECK_EQ(k_19, 1);
  CHECK_EQ(tier, 0);

  // Continue advancing cursor_stale_ past 38 (to 40) so record_step() expires cursor_pos_ = -1 cleanly
  for (int s = 0; s < 21; s++) {
    d.observe_one(7000 + s, true);
    d.record_step(1, 1, 40.0, 0);
  }
  int k_exp = d.propose(7020, out, tier, probs);
  CHECK_EQ(k_exp, 1);
  CHECK_EQ(tier, 0);
}

// ---------------------------------------------------------------------------------------------------------------
// 4. Tokenizer-backed tiers: Tier 6 (Byte/Indent translation), Tier 7b (Ident -2 sentinel), Tier 8 (Indent)
// ---------------------------------------------------------------------------------------------------------------
static void test_tokenizer_tiers(const SynthTok& st) {
  // Tier 6: 6-byte case-insensitive suffix matching with indentation translation (4 -> 8 spaces) & re-tokenization.
  // Verify BOTH constructor injection AND late set_tokenizer() before observe().
  auto run_tier6 = [&](bool use_setter) {
    SpecDrafter::Options o;
    o.min_suffix = 3;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_rare = false;
    o.use_indent = false;
    o.adaptive = false;  // verify full translated multi-token re-tokenization (reach >= 0.40)

    SpecDrafter d(o, use_setter ? nullptr : &st.tk);
    if (use_setter) d.set_tokenizer(&st.tk);

    // Block 1 at 4-space indent: "\n    Alpha_block_end\n    return\n"
    // Note: "Alpha_block_end" is 15 bytes; next line has 4 spaces -> "\n   " + " return" in joyai-llm pre-tokenizer.
    const std::vector<int32_t> block1 = {
        st.tok_nl, st.tok_sp4, st.tok_Alpha, st.tok__block, st.tok__end,
        st.tok_nl, st.tok_sp3, st.tok_sp_return, st.tok_nl
    };
    d.observe(block1.data(), (int)block1.size(), false);
    d.mark_prompt_end();

    // Block 2 at 8-space indent with lowercase "alpha": "\n        alpha_block_end"
    // Token suffix only matches 2 tokens (_block, _end), so Tier 1/2 do not fire.
    // Byte suffix matches 15 bytes case-insensitively ("alpha_block_end" vs "Alpha_block_end"), exact_tail = 6 >= 5.
    // cur_ind = 8, old_ind = 4 -> delta = +4 spaces -> "\n    return\n" translates to "\n        return\n".
    // joyai-llm encodes "\n        return\n" as [tok_nl, tok_sp7, tok_sp_return, tok_nl].
    const std::vector<int32_t> block2 = {
        st.tok_nl, st.tok_sp8, st.tok_alpha, st.tok__block, st.tok__end
    };
    d.observe(block2.data(), (int)block2.size(), true);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(st.tok__end, out, tier);
    CHECK(k >= 3);
    CHECK_EQ(tier, 6);
    CHECK_EQ(out[0], st.tok__end);
    CHECK_EQ(out[1], st.tok_nl);
    CHECK_EQ(out[2], st.tok_sp7);
    if (k >= 4) CHECK_EQ(out[3], st.tok_sp_return);
  };

  run_tier6(false);  // constructor injection
  run_tier6(true);   // late set_tokenizer() allocates head_b6_

  // Tier 7b: Mid-word subword identifier completion + "-2" word-end sentinel suppression
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_byte = false;
    o.use_indent = false;
    SpecDrafter d(o, &st.tk);

    // Observe "postal" -> "_code" twice (online neutral -> cnt=4, total=4)
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);
    d.observe_one(st.tok__code, true, -1.f);
    d.observe_one(st.tok_space, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);
    d.observe_one(st.tok__code, true, -1.f);

    // Query after "postal"
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(st.tok_postal, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(out[1], st.tok__code);

    // Now observe "postal" followed by " " (non-ident-cont -> records -2 word-end sentinel) 3 times
    // Total becomes 4 + 6 = 10, sentinel count = 6 > 4 -> best_slot has next == -2 < 0 -> suppressed!
    for (int i = 0; i < 3; i++) {
      d.observe_one(st.tok_nl, true, -1.f);
      d.observe_one(st.tok_postal, true, -1.f);
      d.observe_one(st.tok_space, true, -1.f);
    }
    d.observe_one(st.tok_nl, true, -1.f);
    d.observe_one(st.tok_postal, true, -1.f);

    int k_sup = d.propose(st.tok_postal, out, tier);
    CHECK_EQ(k_sup, 1);
    CHECK_EQ(tier, 0);
  }

  // Tier 8: Line-indentation carry-over (regular line, opener ':', dedent 'return', closing '}')
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_byte = false;
    o.use_rare = false;
    SpecDrafter d(o, &st.tk);

    // Line 1: ends with opener ':' -> '\n' -> 8-space indent (records last_open_indent_tok_ = tok_sp8)
    d.observe_one(st.tok_alpha, true);
    d.observe_one(st.tok_colon, true);
    d.observe_one(st.tok_nl, true);
    d.observe_one(st.tok_sp8, true);
    d.observe_one(st.tok_postal, true);
    d.observe_one(st.tok_nl, true);

    // Line 2: regular 4-space indent (records last_indent_tok_ = tok_sp4)
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_alpha, true);
    d.observe_one(st.tok_nl, true);

    int32_t out[8] = {};
    int tier = 0;

    // After regular line ending with '\n': carries over last_indent_tok_ (tok_sp4)
    int k_reg = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_reg, 2);
    CHECK_EQ(tier, 8);
    CHECK_EQ(out[1], st.tok_sp4);

    // After opener ':' + '\n': carries over last_open_indent_tok_ (tok_sp8)
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_postal, true);
    d.observe_one(st.tok_colon, true);
    d.observe_one(st.tok_nl, true);
    int k_open = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_open, 2);
    CHECK_EQ(tier, 8);
    CHECK_EQ(out[1], st.tok_sp8);

    // After dedent keyword 'return' + '\n': suppressed
    d.observe_one(st.tok_sp8, true);
    d.observe_one(st.tok_return, true);
    d.observe_one(st.tok_nl, true);
    int k_ded = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_ded, 1);
    CHECK_EQ(tier, 0);

    // After closing brace '}' + '\n': suppressed (last_non_ws_ == '}')
    d.observe_one(st.tok_sp4, true);
    d.observe_one(st.tok_rbrace, true);
    d.observe_one(st.tok_nl, true);
    int k_rb = d.propose(st.tok_nl, out, tier);
    CHECK_EQ(k_rb, 1);
    CHECK_EQ(tier, 0);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 5. Top4Entry overflow halving, adaptive vs non-adaptive DP, EMA spike clamping, cal_factor() bounds
// ---------------------------------------------------------------------------------------------------------------
static void test_overflow_dp_and_calibration() {
  // Top4Entry overflow halving at total > 30000
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_trigram = false;
    o.use_resync = false;
    o.use_rare = false;
    SpecDrafter d(o, nullptr);

    // Observe bigram (42 -> 43) 8000 times with online=true, margin=2.0 (w=4, fw=4 -> total reaches 32000 > 30000)
    // Interleave distinct tokens so suffix table does not interfere.
    for (int i = 0; i < 8000; i++) {
      d.observe_one(10000 + i, true, -1.f);
      d.observe_one(42, true, -1.f);
      d.observe_one(43, true, 2.0f);
    }
    d.observe_one(99999, true, -1.f);
    d.observe_one(42, true, -1.f);

    int32_t out[8] = {};
    int tier = 0;
    int k = d.propose(42, out, tier);
    CHECK(k >= 2);
    CHECK_EQ(tier, 4);
    CHECK_EQ(out[1], 43);
  }

  // Adaptive vs non-adaptive cost-model DP selection on a borderline probability (~0.42)
  {
    auto setup_borderline = [](bool adaptive) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.adaptive = adaptive;
      SpecDrafter d(o, nullptr);

      // Build trigram (50, 51) -> 52 with ambiguous margin (<0.9) and cnt=2, total=2:
      // base_p = 2 / 3 = 0.6667; ambig penalty (*0.62) -> p_raw = 0.4133.
      // With adaptive=false: reach = 0.4133 >= 0.40 -> selects k=2.
      // With adaptive=true: cal_factor(3) = 4.2/5.0 = 0.84 -> cp[1] = 0.3472 -> rate < base_rate * 1.025 -> k=1.
      d.observe_one(1, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);
      d.observe_one(52, true, 0.2f);  // w=1, aw=1
      d.observe_one(2, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);
      d.observe_one(52, true, 0.2f);  // cnt=2, total=2, aw=2

      d.observe_one(3, true, -1.f);
      d.observe_one(50, true, -1.f);
      d.observe_one(51, true, -1.f);

      int32_t out[8] = {};
      int tier = 0;
      return d.propose(51, out, tier);
    };

    CHECK_EQ(setup_borderline(false), 2);
    CHECK_EQ(setup_borderline(true), 1);
  }

  // record_step() out-of-range step_ms ignored & EMA spike clamping (1.50x for k=1, 1.45x for k>=2)
  {
    SpecDrafter::Options o;
    o.norm_curve = 0;  // test unscaled EMA clamping on k=2 independently of k=1 ratio rescaling
    SpecDrafter d(o, nullptr);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    // Out-of-range step_ms (<= 5.0 or >= 1000.0) must be ignored
    d.record_step(1, 1, 5.0, 0);
    d.record_step(1, 1, 0.1, 0);
    d.record_step(1, 1, 1000.0, 0);
    d.record_step(1, 1, 5000.0, 0);
    d.record_step(2, 2, 5.0, 1);
    d.record_step(2, 1, 1000.0, 1);
    CHECK_NEAR(d.cost_ms(1), 39.0f, 1e-5f);
    CHECK_NEAR(d.cost_ms(2), 50.5f, 1e-5f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);

    // k=1 spike clamping: alpha = 1/(0+2) = 0.5, clamped = min(500, 39*1.50) = 58.5 -> 0.5*39 + 0.5*58.5 = 48.75
    d.record_step(1, 1, 500.0, 0);
    CHECK_NEAR(d.cost_ms(1), 48.75f, 1e-4f);
    CHECK_NEAR(d.cost_miss_ms(1), 48.75f, 1e-4f);

    // k=2 hit (keep == k) spike clamping: clamped = 50.5*1.45 = 73.225 -> 0.88*50.5 + 0.12*73.225 = 53.227
    d.record_step(2, 2, 500.0, 1);
    CHECK_NEAR(d.cost_ms(2), 53.227f, 1e-3f);
    CHECK_NEAR(d.cost_miss_ms(2), 58.0f, 1e-5f);  // miss curve untouched

    // k=2 miss (keep < k) spike clamping: clamped = 58.0*1.45 = 84.1 -> 0.88*58.0 + 0.12*84.1 = 61.132
    d.record_step(2, 1, 500.0, 1);
    CHECK_NEAR(d.cost_miss_ms(2), 61.132f, 1e-3f);
    CHECK_NEAR(d.cost_ms(2), 53.227f, 1e-3f);  // hit curve untouched
  }

  // cal_factor() lower bound [0.35] and upper bound [1.35]
  {
    // Lower bound 0.35f on Tier 1 (S4+ with L >= 8 -> best_p1 = 0.98f -> expected cp[1] = 0.98f * 0.35f = 0.343f)
    SpecDrafter d_lo;
    const std::vector<int32_t> s8 = {
        10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
        99,
        10, 11, 12, 13, 14, 15, 16, 17
    };
    d_lo.observe(s8.data(), (int)s8.size(), false);
    // Raise cost_hit_[1] so DP still accepts k>=2 even when cp[1] = 0.343f
    for (int i = 0; i < 30; i++) d_lo.record_step(1, 1, 200.0, 0);
    // Drive 150 consecutive Tier 1 misses so tier_hit_sum_[1] / tier_pred_sum_[1] -> 0, clamped at 0.35f
    const float high_p[2] = {1.0f, 0.95f};
    for (int i = 0; i < 150; i++) d_lo.record_step(2, 1, 40.0, 1, high_p);

    int32_t out[8] = {};
    float probs[8] = {};
    int tier = 0;
    int k_lo = d_lo.propose(17, out, tier, probs);
    CHECK(k_lo >= 2);
    CHECK_EQ(tier, 1);
    CHECK_NEAR(probs[1], 0.98f * 0.35f, 1e-3f);

    // Upper bound 1.35f on Tier 3 (p_raw = 2/3 = 0.6667 -> expected cp[1] = (2/3) * 1.35f = 0.90f < 0.94f)
    SpecDrafter::Options o_hi;
    o_hi.min_suffix = 4;
    o_hi.use_bigram = false;
    o_hi.use_resync = false;
    o_hi.use_rare = false;
    SpecDrafter d_hi(o_hi, nullptr);

    d_hi.observe_one(1, false, -1.f);
    d_hi.observe_one(200, false, -1.f);
    d_hi.observe_one(201, false, -1.f);
    d_hi.observe_one(202, false, -1.f);  // offline w=1: obs=1, cnt=1, total=1
    d_hi.observe_one(2, false, -1.f);
    d_hi.observe_one(200, false, -1.f);
    d_hi.observe_one(201, false, -1.f);
    d_hi.observe_one(202, false, -1.f);  // 2nd sighting: obs=2, cnt=2, total=2 -> p_raw = 2/3
    d_hi.observe_one(3, false, -1.f);
    d_hi.observe_one(200, false, -1.f);
    d_hi.observe_one(201, false, -1.f);

    // Drive 150 consecutive Tier 3 hits with low predicted p=0.10 so ratio -> 10.0, clamped at 1.35f
    const float low_p[2] = {1.0f, 0.10f};
    for (int i = 0; i < 150; i++) d_hi.record_step(2, 2, 40.0, 3, low_p);

    int k_hi = d_hi.propose(201, out, tier, probs);
    CHECK(k_hi >= 2);
    CHECK_EQ(tier, 3);
    CHECK_NEAR(probs[1], (2.0f / 3.0f) * 1.35f, 1e-3f);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 6. True observation count gates (MACSEEK_SPEC_TRUE_OBS_GATES) for Tier 3, Tier 4, Tier 7b, Tier 7 Rare-IDF
// ---------------------------------------------------------------------------------------------------------------
static void test_true_obs_gates(const SynthTok& st) {
  // 1) Env flag parsing: unset -> false (opt-in default 0), "1" -> true, "0" -> false
  {
    unsetenv("MACSEEK_SPEC_TRUE_OBS_GATES");
    {
      SpecDrafter::Options o;
      CHECK(o.true_obs_gates == false);
    }
    setenv("MACSEEK_SPEC_TRUE_OBS_GATES", "1", 1);
    {
      SpecDrafter::Options o;
      CHECK(o.true_obs_gates == true);
    }
    setenv("MACSEEK_SPEC_TRUE_OBS_GATES", "0", 1);
    {
      SpecDrafter::Options o;
      CHECK(o.true_obs_gates == false);
    }
    unsetenv("MACSEEK_SPEC_TRUE_OBS_GATES");
  }

  // 2) Tier 3: single online sighting (obs=1, cnt=2 or cnt=4) rejected when true_obs_gates=1, accepted when 0;
  //    2 real sightings (obs=2) accepted when true_obs_gates=1.
  for (float margin : {-1.f, 2.0f}) {
    auto run_tri = [&](bool true_obs, int reps, int& out_tier, int32_t& out_next) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.true_obs_gates = true_obs;
      SpecDrafter d(o, nullptr);
      for (int r = 0; r < reps; r++) {
        d.observe_one(10 + r, true, -1.f);
        d.observe_one(300, true, -1.f);
        d.observe_one(301, true, -1.f);
        d.observe_one(302, true, margin);
      }
      d.observe_one(99, true, -1.f);
      d.observe_one(300, true, -1.f);
      d.observe_one(301, true, -1.f);
      int32_t out[8] = {};
      int k = d.propose(301, out, out_tier);
      out_next = (k >= 2) ? out[1] : -1;
      return k;
    };

    int tier = 0;
    int32_t nxt = -1;
    // obs=1, cnt=2 or cnt=4: rejected with true_obs_gates=1
    CHECK_EQ(run_tri(true, 1, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    // obs=1, cnt=2 or cnt=4: accepted with true_obs_gates=0 (legacy)
    CHECK(run_tri(false, 1, tier, nxt) >= 2);
    CHECK_EQ(tier, 3);
    CHECK_EQ(nxt, 302);
    // obs=2: accepted with true_obs_gates=1
    CHECK(run_tri(true, 2, tier, nxt) >= 2);
    CHECK_EQ(tier, 3);
    CHECK_EQ(nxt, 302);
  }

  // 3) Tier 7b (ident completion): single online neutral sighting (obs=1, cnt=2) rejected when true_obs_gates=1,
  //    accepted when true_obs_gates=0; 2 real sightings (obs=2) accepted when true_obs_gates=1.
  {
    auto run_ident = [&](bool true_obs, int reps, int& out_tier, int32_t& out_next) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_trigram = false;
      o.use_bigram = false;
      o.use_resync = false;
      o.use_byte = false;
      o.use_indent = false;
      o.true_obs_gates = true_obs;
      SpecDrafter d(o, &st.tk);
      for (int r = 0; r < reps; r++) {
        d.observe_one(r == 0 ? st.tok_nl : st.tok_space, true, -1.f);
        d.observe_one(st.tok_postal, true, -1.f);
        d.observe_one(st.tok__code, true, -1.f);  // online neutral: w=2, fw=0
      }
      d.observe_one(st.tok_nl, true, -1.f);
      d.observe_one(st.tok_postal, true, -1.f);
      int32_t out[8] = {};
      int k = d.propose(st.tok_postal, out, out_tier);
      out_next = (k >= 2) ? out[1] : -1;
      return k;
    };

    int tier = 0;
    int32_t nxt = -1;
    CHECK_EQ(run_ident(true, 1, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    CHECK(run_ident(false, 1, tier, nxt) >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(nxt, st.tok__code);
    CHECK(run_ident(true, 2, tier, nxt) >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(nxt, st.tok__code);
  }

  // 4) Tier 7 Rare-IDF bigram (tok == nullptr): single online sighting (obs=1, cnt=2, total=2) rejected when
  //    true_obs_gates=1 and accepted when true_obs_gates=0; 2 real sightings (obs=2) accepted when true_obs_gates=1.
  {
    auto run_rare_bi = [&](bool true_obs, int reps, bool online, int& out_tier, int32_t& out_next) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_trigram = false;
      o.use_resync = false;
      o.true_obs_gates = true_obs;
      SpecDrafter d(o, nullptr);
      for (int r = 0; r < reps; r++) {
        d.observe_one(10 + r, online, -1.f);
        d.observe_one(950, online, -1.f);
        d.observe_one(951, online, -1.f);
      }
      d.observe_one(99, online, -1.f);
      d.observe_one(950, online, -1.f);
      int32_t out[8] = {};
      int k = d.propose(950, out, out_tier);
      out_next = (k >= 2) ? out[1] : -1;
      return k;
    };

    int tier = 0;
    int32_t nxt = -1;
    CHECK_EQ(run_rare_bi(true, 1, true, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    CHECK(run_rare_bi(false, 1, true, tier, nxt) >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(nxt, 951);
    CHECK(run_rare_bi(true, 2, false, tier, nxt) >= 2);
    CHECK_EQ(tier, 7);
    CHECK_EQ(nxt, 951);
  }

  // 5) Tier 4 bigrams: deterministic prompt bigrams (w=1, fw=0) observed 4..7 times pass when true_obs_gates=1
  //    (and fail when 0); obs=3 stays rejected; ambiguous bigrams stay rejected; non-100% bigrams with obs=4..7
  //    stay rejected even when online w=2 inflates cnt >= 8, while obs=8 passes.
  {
    auto run_bi = [&](bool true_obs, int reps, bool online, float margin, int alt_reps,
                      int& out_tier, int32_t& out_next) -> int {
      SpecDrafter::Options o;
      o.min_suffix = 4;
      o.use_trigram = false;
      o.use_resync = false;
      o.use_rare = false;
      o.adaptive = false;  // isolate Tier 4 admission gate from cold Tier 4 cal prior
      o.true_obs_gates = true_obs;
      SpecDrafter d(o, nullptr);
      for (int r = 0; r < reps; r++) {
        d.observe_one(100 + r, online, -1.f);
        d.observe_one(650, online, -1.f);
        d.observe_one(651, online, margin);
      }
      for (int r = 0; r < alt_reps; r++) {
        d.observe_one(300 + r, false, -1.f);
        d.observe_one(650, false, -1.f);
        d.observe_one(652, false, -1.f);
      }
      d.observe_one(999, false, -1.f);
      d.observe_one(650, false, -1.f);
      int32_t out[8] = {};
      int k = d.propose(650, out, out_tier);
      out_next = (k >= 2) ? out[1] : -1;
      return k;
    };

    int tier = 0;
    int32_t nxt = -1;
    // obs=3 deterministic prompt bigram: still rejected
    CHECK_EQ(run_bi(true, 3, false, -1.f, 0, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    // obs=4..7 deterministic prompt bigrams: accepted when true_obs_gates=1, rejected when 0
    for (int reps = 4; reps <= 7; reps++) {
      CHECK(run_bi(true, reps, false, -1.f, 0, tier, nxt) >= 2);
      CHECK_EQ(tier, 4);
      CHECK_EQ(nxt, 651);
      CHECK_EQ(run_bi(false, reps, false, -1.f, 0, tier, nxt), 1);
      CHECK_EQ(tier, 0);
    }
    // Ambiguous bigram (margin 0.2 -> aw > 0) observed 5 times: rejected
    CHECK_EQ(run_bi(true, 5, true, 0.2f, 0, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    // Non-100% bigram (alt_reps=1, dominance=10/11 >= 0.72) with obs=5 online (cnt=10 >= 8):
    // rejected when true_obs_gates=1 (obs < 8), accepted when true_obs_gates=0 (cnt >= 8).
    CHECK_EQ(run_bi(true, 5, true, -1.f, 1, tier, nxt), 1);
    CHECK_EQ(tier, 0);
    CHECK(run_bi(false, 5, true, -1.f, 1, tier, nxt) >= 2);
    CHECK_EQ(tier, 4);
    // Non-100% bigram with obs=8 (dominance=8/9 >= 0.72): accepted when true_obs_gates=1
    CHECK(run_bi(true, 8, false, -1.f, 1, tier, nxt) >= 2);
    CHECK_EQ(tier, 4);
    CHECK_EQ(nxt, 651);
  }

  // 6) Slot eviction resets obs[min_i] to 1: evicting a slot with online w=4 (cnt=4, obs=1) must not pass Tier 3
  //    until observed a second time.
  {
    SpecDrafter::Options o;
    o.min_suffix = 4;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_rare = false;
    o.adaptive = false;
    o.true_obs_gates = true;
    SpecDrafter d(o, nullptr);

    // Fill all 4 slots of trigram (710, 711) with offline w=1 tokens 720..723 (each cnt=1, obs=1, total=4)
    for (int s = 0; s < 4; s++) {
      d.observe_one(10 + s, false, -1.f);
      d.observe_one(710, false, -1.f);
      d.observe_one(711, false, -1.f);
      d.observe_one(720 + s, false, -1.f);
    }
    // Evict min slot with a single online forced token 730 (w=4 -> cnt=4, obs=1)
    d.observe_one(20, true, -1.f);
    d.observe_one(710, true, -1.f);
    d.observe_one(711, true, -1.f);
    d.observe_one(730, true, 2.0f);  // evicts min_i, sets cnt=4, obs=1

    d.observe_one(21, true, -1.f);
    d.observe_one(710, true, -1.f);
    d.observe_one(711, true, -1.f);
    int32_t out[8] = {};
    int tier = 0;
    CHECK_EQ(d.propose(711, out, tier), 1);

    // Second sighting of 730 -> obs=2, cnt=8, total=12 (8/12 = 0.667 >= 0.60) -> passes Tier 3!
    d.observe_one(730, true, 2.0f);
    d.observe_one(22, true, -1.f);
    d.observe_one(710, true, -1.f);
    d.observe_one(711, true, -1.f);
    int k2 = d.propose(711, out, tier);
    CHECK(k2 >= 2);
    CHECK_EQ(tier, 3);
    CHECK_EQ(out[1], 730);
  }
}

}  // namespace

int main() {
  SynthTok st;
  init_synth_tokenizer(st);
  test_guards_and_resets();
  test_token_only_tiers();
  test_resync_cursor();
  test_tokenizer_tiers(st);
  test_overflow_dp_and_calibration();
  test_true_obs_gates(st);
  fprintf(stderr, "test_spec_drafter: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
