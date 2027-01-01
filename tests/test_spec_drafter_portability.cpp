// Pure C++ CPU unit tests for SpecDrafter normalized cost-curve scaling across Apple Silicon M2-M5 step times
// and MoE prefill cooperative-tensor layout fallback selection logic.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/env.hpp"
#include "kernels/quant.hpp"
#include "model/spec_drafter.hpp"

using ms::ds41::SpecDrafter;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr float kLegacyHits[9] = {0.f, 39.0f, 50.5f, 62.0f, 74.0f, 90.0f, 107.0f, 125.0f, 143.0f};
constexpr float kLegacyMiss[9] = {0.f, 39.0f, 58.0f, 71.0f, 85.0f, 102.0f, 120.0f, 138.0f, 156.0f};

struct ScopedEnv {
  const char* name;
  bool had_prev = false;
  std::string prev;

  ScopedEnv(const char* n, const char* val) : name(n) {
    if (const char* old = getenv(n)) {
      had_prev = true;
      prev = old;
    }
    if (val) setenv(n, val, 1);
    else unsetenv(n);
  }
  ~ScopedEnv() {
    if (had_prev) setenv(name, prev.c_str(), 1);
    else unsetenv(name);
  }
};

void warmup_k1(SpecDrafter& d, double step_ms, int steps) {
  for (int i = 0; i < steps; i++) d.record_step(1, 1, step_ms, 0);
}

// Feed a deterministic repeating 16-token pattern so Tier 1 (S4+) has high-confidence candidates up to K=8.
int32_t seed_repeating_suffix(SpecDrafter& d) {
  std::vector<int32_t> pattern;
  for (int i = 0; i < 16; i++) pattern.push_back(100 + i);
  d.observe(pattern.data(), (int)pattern.size(), /*online=*/false);
  d.mark_prompt_end();
  // Repeat the pattern once more online, then feed its first 8 tokens so next 8 tokens match exactly.
  for (int32_t tok : pattern) d.observe_one(tok, /*online=*/true, /*margin=*/2.5f);
  for (int i = 0; i < 8; i++) d.observe_one(pattern[i], /*online=*/true, /*margin=*/2.5f);
  return pattern[7];
}

// Seed an ambiguous low-confidence trigram (a, b) -> c with calibrated p ~= 0.26 (below M5 Pro +2.5% breakeven).
int32_t seed_low_prob_trigram(SpecDrafter& d) {
  const int32_t a = 5001, b = 5002, c = 5003, alt = 5004;
  // Two low-margin occurrences of (a, b) -> c and one of (a, b) -> alt (cnt=2, total=3, ambig>0).
  d.observe_one(9001, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(c, true, 0.5f);  // ambig (margin < 0.9f), w=1
  d.observe_one(9002, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(c, true, 0.5f);  // ambig, w=1 -> cnt=2
  d.observe_one(9003, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  d.observe_one(alt, true, 0.5f);  // ambig, w=1 -> total=3
  // End history with fresh prefix + (a, b) so S4+/S3+ do not match, only Tier 3 trigram fires.
  d.observe_one(9004, false, -1.f);
  d.observe_one(a, false, -1.f);
  d.observe_one(b, false, -1.f);
  return b;
}

void test_legacy_fixed_priors_byte_exact() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "0");
  SpecDrafter d;
  CHECK(!d.norm_curve_enabled());
  for (int k = 1; k <= 8; k++) {
    const float h = d.cost_ms(k);
    const float m = d.cost_miss_ms(k);
    CHECK(std::memcmp(&h, &kLegacyHits[k], sizeof(float)) == 0);
    CHECK(std::memcmp(&m, &kLegacyMiss[k], sizeof(float)) == 0);
  }

  // Legacy mode does not rescale unmeasured K=2..8 after K=1 updates -> reproduces Ultra deadlock at 15.0 ms.
  warmup_k1(d, 15.0, 40);
  CHECK(d.cost_ms(1) < 16.0f);
  for (int k = 2; k <= 8; k++) {
    const float h = d.cost_ms(k);
    const float m = d.cost_miss_ms(k);
    CHECK(std::memcmp(&h, &kLegacyHits[k], sizeof(float)) == 0);
    CHECK(std::memcmp(&m, &kLegacyMiss[k], sizeof(float)) == 0);
  }
  int32_t cur = seed_repeating_suffix(d);
  int32_t out[8] = {};
  int tier = -1;
  int k_ultra_legacy = d.propose(cur, out, tier);
  CHECK(k_ultra_legacy == 1);

  // Legacy mode at M3 Pro (79.8 ms) over-proposes on low-probability ambiguous trigram.
  d.reset();
  warmup_k1(d, 79.8, 40);
  CHECK(d.cost_ms(1) > 75.0f);
  cur = seed_low_prob_trigram(d);
  int k_m3pro_legacy = d.propose(cur, out, tier);
  CHECK(k_m3pro_legacy >= 2);
}

void test_high_bandwidth_reachability() {
  // Default (unset) and explicit MACSEEK_SPEC_NORM_CURVE=1 both enable normalized ratio scaling.
  {
    ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", nullptr);
    SpecDrafter d;
    CHECK(d.norm_curve_enabled());
  }

  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double fast_chips_ms[] = {15.0, 21.9};  // M2/M3 Ultra (15.0 ms), M4 Max (21.9 ms)
  for (double step_ms : fast_chips_ms) {
    // Verify immediate rescaling after the very first K=1 step as well as after convergence.
    for (int warmup_steps : {1, 40}) {
      for (int target_k = 2; target_k <= 8; target_k++) {
        SpecDrafter::Options opt;
        opt.max_k = target_k;
        SpecDrafter ref(opt);
        warmup_k1(ref, 39.0, warmup_steps);
        int32_t cur_ref = seed_repeating_suffix(ref);
        int32_t out_ref[8] = {};
        int tier_ref = 0;
        int k_ref = ref.propose(cur_ref, out_ref, tier_ref);
        CHECK(k_ref >= 2 && tier_ref == 1);

        SpecDrafter d(opt);
        CHECK(d.norm_curve_enabled());
        warmup_k1(d, step_ms, warmup_steps);

        const float c1 = d.cost_ms(1);
        const float base_rate = 1.0f / c1;
        for (int k = 2; k <= 8; k++) {
          const float exp_hit = c1 * (kLegacyHits[k] / 39.0f);
          const float exp_miss = c1 * (kLegacyMiss[k] / 39.0f);
          CHECK(std::fabs(d.cost_ms(k) - exp_hit) < 1e-4f);
          CHECK(std::fabs(d.cost_miss_ms(k) - exp_miss) < 1e-4f);
          // Every draft length K=2..8 must be reachable (rate > base_rate * 1.025) at high confidence.
          const float rate_k = (float)k / d.cost_ms(k);
          CHECK(rate_k > base_rate * 1.025f);
        }

        int32_t cur = seed_repeating_suffix(d);
        int32_t out[8] = {};
        float probs[8] = {};
        int tier = 0;
        int k_got = d.propose(cur, out, tier, probs);
        CHECK(k_got == k_ref);
        CHECK(tier == 1);
      }
    }
  }
}

void test_low_bandwidth_no_overproposal() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double slow_chips_ms[] = {39.0, 59.9, 79.8};  // M5 Pro (39.0), M2 Pro (59.9), M3 Pro (79.8)
  int k_m5_high = 0;
  for (double step_ms : slow_chips_ms) {
    SpecDrafter d;
    warmup_k1(d, step_ms, 40);
    int32_t cur = seed_low_prob_trigram(d);
    int32_t out[8] = {};
    int tier = -1;
    int k_got = d.propose(cur, out, tier);
    CHECK(k_got == 1);
    CHECK(tier == 0);

    // High-confidence repeating suffix must match the M5 Pro reference K on slower Pro chips.
    d.reset();
    warmup_k1(d, step_ms, 40);
    cur = seed_repeating_suffix(d);
    k_got = d.propose(cur, out, tier);
    if (step_ms == 39.0) k_m5_high = k_got;
    CHECK(k_got >= 2 && k_got == k_m5_high);
    CHECK(tier == 1);
  }
}

void test_novel_prose_k1_fallback_parity() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  const double chip_ms[] = {15.0, 21.9, 39.0, 59.9, 79.8};
  for (double step_ms : chip_ms) {
    SpecDrafter d;
    warmup_k1(d, step_ms, 30);
    // Strictly novel token stream (no repeated n-grams).
    for (int i = 0; i < 64; i++) {
      const int32_t tok = 20000 + i;
      d.observe_one(tok, /*online=*/true, /*margin=*/1.2f);
      int32_t out[8] = {};
      int tier = -1;
      int k_got = d.propose(tok, out, tier);
      CHECK(k_got == 1);
      CHECK(tier == 0);
      CHECK(out[0] == tok);
    }
  }
}

void test_per_length_ema_preserved() {
  ScopedEnv env("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_w("MACSEEK_SPEC_WARMUP_STEPS", nullptr);
  SpecDrafter d;
  warmup_k1(d, 21.9, 20);
  const float before_k4_hit = d.cost_ms(4);
  const float before_k4_miss = d.cost_miss_ms(4);
  CHECK(before_k4_hit < kLegacyHits[4]);

  // Execute K=4 (both a hit and a miss) so k_seen_[4] > 0.
  d.record_step(4, 4, 36.0, 1);
  d.record_step(4, 2, 42.0, 1);
  const float measured_k4_hit = d.cost_ms(4);
  const float measured_k4_miss = d.cost_miss_ms(4);
  CHECK(measured_k4_hit != before_k4_hit);
  CHECK(measured_k4_miss != before_k4_miss);

  // Sub-25% K=1 drift (21.9 -> 19.0 ms, ~13%) must preserve measured K=4 bit-for-bit,
  // while unmeasured K=2,3,5..8 continue to rescale from live K=1.
  warmup_k1(d, 19.0, 20);
  CHECK(d.cost_ms(4) == measured_k4_hit);
  CHECK(d.cost_miss_ms(4) == measured_k4_miss);
  float c1 = d.cost_ms(1);
  for (int k : {2, 3, 5, 6, 7, 8}) {
    CHECK(std::fabs(d.cost_ms(k) - c1 * (kLegacyHits[k] / 39.0f)) < 1e-4f);
    CHECK(std::fabs(d.cost_miss_ms(k) - c1 * (kLegacyMiss[k] / 39.0f)) < 1e-4f);
  }

  // A >25% K=1 baseline shift (21.9 -> 15.0 ms, ~31%) must proportionally rescale locked K=4
  // rather than leaving it frozen at the old baseline or resetting it to kLegacyHits[4].
  warmup_k1(d, 15.0, 20);
  CHECK(d.cost_ms(4) < measured_k4_hit);
  CHECK(d.cost_miss_ms(4) < measured_k4_miss);
  const float orig_ratio = measured_k4_hit / measured_k4_miss;
  const float rescaled_ratio = d.cost_ms(4) / d.cost_miss_ms(4);
  CHECK(std::fabs(rescaled_ratio - orig_ratio) < 1e-4f);
  c1 = d.cost_ms(1);
  for (int k : {2, 3, 5, 6, 7, 8}) {
    CHECK(std::fabs(d.cost_ms(k) - c1 * (kLegacyHits[k] / 39.0f)) < 1e-4f);
    CHECK(std::fabs(d.cost_miss_ms(k) - c1 * (kLegacyMiss[k] / 39.0f)) < 1e-4f);
  }
}

std::string repo_root() {
  std::string f = __FILE__;
  auto pos = f.rfind("/tests/");
  return pos != std::string::npos ? f.substr(0, pos) : ".";
}

std::vector<int32_t> load_ids(const std::string& rel_path) {
  std::string path = repo_root() + "/" + rel_path;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<int32_t> ids((size_t)(sz / (std::streamsize)sizeof(int32_t)));
  if (sz > 0) in.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
  return ids;
}

struct ReplayMetrics {
  int total_steps = 0;
  int total_tokens = 0;
  int second_half_spec_steps = 0;
  int total_spec_steps = 0;
  double tok_per_step() const { return total_steps > 0 ? (double)total_tokens / (double)total_steps : 0.0; }
};

// Replay token stream with configurable per-step K=1 latency schedule (ms).
template <typename LatencyFn>
ReplayMetrics replay_with_latency(const std::vector<int32_t>& ids, int prompt_len, LatencyFn k1_ms_at_step,
                                  SpecDrafter::Options opt = {}) {
  SpecDrafter d(opt, nullptr);
  ReplayMetrics m;
  const int N = (int)ids.size();
  if (N < prompt_len + 2) return m;
  if (prompt_len > 0) {
    d.observe(ids.data(), prompt_len, false);
    d.mark_prompt_end();
  }
  const int gen_start = prompt_len;
  const int half_pos = gen_start + (N - gen_start) / 2;
  int pos = gen_start;
  while (pos + 1 < N) {
    int32_t cur = ids[pos];
    d.observe_one(cur, true, -1.0f);
    int32_t in_buf[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(cur, in_buf, tier, pred_p);
    int rem = N - pos;
    if (k > rem) k = rem;

    int keep = 1;
    if (k > 1) {
      m.total_spec_steps++;
      if (pos >= half_pos) m.second_half_spec_steps++;
      for (int j = 1; j < k; j++) {
        if (pos + j < N && in_buf[j] == ids[pos + j]) keep++;
        else break;
      }
    }
    const double base_k1 = k1_ms_at_step(m.total_steps);
    const double ratio = (k == 1) ? 1.0 : ((keep == k) ? (kLegacyHits[k] / 39.0) : (kLegacyMiss[k] / 39.0));
    d.record_step(k, keep, base_k1 * ratio, tier, pred_p);
    for (int j = 1; j < keep && pos + j < N; j++) {
      d.observe_one(ids[pos + j], true, -1.0f);
    }
    pos += keep;
    m.total_tokens += keep;
    m.total_steps++;
  }
  return m;
}

void test_cold_to_warm_recovery() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", nullptr);

  // 1) Synthetic cold 90 ms -> warm 39 ms with zero initial K=1 warmup, plus post-warmup lock at 90 ms.
  {
    SpecDrafter d;
    CHECK(d.warmup_steps() == 4);
    int32_t cur = seed_repeating_suffix(d);
    int32_t out[8] = {};
    int tier = 0;
    // Step 0 speculates with zero K=1 warmup at cold 90 ms scale -> must not lock.
    int k0 = d.propose(cur, out, tier);
    CHECK(k0 >= 2);
    d.record_step(k0, k0, 90.0 * (kLegacyHits[k0] / 39.0), tier);

    // Run 6 cold K=1 steps at 90 ms (exceeds warmup_steps=4), then lock k0 at cold 90 ms latency.
    warmup_k1(d, 90.0, 6);
    int k_cold = d.propose(cur, out, tier);
    CHECK(k_cold >= 2);
    d.record_step(k_cold, k_cold, 90.0 * (kLegacyHits[k_cold] / 39.0), tier);
    const float cold_cost = d.cost_ms(k_cold);
    CHECK(cold_cost > kLegacyHits[k_cold] * 1.3f);

    // Transition to warm 39 ms: >25% baseline drop must rescale locked cost and recover proposals.
    warmup_k1(d, 39.0, 25);
    CHECK(d.cost_ms(k_cold) < cold_cost * 0.80f);
    int k_warm = d.propose(cur, out, tier);
    CHECK(k_warm >= 2 && tier == 1);
  }

  // 2) Prompt replays on long_needle_d50 and code_python: cold 90 ms (first 16 steps) -> warm 39 ms.
  auto cold_to_warm = [](int step) -> double { return step < 16 ? 90.0 : 39.0; };
  {
    auto ids = load_ids("tools/prompts/long_needle_d50.ids");
    CHECK(!ids.empty());
    int plen = ids.size() > 4096 ? (int)ids.size() - 4096 : 64;
    SpecDrafter::Options opt_new;
    SpecDrafter::Options opt_leg;
    opt_leg.warmup_steps = 0;
    ReplayMetrics m_new = replay_with_latency(ids, plen, cold_to_warm, opt_new);
    ReplayMetrics m_leg = replay_with_latency(ids, plen, cold_to_warm, opt_leg);
    CHECK(m_new.second_half_spec_steps > 0);
    CHECK(m_new.tok_per_step() >= m_leg.tok_per_step());
  }
  {
    auto ids = load_ids("tools/prompts/code_python.ids");
    CHECK(!ids.empty());
    SpecDrafter::Options opt_new;
    SpecDrafter::Options opt_leg;
    opt_leg.warmup_steps = 0;
    ReplayMetrics m_new = replay_with_latency(ids, 64, cold_to_warm, opt_new);
    ReplayMetrics m_leg = replay_with_latency(ids, 64, cold_to_warm, opt_leg);
    CHECK(m_new.second_half_spec_steps > 0);
    CHECK(m_new.tok_per_step() >= m_leg.tok_per_step());
  }
}

void test_zero_warmup_ultra_15ms_recovery() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", nullptr);

  // Step 0 speculates with zero K=1 warmup on a 15 ms Ultra chip.
  SpecDrafter::Options opt;
  opt.max_k = 4;
  SpecDrafter d(opt);
  int32_t cur = seed_repeating_suffix(d);
  int32_t out[8] = {};
  int tier = 0;
  int k0 = d.propose(cur, out, tier);
  CHECK(k0 == 4);
  // Record K=2,3,4 before any K=1 warmup at 15 ms Ultra latency.
  for (int k = 2; k <= 4; k++) {
    d.record_step(k, k, 15.0 * (kLegacyHits[k] / 39.0), 1);
  }
  // Because k_seen_[1] == 0 < 4, none of K=2..4 are locked; K=1 warmup at 15 ms rescales all of them.
  warmup_k1(d, 15.0, 20);
  const float c1 = d.cost_ms(1);
  CHECK(c1 < 17.0f);
  for (int k = 2; k <= 4; k++) {
    CHECK(std::fabs(d.cost_ms(k) - c1 * (kLegacyHits[k] / 39.0f)) < 1e-4f);
    CHECK(std::fabs(d.cost_miss_ms(k) - c1 * (kLegacyMiss[k] / 39.0f)) < 1e-4f);
  }
  int k_after = d.propose(cur, out, tier);
  CHECK(k_after == 4 && tier == 1);

  // Zero-warmup 15 ms Ultra prompt replay on code_python must recover proposals vs legacy rollback.
  auto ultra_15ms = [](int) -> double { return 15.0; };
  auto ids = load_ids("tools/prompts/code_python.ids");
  CHECK(!ids.empty());
  SpecDrafter::Options opt_new;
  SpecDrafter::Options opt_leg;
  opt_leg.warmup_steps = 0;
  ReplayMetrics m_new = replay_with_latency(ids, 64, ultra_15ms, opt_new);
  ReplayMetrics m_leg = replay_with_latency(ids, 64, ultra_15ms, opt_leg);
  CHECK(m_new.second_half_spec_steps > 0);
  CHECK(m_new.tok_per_step() >= m_leg.tok_per_step());
}

void test_warmup_steps_env_rollback() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");

  // Default env -> warmup_steps == 4; explicit 0 -> 0; negative -> clamped to 0.
  {
    ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", nullptr);
    SpecDrafter d;
    CHECK(d.warmup_steps() == 4);
  }
  {
    ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", "-5");
    SpecDrafter d;
    CHECK(d.warmup_steps() == 0);
  }
  {
    ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", "0");
    SpecDrafter::Options opt;
    opt.max_k = 4;
    SpecDrafter d(opt);
    CHECK(d.warmup_steps() == 0);

    // Legacy rollback: step-0 K=2,3,4 immediately lock k_seen_[k] > 0, so 15 ms K=1 leaves them stuck near 39 ms priors.
    for (int k = 2; k <= 4; k++) {
      d.record_step(k, k, 15.0 * (kLegacyHits[k] / 39.0), 1);
    }
    warmup_k1(d, 15.0, 40);
    CHECK(d.cost_ms(1) < 16.0f);
    CHECK(d.cost_ms(4) > 60.0f);
    int32_t cur = seed_repeating_suffix(d);
    int32_t out[8] = {};
    int tier = -1;
    int k_legacy = d.propose(cur, out, tier);
    CHECK(k_legacy == 1);

    // Legacy rollback also disables >25% shift rescaling on locked K=4 (21.9 -> 15.0 ms leaves K=4 untouched).
    d.reset();
    warmup_k1(d, 21.9, 20);
    d.record_step(4, 4, 36.0, 1);
    d.record_step(4, 2, 42.0, 1);
    const float locked_hit = d.cost_ms(4);
    const float locked_miss = d.cost_miss_ms(4);
    warmup_k1(d, 15.0, 20);
    CHECK(d.cost_ms(4) == locked_hit);
    CHECK(d.cost_miss_ms(4) == locked_miss);
  }
}

void test_en_prose_novel_parity() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ws("MACSEEK_SPEC_WARMUP_STEPS", nullptr);

  // 1) Strictly novel prose stream across cold-to-warm and 15 ms Ultra must stay at exact 1.000 tok/step.
  std::vector<int32_t> novel(128);
  for (int i = 0; i < 128; i++) novel[i] = 30000 + i;
  auto cold_to_warm = [](int step) -> double { return step < 16 ? 90.0 : 39.0; };
  auto ultra_15ms = [](int) -> double { return 15.0; };
  ReplayMetrics m_novel_c2w = replay_with_latency(novel, 16, cold_to_warm);
  CHECK(m_novel_c2w.total_spec_steps == 0);
  CHECK(std::fabs(m_novel_c2w.tok_per_step() - 1.0) < 1e-9);
  ReplayMetrics m_novel_ultra = replay_with_latency(novel, 16, ultra_15ms);
  CHECK(m_novel_ultra.total_spec_steps == 0);
  CHECK(std::fabs(m_novel_ultra.tok_per_step() - 1.0) < 1e-9);

  // 2) Replay tools/prompts/en_prose.ids under warm 39 ms, cold-to-warm 90->39 ms, and 15 ms Ultra:
  // warm 39 ms and 15 ms Ultra must match exact 1.000 tok/step parity with legacy rollback,
  // and cold-to-warm must never drop below 1.000 tok/step.
  auto ids = load_ids("tools/prompts/en_prose.ids");
  CHECK(!ids.empty());
  auto warm_39ms = [](int) -> double { return 39.0; };
  SpecDrafter::Options opt_leg;
  opt_leg.warmup_steps = 0;
  ReplayMetrics m_warm = replay_with_latency(ids, 32, warm_39ms);
  ReplayMetrics m_warm_leg = replay_with_latency(ids, 32, warm_39ms, opt_leg);
  ReplayMetrics m_ultra = replay_with_latency(ids, 32, ultra_15ms);
  ReplayMetrics m_ultra_leg = replay_with_latency(ids, 32, ultra_15ms, opt_leg);
  ReplayMetrics m_c2w = replay_with_latency(ids, 32, cold_to_warm);
  CHECK(std::fabs(m_warm.tok_per_step() - 1.0) < 1e-6);
  CHECK(m_warm.total_steps == m_warm_leg.total_steps);
  CHECK(std::fabs(m_ultra.tok_per_step() - 1.0) < 1e-6);
  CHECK(m_ultra.total_steps == m_ultra_leg.total_steps);
  CHECK(m_c2w.tok_per_step() >= 1.0);
}

void test_moe_layout_fallback_selection() {
  // 1) Default env (path=1, layout_check=true): path=1 iff probe returns 0 mismatches.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 0; });
    CHECK(p == 1 && calls == 1);
  }
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 1; });
    CHECK(p == 0 && calls == 1);
  }
  {
    // Simulated M3 Max mismatch count (bad=15232) must fall back to TG-memory path=0.
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 1, true, [&] { calls++; return 15232; });
    CHECK(p == 0 && calls == 1);
  }

  // 2) MACSEEK_MOEP_PATH=0 override must select path=0 without running the probe.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, 0, true, [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
  // Explicit MoePrefillArgs::path=0 must also select path=0 without probing.
  {
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(0, 1, true, [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
  // Explicit MoePrefillArgs::path=1 still probes when layout_check=true and falls back on mismatch.
  {
    int calls = 0;
    int p_ok = ms::q::select_moe_prefill_path(1, 0, true, [&] { calls++; return 0; });
    CHECK(p_ok == 1 && calls == 1);
    int p_bad = ms::q::select_moe_prefill_path(1, 0, true, [&] { calls++; return 15232; });
    CHECK(p_bad == 0 && calls == 2);
  }

  // 3) MACSEEK_MOEP_LAYOUT_CHECK=0 disables the startup probe while still honoring MACSEEK_MOEP_PATH=0.
  {
    int calls = 0;
    int p1 = ms::q::select_moe_prefill_path(-1, 1, false, [&] { calls++; return 15232; });
    CHECK(p1 == 1 && calls == 0);
    int p0 = ms::q::select_moe_prefill_path(-1, 0, false, [&] { calls++; return 0; });
    CHECK(p0 == 0 && calls == 0);
  }

  // 4) Environment flag defaults and overrides.
  {
    ScopedEnv ep("MACSEEK_MOEP_PATH", nullptr);
    ScopedEnv ec("MACSEEK_MOEP_LAYOUT_CHECK", nullptr);
    CHECK(ms::env_int("MACSEEK_MOEP_PATH", 1) == 1);
    CHECK(ms::env_int("MACSEEK_MOEP_LAYOUT_CHECK", 1) == 1);
  }
  {
    ScopedEnv ep("MACSEEK_MOEP_PATH", "0");
    ScopedEnv ec("MACSEEK_MOEP_LAYOUT_CHECK", "0");
    int calls = 0;
    int p = ms::q::select_moe_prefill_path(-1, (int)ms::env_int("MACSEEK_MOEP_PATH", 1),
                                           ms::env_int("MACSEEK_MOEP_LAYOUT_CHECK", 1) != 0,
                                           [&] { calls++; return 0; });
    CHECK(p == 0 && calls == 0);
  }
}

struct ExtrapReplayStats {
  int total_steps = 0;
  int total_tokens = 0;
  int k_counts[9] = {};
  double total_ms = 0.0;
  double tok_per_step() const { return total_steps > 0 ? (double)total_tokens / (double)total_steps : 0.0; }
  int k6_to_8() const { return k_counts[6] + k_counts[7] + k_counts[8]; }
};

template <typename StepMsFn>
ExtrapReplayStats replay_with_curve(const std::vector<int32_t>& ids, int prompt_len, StepMsFn step_ms_fn,
                                    SpecDrafter::Options opt = {}) {
  SpecDrafter d(opt, nullptr);
  ExtrapReplayStats st;
  const int N = (int)ids.size();
  if (N < prompt_len + 2) return st;
  if (prompt_len > 0) {
    d.observe(ids.data(), prompt_len, false);
    d.mark_prompt_end();
  }
  int pos = prompt_len;
  while (pos + 1 < N) {
    int32_t cur = ids[pos];
    d.observe_one(cur, true, -1.0f);
    int32_t in_buf[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(cur, in_buf, tier, pred_p);
    int rem = N - pos;
    if (k > rem) k = rem;
    st.k_counts[k]++;

    int keep = 1;
    if (k > 1) {
      for (int j = 1; j < k; j++) {
        if (pos + j < N && in_buf[j] == ids[pos + j]) keep++;
        else break;
      }
    }
    const double ms = step_ms_fn(k, keep);
    st.total_ms += ms;
    d.record_step(k, keep, ms, tier, pred_p);
    for (int j = 1; j < keep && pos + j < N; j++) {
      d.observe_one(ids[pos + j], true, -1.0f);
    }
    pos += keep;
    st.total_tokens += keep;
    st.total_steps++;
  }
  return st;
}

void test_extrap_cost_env_and_legacy_rollback() {
  // 1) Default env (unset) -> disabled (opt-in); explicit 1 -> enabled; explicit 0 -> disabled.
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", nullptr);
    SpecDrafter d;
    CHECK(!d.extrap_cost_enabled());
  }
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", "1");
    SpecDrafter d;
    CHECK(d.extrap_cost_enabled());
  }
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", "0");
    SpecDrafter d;
    CHECK(!d.extrap_cost_enabled());

    // After visiting k=4 on a linear 39 + 12*(k-1) curve, legacy mode must keep k=5..8 at exact kLegacyHits/Miss
    // and effective_cost_ms(k) == cost_ms(k) bit-for-bit.
    warmup_k1(d, 39.0, 10);
    for (int i = 0; i < 8; i++) d.record_step(4, 4, 75.0, 1);
    for (int k = 5; k <= 8; k++) {
      const float ch = d.cost_ms(k);
      const float cm = d.cost_miss_ms(k);
      const float eh = d.effective_cost_ms(k);
      const float em = d.effective_cost_miss_ms(k);
      CHECK(std::memcmp(&ch, &eh, sizeof(float)) == 0);
      CHECK(std::memcmp(&cm, &em, sizeof(float)) == 0);
      CHECK(std::fabs(ch - kLegacyHits[k]) < 1e-4f);
      CHECK(std::fabs(cm - kLegacyMiss[k]) < 1e-4f);
    }
  }

  // 2) Default (unset) and MACSEEK_SPEC_EXTRAP_COST=0 reproduce explicit opt.extrap_cost=0
  // replay decisions bit-for-bit.
  auto ids = load_ids("tools/prompts/json.ids");
  CHECK(!ids.empty());
  auto linear_ms = [](int k, int /*keep*/) -> double { return 39.0 + 12.0 * (k - 1); };
  ExtrapReplayStats st_opt0, st_env0, st_default;
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", "1");
    SpecDrafter::Options opt;
    opt.extrap_cost = 0;
    st_opt0 = replay_with_curve(ids, 64, linear_ms, opt);
  }
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", "0");
    SpecDrafter::Options opt;
    st_env0 = replay_with_curve(ids, 64, linear_ms, opt);
  }
  {
    ScopedEnv env("MACSEEK_SPEC_EXTRAP_COST", nullptr);
    SpecDrafter::Options opt;
    st_default = replay_with_curve(ids, 64, linear_ms, opt);
  }
  CHECK(st_env0.total_steps == st_opt0.total_steps);
  CHECK(st_env0.total_tokens == st_opt0.total_tokens);
  CHECK(st_default.total_steps == st_opt0.total_steps);
  CHECK(st_default.total_tokens == st_opt0.total_tokens);
  for (int k = 1; k <= 8; k++) {
    CHECK(st_env0.k_counts[k] == st_opt0.k_counts[k]);
    CHECK(st_default.k_counts[k] == st_opt0.k_counts[k]);
  }
}

void test_extrap_cost_linear_unlocks_k6_to_k8() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ec("MACSEEK_SPEC_EXTRAP_COST", "1");

  // 1) Unit check: after warming K=1 at 39 ms and measuring K=4 at 75 ms (slope 12 ms/tok),
  // effective_cost_ms(5..8) extrapolates linearly, monotonically, and strictly below kLegacyHits[5..8].
  {
    SpecDrafter d;
    warmup_k1(d, 39.0, 10);
    for (int i = 0; i < 40; i++) {
      d.record_step(4, 4, 75.0, 1);
      d.record_step(4, 1, 75.0, 1);
    }
    const float c1 = d.cost_ms(1);
    const float c4 = d.cost_ms(4);
    const float expected_slope = (c4 - c1) / 3.0f;
    float prev_h = c4;
    float prev_m = d.cost_miss_ms(4);
    for (int k = 5; k <= 8; k++) {
      const float eh = d.effective_cost_ms(k);
      const float em = d.effective_cost_miss_ms(k);
      CHECK(eh > prev_h);
      CHECK(em > prev_m);
      CHECK(em >= eh);
      CHECK(std::fabs(eh - (c4 + expected_slope * (float)(k - 4))) < 1e-3f);
      CHECK(eh < kLegacyHits[k]);
      CHECK(em < kLegacyMiss[k]);
      prev_h = eh;
      prev_m = em;
    }
  }

  // 2) Linear 39 + 12*(k-1) ms replays across structured workloads unlock k=6..8 and beat legacy baseline.
  struct Case {
    const char* name;
    const char* path;
    int prompt_len;
  };
  const Case cases[] = {
      {"code_python", "tools/prompts/code_python.ids", 200},
      {"json", "tools/prompts/json.ids", 200},
      {"code_cpp", "tools/prompts/code_cpp.ids", 32},
      {"long_needle_d50_32k", "tools/prompts/long_needle_d50_32k.ids", 64},
  };
  auto linear_ms = [](int k, int /*keep*/) -> double { return 39.0 + 12.0 * (k - 1); };
  for (const auto& c : cases) {
    auto ids = load_ids(c.path);
    CHECK(!ids.empty());
    int plen = c.prompt_len;

    SpecDrafter::Options opt_on;
    opt_on.extrap_cost = 1;
    SpecDrafter::Options opt_off;
    opt_off.extrap_cost = 0;

    ExtrapReplayStats st_on = replay_with_curve(ids, plen, linear_ms, opt_on);
    ExtrapReplayStats st_off = replay_with_curve(ids, plen, linear_ms, opt_off);
    fprintf(stderr, "  extrap linear %-20s | on: %.4f tok/step k6..8=%d (%d,%d,%d) | off: %.4f tok/step k6..8=%d\n",
           c.name, st_on.tok_per_step(), st_on.k6_to_8(), st_on.k_counts[6], st_on.k_counts[7], st_on.k_counts[8],
           st_off.tok_per_step(), st_off.k6_to_8());
    CHECK(st_off.k6_to_8() == 0);
    CHECK(st_on.k6_to_8() > 0);
    CHECK(st_on.tok_per_step() > st_off.tok_per_step());
  }
}

void test_extrap_cost_cliff_learned_without_override() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ec("MACSEEK_SPEC_EXTRAP_COST", "1");

  // Simulate hardware with linear k=1..4 (39, 51, 63, 75 ms) and a steep cliff at k>=5 (240..360 ms).
  SpecDrafter d;
  warmup_k1(d, 39.0, 10);
  for (int i = 0; i < 20; i++) {
    d.record_step(4, 4, 75.0, 1);
    d.record_step(4, 1, 75.0, 1);
  }
  const float extrap_k6 = d.effective_cost_ms(6);
  CHECK(extrap_k6 < 105.0f);

  // Once k=5..8 are visited with real cliff latencies, per-k EMA buckets take over (k_seen_[k] > 0)
  // and effective_cost_ms(k) returns the directly measured bucket without extrapolation override.
  for (int k = 5; k <= 8; k++) {
    const double cliff_ms = 220.0 + 40.0 * (k - 5);
    for (int i = 0; i < 30; i++) {
      d.record_step(k, k, cliff_ms, 1);
      d.record_step(k, 1, cliff_ms + 20.0, 1);
    }
    CHECK(d.effective_cost_ms(k) == d.cost_ms(k));
    CHECK(d.effective_cost_miss_ms(k) == d.cost_miss_ms(k));
    CHECK(d.cost_ms(k) > 180.0f);
  }

  // With the real cliff learned at k>=5, propose() must avoid cliffed k=5..8 and select k<=4.
  int32_t cur = seed_repeating_suffix(d);
  int32_t out[8] = {};
  int tier = 0;
  int k_chosen = d.propose(cur, out, tier);
  CHECK(k_chosen >= 2 && k_chosen <= 4);
  CHECK(tier == 1);
}

void test_extrap_cost_novel_prose_parity() {
  ScopedEnv env_nc("MACSEEK_SPEC_NORM_CURVE", "1");
  ScopedEnv env_ec("MACSEEK_SPEC_EXTRAP_COST", "1");

  auto linear_ms = [](int k, int /*keep*/) -> double { return 39.0 + 12.0 * (k - 1); };
  auto m5_ms = [](int k, int keep) -> double { return (k == 1) ? 39.0 : ((keep == k) ? kLegacyHits[k] : kLegacyMiss[k]); };

  // 1) Strictly novel stream: exact 1.000 tok/step and zero speculative proposals.
  std::vector<int32_t> novel(160);
  for (int i = 0; i < 160; i++) novel[i] = 40000 + i;
  ExtrapReplayStats st_novel = replay_with_curve(novel, 16, linear_ms);
  CHECK(std::fabs(st_novel.tok_per_step() - 1.0) < 1e-9);
  CHECK(st_novel.k6_to_8() == 0);

  // 2) tools/prompts/en_prose.ids under both linear and M5 Pro curves: exact 1.000 tok/step parity.
  auto ids = load_ids("tools/prompts/en_prose.ids");
  CHECK(!ids.empty());
  ExtrapReplayStats st_lin = replay_with_curve(ids, 32, linear_ms);
  ExtrapReplayStats st_m5 = replay_with_curve(ids, 32, m5_ms);
  CHECK(std::fabs(st_lin.tok_per_step() - 1.0) < 1e-6);
  CHECK(st_lin.k6_to_8() == 0);
  CHECK(std::fabs(st_m5.tok_per_step() - 1.0) < 1e-6);
  CHECK(st_m5.k6_to_8() == 0);
}

}  // namespace

int main() {
  test_legacy_fixed_priors_byte_exact();
  test_high_bandwidth_reachability();
  test_low_bandwidth_no_overproposal();
  test_novel_prose_k1_fallback_parity();
  test_per_length_ema_preserved();
  test_cold_to_warm_recovery();
  test_zero_warmup_ultra_15ms_recovery();
  test_warmup_steps_env_rollback();
  test_en_prose_novel_parity();
  test_moe_layout_fallback_selection();
  test_extrap_cost_env_and_legacy_rollback();
  test_extrap_cost_linear_unlocks_k6_to_k8();
  test_extrap_cost_cliff_learned_without_override();
  test_extrap_cost_novel_prose_parity();
  printf("test_spec_drafter_portability: all checks passed\n");
  return 0;
}
