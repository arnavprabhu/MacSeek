// CPU-runnable unit tests for SpecDrafter raw-probability calibration, convergence, env flag, and prompt replays.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "model/spec_drafter.hpp"

using namespace ms::ds41;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (cond) {                                                                          \
      g_pass++;                                                                          \
    } else {                                                                             \
      g_fail++;                                                                          \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                    \
    }                                                                                    \
  } while (0)

namespace {

// Warm M5 Pro per-step timing curves matching SpecDrafter::reset_stats() (ms/step).
constexpr double kWarmHitMs[9]  = {0.0, 39.0, 50.5, 62.0, 74.0, 90.0, 107.0, 125.0, 143.0};
constexpr double kWarmMissMs[9] = {0.0, 39.0, 58.0, 71.0, 85.0, 102.0, 120.0, 138.0, 156.0};

std::string repo_root() {
  std::string f = __FILE__;
  auto pos = f.rfind("/tests/");
  return pos != std::string::npos ? f.substr(0, pos) : ".";
}

std::vector<int32_t> load_ids(const std::string& rel_path) {
  std::string path = repo_root() + "/" + rel_path;
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    fprintf(stderr, "ERROR: failed to open %s\n", path.c_str());
    return {};
  }
  std::streamsize sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<int32_t> ids((size_t)(sz / (std::streamsize)sizeof(int32_t)));
  if (sz > 0) in.read(reinterpret_cast<char*>(ids.data()), (std::streamsize)(ids.size() * sizeof(int32_t)));
  return ids;
}

// Build a SpecDrafter isolated to Tier 3 (Trigram) with deterministic raw_p = 0.75f
// for context (kTokA, kTokB) -> kTokC (cnt=3, total=3, forced=0, ambig=0 => 3/(3+1) = 0.75).
constexpr int32_t kTokA = 1001;
constexpr int32_t kTokB = 1002;
constexpr int32_t kTokC = 1003;
constexpr int32_t kTokSep = 2000;

SpecDrafter make_trigram_drafter(bool raw_prob_cal) {
  SpecDrafter::Options o;
  o.max_k = 2;
  o.min_suffix = 99;  // disable Tier 1/2 suffix matching so only Tier 3 fires
  o.use_trigram = true;
  o.use_bigram = false;
  o.use_resync = false;
  o.use_byte = false;
  o.use_rare = false;
  o.use_indent = false;
  o.adaptive = true;
  o.raw_prob_cal = raw_prob_cal;
  SpecDrafter d(o, nullptr);
  for (int i = 0; i < 3; i++) {
    d.observe_one(kTokSep + i, false, -1.0f);
    d.observe_one(kTokA, false, -1.0f);
    d.observe_one(kTokB, false, -1.0f);
    d.observe_one(kTokC, false, -1.0f);
  }
  d.observe_one(kTokSep + 100, false, -1.0f);
  d.observe_one(kTokA, false, -1.0f);
  d.observe_one(kTokB, false, -1.0f);
  d.mark_prompt_end();
  return d;
}

struct ConvResult {
  bool shut_off = false;
  int shut_off_step = -1;
  float last_out_p = 0.0f;
  int active_steps = 0;
};

ConvResult run_convergence(float true_h, bool raw_prob_cal, int steps = 200) {
  SpecDrafter d = make_trigram_drafter(raw_prob_cal);
  ConvResult res;
  float acc = 0.0f;
  for (int s = 0; s < steps; s++) {
    int32_t out_toks[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(kTokB, out_toks, tier, pred_p);
    if (k == 1) {
      res.shut_off = true;
      res.shut_off_step = s;
      break;
    }
    res.active_steps++;
    res.last_out_p = pred_p[1];
    acc += true_h;
    bool hit = (acc >= 1.0f - 1e-6f);
    if (hit) acc -= 1.0f;
    int keep = hit ? 2 : 1;
    d.record_step(k, keep, hit ? kWarmHitMs[2] : kWarmMissMs[2], tier, pred_p);
  }
  return res;
}

void test_ema_convergence() {
  const float hit_rates[] = {0.00f, 0.25f, 0.35f, 0.40f, 0.50f, 0.85f};
  for (float h : hit_rates) {
    ConvResult raw = run_convergence(h, /*raw_prob_cal=*/true);
    ConvResult leg = run_convergence(h, /*raw_prob_cal=*/false);
    fprintf(stderr,
            "  conv h=%.2f | raw: shut_off=%d(step=%d) last_p=%.3f | legacy: shut_off=%d(step=%d) last_p=%.3f\n",
            h, (int)raw.shut_off, raw.shut_off_step, raw.last_out_p,
            (int)leg.shut_off, leg.shut_off_step, leg.last_out_p);

    if (h < 0.438f) {
      // Sub-breakeven tiers (0.00, 0.25, 0.35, 0.40) must drop below 0.438 and shut off cleanly.
      CHECK(raw.shut_off);
      CHECK(raw.shut_off_step >= 0 && raw.shut_off_step < 120);
    } else {
      // Profitable tiers (0.50, 0.85) must stay active and converge near true_h.
      CHECK(!raw.shut_off);
      CHECK(std::fabs(raw.last_out_p - h) < 0.05f);
    }

    // Legacy self-referential calibration fails to shut off 0.35 and 0.40 tiers (sqrt fixed point > 0.438).
    if (h == 0.35f || h == 0.40f) {
      CHECK(!leg.shut_off);
      CHECK(leg.last_out_p > 0.438f);
    }
  }
}

void test_out_p_calibrated_and_fallback() {
  // 1) Verify out_p[1] delivers calibrated probabilities (for Model::verify_step prefetch gating), not raw_p.
  SpecDrafter d = make_trigram_drafter(/*raw_prob_cal=*/true);
  int32_t out_toks[8] = {};
  float pred_p0[8] = {};
  int tier = 0;
  int k0 = d.propose(kTokB, out_toks, tier, pred_p0);
  CHECK(k0 == 2);
  CHECK(tier == 3);
  // Initial Tier 3 prior is h_sum=4.2 / p_sum=5.0 = 0.84; raw_p=0.75 => calibrated ~0.63.
  CHECK(std::fabs(pred_p0[1] - 0.75f * (4.2f / 5.0f)) < 1e-3f);

  // Feed 3 consecutive misses; calibrated out_p[1] must drop noticeably below initial value.
  for (int i = 0; i < 3; i++) {
    int k = d.propose(kTokB, out_toks, tier, pred_p0);
    if (k == 2) d.record_step(2, 1, kWarmMissMs[2], tier, pred_p0);
  }
  float pred_p1[8] = {};
  int k1 = d.propose(kTokB, out_toks, tier, pred_p1);
  if (k1 == 2) {
    CHECK(pred_p1[1] < 0.55f);
  }

  // 2) Verify calibration works identically when out_p == nullptr (last_raw_p_ is still populated).
  SpecDrafter d_null = make_trigram_drafter(/*raw_prob_cal=*/true);
  int shut_step_null = -1;
  for (int s = 0; s < 20; s++) {
    int k = d_null.propose(kTokB, out_toks, tier, nullptr);
    if (k == 1) { shut_step_null = s; break; }
    d_null.record_step(k, 1, kWarmMissMs[2], tier, nullptr);
  }
  CHECK(shut_step_null >= 0 && shut_step_null <= 5);

  // 3) Edge case: record_step() called without prior propose() (after reset()) falls back safely without distortion.
  d.reset();
  float bogus_pred[8] = {1.0f, 0.60f, 0.50f, 0.40f, 0.30f, 0.20f, 0.10f, 0.05f};
  d.record_step(2, 1, kWarmMissMs[2], 3, bogus_pred);
  d.record_step(2, 2, kWarmHitMs[2], 3, nullptr);
  CHECK(d.tier_props(3) == 2);
  CHECK(d.tier_hits(3) == 1);
  CHECK(std::isfinite(d.cost_ms(2)));
  CHECK(std::isfinite(d.cost_miss_ms(2)));
}

void test_env_flag() {
  unsetenv("MACSEEK_SPEC_RAW_CAL");
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == true);
  }
  setenv("MACSEEK_SPEC_RAW_CAL", "1", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == true);
  }
  setenv("MACSEEK_SPEC_RAW_CAL", "0", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.raw_prob_cal == false);
  }
  unsetenv("MACSEEK_SPEC_RAW_CAL");

  unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");
  {
    SpecDrafter::Options o;
    CHECK(o.reset_tier_on_sync == true);
  }
  setenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC", "1", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.reset_tier_on_sync == true);
  }
  setenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC", "0", 1);
  {
    SpecDrafter::Options o;
    CHECK(o.reset_tier_on_sync == false);
  }
  unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");

  // Default (unset) is 0 (opt-in); explicit 1 enables; explicit 0 disables.
  unsetenv("MACSEEK_SPEC_EXTRAP_COST");
  {
    SpecDrafter d;
    CHECK(d.extrap_cost_enabled() == false);
  }
  setenv("MACSEEK_SPEC_EXTRAP_COST", "1", 1);
  {
    SpecDrafter d;
    CHECK(d.extrap_cost_enabled() == true);
  }
  setenv("MACSEEK_SPEC_EXTRAP_COST", "0", 1);
  {
    SpecDrafter d;
    CHECK(d.extrap_cost_enabled() == false);
  }
  unsetenv("MACSEEK_SPEC_EXTRAP_COST");
}

struct ReplayStats {
  int steps = 0;
  int spec_steps = 0;
  int k1_steps = 0;
  int miss_steps = 0;
  long drafts_prop = 0;
  long drafts_acc = 0;
  double total_ms = 0.0;
  double wasted_miss_ms = 0.0;

  double tok_per_step() const {
    return steps > 0 ? (double)(steps + drafts_acc) / (double)steps : 0.0;
  }

  bool operator==(const ReplayStats& o) const {
    return steps == o.steps && spec_steps == o.spec_steps && k1_steps == o.k1_steps &&
           miss_steps == o.miss_steps && drafts_prop == o.drafts_prop && drafts_acc == o.drafts_acc;
  }
};

ReplayStats replay_generation(SpecDrafter& d, const std::vector<int32_t>& ids, int prompt_len,
                              std::vector<int32_t>* emitted = nullptr) {
  ReplayStats st;
  const int N = (int)ids.size();
  if (N < prompt_len + 2) return st;

  int pos = prompt_len;
  while (pos + 1 < N) {
    int32_t cur = ids[pos];
    d.observe_one(cur, true, -1.0f);
    if (emitted) emitted->push_back(cur);
    int32_t in_buf[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k = d.propose(cur, in_buf, tier, pred_p);
    int rem = N - pos;
    if (k > rem) k = rem;

    int keep = 1;
    if (k > 1) {
      st.spec_steps++;
      st.drafts_prop += (k - 1);
      for (int j = 1; j < k; j++) {
        if (pos + j < N && in_buf[j] == ids[pos + j]) {
          keep++;
        } else {
          break;
        }
      }
      st.drafts_acc += (keep - 1);
      if (keep == 1) {
        st.miss_steps++;
        st.wasted_miss_ms += (kWarmMissMs[k] - kWarmHitMs[1]);
      }
    } else {
      st.k1_steps++;
    }

    double step_ms = (k == 1) ? kWarmHitMs[1] : ((keep == k) ? kWarmHitMs[k] : kWarmMissMs[k]);
    st.total_ms += step_ms;
    d.record_step(k, keep, step_ms, tier, pred_p);

    for (int j = 1; j < keep && pos + j < N; j++) {
      d.observe_one(ids[pos + j], true, -1.0f);
      if (emitted) emitted->push_back(ids[pos + j]);
    }
    pos += keep;
    st.steps++;
  }
  return st;
}

ReplayStats replay_tokens(const std::vector<int32_t>& ids, int prompt_len, SpecDrafter::Options opt) {
  SpecDrafter d(opt, nullptr);
  const int N = (int)ids.size();
  if (N < prompt_len + 2) return {};

  if (prompt_len > 0) {
    d.observe(ids.data(), prompt_len, false);
    d.mark_prompt_end();
  }
  return replay_generation(d, ids, prompt_len, nullptr);
}

void test_prompt_replays() {
  struct Case {
    const char* name;
    const char* path;
    int prompt_len;
  };
  const Case cases[] = {
      {"code_python", "tools/prompts/code_python.ids", 64},
      {"json", "tools/prompts/json.ids", 64},
      {"en_prose", "tools/prompts/en_prose.ids", 32},
      {"long_needle_d50", "tools/prompts/long_needle_d50.ids", 0},
  };

  int total_raw_misses = 0;
  int total_leg_misses = 0;

  for (const auto& c : cases) {
    auto ids = load_ids(c.path);
    CHECK(!ids.empty());
    if (ids.empty()) continue;

    // For long_needle_d50 (199K tokens), seed the prompt prefix and replay the final 4096 tokens.
    int plen = c.prompt_len;
    if (plen == 0 && ids.size() > 4096) plen = (int)ids.size() - 4096;

    unsetenv("MACSEEK_SPEC_RAW_CAL");
    SpecDrafter::Options opt_raw;
    CHECK(opt_raw.raw_prob_cal == true);
    ReplayStats st_raw = replay_tokens(ids, plen, opt_raw);

    SpecDrafter::Options opt_leg;
    opt_leg.raw_prob_cal = false;
    ReplayStats st_leg = replay_tokens(ids, plen, opt_leg);

    // Verify MACSEEK_SPEC_RAW_CAL=0 matches legacy behavior bit-for-bit.
    setenv("MACSEEK_SPEC_RAW_CAL", "0", 1);
    SpecDrafter::Options opt_env0;
    CHECK(opt_env0.raw_prob_cal == false);
    ReplayStats st_env0 = replay_tokens(ids, plen, opt_env0);
    unsetenv("MACSEEK_SPEC_RAW_CAL");

    CHECK(st_env0 == st_leg);

    fprintf(stderr,
            "  replay %-16s | raw: spec=%d miss=%d k1=%d acc=%ld/%ld waste=%.1fms | "
            "leg: spec=%d miss=%d k1=%d acc=%ld/%ld waste=%.1fms\n",
            c.name, st_raw.spec_steps, st_raw.miss_steps, st_raw.k1_steps, st_raw.drafts_acc, st_raw.drafts_prop,
            st_raw.wasted_miss_ms, st_leg.spec_steps, st_leg.miss_steps, st_leg.k1_steps, st_leg.drafts_acc,
            st_leg.drafts_prop, st_leg.wasted_miss_ms);

    // Raw probability calibration must reduce miss steps and wasted miss time on all four prompts.
    CHECK(st_raw.miss_steps < st_leg.miss_steps);
    CHECK(st_raw.wasted_miss_ms < st_leg.wasted_miss_ms);
    if (std::string(c.name) == "en_prose") {
      // On novel English prose, raw calibration must produce stronger K=1 fallback.
      CHECK(st_raw.k1_steps > st_leg.k1_steps);
    }

    total_raw_misses += st_raw.miss_steps;
    total_leg_misses += st_leg.miss_steps;
  }

  CHECK(total_raw_misses <= total_leg_misses);
}

void test_sync_prompt_resets_tier_preserves_costs() {
  // Build base prompt that triggers Tier 3 (Trigram) with raw_p = 0.75f at (kTokA, kTokB) -> kTokC.
  std::vector<int32_t> base_prompt;
  for (int i = 0; i < 3; i++) {
    base_prompt.push_back(kTokSep + i);
    base_prompt.push_back(kTokA);
    base_prompt.push_back(kTokB);
    base_prompt.push_back(kTokC);
  }
  const size_t ckpt_pos = base_prompt.size();
  base_prompt.push_back(kTokSep + 100);
  base_prompt.push_back(kTokA);
  base_prompt.push_back(kTokB);

  auto make_opts = [](bool reset_on_sync) {
    SpecDrafter::Options o;
    o.max_k = 2;
    o.min_suffix = 99;
    o.use_trigram = true;
    o.use_bigram = false;
    o.use_resync = false;
    o.use_byte = false;
    o.use_rare = false;
    o.use_indent = false;
    o.adaptive = true;
    o.raw_prob_cal = true;
    o.reset_tier_on_sync = reset_on_sync;
    return o;
  };

  auto lock_out_tier3 = [](SpecDrafter& d) {
    // Warm K=1 cost away from legacy 39.0ms and drive Tier 3 into lockout via consecutive misses.
    d.record_step(1, 1, 52.0, 0, nullptr);
    int32_t out_toks[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    bool locked_out = false;
    for (int s = 0; s < 20; s++) {
      int k = d.propose(kTokB, out_toks, tier, pred_p);
      if (k == 1) {
        locked_out = true;
        break;
      }
      d.record_step(k, 1, 80.0, tier, pred_p);
    }
    return locked_out;
  };

  // 1) reset_tier_on_sync=true: Incremental and RolledBack both reset tier priors while keeping costs warm.
  {
    SpecDrafter d(make_opts(true), nullptr);
    CHECK(d.sync_prompt(base_prompt.data(), base_prompt.size(), ckpt_pos) == SpecDrafter::SyncMode::Incremental);
    CHECK(lock_out_tier3(d));
    CHECK(d.tier_props(3) > 0);

    const float cost_k1 = d.cost_ms(1);
    const float cost_k2 = d.cost_ms(2);
    const float cost_miss_k2 = d.cost_miss_ms(2);
    CHECK(std::fabs(cost_k1 - 39.0f) > 1.0f);
    CHECK(std::fabs(cost_miss_k2 - 58.0f) > 1.0f);

    // Turn 2 (Incremental): extend history cleanly and sync_prompt.
    std::vector<int32_t> inc_prompt = base_prompt;
    inc_prompt.push_back(kTokC);  // completes (kTokA, kTokB)->kTokC so cnt=4, total=4 => raw_p=0.80
    inc_prompt.push_back(kTokSep + 101);
    inc_prompt.push_back(kTokA);
    inc_prompt.push_back(kTokB);
    auto mode_inc = d.sync_prompt(inc_prompt.data(), inc_prompt.size(), ckpt_pos);
    CHECK(mode_inc == SpecDrafter::SyncMode::Incremental);
    CHECK(d.cost_ms(1) == cost_k1);
    CHECK(d.cost_ms(2) == cost_k2);
    CHECK(d.cost_miss_ms(2) == cost_miss_k2);
    CHECK(d.tier_props(3) == 0);
    CHECK(d.tier_hits(3) == 0);

    int32_t out_toks[8] = {};
    float pred_p[8] = {};
    int tier = 0;
    int k_after_inc = d.propose(kTokB, out_toks, tier, pred_p);
    CHECK(k_after_inc == 2);
    CHECK(tier == 3);
    CHECK(std::fabs(pred_p[1] - 0.80f * (4.2f / 5.0f)) < 1e-3f);

    // Lock out Tier 3 again and warm K=1 cost further, then trigger RolledBack via diverged suffix at checkpoint.
    CHECK(lock_out_tier3(d));
    d.record_step(1, 1, 60.0, 0, nullptr);
    const float cost_k1_rb = d.cost_ms(1);
    const float cost_k2_rb = d.cost_ms(2);
    const float cost_miss_k2_rb = d.cost_miss_ms(2);

    std::vector<int32_t> rb_prompt(base_prompt.begin(), base_prompt.begin() + (ptrdiff_t)ckpt_pos);
    rb_prompt.push_back(kTokSep + 202);
    rb_prompt.push_back(kTokA);
    rb_prompt.push_back(kTokB);
    auto mode_rb = d.sync_prompt(rb_prompt.data(), rb_prompt.size(), ckpt_pos);
    CHECK(mode_rb == SpecDrafter::SyncMode::RolledBack);
    CHECK(d.cost_ms(1) == cost_k1_rb);
    CHECK(d.cost_ms(2) == cost_k2_rb);
    CHECK(d.cost_miss_ms(2) == cost_miss_k2_rb);
    CHECK(d.tier_props(3) == 0);
    CHECK(d.tier_hits(3) == 0);

    int k_after_rb = d.propose(kTokB, out_toks, tier, pred_p);
    CHECK(k_after_rb == 2);
    CHECK(tier == 3);
    CHECK(std::fabs(pred_p[1] - 0.75f * (4.2f / 5.0f)) < 1e-3f);
  }

  // 2) MACSEEK_SPEC_RESET_TIER_ON_SYNC=0: locked-out tier stays locked out across Incremental and RolledBack.
  {
    setenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC", "0", 1);
    SpecDrafter::Options o = make_opts(false);
    SpecDrafter::Options o_env;
    CHECK(o_env.reset_tier_on_sync == false);
    o.reset_tier_on_sync = o_env.reset_tier_on_sync;
    unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");

    SpecDrafter d(o, nullptr);
    CHECK(d.sync_prompt(base_prompt.data(), base_prompt.size(), ckpt_pos) == SpecDrafter::SyncMode::Incremental);
    CHECK(lock_out_tier3(d));
    const long props_before = d.tier_props(3);
    CHECK(props_before > 0);

    std::vector<int32_t> inc_prompt = base_prompt;
    inc_prompt.push_back(kTokSep + 101);
    inc_prompt.push_back(kTokA);
    inc_prompt.push_back(kTokB);
    CHECK(d.sync_prompt(inc_prompt.data(), inc_prompt.size(), base_prompt.size()) == SpecDrafter::SyncMode::Incremental);
    CHECK(d.tier_props(3) == props_before);
    int32_t out_toks[8] = {};
    int tier = 0;
    CHECK(d.propose(kTokB, out_toks, tier, nullptr) == 1);

    std::vector<int32_t> rb_prompt(inc_prompt.begin(), inc_prompt.begin() + (ptrdiff_t)base_prompt.size());
    rb_prompt.push_back(kTokSep + 202);
    rb_prompt.push_back(kTokA);
    rb_prompt.push_back(kTokB);
    CHECK(d.sync_prompt(rb_prompt.data(), rb_prompt.size(), base_prompt.size()) == SpecDrafter::SyncMode::RolledBack);
    CHECK(d.tier_props(3) == props_before);
    CHECK(d.propose(kTokB, out_toks, tier, nullptr) == 1);
  }
}

void test_multiturn_prose_to_structured_recovery() {
  const auto prose_ids = load_ids("tools/prompts/en_prose.ids");
  const auto py_ids = load_ids("tools/prompts/code_python.ids");
  const auto json_ids = load_ids("tools/prompts/json.ids");
  CHECK(!prose_ids.empty());
  CHECK(!py_ids.empty());
  CHECK(!json_ids.empty());
  if (prose_ids.empty() || py_ids.empty() || json_ids.empty()) return;

  constexpr int kProsePromptLen = 32;
  constexpr int kTurn2PromptLen = 64;

  struct TwoTurnResult {
    ReplayStats turn1;
    ReplayStats turn2;
    SpecDrafter::SyncMode turn2_mode = SpecDrafter::SyncMode::FullReset;
  };

  auto run_two_turn = [&](const std::vector<int32_t>& turn1_ids, int turn1_plen,
                          const std::vector<int32_t>& turn2_ids, int turn2_plen,
                          SpecDrafter::Options opt, bool use_rollback) -> TwoTurnResult {
    SpecDrafter d(opt, nullptr);
    TwoTurnResult res;

    // Turn 1: prompt + decode.
    std::vector<int32_t> p1(turn1_ids.begin(), turn1_ids.begin() + turn1_plen);
    const size_t cut1 = use_rollback ? (p1.size() - 1) : p1.size();
    d.sync_prompt(p1.data(), p1.size(), cut1);
    std::vector<int32_t> conv = p1;
    res.turn1 = replay_generation(d, turn1_ids, turn1_plen, &conv);

    // Turn 2: either exact continuation (Incremental) or stripped reply at checkpoint (RolledBack).
    std::vector<int32_t> p2;
    if (use_rollback) {
      p2.assign(conv.begin(), conv.begin() + (ptrdiff_t)cut1);
      p2.push_back(999991);  // distinct turn-boundary marker simulating stripped <think> reply
    } else {
      p2 = conv;
    }
    p2.insert(p2.end(), turn2_ids.begin(), turn2_ids.begin() + turn2_plen);
    res.turn2_mode = d.sync_prompt(p2.data(), p2.size(), p2.size());
    res.turn2 = replay_generation(d, turn2_ids, turn2_plen, nullptr);
    return res;
  };

  struct Turn2Case {
    const char* name;
    const std::vector<int32_t>* ids;
    int prompt_len;
  };
  const Turn2Case structured_cases[] = {
      {"code_python", &py_ids, kTurn2PromptLen},
      {"json", &json_ids, kTurn2PromptLen},
  };

  for (bool use_rollback : {false, true}) {
    const char* mode_name = use_rollback ? "RolledBack" : "Incremental";
    const auto expected_mode = use_rollback ? SpecDrafter::SyncMode::RolledBack : SpecDrafter::SyncMode::Incremental;

    for (const auto& c : structured_cases) {
      unsetenv("MACSEEK_SPEC_RAW_CAL");
      unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");
      SpecDrafter::Options opt_on;
      CHECK(opt_on.reset_tier_on_sync == true);
      TwoTurnResult r_on = run_two_turn(prose_ids, kProsePromptLen, *c.ids, c.prompt_len, opt_on, use_rollback);

      SpecDrafter::Options opt_off;
      opt_off.reset_tier_on_sync = false;
      TwoTurnResult r_off = run_two_turn(prose_ids, kProsePromptLen, *c.ids, c.prompt_len, opt_off, use_rollback);

      setenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC", "0", 1);
      SpecDrafter::Options opt_env0;
      CHECK(opt_env0.reset_tier_on_sync == false);
      TwoTurnResult r_env0 = run_two_turn(prose_ids, kProsePromptLen, *c.ids, c.prompt_len, opt_env0, use_rollback);
      unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");

      fprintf(stderr,
              "  multiturn %-11s en_prose->%-11s | reset=1: %.4f tok/step (acc=%ld/%ld) | "
              "reset=0: %.4f tok/step (acc=%ld/%ld) | en_prose=%.4f\n",
              mode_name, c.name, r_on.turn2.tok_per_step(), r_on.turn2.drafts_acc, r_on.turn2.drafts_prop,
              r_off.turn2.tok_per_step(), r_off.turn2.drafts_acc, r_off.turn2.drafts_prop,
              r_on.turn1.tok_per_step());

      CHECK(r_on.turn2_mode == expected_mode);
      CHECK(r_off.turn2_mode == expected_mode);
      CHECK(r_env0.turn2_mode == expected_mode);
      // Turn 1 en_prose parity: 1.000 tok/step (0 accepted drafts).
      CHECK(r_on.turn1.drafts_acc == 0);
      CHECK(std::fabs(r_on.turn1.tok_per_step() - 1.0) < 1e-9);
      // Turn 2 structured recovery: resetting tier priors on sync_prompt beats carrying prose lockouts.
      CHECK(r_on.turn2.tok_per_step() > r_off.turn2.tok_per_step());
      CHECK(r_on.turn2.drafts_acc > r_off.turn2.drafts_acc);
      // MACSEEK_SPEC_RESET_TIER_ON_SYNC=0 rollback matches explicit reset_tier_on_sync=false bit-for-bit.
      CHECK(r_env0.turn1 == r_off.turn1);
      CHECK(r_env0.turn2 == r_off.turn2);
    }

    // Verify novel Turn 2 en_prose after code_python preserves 1.000 tok/step parity (no extra verify cost).
    unsetenv("MACSEEK_SPEC_RAW_CAL");
    unsetenv("MACSEEK_SPEC_RESET_TIER_ON_SYNC");
    SpecDrafter::Options opt_on;
    TwoTurnResult r_code_to_prose =
        run_two_turn(py_ids, kTurn2PromptLen, prose_ids, kProsePromptLen, opt_on, use_rollback);
    CHECK(r_code_to_prose.turn2_mode == expected_mode);
    CHECK(r_code_to_prose.turn2.drafts_acc == 0);
    CHECK(std::fabs(r_code_to_prose.turn2.tok_per_step() - 1.0) < 1e-9);
  }
}

void test_partial_hit_attribution_and_continuous_acceptance() {
  // 1) Partial-hit EMA attribution: for k=6, keep=5 (4/5 drafts accepted), blended EMA routes 80% of weight
  // to cost_hit_[6] and only 20% to cost_miss_[6], whereas legacy extrap_cost=0 dumps 100% into cost_miss_[6].
  {
    SpecDrafter::Options opt_new;
    opt_new.extrap_cost = 1;
    opt_new.norm_curve = 0;
    SpecDrafter d_new(opt_new, nullptr);

    SpecDrafter::Options opt_leg;
    opt_leg.extrap_cost = 0;
    opt_leg.norm_curve = 0;
    SpecDrafter d_leg(opt_leg, nullptr);

    const float init_hit = d_new.cost_ms(6);
    const float init_miss = d_new.cost_miss_ms(6);
    CHECK(std::fabs(init_hit - d_leg.cost_ms(6)) < 1e-6f);
    CHECK(std::fabs(init_miss - d_leg.cost_miss_ms(6)) < 1e-6f);

    // High-acceptance partial hit (keep=5 of k=6) at 150 ms:
    d_new.record_step(6, 5, 150.0, 1);
    d_leg.record_step(6, 5, 150.0, 1);
    // Legacy dumps full 0.12 EMA into cost_miss_[6] and leaves cost_hit_[6] untouched.
    CHECK(d_leg.cost_ms(6) == init_hit);
    CHECK(d_leg.cost_miss_ms(6) > d_new.cost_miss_ms(6));
    // Blended updates both proportionally: w_hit = 0.8 (a_hit = 0.096), w_miss = 0.2 (a_miss = 0.024).
    CHECK(std::fabs(d_new.cost_ms(6) - (init_hit * (1.0f - 0.096f) + 150.0f * 0.096f)) < 1e-3f);
    CHECK(std::fabs(d_new.cost_miss_ms(6) - (init_miss * (1.0f - 0.024f) + 150.0f * 0.024f)) < 1e-3f);

    // Full hit (keep == k): cost_miss_[6] untouched, cost_hit_[6] updated with full 0.12 EMA.
    const float before_full_hit_h = d_new.cost_ms(6);
    const float before_full_hit_m = d_new.cost_miss_ms(6);
    d_new.record_step(6, 6, 95.0, 1);
    CHECK(d_new.cost_miss_ms(6) == before_full_hit_m);
    CHECK(std::fabs(d_new.cost_ms(6) - (before_full_hit_h * 0.88f + 95.0f * 0.12f)) < 1e-3f);

    // Full miss (keep == 1): cost_hit_[6] untouched, cost_miss_[6] updated with full 0.12 EMA.
    const float before_full_miss_h = d_new.cost_ms(6);
    const float before_full_miss_m = d_new.cost_miss_ms(6);
    d_new.record_step(6, 1, 140.0, 1);
    CHECK(d_new.cost_ms(6) == before_full_miss_h);
    CHECK(std::fabs(d_new.cost_miss_ms(6) - (before_full_miss_m * 0.88f + 140.0f * 0.12f)) < 1e-3f);
  }

  // 2) Continuous acceptance pricing vs binary reach on a length-6 suffix match with hit/miss spread:
  // With L=6 (p1=0.95, decay=0.99), reach drops to ~0.61 by k=8 while acc_frac=(e_toks-1)/(k-1) stays ~0.78,
  // so extrap_cost=1 prices partial hits fairly and selects a longer k than legacy binary reach.
  {
    auto run_suffix_l6 = [](int extrap_cost) -> int {
      SpecDrafter::Options opt;
      opt.extrap_cost = extrap_cost;
      opt.norm_curve = 0;
      SpecDrafter d(opt, nullptr);
      // Warm K=1 at 39 ms; converge k=2..8 directly to identical hit/miss curves so only e_cost pricing differs.
      for (int i = 0; i < 6; i++) d.record_step(1, 1, 39.0, 0);
      for (int k = 2; k <= 8; k++) {
        for (int i = 0; i < 40; i++) {
          d.record_step(k, k, 39.0 + 12.0 * (k - 1), 0);
          d.record_step(k, 1, 39.0 + 16.0 * (k - 1), 0);
        }
      }
      // Single L=6 suffix match (len_prior=0.95, decay=0.99) -> high-confidence 8-token candidate.
      std::vector<int32_t> pat;
      for (int i = 0; i < 16; i++) pat.push_back(7000 + i);
      d.observe(pat.data(), (int)pat.size(), false);
      d.mark_prompt_end();
      d.observe_one(9999, true, 2.0f);
      for (int i = 0; i < 6; i++) d.observe_one(pat[i], true, 2.0f);
      int32_t out[8] = {};
      int tier = 0;
      return d.propose(pat[5], out, tier);
    };
    int k_cont = run_suffix_l6(1);
    int k_bin = run_suffix_l6(0);
    CHECK(k_cont > k_bin);
  }
}

}  // namespace

int main() {
  test_ema_convergence();
  test_out_p_calibrated_and_fallback();
  test_env_flag();
  test_prompt_replays();
  test_sync_prompt_resets_tier_preserves_costs();
  test_multiturn_prose_to_structured_recovery();
  test_partial_hit_attribution_and_continuous_acceptance();
  fprintf(stderr, "test_spec_drafter_cal: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
