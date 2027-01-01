// Pure-CPU unit and simulation tests for slot-aware decode/verify prefetch policy.
// Covers:
//  1) Default-on mode (MACSEEK_PF_SLOT_AUTO=1, MACSEEK_PF_COUNT_INFLIGHT=1) and rollback (=0) behavior
//  2) Slot-size threshold selection (MACSEEK_PF_LARGE_SLOT_MB) and IQ1_S non-activation
//  3) Explicit environment override precedence (MACSEEK_PRED_K, MACSEEK_PRED_MAX_MISS,
//     MACSEEK_PF_QDEPTH_CAP, MACSEEK_PF_BULK_QDEPTH_CAP, MACSEEK_DEC_LATE_PF, MACSEEK_VERIFY_LATE_PF)
//  4) Speculative vs bulk qdepth_cap admission logic (prefetch_admit_limit, effective_prefetch_qdepth_cap)
//  5) 2,560-slot MXFP4 (18.00 MiB) LFU prefetch simulation using ms::make_policy(PolicyKind::LFU)
#include "store/experts.hpp"
#include "store/prefetch_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <vector>

using namespace ms;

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

constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kPage = 16384ull;
// Exact IQ1_S (~6.66 MiB) and MXFP4 (18.00 MiB = 3 * 6,291,456 B aligned) slot sizes.
constexpr uint64_t kIq1sSlotBytes = 6983680ull;   // ~6.66 MiB
constexpr uint64_t kMxfp4SlotBytes = 18ull * kMiB; // 18.00 MiB (18,874,368 B)

void clear_prefetch_env() {
  unsetenv("MACSEEK_PF_SLOT_AUTO");
  unsetenv("MACSEEK_PF_COUNT_INFLIGHT");
  unsetenv("MACSEEK_PF_LARGE_SLOT_MB");
  unsetenv("MACSEEK_PRED_K");
  unsetenv("MACSEEK_PRED_MAX_MISS");
  unsetenv("MACSEEK_PF_QDEPTH_CAP");
  unsetenv("MACSEEK_PF_BULK_QDEPTH_CAP");
  unsetenv("MACSEEK_DEC_LATE_PF");
  unsetenv("MACSEEK_VERIFY_LATE_PF");
}

void test_defaults_and_thresholds() {
  // 1) Default mode (MACSEEK_PF_SLOT_AUTO=1, MACSEEK_PF_COUNT_INFLIGHT=1, MACSEEK_PF_BULK_QDEPTH_CAP=0).
  clear_prefetch_env();
  PrefetchEnvConfig env = PrefetchEnvConfig::from_env();
  CHECK(env.slot_auto, "default slot_auto should be true");
  CHECK(env.count_inflight, "default count_inflight should be true");
  CHECK(env.bulk_qdepth_cap == 0, "default bulk_qdepth_cap should be 0, got %d", env.bulk_qdepth_cap);
  CHECK(env.large_slot_bytes == 12ull * kMiB, "default threshold should be 12 MiB");

  constexpr uint64_t k12MiB = 12 * kMiB;
  // IQ1_S (6.66 MiB) and exact boundary (12.00 MiB) stay at legacy defaults.
  for (uint64_t sb : {kIq1sSlotBytes, k12MiB}) {
    PrefetchPolicy p = resolve_prefetch_policy(env, sb);
    CHECK(!p.large_slot_active, "slot %llu B should not exceed 12 MiB threshold", (unsigned long long)sb);
    CHECK(p.pred_k == 8 && p.pred_max_miss == 0 && p.qdepth_cap == 0 && p.bulk_qdepth_cap == 0 &&
              p.dec_late_pf && p.verify_late_pf,
          "small/boundary slot should stay at legacy defaults");
  }

  // Just above 12 MiB and MXFP4 (18.00 MiB) activate MXFP4-tuned defaults out of the box.
  for (uint64_t sb : {k12MiB + kPage, kMxfp4SlotBytes}) {
    PrefetchPolicy p = resolve_prefetch_policy(env, sb);
    CHECK(p.large_slot_active, "slot %llu B should activate large-slot profile by default", (unsigned long long)sb);
    CHECK(p.pred_k == 6, "default auto pred_k=%d expected 6", p.pred_k);
    CHECK(p.pred_max_miss == 2, "default auto pred_max_miss=%d expected 2", p.pred_max_miss);
    CHECK(p.qdepth_cap == 4, "default auto qdepth_cap=%d expected 4", p.qdepth_cap);
    CHECK(p.bulk_qdepth_cap == 0, "default bulk_qdepth_cap=%d expected 0", p.bulk_qdepth_cap);
    CHECK(!p.dec_late_pf, "default auto dec_late_pf should be false");
    CHECK(!p.verify_late_pf, "default auto verify_late_pf should be false");
  }

  // 2) Legacy rollback mode (MACSEEK_PF_SLOT_AUTO=0, MACSEEK_PF_COUNT_INFLIGHT=0): exact legacy values regardless of slot size.
  setenv("MACSEEK_PF_SLOT_AUTO", "0", 1);
  setenv("MACSEEK_PF_COUNT_INFLIGHT", "0", 1);
  env = PrefetchEnvConfig::from_env();
  CHECK(!env.slot_auto, "slot_auto should be false when MACSEEK_PF_SLOT_AUTO=0");
  CHECK(!env.count_inflight, "count_inflight should be false when MACSEEK_PF_COUNT_INFLIGHT=0");
  for (uint64_t sb : {kIq1sSlotBytes, k12MiB, k12MiB + kPage, kMxfp4SlotBytes}) {
    PrefetchPolicy p = resolve_prefetch_policy(env, sb);
    CHECK(!p.large_slot_active, "rollback mode must not activate large-slot profile for %llu B",
          (unsigned long long)sb);
    CHECK(p.pred_k == 8, "legacy pred_k=%d expected 8", p.pred_k);
    CHECK(p.pred_max_miss == 0, "legacy pred_max_miss=%d expected 0", p.pred_max_miss);
    CHECK(p.qdepth_cap == 0, "legacy qdepth_cap=%d expected 0", p.qdepth_cap);
    CHECK(p.bulk_qdepth_cap == 0, "legacy bulk_qdepth_cap=%d expected 0", p.bulk_qdepth_cap);
    CHECK(p.dec_late_pf, "legacy dec_late_pf should be true");
    CHECK(p.verify_late_pf, "legacy verify_late_pf should be true");
  }

  // 3) Custom MACSEEK_PF_LARGE_SLOT_MB threshold (with default-on slot_auto=1).
  clear_prefetch_env();
  setenv("MACSEEK_PF_LARGE_SLOT_MB", "20", 1);
  env = PrefetchEnvConfig::from_env();
  CHECK(!resolve_prefetch_policy(env, kMxfp4SlotBytes).large_slot_active,
        "18 MiB slot should not exceed 20 MiB threshold");
  CHECK(resolve_prefetch_policy(env, 21ull * kMiB).large_slot_active,
        "21 MiB slot should exceed 20 MiB threshold");

  setenv("MACSEEK_PF_LARGE_SLOT_MB", "6", 1);
  env = PrefetchEnvConfig::from_env();
  CHECK(resolve_prefetch_policy(env, kIq1sSlotBytes).large_slot_active,
        "6.66 MiB slot should exceed 6 MiB threshold");

  clear_prefetch_env();
}

void test_override_precedence() {
  // Explicit overrides must always win over auto-selected values, even when set to 0 or legacy values.
  clear_prefetch_env();
  setenv("MACSEEK_PF_SLOT_AUTO", "1", 1);
  setenv("MACSEEK_PRED_K", "8", 1);
  setenv("MACSEEK_PRED_MAX_MISS", "0", 1);
  setenv("MACSEEK_PF_QDEPTH_CAP", "0", 1);
  setenv("MACSEEK_DEC_LATE_PF", "1", 1);
  setenv("MACSEEK_VERIFY_LATE_PF", "1", 1);

  PrefetchEnvConfig env = PrefetchEnvConfig::from_env();
  PrefetchPolicy p = resolve_prefetch_policy(env, kMxfp4SlotBytes);
  CHECK(p.large_slot_active, "large_slot_active should reflect slot geometry");
  CHECK(p.pred_k == 8, "explicit MACSEEK_PRED_K=8 must override auto 6 (got %d)", p.pred_k);
  CHECK(p.pred_max_miss == 0, "explicit MACSEEK_PRED_MAX_MISS=0 must override auto 2 (got %d)", p.pred_max_miss);
  CHECK(p.qdepth_cap == 0, "explicit MACSEEK_PF_QDEPTH_CAP=0 must override auto 4 (got %d)", p.qdepth_cap);
  CHECK(p.dec_late_pf, "explicit MACSEEK_DEC_LATE_PF=1 must override auto 0");
  CHECK(p.verify_late_pf, "explicit MACSEEK_VERIFY_LATE_PF=1 must override auto 0");

  // Partial override: only MACSEEK_PRED_K and MACSEEK_DEC_LATE_PF set; others keep auto values.
  clear_prefetch_env();
  setenv("MACSEEK_PF_SLOT_AUTO", "1", 1);
  setenv("MACSEEK_PRED_K", "5", 1);
  setenv("MACSEEK_DEC_LATE_PF", "1", 1);
  setenv("MACSEEK_PF_QDEPTH_CAP", "", 1);  // empty string treated as unset
  env = PrefetchEnvConfig::from_env();
  p = resolve_prefetch_policy(env, kMxfp4SlotBytes);
  CHECK(p.pred_k == 5, "partial override pred_k expected 5, got %d", p.pred_k);
  CHECK(p.pred_max_miss == 2, "unset pred_max_miss should use auto 2, got %d", p.pred_max_miss);
  CHECK(p.qdepth_cap == 4, "empty MACSEEK_PF_QDEPTH_CAP should use auto 4, got %d", p.qdepth_cap);
  CHECK(p.dec_late_pf, "partial override dec_late_pf expected true");
  CHECK(!p.verify_late_pf, "unset verify_late_pf should use auto false");

  // Explicit overrides also apply when MACSEEK_PF_SLOT_AUTO=0.
  clear_prefetch_env();
  setenv("MACSEEK_PF_SLOT_AUTO", "0", 1);
  setenv("MACSEEK_PRED_K", "4", 1);
  setenv("MACSEEK_PRED_MAX_MISS", "1", 1);
  setenv("MACSEEK_PF_QDEPTH_CAP", "3", 1);
  setenv("MACSEEK_DEC_LATE_PF", "0", 1);
  setenv("MACSEEK_VERIFY_LATE_PF", "0", 1);
  env = PrefetchEnvConfig::from_env();
  p = resolve_prefetch_policy(env, kMxfp4SlotBytes);
  CHECK(!p.large_slot_active, "auto=0 must not set large_slot_active");
  CHECK(p.pred_k == 4 && p.pred_max_miss == 1 && p.qdepth_cap == 3 && !p.dec_late_pf && !p.verify_late_pf,
        "explicit overrides must apply when MACSEEK_PF_SLOT_AUTO=0");

  clear_prefetch_env();
}

void test_qdepth_admission() {
  // Unbounded when both qdepth_cap == 0 and max_issue == 0.
  CHECK(prefetch_admit_limit(0, 0, 0) == -1, "unbounded expected -1");
  CHECK(prefetch_admit_limit(0, 10, 0) == -1, "qdepth_cap=0 ignores queued count");
  CHECK(prefetch_admit_limit(0, 10, 2) == 2, "qdepth_cap=0 respects max_issue=2");

  // qdepth_cap=4 with max_issue=0 (unbounded caller).
  CHECK(prefetch_admit_limit(4, 0, 0) == 4, "room=4 expected 4");
  CHECK(prefetch_admit_limit(4, 2, 0) == 2, "room=2 expected 2");
  CHECK(prefetch_admit_limit(4, 4, 0) == 0, "at cap expected 0");
  CHECK(prefetch_admit_limit(4, 6, 0) == 0, "above cap expected 0");

  // Combined qdepth_cap=4 and max_issue=2.
  CHECK(prefetch_admit_limit(4, 0, 2) == 2, "min(room=4, max_issue=2) expected 2");
  CHECK(prefetch_admit_limit(4, 3, 2) == 1, "min(room=1, max_issue=2) expected 1");
  CHECK(prefetch_admit_limit(4, 4, 2) == 0, "at cap with max_issue=2 expected 0");

  // Mode-aware admission on MXFP4-T4 with default env (qdepth_cap=4, bulk_qdepth_cap=0).
  clear_prefetch_env();
  const PrefetchPolicy mxfp4_pol = resolve_prefetch_policy(PrefetchEnvConfig::from_env(), kMxfp4SlotBytes);
  CHECK(effective_prefetch_qdepth_cap(mxfp4_pol, PrefetchMode::Speculative) == 4,
        "MXFP4 speculative effective cap expected 4");
  CHECK(effective_prefetch_qdepth_cap(mxfp4_pol, PrefetchMode::Bulk) == 0,
        "MXFP4 bulk effective cap expected 0 by default");

  // Speculative mode enforces qdepth_cap=4 against pending prefetches.
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Speculative, 0, 0) == 4,
        "speculative room=4 expected 4");
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Speculative, 3, 2) == 1,
        "speculative min(room=1, max_issue=2) expected 1");
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Speculative, 4, 2) == 0,
        "speculative at cap expected 0");

  // Bulk mode bypasses decode qdepth_cap=4 and admits full pf_lead (256 experts) when bulk_qdepth_cap=0.
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Bulk, 0, 0) == -1,
        "bulk with bulk_qdepth_cap=0 must be unbounded (-1)");
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Bulk, 16, 0) == -1,
        "bulk must bypass decode qdepth_cap even with 16 pending prefetches");
  CHECK(prefetch_admit_limit(mxfp4_pol, PrefetchMode::Bulk, 16, 256) == 256,
        "bulk with max_issue=256 must admit all 256 experts");

  // Positive MACSEEK_PF_BULK_QDEPTH_CAP caps Bulk mode without affecting Speculative qdepth_cap.
  setenv("MACSEEK_PF_BULK_QDEPTH_CAP", "64", 1);
  const PrefetchPolicy bulk_capped = resolve_prefetch_policy(PrefetchEnvConfig::from_env(), kMxfp4SlotBytes);
  CHECK(effective_prefetch_qdepth_cap(bulk_capped, PrefetchMode::Speculative) == 4,
        "speculative cap must stay 4 when bulk cap is 64");
  CHECK(effective_prefetch_qdepth_cap(bulk_capped, PrefetchMode::Bulk) == 64,
        "bulk cap expected 64");
  CHECK(prefetch_admit_limit(bulk_capped, PrefetchMode::Bulk, 0, 256) == 64,
        "bulk cap=64 with pending=0 expected 64");
  CHECK(prefetch_admit_limit(bulk_capped, PrefetchMode::Bulk, 40, 256) == 24,
        "bulk cap=64 with pending=40 expected 24");
  CHECK(prefetch_admit_limit(bulk_capped, PrefetchMode::Bulk, 64, 256) == 0,
        "bulk cap=64 at cap expected 0");

  // Non-positive MACSEEK_PF_BULK_QDEPTH_CAP clamps to 0 (uncapped).
  setenv("MACSEEK_PF_BULK_QDEPTH_CAP", "-8", 1);
  const PrefetchPolicy bulk_neg = resolve_prefetch_policy(PrefetchEnvConfig::from_env(), kMxfp4SlotBytes);
  CHECK(bulk_neg.bulk_qdepth_cap == 0, "negative MACSEEK_PF_BULK_QDEPTH_CAP should clamp to 0");
  CHECK(prefetch_admit_limit(bulk_neg, PrefetchMode::Bulk, 16, 0) == -1,
        "negative bulk cap should remain unbounded");

  clear_prefetch_env();
}

// Deterministic xorshift64* PRNG for reproducible simulation traces.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed) {}
  uint64_t next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
  }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  int randint(int hi) { return (int)(next() % (uint64_t)hi); }
};

struct SimMetrics {
  uint64_t demand_hits = 0;
  uint64_t demand_misses = 0;
  uint64_t pf_issued = 0;
  uint64_t pf_used = 0;
  uint64_t pf_cancelled = 0;
  uint64_t pf_evicted_unused = 0;
  uint64_t demand_bytes = 0;
  uint64_t pf_bytes = 0;
  uint64_t total_bytes() const { return demand_bytes + pf_bytes; }
  uint64_t wasted_pf() const { return pf_cancelled + pf_evicted_unused; }
};

// Trace of (actual 6 routed experts, top-8 predicted experts) per (token, layer).
struct LayerStep {
  std::array<int, 6> actual;
  std::array<int, 8> pred;
};

std::vector<LayerStep> generate_decode_trace(int n_tokens, int n_layers, int n_experts) {
  // Zipfian expert distribution per layer (s=1.20) with hot experts ranked higher by router score,
  // matching DeepSeek-V4.1-Flash long-context decode on 2,560 MXFP4 slots (64 slots/layer, 16.7% residency).
  std::vector<double> cdf(n_experts);
  double sum = 0.0;
  for (int e = 0; e < n_experts; e++) {
    sum += 1.0 / std::pow((double)(e + 1), 1.20);
    cdf[e] = sum;
  }
  for (double& v : cdf) v /= sum;

  Rng rng(0x5EED414D58465034ULL);
  auto sample_expert = [&]() {
    double u = rng.uniform();
    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    int idx = (int)(it - cdf.begin());
    return std::min(idx, n_experts - 1);
  };

  std::vector<LayerStep> trace;
  trace.reserve((size_t)n_tokens * n_layers);
  for (int tok = 0; tok < n_tokens; tok++) {
    for (int l = 0; l < n_layers; l++) {
      LayerStep step{};
      // Draw 6 distinct routed experts, ordered by router affinity (hotter experts tend to rank higher).
      int cnt = 0;
      while (cnt < 6) {
        int e = sample_expert();
        bool dup = false;
        for (int j = 0; j < cnt; j++) if (step.actual[j] == e) { dup = true; break; }
        if (!dup) step.actual[cnt++] = e;
      }
      std::sort(step.actual.begin(), step.actual.end());

      // Next-layer predictor top-8: top-6 achieves ~80% recall on the true routed experts (including
      // cold misses that benefit from prefetching), while overflow ranks 6..7 and excess misses are
      // predominantly cold tail false positives (~55-60% baseline waste on 2,560 MXFP4 slots).
      // Shuffle actual experts slightly before matching so cold misses appear across ranks 0..5.
      std::array<int, 6> perm = step.actual;
      for (int i = 5; i > 0; i--) std::swap(perm[i], perm[rng.randint(i + 1)]);
      static constexpr double kRankHitProb[8] = {0.92, 0.88, 0.82, 0.75, 0.65, 0.55, 0.08, 0.05};
      int pcnt = 0;
      int actual_used = 0;
      for (int r = 0; r < 8; r++) {
        int cand = -1;
        if (actual_used < 6 && rng.uniform() < kRankHitProb[r]) {
          cand = perm[actual_used++];
        } else {
          // Cold tail misprediction (non-resident expert that triggers eager LFU eviction).
          for (;;) {
            int e = 48 + rng.randint(n_experts - 48);
            bool dup = false;
            for (int j = 0; j < pcnt; j++) if (step.pred[j] == e) { dup = true; break; }
            if (!dup) { cand = e; break; }
          }
        }
        step.pred[pcnt++] = cand;
      }
      trace.push_back(step);
    }
  }
  return trace;
}

// Simulates MacSeek's 2,560-slot ExpertCache (18.00 MiB MXFP4 slots, single class across 40 layers,
// ms::make_policy(PolicyKind::LFU)) with eager prefetch slot eviction, qdepth_cap admission, and
// cancel_unused_prefetches returning cancelled slots to free_ without restoring evicted victims.
SimMetrics run_lfu_simulation(const std::vector<LayerStep>& trace, int n_tokens, int n_layers, int n_experts,
                              const PrefetchPolicy& pol) {
  constexpr int kSlots = 2560;  // 45.5 GiB / 18.00 MiB = 2,560 slots (64 slots/layer)
  constexpr uint64_t kExpertBytes = 3ull * 6266880ull;  // 3 * MXFP4 matrix size (18,800,640 B)
  // Unthrottled prefetches read chunks across 8 IoPool workers while layer l executes before cancel fires.
  constexpr uint64_t kCancelledBytes = kExpertBytes;

  enum State : uint8_t { Empty, Loading, Ready };
  struct Slot {
    uint32_t key = ~0u;
    State state = Empty;
    bool prefetched = false;
    bool used = false;
    int ref = 0;
  };

  std::vector<Slot> slots(kSlots);
  std::vector<int> free_list;
  free_list.reserve(kSlots);
  for (int s = kSlots - 1; s >= 0; s--) free_list.push_back(s);

  std::vector<int> map((size_t)n_layers * n_experts, -1);
  std::vector<std::vector<int>> inflight_pf(n_layers);

  auto lfu = make_policy(PolicyKind::LFU, 0.5, 262144, 64);
  std::vector<int> slot_cls(kSlots, 0);
  lfu->init(slot_cls, 1, n_layers * n_experts);

  SimMetrics m;
  int queued_pf = 0;

  auto key_of = [&](int l, int e) -> uint32_t { return (uint32_t)(l * n_experts + e); };

  auto take_slot = [&]() -> int {
    if (!free_list.empty()) {
      int s = free_list.back();
      free_list.pop_back();
      return s;
    }
    struct Ctx { const std::vector<Slot>* sl; } ctx{&slots};
    int v = lfu->victim(0, [](const void* c, int s) {
      const Slot& x = (*((const Ctx*)c)->sl)[s];
      return x.state == Ready && x.ref == 0;
    }, &ctx);
    CHECK(v >= 0, "simulation ran out of evictable slots");
    Slot& x = slots[v];
    if (x.key != ~0u) {
      if (x.prefetched && !x.used) m.pf_evicted_unused++;
      lfu->on_evict(v, x.key);
      map[x.key] = -1;
    }
    x = Slot{};
    return v;
  };

  for (int tok = 0; tok < n_tokens; tok++) {
    for (int l = 0; l < n_layers; l++) {
      const LayerStep& step = trace[(size_t)tok * n_layers + l];

      // 1) Demand ensure() for the 6 routed experts of layer l.
      int leased[6];
      for (int i = 0; i < 6; i++) {
        uint32_t k = key_of(l, step.actual[i]);
        int s = map[k];
        if (s >= 0) {
          m.demand_hits++;
          Slot& x = slots[s];
          if (x.prefetched && !x.used) {
            m.pf_used++;
            if (x.state == Loading) {
              // Promoted in-flight prefetch completes full read.
              m.pf_bytes += kExpertBytes;
              x.state = Ready;
              if (queued_pf > 0) queued_pf--;
            }
          }
          x.used = true;
          x.ref++;
          lfu->on_access(s, k);
        } else {
          m.demand_misses++;
          m.demand_bytes += kExpertBytes;
          s = take_slot();
          Slot& x = slots[s];
          x.key = k;
          x.state = Ready;
          x.prefetched = false;
          x.used = true;
          x.ref = 1;
          map[k] = s;
          lfu->on_insert(s, k);
          lfu->on_access(s, k);
        }
        leased[i] = s;
      }

      // 2) cancel_unused_prefetches(l): unused in-flight prefetches for layer l are cancelled
      //    and their slots return to free_ without restoring the evicted LFU victims.
      for (int s : inflight_pf[l]) {
        Slot& x = slots[s];
        if (x.state == Loading && x.prefetched && !x.used && x.ref == 0) {
          m.pf_cancelled++;
          m.pf_bytes += kCancelledBytes;
          lfu->on_evict(s, x.key);
          map[x.key] = -1;
          x = Slot{};
          free_list.push_back(s);
          if (queued_pf > 0) queued_pf--;
        }
      }
      inflight_pf[l].clear();

      // 3) Prefetch predicted experts for layer l + 1 using policy's pred_k, pred_max_miss, qdepth_cap.
      if (l + 1 < n_layers) {
        const LayerStep& next_step = trace[(size_t)tok * n_layers + (l + 1)];
        const int admit_lim = prefetch_admit_limit(pol.qdepth_cap, queued_pf, pol.pred_max_miss);
        if (admit_lim != 0) {
          int issued = 0;
          const int k_lim = std::min(pol.pred_k, 8);
          for (int r = 0; r < k_lim; r++) {
            if (admit_lim > 0 && issued >= admit_lim) break;
            uint32_t k = key_of(l + 1, next_step.pred[r]);
            if (map[k] >= 0) continue;
            int s = take_slot();
            Slot& x = slots[s];
            x.key = k;
            x.state = Loading;
            x.prefetched = true;
            x.used = false;
            x.ref = 0;
            map[k] = s;
            lfu->on_insert_cold(s, k);
            inflight_pf[l + 1].push_back(s);
            m.pf_issued++;
            queued_pf++;
            issued++;
          }
        }
      }

      // 4) Release layer l lease.
      for (int i = 0; i < 6; i++) slots[leased[i]].ref--;
    }
  }

  // Verify strict arena slot count invariant (2,560 slots, no growth).
  CHECK((int)slots.size() == kSlots, "arena slot count must remain %d", kSlots);
  return m;
}

void test_2560_slot_lfu_simulation() {
  constexpr int kTokens = 160;
  constexpr int kLayers = 40;
  constexpr int kExperts = 384;

  const auto trace = generate_decode_trace(kTokens, kLayers, kExperts);

  clear_prefetch_env();
  const PrefetchPolicy auto_pol = resolve_prefetch_policy(PrefetchEnvConfig::from_env(), kMxfp4SlotBytes);
  setenv("MACSEEK_PF_SLOT_AUTO", "0", 1);
  const PrefetchPolicy base_pol = resolve_prefetch_policy(PrefetchEnvConfig::from_env(), kMxfp4SlotBytes);
  clear_prefetch_env();

  const SimMetrics base = run_lfu_simulation(trace, kTokens, kLayers, kExperts, base_pol);
  const SimMetrics opt = run_lfu_simulation(trace, kTokens, kLayers, kExperts, auto_pol);

  const double cancel_red = 1.0 - (double)opt.pf_cancelled / (double)std::max<uint64_t>(1, base.pf_cancelled);
  const double io_red = 1.0 - (double)opt.total_bytes() / (double)std::max<uint64_t>(1, base.total_bytes());
  const double base_gb_tok = (double)base.total_bytes() / (1e9 * kTokens);
  const double opt_gb_tok = (double)opt.total_bytes() / (1e9 * kTokens);

  printf("2560-slot MXFP4 LFU sim (%d tokens x %d layers):\n", kTokens, kLayers);
  printf("  baseline (pred_k=%d max_miss=%d qcap=%d): pf_issued=%llu pf_cancelled=%llu total=%.3f GB/tok\n",
         base_pol.pred_k, base_pol.pred_max_miss, base_pol.qdepth_cap, (unsigned long long)base.pf_issued,
         (unsigned long long)base.pf_cancelled, base_gb_tok);
  printf("  slot_auto(pred_k=%d max_miss=%d qcap=%d): pf_issued=%llu pf_cancelled=%llu total=%.3f GB/tok\n",
         auto_pol.pred_k, auto_pol.pred_max_miss, auto_pol.qdepth_cap, (unsigned long long)opt.pf_issued,
         (unsigned long long)opt.pf_cancelled, opt_gb_tok);
  printf("  reductions: cancelled_pf=-%.1f%% total_io=-%.1f%%\n", cancel_red * 100.0, io_red * 100.0);

  CHECK(base.pf_cancelled > 0, "baseline should exhibit cancelled prefetches");
  CHECK(cancel_red >= 0.70, "expected >=70%% fewer cancelled prefetches, got %.1f%%", cancel_red * 100.0);
  CHECK(io_red >= 0.30, "expected >=30%% lower total IO bytes/token, got %.1f%%", io_red * 100.0);
}

}  // namespace

int main() {
  test_defaults_and_thresholds();
  test_override_precedence();
  test_qdepth_admission();
  test_2560_slot_lfu_simulation();
  if (g_fails) {
    fprintf(stderr, "test_prefetch_policy: %d failure(s)\n", g_fails);
    return 1;
  }
  printf("test_prefetch_policy: all checks OK\n");
  return 0;
}
