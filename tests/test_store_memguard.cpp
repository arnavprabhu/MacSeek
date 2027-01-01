// Pure C++ unit tests for device-aware startup arena budgeting (memguard + ExpertLayout working set).
// Compiles and runs without Metal dependencies.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "store/experts.hpp"
#include "store/memguard.hpp"

using namespace ms;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

constexpr double kGiB = 1073741824.0;
constexpr uint64_t gib(double g) { return (uint64_t)(g * kGiB); }
constexpr uint64_t mib(double m) { return (uint64_t)(m * 1048576.0); }

// 100% coalesced expert working sets from docs/tensors.txt & quant_types.hpp
constexpr uint64_t kUdIq1SWorkingSet = gib(108.28);
constexpr uint64_t kMxfp4T4WorkingSet = gib(269.30);

bool approx_gib(uint64_t bytes, double expected_gib, double tol_gib = 0.02) {
  return std::fabs(bytes / kGiB - expected_gib) <= tol_gib;
}

ArenaBudgetRequest make_profile(double total_gb, double avail_gb, double self_gb, double metal_ws_gb,
                                uint64_t model_ws) {
  ArenaBudgetRequest req;
  req.mem.total = gib(total_gb);
  req.mem.available = gib(avail_gb);
  req.mem.self_footprint = gib(self_gb);
  req.recommended_working_set = gib(metal_ws_gb);
  req.planned_other = gib(2.0);
  req.headroom = gib(3.0);
  req.gpu_margin = gib(1.0);
  req.model_working_set = model_ws;
  req.auto_arena = true;
  return req;
}

void test_stock_profiles() {
  struct StockCase {
    double total_gb;
    double avail_gb;
    double metal_ws_gb;   // stock macOS = 75% of RAM
    double expected_iq1_gb;
    bool expect_iq1_model_clamped;
    double expected_mxfp4_gb;
  };
  const StockCase cases[] = {
      {64.0,  50.0,  48.0,  36.00, false,  36.00},
      {96.0,  80.0,  72.0,  60.00, false,  60.00},
      {128.0, 110.0, 96.0,  84.00, false,  84.00},
      {192.0, 172.0, 144.0, 108.28, true,  132.00},
  };

  for (const auto& c : cases) {
    // UD-IQ1_S
    {
      auto req = make_profile(c.total_gb, c.avail_gb, 9.0, c.metal_ws_gb, kUdIq1SWorkingSet);
      auto res = compute_arena_budget(req);
      CHECK(approx_gib(res.arena_bytes, c.expected_iq1_gb));
      CHECK(res.model_clamped == c.expect_iq1_model_clamped);
      CHECK(res.gpu_clamped == !c.expect_iq1_model_clamped);
      CHECK(res.has_gpu_budget);
      CHECK(!res.explicit_override);
      // Peak footprint (self + planned + arena) must never exceed Metal recommended working set
      const uint64_t peak = req.mem.self_footprint + req.planned_other + res.arena_bytes;
      CHECK(peak <= req.recommended_working_set);
    }
    // MXFP4-T4
    {
      auto req = make_profile(c.total_gb, c.avail_gb, 9.0, c.metal_ws_gb, kMxfp4T4WorkingSet);
      auto res = compute_arena_budget(req);
      CHECK(approx_gib(res.arena_bytes, c.expected_mxfp4_gb));
      CHECK(res.gpu_clamped);
      CHECK(!res.model_clamped);
      const uint64_t peak = req.mem.self_footprint + req.planned_other + res.arena_bytes;
      CHECK(peak <= req.recommended_working_set);
    }
  }

  // Verify exact residency scaling on 96 / 128 / 192 GB stock profiles
  {
    auto r96_iq1 = compute_arena_budget(make_profile(96.0, 80.0, 9.0, 72.0, kUdIq1SWorkingSet));
    auto r128_iq1 = compute_arena_budget(make_profile(128.0, 110.0, 9.0, 96.0, kUdIq1SWorkingSet));
    auto r192_iq1 = compute_arena_budget(make_profile(192.0, 172.0, 9.0, 144.0, kUdIq1SWorkingSet));
    CHECK(r96_iq1.arena_bytes < r128_iq1.arena_bytes);
    CHECK(r128_iq1.arena_bytes < r192_iq1.arena_bytes);
    CHECK(r192_iq1.arena_bytes == kUdIq1SWorkingSet);  // 100.0% residency cap
    CHECK(r192_iq1.model_clamped);
    CHECK(!r192_iq1.gpu_clamped);  // model_working_set (108.28 GiB) is tighter than gpu_allowed (132 GiB)

    auto r192_mx = compute_arena_budget(make_profile(192.0, 172.0, 9.0, 144.0, kMxfp4T4WorkingSet));
    CHECK(r192_mx.arena_bytes == gib(132.0));
    const double pct = 100.0 * (double)r192_mx.arena_bytes / (double)kMxfp4T4WorkingSet;
    CHECK(std::fabs(pct - 49.0) <= 0.2);
  }
}

void test_tuned_profiles() {
  // Tuned 64 GB Mac with iogpu.wired_limit_mb=62259 (~60.80 GiB Metal ceiling)
  {
    ArenaBudgetRequest req;
    req.mem.total = gib(64.0);
    req.mem.available = gib(50.5);
    req.mem.self_footprint = gib(9.0);
    req.recommended_working_set = mib(62259.0);
    req.planned_other = gib(2.0);
    req.headroom = gib(3.0);
    req.gpu_margin = gib(1.0);
    req.model_working_set = kUdIq1SWorkingSet;
    req.auto_arena = true;
    auto res = compute_arena_budget(req);
    // host_allowed = 45.5 GiB, gpu_allowed = 60.80 - 1.0 - 9.0 - 2.0 = 48.80 GiB -> 45.5 GiB
    CHECK(approx_gib(res.gpu_budget, 59.80));
    CHECK(approx_gib(res.arena_bytes, 45.50));
    CHECK(res.host_clamped);
    CHECK(!res.gpu_clamped);
  }

  // Tuned 90% wired limit profiles across 64 / 96 / 128 / 192 GB
  struct TunedCase {
    double total_gb;
    double avail_gb;
    double metal_ws_gb;   // 90% wired limit
    double expected_iq1_gb;
    double expected_mxfp4_gb;
  };
  const TunedCase cases[] = {
      {64.0,  52.0,  57.6,  45.60, 45.60},   // gpu_allowed = 57.6 - 1 - 9 - 2 = 45.6 < host 47.0
      {96.0,  82.0,  86.4,  74.40, 74.40},   // gpu_allowed = 86.4 - 1 - 9 - 2 = 74.4 < host 77.0
      {128.0, 112.0, 115.2, 103.20, 103.20}, // gpu_allowed = 115.2 - 1 - 9 - 2 = 103.2 < host 107.0
      {192.0, 174.0, 172.8, 108.28, 160.80}, // IQ1 capped at 108.28; MXFP4 = 172.8 - 1 - 9 - 2 = 160.8
  };
  for (const auto& c : cases) {
    auto r_iq1 = compute_arena_budget(make_profile(c.total_gb, c.avail_gb, 9.0, c.metal_ws_gb, kUdIq1SWorkingSet));
    CHECK(approx_gib(r_iq1.arena_bytes, c.expected_iq1_gb));
    const bool expect_model = (c.total_gb >= 192.0);
    CHECK(r_iq1.model_clamped == expect_model);
    CHECK(r_iq1.gpu_clamped == !expect_model);
    auto r_mx = compute_arena_budget(make_profile(c.total_gb, c.avail_gb, 9.0, c.metal_ws_gb, kMxfp4T4WorkingSet));
    CHECK(approx_gib(r_mx.arena_bytes, c.expected_mxfp4_gb));
    CHECK(r_mx.gpu_clamped);
    CHECK(!r_mx.model_clamped);
  }
}

void test_underflow_clamping() {
  // self_footprint + planned == gpu_budget -> must clamp to 0 (NOT bypass GPU cap)
  {
    auto req = make_profile(64.0, 50.0, 45.0, 48.0, kUdIq1SWorkingSet);
    // gpu_budget = 47.0 GiB; self_footprint (45.0) + planned (2.0) == 47.0 GiB
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == gib(47.0));
    CHECK(res.gpu_allowed == 0);
    CHECK(res.arena_bytes == 0);
    CHECK(res.gpu_clamped);
  }
  // self_footprint + planned > gpu_budget -> must clamp to 0 (NOT underflow or bypass)
  {
    auto req = make_profile(64.0, 50.0, 46.5, 48.0, kUdIq1SWorkingSet);
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_allowed == 0);
    CHECK(res.arena_bytes == 0);
    CHECK(res.gpu_clamped);
  }
  // Legacy mode also clamps to 0 when self_footprint + planned >= gpu_budget
  {
    auto req = make_profile(64.0, 50.0, 59.0, 48.0, kUdIq1SWorkingSet);
    req.auto_arena = false;
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == kLegacyGpuBudgetBytes);
    CHECK(res.gpu_allowed == 0);
    CHECK(res.arena_bytes == 0);
    CHECK(res.gpu_clamped);
  }
  // Host available <= headroom + planned -> host_allowed == 0, arena == 0
  {
    auto req = make_profile(64.0, 4.0, 9.0, 48.0, kUdIq1SWorkingSet);
    auto res = compute_arena_budget(req);
    CHECK(res.host_allowed == 0);
    CHECK(res.arena_bytes == 0);
    CHECK(res.host_clamped);
  }
  // recommended_working_set > 0 but <= gpu_margin -> gpu_budget == 0, arena == 0
  {
    auto req = make_profile(64.0, 50.0, 9.0, 0.5, kUdIq1SWorkingSet);
    auto res = compute_arena_budget(req);
    CHECK(res.has_gpu_budget);
    CHECK(res.gpu_budget == 0);
    CHECK(res.gpu_allowed == 0);
    CHECK(res.arena_bytes == 0);
  }
  // Huge values do not overflow uint64_t addition
  {
    ArenaBudgetRequest req;
    req.mem.available = std::numeric_limits<uint64_t>::max();
    req.mem.self_footprint = std::numeric_limits<uint64_t>::max() - 100;
    req.planned_other = 1000;
    req.headroom = 1000;
    req.recommended_working_set = gib(144.0);
    req.auto_arena = true;
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_allowed == 0);
    CHECK(res.arena_bytes == 0);
  }
}

void test_legacy_mode() {
  // Default ArenaBudgetRequest keeps auto_arena disabled (MACSEEK_AUTO_ARENA=0 default)
  {
    ArenaBudgetRequest def;
    CHECK(!def.auto_arena);
    def.mem.total = gib(64.0);
    def.mem.available = gib(52.0);
    def.mem.self_footprint = gib(9.0);
    def.recommended_working_set = gib(48.0);
    def.model_working_set = kUdIq1SWorkingSet;
    auto res = compute_arena_budget(def);
    CHECK(res.gpu_budget == kLegacyGpuBudgetBytes);
    CHECK(res.arena_bytes == kLegacyArenaCapBytes);
    CHECK(!res.gpu_clamped);
    CHECK(!res.model_clamped);
  }
  // Legacy mode preserves the 45.5 GiB cap and 60.0 GiB GPU budget across all tiers
  for (double total_gb : {64.0, 96.0, 128.0, 192.0}) {
    auto req = make_profile(total_gb, total_gb - 10.0, 9.0, total_gb * 0.75, kUdIq1SWorkingSet);
    req.auto_arena = false;
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == kLegacyGpuBudgetBytes);
    CHECK(res.arena_bytes == kLegacyArenaCapBytes);
    CHECK(!res.model_clamped);
  }
  // Legacy mode with explicit cap/gpu_budget overrides
  {
    auto req = make_profile(128.0, 110.0, 9.0, 96.0, kUdIq1SWorkingSet);
    req.auto_arena = false;
    req.explicit_cap = gib(50.0);
    req.explicit_gpu_budget = gib(55.0);
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == gib(55.0));
    // gpu_allowed = 55 - 9 - 2 = 44 < cap 50 -> 44 GiB
    CHECK(res.arena_bytes == gib(44.0));
    CHECK(res.gpu_clamped);
  }
}

void test_flag_precedence() {
  // 1. explicit_arena (MACSEEK_ARENA_GB) overrides everything
  {
    auto req = make_profile(64.0, 20.0, 9.0, 48.0, kUdIq1SWorkingSet);
    req.explicit_arena = gib(26.0);
    req.explicit_cap = gib(10.0);
    req.explicit_gpu_budget = gib(20.0);
    auto res = compute_arena_budget(req);
    CHECK(res.explicit_override);
    CHECK(res.arena_bytes == gib(26.0));
    CHECK(!res.host_clamped);
  }
  // 2. explicit_cap > 0 acts as ceiling in portable mode; 0 is automatic
  {
    auto req = make_profile(128.0, 110.0, 9.0, 96.0, kUdIq1SWorkingSet);
    req.explicit_cap = gib(70.0);
    auto res = compute_arena_budget(req);
    CHECK(res.arena_bytes == gib(70.0));
    req.explicit_cap = 0;
    res = compute_arena_budget(req);
    CHECK(res.arena_bytes == gib(84.0));
  }
  // 3. explicit_gpu_budget > 0 overrides derived Metal budget; 0 is automatic
  {
    auto req = make_profile(128.0, 110.0, 9.0, 96.0, kUdIq1SWorkingSet);
    req.explicit_gpu_budget = gib(75.0);
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == gib(75.0));
    CHECK(res.arena_bytes == gib(64.0));  // 75 - 9 - 2
  }
  // 4. custom gpu_margin adjusts derived GPU budget
  {
    auto req = make_profile(64.0, 50.0, 9.0, 48.0, kUdIq1SWorkingSet);
    req.gpu_margin = gib(2.5);
    auto res = compute_arena_budget(req);
    CHECK(res.gpu_budget == gib(45.5));
    CHECK(res.arena_bytes == gib(34.5));  // 45.5 - 9 - 2
  }
  // 5. recommended_working_set == 0 and explicit_gpu_budget == 0 -> host + model limit only
  {
    auto req = make_profile(192.0, 172.0, 9.0, 0.0, kUdIq1SWorkingSet);
    auto res = compute_arena_budget(req);
    CHECK(!res.has_gpu_budget);
    CHECK(res.gpu_budget == 0);
    CHECK(res.arena_bytes == kUdIq1SWorkingSet);
    CHECK(res.model_clamped);
  }
}

void test_expert_layout_working_set() {
  // Synthetic 4-layer, 16-expert layout with 2 distinct slot sizes within 5% of each other
  ExpertLayout layout;
  layout.n_layers = 4;
  layout.n_experts = 16;
  layout.layers.resize(4);

  auto fill_layer = [&](int l, uint32_t len_each, GType t) {
    for (int k = 0; k < 3; k++) {
      ExpertMat& m = layout.layers[l].mat[k];
      m.base = 0;
      m.stride = len_each;
      m.len = len_each;
      m.type = t;
    }
  };
  // Layers 0,1: 3 x 1 MiB = 3 MiB/slot (exact 16 KiB aligned)
  fill_layer(0, 1024u * 1024u, GType::IQ1_S);
  fill_layer(1, 1024u * 1024u, GType::IQ1_S);
  // Layers 2,3: 3 x (1 MiB + 32 KiB) = 3 MiB + 96 KiB/slot (+3.125% larger)
  fill_layer(2, 1024u * 1024u + 32768u, GType::IQ2_XXS);
  fill_layer(3, 1024u * 1024u + 32768u, GType::IQ2_XXS);

  // Exact (class_slack_pct = 0.0): 2 classes -> (2 * 3 MiB + 2 * (3 MiB + 96 KiB)) * 16
  const uint64_t exact_ws = layout.coalesced_working_set_bytes(0.0);
  const uint64_t expected_exact = (2ull * (3ull << 20) + 2ull * ((3ull << 20) + 98304ull)) * 16ull;
  CHECK(exact_ws == expected_exact);

  // Coalesced (class_slack_pct = 9.0): 1 class -> 4 * (3 MiB + 96 KiB) * 16
  const uint64_t coal_ws = layout.coalesced_working_set_bytes(9.0);
  const uint64_t expected_coal = 4ull * ((3ull << 20) + 98304ull) * 16ull;
  CHECK(coal_ws == expected_coal);
  CHECK(coal_ws > exact_ws);
}

void test_adaptive_settle() {
  // Default SettleConfig enables adaptive settling (MACSEEK_SETTLE_ADAPTIVE=1 default).
  SettleConfig def;
  CHECK(def.adaptive);

  // Stable clamped 64 GB host settles in 2 x 50 ms = 100 ms (vs 4 x 250 ms = 1,000 ms legacy).
  {
    MemStatus m0;
    m0.total = gib(64.0);
    m0.self_footprint = gib(9.0);
    m0.available = gib(44.0);  // below 50.5 GiB target
    int probes = 0;
    int total_us = 0;
    MemStatus res = settle_memory(
        m0, def, [&]() { return m0; }, [&](int us) { total_us += us; }, &probes);
    CHECK(probes == 2);
    CHECK(total_us == 100000);  // 100 ms
    CHECK(res.available == m0.available);

    // Legacy rollback (MACSEEK_SETTLE_ADAPTIVE=0) takes 4 x 250 ms = 1,000 ms.
    SettleConfig legacy = def;
    legacy.adaptive = false;
    int legacy_probes = 0;
    int legacy_us = 0;
    (void)settle_memory(
        m0, legacy, [&]() { return m0; }, [&](int us) { legacy_us += us; }, &legacy_probes);
    CHECK(legacy_probes == 4);
    CHECK(legacy_us == 1000000);  // 1,000 ms
  }

  // Rising available memory (reclaimed RAM from exiting process) continues waiting until stabilized.
  {
    MemStatus m0;
    m0.total = gib(64.0);
    m0.self_footprint = gib(9.0);
    m0.available = gib(32.0);
    const std::vector<uint64_t> seq = {
        gib(35.0),               // +3 GiB -> rising
        gib(38.0),               // +3 GiB -> rising
        gib(41.0),               // +3 GiB -> rising
        gib(41.0) + mib(16.0),   // +16 MiB < 64 MiB -> stable 1
        gib(41.0) + mib(16.0),   // +0 MiB -> stable 2 -> exit
    };
    size_t idx = 0;
    int probes = 0;
    int total_us = 0;
    MemStatus res = settle_memory(
        m0, def,
        [&]() {
          MemStatus m = m0;
          m.available = seq[idx++];
          return m;
        },
        [&](int us) { total_us += us; }, &probes);
    CHECK(probes == 5);
    CHECK(total_us == 250000);  // 250 ms
    CHECK(res.available == gib(41.0) + mib(16.0));
  }
}

void test_env_budget_request_defaults_and_rollback() {
  unsetenv("MACSEEK_AUTO_ARENA");
  unsetenv("MACSEEK_ARENA_GB");
  unsetenv("MACSEEK_ARENA_CAP_GB");
  unsetenv("MACSEEK_GPU_BUDGET_GB");
  unsetenv("MACSEEK_HEADROOM_GB");
  unsetenv("MACSEEK_PLANNED_GB");
  unsetenv("MACSEEK_GPU_MARGIN_GB");

  MemStatus m64;
  m64.total = gib(64.0);
  m64.available = gib(50.0);
  m64.self_footprint = gib(9.0);

  MemStatus m128;
  m128.total = gib(128.0);
  m128.available = gib(110.0);
  m128.self_footprint = gib(9.0);

  MemStatus m192;
  m192.total = gib(192.0);
  m192.available = gib(172.0);
  m192.self_footprint = gib(9.0);

  // Default (MACSEEK_AUTO_ARENA unset -> 0): preserves legacy 45.5 GiB cap / 60.0 GiB GPU budget
  auto req_def = arena_budget_request_from_env(m128, gib(96.0), kMxfp4T4WorkingSet);
  CHECK(!req_def.auto_arena);
  CHECK(req_def.explicit_cap == kLegacyArenaCapBytes);
  CHECK(req_def.explicit_gpu_budget == kLegacyGpuBudgetBytes);
  auto res_def = compute_arena_budget(req_def);
  CHECK(res_def.arena_bytes == kLegacyArenaCapBytes);
  CHECK(res_def.gpu_budget == kLegacyGpuBudgetBytes);

  // Opt-in (MACSEEK_AUTO_ARENA=1): scales dynamically with Metal working set
  setenv("MACSEEK_AUTO_ARENA", "1", 1);
  auto req_opt = arena_budget_request_from_env(m128, gib(96.0), kMxfp4T4WorkingSet);
  CHECK(req_opt.auto_arena);
  CHECK(req_opt.explicit_cap == 0 && req_opt.explicit_gpu_budget == 0);
  auto res_opt = compute_arena_budget(req_opt);
  CHECK(approx_gib(res_opt.arena_bytes, 84.0));

  // Opt-in on stock 64 GB stays within recommendedMaxWorkingSetSize
  auto req_64 = arena_budget_request_from_env(m64, gib(48.0), kMxfp4T4WorkingSet);
  CHECK(req_64.auto_arena);
  auto res_64 = compute_arena_budget(req_64);
  CHECK(approx_gib(res_64.arena_bytes, 36.0));
  CHECK(req_64.mem.self_footprint + req_64.planned_other + res_64.arena_bytes <= req_64.recommended_working_set);

  // Opt-in on 192 GB clamps UD-IQ1_S at model_working_set (108.28 GiB)
  auto req_192 = arena_budget_request_from_env(m192, gib(144.0), kUdIq1SWorkingSet);
  auto res_192 = compute_arena_budget(req_192);
  CHECK(res_192.arena_bytes == kUdIq1SWorkingSet);
  CHECK(res_192.model_clamped);

  // Explicit overrides in opt-in auto mode
  setenv("MACSEEK_GPU_BUDGET_GB", "75.0", 1);
  auto req_gpu = arena_budget_request_from_env(m128, gib(96.0), kMxfp4T4WorkingSet);
  auto res_gpu = compute_arena_budget(req_gpu);
  CHECK(res_gpu.gpu_budget == gib(75.0));
  CHECK(res_gpu.arena_bytes == gib(64.0));  // 75 - 9 - 2
  unsetenv("MACSEEK_GPU_BUDGET_GB");

  setenv("MACSEEK_ARENA_CAP_GB", "70.0", 1);
  auto req_cap = arena_budget_request_from_env(m128, gib(96.0), kMxfp4T4WorkingSet);
  auto res_cap = compute_arena_budget(req_cap);
  CHECK(res_cap.arena_bytes == gib(70.0));
  unsetenv("MACSEEK_ARENA_CAP_GB");

  setenv("MACSEEK_GPU_MARGIN_GB", "2.5", 1);
  auto req_gm = arena_budget_request_from_env(m64, gib(48.0), kMxfp4T4WorkingSet);
  auto res_gm = compute_arena_budget(req_gm);
  CHECK(approx_gib(res_gm.gpu_budget, 45.5));
  CHECK(approx_gib(res_gm.arena_bytes, 34.5));
  unsetenv("MACSEEK_GPU_MARGIN_GB");

  setenv("MACSEEK_ARENA_GB", "30.0", 1);
  auto req_gb = arena_budget_request_from_env(m64, gib(48.0), kMxfp4T4WorkingSet);
  auto res_gb = compute_arena_budget(req_gb);
  CHECK(res_gb.explicit_override);
  CHECK(res_gb.arena_bytes == gib(30.0));
  auto req_cli = arena_budget_request_from_env(m64, gib(48.0), kMxfp4T4WorkingSet, 24.0);
  auto res_cli = compute_arena_budget(req_cli);
  CHECK(res_cli.explicit_override);
  CHECK(res_cli.arena_bytes == gib(24.0));
  unsetenv("MACSEEK_ARENA_GB");

  // MACSEEK_AUTO_ARENA=0 remains an explicit rollback even when set
  setenv("MACSEEK_AUTO_ARENA", "0", 1);
  auto req_leg = arena_budget_request_from_env(m128, gib(96.0), kMxfp4T4WorkingSet);
  CHECK(!req_leg.auto_arena);
  CHECK(req_leg.explicit_cap == kLegacyArenaCapBytes);
  CHECK(req_leg.explicit_gpu_budget == kLegacyGpuBudgetBytes);
  unsetenv("MACSEEK_AUTO_ARENA");
}

}  // namespace

int main() {
  test_stock_profiles();
  test_tuned_profiles();
  test_underflow_clamping();
  test_legacy_mode();
  test_flag_precedence();
  test_expert_layout_working_set();
  test_adaptive_settle();
  test_env_budget_request_defaults_and_rollback();
  printf("test_store_memguard: ALL PASSED\n");
  return 0;
}
