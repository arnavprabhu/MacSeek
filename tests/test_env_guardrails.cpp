// CPU guardrail tests for src/core/env.hpp and core roofline MACSEEK_* flags with scoped env restoration.
#include "core/env.hpp"
#include "kernels/quant.hpp"
#include "kernels/quant_types.hpp"
#include "model/spec_drafter.hpp"
#include "store/engram.hpp"
#include "store/memguard.hpp"
#include "store/prefetch_policy.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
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

// RAII guard that saves the current value (or unset state) of an env var and restores it on scope exit.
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

void test_env_primitives() {
  const char* kInt = "MACSEEK_TEST_ENV_INT";
  const char* kFlt = "MACSEEK_TEST_ENV_FLT";
  const char* kStr = "MACSEEK_TEST_ENV_STR";

  // Unset returns default
  {
    ScopedEnv g1(kInt, nullptr), g2(kFlt, nullptr), g3(kStr, nullptr);
    CHECK(ms::env_int(kInt, 42) == 42, "unset env_int default");
    CHECK(ms::env_f(kFlt, 3.25) == 3.25, "unset env_f default");
    CHECK(ms::env_str(kStr, "fallback") == "fallback", "unset env_str default");
  }

  // Empty string: env_int / env_f return default; env_str returns ""
  {
    ScopedEnv g1(kInt, ""), g2(kFlt, ""), g3(kStr, "");
    CHECK(ms::env_int(kInt, 7) == 7, "empty env_int returns default");
    CHECK(ms::env_f(kFlt, 1.5) == 1.5, "empty env_f returns default");
    CHECK(ms::env_str(kStr, "fallback").empty(), "empty env_str returns empty string");
  }

  // Valid values + negative + fractional + restoration on scope exit
  {
    ScopedEnv base(kInt, "10");
    CHECK(ms::env_int(kInt, 0) == 10, "outer env_int");
    {
      ScopedEnv inner(kInt, "-99");
      CHECK(ms::env_int(kInt, 0) == -99, "inner negative env_int");
    }
    CHECK(ms::env_int(kInt, 0) == 10, "restored outer env_int");
  }
  CHECK(getenv(kInt) == nullptr, "restored unset state after ScopedEnv");

  {
    ScopedEnv g1(kFlt, "45.5"), g2(kStr, "static");
    CHECK(std::fabs(ms::env_f(kFlt, 0.0) - 45.5) < 1e-12, "env_f parses 45.5");
    CHECK(ms::env_str(kStr, "lfu") == "static", "env_str parses static");
  }
}

void test_core_roofline_flags() {
  // MACSEEK_SPEC* (model_backend.mm: clamp [0, 8], default 8)
  {
    ScopedEnv g1("MACSEEK_SPEC", nullptr);
    ScopedEnv g2("MACSEEK_SPEC_ADAPTIVE", nullptr);
    int spec_def = std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8);
    CHECK(spec_def == 8, "MACSEEK_SPEC default 8");
    CHECK(ms::env_int("MACSEEK_SPEC_ADAPTIVE", 1) == 1, "MACSEEK_SPEC_ADAPTIVE default 1");

    ScopedEnv g3("MACSEEK_SPEC", "0");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 0, "MACSEEK_SPEC=0 disables drafting");

    ScopedEnv g4("MACSEEK_SPEC", "12");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 8, "MACSEEK_SPEC clamped to 8");

    ScopedEnv g5("MACSEEK_SPEC", "-3");
    CHECK(std::clamp<int>((int)ms::env_int("MACSEEK_SPEC", 8), 0, 8) == 0, "MACSEEK_SPEC clamped to 0");
  }

  // MACSEEK_SPEC_TRUE_OBS_GATES (spec_drafter.hpp: default 0 = legacy weighted-count gates, 1 = opt-in)
  {
    ScopedEnv g("MACSEEK_SPEC_TRUE_OBS_GATES", nullptr);
    ms::ds41::SpecDrafter::Options def;
    CHECK(!def.true_obs_gates, "MACSEEK_SPEC_TRUE_OBS_GATES default 0 (opt-in)");

    {
      ScopedEnv o1("MACSEEK_SPEC_TRUE_OBS_GATES", "1");
      ms::ds41::SpecDrafter::Options on;
      CHECK(on.true_obs_gates, "MACSEEK_SPEC_TRUE_OBS_GATES=1 opt-in");
    }
    {
      ScopedEnv o0("MACSEEK_SPEC_TRUE_OBS_GATES", "0");
      ms::ds41::SpecDrafter::Options off;
      CHECK(!off.true_obs_gates, "MACSEEK_SPEC_TRUE_OBS_GATES=0 legacy");
    }
  }

  // MACSEEK_ARENA_*, MACSEEK_GPU_BUDGET_GB, MACSEEK_HEADROOM_GB, MACSEEK_PLANNED_GB
  {
    ScopedEnv g_gb("MACSEEK_ARENA_GB", nullptr);
    ScopedEnv g_cap("MACSEEK_ARENA_CAP_GB", nullptr);
    ScopedEnv g_pf("MACSEEK_ARENA_PREFAULT", nullptr);
    ScopedEnv g_pfa("MACSEEK_ARENA_PREFAULT_ASYNC", nullptr);
    ScopedEnv g_pfs("MACSEEK_ARENA_PREFAULT_SYNC_MB", nullptr);
    ScopedEnv g_pft("MACSEEK_ARENA_PREFAULT_THREADS", nullptr);
    ScopedEnv g_ml("MACSEEK_ARENA_MLOCK", nullptr);
    ScopedEnv g_gpu("MACSEEK_GPU_BUDGET_GB", nullptr);
    ScopedEnv g_hr("MACSEEK_HEADROOM_GB", nullptr);
    ScopedEnv g_pl("MACSEEK_PLANNED_GB", nullptr);

    // Defaults match ds41.mm + experts.mm
    CHECK(ms::env_f("MACSEEK_ARENA_GB", 0.0) == 0.0, "MACSEEK_ARENA_GB default 0");
    CHECK(ms::env_f("MACSEEK_ARENA_CAP_GB", 45.5) == 45.5, "MACSEEK_ARENA_CAP_GB default 45.5");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT", 1) != 0, "MACSEEK_ARENA_PREFAULT default 1");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_ASYNC", 0) == 0, "MACSEEK_ARENA_PREFAULT_ASYNC default 0 (opt-in)");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_SYNC_MB", 512) == 512, "MACSEEK_ARENA_PREFAULT_SYNC_MB default 512");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_THREADS", 2) == 2, "MACSEEK_ARENA_PREFAULT_THREADS default 2");
    CHECK(ms::env_int("MACSEEK_ARENA_MLOCK", 0) == 0, "MACSEEK_ARENA_MLOCK default 0");
    CHECK(ms::env_f("MACSEEK_GPU_BUDGET_GB", 60.0) == 60.0, "MACSEEK_GPU_BUDGET_GB default 60.0");
    CHECK(ms::env_f("MACSEEK_HEADROOM_GB", 3.0) == 3.0, "MACSEEK_HEADROOM_GB default 3.0");
    CHECK(ms::env_f("MACSEEK_PLANNED_GB", 2.0) == 2.0, "MACSEEK_PLANNED_GB default 2.0");

    // Overrides drive recommend_arena_bytes_for deterministically for a 128 GiB profile
    ScopedEnv o_cap("MACSEEK_ARENA_CAP_GB", "96.0");
    ScopedEnv o_gpu("MACSEEK_GPU_BUDGET_GB", "112.0");
    ScopedEnv o_hr("MACSEEK_HEADROOM_GB", "4.0");
    ScopedEnv o_pl("MACSEEK_PLANNED_GB", "3.0");
    ScopedEnv o_pf("MACSEEK_ARENA_PREFAULT", "0");
    ScopedEnv o_pfa("MACSEEK_ARENA_PREFAULT_ASYNC", "1");
    ScopedEnv o_pfs("MACSEEK_ARENA_PREFAULT_SYNC_MB", "256");
    ScopedEnv o_pft("MACSEEK_ARENA_PREFAULT_THREADS", "4");
    ScopedEnv o_ml("MACSEEK_ARENA_MLOCK", "1");

    ms::MemStatus m128;
    m128.total = 128ull << 30;
    m128.available = 110ull << 30;
    m128.self_footprint = 12ull << 30;
    const uint64_t planned = (uint64_t)(ms::env_f("MACSEEK_PLANNED_GB", 2.0) * 1073741824.0);
    const uint64_t headroom = (uint64_t)(ms::env_f("MACSEEK_HEADROOM_GB", 3.0) * 1073741824.0);
    const uint64_t cap = (uint64_t)(ms::env_f("MACSEEK_ARENA_CAP_GB", 45.5) * 1073741824.0);
    const uint64_t gpu_budget = (uint64_t)(ms::env_f("MACSEEK_GPU_BUDGET_GB", 60.0) * 1073741824.0);
    // avail-hr-pl = 103 GiB; gpu_budget-self-pl = 97 GiB; cap = 96 GiB -> min = 96 GiB
    uint64_t arena = ms::recommend_arena_bytes_for(m128, planned, headroom, cap, gpu_budget);
    CHECK(arena == (96ull << 30), "env-driven 128 GiB arena: got %.2f GiB, expected 96.00 GiB", arena / 1073741824.0);
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT", 1) == 0, "MACSEEK_ARENA_PREFAULT=0");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_ASYNC", 0) == 1, "MACSEEK_ARENA_PREFAULT_ASYNC=1 opt-in");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_SYNC_MB", 512) == 256, "MACSEEK_ARENA_PREFAULT_SYNC_MB=256");
    CHECK(ms::env_int("MACSEEK_ARENA_PREFAULT_THREADS", 2) == 4, "MACSEEK_ARENA_PREFAULT_THREADS=4");
    CHECK(ms::env_int("MACSEEK_ARENA_MLOCK", 0) == 1, "MACSEEK_ARENA_MLOCK=1");
  }

  // MACSEEK_POLICY (lru | lfu | static)
  {
    ScopedEnv g("MACSEEK_POLICY", nullptr);
    CHECK(ms::env_str("MACSEEK_POLICY", "lfu") == "lfu", "MACSEEK_POLICY default lfu");
    for (const char* mode : {"lru", "lfu", "static"}) {
      ScopedEnv o("MACSEEK_POLICY", mode);
      CHECK(ms::env_str("MACSEEK_POLICY", "lfu") == mode, "MACSEEK_POLICY=%s", mode);
    }
  }

  // MACSEEK_SHADER_CACHE (metal.mm: default enabled unless "0")
  {
    ScopedEnv g("MACSEEK_SHADER_CACHE", nullptr);
    const char* v0 = getenv("MACSEEK_SHADER_CACHE");
    CHECK(v0 == nullptr, "MACSEEK_SHADER_CACHE unset by default");
    CHECK(ms::env_int("MACSEEK_SHADER_CACHE", 1) == 1, "MACSEEK_SHADER_CACHE default enabled");

    ScopedEnv o("MACSEEK_SHADER_CACHE", "0");
    CHECK(ms::env_int("MACSEEK_SHADER_CACHE", 1) == 0, "MACSEEK_SHADER_CACHE=0 disables cache");
  }

  // MACSEEK_EMBD_RESIDENT and MACSEEK_WEIGHTS_* (weights.cpp defaults: embd=0, threads=8, mlock=1, prefault=0)
  {
    ScopedEnv g1("MACSEEK_EMBD_RESIDENT", nullptr);
    ScopedEnv g2("MACSEEK_WEIGHTS_THREADS", nullptr);
    ScopedEnv g3("MACSEEK_WEIGHTS_MLOCK", nullptr);
    ScopedEnv g4("MACSEEK_WEIGHTS_PREFAULT", nullptr);

    CHECK(ms::env_int("MACSEEK_EMBD_RESIDENT", 0) == 0, "MACSEEK_EMBD_RESIDENT default 0");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_THREADS", 8) == 8, "MACSEEK_WEIGHTS_THREADS default 8");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_MLOCK", 1) == 1, "MACSEEK_WEIGHTS_MLOCK default 1");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_PREFAULT", 0) == 0, "MACSEEK_WEIGHTS_PREFAULT default 0");

    ScopedEnv o1("MACSEEK_EMBD_RESIDENT", "1");
    ScopedEnv o2("MACSEEK_WEIGHTS_THREADS", "12");
    ScopedEnv o3("MACSEEK_WEIGHTS_MLOCK", "0");
    ScopedEnv o4("MACSEEK_WEIGHTS_PREFAULT", "1");

    CHECK(ms::env_int("MACSEEK_EMBD_RESIDENT", 0) != 0, "MACSEEK_EMBD_RESIDENT=1");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_THREADS", 8) == 12, "MACSEEK_WEIGHTS_THREADS=12");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_MLOCK", 1) == 0, "MACSEEK_WEIGHTS_MLOCK=0");
    CHECK(ms::env_int("MACSEEK_WEIGHTS_PREFAULT", 0) != 0, "MACSEEK_WEIGHTS_PREFAULT=1");
  }

  // EngramOptions::from_env() (live macseek_core parser)
  {
    ScopedEnv g1("MACSEEK_ENGRAM_THREADS", nullptr);
    ScopedEnv g2("MACSEEK_ENGRAM_MODE", nullptr);
    ScopedEnv g3("MACSEEK_ENGRAM_CACHE_MB", nullptr);

    auto def = ms::EngramOptions::from_env();
    CHECK(def.mode == ms::EngramReadMode::Exact, "EngramOptions default mode Exact");

    ScopedEnv o1("MACSEEK_ENGRAM_THREADS", "6");
    ScopedEnv o2("MACSEEK_ENGRAM_MODE", "4k");
    ScopedEnv o3("MACSEEK_ENGRAM_CACHE_MB", "32");
    auto ov = ms::EngramOptions::from_env();
    CHECK(ov.threads == 6, "MACSEEK_ENGRAM_THREADS=6");
    CHECK(ov.mode == ms::EngramReadMode::Page4K, "MACSEEK_ENGRAM_MODE=4k");
    CHECK(ov.cache_bytes == (32ull << 20), "MACSEEK_ENGRAM_CACHE_MB=32");

    ScopedEnv o4("MACSEEK_ENGRAM_MODE", "16k");
    CHECK(ms::EngramOptions::from_env().mode == ms::EngramReadMode::Page16K, "MACSEEK_ENGRAM_MODE=16k");
  }

  // MACSEEK_AUTO_ARENA (default 0, opt-in 1), MACSEEK_PF_SLOT_AUTO (default 0, opt-in 1),
  // MACSEEK_PF_COUNT_INFLIGHT (default 0, opt-in 1), MACSEEK_PF_BULK_QDEPTH_CAP (default 0, override),
  // MACSEEK_ARENA_REMAINDER (default 1, rollback 0),
  // and explicit MACSEEK_ARENA_GB / MACSEEK_ARENA_CAP_GB / MACSEEK_GPU_BUDGET_GB / MACSEEK_GPU_MARGIN_GB / --arena-gb overrides.
  {
    ScopedEnv g_auto("MACSEEK_AUTO_ARENA", nullptr);
    ScopedEnv g_gb("MACSEEK_ARENA_GB", nullptr);
    ScopedEnv g_cap("MACSEEK_ARENA_CAP_GB", nullptr);
    ScopedEnv g_gpu("MACSEEK_GPU_BUDGET_GB", nullptr);
    ScopedEnv g_hr("MACSEEK_HEADROOM_GB", nullptr);
    ScopedEnv g_pl("MACSEEK_PLANNED_GB", nullptr);
    ScopedEnv g_gm("MACSEEK_GPU_MARGIN_GB", nullptr);
    ScopedEnv g_rem("MACSEEK_ARENA_REMAINDER", nullptr);
    ScopedEnv g_pfa("MACSEEK_PF_SLOT_AUTO", nullptr);
    ScopedEnv g_pfi("MACSEEK_PF_COUNT_INFLIGHT", nullptr);
    ScopedEnv g_pfb("MACSEEK_PF_BULK_QDEPTH_CAP", nullptr);

    CHECK(ms::env_int("MACSEEK_ARENA_REMAINDER", 1) == 1, "MACSEEK_ARENA_REMAINDER default 1");
    {
      ScopedEnv o_rem("MACSEEK_ARENA_REMAINDER", "0");
      CHECK(ms::env_int("MACSEEK_ARENA_REMAINDER", 1) == 0, "MACSEEK_ARENA_REMAINDER=0 rollback");
    }

    auto pf_def = ms::PrefetchEnvConfig::from_env();
    CHECK(!pf_def.slot_auto, "MACSEEK_PF_SLOT_AUTO default 0");
    CHECK(!pf_def.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT default 0");
    CHECK(pf_def.bulk_qdepth_cap == 0, "MACSEEK_PF_BULK_QDEPTH_CAP default 0");
    {
      ScopedEnv o_pfa("MACSEEK_PF_SLOT_AUTO", "1");
      auto pf_auto = ms::PrefetchEnvConfig::from_env();
      CHECK(pf_auto.slot_auto, "MACSEEK_PF_SLOT_AUTO=1 opt-in");
      CHECK(!pf_auto.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT stays default 0 with only SLOT_AUTO=1");
    }
    {
      ScopedEnv o_pfi("MACSEEK_PF_COUNT_INFLIGHT", "1");
      auto pf_inflight = ms::PrefetchEnvConfig::from_env();
      CHECK(!pf_inflight.slot_auto, "MACSEEK_PF_SLOT_AUTO stays default 0 with only COUNT_INFLIGHT=1");
      CHECK(pf_inflight.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT=1 opt-in");
    }
    {
      ScopedEnv o_pfa("MACSEEK_PF_SLOT_AUTO", "1");
      ScopedEnv o_pfi("MACSEEK_PF_COUNT_INFLIGHT", "1");
      ScopedEnv o_pfb("MACSEEK_PF_BULK_QDEPTH_CAP", "32");
      auto pf_on = ms::PrefetchEnvConfig::from_env();
      CHECK(pf_on.slot_auto, "MACSEEK_PF_SLOT_AUTO=1 opt-in with COUNT_INFLIGHT=1");
      CHECK(pf_on.count_inflight, "MACSEEK_PF_COUNT_INFLIGHT=1 opt-in with SLOT_AUTO=1");
      CHECK(pf_on.bulk_qdepth_cap == 32, "MACSEEK_PF_BULK_QDEPTH_CAP=32 override");
    }
    {
      ScopedEnv o_pfb("MACSEEK_PF_BULK_QDEPTH_CAP", "-5");
      auto pf_bulk_neg = ms::PrefetchEnvConfig::from_env();
      CHECK(pf_bulk_neg.bulk_qdepth_cap == 0, "negative MACSEEK_PF_BULK_QDEPTH_CAP clamps to 0");
    }

    const uint64_t mxfp4_ws = (uint64_t)(269.30 * 1073741824.0);
    ms::MemStatus m64;
    m64.total = 64ull << 30;
    m64.available = 50ull << 30;
    m64.self_footprint = 9ull << 30;

    ms::MemStatus m128;
    m128.total = 128ull << 30;
    m128.available = 110ull << 30;
    m128.self_footprint = 9ull << 30;

    // Default MACSEEK_AUTO_ARENA=0 preserves legacy 45.5 GiB cap and 60.0 GiB GPU budget
    {
      auto req_def = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
      CHECK(!req_def.auto_arena, "MACSEEK_AUTO_ARENA default must be false");
      CHECK(req_def.explicit_cap == ms::kLegacyArenaCapBytes, "legacy default cap expected 45.5 GiB");
      CHECK(req_def.explicit_gpu_budget == ms::kLegacyGpuBudgetBytes, "legacy default GPU budget expected 60.0 GiB");
      auto res_def = ms::compute_arena_budget(req_def);
      CHECK(res_def.arena_bytes == ms::kLegacyArenaCapBytes, "legacy default arena expected 45.5 GiB");
      CHECK(res_def.gpu_budget == ms::kLegacyGpuBudgetBytes, "legacy default GPU budget expected 60.0 GiB");
    }

    // Opt-in MACSEEK_AUTO_ARENA=1 respects Metal working set on 64 GB and scales on 128 GB
    {
      ScopedEnv o_auto("MACSEEK_AUTO_ARENA", "1");
      auto req64 = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
      CHECK(req64.auto_arena, "MACSEEK_AUTO_ARENA=1 opt-in must be true");
      CHECK(req64.explicit_cap == 0 && req64.explicit_gpu_budget == 0, "auto mode leaves cap/gpu_budget automatic");
      auto res64 = ms::compute_arena_budget(req64);
      CHECK(res64.arena_bytes == (36ull << 30), "stock 64 GB auto arena expected 36 GiB, got %.2f GiB",
            res64.arena_bytes / 1073741824.0);

      auto req128 = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
      auto res128 = ms::compute_arena_budget(req128);
      CHECK(res128.arena_bytes == (84ull << 30), "stock 128 GB auto arena expected 84 GiB, got %.2f GiB",
            res128.arena_bytes / 1073741824.0);

      // Explicit MACSEEK_GPU_BUDGET_GB override in opt-in auto mode
      {
        ScopedEnv o_gpu("MACSEEK_GPU_BUDGET_GB", "75.0");
        auto req_gpu = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
        auto res_gpu = ms::compute_arena_budget(req_gpu);
        CHECK(res_gpu.gpu_budget == (75ull << 30), "explicit GPU budget override expected 75 GiB");
        CHECK(res_gpu.arena_bytes == (64ull << 30), "explicit GPU budget arena expected 64 GiB");
      }

      // Explicit MACSEEK_ARENA_CAP_GB override in opt-in auto mode
      {
        ScopedEnv o_cap("MACSEEK_ARENA_CAP_GB", "70.0");
        auto req_cap = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
        auto res_cap = ms::compute_arena_budget(req_cap);
        CHECK(res_cap.arena_bytes == (70ull << 30), "explicit arena cap override expected 70 GiB");
      }

      // Explicit MACSEEK_GPU_MARGIN_GB override in opt-in auto mode
      {
        ScopedEnv o_gm("MACSEEK_GPU_MARGIN_GB", "2.5");
        auto req_gm = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
        auto res_gm = ms::compute_arena_budget(req_gm);
        CHECK(res_gm.gpu_budget == (uint64_t)(45.5 * 1073741824.0), "explicit GPU margin budget expected 45.5 GiB");
        CHECK(res_gm.arena_bytes == (uint64_t)(34.5 * 1073741824.0), "explicit GPU margin arena expected 34.5 GiB");
      }

      // Explicit MACSEEK_ARENA_GB and CLI --arena-gb overrides in opt-in auto mode
      {
        ScopedEnv o_gb("MACSEEK_ARENA_GB", "30.0");
        auto req_ov = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
        auto res_ov = ms::compute_arena_budget(req_ov);
        CHECK(res_ov.explicit_override, "MACSEEK_ARENA_GB must set explicit_override");
        CHECK(res_ov.arena_bytes == (30ull << 30), "MACSEEK_ARENA_GB=30 expected 30 GiB");

        auto req_cli = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws, 24.0);
        auto res_cli = ms::compute_arena_budget(req_cli);
        CHECK(res_cli.explicit_override, "cli_arena_gb must set explicit_override");
        CHECK(res_cli.arena_bytes == (24ull << 30), "cli_arena_gb=24 must override MACSEEK_ARENA_GB=30");
      }
    }

    // Explicit MACSEEK_AUTO_ARENA=0 keeps legacy sizing and still allows MACSEEK_ARENA_GB override
    {
      ScopedEnv o_auto("MACSEEK_AUTO_ARENA", "0");
      auto req_leg = ms::arena_budget_request_from_env(m128, 96ull << 30, mxfp4_ws);
      CHECK(!req_leg.auto_arena, "MACSEEK_AUTO_ARENA=0 rollback must be false");
      CHECK(req_leg.explicit_cap == ms::kLegacyArenaCapBytes, "legacy cap expected 45.5 GiB");
      CHECK(req_leg.explicit_gpu_budget == ms::kLegacyGpuBudgetBytes, "legacy GPU budget expected 60.0 GiB");
      auto res_leg = ms::compute_arena_budget(req_leg);
      CHECK(res_leg.arena_bytes == ms::kLegacyArenaCapBytes, "legacy arena expected 45.5 GiB");
      CHECK(res_leg.gpu_budget == ms::kLegacyGpuBudgetBytes, "legacy GPU budget expected 60.0 GiB");

      // Explicit MACSEEK_ARENA_GB override in legacy mode
      {
        ScopedEnv o_gb("MACSEEK_ARENA_GB", "30.0");
        auto req_ov = ms::arena_budget_request_from_env(m64, 48ull << 30, mxfp4_ws);
        auto res_ov = ms::compute_arena_budget(req_ov);
        CHECK(res_ov.explicit_override, "MACSEEK_ARENA_GB must set explicit_override in legacy mode");
        CHECK(res_ov.arena_bytes == (30ull << 30), "MACSEEK_ARENA_GB=30 expected 30 GiB in legacy mode");
      }
    }
  }

  // MACSEEK_IDX_DEC_LIST_OPT (attn.mm: default 1 = 32-key aliased scorer, 0 = 64-key baseline)
  {
    ScopedEnv g("MACSEEK_IDX_DEC_LIST_OPT", nullptr);
    CHECK(ms::env_int("MACSEEK_IDX_DEC_LIST_OPT", 1) == 1, "MACSEEK_IDX_DEC_LIST_OPT default 1");

    ScopedEnv o0("MACSEEK_IDX_DEC_LIST_OPT", "0");
    CHECK(ms::env_int("MACSEEK_IDX_DEC_LIST_OPT", 1) == 0, "MACSEEK_IDX_DEC_LIST_OPT=0 baseline");

    ScopedEnv o1("MACSEEK_IDX_DEC_LIST_OPT", "1");
    CHECK(ms::env_int("MACSEEK_IDX_DEC_LIST_OPT", 1) != 0, "MACSEEK_IDX_DEC_LIST_OPT=1 enables opt");
  }

  // Startup optimization flags: MACSEEK_SETTLE_ADAPTIVE, MACSEEK_FUSED_ROUTER_INIT,
  // MACSEEK_LAZY_KV_ALLOC, and MACSEEK_BATCH_LAYOUT_PROBES (all default 1, cleanly rollback to 0).
  {
    ScopedEnv g1("MACSEEK_SETTLE_ADAPTIVE", nullptr);
    ScopedEnv g2("MACSEEK_FUSED_ROUTER_INIT", nullptr);
    ScopedEnv g3("MACSEEK_LAZY_KV_ALLOC", nullptr);
    ScopedEnv g4("MACSEEK_BATCH_LAYOUT_PROBES", nullptr);

    CHECK(ms::env_int("MACSEEK_SETTLE_ADAPTIVE", 1) == 1, "MACSEEK_SETTLE_ADAPTIVE default 1");
    CHECK(ms::env_int("MACSEEK_FUSED_ROUTER_INIT", 1) == 1, "MACSEEK_FUSED_ROUTER_INIT default 1");
    CHECK(ms::env_int("MACSEEK_LAZY_KV_ALLOC", 1) == 1, "MACSEEK_LAZY_KV_ALLOC default 1");
    CHECK(ms::env_int("MACSEEK_BATCH_LAYOUT_PROBES", 1) == 1, "MACSEEK_BATCH_LAYOUT_PROBES default 1");

    // Setting all four to 0 cleanly restores unmodified legacy startup behavior.
    ScopedEnv r1("MACSEEK_SETTLE_ADAPTIVE", "0");
    ScopedEnv r2("MACSEEK_FUSED_ROUTER_INIT", "0");
    ScopedEnv r3("MACSEEK_LAZY_KV_ALLOC", "0");
    ScopedEnv r4("MACSEEK_BATCH_LAYOUT_PROBES", "0");
    CHECK(ms::env_int("MACSEEK_SETTLE_ADAPTIVE", 1) == 0, "MACSEEK_SETTLE_ADAPTIVE=0 rollback");
    CHECK(ms::env_int("MACSEEK_FUSED_ROUTER_INIT", 1) == 0, "MACSEEK_FUSED_ROUTER_INIT=0 rollback");
    CHECK(ms::env_int("MACSEEK_LAZY_KV_ALLOC", 1) == 0, "MACSEEK_LAZY_KV_ALLOC=0 rollback");
    CHECK(ms::env_int("MACSEEK_BATCH_LAYOUT_PROBES", 1) == 0, "MACSEEK_BATCH_LAYOUT_PROBES=0 rollback");
  }

  // MACSEEK_SPEC_T1_SPLIT_CAL (spec_drafter.hpp: default 0 = legacy single-scalar Tier 1 calibration,
  // 1 = opt-in split Tier 1 calibration by suffix length and entry vs tail)
  {
    ScopedEnv g("MACSEEK_SPEC_T1_SPLIT_CAL", nullptr);
    {
      ms::ds41::SpecDrafter::Options o;
      CHECK(!o.split_t1_cal, "MACSEEK_SPEC_T1_SPLIT_CAL default 0");
    }
    {
      ScopedEnv o1("MACSEEK_SPEC_T1_SPLIT_CAL", "1");
      ms::ds41::SpecDrafter::Options o;
      CHECK(o.split_t1_cal, "MACSEEK_SPEC_T1_SPLIT_CAL=1 opt-in");
    }
    {
      ScopedEnv o0("MACSEEK_SPEC_T1_SPLIT_CAL", "0");
      ms::ds41::SpecDrafter::Options o;
      CHECK(!o.split_t1_cal, "MACSEEK_SPEC_T1_SPLIT_CAL=0 baseline");
    }
  }

  // MACSEEK_MOE_GU_UM8 (quant_support.cpp: default 0 opt-in, explicit 1 enables MT=8 tile for nu>=5)
  {
    ScopedEnv g("MACSEEK_MOE_GU_UM8", nullptr);
    CHECK(ms::q::moe_gu_um8_from_env() == false, "MACSEEK_MOE_GU_UM8 default 0 (opt-in)");
    CHECK(ms::q::moe_verify_use_um8(8, ms::q::moe_gu_um8_from_env()) == false,
          "MACSEEK_MOE_GU_UM8 unset keeps n=8 on MT=4");

    ScopedEnv o1("MACSEEK_MOE_GU_UM8", "1");
    CHECK(ms::q::moe_gu_um8_from_env() == true, "MACSEEK_MOE_GU_UM8=1 enables opt-in path");
    CHECK(ms::q::moe_verify_use_um8(8, ms::q::moe_gu_um8_from_env()) == true,
          "MACSEEK_MOE_GU_UM8=1 enables um8 dispatch at n=8");
    CHECK(ms::q::moe_verify_use_um8(4, ms::q::moe_gu_um8_from_env()) == false,
          "MACSEEK_MOE_GU_UM8=1 keeps n=4 on MT=4");

    ScopedEnv o0("MACSEEK_MOE_GU_UM8", "0");
    CHECK(ms::q::moe_gu_um8_from_env() == false, "MACSEEK_MOE_GU_UM8=0 disables opt-in path");
  }

  // MACSEEK_QUANT_ALU_LUT (quant.mm: default 0 = baseline constant LUTs, 1 = opt-in branchless ALU)
  {
    ScopedEnv g("MACSEEK_QUANT_ALU_LUT", nullptr);
    CHECK(ms::env_int("MACSEEK_QUANT_ALU_LUT", 0) == 0, "MACSEEK_QUANT_ALU_LUT default 0");

    ScopedEnv o1("MACSEEK_QUANT_ALU_LUT", "1");
    CHECK(ms::env_int("MACSEEK_QUANT_ALU_LUT", 0) != 0, "MACSEEK_QUANT_ALU_LUT=1 opt-in");

    ScopedEnv o0("MACSEEK_QUANT_ALU_LUT", "0");
    CHECK(ms::env_int("MACSEEK_QUANT_ALU_LUT", 0) == 0, "MACSEEK_QUANT_ALU_LUT=0 baseline");
  }

  // MACSEEK_MXFP4_OPT (quant_support.cpp / quant.mm: default 0 = baseline, 1 = opt-in RawHdr + LUT + ks=1 auto_cfg)
  {
    ScopedEnv g("MACSEEK_MXFP4_OPT", nullptr);
    CHECK(ms::env_int("MACSEEK_MXFP4_OPT", 0) == 0, "MACSEEK_MXFP4_OPT default 0");
    CHECK(!ms::q::detail::mxfp4_opt_env(), "mxfp4_opt_env() default false");

    {
      ScopedEnv o1("MACSEEK_MXFP4_OPT", "1");
      CHECK(ms::env_int("MACSEEK_MXFP4_OPT", 0) != 0, "MACSEEK_MXFP4_OPT=1 opt-in");
      CHECK(ms::q::detail::mxfp4_opt_env(), "mxfp4_opt_env() opt-in true");

      ScopedEnv o0("MACSEEK_MXFP4_OPT", "0");
      CHECK(ms::env_int("MACSEEK_MXFP4_OPT", 0) == 0, "MACSEEK_MXFP4_OPT=0 baseline");
      CHECK(!ms::q::detail::mxfp4_opt_env(), "mxfp4_opt_env() explicit 0 false");
    }
    CHECK(ms::env_int("MACSEEK_MXFP4_OPT", 0) == 0, "MACSEEK_MXFP4_OPT restored to default 0");
    CHECK(!ms::q::detail::mxfp4_opt_env(), "mxfp4_opt_env() restored to false");
  }
}

bool is_env_name_char(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

// Strip // and /* ... */ comments while preserving string/char literals so commented-out env lookups do not match.
std::string strip_c_comments(std::string_view src) {
  std::string out;
  out.reserve(src.size());
  size_t i = 0;
  while (i < src.size()) {
    if (src[i] == '"' || src[i] == '\'') {
      const char q = src[i];
      out.push_back(src[i++]);
      while (i < src.size()) {
        if (src[i] == '\\' && i + 1 < src.size()) {
          out.push_back(src[i++]);
          out.push_back(src[i++]);
        } else if (src[i] == q) {
          out.push_back(src[i++]);
          break;
        } else {
          out.push_back(src[i++]);
        }
      }
    } else if (src[i] == '/' && i + 1 < src.size() && src[i + 1] == '/') {
      i += 2;
      while (i < src.size() && src[i] != '\n') i++;
    } else if (src[i] == '/' && i + 1 < src.size() && src[i + 1] == '*') {
      i += 2;
      while (i + 1 < src.size() && !(src[i] == '*' && src[i + 1] == '/')) {
        if (src[i] == '\n') out.push_back('\n');
        i++;
      }
      if (i + 1 < src.size()) i += 2;
    } else {
      out.push_back(src[i++]);
    }
  }
  return out;
}

// Extract unique runtime MACSEEK_* env var names from all exact "MACSEEK_[A-Z0-9_]+" string literals
// after stripping comments. This catches direct env_*/opt_env_*/getenv calls as well as table-driven
// string arrays (e.g., MACSEEK_MOEP_RGU* / MACSEEK_MOEP_RD* in src/kernels/quant.mm), while naturally
// ignoring compile-time macros (unquoted identifiers), comments, and help/error prose strings.
std::set<std::string> scan_runtime_env_vars(std::string_view raw_src) {
  // Explicit allowlist for any non-env exact "MACSEEK_*" string literals in src/ (currently empty).
  static const std::set<std::string_view> kNonEnvAllowlist = {};
  const std::string src = strip_c_comments(raw_src);
  std::set<std::string> found;
  size_t i = 0;
  while (i < src.size()) {
    if (src[i] == '\'') {
      // Skip character literal.
      i++;
      while (i < src.size()) {
        if (src[i] == '\\' && i + 1 < src.size()) i += 2;
        else if (src[i] == '\'') { i++; break; }
        else i++;
      }
      continue;
    }
    if (src[i] != '"') {
      i++;
      continue;
    }
    // Parse C string literal content.
    i++;
    const size_t start = i;
    bool has_escape = false;
    while (i < src.size()) {
      if (src[i] == '\\' && i + 1 < src.size()) {
        has_escape = true;
        i += 2;
      } else if (src[i] == '"') {
        break;
      } else {
        i++;
      }
    }
    const size_t end = i;
    if (i < src.size() && src[i] == '"') i++;
    if (has_escape) continue;
    const std::string_view lit(src.data() + start, end - start);
    if (lit.size() <= 8 || lit.substr(0, 8) != "MACSEEK_") continue;
    bool valid = true;
    for (char c : lit) {
      if (!is_env_name_char(c)) { valid = false; break; }
    }
    if (valid && kNonEnvAllowlist.count(lit) == 0) {
      found.emplace(lit);
    }
  }
  return found;
}

struct EnvDocScan {
  std::set<std::string> runtime_vars;
  std::set<std::string> test_vars;
  std::vector<std::string> duplicates;
  std::optional<size_t> stated_runtime_count;
  std::optional<size_t> stated_test_count;
};

std::optional<size_t> parse_bold_count_before(std::string_view line, std::string_view suffix) {
  const size_t suf_pos = line.find(suffix);
  if (suf_pos == std::string_view::npos || suf_pos < 5) return std::nullopt;
  // Expect "...**<digits>**<suffix>"
  if (line.substr(suf_pos - 2, 2) != "**") return std::nullopt;
  size_t end = suf_pos - 2;
  size_t start = end;
  while (start > 0 && std::isdigit((unsigned char)line[start - 1])) start--;
  if (start == end || start < 2 || line.substr(start - 2, 2) != "**") return std::nullopt;
  size_t val = 0;
  for (size_t k = start; k < end; k++) val = val * 10 + (size_t)(line[k] - '0');
  return val;
}

EnvDocScan scan_documented_env_vars(std::string_view doc_text) {
  EnvDocScan out;
  std::set<std::string> all_seen;
  bool in_test_only = false;
  size_t pos = 0;
  while (pos < doc_text.size()) {
    const size_t nl = doc_text.find('\n', pos);
    const std::string_view line = (nl == std::string_view::npos) ? doc_text.substr(pos) : doc_text.substr(pos, nl - pos);
    pos = (nl == std::string_view::npos) ? doc_text.size() : nl + 1;

    if (!out.stated_runtime_count.has_value()) {
      out.stated_runtime_count = parse_bold_count_before(line, " runtime `MACSEEK_*` variables");
    }
    if (!out.stated_test_count.has_value()) {
      out.stated_test_count = parse_bold_count_before(line, " test-only variable");
    }

    if (line.size() >= 2 && line[0] == '#') {
      if (line.rfind("### Test-only variables", 0) == 0) {
        in_test_only = true;
      } else if (line.rfind("## ", 0) == 0 || line.rfind("### ", 0) == 0) {
        in_test_only = false;
      }
      continue;
    }

    // Match markdown table rows beginning with: | `MACSEEK_...` |
    if (line.empty() || line[0] != '|') continue;
    size_t i = 1;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
    if (i >= line.size() || line[i] != '`') continue;
    i++;
    const size_t start = i;
    while (i < line.size() && is_env_name_char(line[i])) i++;
    if (i < line.size() && line[i] == '`') {
      const std::string_view name = line.substr(start, i - start);
      if (name.size() > 8 && name.substr(0, 8) == "MACSEEK_") {
        i++;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) i++;
        if (i < line.size() && line[i] == '|') {
          std::string var(name);
          if (!all_seen.insert(var).second) {
            out.duplicates.push_back(var);
          }
          if (in_test_only) out.test_vars.insert(std::move(var));
          else out.runtime_vars.insert(std::move(var));
        }
      }
    }
  }
  return out;
}

std::string read_file_text(const std::filesystem::path& p) {
  std::ifstream ifs(p, std::ios::in | std::ios::binary);
  if (!ifs) return {};
  std::ostringstream oss;
  oss << ifs.rdbuf();
  return oss.str();
}

void test_env_docs_parity() {
  // Unit-check the scanner: ignores compile-time macros, comments, and prose; catches direct calls and string tables.
  {
    const char* sample = R"(
      #ifdef MACSEEK_HAS_METAL
      const char* s = MACSEEK_METAL_SOURCE;
      #endif
      // getenv("MACSEEK_COMMENTED_OUT")
      /* env_int("MACSEEK_BLOCK_COMMENTED", 1) */
      const char* help = "Pass --foo or set MACSEEK_PROSE_ONLY";
      int a = ms::env_int("MACSEEK_SAMPLE_INT", 1);
      bool b = env_bool("MACSEEK_SAMPLE_BOOL", false);
      double f = env_f("MACSEEK_SAMPLE_FLT", 1.0);
      auto str = env_str("MACSEEK_SAMPLE_STR", "");
      auto g = getenv("MACSEEK_SAMPLE_GETENV");
      auto oi = opt_env_int("MACSEEK_SAMPLE_OPT_INT");
      auto ob = opt_env_bool("MACSEEK_SAMPLE_OPT_BOOL");
      static const char* table[2] = {"MACSEEK_SAMPLE_TABLE_A", "MACSEEK_SAMPLE_TABLE_B"};
    )";
    const auto vars = scan_runtime_env_vars(sample);
    CHECK(vars.count("MACSEEK_HAS_METAL") == 0, "scanner ignores compile-time MACSEEK_HAS_METAL");
    CHECK(vars.count("MACSEEK_METAL_SOURCE") == 0, "scanner ignores compile-time MACSEEK_METAL_SOURCE");
    CHECK(vars.count("MACSEEK_COMMENTED_OUT") == 0, "scanner ignores line-commented lookup");
    CHECK(vars.count("MACSEEK_BLOCK_COMMENTED") == 0, "scanner ignores block-commented lookup");
    CHECK(vars.count("MACSEEK_PROSE_ONLY") == 0, "scanner ignores prose string containing MACSEEK_*");
    CHECK(vars.count("MACSEEK_SAMPLE_INT") == 1, "scanner catches env_int");
    CHECK(vars.count("MACSEEK_SAMPLE_BOOL") == 1, "scanner catches env_bool");
    CHECK(vars.count("MACSEEK_SAMPLE_FLT") == 1, "scanner catches env_f");
    CHECK(vars.count("MACSEEK_SAMPLE_STR") == 1, "scanner catches env_str");
    CHECK(vars.count("MACSEEK_SAMPLE_GETENV") == 1, "scanner catches getenv");
    CHECK(vars.count("MACSEEK_SAMPLE_OPT_INT") == 1, "scanner catches opt_env_int");
    CHECK(vars.count("MACSEEK_SAMPLE_OPT_BOOL") == 1, "scanner catches opt_env_bool");
    CHECK(vars.count("MACSEEK_SAMPLE_TABLE_A") == 1, "scanner catches table-driven env var A");
    CHECK(vars.count("MACSEEK_SAMPLE_TABLE_B") == 1, "scanner catches table-driven env var B");
  }

  namespace fs = std::filesystem;
  const fs::path repo_root = fs::path(__FILE__).parent_path().parent_path();
  const fs::path src_dir = repo_root / "src";
  const fs::path env_doc = repo_root / "docs" / "env.md";
  CHECK(fs::is_directory(src_dir), "repo src/ directory exists at %s", src_dir.c_str());
  CHECK(fs::is_regular_file(env_doc), "repo docs/env.md exists at %s", env_doc.c_str());
  if (!fs::is_directory(src_dir) || !fs::is_regular_file(env_doc)) return;

  std::map<std::string, std::vector<std::string>> src_vars;
  for (const auto& entry : fs::recursive_directory_iterator(src_dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string ext = entry.path().extension().string();
    if (ext != ".cpp" && ext != ".hpp" && ext != ".h" && ext != ".mm" && ext != ".m" && ext != ".c") continue;
    const std::string text = read_file_text(entry.path());
    const std::string rel = fs::relative(entry.path(), repo_root).generic_string();
    for (const std::string& var : scan_runtime_env_vars(text)) {
      src_vars[var].push_back(rel);
    }
  }

  const std::string doc_text = read_file_text(env_doc);
  const EnvDocScan doc = scan_documented_env_vars(doc_text);
  CHECK(!src_vars.empty(), "expected non-empty runtime MACSEEK_* vars in src/");
  CHECK(!doc.runtime_vars.empty(), "expected non-empty documented runtime MACSEEK_* vars in docs/env.md");
  CHECK(src_vars.count("MACSEEK_MOEP_RGU64") == 1, "scanner must detect table-driven MACSEEK_MOEP_RGU64 in quant.mm");
  CHECK(src_vars.count("MACSEEK_MOEP_RD16") == 1, "scanner must detect table-driven MACSEEK_MOEP_RD16 in quant.mm");
  CHECK(doc.duplicates.empty(), "docs/env.md must not list duplicate MACSEEK_* rows (found %zu)", doc.duplicates.size());

  CHECK(doc.stated_runtime_count.has_value(), "docs/env.md must state exact runtime MACSEEK_* scope count");
  if (doc.stated_runtime_count.has_value()) {
    CHECK(*doc.stated_runtime_count == doc.runtime_vars.size(),
          "docs/env.md states %zu runtime MACSEEK_* vars, but documents %zu",
          *doc.stated_runtime_count, doc.runtime_vars.size());
  }
  CHECK(doc.stated_test_count.has_value(), "docs/env.md must state exact test-only MACSEEK_* scope count");
  if (doc.stated_test_count.has_value()) {
    CHECK(*doc.stated_test_count == doc.test_vars.size(),
          "docs/env.md states %zu test-only MACSEEK_* vars, but documents %zu",
          *doc.stated_test_count, doc.test_vars.size());
  }

  for (const auto& [var, files] : src_vars) {
    if (doc.runtime_vars.count(var) == 0) {
      std::string owners;
      for (size_t i = 0; i < files.size(); i++) {
        if (i > 0) owners += ", ";
        owners += files[i];
      }
      CHECK(false, "undocumented runtime env var %s read in %s (add to docs/env.md)", var.c_str(), owners.c_str());
    }
  }
  for (const std::string& var : doc.runtime_vars) {
    if (src_vars.count(var) == 0) {
      CHECK(false, "stale documented runtime env var %s in docs/env.md not found in src/", var.c_str());
    }
  }
}

void test_moe_prefill_deqq_opt_flags() {
  ScopedEnv g_opt("MACSEEK_MOEP_DEQQ_OPT", nullptr);
  ScopedEnv g_rgu64("MACSEEK_MOEP_RGU64", nullptr);
  ScopedEnv g_rgu48("MACSEEK_MOEP_RGU48", nullptr);
  ScopedEnv g_rgu("MACSEEK_MOEP_RGU", nullptr);
  ScopedEnv g_rgu16("MACSEEK_MOEP_RGU16", nullptr);
  ScopedEnv g_rd64("MACSEEK_MOEP_RD64", nullptr);
  ScopedEnv g_rd48("MACSEEK_MOEP_RD48", nullptr);
  ScopedEnv g_rd("MACSEEK_MOEP_RD", nullptr);
  ScopedEnv g_rd16("MACSEEK_MOEP_RD16", nullptr);

  // Default: MACSEEK_MOEP_DEQQ_OPT=0 keeps baseline QDeqq, TK=32 MXFP4 gu/down, and 16 B IQ2_S staging
  const bool opt_default = ms::q::moe_prefill_deqq_opt_from_env();
  CHECK(!opt_default, "MACSEEK_MOEP_DEQQ_OPT must default to 0 (opt-in)");
  const auto mxfp4_gu_def = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, false, 0, opt_default);
  const auto mxfp4_dn_def = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, true, 0, opt_default);
  const auto q1_dn_def = ms::q::moe_prefill_rk(ms::q::QType::Q1_0, true, 0, opt_default);
  CHECK(mxfp4_gu_def.tk == 32 && mxfp4_dn_def.tk == 32, "MXFP4 default dispatch must use TK=32 gu/down");
  CHECK(q1_dn_def.tk == 32, "Q1_0 default down dispatch must stay at TK=32");
  CHECK(ms::q::moe_prefill_rname("q_moe_rgu_", "mxfp4", ms::q::QType::MXFP4, mxfp4_gu_def, opt_default) ==
            "q_moe_rgu_mxfp4_64x16k32s4_base",
        "MXFP4 default gu pipeline name must select _base");
  CHECK(ms::q::moe_prefill_tg_bytes(ms::q::QType::IQ2_S, opt_default) == 16,
        "IQ2_S default dispatch must use 16 B threadgroup staging");

  // Opt-in: MACSEEK_MOEP_DEQQ_OPT=1 enables optimized QDeqq, MXFP4 TK=64 gu/down, and 2048 B IQ2_S staging
  {
    ScopedEnv o_opt("MACSEEK_MOEP_DEQQ_OPT", "1");
    const bool opt_on = ms::q::moe_prefill_deqq_opt_from_env();
    CHECK(opt_on, "MACSEEK_MOEP_DEQQ_OPT=1 opt-in must enable deqq_opt");
    const auto mxfp4_gu_on = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, false, 0, opt_on);
    const auto mxfp4_dn_on = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, true, 0, opt_on);
    const auto q1_dn_on = ms::q::moe_prefill_rk(ms::q::QType::Q1_0, true, 0, opt_on);
    CHECK(mxfp4_gu_on.tk == 64 && mxfp4_dn_on.tk == 64, "MXFP4 opt-in dispatch must use TK=64 gu/down");
    CHECK(q1_dn_on.tk == 64, "MACSEEK_MOEP_DEQQ_OPT=1 must enable Q1_0 down TK=64");
    CHECK(ms::q::moe_prefill_rname("q_moe_rgu_", "mxfp4", ms::q::QType::MXFP4, mxfp4_gu_on, opt_on) ==
              "q_moe_rgu_mxfp4_64x16k64s4",
          "MXFP4 opt-in gu pipeline name must omit _base");
    CHECK(ms::q::moe_prefill_tg_bytes(ms::q::QType::IQ2_S, opt_on) == 2048,
          "IQ2_S opt-in dispatch must use 2048 B threadgroup staging");
  }

  // Explicit MACSEEK_MOEP_DEQQ_OPT=0 rollback matches the default
  {
    ScopedEnv o_opt("MACSEEK_MOEP_DEQQ_OPT", "0");
    CHECK(!ms::q::moe_prefill_deqq_opt_from_env(), "MACSEEK_MOEP_DEQQ_OPT=0 rollback must disable deqq_opt");
  }

  // Explicit MACSEEK_MOEP_RGU* / MACSEEK_MOEP_RD* shape overrides still override default TK and allow class disable
  {
    ScopedEnv o_rgu64("MACSEEK_MOEP_RGU64", "64x16k32s4");
    ScopedEnv o_rd64("MACSEEK_MOEP_RD64", "64x32k32s4");
    ScopedEnv o_rgu48("MACSEEK_MOEP_RGU48", "0");
    const auto gu64 = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, false, 0, true);
    const auto rd64 = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, true, 0, true);
    const auto gu48 = ms::q::moe_prefill_rk(ms::q::QType::MXFP4, false, 1, true);
    CHECK(gu64 == (ms::q::MoeRKern{64, 16, 32, 4}), "MACSEEK_MOEP_RGU64 override must override MXFP4 TK=64");
    CHECK(rd64 == (ms::q::MoeRKern{64, 32, 32, 4}), "MACSEEK_MOEP_RD64 override must override MXFP4 TK=64");
    CHECK(gu48 == (ms::q::MoeRKern{0, 0, 0, 0}), "MACSEEK_MOEP_RGU48=0 must disable 48-token class");
  }
}

}  // namespace

int main() {
  test_env_primitives();
  test_core_roofline_flags();
  test_moe_prefill_deqq_opt_flags();
  test_env_docs_parity();
  printf("test_env_guardrails: %s\n", g_fails ? "FAILED" : "all checks OK");
  return g_fails ? 1 : 0;
}
