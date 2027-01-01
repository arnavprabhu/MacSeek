#pragma once
// Memory guard: free RAM / swap / process footprint, and the recommended expert-arena size with headroom.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace ms {

namespace detail {
// Parse one /proc/meminfo line of the form "<key> <uint64> [kB]" into kb. Returns false (leaving kb unchanged) on
// mismatched key, missing/non-numeric value, overflow, or trailing non-whitespace garbage.
bool parse_meminfo_kb(std::string_view line, std::string_view key, uint64_t& kb);
}  // namespace detail

struct MemStatus {
  uint64_t total = 0;          // hw.memsize
  uint64_t free = 0;           // free pages
  uint64_t inactive = 0;       // inactive (mostly clean file cache; reclaimable)
  uint64_t speculative = 0;    // speculative read-ahead pages (reclaimable)
  uint64_t purgeable = 0;      // purgeable (reclaimable)
  uint64_t active = 0, wired = 0, compressed = 0;   // compressed = bytes occupied by the compressor
  uint64_t swap_total = 0, swap_used = 0;
  uint64_t available = 0;      // free + inactive + speculative + purgeable (what we can take without swapping)
  uint64_t self_rss = 0;       // resident size of this process
  uint64_t self_footprint = 0; // phys_footprint (what Activity Monitor shows; includes wired/IOKit memory)
  std::string str() const;     // one-line human summary (GiB)
};

MemStatus mem_status();

// Pure-function arena sizing from an explicit MemStatus snapshot (testable across 64-192 GiB profiles without OS calls).
// When gpu_budget > 0, also clamps to max(0, gpu_budget - status.self_footprint - planned_other).
uint64_t recommend_arena_bytes_for(const MemStatus& status, uint64_t planned_other,
                                   uint64_t headroom = 8ull << 30, uint64_t cap = ~0ull,
                                   uint64_t gpu_budget = 0);

// Recommended expert slot-arena bytes for THIS process right now:
//   available + already_reserved_by_us - headroom - planned_other
// where planned_other = everything else this process still has to allocate (weights not yet loaded, scratch, state,
// engram cache). Clamped to [0, cap]. headroom default 8 GiB (SPEC §5: never swap).
uint64_t recommend_arena_bytes(uint64_t planned_other, uint64_t headroom = 8ull << 30, uint64_t cap = ~0ull);

// true if swap use grew by more than `slack` since `before` (call before/after runs).
bool swap_grew(const MemStatus& before, const MemStatus& after, uint64_t slack = 64ull << 20);

// Configuration for startup memory settling before ExpertCache arena sizing.
struct SettleConfig {
  uint64_t planned = 2ull << 30;
  uint64_t headroom = 3ull << 30;
  uint64_t cap = (uint64_t)(45.5 * 1073741824.0);
  uint64_t gpu_budget = 60ull << 30;
  bool adaptive = true;                         // MACSEEK_SETTLE_ADAPTIVE (1 = adaptive [default], 0 = legacy 250 ms loop)
  int adaptive_max_probes = 200;                // up to 200 * 50 ms = 10.0 s ceiling
  int adaptive_interval_us = 50000;             // 50 ms probe interval
  uint64_t adaptive_delta_bytes = 64ull << 20;  // 64 MiB stability threshold
  int adaptive_stable_needed = 2;               // 2 consecutive stable readings
  int legacy_max_probes = 40;                   // 40 * 250 ms = 10.0 s ceiling
  int legacy_interval_us = 250000;              // 250 ms probe interval
  uint64_t legacy_delta_bytes = 256ull << 20;   // 256 MiB stability threshold
  int legacy_min_probes = 4;                    // i >= 3 (1.0 s minimum sleep)
};

// Available-memory target below which startup memory settling runs.
// Adaptive mode accounts for already-allocated process footprint against gpu_budget:
//   min(cap, max(0, gpu_budget - ms0.self_footprint - planned)) + planned + headroom.
// Legacy mode uses planned + headroom + cap.
uint64_t settle_target_bytes(const MemStatus& ms0, const SettleConfig& cfg);

// Settle available memory using caller-supplied probe and sleep callbacks.
// Returns the final MemStatus and optionally writes the number of probes taken to *probes_out.
MemStatus settle_memory(const MemStatus& initial, const SettleConfig& cfg,
                        const std::function<MemStatus()>& probe_fn,
                        const std::function<void(int /*usec*/)>& sleep_fn,
                        int* probes_out = nullptr);

inline constexpr uint64_t kLegacyArenaCapBytes = (uint64_t)(45.5 * 1073741824.0);
inline constexpr uint64_t kLegacyGpuBudgetBytes = 60ull << 30;
inline constexpr uint64_t kDefaultGpuMarginBytes = 1ull << 30;

struct ArenaBudgetRequest {
  MemStatus mem;
  uint64_t recommended_working_set = 0;       // Metal recommendedMaxWorkingSetSize (0 = unavailable)
  uint64_t planned_other = 2ull << 30;        // lazy scratch + transients still to allocate
  uint64_t headroom = 3ull << 30;             // host OS headroom reserved from mem.available
  uint64_t gpu_margin = kDefaultGpuMarginBytes; // reserve below recommended_working_set for Metal runtime buffers
  uint64_t explicit_cap = 0;                  // 0 = automatic in portable mode; >0 = explicit arena ceiling
  uint64_t explicit_gpu_budget = 0;           // 0 = automatic in portable mode; >0 = explicit GPU budget ceiling
  uint64_t explicit_arena = 0;                // 0 = automatic; >0 = explicit arena override (MACSEEK_ARENA_GB)
  uint64_t model_working_set = 0;             // 0 = uncapped; >0 = 100% coalesced expert working set ceiling
  bool auto_arena = false;                    // false (default) = legacy 45.5 GiB cap + 60.0 GiB GPU budget; true = opt-in auto-sizing
};

struct ArenaBudgetResult {
  uint64_t arena_bytes = 0;       // final arena size to allocate
  uint64_t host_allowed = 0;      // mem.available - headroom - planned_other (saturated >= 0)
  uint64_t gpu_budget = 0;        // effective GPU budget used (0 if no GPU limit applied)
  uint64_t gpu_allowed = 0;       // gpu_budget - mem.self_footprint - planned_other (saturated >= 0)
  uint64_t model_working_set = 0; // echoed 100% coalesced expert working set
  bool has_gpu_budget = false;    // true if a GPU budget constraint was active
  bool host_clamped = false;      // true if host_allowed is strictly below non-host ceilings
  bool gpu_clamped = false;       // true if gpu_allowed constrained the arena
  bool model_clamped = false;     // true if model_working_set constrained the arena
  bool explicit_override = false; // true if explicit_arena was used
};

// Pure C++ startup arena sizing from host MemStatus, Metal recommendedMaxWorkingSetSize, and model working set.
ArenaBudgetResult compute_arena_budget(const ArenaBudgetRequest& req);

// Populate an ArenaBudgetRequest from MACSEEK_* environment variables (MACSEEK_AUTO_ARENA defaults to 0,
// preserving the legacy 45.5 GiB cap / 60.0 GiB GPU budget; set MACSEEK_AUTO_ARENA=1 to opt in to portable sizing).
ArenaBudgetRequest arena_budget_request_from_env(const MemStatus& mem, uint64_t recommended_working_set,
                                                 uint64_t model_working_set, double cli_arena_gb = 0.0);

}  // namespace ms
