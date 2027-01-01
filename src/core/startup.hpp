#pragma once
// Pure C++ startup helpers: metallib path/fallback resolution, parallel dense router transforms,
// and model-aware warmup_verify pipeline selection.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "store/experts.hpp"
#include "store/memguard.hpp"

namespace ms {

// Execute fn(i) for i in [0, count) using a bounded worker pool when parallel is true and count > 1.
// max_threads <= 0 chooses min(count, clamp(hardware_concurrency, 1, 8)).
void parallel_for_bounded(size_t count, bool parallel, int max_threads, const std::function<void(size_t)>& fn);

// Result of resolving which Metal library artifact Device::Device() should load.
struct MetallibResolution {
  std::string path;             // primary path to load (.metallib or .metal)
  std::string fallback_source;  // optional .metal source path if binary .metallib load fails at runtime
  bool is_binary = false;       // true -> load via newLibraryWithURL; false -> compile via newLibraryWithSource
};

// Resolve the Metal library path honoring $MACSEEK_METALLIB, MACSEEK_PRECOMPILED_METALLIB, and file existence.
// file_exists defaults to a POSIX stat() check when null.
MetallibResolution resolve_metallib_path(const char* env_path, const std::string& default_metallib,
                                         const std::string& default_source, bool use_precompiled,
                                         const std::function<bool(const std::string&)>& file_exists = nullptr);

// Router BF16 / pred_w quantization helpers (byte-exact with the legacy single-threaded ds41.mm loops).
bool f32_all_bf16_exact(const uint32_t* src, size_t n_el);
bool router_layers_all_bf16_exact(const uint32_t* const* layer_srcs, int n_layers, size_t n_el,
                                  bool parallel = true, int max_threads = 0);

void f32_to_bf16_layer(const uint32_t* src, uint16_t* dst, size_t n_el);
void router_f32_to_bf16(const uint32_t* const* layer_srcs, uint16_t* dst_all, int n_layers, size_t n_el,
                        bool parallel = true, int max_threads = 0);
void bf16_to_f32_layer(const uint16_t* src, uint32_t* dst, size_t n_el);

// IEEE-754 binary32 -> binary16 bit conversion (ISO _Float16 when supported, bit-exact RNE fallback elsewhere).
uint16_t f32_to_f16_bits(float v);

// Quantize one [rows x cols] F32 or BF16 router matrix into Q4_0 (18 B / 32 elems) or Q8_0 (34 B / 32 elems) blocks.
void quantize_router_pred_layer(const float* src, uint8_t* dst, int rows, int cols, bool pred_q4);
void quantize_router_pred_layer_bf16(const uint16_t* src, uint8_t* dst, int rows, int cols, bool pred_q4);
void router_quantize_pred(const float* const* layer_srcs, uint8_t* dst_all, int n_layers, int rows, int cols,
                          bool pred_q4, bool parallel = true, int max_threads = 0);
void router_quantize_pred_mixed(const void* const* layer_srcs, const uint8_t* layer_is_bf16, uint8_t* dst_all,
                                int n_layers, int rows, int cols, bool pred_q4, bool parallel = true,
                                int max_threads = 0);
// Single-pass F32 router preparation: checks BF16 exactness, writes BF16 slices to bf16_dst_all (if non-null and
// still BF16-exact), and quantizes pred_w (Q4_0 or Q8_0) to pred_dst_all in one cache-resident pass per layer.
// Returns true iff all layers are BF16-exact (0-ULP byte-exact with the 3-pass sequence).
bool router_prepare_weights(const float* const* layer_srcs, uint16_t* bf16_dst_all, uint8_t* pred_dst_all,
                            int n_layers, int rows, int cols, bool pred_q4, bool parallel = true,
                            int max_threads = 0);

// Map a routed-expert GType to its Metal kernel suffix (e.g. GType::MXFP4 -> "mxfp4"), or nullptr if unsupported.
const char* routed_quant_kernel_name(GType t);

// Collect the deduplicated, deterministically ordered Metal pipeline names required by Model::warmup_verify(max_k)
// for the loaded model's ExpertLayout (derives routed quantization kernels from ExpertLayout without hardcoding).
std::vector<std::string> warmup_verify_pipelines(const ExpertLayout& layout, int max_k);

// ---- Async slot-guarded arena prefault helpers (pure C++, no Metal deps) ----

enum class ArenaPrefaultMode : uint8_t {
  Disabled = 0,
  SyncFull,
  SyncPrefixAsyncTail,
};

enum class PrefaultStopReason : uint8_t {
  None = 0,
  Completed,
  Cancelled,
  SwapGrew,
  LowAvailableMemory,
};

enum class SlotPrefaultState : uint8_t {
  Untouched = 0,
  Claimed,
  Touched,
};

struct ArenaPrefaultConfig {
  bool prefault = true;                        // MACSEEK_ARENA_PREFAULT
  bool async = false;                          // MACSEEK_ARENA_PREFAULT_ASYNC (default 0 = legacy sync full)
  bool wired = false;                          // true when mlock succeeded
  bool dry_io = false;                         // true in dry_io simulation
  uint64_t sync_budget_bytes = 512ull << 20;   // MACSEEK_ARENA_PREFAULT_SYNC_MB
  int min_slots_per_class = 12;                // safe per-class sync prefix slot floor
  int bg_threads = 2;                          // MACSEEK_ARENA_PREFAULT_THREADS (clamped to [1, 8])
  uint64_t headroom_bytes = 3ull << 30;        // MACSEEK_HEADROOM_GB
  uint64_t swap_slack_bytes = 0;               // 0 = halt on any swap growth
  int pressure_check_interval = 4;             // probe mem_status() every N completed slots per worker
};

struct ArenaPrefaultPlan {
  ArenaPrefaultMode mode = ArenaPrefaultMode::Disabled;
  std::vector<int> sync_slots_per_class;
  std::vector<int> async_slots_per_class;
  uint64_t sync_bytes = 0;
  uint64_t async_bytes = 0;
  size_t total_sync_slots = 0;
  size_t total_async_slots = 0;
  int bg_threads = 0;
};

struct ArenaPrefaultStats {
  size_t sync_slots_touched = 0;
  size_t async_slots_claimed = 0;
  size_t async_slots_completed = 0;
  size_t pressure_checks = 0;
  PrefaultStopReason stop_reason = PrefaultStopReason::None;
};

// Compute the per-class synchronous prefix and asynchronous tail slot counts.
ArenaPrefaultPlan plan_arena_prefault(const std::vector<ExpertClassInfo>& classes, const ArenaPrefaultConfig& cfg);

// Pure memory-pressure check between background prefault batches.
// Returns PrefaultStopReason::None if safe to continue, or SwapGrew / LowAvailableMemory to halt early.
PrefaultStopReason check_prefault_memory_pressure(const MemStatus& baseline, const MemStatus& current,
                                                  uint64_t headroom_bytes, uint64_t swap_slack_bytes = 0);

// Zero-touch every `page_bytes` page in [base, base + bytes). Checks cancel_flag every `cancel_check_pages` pages.
// Returns true if all pages were touched, false if cancelled early.
bool prefault_touch_pages(char* base, size_t bytes, size_t page_bytes, const std::atomic<bool>& cancel_flag,
                          size_t cancel_check_pages = 64);

// Thread-safe (under caller's mutex) slot-claim state machine for background arena prefaulting.
// Workers claim untouched free slots from the high-index end of free_lists[c] (index 0), zero-touch
// outside the mutex, and return slots to free_lists[c].back() so demand take_slot_locked prefers them.
class ArenaPrefaultScheduler {
 public:
  void init(const std::vector<ExpertClassInfo>& classes, const ArenaPrefaultPlan& plan);

  // Claim the next untouched free slot from the high-index end of free_lists[c]. Caller must hold cache mutex.
  bool claim_next_locked(std::vector<std::vector<int>>& free_lists, int& out_class, int& out_slot);

  // Return a previously claimed slot to free_lists[cls]. Caller must hold cache mutex.
  void release_slot_locked(std::vector<std::vector<int>>& free_lists, int cls, int slot, bool completed);

  // Evaluate memory pressure and halt further claims if pressure is detected. Caller must hold cache mutex.
  bool check_and_record_pressure_locked(const MemStatus& baseline, const MemStatus& current, uint64_t headroom_bytes,
                                        uint64_t swap_slack_bytes = 0);

  // Finalize stop_reason when a worker exits without an earlier terminal reason (cancelled, pressure, completion).
  // Does not mark Completed while another worker still owns an in-progress slot. Caller must hold cache mutex.
  void finalize_locked();

  void cancel() { cancelled_.store(true, std::memory_order_release); }
  bool is_cancelled() const { return cancelled_.load(std::memory_order_acquire); }
  const std::atomic<bool>& cancel_flag() const { return cancelled_; }

  size_t in_progress_locked() const { return in_progress_; }
  SlotPrefaultState slot_state_locked(int slot) const {
    return (slot >= 0 && (size_t)slot < slot_state_.size()) ? slot_state_[(size_t)slot] : SlotPrefaultState::Untouched;
  }
  ArenaPrefaultStats stats_locked() const { return stats_; }

 private:
  int n_classes_ = 0;
  int next_class_ = 0;
  std::vector<SlotPrefaultState> slot_state_;
  size_t remaining_untouched_ = 0;
  size_t in_progress_ = 0;
  bool halted_ = false;
  std::atomic<bool> cancelled_{false};
  ArenaPrefaultStats stats_;
};

// Portable background worker loop shared by ExpertCache and Linux CPU unit tests.
void run_arena_prefault_worker(
    ArenaPrefaultScheduler& sched, std::mutex& mu, std::condition_variable& cv,
    std::vector<std::vector<int>>& free_lists,
    const std::function<bool(int cls, int slot, const std::atomic<bool>& cancel_flag)>& touch_slot_fn,
    const MemStatus& baseline_mem, const std::function<MemStatus()>& mem_probe_fn, uint64_t headroom_bytes,
    uint64_t swap_slack_bytes = 0, int pressure_check_interval = 4);

}  // namespace ms
