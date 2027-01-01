#pragma once
// SSD-streamed MoE expert cache.
//
// Unit = one (layer, expert): 3 byte ranges (gate, up, down), expert e's matrix being the e-th contiguous slab
// (nbytes/n_experts) of each 3D *_exps tensor. Slots live in a page-aligned anonymous arena wrapped as no-copy shared
// MTLBuffers. Layers whose 3 matrices have the same aligned sizes form a SIZE CLASS (UD-IQ1_S: 3 classes:
// 3xIQ1_S 6.94 MB, 2xIQ1_S+IQ2_XXS 7.68 MB, 3xIQ2_XXS 9.16 MB); each class has its own slot pool, so no byte is
// wasted on padding small experts to the largest size. Inside a slot every matrix sits at (file offset mod 16 KiB)
// so 16 KiB-aligned reads land directly in place (no copy, no bounce).
//
// Concurrency model: one mutex for metadata (a few µs per ensure()), an IoPool of preads (F_NOCACHE) doing the I/O.
// A slot is never evicted while (a) it is loading, (b) a lease holds it (refcount; leases are released explicitly or
// by a command-buffer completion handler, i.e. after the GPU is done with it), or (c) it is pinned.
//
// GPU sync: every lease that has to wait for I/O gets a monotonically increasing ticket. io_event() (MTLSharedEvent)
// is signaled with the highest ticket whose lease AND all earlier leases are complete, so a command buffer can
// `encodeWaitForEvent:io_event value:lease.ticket` and be committed before the reads finish.
#include "core/metal.hpp"
#include "gguf/gguf.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ms {

class IoPool;
struct IoRequest;

struct ExpertClassInfo { uint64_t slot_bytes; uint64_t region[3]; int n_slots; std::vector<int> layers; };
struct ExpertMat { int fd = -1; uint64_t base = 0, stride = 0, file_size = 0; uint32_t len = 0; GType type = GType::F32; };
struct ExpertLayerLayout { ExpertMat mat[3]; };   // 0 = gate (w1), 1 = up (w3), 2 = down (w2)
struct ExpertLayout {
  int n_layers = 0, n_experts = 0;
  std::vector<ExpertLayerLayout> layers;
  static ExpertLayout from_gguf(const Gguf& g, bool nocache = true);
  uint64_t expert_bytes(int layer) const { auto& l = layers[layer]; return (uint64_t)l.mat[0].len + l.mat[1].len + l.mat[2].len; }

  // Build 16 KiB-aligned size classes (optionally coalesced within class_slack_pct %). Pure C++, no Metal deps.
  void build_classes(double class_slack_pct, std::vector<ExpertClassInfo>& classes, std::vector<int>& layer_class) const {
    static constexpr uint64_t kPage = 16384;
    auto rup = [](uint64_t x) { return (x + kPage - 1) / kPage * kPage; };
    classes.clear();
    const int NL = n_layers, NE = n_experts;
    if (NL <= 0 || NE <= 0 || (int)layers.size() < NL) {
      layer_class.clear();
      return;
    }
    std::vector<std::array<uint64_t, 3>> lreg(NL);
    std::vector<uint64_t> lslot(NL, 0);
    for (int l = 0; l < NL; l++) {
      for (int k = 0; k < 3; k++) {
        const ExpertMat& m = layers[l].mat[k];
        uint64_t r = 0;
        for (int e = 0; e < NE; e++) r = std::max(r, rup((m.base + (uint64_t)e * m.stride) % kPage + m.len));
        lreg[l][k] = r;
      }
      lslot[l] = lreg[l][0] + lreg[l][1] + lreg[l][2];
    }
    layer_class.assign(NL, 0);
    if (class_slack_pct <= 0.0) {
      std::map<std::vector<uint64_t>, int> cls_of;
      for (int l = 0; l < NL; l++) {
        std::vector<uint64_t> key = {lreg[l][0], lreg[l][1], lreg[l][2], (uint64_t)layers[l].mat[0].type,
                                     (uint64_t)layers[l].mat[1].type, (uint64_t)layers[l].mat[2].type};
        auto it = cls_of.find(key);
        if (it == cls_of.end()) {
          ExpertClassInfo ci; ci.region[0] = key[0]; ci.region[1] = key[1]; ci.region[2] = key[2];
          ci.slot_bytes = lslot[l]; ci.n_slots = 0;
          it = cls_of.emplace(key, (int)classes.size()).first;
          classes.push_back(ci);
        }
        layer_class[l] = it->second;
        classes[it->second].layers.push_back(l);
      }
    } else {
      std::vector<int> ord(NL);
      for (int l = 0; l < NL; l++) ord[l] = l;
      std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return lslot[a] < lslot[b]; });
      const double lim = 1.0 + class_slack_pct / 100.0;
      uint64_t bmin = 0;
      for (int l : ord) {
        if (classes.empty() || (double)lslot[l] > (double)bmin * lim) {
          ExpertClassInfo ci; ci.region[0] = lreg[l][0]; ci.region[1] = lreg[l][1]; ci.region[2] = lreg[l][2];
          ci.slot_bytes = lslot[l]; ci.n_slots = 0;
          classes.push_back(ci);
          bmin = lslot[l];
        }
        int c = (int)classes.size() - 1;
        ExpertClassInfo& ci = classes[c];
        for (int k = 0; k < 3; k++) ci.region[k] = std::max(ci.region[k], lreg[l][k]);
        ci.slot_bytes = ci.region[0] + ci.region[1] + ci.region[2];
        layer_class[l] = c;
        ci.layers.push_back(l);
      }
      for (auto& ci : classes) std::sort(ci.layers.begin(), ci.layers.end());
    }
  }

  // Exact byte size required for 100% expert residency under coalesced size classes.
  uint64_t coalesced_working_set_bytes(double class_slack_pct = 0.0) const {
    std::vector<ExpertClassInfo> classes;
    std::vector<int> layer_class;
    build_classes(class_slack_pct, classes, layer_class);
    uint64_t per_layer_bytes = 0;
    for (int c : layer_class) per_layer_bytes += classes[c].slot_bytes;
    return per_layer_bytes * (uint64_t)n_experts;
  }
};

// Equal-split arena partitioning across size classes when routing stats are absent.
// When allocate_remainder is true, distributes (arena_bytes % per_layer_bytes) across classes with
// remaining capacity (< n_experts * layers.size()) without exceeding arena_bytes or per-class caps.
inline void partition_arena_equal_split(std::vector<ExpertClassInfo>& classes, int n_experts,
                                        uint64_t arena_bytes, bool allocate_remainder = true) {
  if (classes.empty() || n_experts <= 0) {
    for (auto& c : classes) c.n_slots = 0;
    return;
  }
  uint64_t per_layer_bytes = 0;
  for (const auto& c : classes) per_layer_bytes += c.slot_bytes * (uint64_t)c.layers.size();
  if (per_layer_bytes == 0) {
    for (auto& c : classes) c.n_slots = 0;
    return;
  }
  const uint64_t spl = arena_bytes / per_layer_bytes;
  uint64_t used_bytes = 0;
  for (auto& c : classes) {
    const uint64_t cap = (uint64_t)n_experts * (uint64_t)c.layers.size();
    const uint64_t n = std::min<uint64_t>(spl * (uint64_t)c.layers.size(), cap);
    c.n_slots = (int)n;
    used_bytes += n * c.slot_bytes;
  }
  if (!allocate_remainder || used_bytes >= arena_bytes) return;
  uint64_t rem = arena_bytes - used_bytes;
  while (rem > 0) {
    int best = -1;
    int eligible = 0;
    for (int i = 0; i < (int)classes.size(); i++) {
      const auto& c = classes[i];
      const uint64_t cap = (uint64_t)n_experts * (uint64_t)c.layers.size();
      if (c.layers.empty() || c.slot_bytes == 0 || c.slot_bytes > rem || (uint64_t)c.n_slots >= cap) continue;
      eligible++;
      if (best < 0) {
        best = i;
      } else {
        const auto& b = classes[best];
        const uint64_t lhs = (uint64_t)c.n_slots * (uint64_t)b.layers.size();
        const uint64_t rhs = (uint64_t)b.n_slots * (uint64_t)c.layers.size();
        if (lhs < rhs || (lhs == rhs && c.layers.size() > b.layers.size())) best = i;
      }
    }
    if (best < 0) break;
    auto& c = classes[best];
    const uint64_t cap = (uint64_t)n_experts * (uint64_t)c.layers.size();
    const uint64_t add = (eligible == 1) ? std::min<uint64_t>(rem / c.slot_bytes, cap - (uint64_t)c.n_slots) : 1ull;
    c.n_slots += (int)add;
    rem -= add * c.slot_bytes;
  }
}

// Parse routing statistics file (nl lines of ne non-negative finite demand access counts). Pure C++, no Metal deps.
inline bool parse_routing_stats(const std::string& path, int nl, int ne, std::vector<double>& out) {
  if (nl <= 0 || ne <= 0 || (uint64_t)nl > (uint64_t)std::numeric_limits<int>::max() / (uint64_t)ne) {
    out.clear();
    return false;
  }
  std::ifstream in(path);
  if (!in) return false;
  std::vector<double> tmp((size_t)nl * (size_t)ne, 0.0);
  std::string line;
  int l = 0;
  while (std::getline(in, line) && l < nl) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ss(line);
    for (int e = 0; e < ne; e++) {
      double v = 0.0;
      if (!(ss >> v) || !std::isfinite(v) || v < 0.0) return false;
      tmp[(size_t)l * (size_t)ne + (size_t)e] = v;
    }
    l++;
  }
  if (l != nl) return false;
  out.swap(tmp);
  return true;
}

enum class PolicyKind { LRU, LFU, Static };
const char* policy_name(PolicyKind k);

// Pluggable eviction policy. All calls happen under the cache mutex. Keys are layer*n_experts+expert.
// The cache itself handles Empty slots, pinning and in-use protection; victim() only ranks candidates.
class EvictionPolicy {
 public:
  virtual ~EvictionPolicy() = default;
  virtual void init(const std::vector<int>& slot_class, int n_classes, int n_keys) = 0;
  virtual void on_insert(int slot, uint32_t key) = 0;   // slot now holds key (demand load or prefetch)
  virtual void on_access(int slot, uint32_t key) = 0;   // demand access (hit or miss)
  // prefetched (speculative) insert: policies may place it where it is evicted first until a demand access uses it
  virtual void on_insert_cold(int slot, uint32_t key) { on_insert(slot, key); }
  virtual void on_evict(int slot, uint32_t key) = 0;
  // optional per-layer access weight (e.g. stall-weighted LFU prioritizes layers with unhidden misses)
  virtual void set_layer_weight(int /*layer*/, double /*w*/) {}
  // optional bulk frequency weight update (e.g. token-weighted prefill routing counts)
  virtual void add_weight(uint32_t /*key*/, double /*w*/) {}
  // pick a victim of class cls with evictable(slot) == true; -1 if none
  virtual int victim(int cls, bool (*evictable)(const void* ctx, int slot), const void* ctx) = 0;
};
std::unique_ptr<EvictionPolicy> make_policy(PolicyKind k, double lfu_decay, uint64_t lfu_period, int lfu_sample = 64);

struct ExpertCacheOptions {
  size_t arena_bytes = 4ull << 30;  // production ~38-42 GiB (see recommend_arena_bytes); tests keep it small
  int io_threads = 8;               // measured: 8 = same 6-miss latency as 16 at half the CPU (339 vs 766 µs/miss)
  size_t read_chunk = 1 << 20;      // split each matrix read into chunks (0 = one pread per matrix)
  uint32_t align = 16384;           // round file ranges out to this (power of 2 <= 16384; 1 = exact byte ranges)
  PolicyKind policy = PolicyKind::LRU;
  std::string stats_path;           // routing statistics file (Static policy; also splits the arena across classes)
  double pin_fraction = 0.85;       // Static: fraction of each class pool pinned to the most frequent experts
  bool preload_pinned = true;       // Static: read the pinned set at construction
  double lfu_decay = 0.5;           // LFU: multiply all counts by this every lfu_period demand accesses (aging)
  uint64_t lfu_period = 1 << 14;
  int lfu_sample = 64;              // LFU: victim = least frequent of N random candidates (0 = exact full scan)
  int ring_slots = 0;               // bulk-stream staging slots (0 = stream() unavailable); 12-24 recommended
  size_t max_buffer_bytes = 0;      // 0 = min(device maxBufferLength, 8 GiB)
  bool dry_io = false;              // policy simulation: no reads, slots become ready immediately
  bool prefault = true;             // touch every arena page at startup (parallel): no zero-fill faults on the miss
                                    // path (~2 µs per 16 KiB page = ~1 ms per expert otherwise); env MACSEEK_ARENA_PREFAULT
  bool wire = false;                // mlock the arena at startup (implies prefault; never compressed/paged out);
                                    // env MACSEEK_ARENA_MLOCK=1. Recommended in production once sized by memguard
  double class_slack_pct = 0.0;     // coalesce size classes within this % of slot bytes (0 = exact per-type classes;
                                    // from_env default 9.0 collapses 1214's 8 fragmented classes into 3 balanced pools)
  bool pf_cold = false;             // prefetches enter at the eviction end (from_env default true: MACSEEK_PF_COLD)
  bool arena_remainder = true;      // distribute arena_bytes % per_layer_bytes across size classes (MACSEEK_ARENA_REMAINDER)
  std::shared_ptr<EvictionPolicy> custom_policy;   // overrides `policy` (Static pinning still uses stats_path)
  static ExpertCacheOptions from_env();   // MACSEEK_ARENA_GB, MACSEEK_IO_THREADS, MACSEEK_READ_CHUNK_KB,
                                          // MACSEEK_IO_ALIGN, MACSEEK_POLICY=lfu|lru|static, MACSEEK_ROUTING_STATS,
                                          // MACSEEK_RING_SLOTS, MACSEEK_CLASS_SLACK_PCT, MACSEEK_PF_COLD
};

struct ExpertView {
  Buffer mat[3];         // gate, up, down: bind mat[k].buf at mat[k].off (size = matrix bytes)
  uint64_t gpu[3] = {};  // GPU virtual addresses (gpuAddress + off) for argument-buffer / pointer-table kernels
  void* host[3] = {};
  GType type[3] = {};
  int slot = -1;
};

struct LayerStats {
  uint64_t hits = 0, misses = 0, inflight_hits = 0;   // inflight_hits: present but still loading (counted in hits)
  uint64_t prefetch_issued = 0, prefetch_used = 0, prefetch_wasted = 0, evictions = 0;
  uint64_t bytes_read = 0, streamed = 0, stream_bytes = 0;
  double stall_ms = 0;        // time CPU waits (ExpertLease::wait / stream wait_ready) blocked on I/O
  LayerStats& operator+=(const LayerStats& o);
  double hit_rate() const { return hits + misses ? (double)hits / (hits + misses) : 0; }
};

class ExpertCache;

// Result of ensure(): views in the order of the requested ids, holding a reference on each slot.
class ExpertLease {
 public:
  ExpertLease() = default;
  ExpertLease(ExpertLease&& o) noexcept { *this = std::move(o); }
  ExpertLease& operator=(ExpertLease&& o) noexcept;
  ExpertLease(const ExpertLease&) = delete; ExpertLease& operator=(const ExpertLease&) = delete;
  ~ExpertLease() { release(); }

  std::vector<ExpertView> views;
  int layer = -1;
  uint64_t ticket = 0;            // 0 = everything was already resident; else GPU waits io_event >= ticket
  bool ready() const;             // all slots loaded
  void wait_gu();                 // CPU: block until all slots' gate+up matrices (tag==0) are loaded
  void wait();                    // CPU: block until all slots loaded (adds to the layer's stall_ms)
  void release();                 // drop the slot references now (GPU must be done with them)
  void release_after(void* cmdbuf);   // drop when this id<MTLCommandBuffer> completes (addCompletedHandler)
  // GPU-side wait helper: [cmdbuf encodeWaitForEvent:io_event value:ticket] (no-op if ticket == 0)
  void encode_wait(void* cmdbuf) const;

 private:
  friend class ExpertCache;
  ExpertCache* cache_ = nullptr;
  std::vector<int> slots_;
};

// Bulk stream (prefill): every expert of one layer needed by a chunk. Cached experts are served from the cache
// (one lease), the misses are streamed in file order through a ring of `ring_slots` staging slots while the GPU
// consumes them. Protocol per ring item i (in order):  wait ready(i) -> use -> consumed(i).
//   CPU:  wait_ready(i) ... consumed(i)
//   GPU:  encode_wait_ready(cb, i) ... kernels ... encode_consumed(cb, i)   (between compute encoders)
// Values are contiguous, so waiting/signalling only the last item of a group of g items also works.
// Do not mix CPU consumed() and GPU encode_consumed() within one cache.
class ExpertStream {
 public:
  struct Item { int expert; ExpertView view; bool cached; uint64_t seq; };   // seq: ring sequence (cached: 0)
  ~ExpertStream();
  int layer() const { return layer_; }
  const std::vector<Item>& items() const { return items_; }   // cached items first, then ring items (file order)
  size_t n_cached() const { return n_cached_; }
  ExpertLease& cached() { return lease_; }                     // lease for the cached items
  void wait_ready(size_t i);                                   // CPU wait for item i (cached: lease.wait())
  void consumed(size_t i);                                     // CPU: ring slot of item i may be reused
  void encode_wait_ready(void* cmdbuf, size_t i) const;
  void encode_consumed(void* cmdbuf, size_t i) const;
 private:
  friend class ExpertCache;
  ExpertCache* cache_ = nullptr;
  int layer_ = -1;
  size_t n_cached_ = 0;
  std::vector<Item> items_;
  ExpertLease lease_;
};

class ExpertCache {
 public:
  ExpertCache(const ExpertLayout& layout, const ExpertCacheOptions& o = ExpertCacheOptions::from_env());
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete; ExpertCache& operator=(const ExpertCache&) = delete;

  // Demand: make experts resident (misses read at high priority, in parallel). Returns immediately; use
  // lease.wait() (CPU) or lease.ticket / encode_wait (GPU). Blocks only if every slot of a class is in use.
  // n_firm >= 0: only ids[0..n_firm-1] update LFU/access stats; ids[n_firm..n-1] are speculative drafts (cold on miss
  // until confirmed by commit_access) so rejected drafts do not pollute LFU.
  ExpertLease ensure(int layer, const int* ids, int n, int n_firm = -1);
  ExpertLease ensure(int layer, const std::vector<int>& ids) { return ensure(layer, ids.data(), (int)ids.size()); }
  void commit_access(int layer, const int* ids, int n);
  // Record token-weighted routing counts (e.g. during prefill) into access_ and LFU policy.
  void record_weights(int layer, const int* counts, int n_exp);
  // Prefetch: low-priority loads for absent experts (skipped if no evictable slot). Returns number issued.
  // If max_issue > 0, stops after issuing at most max_issue new SSD reads (already-resident experts don't count).
  int prefetch(int layer, const int* ids, int n, int max_issue = 0);
  // Cancel still-loading speculative prefetches for `layer` that were NOT used by demand ensure(). Returns count.
  int cancel_unused_prefetches(int layer);
  // Adjust eviction policy's per-layer access weight (stall-weighted LFU).
  void set_layer_weight(int layer, double w);
  // Pin: pinned slots are never evicted (pin loads absent experts at low priority). Returns slots pinned.
  int pin(int layer, const int* ids, int n);
  // Scan-resistant multi-chunk prefill: pin resident (Ready, unpinned) experts, most-accessed first, leaving at least
  // keep_unpinned slots per class for streaming. Returns slots pinned. unpin_resident() releases them all.
  int pin_resident(int keep_unpinned);
  // Same, scaled by layers in each class: leaves max(min_per_class, keep_per_layer * class.layers.size()) unpinned
  // so small/1-layer classes still pin hot experts instead of pinning 0.
  int pin_resident_per_layer(int keep_per_layer, int min_per_class = 32);
  // Balanced per-layer pinning: pin up to (class_slots - keep) / n_layers_in_class hottest resident slots of `layer`.
  int pin_layer_resident(int layer, int keep_per_layer, int min_per_class = 320);
  void unpin_resident();
  bool contains(int layer, int expert) const;       // present (ready or loading)
  void drain();                                     // wait until no load is in flight

  std::unique_ptr<ExpertStream> stream(int layer, const int* ids, int n);

  // stats
  LayerStats layer_stats(int layer) const;
  LayerStats total_stats() const;
  void reset_stats();
  std::string stats_report() const;                 // per-layer table + totals
  // routing statistics: demand access counts per (layer, expert); file = n_layers lines of n_experts counts
  bool write_routing_stats(const std::string& path) const;
  static bool read_routing_stats(const std::string& path, int n_layers, int n_experts, std::vector<double>& out);

  // geometry
  using ClassInfo = ExpertClassInfo;
  const std::vector<ClassInfo>& classes() const { return classes_; }
  int layer_class(int layer) const { return layer_class_[layer]; }
  int n_slots() const { return (int)slots_.size(); }
  int n_pinned() const;
  uint64_t arena_bytes() const { return arena_bytes_; }
  std::vector<Buffer> buffers() const;              // all arena + ring MTLBuffers (residency set)
  bool arena_resident() const { return resident_; } // true if queue-level MTLResidencySet holds arena buffers
  void* io_event() const;                           // id<MTLSharedEvent>
  const ExpertLayout& layout() const { return L_; }
  const ExpertCacheOptions& options() const { return o_; }
  std::string describe() const;

 private:
  friend class ExpertLease;
  friend class ExpertStream;
  struct Impl;
  enum State : uint8_t { Empty, Loading, Ready };
  struct Slot {
    int cls = 0; uint32_t key = ~0u; State state = Empty;
    int ref = 0; bool pinned = false, prefetched = false, used = false, res_pin = false, cancelled = false;
    char* host = nullptr; Buffer buf; uint64_t gpu = 0;   // slot base
    std::vector<uint64_t> waiters;                       // lease tickets waiting for this slot
    IoRequest* req = nullptr;                            // in-flight request (for promotion)
    std::shared_ptr<IoRequest> req_sp;                   // retains request for safe cancellation
    uint32_t data_off[3] = {};                           // matrix data offset within the slot
  };
  int take_slot_locked(int cls, bool block, std::unique_lock<std::mutex>& lk,
                       std::vector<std::shared_ptr<IoRequest>>* to_promote = nullptr, uint64_t batch_id = 0);
  void evict_locked(int s);
  void load_locked(int s, uint32_t key, int prio);
  void flush_submits(uint64_t batch_id = 0);   // submit requests queued by load_locked (call after dropping mu_)
  void on_loaded(int s, uint64_t bytes, int errors);
  ExpertView view_locked(int s) const;
  void release_slots(const std::vector<int>& slots);
  void complete_tickets_locked();
  void stream_feeder();
  uint32_t key(int layer, int e) const { return (uint32_t)((uint64_t)layer * (uint64_t)L_.n_experts + (uint64_t)e); }

  ExpertLayout L_;
  ExpertCacheOptions o_;
  std::vector<ClassInfo> classes_;
  std::vector<int> layer_class_;
  std::vector<Slot> slots_;
  std::unique_ptr<std::atomic<uint8_t>[]> slot_ready_;  // lock-free shadow of slots_[s].state == Ready
  std::unique_ptr<std::atomic<uint8_t>[]> slot_gu_ready_; // lock-free flag: gate+up (m=0,1) chunks loaded
  std::vector<int> map_;                  // key -> slot (-1)
  std::vector<std::vector<int>> free_;    // per class free (Empty) slots
  std::vector<std::vector<int>> inflight_pf_;  // per layer slots currently loading as prefetches
  std::vector<LayerStats> stats_;
  std::vector<double> access_;            // demand access counts per key (routing stats output)
  mutable std::mutex mu_;
  std::condition_variable cv_;            // slot became ready / released
  int inflight_ = 0;
  std::vector<std::shared_ptr<IoRequest>> to_submit_;   // built under mu_, submitted after unlock (one wake-up)
  uint64_t arena_bytes_ = 0;
  bool resident_ = false;
  std::unique_ptr<Impl> p_;
  std::unique_ptr<IoPool> pool_;
};

}  // namespace ms
