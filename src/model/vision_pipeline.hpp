#pragma once
// Portable CPU-side coordination primitives for multimodal vision preparation:
//   - 128-bit byte hashing (`hash128_bytes`) and `VisionHashKey`
//   - Sequential per-request pixel budget tracker (`VisionPixelBudget`)
//   - Thread-safe bounded LRU span cache with payload-hash aliasing (`VisionSpanCache<SpanT>`)
//   - Bounded two-stage producer-consumer pipeline (`run_vision_pipeline`) with single-image inline fast path
//
// No Metal or Objective-C++ dependencies; compiled into `macseek_core` and tested on Linux via CTest (`cpu` label).
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace ms::ds41 {

struct VisionHashKey {
  uint64_t lo = 0;
  uint64_t hi = 0;
  size_t len = 0;

  bool valid() const { return len > 0; }
  bool operator==(const VisionHashKey& o) const { return lo == o.lo && hi == o.hi && len == o.len; }
};

void hash128_bytes(const uint8_t* data, size_t len, uint64_t& out_lo, uint64_t& out_hi);

inline VisionHashKey make_vision_hash_key(const uint8_t* data, size_t len) {
  VisionHashKey k;
  k.len = len;
  if (data && len > 0) hash128_bytes(data, len, k.lo, k.hi);
  return k;
}

inline VisionHashKey make_vision_hash_key(std::string_view sv) {
  return make_vision_hash_key(reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
}

// Sequential per-request cumulative pixel budget tracker.
// Reserved in strict request index order (0..N-1) before decoding each image so lookahead
// never decodes an image that violates `max_request_pixels`.
class VisionPixelBudget {
 public:
  explicit VisionPixelBudget(uint64_t max_request_pixels)
      : max_pixels_(max_request_pixels), remaining_(max_request_pixels) {}

  uint64_t max_pixels() const { return max_pixels_; }
  uint64_t remaining() const { return remaining_; }

  bool can_fit(uint64_t pixels, std::string* err = nullptr, bool* over_budget = nullptr) const;
  bool reserve(uint64_t pixels, std::string* err = nullptr, bool* over_budget = nullptr);
  bool adjust_after_decode(uint64_t reserved_pixels, uint64_t decoded_pixels, std::string* err = nullptr,
                           bool* over_budget = nullptr);

 private:
  uint64_t max_pixels_ = 0;
  uint64_t remaining_ = 0;
};

// Thread-safe bounded LRU cache for encoded vision spans, supporting lookup by both:
//   - decoded compressed-image byte key (`find_by_bytes`)
//   - inline base64 payload key (`find_by_payload`), avoiding redundant base64 decode on repeated JSON blocks.
template <typename SpanT>
class VisionSpanCache {
 public:
  struct Hit {
    std::shared_ptr<const SpanT> span;
    size_t byte_len = 0;
    explicit operator bool() const { return span != nullptr; }
  };

  explicit VisionSpanCache(size_t capacity = 128) : capacity_(std::max<size_t>(1, capacity)) {}

  size_t capacity() const { return capacity_; }

  size_t size() const {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

  Hit find_by_bytes(const VisionHashKey& bytes_key) const {
    if (!bytes_key.valid()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].bytes_key == bytes_key) {
        Entry hit = std::move(entries_[i]);
        entries_.erase(entries_.begin() + (ptrdiff_t)i);
        entries_.push_back(hit);
        return Hit{hit.span, hit.bytes_key.len};
      }
    }
    return {};
  }

  Hit find_by_payload(const VisionHashKey& payload_key) const {
    if (!payload_key.valid()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t ai = 0; ai < aliases_.size(); ++ai) {
      if (aliases_[ai].payload_key == payload_key) {
        const VisionHashKey bkey = aliases_[ai].bytes_key;
        for (size_t i = 0; i < entries_.size(); ++i) {
          if (entries_[i].bytes_key == bkey) {
            Entry hit = std::move(entries_[i]);
            entries_.erase(entries_.begin() + (ptrdiff_t)i);
            entries_.push_back(hit);
            PayloadAlias al = aliases_[ai];
            aliases_.erase(aliases_.begin() + (ptrdiff_t)ai);
            aliases_.push_back(al);
            return Hit{hit.span, hit.bytes_key.len};
          }
        }
        // Referenced span was evicted; prune stale alias.
        aliases_.erase(aliases_.begin() + (ptrdiff_t)ai);
        return {};
      }
    }
    return {};
  }

  void add_payload_alias(const VisionHashKey& payload_key, const VisionHashKey& bytes_key) const {
    if (!payload_key.valid() || !bytes_key.valid()) return;
    std::lock_guard<std::mutex> lk(mu_);
    upsert_alias_locked(payload_key, bytes_key);
  }

  void insert(const VisionHashKey& bytes_key, std::shared_ptr<const SpanT> span,
              const VisionHashKey* payload_key = nullptr) const {
    if (!bytes_key.valid() || !span) return;
    std::lock_guard<std::mutex> lk(mu_);
    bool updated = false;
    for (size_t i = 0; i < entries_.size(); ++i) {
      if (entries_[i].bytes_key == bytes_key) {
        entries_.erase(entries_.begin() + (ptrdiff_t)i);
        entries_.push_back(Entry{bytes_key, std::move(span)});
        updated = true;
        break;
      }
    }
    if (!updated) {
      if (entries_.size() >= capacity_) {
        const VisionHashKey evicted = entries_.front().bytes_key;
        entries_.erase(entries_.begin());
        aliases_.erase(std::remove_if(aliases_.begin(), aliases_.end(),
                                      [&](const PayloadAlias& a) { return a.bytes_key == evicted; }),
                       aliases_.end());
      }
      entries_.push_back(Entry{bytes_key, std::move(span)});
    }
    if (payload_key && payload_key->valid()) {
      upsert_alias_locked(*payload_key, bytes_key);
    }
  }

  void clear() const {
    std::lock_guard<std::mutex> lk(mu_);
    entries_.clear();
    aliases_.clear();
  }

 private:
  struct Entry {
    VisionHashKey bytes_key;
    std::shared_ptr<const SpanT> span;
  };
  struct PayloadAlias {
    VisionHashKey payload_key;
    VisionHashKey bytes_key;
  };

  void upsert_alias_locked(const VisionHashKey& payload_key, const VisionHashKey& bytes_key) const {
    const size_t max_aliases = capacity_ * 2;
    for (size_t i = 0; i < aliases_.size(); ++i) {
      if (aliases_[i].payload_key == payload_key) {
        aliases_.erase(aliases_.begin() + (ptrdiff_t)i);
        aliases_.push_back(PayloadAlias{payload_key, bytes_key});
        return;
      }
    }
    if (aliases_.size() >= max_aliases) aliases_.erase(aliases_.begin());
    aliases_.push_back(PayloadAlias{payload_key, bytes_key});
  }

  size_t capacity_ = 128;
  mutable std::mutex mu_;
  mutable std::vector<Entry> entries_;
  mutable std::vector<PayloadAlias> aliases_;
};

// Bounded two-stage producer-consumer pipeline for multi-image vision preparation:
//   - Stage 1 (producer): `prepare_fn(size_t idx, PreparedT& out, std::string& err, bool& over_budget) -> bool`
//     Runs sequentially in strict index order 0..count-1.
//   - Stage 2 (consumer): `consume_fn(size_t idx, PreparedT&& item, std::string& err, bool& over_budget) -> bool`
//     Runs on the calling thread in strict index order 0..count-1.
//   - When `count <= 1`, executes inline on the calling thread with zero worker-thread overhead.
//   - When `count >= 2`, bounds queued lookahead items to `max(1, lookahead_depth)` so at most
//     `lookahead_depth + 1` prepared buffers are live simultaneously.
//   - On the first failing index (producer or consumer), cancels further lookahead, releases buffered items,
//     joins the worker thread cleanly, and reports that exact error and `over_budget` flag.
template <typename PreparedT, typename PrepareFn, typename ConsumeFn>
bool run_vision_pipeline(size_t count, size_t lookahead_depth, PrepareFn&& prepare_fn, ConsumeFn&& consume_fn,
                         std::string* err = nullptr, bool* over_budget = nullptr) {
  if (over_budget) *over_budget = false;
  if (count == 0) return true;

  // Single-image fast path: bypass worker thread overhead completely.
  if (count == 1) {
    PreparedT item{};
    std::string perr;
    bool pover = false;
    if (!prepare_fn(0, item, perr, pover)) {
      if (err) *err = std::move(perr);
      if (over_budget) *over_budget = pover;
      return false;
    }
    std::string cerr;
    bool cover = false;
    if (!consume_fn(0, std::move(item), cerr, cover)) {
      if (err) *err = std::move(cerr);
      if (over_budget) *over_budget = cover;
      return false;
    }
    return true;
  }

  const size_t max_queued = std::max<size_t>(1, lookahead_depth);

  struct Slot {
    size_t index = 0;
    bool ok = false;
    PreparedT value{};
    std::string err;
    const char* fallback_err = nullptr;
    bool over_budget = false;
  };

  std::mutex mu;
  std::condition_variable cv_space;
  std::condition_variable cv_item;
  std::deque<Slot> queue;
  bool cancelled = false;
  bool producer_done = false;

  std::thread producer([&] {
    for (size_t i = 0; i < count; ++i) {
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_space.wait(lk, [&] { return cancelled || queue.size() < max_queued; });
        if (cancelled) break;
      }

      Slot slot;
      slot.index = i;
      try {
        slot.ok = prepare_fn(i, slot.value, slot.err, slot.over_budget);
      } catch (const std::exception& e) {
        slot.ok = false;
        slot.over_budget = false;
        slot.fallback_err = "vision pipeline producer failed with exception";
        try {
          const char* what = e.what();
          slot.err = (what && *what) ? std::string("vision pipeline producer failed: ") + what
                                     : std::string(slot.fallback_err);
        } catch (...) {
          slot.err.clear();
        }
      } catch (...) {
        slot.ok = false;
        slot.over_budget = false;
        slot.fallback_err = "vision pipeline producer failed with unknown exception";
        try {
          slot.err = slot.fallback_err;
        } catch (...) {
          slot.err.clear();
        }
      }

      try {
        std::lock_guard<std::mutex> lk(mu);
        if (cancelled) break;
        const bool failed = !slot.ok;
        queue.push_back(std::move(slot));
        cv_item.notify_one();
        if (failed) {
          producer_done = true;
          break;
        }
      } catch (...) {
        break;
      }
    }
    {
      std::lock_guard<std::mutex> lk(mu);
      producer_done = true;
    }
    cv_item.notify_one();
  });

  // Always cancel and join the producer thread on any exit path (normal or exception).
  struct ProducerGuard {
    std::mutex& mu;
    std::condition_variable& cv_space;
    std::deque<Slot>& queue;
    bool& cancelled;
    std::thread& producer;
    ~ProducerGuard() {
      {
        std::lock_guard<std::mutex> lk(mu);
        cancelled = true;
        queue.clear();
      }
      cv_space.notify_one();
      if (producer.joinable()) producer.join();
    }
  } guard{mu, cv_space, queue, cancelled, producer};

  for (size_t expected = 0; expected < count; ++expected) {
    Slot slot;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv_item.wait(lk, [&] { return !queue.empty() || producer_done; });
      if (queue.empty()) {
        if (err && err->empty()) *err = "vision pipeline producer terminated unexpectedly";
        return false;
      }
      slot = std::move(queue.front());
      queue.pop_front();
      cv_space.notify_one();
    }

    if (!slot.ok) {
      if (err) {
        if (!slot.err.empty() || !slot.fallback_err) {
          *err = std::move(slot.err);
        } else {
          *err = slot.fallback_err;
        }
      }
      if (over_budget) *over_budget = slot.over_budget;
      return false;
    }

    std::string cerr;
    bool cover = false;
    if (!consume_fn(slot.index, std::move(slot.value), cerr, cover)) {
      if (err) *err = std::move(cerr);
      if (over_budget) *over_budget = cover;
      return false;
    }
  }

  return true;
}

}  // namespace ms::ds41
