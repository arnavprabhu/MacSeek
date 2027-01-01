// Portable CPU unit tests for multimodal vision pipeline coordination (macseek_core):
//   1. Single-image inline fast path (zero worker thread overhead)
//   2. Producer-consumer overlap (CPU prepare i+1 runs concurrently with GPU consume i)
//   3. Bounded lookahead backpressure (lookahead_depth = 1 and 2 cap live buffers)
//   4. Pre-decode LRU cache hits (payload-hash + bytes-hash aliasing + LRU eviction)
//   5. Sequential per-request pixel budget enforcement (including cached image deduction)
//   6. Deterministic first-error reporting and clean worker cancellation
#include "model/vision_pipeline.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace ms::ds41;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                              \
    }                                                                            \
  } while (0)

namespace {

using Clock = std::chrono::steady_clock;
using Ms = std::chrono::milliseconds;

struct MockSpan {
  int id = 0;
  uint64_t source_pixels = 0;
};

struct MockPrepared {
  int index = -1;
  bool from_cache = false;
  uint64_t source_pixels = 0;
  std::shared_ptr<const MockSpan> cached;
};

void test_single_image_inline_fast_path() {
  const std::thread::id main_tid = std::this_thread::get_id();

  // Empty request: immediate true, callbacks not invoked.
  int calls = 0;
  std::string err;
  bool over = true;
  CHECK(run_vision_pipeline<int>(
      0, 1,
      [&](size_t, int&, std::string&, bool&) {
        calls++;
        return true;
      },
      [&](size_t, int&&, std::string&, bool&) {
        calls++;
        return true;
      },
      &err, &over));
  CHECK(calls == 0 && !over && err.empty());

  // Single image: must execute both stages inline on the caller's thread.
  std::thread::id prep_tid{};
  std::thread::id cons_tid{};
  int consumed_val = -1;
  CHECK(run_vision_pipeline<int>(
      1, 1,
      [&](size_t idx, int& out, std::string&, bool&) {
        CHECK(idx == 0);
        prep_tid = std::this_thread::get_id();
        out = 42;
        return true;
      },
      [&](size_t idx, int&& val, std::string&, bool&) {
        CHECK(idx == 0);
        cons_tid = std::this_thread::get_id();
        consumed_val = val;
        return true;
      },
      &err, &over));
  CHECK(prep_tid == main_tid && cons_tid == main_tid && consumed_val == 42 && !over);

  // Single-image error propagation (prepare error with over_budget=true).
  CHECK(!run_vision_pipeline<int>(
      1, 1,
      [&](size_t, int&, std::string& perr, bool& pover) {
        perr = "single over budget";
        pover = true;
        return false;
      },
      [&](size_t, int&&, std::string&, bool&) {
        CHECK(false);  // must not run
        return true;
      },
      &err, &over));
  CHECK(over && err == "single over budget");

  printf("test_vision_pipeline: single-image inline fast path OK\n");
}

void test_producer_consumer_overlap() {
  constexpr size_t kN = 6;
  constexpr int kStageMs = 25;

  std::atomic<int> consume_active{0};
  std::atomic<int> overlap_hits{0};
  std::vector<size_t> order;

  const auto t0 = Clock::now();
  std::string err;
  bool over = false;
  const bool ok = run_vision_pipeline<int>(
      kN, /*lookahead_depth=*/1,
      [&](size_t idx, int& out, std::string&, bool&) {
        if (consume_active.load(std::memory_order_acquire) > 0) {
          overlap_hits.fetch_add(1, std::memory_order_relaxed);
        }
        std::this_thread::sleep_for(Ms(kStageMs));
        if (consume_active.load(std::memory_order_acquire) > 0) {
          overlap_hits.fetch_add(1, std::memory_order_relaxed);
        }
        out = (int)(idx * 10 + 7);
        return true;
      },
      [&](size_t idx, int&& val, std::string&, bool&) {
        CHECK(val == (int)(idx * 10 + 7));
        order.push_back(idx);
        consume_active.fetch_add(1, std::memory_order_release);
        std::this_thread::sleep_for(Ms(kStageMs));
        consume_active.fetch_sub(1, std::memory_order_release);
        return true;
      },
      &err, &over);
  const auto elapsed_ms = std::chrono::duration_cast<Ms>(Clock::now() - t0).count();

  CHECK(ok && err.empty() && !over);
  CHECK(order.size() == kN);
  for (size_t i = 0; i < kN; ++i) CHECK(order[i] == i);
  // Serialized time would be kN * 2 * kStageMs = 300ms; overlapped is ~(kN + 1) * kStageMs = ~175ms.
  CHECK(overlap_hits.load() >= 3);
  CHECK(elapsed_ms < (int64_t)(kN * 2 * kStageMs) - 40);
  printf("test_vision_pipeline: producer-consumer overlap (%lld ms vs %d ms serial, %d overlap hits) OK\n",
         (long long)elapsed_ms, (int)(kN * 2 * kStageMs), overlap_hits.load());
}

void test_bounded_lookahead_backpressure(size_t lookahead_depth) {
  constexpr size_t kN = 8;
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool release_item0 = false;
  bool item0_in_consumer = false;

  std::atomic<size_t> prepared_count{0};
  std::atomic<size_t> live_buffers{0};
  std::atomic<size_t> max_live_buffers{0};
  std::vector<size_t> consumed_order;

  struct TrackedBuf {
    std::atomic<size_t>* live = nullptr;
    size_t idx = 0;
    TrackedBuf() = default;
    TrackedBuf(std::atomic<size_t>* l, std::atomic<size_t>* max_l, size_t i) : live(l), idx(i) {
      size_t cur = live->fetch_add(1, std::memory_order_acq_rel) + 1;
      size_t prev = max_l->load(std::memory_order_relaxed);
      while (cur > prev && !max_l->compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
    }
    TrackedBuf(const TrackedBuf&) = delete;
    TrackedBuf& operator=(const TrackedBuf&) = delete;
    TrackedBuf(TrackedBuf&& o) noexcept : live(o.live), idx(o.idx) { o.live = nullptr; }
    TrackedBuf& operator=(TrackedBuf&& o) noexcept {
      if (this != &o) {
        if (live) live->fetch_sub(1, std::memory_order_acq_rel);
        live = o.live;
        idx = o.idx;
        o.live = nullptr;
      }
      return *this;
    }
    ~TrackedBuf() {
      if (live) live->fetch_sub(1, std::memory_order_acq_rel);
    }
  };

  std::thread releaser([&] {
    {
      std::unique_lock<std::mutex> lk(gate_mu);
      gate_cv.wait(lk, [&] { return item0_in_consumer; });
    }
    // Give producer plenty of time to fill the bounded queue and hit backpressure.
    std::this_thread::sleep_for(Ms(40));
    CHECK(prepared_count.load(std::memory_order_acquire) == 1 + lookahead_depth);
    CHECK(live_buffers.load(std::memory_order_acquire) <= 1 + lookahead_depth);
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      release_item0 = true;
    }
    gate_cv.notify_one();
  });

  std::string err;
  bool over = false;
  const bool ok = run_vision_pipeline<TrackedBuf>(
      kN, lookahead_depth,
      [&](size_t idx, TrackedBuf& out, std::string&, bool&) {
        out = TrackedBuf(&live_buffers, &max_live_buffers, idx);
        prepared_count.fetch_add(1, std::memory_order_release);
        return true;
      },
      [&](size_t idx, TrackedBuf&& item, std::string&, bool&) {
        CHECK(item.idx == idx);
        if (idx == 0) {
          std::unique_lock<std::mutex> lk(gate_mu);
          item0_in_consumer = true;
          gate_cv.notify_one();
          gate_cv.wait(lk, [&] { return release_item0; });
        }
        consumed_order.push_back(idx);
        return true;
      },
      &err, &over);
  releaser.join();

  CHECK(ok && err.empty() && !over);
  CHECK(consumed_order.size() == kN);
  for (size_t i = 0; i < kN; ++i) CHECK(consumed_order[i] == i);
  CHECK(live_buffers.load() == 0);
  // At most 1 in consumer + lookahead_depth queued (plus 1 transiently being produced only after a pop).
  CHECK(max_live_buffers.load() <= lookahead_depth + 2);
  printf("test_vision_pipeline: bounded lookahead backpressure (depth=%zu, max_live=%zu) OK\n",
         lookahead_depth, max_live_buffers.load());
}

void test_pre_decode_cache_hits_and_eviction() {
  VisionSpanCache<MockSpan> cache(3);

  const std::string raw1 = "raw-png-bytes-1";
  const std::string b64_1a = "cmF3LXBuZy1ieXRlcy0x";
  const std::string b64_1b = "cmF3LXBuZy1ieXRlcy0x==";  // different payload string, same decoded bytes

  const VisionHashKey bk1 = make_vision_hash_key(raw1);
  const VisionHashKey pk1a = make_vision_hash_key(b64_1a);
  const VisionHashKey pk1b = make_vision_hash_key(b64_1b);

  CHECK(!cache.find_by_bytes(bk1));
  CHECK(!cache.find_by_payload(pk1a));

  auto sp1 = std::make_shared<MockSpan>(MockSpan{1, 10000});
  cache.insert(bk1, sp1, &pk1a);
  CHECK(cache.size() == 1);

  // Fast payload-hash hit skips base64 decode and header inspection.
  auto hit_p = cache.find_by_payload(pk1a);
  CHECK(hit_p && hit_p.span == sp1 && hit_p.byte_len == raw1.size());

  // Alternate payload formatting misses payload cache, hits byte cache, then registers alias.
  CHECK(!cache.find_by_payload(pk1b));
  auto hit_b = cache.find_by_bytes(bk1);
  CHECK(hit_b && hit_b.span == sp1 && hit_b.byte_len == raw1.size());
  cache.add_payload_alias(pk1b, bk1);
  auto hit_p2 = cache.find_by_payload(pk1b);
  CHECK(hit_p2 && hit_p2.span == sp1);

  // Insert 2 more items (total 3 == capacity), then touch item 1 via payload hit so item 2 becomes LRU.
  auto sp2 = std::make_shared<MockSpan>(MockSpan{2, 20000});
  auto sp3 = std::make_shared<MockSpan>(MockSpan{3, 30000});
  auto sp4 = std::make_shared<MockSpan>(MockSpan{4, 40000});
  const VisionHashKey bk2 = make_vision_hash_key("raw-2");
  const VisionHashKey pk2 = make_vision_hash_key("b64-2");
  const VisionHashKey bk3 = make_vision_hash_key("raw-3");
  const VisionHashKey pk3 = make_vision_hash_key("b64-3");
  const VisionHashKey bk4 = make_vision_hash_key("raw-4");
  const VisionHashKey pk4 = make_vision_hash_key("b64-4");

  cache.insert(bk2, sp2, &pk2);
  cache.insert(bk3, sp3, &pk3);
  CHECK(cache.find_by_payload(pk1a).span == sp1);  // promote sp1 to MRU; sp2 is now LRU

  cache.insert(bk4, sp4, &pk4);  // evicts sp2 and prunes pk2
  CHECK(cache.size() == 3);
  CHECK(!cache.find_by_bytes(bk2));
  CHECK(!cache.find_by_payload(pk2));
  CHECK(cache.find_by_payload(pk1a).span == sp1);
  CHECK(cache.find_by_payload(pk3).span == sp3);
  CHECK(cache.find_by_payload(pk4).span == sp4);

  printf("test_vision_pipeline: pre-decode cache hits and LRU eviction OK\n");
}

void test_pixel_budget_enforcement_and_cached_deduction() {
  // Unit test VisionPixelBudget directly (including post-decode adjustment).
  {
    VisionPixelBudget b(1000);
    std::string err;
    bool over = false;
    CHECK(b.reserve(400, &err, &over) && b.remaining() == 600 && !over);
    CHECK(b.adjust_after_decode(400, 500, &err, &over) && b.remaining() == 500 && !over);
    CHECK(!b.adjust_after_decode(0, 501, &err, &over) && over && !err.empty());
    err.clear();
    over = false;
    CHECK(!b.reserve(501, &err, &over) && over && err.find("1000 max pixels") != std::string::npos);
  }

  // End-to-end mock pipeline with cache hits + sequential budget reservation before decode.
  VisionSpanCache<MockSpan> cache(16);
  const std::string pA = "payload-A";
  const std::string pB = "payload-B";
  const std::string pC = "payload-C";
  const VisionHashKey pkA = make_vision_hash_key(pA);
  const VisionHashKey bkA = make_vision_hash_key("bytes-A");
  cache.insert(bkA, std::make_shared<MockSpan>(MockSpan{101, 40000}), &pkA);

  struct MockInput {
    std::string payload;
    uint64_t pixels;
  };

  // Request 1: [cached A (40k), uncached B (20k), cached A (40k)] with budget 100k -> succeeds, A skips header+decode!
  {
    const std::vector<MockInput> req = {{pA, 40000}, {pB, 20000}, {pA, 40000}};
    VisionPixelBudget budget(100000);
    std::atomic<int> header_calls{0};
    std::atomic<int> decode_calls{0};
    std::atomic<int> gpu_calls{0};

    std::string err;
    bool over = false;
    const bool ok = run_vision_pipeline<MockPrepared>(
        req.size(), 1,
        [&](size_t idx, MockPrepared& out, std::string& perr, bool& pover) {
          const VisionHashKey pk = make_vision_hash_key(req[idx].payload);
          if (auto hit = cache.find_by_payload(pk)) {
            if (!budget.reserve(hit.span->source_pixels, &perr, &pover)) return false;
            out.index = (int)idx;
            out.from_cache = true;
            out.source_pixels = hit.span->source_pixels;
            out.cached = hit.span;
            return true;
          }
          header_calls.fetch_add(1);
          if (!budget.reserve(req[idx].pixels, &perr, &pover)) return false;
          decode_calls.fetch_add(1);
          out.index = (int)idx;
          out.from_cache = false;
          out.source_pixels = req[idx].pixels;
          return true;
        },
        [&](size_t idx, MockPrepared&& item, std::string&, bool&) {
          CHECK(item.index == (int)idx);
          if (!item.from_cache) {
            gpu_calls.fetch_add(1);
            const VisionHashKey pk = make_vision_hash_key(req[idx].payload);
            const VisionHashKey bk = make_vision_hash_key("bytes-" + req[idx].payload);
            cache.insert(bk, std::make_shared<MockSpan>(MockSpan{(int)idx, item.source_pixels}), &pk);
          }
          return true;
        },
        &err, &over);
    CHECK(ok && err.empty() && !over);
    CHECK(budget.remaining() == 0);
    CHECK(header_calls.load() == 1);  // only B parsed header
    CHECK(decode_calls.load() == 1);  // only B decoded pixels
    CHECK(gpu_calls.load() == 1);     // only B ran GPU
  }

  // Request 2: [cached A (40k), cached A (40k), uncached C (30k), uncached C (10k)] with budget 90k:
  // Image 2 (30k) exceeds remaining 10k -> rejected BEFORE decoding C, and image 3 never even starts!
  {
    const std::vector<MockInput> req = {{pA, 40000}, {pA, 40000}, {pC, 30000}, {"payload-D", 10000}};
    VisionPixelBudget budget(90000);
    std::atomic<int> decode_calls{0};
    std::atomic<int> prepared_idx3{0};

    std::string err;
    bool over = false;
    const bool ok = run_vision_pipeline<MockPrepared>(
        req.size(), 1,
        [&](size_t idx, MockPrepared& out, std::string& perr, bool& pover) {
          if (idx == 3) prepared_idx3.fetch_add(1);
          const VisionHashKey pk = make_vision_hash_key(req[idx].payload);
          if (auto hit = cache.find_by_payload(pk)) {
            if (!budget.reserve(hit.span->source_pixels, &perr, &pover)) return false;
            out.index = (int)idx;
            out.from_cache = true;
            out.cached = hit.span;
            return true;
          }
          if (!budget.reserve(req[idx].pixels, &perr, &pover)) return false;
          decode_calls.fetch_add(1);
          out.index = (int)idx;
          return true;
        },
        [&](size_t, MockPrepared&&, std::string&, bool&) { return true; }, &err, &over);
    CHECK(!ok && over && err.find("90000 max pixels") != std::string::npos);
    CHECK(decode_calls.load() == 0);   // C was never decoded!
    CHECK(prepared_idx3.load() == 0);  // D never started!
  }

  printf("test_vision_pipeline: pixel budget enforcement & pre-decode cache deduction OK\n");
}

void test_deterministic_first_error_and_cancellation() {
  // Case A: Producer fails at index 2 of 6 -> consumer finishes 0, 1, reports index 2 error; index 3+ never start.
  {
    std::atomic<size_t> max_prepared{0};
    std::vector<size_t> consumed;
    std::string err;
    bool over = false;
    const bool ok = run_vision_pipeline<int>(
        6, 2,
        [&](size_t idx, int& out, std::string& perr, bool& pover) {
          max_prepared.store(idx, std::memory_order_relaxed);
          if (idx == 2) {
            perr = "producer error at 2";
            pover = false;
            return false;
          }
          out = (int)idx;
          return true;
        },
        [&](size_t idx, int&& val, std::string&, bool&) {
          CHECK(val == (int)idx);
          consumed.push_back(idx);
          std::this_thread::sleep_for(Ms(5));
          return true;
        },
        &err, &over);
    CHECK(!ok && !over && err == "producer error at 2");
    CHECK(consumed.size() == 2 && consumed[0] == 0 && consumed[1] == 1);
    CHECK(max_prepared.load() == 2);  // index 3 never started
  }

  // Case B: Consumer fails at index 1 while producer already failed at index 2 -> must report index 1's error!
  {
    std::mutex mu;
    std::condition_variable cv;
    bool prod_failed_at_2 = false;
    std::string err;
    bool over = false;
    const bool ok = run_vision_pipeline<int>(
        5, 2,
        [&](size_t idx, int& out, std::string& perr, bool& pover) {
          if (idx == 2) {
            {
              std::lock_guard<std::mutex> lk(mu);
              prod_failed_at_2 = true;
            }
            cv.notify_one();
            perr = "producer error at 2";
            pover = true;
            return false;
          }
          out = (int)idx;
          return true;
        },
        [&](size_t idx, int&&, std::string& cerr, bool& cover) {
          if (idx == 1) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return prod_failed_at_2; });
            cerr = "consumer error at 1";
            cover = false;
            return false;
          }
          return true;
        },
        &err, &over);
    CHECK(!ok && !over && err == "consumer error at 1");
  }

  // Case C: Repeated cancellation stress test (verifies clean worker join with no hangs/races).
  for (int iter = 0; iter < 20; ++iter) {
    std::string err;
    bool over = false;
    const bool ok = run_vision_pipeline<std::vector<float>>(
        12, 1,
        [&](size_t idx, std::vector<float>& out, std::string&, bool&) {
          out.assign(1024, (float)idx);
          return true;
        },
        [&](size_t idx, std::vector<float>&&, std::string& cerr, bool&) {
          if (idx == (size_t)(iter % 4)) {
            cerr = "cancel-iter-" + std::to_string(iter);
            return false;
          }
          return true;
        },
        &err, &over);
    CHECK(!ok && err == "cancel-iter-" + std::to_string(iter));
  }

  printf("test_vision_pipeline: deterministic first-error ordering & clean cancellation OK\n");
}

void test_producer_exception_safety() {
  // Case A: Producer throws std::bad_alloc on index 1 of 4 -> returns false cleanly without std::terminate().
  {
    std::atomic<size_t> max_prepared{0};
    std::vector<size_t> consumed;
    std::string err;
    bool over = true;
    const bool ok = run_vision_pipeline<int>(
        4, 2,
        [&](size_t idx, int& out, std::string&, bool&) {
          max_prepared.store(idx, std::memory_order_relaxed);
          if (idx == 1) throw std::bad_alloc();
          out = (int)idx;
          return true;
        },
        [&](size_t idx, int&& val, std::string&, bool&) {
          CHECK(val == (int)idx);
          consumed.push_back(idx);
          return true;
        },
        &err, &over);
    CHECK(!ok && !over && !err.empty());
    CHECK(consumed.size() == 1 && consumed[0] == 0);
    CHECK(max_prepared.load() == 1);
  }

  // Case B: Producer throws std::runtime_error on index 2 of 5 -> propagates error message cleanly.
  {
    std::atomic<size_t> max_prepared{0};
    std::vector<size_t> consumed;
    std::string err;
    bool over = true;
    const bool ok = run_vision_pipeline<int>(
        5, 2,
        [&](size_t idx, int& out, std::string&, bool&) {
          max_prepared.store(idx, std::memory_order_relaxed);
          if (idx == 2) throw std::runtime_error("producer boom");
          out = (int)idx;
          return true;
        },
        [&](size_t idx, int&& val, std::string&, bool&) {
          CHECK(val == (int)idx);
          consumed.push_back(idx);
          return true;
        },
        &err, &over);
    CHECK(!ok && !over && err.find("producer boom") != std::string::npos);
    CHECK(consumed.size() == 2 && consumed[0] == 0 && consumed[1] == 1);
    CHECK(max_prepared.load() == 2);
  }

  // Case C: Producer throws non-std::exception -> caught by catch(...) without terminating.
  {
    std::vector<size_t> consumed;
    std::string err;
    bool over = true;
    const bool ok = run_vision_pipeline<int>(
        3, 1,
        [&](size_t idx, int& out, std::string&, bool&) {
          if (idx == 1) throw 42;
          out = (int)idx;
          return true;
        },
        [&](size_t idx, int&& val, std::string&, bool&) {
          CHECK(val == (int)idx);
          consumed.push_back(idx);
          return true;
        },
        &err, &over);
    CHECK(!ok && !over && !err.empty());
    CHECK(consumed.size() == 1 && consumed[0] == 0);
  }

  printf("test_vision_pipeline: producer thread exception safety (bad_alloc, runtime_error, unknown) OK\n");
}

void test_hash128_bytes() {
  // 1. Empty and null inputs: safe against nullptr, deterministic, and VisionHashKey zero-hash contract.
  {
    const uint8_t dummy = 0x42;
    uint64_t lo_null = 0, hi_null = 0;
    uint64_t lo_empty = 0, hi_empty = 0;
    hash128_bytes(nullptr, 0, lo_null, hi_null);
    hash128_bytes(&dummy, 0, lo_empty, hi_empty);
    CHECK(lo_null == lo_empty && hi_null == hi_empty);
    CHECK(lo_null != hi_null);

    uint64_t lo_null_nonzero = 0, hi_null_nonzero = 0;
    hash128_bytes(nullptr, 32, lo_null_nonzero, hi_null_nonzero);
    CHECK(lo_null_nonzero != hi_null_nonzero);

    const VisionHashKey k_null = make_vision_hash_key(nullptr, 0);
    const VisionHashKey k_empty = make_vision_hash_key(&dummy, 0);
    const VisionHashKey k_null_len = make_vision_hash_key(nullptr, 16);
    CHECK(k_null.lo == 0 && k_null.hi == 0 && k_null.len == 0 && !k_null.valid());
    CHECK(k_empty.lo == 0 && k_empty.hi == 0 && k_empty.len == 0 && !k_empty.valid());
    CHECK(k_null_len.lo == 0 && k_null_len.hi == 0 && k_null_len.len == 16);
  }

  // 2. Determinism across repeated calls.
  {
    std::vector<uint8_t> buf(137);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
    uint64_t lo1 = 0, hi1 = 0, lo2 = 0, hi2 = 0;
    hash128_bytes(buf.data(), buf.size(), lo1, hi1);
    hash128_bytes(buf.data(), buf.size(), lo2, hi2);
    CHECK(lo1 == lo2 && hi1 == hi2 && lo1 != hi1);
  }

  // 3. Unaligned buffers (offsets 1..7) produce identical digests to aligned buffers.
  {
    const size_t lengths[] = {1, 7, 8, 15, 16, 24, 31, 32, 33, 63, 64, 95, 100};
    std::vector<uint8_t> storage(128, 0xAA);
    for (size_t len : lengths) {
      std::vector<uint8_t> payload(len);
      for (size_t i = 0; i < len; ++i) payload[i] = static_cast<uint8_t>((i * 37 + len) & 0xFFu);

      uint64_t ref_lo = 0, ref_hi = 0;
      std::memcpy(storage.data(), payload.data(), len);
      hash128_bytes(storage.data(), len, ref_lo, ref_hi);

      for (size_t off = 1; off < 8; ++off) {
        std::fill(storage.begin(), storage.end(), 0x55);
        std::memcpy(storage.data() + off, payload.data(), len);
        uint64_t lo = 0, hi = 0;
        hash128_bytes(storage.data() + off, len, lo, hi);
        CHECK(lo == ref_lo && hi == ref_hi);
      }
    }
  }

  // 4. Lengths 0..128 bytes: distinct digests for zero-filled and patterned prefixes.
  {
    std::vector<uint8_t> zeros(128, 0);
    std::vector<uint8_t> pattern(128);
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFFu);

    std::set<std::pair<uint64_t, uint64_t>> zero_digests;
    std::set<std::pair<uint64_t, uint64_t>> pat_digests;
    for (size_t len = 0; len <= 128; ++len) {
      uint64_t zlo = 0, zhi = 0;
      hash128_bytes(zeros.data(), len, zlo, zhi);
      CHECK(zlo != zhi);
      CHECK(zero_digests.insert({zlo, zhi}).second);

      uint64_t plo = 0, phi = 0;
      hash128_bytes(pattern.data(), len, plo, phi);
      CHECK(plo != phi);
      CHECK(pat_digests.insert({plo, phi}).second);
    }
  }

  // 5. Distinct out_lo and out_hi digests across boundary lengths (0, 1, 7, 8, 31, 32, 33, 64).
  {
    const size_t boundaries[] = {0, 1, 7, 8, 31, 32, 33, 64};
    std::vector<uint8_t> zeros(64, 0);
    std::set<uint64_t> seen_lo;
    std::set<uint64_t> seen_hi;
    for (size_t len : boundaries) {
      uint64_t lo = 0, hi = 0;
      hash128_bytes(zeros.data(), len, lo, hi);
      CHECK(lo != hi);
      CHECK(seen_lo.insert(lo).second);
      CHECK(seen_hi.insert(hi).second);
    }
  }

  // 6. Single-bit flips in every 8-byte lane and every tail byte change both out_lo and out_hi.
  {
    const size_t test_lens[] = {63, 64};
    for (size_t len : test_lens) {
      std::vector<uint8_t> buf(len);
      for (size_t i = 0; i < len; ++i) buf[i] = static_cast<uint8_t>((i * 53 + 11) & 0xFFu);

      uint64_t base_lo = 0, base_hi = 0;
      hash128_bytes(buf.data(), buf.size(), base_lo, base_hi);

      for (size_t pos = 0; pos < len; ++pos) {
        for (int bit = 0; bit < 8; ++bit) {
          buf[pos] ^= static_cast<uint8_t>(1u << bit);
          uint64_t lo = 0, hi = 0;
          hash128_bytes(buf.data(), buf.size(), lo, hi);
          CHECK(lo != base_lo && hi != base_hi);
          buf[pos] ^= static_cast<uint8_t>(1u << bit);
        }
      }
    }
  }

  printf("test_vision_pipeline: hash128_bytes wide-hash regression tests OK\n");
}

}  // namespace

int main() {
  test_hash128_bytes();
  test_single_image_inline_fast_path();
  test_producer_consumer_overlap();
  test_bounded_lookahead_backpressure(1);
  test_bounded_lookahead_backpressure(2);
  test_pre_decode_cache_hits_and_eviction();
  test_pixel_budget_enforcement_and_cached_deduction();
  test_deterministic_first_error_and_cancellation();
  test_producer_exception_safety();
  return 0;
}
