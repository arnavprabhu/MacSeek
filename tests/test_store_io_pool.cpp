// Pure-CPU unit tests for ms::IoPool: single/batch submit (empty & non-empty), cancellation, promotion,
// queued_prefetch_requests, global & batch-scoped tag==0 priority scheduling, interleaved mixed-batch
// scan cutoff, mixed promote+submit shared batch_id two-phase wait_gu() ordering, on_chunk / scratch path,
// error accounting, multi-threaded integrity, and parallel multi-chunk single-request worker wake-up.
#include "store/experts.hpp"
#include "store/io_pool.hpp"
#include "store/prefetch_policy.hpp"

#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

using namespace ms;

namespace {

struct ScopedEnv {
  std::string name;
  bool had = false;
  std::string prev;

  ScopedEnv(const char* k, const char* val) : name(k) {
    if (const char* cur = getenv(k)) {
      had = true;
      prev = cur;
    }
    if (val) setenv(k, val, 1);
    else unsetenv(k);
  }

  ~ScopedEnv() {
    if (had) setenv(name.c_str(), prev.c_str(), 1);
    else unsetenv(name.c_str());
  }
};

struct TempFile {
  int fd = -1;
  std::vector<char> data;

  explicit TempFile(size_t size) : data(size) {
    for (size_t i = 0; i < size; i++) data[i] = (char)((i * 131 + 17) & 0xff);
    char tmpl[] = "/tmp/macseek_io_pool_test_XXXXXX";
    fd = mkstemp(tmpl);
    if (fd < 0) {
      perror("mkstemp");
      abort();
    }
    unlink(tmpl);  // hermetic cleanup even on abort
    size_t written = 0;
    while (written < size) {
      ssize_t w = pwrite(fd, data.data() + written, size - written, (off_t)written);
      if (w <= 0) {
        perror("pwrite");
        abort();
      }
      written += (size_t)w;
    }
  }

  ~TempFile() {
    if (fd >= 0) close(fd);
  }
};

struct Latch {
  std::mutex mu;
  std::condition_variable cv;
  int count;

  explicit Latch(int n) : count(n) {}

  void count_down() {
    std::lock_guard<std::mutex> lk(mu);
    if (--count <= 0) cv.notify_all();
  }

  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return count <= 0; });
  }

  bool wait_for_ms(int ms) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return count <= 0; });
  }
};

struct Gate {
  std::mutex mu;
  std::condition_variable cv;
  bool arrived = false;
  bool released = false;

  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu);
    arrived = true;
    cv.notify_all();
    cv.wait(lk, [&] { return released; });
  }

  void wait_arrived() {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return arrived; });
  }

  bool wait_released_for_ms(int ms) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return released; });
  }

  void release() {
    std::lock_guard<std::mutex> lk(mu);
    released = true;
    cv.notify_all();
  }

  IoRequestPtr make_blocker(int fd) {
    auto r = std::make_shared<IoRequest>();
    r->priority = 0;
    r->chunks.push_back({fd, 0, 64, nullptr, 0});
    r->on_chunk = [this](IoRequest&, size_t, const char*, long long) { arrive_and_wait(); };
    return r;
  }
};

struct DispatchEvent {
  int group;
  int req;
  uint32_t tag;
};

IoRequestPtr make_tagged_request(
    int fd, int group_id, int req_id, int n_gu, int n_down, int prio,
    std::vector<char>& dst, std::mutex& log_mu, std::vector<DispatchEvent>& log,
    std::atomic<int>& gu_done_count, Latch& latch) {
  constexpr uint32_t kChunk = 256;
  dst.assign((size_t)(n_gu + n_down) * kChunk, 0);
  auto r = std::make_shared<IoRequest>();
  r->priority = prio;
  for (int i = 0; i < n_gu; i++) {
    uint64_t off = (uint64_t)((group_id * 32 + req_id * 4 + i) * kChunk);
    r->chunks.push_back({fd, off, kChunk, dst.data() + (size_t)i * kChunk, 0u});
  }
  for (int i = 0; i < n_down; i++) {
    uint64_t off = (uint64_t)((group_id * 32 + req_id * 4 + n_gu + i) * kChunk);
    r->chunks.push_back({fd, off, kChunk, dst.data() + (size_t)(n_gu + i) * kChunk, 1u});
  }
  r->on_chunk = [group_id, req_id, &log_mu, &log](IoRequest& req, size_t ci, const char*, long long) {
    std::lock_guard<std::mutex> lk(log_mu);
    log.push_back({group_id, req_id, req.chunks[ci].tag});
  };
  r->on_gu_done = [&gu_done_count]() { gu_done_count.fetch_add(1, std::memory_order_relaxed); };
  r->on_done = [&latch](IoRequest&) { latch.count_down(); };
  return r;
}

bool test_empty_and_batch_submit(const TempFile& tf) {
  bool ok = true;
  IoPool pool(4);

  // 1. Single empty submit
  {
    auto req = std::make_shared<IoRequest>();
    std::atomic<int> gu_calls{0}, done_calls{0};
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) { done_calls++; };
    pool.submit(req);
    ok &= gu_calls.load() == 1;
    ok &= done_calls.load() == 1;
    ok &= req->bytes.load() == 0;
    ok &= req->errors.load() == 0;
  }

  // 2. All-empty batch submit (including re-entrant submit inside on_done to prove mu_ is not held)
  {
    std::atomic<int> gu_calls{0}, done_calls{0}, reentrant_done{0};
    std::vector<IoRequestPtr> batch;
    for (int i = 0; i < 3; i++) {
      auto req = std::make_shared<IoRequest>();
      req->priority = i % 2;
      req->on_gu_done = [&] { gu_calls++; };
      req->on_done = [&, i](IoRequest&) {
        done_calls++;
        if (i == 0) {
          auto nested = std::make_shared<IoRequest>();
          nested->on_done = [&](IoRequest&) { reentrant_done++; };
          pool.submit(nested);
        }
      };
      batch.push_back(std::move(req));
    }
    pool.submit(batch);
    ok &= batch.empty();
    ok &= gu_calls.load() == 3;
    ok &= done_calls.load() == 3;
    ok &= reentrant_done.load() == 1;
    ok &= pool.reads() == 0;
    ok &= pool.queued_prefetch_requests() == 0;
  }

  // 3. Mixed empty and non-empty batch submit
  {
    Latch latch(4);
    std::atomic<int> empty_gu{0}, empty_done{0};
    std::atomic<int> r1_gu{0}, r1_done{0};
    std::atomic<int> r2_gu{0}, r2_done{0};
    std::vector<char> buf1(1024), buf2(2048);

    auto e1 = std::make_shared<IoRequest>();
    e1->priority = 0;
    e1->on_gu_done = [&] { empty_gu++; };
    e1->on_done = [&](IoRequest&) { empty_done++; latch.count_down(); };

    auto r1 = std::make_shared<IoRequest>();
    r1->priority = 0;
    r1->chunks.push_back({tf.fd, 128, 512, buf1.data(), 0});
    r1->chunks.push_back({tf.fd, 640, 512, buf1.data() + 512, 1});
    r1->on_gu_done = [&] { r1_gu++; };
    r1->on_done = [&](IoRequest&) { r1_done++; latch.count_down(); };

    auto e2 = std::make_shared<IoRequest>();
    e2->priority = 1;
    e2->on_gu_done = [&] { empty_gu++; };
    e2->on_done = [&](IoRequest&) { empty_done++; latch.count_down(); };

    auto r2 = std::make_shared<IoRequest>();
    r2->priority = 1;
    r2->chunks.push_back({tf.fd, 4096, 2048, buf2.data(), 0});
    r2->on_gu_done = [&] { r2_gu++; };
    r2->on_done = [&](IoRequest&) { r2_done++; latch.count_down(); };

    std::vector<IoRequestPtr> batch = {e1, r1, e2, r2};
    pool.submit(batch);
    ok &= batch.empty();
    latch.wait();

    ok &= empty_gu.load() == 2 && empty_done.load() == 2;
    ok &= r1_gu.load() == 1 && r1_done.load() == 1;
    ok &= r2_gu.load() == 1 && r2_done.load() == 1;
    ok &= r1->bytes.load() == 1024 && r1->errors.load() == 0;
    ok &= r2->bytes.load() == 2048 && r2->errors.load() == 0;
    ok &= memcmp(buf1.data(), tf.data.data() + 128, 1024) == 0;
    ok &= memcmp(buf2.data(), tf.data.data() + 4096, 2048) == 0;
    ok &= pool.reads() == 3;
    ok &= pool.bytes() == 3072;
  }

  printf("empty_and_batch_submit: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_cancel_queued_and_inflight(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);

  // 1. Cancel a queued priority=1 request while a priority=0 demand request is running
  {
    Gate gate;
    Latch demand_latch(2);
    std::vector<char> b_buf(256), d_buf(256), pf_buf(512);
    std::atomic<int> pf_chunks{0}, pf_done{0};
    std::atomic<int> demand_done{0};

    auto blocker = std::make_shared<IoRequest>();
    blocker->priority = 0;
    blocker->chunks.push_back({tf.fd, 0, 256, b_buf.data(), 0});
    blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
    blocker->on_done = [&](IoRequest&) { demand_done++; demand_latch.count_down(); };
    pool.submit(blocker);
    gate.wait_arrived();

    auto pf = std::make_shared<IoRequest>();
    pf->priority = 1;
    pf->chunks.push_back({tf.fd, 512, 256, pf_buf.data(), 0});
    pf->chunks.push_back({tf.fd, 768, 256, pf_buf.data() + 256, 1});
    pf->on_chunk = [&](IoRequest&, size_t, const char*, long long) { pf_chunks++; };
    pf->on_done = [&](IoRequest&) { pf_done++; };
    pool.submit(pf);

    auto demand = std::make_shared<IoRequest>();
    demand->priority = 0;
    demand->chunks.push_back({tf.fd, 1024, 256, d_buf.data(), 0});
    demand->on_done = [&](IoRequest&) { demand_done++; demand_latch.count_down(); };
    pool.submit(demand);

    ok &= pool.queued_prefetch_requests() == 1;
    pool.cancel(pf.get());
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= pf->cancelled.load();
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 0;
    ok &= pf->bytes.load() == 0;

    gate.release();
    demand_latch.wait();
    ok &= demand_done.load() == 2;
    ok &= memcmp(b_buf.data(), tf.data.data(), 256) == 0;
    ok &= memcmp(d_buf.data(), tf.data.data() + 1024, 256) == 0;
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 0;
  }

  // 2. Cancel a partially in-flight priority=1 request while a priority=0 demand request is also queued
  {
    Gate gate;
    Latch done_latch(2);
    std::vector<char> pf_buf(768), d_buf(256);
    std::atomic<int> pf_chunks{0}, pf_done{0};
    std::atomic<int> demand_done{0};

    auto pf = std::make_shared<IoRequest>();
    pf->priority = 1;
    pf->chunks.push_back({tf.fd, 0, 256, pf_buf.data(), 0});
    pf->chunks.push_back({tf.fd, 256, 256, pf_buf.data() + 256, 0});
    pf->chunks.push_back({tf.fd, 512, 256, pf_buf.data() + 512, 1});
    pf->on_chunk = [&](IoRequest&, size_t idx, const char*, long long) {
      pf_chunks++;
      if (idx == 0) gate.arrive_and_wait();
    };
    pf->on_done = [&](IoRequest&) { pf_done++; done_latch.count_down(); };
    pool.submit(pf);
    gate.wait_arrived();

    // Chunk 0 is in-flight; chunks 1 and 2 remain queued in q_[1].
    ok &= pool.queued_prefetch_requests() == 1;

    auto demand = std::make_shared<IoRequest>();
    demand->priority = 0;
    demand->chunks.push_back({tf.fd, 2048, 256, d_buf.data(), 0});
    demand->on_done = [&](IoRequest&) { demand_done++; done_latch.count_down(); };
    pool.submit(demand);

    pool.cancel(pf.get());
    ok &= pool.queued_prefetch_requests() == 0;
    // Chunk 0 has not finished yet, so on_done must not have fired yet.
    ok &= pf_done.load() == 0;

    gate.release();
    done_latch.wait();
    ok &= pf_done.load() == 1;
    ok &= pf_chunks.load() == 1;
    ok &= pf->bytes.load() == 256;
    ok &= memcmp(pf_buf.data(), tf.data.data(), 256) == 0;
    ok &= demand_done.load() == 1;
    ok &= demand->bytes.load() == 256;
    ok &= memcmp(d_buf.data(), tf.data.data() + 2048, 256) == 0;
  }

  printf("cancel_queued_and_inflight: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_promote_and_queued_prefetch(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);
  Gate gate;
  Latch latch(3);
  std::vector<char> b_buf(128), buf1(128), buf2(128);

  std::mutex order_mu;
  std::vector<int> done_order;

  auto blocker = std::make_shared<IoRequest>();
  blocker->priority = 0;
  blocker->chunks.push_back({tf.fd, 0, 128, b_buf.data(), 0});
  blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
  blocker->on_done = [&](IoRequest&) { latch.count_down(); };
  pool.submit(blocker);
  gate.wait_arrived();

  auto pf1 = std::make_shared<IoRequest>();
  pf1->priority = 1;
  pf1->chunks.push_back({tf.fd, 128, 128, buf1.data(), 0});
  pf1->on_done = [&](IoRequest&) {
    { std::lock_guard<std::mutex> lk(order_mu); done_order.push_back(1); }
    latch.count_down();
  };

  auto pf2 = std::make_shared<IoRequest>();
  pf2->priority = 1;
  pf2->chunks.push_back({tf.fd, 256, 128, buf2.data(), 0});
  pf2->on_done = [&](IoRequest&) {
    { std::lock_guard<std::mutex> lk(order_mu); done_order.push_back(2); }
    latch.count_down();
  };

  std::vector<IoRequestPtr> batch = {pf1, pf2};
  pool.submit(batch);
  ok &= pool.queued_prefetch_requests() == 2;

  // Promote pf2 from q_[1] to q_[0]; calling promote_and_submit again should be a no-op.
  std::vector<IoRequestPtr> to_promote = {pf2}, to_submit;
  pool.promote_and_submit(to_promote, to_submit);
  ok &= pool.queued_prefetch_requests() == 1;
  ok &= pf2->priority == 0;
  to_promote = {pf2};
  pool.promote_and_submit(to_promote, to_submit);
  ok &= pool.queued_prefetch_requests() == 1;

  gate.release();
  latch.wait();

  ok &= pool.queued_prefetch_requests() == 0;
  ok &= done_order.size() == 2 && done_order[0] == 2 && done_order[1] == 1;
  ok &= memcmp(buf1.data(), tf.data.data() + 128, 128) == 0;
  ok &= memcmp(buf2.data(), tf.data.data() + 256, 128) == 0;

  printf("promote_and_queued_prefetch: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_global_tag0_priority(const TempFile& tf) {
  bool ok = true;
  IoPool pool(1);
  Gate gate;
  Latch latch(3);
  std::vector<char> b_buf(128), a_buf(384), c_buf(256);

  std::mutex log_mu;
  std::vector<std::string> events;
  auto record = [&](std::string ev) {
    std::lock_guard<std::mutex> lk(log_mu);
    events.push_back(std::move(ev));
  };

  auto blocker = std::make_shared<IoRequest>();
  blocker->priority = 0;
  blocker->chunks.push_back({tf.fd, 0, 128, b_buf.data(), 0});
  blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
  blocker->on_done = [&](IoRequest&) { latch.count_down(); };
  pool.submit(blocker);
  gate.wait_arrived();

  std::atomic<int> a_gu{0}, b_gu{0};

  auto reqA = std::make_shared<IoRequest>();
  reqA->priority = 0;
  reqA->chunks.push_back({tf.fd, 128, 128, a_buf.data(), 0});
  reqA->chunks.push_back({tf.fd, 256, 128, a_buf.data() + 128, 0});
  reqA->chunks.push_back({tf.fd, 384, 128, a_buf.data() + 256, 1});
  reqA->on_chunk = [&](IoRequest&, size_t i, const char*, long long) {
    record("A:" + std::to_string(i));
  };
  reqA->on_gu_done = [&] {
    a_gu++;
    record("A:gu_done");
  };
  reqA->on_done = [&](IoRequest&) { latch.count_down(); };

  auto reqB = std::make_shared<IoRequest>();
  reqB->priority = 0;
  reqB->chunks.push_back({tf.fd, 512, 128, c_buf.data(), 0});
  reqB->chunks.push_back({tf.fd, 640, 128, c_buf.data() + 128, 1});
  reqB->on_chunk = [&](IoRequest&, size_t i, const char*, long long) {
    record("B:" + std::to_string(i));
  };
  reqB->on_gu_done = [&] {
    b_gu++;
    record("B:gu_done");
  };
  reqB->on_done = [&](IoRequest&) { latch.count_down(); };

  std::vector<IoRequestPtr> batch = {reqA, reqB};
  pool.submit(batch);
  gate.release();
  latch.wait();

  const std::vector<std::string> expected = {
      "A:0", "A:1", "A:gu_done", "B:0", "B:gu_done", "A:2", "B:1",
  };
  ok &= a_gu.load() == 1 && b_gu.load() == 1;
  ok &= events == expected;
  ok &= memcmp(a_buf.data(), tf.data.data() + 128, 384) == 0;
  ok &= memcmp(c_buf.data(), tf.data.data() + 512, 256) == 0;

  printf("global_tag0_priority: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_scratch_on_chunk_and_errors(const TempFile& tf) {
  bool ok = true;
  IoPool pool(2, 64 << 10);

  // 1. dst == nullptr scratch path + on_chunk inspection
  {
    Latch latch(1);
    std::vector<char> captured;
    long long got_bytes = -1;
    bool non_null_data = false;

    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({tf.fd, 1000, 1500, nullptr, 0});
    req->on_chunk = [&](IoRequest&, size_t i, const char* data, long long got) {
      if (i == 0) {
        non_null_data = (data != nullptr);
        got_bytes = got;
        if (data && got > 0) captured.assign(data, data + got);
      }
    };
    req->on_done = [&](IoRequest&) { latch.count_down(); };
    pool.submit(req);
    latch.wait();

    ok &= non_null_data;
    ok &= got_bytes == 1500;
    ok &= req->bytes.load() == 1500;
    ok &= req->errors.load() == 0;
    ok &= captured.size() == 1500 && memcmp(captured.data(), tf.data.data() + 1000, 1500) == 0;
  }

  // 2. Invalid and closed file descriptors -> errors accounting
  {
    char tmpl[] = "/tmp/macseek_io_pool_closed_XXXXXX";
    int closed_fd = mkstemp(tmpl);
    if (closed_fd < 0) {
      perror("mkstemp");
      return false;
    }
    unlink(tmpl);
    close(closed_fd);

    Latch latch(1);
    std::vector<char> buf(128);
    std::atomic<int> chunk_calls{0}, neg_got{0}, done_calls{0};

    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({-1, 0, 64, buf.data(), 0});
    req->chunks.push_back({closed_fd, 0, 64, nullptr, 1});
    req->on_chunk = [&](IoRequest&, size_t, const char*, long long got) {
      chunk_calls++;
      if (got < 0) neg_got++;
    };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      latch.count_down();
    };
    pool.submit(req);
    latch.wait();

    ok &= chunk_calls.load() == 2;
    ok &= neg_got.load() == 2;
    ok &= done_calls.load() == 1;
    ok &= req->errors.load() == 2;
    ok &= req->bytes.load() == 0;
  }

  printf("scratch_on_chunk_and_errors: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// MACSEEK_IOPOOL_BATCH_SCOPE=1 finishes all Group 0 tag==1 chunks before popping Group 1 tag==0 chunks.
bool test_batch_scoped_two_groups(const TempFile& tf) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", "1");
  IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_arrived();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(4);
  std::vector<char> bufs[4];

  std::vector<IoRequestPtr> g0, g1;
  g0.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 0, bufs[0], log_mu, log, gu_done, latch));
  g0.push_back(make_tagged_request(tf.fd, 0, 1, 2, 2, 0, bufs[1], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 1, 2, 2, 0, bufs[3], log_mu, log, gu_done, latch));
  auto g0_r0 = g0[0], g0_r1 = g0[1], g1_r0 = g1[0], g1_r1 = g1[1];

  pool.submit(g0);
  pool.submit(g1);
  ok &= g0_r0->batch_id != 0 && g0_r0->batch_id == g0_r1->batch_id;
  ok &= g1_r0->batch_id != 0 && g1_r0->batch_id == g1_r1->batch_id;
  ok &= g0_r0->batch_id != g1_r0->batch_id;

  gate.release();
  latch.wait();

  ok &= log.size() == 16;
  ok &= gu_done.load() == 4;

  int last_g0_tag0 = -1, first_g0_tag1 = 1000, last_g0_tag1 = -1;
  int first_g1_tag0 = 1000, last_g1_tag0 = -1, first_g1_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    const auto& e = log[i];
    if (e.group == 0 && e.tag == 0) last_g0_tag0 = i;
    if (e.group == 0 && e.tag == 1) { if (first_g0_tag1 == 1000) first_g0_tag1 = i; last_g0_tag1 = i; }
    if (e.group == 1 && e.tag == 0) { if (first_g1_tag0 == 1000) first_g1_tag0 = i; last_g1_tag0 = i; }
    if (e.group == 1 && e.tag == 1) { if (first_g1_tag1 == 1000) first_g1_tag1 = i; }
  }
  ok &= last_g0_tag0 < first_g0_tag1;
  ok &= last_g0_tag1 < first_g1_tag0;
  ok &= last_g1_tag0 < first_g1_tag1;

  printf("batch_scoped_two_groups(1): %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// Interleaved queues A0(batch A), B0(batch B), A1(batch A): under MACSEEK_IOPOOL_BATCH_SCOPE=1, scanning for a
// tag==0 chunk must stop at the first foreign batch_id (B0) rather than skipping past it to A1 in batch A;
// under the default 0, legacy global lookahead pulls both B0 and A1 tag==0 chunks ahead of A0 tag==1 chunks.
bool test_interleaved_mixed_batch_scan(const TempFile& tf, bool scoped) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", scoped ? "1" : nullptr);
  IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_arrived();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(3);
  std::vector<char> bufs[3];

  auto a0 = make_tagged_request(tf.fd, 0, 0, 1, 1, 0, bufs[0], log_mu, log, gu_done, latch);
  auto b0 = make_tagged_request(tf.fd, 1, 0, 1, 1, 0, bufs[1], log_mu, log, gu_done, latch);
  auto a1 = make_tagged_request(tf.fd, 2, 0, 1, 1, 0, bufs[2], log_mu, log, gu_done, latch);

  const uint64_t bid_a = pool.next_batch_id();
  const uint64_t bid_b = pool.next_batch_id();
  std::vector<IoRequestPtr> only_a0 = {a0};
  std::vector<IoRequestPtr> only_b0 = {b0};
  std::vector<IoRequestPtr> only_a1 = {a1};
  pool.submit(only_a0, bid_a);
  pool.submit(only_b0, bid_b);
  pool.submit(only_a1, bid_a);
  ok &= a0->batch_id == bid_a && a1->batch_id == bid_a;
  ok &= b0->batch_id == bid_b && bid_a != bid_b;

  gate.release();
  latch.wait();

  ok &= log.size() == 6;
  ok &= gu_done.load() == 3;
  ok &= memcmp(bufs[0].data(), tf.data.data(), 2 * 256) == 0;
  ok &= memcmp(bufs[1].data(), tf.data.data() + (uint64_t)(1 * 32 + 0 * 4) * 256, 2 * 256) == 0;
  ok &= memcmp(bufs[2].data(), tf.data.data() + (uint64_t)(2 * 32 + 0 * 4) * 256, 2 * 256) == 0;

  std::vector<DispatchEvent> expected;
  if (scoped) {
    expected = {{0, 0, 0}, {0, 0, 1}, {1, 0, 0}, {1, 0, 1}, {2, 0, 0}, {2, 0, 1}};
  } else {
    expected = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 0, 1}, {1, 0, 1}, {2, 0, 1}};
  }
  bool order_ok = log.size() == expected.size();
  for (size_t i = 0; order_ok && i < expected.size(); i++) {
    order_ok &= log[i].group == expected[i].group;
    order_ok &= log[i].req == expected[i].req;
    order_ok &= log[i].tag == expected[i].tag;
  }
  ok &= order_ok;

  printf("interleaved_mixed_batch_scan(%s): %s\n", scoped ? "1" : "default", ok ? "ok" : "FAIL");
  return ok;
}

// Single 6-request decode batch still completes all tag==0 chunks before any tag==1 chunk.
bool test_single_decode_batch_gu_parity(const TempFile& tf) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", "1");
  IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_arrived();

  constexpr int kExperts = 6;
  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(kExperts);
  std::vector<char> bufs[kExperts];
  std::vector<IoRequestPtr> batch;
  for (int i = 0; i < kExperts; i++) {
    batch.push_back(make_tagged_request(tf.fd, 0, i, 2, 2, 0, bufs[i], log_mu, log, gu_done, latch));
  }
  pool.submit(batch);

  gate.release();
  latch.wait();

  ok &= log.size() == (size_t)(kExperts * 4);
  ok &= gu_done.load() == kExperts;

  int last_tag0 = -1, first_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].tag == 0) last_tag0 = i;
    else if (first_tag1 == 1000) first_tag1 = i;
  }
  ok &= last_tag0 == kExperts * 2 - 1 && first_tag1 == kExperts * 2;

  printf("single_decode_batch_gu_parity: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// Two ungrouped promote_and_submit() calls (default batch_id=0) on requests from one q_[1] batch receive distinct batch_ids.
bool test_promoted_prefetch_distinct_batch_ids(const TempFile& tf) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", "1");
  IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_arrived();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(2);
  std::vector<char> bufs[2];

  std::vector<IoRequestPtr> pf;
  pf.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 1, bufs[0], log_mu, log, gu_done, latch));
  pf.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 1, bufs[1], log_mu, log, gu_done, latch));
  auto r0 = pf[0], r1 = pf[1];

  pool.submit(pf);
  const uint64_t pf_bid0 = r0->batch_id;
  const uint64_t pf_bid1 = r1->batch_id;
  ok &= pf_bid0 != 0 && pf_bid0 == pf_bid1;

  std::vector<IoRequestPtr> to_promote = {r0}, to_submit;
  pool.promote_and_submit(to_promote, to_submit);
  to_promote = {r1};
  pool.promote_and_submit(to_promote, to_submit);
  ok &= r0->batch_id != pf_bid0 && r1->batch_id != pf_bid1;
  ok &= r0->batch_id != r1->batch_id;

  gate.release();
  latch.wait();

  ok &= log.size() == 8;
  int last_r0_tag1 = -1, first_r1_tag0 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].group == 0 && log[i].tag == 1) last_r0_tag1 = i;
    if (log[i].group == 1 && log[i].tag == 0 && first_r1_tag0 == 1000) first_r1_tag0 = i;
  }
  ok &= last_r0_tag1 < first_r1_tag0;

  printf("promoted_prefetch_distinct_batch_ids: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// Regression test: mixing promoted prefetches and newly submitted misses for the same ensure() call must share
// ONE batch_id under MACSEEK_IOPOOL_BATCH_SCOPE=1 so two-phase wait_gu() dispatches all tag==0 across both
// promoted and newly submitted requests before any tag==1, while still isolating subsequent demand batches.
bool test_mixed_promote_and_submit_shared_batch(const TempFile& tf) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", "1");

  // 1. Atomic promote_and_submit() path (used by ExpertCache::ensure())
  {
    IoPool pool(1);
    Gate gate;
    pool.submit(gate.make_blocker(tf.fd));
    gate.wait_arrived();

    std::mutex log_mu;
    std::vector<DispatchEvent> log;
    std::atomic<int> gu_done{0};
    Latch latch(6);
    std::vector<char> bufs[6];

    // Queue 2 prefetches in q_[1]
    auto pf0 = make_tagged_request(tf.fd, 0, 0, 2, 2, 1, bufs[0], log_mu, log, gu_done, latch);
    auto pf1 = make_tagged_request(tf.fd, 0, 1, 2, 2, 1, bufs[1], log_mu, log, gu_done, latch);
    std::vector<IoRequestPtr> pf_batch = {pf0, pf1};
    pool.submit(pf_batch);
    const uint64_t orig_pf_bid = pf0->batch_id;
    ok &= orig_pf_bid != 0 && pf1->batch_id == orig_pf_bid;
    ok &= pool.queued_prefetch_requests() == 2;

    // Group 0 ensure(): promote pf0 + pf1 (plus duplicate pf0) and submit new misses miss0 + miss1 (plus empty req)
    auto miss0 = make_tagged_request(tf.fd, 0, 2, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch);
    auto miss1 = make_tagged_request(tf.fd, 0, 3, 2, 2, 0, bufs[3], log_mu, log, gu_done, latch);
    std::atomic<int> empty_gu{0}, empty_done{0};
    auto empty_req = std::make_shared<IoRequest>();
    empty_req->on_gu_done = [&] { empty_gu++; };
    empty_req->on_done = [&](IoRequest&) { empty_done++; };

    const uint64_t g0_bid = pool.next_batch_id();
    std::vector<IoRequestPtr> to_promote = {pf0, pf1, pf0};
    std::vector<IoRequestPtr> to_submit = {empty_req, miss0, miss1};
    pool.promote_and_submit(to_promote, to_submit, g0_bid);

    ok &= to_promote.empty() && to_submit.empty();
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= empty_gu.load() == 1 && empty_done.load() == 1 && empty_req->batch_id == 0;
    ok &= pf0->batch_id == g0_bid && pf1->batch_id == g0_bid && miss0->batch_id == g0_bid && miss1->batch_id == g0_bid;
    ok &= g0_bid != orig_pf_bid;

    // Group 1 ensure(): separate demand batch queued behind Group 0
    auto g1_r0 = make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[4], log_mu, log, gu_done, latch);
    auto g1_r1 = make_tagged_request(tf.fd, 1, 1, 2, 2, 0, bufs[5], log_mu, log, gu_done, latch);
    std::vector<IoRequestPtr> g1_batch = {g1_r0, g1_r1};
    pool.submit(g1_batch);
    ok &= g1_r0->batch_id != 0 && g1_r0->batch_id == g1_r1->batch_id && g1_r0->batch_id != g0_bid;

    gate.release();
    latch.wait();

    ok &= log.size() == 24;
    ok &= gu_done.load() == 6;

    int last_g0_tag0 = -1, first_g0_tag1 = 1000, last_g0_tag1 = -1;
    int first_g1_tag0 = 1000, last_g1_tag0 = -1, first_g1_tag1 = 1000;
    for (int i = 0; i < (int)log.size(); i++) {
      const auto& e = log[i];
      if (e.group == 0 && e.tag == 0) last_g0_tag0 = i;
      if (e.group == 0 && e.tag == 1) { if (first_g0_tag1 == 1000) first_g0_tag1 = i; last_g0_tag1 = i; }
      if (e.group == 1 && e.tag == 0) { if (first_g1_tag0 == 1000) first_g1_tag0 = i; last_g1_tag0 = i; }
      if (e.group == 1 && e.tag == 1) { if (first_g1_tag1 == 1000) first_g1_tag1 = i; }
    }
    // All 8 tag==0 chunks across promoted pf0/pf1 AND newly submitted miss0/miss1 run before any Group 0 tag==1.
    ok &= last_g0_tag0 == 7 && first_g0_tag1 == 8;
    // All Group 0 tag==1 chunks finish before Group 1 tag==0 begins (no cross-lease starvation).
    ok &= last_g0_tag1 == 15 && first_g1_tag0 == 16;
    // Within Group 1, all tag==0 finish before tag==1.
    ok &= last_g1_tag0 == 19 && first_g1_tag1 == 20;
  }

  // 2. Explicit shared batch_id via next_batch_id() + promote_and_submit({pf}, {}, bid) + submit(rs, bid)
  {
    IoPool pool(1);
    Gate gate;
    pool.submit(gate.make_blocker(tf.fd));
    gate.wait_arrived();

    std::mutex log_mu;
    std::vector<DispatchEvent> log;
    std::atomic<int> gu_done{0};
    Latch latch(3);
    std::vector<char> bufs[3];

    auto pf = make_tagged_request(tf.fd, 0, 0, 2, 2, 1, bufs[0], log_mu, log, gu_done, latch);
    pool.submit(pf);

    const uint64_t bid = pool.next_batch_id();
    std::vector<IoRequestPtr> to_promote = {pf}, to_submit;
    pool.promote_and_submit(to_promote, to_submit, bid);
    auto miss = make_tagged_request(tf.fd, 0, 1, 2, 2, 0, bufs[1], log_mu, log, gu_done, latch);
    std::vector<IoRequestPtr> misses = {miss};
    pool.submit(misses, bid);

    auto g1 = make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch);
    pool.submit(g1);

    ok &= pf->batch_id == bid && miss->batch_id == bid && g1->batch_id != bid;

    gate.release();
    latch.wait();

    ok &= log.size() == 12;
    ok &= gu_done.load() == 3;

    int last_g0_tag0 = -1, first_g0_tag1 = 1000, last_g0_tag1 = -1, first_g1_tag0 = 1000;
    for (int i = 0; i < (int)log.size(); i++) {
      const auto& e = log[i];
      if (e.group == 0 && e.tag == 0) last_g0_tag0 = i;
      if (e.group == 0 && e.tag == 1) { if (first_g0_tag1 == 1000) first_g0_tag1 = i; last_g0_tag1 = i; }
      if (e.group == 1 && e.tag == 0 && first_g1_tag0 == 1000) first_g1_tag0 = i;
    }
    ok &= last_g0_tag0 == 3 && first_g0_tag1 == 4;
    ok &= last_g0_tag1 == 7 && first_g1_tag0 == 8;
  }

  printf("mixed_promote_and_submit_shared_batch: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// MACSEEK_IOPOOL_BATCH_SCOPE=0 (and unset default) preserves legacy cross-batch global tag==0 lookahead.
bool test_legacy_global_scan(const TempFile& tf, bool unset_env) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", unset_env ? nullptr : "0");
  IoPool pool(1);

  Gate gate;
  pool.submit(gate.make_blocker(tf.fd));
  gate.wait_arrived();

  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(4);
  std::vector<char> bufs[4];

  std::vector<IoRequestPtr> g0, g1;
  g0.push_back(make_tagged_request(tf.fd, 0, 0, 2, 2, 0, bufs[0], log_mu, log, gu_done, latch));
  g0.push_back(make_tagged_request(tf.fd, 0, 1, 2, 2, 0, bufs[1], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 0, 2, 2, 0, bufs[2], log_mu, log, gu_done, latch));
  g1.push_back(make_tagged_request(tf.fd, 1, 1, 2, 2, 0, bufs[3], log_mu, log, gu_done, latch));

  pool.submit(g0);
  pool.submit(g1);

  gate.release();
  latch.wait();

  ok &= log.size() == 16;
  int last_g1_tag0 = -1, first_g0_tag1 = 1000;
  for (int i = 0; i < (int)log.size(); i++) {
    if (log[i].group == 1 && log[i].tag == 0) last_g1_tag0 = i;
    if (log[i].group == 0 && log[i].tag == 1 && first_g0_tag1 == 1000) first_g0_tag1 = i;
  }
  ok &= last_g1_tag0 < first_g0_tag1;

  printf("legacy_global_scan(%s): %s\n", unset_env ? "unset" : "0", ok ? "ok" : "FAIL");
  return ok;
}

// Multi-threaded concurrent batch reads preserve exact bytes and callbacks under batch scoping.
bool test_multithreaded_batch_scoped_integrity(const TempFile& tf) {
  bool ok = true;
  ScopedEnv env("MACSEEK_IOPOOL_BATCH_SCOPE", "1");
  IoPool pool(4);

  constexpr int kBatches = 4;
  constexpr int kReqsPerBatch = 4;
  constexpr int kTotal = kBatches * kReqsPerBatch;
  std::mutex log_mu;
  std::vector<DispatchEvent> log;
  std::atomic<int> gu_done{0};
  Latch latch(kTotal);
  std::vector<char> bufs[kTotal];
  std::vector<IoRequestPtr> all_reqs;

  for (int b = 0; b < kBatches; b++) {
    std::vector<IoRequestPtr> batch;
    for (int i = 0; i < kReqsPerBatch; i++) {
      int idx = b * kReqsPerBatch + i;
      auto r = make_tagged_request(tf.fd, b % 2, i, 2, 2, 0, bufs[idx], log_mu, log, gu_done, latch);
      all_reqs.push_back(r);
      batch.push_back(std::move(r));
    }
    pool.submit(batch);
  }
  latch.wait();

  ok &= gu_done.load() == kTotal;
  for (int idx = 0; idx < kTotal; idx++) {
    const auto& r = all_reqs[idx];
    ok &= r->errors.load() == 0;
    for (size_t ci = 0; ci < r->chunks.size(); ci++) {
      const auto& c = r->chunks[ci];
      ok &= memcmp(c.dst, tf.data.data() + c.off, c.len) == 0;
    }
  }

  printf("multithreaded_batch_scoped_integrity: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_multi_chunk_single_request_wakeup(const TempFile& tf) {
  bool ok = true;
  constexpr int kWorkers = 8;
  constexpr uint32_t kChunkLen = 256;
  IoPool pool(kWorkers);

  // 1. Deterministic warm-up barrier so every worker thread has entered run() before the test request.
  {
    std::vector<char> warm_buf((size_t)kWorkers * kChunkLen, 0);
    Latch warm_arrived(kWorkers);
    Gate warm_gate;
    Latch warm_done(1);

    auto warm = std::make_shared<IoRequest>();
    for (int i = 0; i < kWorkers; i++) {
      warm->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, warm_buf.data() + (size_t)i * kChunkLen, 0});
    }
    warm->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
      warm_arrived.count_down();
      warm_gate.wait_released_for_ms(5000);
    };
    warm->on_done = [&](IoRequest&) { warm_done.count_down(); };

    pool.submit(warm);
    ok &= warm_arrived.wait_for_ms(5000);
    warm_gate.release();
    ok &= warm_done.wait_for_ms(5000);
  }

  // 2. Single-request multi-chunk submit (n == kWorkers) wakes all workers concurrently.
  {
    std::vector<char> out((size_t)kWorkers * kChunkLen, 0);
    Latch arrived(kWorkers);
    Gate release_gate;
    Latch done_latch(1);
    std::atomic<int> in_flight{0}, max_concurrent{0}, gu_calls{0}, done_calls{0};
    std::atomic<bool> timed_out{false};

    auto req = std::make_shared<IoRequest>();
    for (int i = 0; i < kWorkers; i++) {
      uint32_t tag = (i < kWorkers / 2) ? 0u : 1u;
      req->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, out.data() + (size_t)i * kChunkLen, tag});
    }
    req->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
      int cur = in_flight.fetch_add(1) + 1;
      int prev = max_concurrent.load();
      while (cur > prev && !max_concurrent.compare_exchange_weak(prev, cur)) {}
      arrived.count_down();
      if (!release_gate.wait_released_for_ms(5000)) timed_out.store(true);
      in_flight.fetch_sub(1);
    };
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_latch.count_down();
    };

    pool.submit(req);
    const bool all_arrived = arrived.wait_for_ms(5000);
    release_gate.release();
    const bool completed = done_latch.wait_for_ms(5000);

    ok &= all_arrived && completed && !timed_out.load();
    ok &= max_concurrent.load() == kWorkers;
    ok &= gu_calls.load() == 1 && done_calls.load() == 1;
    ok &= req->bytes.load() == (uint64_t)kWorkers * kChunkLen && req->errors.load() == 0;
    ok &= memcmp(out.data(), tf.data.data(), (size_t)kWorkers * kChunkLen) == 0;
  }

  // 3. Larger multi-chunk single request (n == 32) verifies on_chunk / on_gu_done / on_done ordering and data.
  {
    constexpr int kChunks = 32;
    constexpr int kGuChunks = kChunks / 2;
    std::vector<char> out((size_t)kChunks * kChunkLen, 0);
    std::vector<std::atomic<int>> seen(kChunks);
    for (int i = 0; i < kChunks; i++) seen[i].store(0);
    Latch done_latch(1);
    std::atomic<int> gu_chunks_done{0}, all_chunks_done{0}, gu_calls{0}, done_calls{0};
    std::atomic<bool> gu_saw_all{false}, done_saw_all{false};

    auto req = std::make_shared<IoRequest>();
    for (int i = 0; i < kChunks; i++) {
      uint32_t tag = (i < kGuChunks) ? 0u : 1u;
      req->chunks.push_back({tf.fd, (uint64_t)i * kChunkLen, kChunkLen, out.data() + (size_t)i * kChunkLen, tag});
    }
    req->on_chunk = [&](IoRequest& r, size_t idx, const char* data, long long got) {
      if (idx < (size_t)kChunks && got == kChunkLen && data == out.data() + idx * kChunkLen) {
        seen[idx].fetch_add(1);
      }
      if (r.chunks[idx].tag == 0) gu_chunks_done.fetch_add(1, std::memory_order_acq_rel);
      all_chunks_done.fetch_add(1, std::memory_order_acq_rel);
    };
    req->on_gu_done = [&] {
      gu_calls++;
      gu_saw_all.store(gu_chunks_done.load(std::memory_order_acquire) == kGuChunks);
    };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_saw_all.store(all_chunks_done.load(std::memory_order_acquire) == kChunks);
      done_latch.count_down();
    };

    pool.submit(req);
    ok &= done_latch.wait_for_ms(5000);
    ok &= gu_calls.load() == 1 && gu_saw_all.load();
    ok &= done_calls.load() == 1 && done_saw_all.load();
    ok &= req->bytes.load() == (uint64_t)kChunks * kChunkLen && req->errors.load() == 0;
    for (int i = 0; i < kChunks; i++) ok &= seen[i].load() == 1;
    ok &= memcmp(out.data(), tf.data.data(), (size_t)kChunks * kChunkLen) == 0;
  }

  // 4. Single-chunk (n == 1) with tag == 1 must not invoke on_gu_done.
  {
    std::vector<char> out(kChunkLen, 0);
    Latch done_latch(1);
    std::atomic<int> gu_calls{0}, done_calls{0};
    auto req = std::make_shared<IoRequest>();
    req->chunks.push_back({tf.fd, 512, kChunkLen, out.data(), 1});
    req->on_gu_done = [&] { gu_calls++; };
    req->on_done = [&](IoRequest&) {
      done_calls++;
      done_latch.count_down();
    };
    pool.submit(req);
    ok &= done_latch.wait_for_ms(5000);
    ok &= gu_calls.load() == 0 && done_calls.load() == 1;
    ok &= memcmp(out.data(), tf.data.data() + 512, kChunkLen) == 0;
  }

  printf("multi_chunk_single_request_wakeup: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

// Reproduces 2 active 4-chunk prefetch requests occupying 8 workers: queued_prefetch_requests() drops to 0
// once all chunks are handed out, while inflight_prefetch_requests() stays 2 so prefetch_admit_limit(2, 2, 2) == 0.
// Also verifies promote and cancel edge cases (queued, partially in-flight, active all-chunks-dispatched, duplicate calls).
bool test_inflight_prefetch_tracking(const TempFile& tf) {
  bool ok = true;
  constexpr int kWorkers = 8;
  constexpr int kChunksPerReq = 4;
  constexpr uint32_t kChunkLen = 256;
  IoPool pool(kWorkers);

  // 1. 2 active 4-chunk prefetch requests occupying all 8 workers
  {
    std::vector<char> buf0((size_t)kChunksPerReq * kChunkLen, 0);
    std::vector<char> buf1((size_t)kChunksPerReq * kChunkLen, 0);
    Latch arrived(kWorkers);
    Gate release_gate;
    Latch done_latch(2);

    auto make_pf = [&](std::vector<char>& buf, uint64_t base_off) {
      auto r = std::make_shared<IoRequest>();
      r->priority = 1;
      for (int i = 0; i < kChunksPerReq; i++) {
        r->chunks.push_back({tf.fd, base_off + (uint64_t)i * kChunkLen, kChunkLen,
                             buf.data() + (size_t)i * kChunkLen, (uint32_t)(i < 2 ? 0 : 1)});
      }
      r->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
        arrived.count_down();
        release_gate.wait_released_for_ms(5000);
      };
      r->on_done = [&](IoRequest&) { done_latch.count_down(); };
      return r;
    };

    auto pf0 = make_pf(buf0, 0);
    auto pf1 = make_pf(buf1, 4096);
    std::vector<IoRequestPtr> batch = {pf0, pf1};
    pool.submit(batch);

    ok &= arrived.wait_for_ms(5000);
    // All 8 chunks are actively running on the 8 workers -> q_[1] is empty, but 2 prefetches are in-flight!
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= pool.inflight_prefetch_requests() == 2;
    ok &= prefetch_admit_limit(2, (int)pool.inflight_prefetch_requests(), 2) == 0;

    release_gate.release();
    ok &= done_latch.wait_for_ms(5000);
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= pool.inflight_prefetch_requests() == 0;
    ok &= memcmp(buf0.data(), tf.data.data(), buf0.size()) == 0;
    ok &= memcmp(buf1.data(), tf.data.data() + 4096, buf1.size()) == 0;
  }

  // 2. Promote & cancel on active (all-chunks-dispatched) prefetch requests: exact decrement, no underflow
  {
    std::vector<char> buf0((size_t)kChunksPerReq * kChunkLen, 0);
    std::vector<char> buf1((size_t)kChunksPerReq * kChunkLen, 0);
    Latch arrived(kWorkers);
    Gate release_gate;
    Latch done_latch(2);

    auto make_pf = [&](std::vector<char>& buf, uint64_t base_off) {
      auto r = std::make_shared<IoRequest>();
      r->priority = 1;
      for (int i = 0; i < kChunksPerReq; i++) {
        r->chunks.push_back({tf.fd, base_off + (uint64_t)i * kChunkLen, kChunkLen,
                             buf.data() + (size_t)i * kChunkLen, 0});
      }
      r->on_chunk = [&](IoRequest&, size_t, const char*, long long) {
        arrived.count_down();
        release_gate.wait_released_for_ms(5000);
      };
      r->on_done = [&](IoRequest&) { done_latch.count_down(); };
      return r;
    };

    auto pf0 = make_pf(buf0, 0);
    auto pf1 = make_pf(buf1, 4096);
    std::vector<IoRequestPtr> batch = {pf0, pf1};
    pool.submit(batch);

    ok &= arrived.wait_for_ms(5000);
    ok &= pool.queued_prefetch_requests() == 0;
    ok &= pool.inflight_prefetch_requests() == 2;

    auto promote_one = [&](const IoRequestPtr& r) {
      std::vector<IoRequestPtr> to_promote = {r}, to_submit;
      pool.promote_and_submit(to_promote, to_submit);
    };

    // Promote active pf0 (no longer in q_[1]) -> decrements inflight_pf_ once; repeat promote is a no-op.
    promote_one(pf0);
    ok &= pf0->priority == 0;
    ok &= pool.inflight_prefetch_requests() == 1;
    promote_one(pf0);
    ok &= pool.inflight_prefetch_requests() == 1;

    // Cancel active pf1 while its chunks are still running -> stays 1 until workers finish, then 0 (no underflow).
    pool.cancel(pf1.get());
    ok &= pf1->cancelled.load();
    ok &= pool.inflight_prefetch_requests() == 1;
    pool.cancel(pf1.get());  // duplicate cancel must not underflow
    ok &= pool.inflight_prefetch_requests() == 1;

    // Promoting a cancelled prefetch must be a no-op.
    promote_one(pf1);
    ok &= pool.inflight_prefetch_requests() == 1;

    release_gate.release();
    ok &= done_latch.wait_for_ms(5000);
    ok &= pool.inflight_prefetch_requests() == 0;
    // Post-completion promote/cancel must never underflow.
    promote_one(pf0);
    pool.cancel(pf1.get());
    ok &= pool.inflight_prefetch_requests() == 0;
  }

  // 3. Queued cancel + partially in-flight cancel + queued promote on 1-worker pool
  {
    IoPool pool1(1);
    Gate gate;
    Latch done_latch(3);
    std::vector<char> b_buf(256), p1_buf(512), p2_buf(512), p3_buf(256);

    auto blocker = std::make_shared<IoRequest>();
    blocker->priority = 0;
    blocker->chunks.push_back({tf.fd, 0, 256, b_buf.data(), 0});
    blocker->on_chunk = [&](IoRequest&, size_t, const char*, long long) { gate.arrive_and_wait(); };
    blocker->on_done = [&](IoRequest&) { done_latch.count_down(); };
    pool1.submit(blocker);
    gate.wait_arrived();

    auto pf_cancel = std::make_shared<IoRequest>();
    pf_cancel->priority = 1;
    pf_cancel->chunks.push_back({tf.fd, 256, 256, p1_buf.data(), 0});
    pf_cancel->chunks.push_back({tf.fd, 512, 256, p1_buf.data() + 256, 1});
    std::atomic<int> cancel_done{0};
    pf_cancel->on_done = [&](IoRequest&) { cancel_done++; };

    auto pf_promo = std::make_shared<IoRequest>();
    pf_promo->priority = 1;
    pf_promo->chunks.push_back({tf.fd, 768, 256, p2_buf.data(), 0});
    pf_promo->on_done = [&](IoRequest&) { done_latch.count_down(); };

    auto pf_partial = std::make_shared<IoRequest>();
    pf_partial->priority = 1;
    pf_partial->chunks.push_back({tf.fd, 1024, 128, p3_buf.data(), 0});
    pf_partial->chunks.push_back({tf.fd, 1152, 128, p3_buf.data() + 128, 1});
    Gate partial_gate;
    pf_partial->on_chunk = [&](IoRequest&, size_t idx, const char*, long long) {
      if (idx == 0) partial_gate.arrive_and_wait();
    };
    pf_partial->on_done = [&](IoRequest&) { done_latch.count_down(); };

    std::vector<IoRequestPtr> batch = {pf_cancel, pf_promo, pf_partial};
    pool1.submit(batch);
    ok &= pool1.queued_prefetch_requests() == 3;
    ok &= pool1.inflight_prefetch_requests() == 3;

    // Cancel queued pf_cancel -> immediately drops both queued and inflight counts.
    pool1.cancel(pf_cancel.get());
    ok &= cancel_done.load() == 1;
    ok &= pool1.queued_prefetch_requests() == 2;
    ok &= pool1.inflight_prefetch_requests() == 2;

    // Promote queued pf_promo via promote_and_submit -> drops both queued and inflight counts.
    std::vector<IoRequestPtr> to_pro = {pf_promo, pf_promo};
    std::vector<IoRequestPtr> to_sub;
    pool1.promote_and_submit(to_pro, to_sub);
    ok &= pool1.queued_prefetch_requests() == 1;
    ok &= pool1.inflight_prefetch_requests() == 1;

    // Release blocker so pf_promo finishes and pf_partial starts chunk 0.
    gate.release();
    partial_gate.wait_arrived();
    ok &= pool1.queued_prefetch_requests() == 1;    // chunk 1 still queued
    ok &= pool1.inflight_prefetch_requests() == 1;

    // Cancel partially in-flight pf_partial -> queued drops to 0, inflight stays 1 until chunk 0 finishes.
    pool1.cancel(pf_partial.get());
    ok &= pool1.queued_prefetch_requests() == 0;
    ok &= pool1.inflight_prefetch_requests() == 1;

    partial_gate.release();
    ok &= done_latch.wait_for_ms(5000);
    ok &= pool1.queued_prefetch_requests() == 0;
    ok &= pool1.inflight_prefetch_requests() == 0;
  }

  printf("inflight_prefetch_tracking: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_bounce_and_short_reads(const TempFile& tf) {
  bool ok = true;
  ScopedEnv bounce_env("MACSEEK_IO_BOUNCE", "1");
  IoPool pool(2);

  // 1. Valid reads through MACSEEK_IO_BOUNCE=1 (including growing the bounce buffer across chunk sizes)
  {
    Latch latch(1);
    std::vector<char> buf1(1024, 0), buf2(24576, 0);
    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({tf.fd, 512, (uint32_t)buf1.size(), buf1.data(), 0});
    req->chunks.push_back({tf.fd, 4096, (uint32_t)buf2.size(), buf2.data(), 1});
    req->on_done = [&](IoRequest&) { latch.count_down(); };
    pool.submit(req);
    latch.wait();

    ok &= req->errors.load() == 0;
    ok &= req->bytes.load() == buf1.size() + buf2.size();
    ok &= memcmp(buf1.data(), tf.data.data() + 512, buf1.size()) == 0;
    ok &= memcmp(buf2.data(), tf.data.data() + 4096, buf2.size()) == 0;
  }

  // 2. Short read (straddling EOF), zero-byte EOF read, and bad fd error accounting under bounce mode
  {
    Latch latch(1);
    std::vector<char> short_buf(256, 0), eof_buf(128, 0), err_buf(64, 0);
    const uint64_t near_eof = tf.data.size() - 64;
    auto req = std::make_shared<IoRequest>();
    req->priority = 0;
    req->chunks.push_back({tf.fd, near_eof, 256, short_buf.data(), 0});
    req->chunks.push_back({tf.fd, (uint64_t)tf.data.size(), 128, eof_buf.data(), 0});
    req->chunks.push_back({-1, 0, 64, err_buf.data(), 1});
    req->on_done = [&](IoRequest&) { latch.count_down(); };
    pool.submit(req);
    latch.wait();

    ok &= req->errors.load() == 3;
    ok &= req->bytes.load() == 64;
    ok &= memcmp(short_buf.data(), tf.data.data() + near_eof, 64) == 0;
  }

  printf("bounce_and_short_reads: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

bool test_parse_routing_stats() {
  bool ok = true;
  const std::string path = "/tmp/macseek_test_rstats_" + std::to_string((long)getpid()) + ".txt";
  auto write_file = [&](const std::string& content) {
    std::ofstream out(path, std::ios::trunc);
    out << content;
    return out.good();
  };

  std::vector<double> out;
  // Valid file with comments and blank lines
  ok &= write_file("# routing stats\n\n10 20 30\n# second layer\n0 5.5 100\n");
  ok &= parse_routing_stats(path, 2, 3, out);
  ok &= out.size() == 6 && out[0] == 10.0 && out[2] == 30.0 && out[4] == 5.5 && out[5] == 100.0;

  // Invalid dimensions: nl <= 0, ne <= 0, nl * ne > INT_MAX
  ok &= !parse_routing_stats(path, 0, 3, out);
  ok &= !parse_routing_stats(path, -1, 3, out);
  ok &= !parse_routing_stats(path, 2, 0, out);
  ok &= !parse_routing_stats(path, 2, -4, out);
  ok &= !parse_routing_stats(path, 100000, 100000, out);

  // Non-finite and negative values must be rejected
  for (const char* bad : {"10 NaN 30\n0 1 2\n", "10 inf 30\n0 1 2\n", "10 -inf 30\n0 1 2\n", "10 -1 30\n0 1 2\n"}) {
    ok &= write_file(bad);
    ok &= !parse_routing_stats(path, 2, 3, out);
  }

  // Truncated line / missing rows / nonexistent path
  ok &= write_file("10 20\n0 1 2\n");
  ok &= !parse_routing_stats(path, 2, 3, out);
  ok &= write_file("10 20 30\n");
  ok &= !parse_routing_stats(path, 2, 3, out);
  unlink(path.c_str());
  ok &= !parse_routing_stats(path, 2, 3, out);

  printf("parse_routing_stats: %s\n", ok ? "ok" : "FAIL");
  return ok;
}

}  // namespace

int main() {
  TempFile tf(64 * 1024);
  bool ok = true;
  ok &= test_empty_and_batch_submit(tf);
  ok &= test_cancel_queued_and_inflight(tf);
  ok &= test_promote_and_queued_prefetch(tf);
  ok &= test_global_tag0_priority(tf);
  ok &= test_scratch_on_chunk_and_errors(tf);
  ok &= test_batch_scoped_two_groups(tf);
  ok &= test_interleaved_mixed_batch_scan(tf, true);
  ok &= test_interleaved_mixed_batch_scan(tf, false);
  ok &= test_single_decode_batch_gu_parity(tf);
  ok &= test_promoted_prefetch_distinct_batch_ids(tf);
  ok &= test_mixed_promote_and_submit_shared_batch(tf);
  ok &= test_legacy_global_scan(tf, false);
  ok &= test_legacy_global_scan(tf, true);
  ok &= test_multithreaded_batch_scoped_integrity(tf);
  ok &= test_multi_chunk_single_request_wakeup(tf);
  ok &= test_inflight_prefetch_tracking(tf);
  ok &= test_bounce_and_short_reads(tf);
  ok &= test_parse_routing_stats();
  printf(ok ? "test_store_io_pool: ALL OK\n" : "test_store_io_pool: FAILED\n");
  return ok ? 0 : 1;
}
